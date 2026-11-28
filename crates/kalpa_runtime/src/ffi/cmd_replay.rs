//! Re-entrant 16-byte-aligned `CmdBuf` replayer with `TempSlot` resolution and `MAX_OBSERVER_DEPTH = 16`.
//!
//! # Intent
//!
//! Let parallel or sequential guest callbacks record structural Bevy ECS mutations (`spawn`,
//! `spawn_batch`, `despawn`, `insert`, `remove`, resource/state/message/relation/observer ops, and
//! debug gizmos) into thread-local buffers, then replay them safely on `&mut World` at
//! `System::apply_deferred`.
//!
//! # How It Delivers
//!
//! ```text
//!  OwnedCmdSlab (16 B-aligned byte stream)
//!     └── CmdRecordIter  ->  (CmdOpcode, flags, payload: &[u8])
//!            └── CmdReader<'a>  (bounds-checked cursor; zero slice-index panics)
//!                   ├── Spawn / SpawnBatch / Insert -> single-move `insert_by_ids` + `required_comps`
//!                   ├── Despawn / Remove / InsertRes / RemoveRes / SetState / SendMsg
//!                   ├── AddRelation / RemoveRelation / Observe / DebugGizmo
//!                   └── Trigger / OnAdd / OnRemove  ->  synchronous observer dispatch
//!                                                        └── nested `CmdBuf` replay (`depth + 1`)
//!                                                            capped strictly at `MAX_OBSERVER_DEPTH = 16`
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Single-archetype placement:** Explicit components and transitive `required_comps` defaults
//!   are merged before calling `EntityWorldMut::insert_by_ids` once per entity.
//! - **Zero-copy fast path:** Payloads inside a 16 B-aligned slab with `align <= 16` whose slice
//!   pointer satisfies alignment are borrowed directly via `PodStorage::Borrowed`; higher alignments
//!   or default bytes allocate a temporary `AlignedPodBuf`.
//! - **Bounded re-entrancy:** `replay_cmd_slabs` and `run_matched_observers` abort nested cascades
//!   above `MAX_OBSERVER_DEPTH = 16` to prevent stack overflow from cyclic observers.
//! - **Panic-free decoding:** `CmdReader` checks every byte range with `.get(..)` and checked
//!   arithmetic so malformed or truncated slabs fail softly.
//!
//! # Outcomes
//!
//! Deferred spawns can reference earlier spawns in the same slab via 1-based `TempSlot` indices
//! (`ENTITY_REF_TEMP`), `EntityName` auto-syncs to Bevy `Name`, and lifecycle observers (`on add` /
//! `on remove`) fire synchronously inside the replay loop.
//!
//! # Why `unsafe` Is Needed Here
//!
//! - `EntityWorldMut::insert_by_ids` accepts untyped [`OwningPtr`] values and requires proving
//!   alignment, validity, and layout match against each `ComponentId`.
//! - `read_unaligned` / `copy_nonoverlapping` decode packed `#[repr(C)]` command headers and
//!   relation `EntityBits` values safely without alignment assumptions.
//! - Synchronous observer invocation calls guest [`kalpa_abi::ObserverEntryFn`] machine code.
//!
//! # Examples
//!
//! ```rust,ignore
//! // Guest writes `Spawn` with `temp_slot = 1`, then a child `Spawn` referencing `Temp(1)`.
//! writer.write(KalpaCmd::Spawn { parent: EntityTarget::Root, temp_slot: 1, comps: &parent_comps })?;
//! writer.write(KalpaCmd::Spawn { parent: EntityTarget::Temp(1), temp_slot: 2, comps: &child_comps })?;
//! // During `apply_deferred`, `replay_cmd_slabs` resolves `Temp(1)` and inserts `ChildOf(parent)`.
//! replay_cmd_slabs(world, slabs, 0);
//! ```

use core::mem::{MaybeUninit, size_of};
use core::ptr::{self, NonNull};
use std::collections::HashSet;

use bevy::app::AppExit;
use bevy::color::Color;
use bevy::ecs::component::ComponentId;
use bevy::ecs::system::RunSystemOnce;
use bevy::ecs::world::World;
use bevy::gizmos::config::GizmoConfigStore;
use bevy::gizmos::prelude::Gizmos;
use bevy::math::{Isometry3d, Vec3};
use bevy::prelude::{ChildOf, Entity, Name, Resource, Transform};
use bevy::ptr::OwningPtr;
use kalpa_abi::{
    CmdCompHeader, CmdHeader, CmdOpcode, ENTITY_REF_EXISTING, ENTITY_REF_ROOT, ENTITY_REF_TEMP,
    EntityBits, GIZMO_KIND_AABB, GIZMO_KIND_LINE, GIZMO_KIND_SPHERE, HandleId, InlineStr,
    KalpaResult, OBS_FLAG_ON_ADD, OBS_FLAG_ON_REMOVE,
};

use super::chunk_push::{OwnedCmdSlab, SharedSysData};
use super::lifecycle_ffi::{CompiledObserver, KalpaRuntimeState};
use super::registry::{
    AlignedPodBuf, DynamicMessageQueues, HandleKind, KalpaHostRegistry, MAX_POD_STACK_ALIGN,
    PodBytes, RelationEdges, bytes_as_uninit, insert_dynamic_resource_bytes,
    write_live_resource_bytes,
};
use crate::states::DynamicStates;

/// Maximum re-entrant synchronous observer cascade depth before aborting nested replay.
pub(crate) const MAX_OBSERVER_DEPTH: usize = 16;
/// Upper bound on per-slab temporary entity handle slots (`1..=65_536`).
const MAX_TEMP_SLOTS: usize = 65_536;

/// Buffered debug gizmo primitive queued by `CmdOpcode::DebugGizmo` and drawn in `PostUpdate`.
#[derive(Clone, Debug)]
pub(crate) struct GizmoRecord {
    pub(crate) kind: u8,
    pub(crate) radius: f32,
    pub(crate) p0: [f32; 3],
    pub(crate) p1: [f32; 3],
    pub(crate) color: [f32; 4],
}

/// Host resource buffering `CmdOpcode::DebugGizmo` commands until `PostUpdate`.
#[derive(Resource, Default, Debug)]
pub(crate) struct PendingDebugGizmos {
    pub(crate) items: Vec<GizmoRecord>,
}

/// Flushes buffered debug gizmos into Bevy's `Gizmos` if `GizmosPlugin` is active.
pub(crate) fn flush_pending_gizmos_system(world: &mut World) {
    let items = {
        let Some(mut pending) = world.get_resource_mut::<PendingDebugGizmos>() else {
            return;
        };
        if pending.items.is_empty() {
            return;
        }
        core::mem::take(&mut pending.items)
    };

    if world.contains_resource::<GizmoConfigStore>() {
        let _ = world.run_system_once_with(draw_gizmos_helper, items);
    }
}

/// Bevy system rendering queued `GizmoRecord` items onto Bevy's `Gizmos` resource.
fn draw_gizmos_helper(
    bevy::ecs::system::In(items): bevy::ecs::system::In<Vec<GizmoRecord>>,
    mut gizmos: Gizmos,
) {
    for g in items {
        let color = Color::linear_rgba(g.color[0], g.color[1], g.color[2], g.color[3]);
        match g.kind {
            GIZMO_KIND_LINE => gizmos.line(Vec3::from_array(g.p0), Vec3::from_array(g.p1), color),
            GIZMO_KIND_SPHERE => {
                gizmos.sphere(
                    Isometry3d::from_translation(Vec3::from_array(g.p0)),
                    g.radius,
                    color,
                );
            }
            GIZMO_KIND_AABB => {
                gizmos.cube(
                    Transform::from_translation(Vec3::from_array(g.p0))
                        .with_scale(Vec3::from_array(g.p1) * 2.0),
                    color,
                );
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Type-Safe, Bounds-Checked 16 B Command Stream Reader & TempSlot Table
// ---------------------------------------------------------------------------

/// Rounds `n` up to the next 16-byte boundary.
const fn align16(n: usize) -> usize {
    (n + 15) & !15
}

/// Bounds-checked forward cursor over a single `CmdBuf` record payload.
///
/// Every method uses checked arithmetic and `.get(..)`, making slice-indexing panics on
/// malformed or truncated guest command streams impossible by construction.
struct CmdReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> CmdReader<'a> {
    /// Creates a cursor positioned at byte `0` of `bytes`.
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Consumes and returns `len` bytes, returning `None` if fewer than `len` bytes remain.
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    /// Advances the cursor by `len` padding/reserved bytes without returning a slice.
    fn skip(&mut self, len: usize) -> Option<()> {
        let end = self.pos.checked_add(len)?;
        if end > self.bytes.len() {
            return None;
        }
        self.pos = end;
        Some(())
    }

    /// Reads one `u8`.
    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    /// Reads a native-endian `u32`.
    fn read_u32(&mut self) -> Option<u32> {
        let arr: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_ne_bytes(arr))
    }

    /// Reads a native-endian `u64`.
    fn read_u64(&mut self) -> Option<u64> {
        let arr: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_ne_bytes(arr))
    }

    /// Reads a native-endian `f32`.
    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }

    /// Reads a fixed `[f32; N]` vector.
    fn read_f32_array<const N: usize>(&mut self) -> Option<[f32; N]> {
        let mut out = [0.0f32; N];
        for slot in &mut out {
            *slot = self.read_f32()?;
        }
        Some(out)
    }

    /// Reads a `#[repr(C)]` `Copy` POD value unaligned from the next `size_of::<T>()` bytes.
    fn read_pod<T: Copy>(&mut self) -> Option<T> {
        let slice = self.take(size_of::<T>())?;
        read_unaligned_pod::<T>(slice)
    }

    /// Reads `count` `CmdCompHeader` + 16-byte-padded component payloads starting at `self.pos`.
    fn read_comp_entries(&mut self, count: usize) -> Option<Vec<(HandleId, &'a [u8], usize)>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let ch = self.read_pod::<CmdCompHeader>()?;
            let len = ch.byte_len as usize;
            let data = self.take(len)?;
            out.push((ch.comp, data, ch.align.max(1) as usize));
            // Advance past 16 B alignment padding without rejecting if the final record ended right
            // at `payload_len` (the next header read will fail cleanly if more entries remain).
            let pad = align16(len) - len;
            self.pos = self.pos.checked_add(pad)?;
        }
        Some(out)
    }
}

/// Copies a `T: Copy` value out of an arbitrarily aligned byte slice via `MaybeUninit`.
fn read_unaligned_pod<T: Copy>(bytes: &[u8]) -> Option<T> {
    if bytes.len() < size_of::<T>() {
        return None;
    }
    let mut tmp = MaybeUninit::<T>::uninit();
    // SAFETY: `bytes.len() >= size_of::<T>()`, `tmp` is writable for `size_of::<T>()` bytes,
    // and `T: Copy` is a plain C-ABI value type with no drop glue.
    unsafe {
        ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            tmp.as_mut_ptr().cast::<u8>(),
            size_of::<T>(),
        );
        Some(tmp.assume_init())
    }
}

/// Iterator yielding validated 16-byte-framed `(opcode, flags, payload)` records from a slab.
struct CmdRecordIter<'a> {
    buf: &'a [u8],
    offset: usize,
}

impl<'a> CmdRecordIter<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, offset: 0 }
    }
}

impl<'a> Iterator for CmdRecordIter<'a> {
    type Item = (CmdOpcode, u8, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(hdr_bytes) = self.buf.get(self.offset..self.offset + 16) {
            let hdr = read_unaligned_pod::<CmdHeader>(hdr_bytes)?;
            let payload_len = hdr.payload_len as usize;
            let Some(record_total) = 16usize.checked_add(align16(payload_len)) else {
                tracing::error!("kalpa: CmdBuf record length overflow");
                return None;
            };
            let Some(end) = self.offset.checked_add(record_total) else {
                tracing::error!("kalpa: CmdBuf record end overflow");
                return None;
            };
            if end > self.buf.len() {
                tracing::error!("kalpa: truncated CmdBuf record");
                return None;
            }
            let payload_start = self.offset + 16;
            let payload = self.buf.get(payload_start..payload_start + payload_len)?;
            self.offset = end;

            match CmdOpcode::from_u8(hdr.opcode) {
                Some(opcode) => return Some((opcode, hdr.flags, payload)),
                None => tracing::error!(opcode = hdr.opcode, "kalpa: unknown CmdOpcode"),
            }
        }
        None
    }
}

/// Per-slab 1-based temporary entity handle table (`ENTITY_REF_TEMP`) enabling spawn hierarchies
/// (parent -> child -> relation -> insert) inside a single deferred command buffer.
#[derive(Default)]
struct TempSlots(Vec<Option<Entity>>);

impl TempSlots {
    fn resolve(&self, kind: u8, raw: u64) -> Option<Entity> {
        match kind {
            ENTITY_REF_EXISTING => Entity::try_from_bits(raw),
            ENTITY_REF_TEMP => {
                let slot = usize::try_from(raw).ok()?.checked_sub(1)?;
                self.0.get(slot).copied().flatten()
            }
            _ => None,
        }
    }

    /// Resolves `ENTITY_REF_ROOT` as `Some(None)`, a valid entity/temp ref as `Some(Some(e))`,
    /// or an invalid/dangling reference as `None`.
    fn resolve_or_root(&self, kind: u8, raw: u64) -> Option<Option<Entity>> {
        if kind == ENTITY_REF_ROOT {
            Some(None)
        } else {
            self.resolve(kind, raw).map(Some)
        }
    }

    fn set(&mut self, temp_slot: u32, entity: Entity) {
        if temp_slot > 0 && (temp_slot as usize) <= MAX_TEMP_SLOTS {
            let idx = temp_slot as usize - 1;
            if self.0.len() <= idx {
                self.0.resize(idx + 1, None);
            }
            self.0[idx] = Some(entity);
        }
    }
}

// ---------------------------------------------------------------------------
// Single-Move Component Insertion & EntityName Sync
// ---------------------------------------------------------------------------

/// Source of component bytes prepared for single-move `EntityWorldMut::insert_by_ids`.
enum CompData<'a> {
    /// Zero-copy slice inside a 16-byte-aligned `CmdBuf` slab.
    Slab(&'a [u8]),
    /// Owned padding-safe bytes (used for expanded `required_comps` defaults).
    Owned(PodBytes),
}

/// Validated component entry ready for `insert_prepared_into_entity`.
struct PreparedComp<'a> {
    handle: HandleId,
    comp_id: ComponentId,
    align: usize,
    data: CompData<'a>,
}

/// Backing storage producing an aligned [`OwningPtr`] for `insert_by_ids`.
enum PodStorage<'a> {
    /// Borrowed directly from the aligned `CmdBuf` slab (`Drop = None` POD bytes).
    Borrowed(&'a [u8]),
    /// Heap-aligned copy used when `align > 16`, slab offset is unaligned, or bytes are owned.
    Owned(AlignedPodBuf),
}

impl PodStorage<'_> {
    /// Returns an [`OwningPtr`] valid for the bitwise move performed by `insert_by_ids`.
    fn owning_ptr(&mut self) -> OwningPtr<'_> {
        match self {
            Self::Owned(buf) => buf.owning_ptr(),
            Self::Borrowed(slice) => {
                let nn = if slice.is_empty() {
                    NonNull::<u8>::dangling()
                } else {
                    // SAFETY: `slice.as_ptr()` is non-null, verified aligned to `item.align <= 16`,
                    // and valid for `slice.len()` POD bytes inside the live `CmdBuf` slab.
                    unsafe { NonNull::new_unchecked(slice.as_ptr().cast_mut()) }
                };
                // SAFETY: `nn` points to valid POD component bytes (`drop = None`) matching the
                // target `ComponentId`'s layout.
                unsafe { OwningPtr::new(nn) }
            }
        }
    }
}

/// Extracts a UTF-8 entity name when `handle` matches `EntityName`.
fn extract_entity_name(
    handle: HandleId,
    entity_name_handle: HandleId,
    bytes: &[u8],
) -> Option<String> {
    if handle == entity_name_handle && bytes.len() == size_of::<InlineStr<64>>() {
        read_unaligned_pod::<InlineStr<64>>(bytes).map(|inline| inline.as_str().to_owned())
    } else {
        None
    }
}

/// Immediately mirrors `EntityName` into Bevy's [`Name`] on spawn/insert (avoiding a 1-frame delay).
fn sync_bevy_name(world: &mut World, entity: Entity, name: Option<String>, overwrite: bool) {
    if let Some(name_str) = name
        && let Ok(mut em) = world.get_entity_mut(entity)
        && (overwrite || !em.contains::<Name>())
    {
        em.insert(Name::new(name_str));
    }
}

/// Validates explicit components and expands transitive `required_comps` defaults into one list.
fn prepare_spawn_or_insert_comps<'a>(
    registry: &KalpaHostRegistry,
    explicit: &[(HandleId, &'a [u8], usize)],
    existing_on_entity: Option<&HashSet<ComponentId>>,
) -> Result<(Vec<PreparedComp<'a>>, Option<String>), KalpaResult> {
    let mut seen_handles = HashSet::new();
    let mut prepared = Vec::with_capacity(explicit.len());
    let mut synced_name: Option<String> = None;

    for &(handle, bytes, req_align) in explicit {
        let entry = registry.get(handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if entry.kind != HandleKind::Component {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        let comp_id = entry.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if bytes.len() != entry.size {
            return Err(KalpaResult::ERR_SCHEMA_MISMATCH);
        }
        if !seen_handles.insert(handle) {
            continue;
        }
        if let Some(name) = extract_entity_name(handle, registry.entity_name_handle, bytes) {
            synced_name = Some(name);
        }
        prepared.push(PreparedComp {
            handle,
            comp_id,
            align: entry.align.max(req_align).max(1),
            data: CompData::Slab(bytes),
        });
    }

    // Expand transitive `required_comps` into the same batch so `insert_by_ids` performs ONE
    // archetype move.
    for &(handle, _, _) in explicit {
        for req_handle in registry.expand_required_closure(handle)? {
            if !seen_handles.insert(req_handle) {
                continue;
            }
            let Some(req_entry) = registry.get(req_handle) else {
                continue;
            };
            let Some(req_comp_id) = req_entry.comp_id else {
                continue;
            };
            if existing_on_entity.is_some_and(|existing| existing.contains(&req_comp_id)) {
                continue;
            }
            let Some(def_bytes) = registry.default_bytes_for(req_handle) else {
                continue;
            };
            prepared.push(PreparedComp {
                handle: req_handle,
                comp_id: req_comp_id,
                align: req_entry.align.max(1),
                data: CompData::Owned(def_bytes),
            });
        }
    }

    Ok((prepared, synced_name))
}

/// Moves all `prepared` components into `entity` in a single `insert_by_ids` archetype move.
fn insert_prepared_into_entity(
    world: &mut World,
    entity: Entity,
    prepared: &[PreparedComp<'_>],
) -> Result<(), KalpaResult> {
    let mut comp_ids = Vec::with_capacity(prepared.len());
    let mut storage = Vec::with_capacity(prepared.len());

    for item in prepared {
        comp_ids.push(item.comp_id);
        match &item.data {
            CompData::Slab(slice)
                if item.align <= MAX_POD_STACK_ALIGN
                    && (slice.is_empty()
                        || (slice.as_ptr() as usize).is_multiple_of(item.align)) =>
            {
                storage.push(PodStorage::Borrowed(slice));
            }
            CompData::Slab(slice) => {
                storage.push(PodStorage::Owned(AlignedPodBuf::from_slice(
                    slice, item.align,
                )?));
            }
            CompData::Owned(pod) => {
                storage.push(PodStorage::Owned(AlignedPodBuf::from_pod(
                    pod.as_slice(),
                    item.align,
                )?));
            }
        }
    }

    let mut em = world
        .get_entity_mut(entity)
        .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
    let ptrs: Vec<OwningPtr<'_>> = storage.iter_mut().map(PodStorage::owning_ptr).collect();
    // SAFETY: Every `ComponentId` in `comp_ids` was registered in `world`, and every paired
    // `OwningPtr` is aligned and sized to match that `ComponentId`'s POD layout.
    unsafe { em.insert_by_ids(&comp_ids, ptrs.into_iter()) };
    Ok(())
}

// ---------------------------------------------------------------------------
// Top-Level Replay Entry Point & Per-Opcode Handlers
// ---------------------------------------------------------------------------

/// Replays one or more worker `CmdBuf` slabs with bounded re-entrant observer flushing
/// (`MAX_OBSERVER_DEPTH = 16`).
pub(crate) fn replay_cmd_slabs(world: &mut World, slabs: Vec<OwnedCmdSlab>, depth: usize) {
    if slabs.is_empty() {
        return;
    }
    if depth > MAX_OBSERVER_DEPTH {
        tracing::error!(
            depth,
            max = MAX_OBSERVER_DEPTH,
            "kalpa: observer cascade exceeded MAX_OBSERVER_DEPTH; aborting nested CmdBuf replay"
        );
        return;
    }

    for slab in slabs {
        let buf = slab.as_written_slice();
        if buf.is_empty() {
            continue;
        }
        let mut temp_slots = TempSlots::default();
        for (opcode, flags, payload) in CmdRecordIter::new(buf) {
            replay_one_cmd(world, opcode, flags, payload, &mut temp_slots, depth);
        }
    }
}

/// Dispatches one decoded `CmdOpcode` record against `world` and the slab's `temp_slots`.
fn replay_one_cmd(
    world: &mut World,
    opcode: CmdOpcode,
    flags: u8,
    payload: &[u8],
    temp_slots: &mut TempSlots,
    depth: usize,
) {
    match opcode {
        CmdOpcode::Spawn => replay_spawn(world, flags, payload, temp_slots, depth),
        CmdOpcode::SpawnBatch => replay_spawn_batch(world, payload, depth),
        CmdOpcode::Despawn => replay_despawn(world, flags, payload, temp_slots, depth),
        CmdOpcode::Insert => replay_insert(world, flags, payload, temp_slots, depth),
        CmdOpcode::Remove => replay_remove(world, flags, payload, temp_slots, depth),
        CmdOpcode::InsertRes => replay_insert_res(world, payload),
        CmdOpcode::RemoveRes => replay_remove_res(world, payload),
        CmdOpcode::SetState => replay_set_state(world, flags, payload),
        CmdOpcode::Trigger => replay_trigger(world, flags, payload, temp_slots, depth),
        CmdOpcode::SendMsg => replay_send_msg(world, payload),
        CmdOpcode::Observe => replay_observe(world, payload, temp_slots),
        CmdOpcode::AddRelation => replay_relation(world, payload, temp_slots, true),
        CmdOpcode::RemoveRelation => replay_relation(world, payload, temp_slots, false),
        CmdOpcode::DebugGizmo => replay_debug_gizmo(world, payload),
    }
}

/// Replays `CmdOpcode::Spawn`: spawns an entity, optionally attaches `ChildOf`, inserts
/// components + `required_comps` in one move, records `temp_slot`, and fires `on add` observers.
fn replay_spawn(
    world: &mut World,
    parent_kind: u8,
    payload: &[u8],
    temp_slots: &mut TempSlots,
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(parent_ref), Some(temp_slot), Some(comp_count)) =
        (r.read_u64(), r.read_u32(), r.read_u32())
    else {
        return;
    };
    let Some(raw_comps) = r.read_comp_entries(comp_count as usize) else {
        tracing::error!("kalpa: malformed Spawn CmdBuf record");
        return;
    };

    let parent_entity = if parent_kind == ENTITY_REF_ROOT {
        None
    } else {
        temp_slots.resolve(parent_kind, parent_ref)
    };

    let Ok((prepared, synced_name)) =
        world.resource_scope(|_w, reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            prepare_spawn_or_insert_comps(&reg, &raw_comps, None)
        })
    else {
        return;
    };

    let entity = world.spawn_empty().id();
    if let Some(parent) = parent_entity
        && world.entities().contains(parent)
        && let Ok(mut em) = world.get_entity_mut(entity)
    {
        em.insert(ChildOf(parent));
    }
    if insert_prepared_into_entity(world, entity, &prepared).is_err() {
        world.despawn(entity);
        return;
    }
    sync_bevy_name(world, entity, synced_name, false);
    temp_slots.set(temp_slot, entity);

    for p in &prepared {
        fire_lifecycle_observers(world, p.handle, OBS_FLAG_ON_ADD, entity, depth);
    }
}

/// Replays `CmdOpcode::SpawnBatch`: spawns `count` entities from columnar component slices.
fn replay_spawn_batch(world: &mut World, payload: &[u8], depth: usize) {
    let mut r = CmdReader::new(payload);
    let (Some(count), Some(comp_count), Some(())) = (r.read_u32(), r.read_u32(), r.skip(8)) else {
        return;
    };
    let count = count as usize;
    let Some(raw_cols) = r.read_comp_entries(comp_count as usize) else {
        tracing::error!("kalpa: malformed SpawnBatch CmdBuf record");
        return;
    };
    if count == 0 {
        return;
    }

    enum BatchColSource<'a> {
        Column { slice: &'a [u8], stride: usize },
        Default(PodBytes),
    }

    struct BatchMeta<'a> {
        handle: HandleId,
        comp_id: ComponentId,
        align: usize,
        source: BatchColSource<'a>,
    }

    let meta_res: Result<(Vec<BatchMeta<'_>>, HandleId), KalpaResult> =
        world.resource_scope(|_w, reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            let mut seen = HashSet::new();
            let mut metas = Vec::with_capacity(raw_cols.len());
            for &(handle, bytes, req_align) in &raw_cols {
                let entry = reg.get(handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
                if entry.kind != HandleKind::Component {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
                let comp_id = entry.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
                let expected = count
                    .checked_mul(entry.size)
                    .ok_or(KalpaResult::ERR_INVALID_ARG)?;
                if bytes.len() != expected {
                    return Err(KalpaResult::ERR_SCHEMA_MISMATCH);
                }
                if seen.insert(handle) {
                    metas.push(BatchMeta {
                        handle,
                        comp_id,
                        align: entry.align.max(req_align).max(1),
                        source: BatchColSource::Column {
                            slice: bytes,
                            stride: entry.size,
                        },
                    });
                }
            }
            for &(handle, _, _) in &raw_cols {
                for req_h in reg.expand_required_closure(handle)? {
                    if !seen.insert(req_h) {
                        continue;
                    }
                    let Some(req_entry) = reg.get(req_h) else {
                        continue;
                    };
                    let Some(req_cid) = req_entry.comp_id else {
                        continue;
                    };
                    let Some(def) = reg.default_bytes_for(req_h) else {
                        continue;
                    };
                    metas.push(BatchMeta {
                        handle: req_h,
                        comp_id: req_cid,
                        align: req_entry.align.max(1),
                        source: BatchColSource::Default(def),
                    });
                }
            }
            Ok((metas, reg.entity_name_handle))
        });

    let Ok((metas, entity_name_handle)) = meta_res else {
        return;
    };

    for row in 0..count {
        let mut prepared = Vec::with_capacity(metas.len());
        let mut synced_name: Option<String> = None;
        for m in &metas {
            let data = match &m.source {
                BatchColSource::Column { slice, stride } => {
                    let start = row * *stride;
                    let row_bytes = &slice[start..start + *stride];
                    if let Some(name) = extract_entity_name(m.handle, entity_name_handle, row_bytes)
                    {
                        synced_name = Some(name);
                    }
                    CompData::Slab(row_bytes)
                }
                BatchColSource::Default(def) => CompData::Owned(def.clone()),
            };
            prepared.push(PreparedComp {
                handle: m.handle,
                comp_id: m.comp_id,
                align: m.align,
                data,
            });
        }
        let entity = world.spawn_empty().id();
        if insert_prepared_into_entity(world, entity, &prepared).is_err() {
            world.despawn(entity);
            return;
        }
        sync_bevy_name(world, entity, synced_name, false);
        for m in &metas {
            fire_lifecycle_observers(world, m.handle, OBS_FLAG_ON_ADD, entity, depth);
        }
    }
}

/// Replays `CmdOpcode::Despawn`: fires `on remove` observers for all tracked components, then despawns.
fn replay_despawn(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &TempSlots,
    depth: usize,
) {
    let Some(bits) = CmdReader::new(payload).read_u64() else {
        return;
    };
    let Some(entity) = temp_slots.resolve(target_kind, bits) else {
        return;
    };
    if !world.entities().contains(entity) {
        return;
    }

    let present_handles: Vec<HandleId> = {
        let Ok(er) = world.get_entity(entity) else {
            return;
        };
        let comp_ids: Vec<ComponentId> = er.archetype().components().to_vec();
        let Some(reg) = world.get_resource::<KalpaHostRegistry>() else {
            world.despawn(entity);
            return;
        };
        comp_ids
            .into_iter()
            .filter_map(|cid| reg.get_handle_for_comp_id(cid))
            .collect()
    };

    for h in present_handles {
        fire_lifecycle_observers(world, h, OBS_FLAG_ON_REMOVE, entity, depth);
    }
    if world.entities().contains(entity) {
        world.despawn(entity);
    }
}

/// Replays `CmdOpcode::Insert`: inserts components + missing `required_comps` and fires `on add`.
fn replay_insert(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &TempSlots,
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(bits), Some(comp_count), Some(())) = (r.read_u64(), r.read_u32(), r.skip(4)) else {
        return;
    };
    let Some(entity) = temp_slots.resolve(target_kind, bits) else {
        return;
    };
    if !world.entities().contains(entity) {
        return;
    }
    let Some(raw_comps) = r.read_comp_entries(comp_count as usize) else {
        return;
    };
    let existing: HashSet<ComponentId> = world
        .get_entity(entity)
        .map(|er| er.archetype().components().iter().copied().collect())
        .unwrap_or_default();

    let Ok((prepared, synced_name)) =
        world.resource_scope(|_w, reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            prepare_spawn_or_insert_comps(&reg, &raw_comps, Some(&existing))
        })
    else {
        return;
    };
    if insert_prepared_into_entity(world, entity, &prepared).is_err() {
        return;
    }
    sync_bevy_name(world, entity, synced_name, true);
    for p in prepared {
        if !existing.contains(&p.comp_id) {
            fire_lifecycle_observers(world, p.handle, OBS_FLAG_ON_ADD, entity, depth);
        }
    }
}

/// Replays `CmdOpcode::Remove`: fires `on remove` observers while component data still exists, then removes.
fn replay_remove(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &TempSlots,
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(bits), Some(comp_raw)) = (r.read_u64(), r.read_u32()) else {
        return;
    };
    let Some(entity) = temp_slots.resolve(target_kind, bits) else {
        return;
    };
    let handle = HandleId(comp_raw);
    let Some(comp_id) = world
        .get_resource::<KalpaHostRegistry>()
        .and_then(|reg| reg.get(handle))
        .and_then(|e| e.comp_id)
    else {
        return;
    };
    if !world
        .get_entity(entity)
        .is_ok_and(|er| er.contains_id(comp_id))
    {
        return;
    }
    fire_lifecycle_observers(world, handle, OBS_FLAG_ON_REMOVE, entity, depth);
    if let Ok(mut em) = world.get_entity_mut(entity) {
        em.remove_by_id(comp_id);
    }
}

/// Replays `CmdOpcode::InsertRes`: updates or inserts a dynamic singleton POD resource.
fn replay_insert_res(world: &mut World, payload: &[u8]) {
    let mut r = CmdReader::new(payload);
    let Some(ch) = r.read_pod::<CmdCompHeader>() else {
        return;
    };
    let Some(bytes) = r.take(ch.byte_len as usize) else {
        return;
    };
    let Some((comp_id, expected_size, align)) = world
        .get_resource::<KalpaHostRegistry>()
        .and_then(|reg| reg.get(ch.comp))
        .filter(|e| e.kind == HandleKind::Resource)
        .and_then(|e| Some((e.comp_id?, e.size, e.align.max(ch.align.max(1) as usize))))
    else {
        return;
    };
    if bytes.len() != expected_size {
        return;
    }
    let raw = bytes_as_uninit(bytes);
    if world.resource_entities().get(comp_id).is_some() {
        write_live_resource_bytes(world, comp_id, raw);
    } else {
        let _ = insert_dynamic_resource_bytes(world, comp_id, raw, align);
    }
}

/// Replays `CmdOpcode::RemoveRes`: removes a dynamic singleton POD resource by `HandleId`.
fn replay_remove_res(world: &mut World, payload: &[u8]) {
    let Some(raw) = CmdReader::new(payload).read_u32() else {
        return;
    };
    if let Some(cid) = world
        .get_resource::<KalpaHostRegistry>()
        .and_then(|reg| reg.get(HandleId(raw)))
        .filter(|e| e.kind == HandleKind::Resource)
        .and_then(|e| e.comp_id)
    {
        world.remove_resource_by_id(cid);
    }
}

/// Replays `CmdOpcode::SetState`: queues a state transition (`flags & 1` = forced) in `DynamicStates`.
fn replay_set_state(world: &mut World, flags: u8, payload: &[u8]) {
    let mut r = CmdReader::new(payload);
    let (Some(state_raw), Some(next_variant)) = (r.read_u32(), r.read_u32()) else {
        return;
    };
    if let Some(mut states) = world.get_resource_mut::<DynamicStates>() {
        states.set_next_state(HandleId(state_raw), next_variant, (flags & 1) != 0);
    }
}

/// Replays `CmdOpcode::Trigger`: dispatches matching global or entity-scoped custom event observers.
fn replay_trigger(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &TempSlots,
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(target_ref), Some(event_raw), Some(byte_len)) =
        (r.read_u64(), r.read_u32(), r.read_u32())
    else {
        return;
    };
    let Some(event_bytes) = r.take(byte_len as usize) else {
        return;
    };
    let Some(resolved) = temp_slots.resolve_or_root(target_kind, target_ref) else {
        return;
    };
    let target_bits = resolved.map_or(EntityBits::INVALID, |e| EntityBits(e.to_bits()));
    let observers = matching_observers(world, HandleId(event_raw), 0, target_bits);
    run_matched_observers(world, observers, target_bits, event_bytes, depth);
}

/// Dispatches `OBS_FLAG_ON_ADD` or `OBS_FLAG_ON_REMOVE` lifecycle observers for `(comp_handle, entity)`.
fn fire_lifecycle_observers(
    world: &mut World,
    comp_handle: HandleId,
    obs_flag: u32,
    entity: Entity,
    depth: usize,
) {
    let target_bits = EntityBits(entity.to_bits());
    let observers = matching_observers(world, comp_handle, obs_flag, target_bits);
    if !observers.is_empty() {
        run_matched_observers(world, observers, target_bits, &[], depth);
    }
}

/// Queries `KalpaRuntimeState` for active, non-faulted observers matching `(event_handle, flag, target)`.
fn matching_observers(
    world: &World,
    event_handle: HandleId,
    required_flag: u32,
    target_bits: EntityBits,
) -> Vec<CompiledObserver> {
    world
        .get_resource::<KalpaRuntimeState>()
        .map(|rt| rt.matching_observers(event_handle, required_flag, target_bits))
        .unwrap_or_default()
}

/// Executes matched observers synchronously and replays any emitted nested `CmdBuf` slabs at `depth + 1`.
fn run_matched_observers(
    world: &mut World,
    observers: Vec<CompiledObserver>,
    target_bits: EntityBits,
    event_bytes: &[u8],
    depth: usize,
) {
    if observers.is_empty() {
        return;
    }
    if depth + 1 > MAX_OBSERVER_DEPTH {
        tracing::error!(
            depth = depth + 1,
            max = MAX_OBSERVER_DEPTH,
            "kalpa: observer cascade exceeded MAX_OBSERVER_DEPTH; skipping observer execution"
        );
        return;
    }

    let exported = world
        .get_resource::<KalpaHostRegistry>()
        .map(KalpaHostRegistry::exported_snapshot)
        .unwrap_or_default();

    for obs in observers {
        let this_run = world.change_tick();
        let last_run = world.last_change_tick();
        let ev_ptr = if event_bytes.is_empty() {
            ptr::null()
        } else {
            event_bytes.as_ptr()
        };
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: &obs.mod_name,
            sys_name: &obs.name,
            last_run,
            this_run,
            queries: &obs.queries,
            resources: &obs.resources,
            exported_fns: &exported,
            faulted: &obs.faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let nested_slabs = shared.exec_with_worker(|sys_ctx_ptr| {
            // SAFETY: `sys_ctx_ptr` points to a live stack `WorkerSysCtx` for this invocation, and
            // `ev_ptr` is null (when len == 0) or valid for reading `event_bytes.len()` bytes.
            unsafe { (obs.entry_fn)(sys_ctx_ptr, target_bits, ev_ptr, event_bytes.len()) };
        });
        if !nested_slabs.is_empty() {
            replay_cmd_slabs(world, nested_slabs, depth + 1);
        }
    }
}

/// Replays `CmdOpcode::SendMsg`: writes `AppExit` to Bevy and appends POD bytes to `DynamicMessageQueues`.
fn replay_send_msg(world: &mut World, payload: &[u8]) {
    let mut r = CmdReader::new(payload);
    let (Some(msg_raw), Some(byte_len), Some(())) = (r.read_u32(), r.read_u32(), r.skip(8)) else {
        return;
    };
    let Some(bytes) = r.take(byte_len as usize) else {
        return;
    };
    let msg_handle = HandleId(msg_raw);
    let Some((app_exit_handle, msg_meta)) = world.get_resource::<KalpaHostRegistry>().map(|reg| {
        let meta = reg
            .get(msg_handle)
            .filter(|e| e.kind == HandleKind::Message)
            .map(|e| (e.size, e.schema_hash));
        (reg.app_exit_handle, meta)
    }) else {
        return;
    };

    if msg_handle == app_exit_handle {
        let code = bytes.first().copied().unwrap_or(0);
        world.write_message(AppExit::from_code(code));
    }
    if let Some((size, schema_hash)) = msg_meta
        && let Some(mut queues) = world.get_resource_mut::<DynamicMessageQueues>()
    {
        let _ = queues.push(msg_handle, size, schema_hash, bytes);
    }
}

/// Replays `CmdOpcode::Observe`: attaches an entity-scoped observer index to `target_ref`.
fn replay_observe(world: &mut World, payload: &[u8], temp_slots: &TempSlots) {
    let mut r = CmdReader::new(payload);
    let (Some(target_ref), Some(observer_idx)) = (r.read_u64(), r.read_u32()) else {
        return;
    };
    let target_kind = r.read_u8().unwrap_or(ENTITY_REF_ROOT);
    let Some(resolved) = temp_slots.resolve_or_root(target_kind, target_ref) else {
        return;
    };
    let target = resolved.map_or(EntityBits::INVALID, |e| EntityBits(e.to_bits()));
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.attach_observer_index(observer_idx, target);
    }
}

/// Replays `CmdOpcode::AddRelation` / `RemoveRelation`: updates `RelationEdges` and Bevy `ChildOf` or relation components.
fn replay_relation(world: &mut World, payload: &[u8], temp_slots: &TempSlots, add: bool) {
    let mut r = CmdReader::new(payload);
    let (Some(src_ref), Some(dst_ref), Some(rel_raw)) = (r.read_u64(), r.read_u64(), r.read_u32())
    else {
        return;
    };
    let src_kind = r.read_u8().unwrap_or(0);
    let dst_kind = r.read_u8().unwrap_or(0);
    let (Some(src), Some(dst)) = (
        temp_slots.resolve(src_kind, src_ref),
        temp_slots.resolve(dst_kind, dst_ref),
    ) else {
        return;
    };
    let rel_h = HandleId(rel_raw);

    if let Some(mut edges) = world.get_resource_mut::<RelationEdges>() {
        if add {
            edges.add(src, rel_h, dst);
        } else {
            edges.remove(src, rel_h, dst);
        }
    }

    let Some((is_child_of, comp_id_opt)) =
        world.get_resource::<KalpaHostRegistry>().and_then(|reg| {
            if rel_h == reg.child_of_handle {
                return Some((true, None));
            }
            reg.get(rel_h)
                .filter(|e| e.kind == HandleKind::Relation)
                .and_then(|e| e.comp_id)
                .map(|cid| (false, Some(cid)))
        })
    else {
        return;
    };
    if !world.entities().contains(src) {
        return;
    }

    if is_child_of {
        if add {
            if world.entities().contains(dst)
                && let Ok(mut em) = world.get_entity_mut(src)
            {
                em.insert(ChildOf(dst));
            }
        } else if let Ok(mut em) = world.get_entity_mut(src)
            && em.get::<ChildOf>().is_some_and(|c| c.parent() == dst)
        {
            em.remove::<ChildOf>();
        }
    } else if let Some(comp_id) = comp_id_opt {
        if add {
            let bytes = EntityBits(dst.to_bits()).0.to_ne_bytes();
            if let Ok(mut buf) = AlignedPodBuf::from_slice(&bytes, 8)
                && let Ok(mut em) = world.get_entity_mut(src)
            {
                let ptr = buf.owning_ptr();
                // SAFETY: `ptr` owns an initialized 8 B / align 8 `EntityBits` matching `comp_id`.
                unsafe { em.insert_by_ids(&[comp_id], core::iter::once(ptr)) };
            }
        } else if let Ok(mut em) = world.get_entity_mut(src) {
            let matches_dst = em.get_by_id(comp_id).is_ok_and(|ptr| {
                // SAFETY: `comp_id` is an 8 B relation component storing `EntityBits(u64)`.
                let bits = unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<u64>()) };
                bits == dst.to_bits()
            });
            if matches_dst {
                em.remove_by_id(comp_id);
            }
        }
    }
}

/// Replays `CmdOpcode::DebugGizmo`: buffers a debug line, sphere, or AABB for `PostUpdate`.
fn replay_debug_gizmo(world: &mut World, payload: &[u8]) {
    let mut r = CmdReader::new(payload);
    let (Some(kind), Some(()), Some(radius), Some(p0), Some(p1), Some(color)) = (
        r.read_u8(),
        r.skip(3),
        r.read_f32(),
        r.read_f32_array::<3>(),
        r.read_f32_array::<3>(),
        r.read_f32_array::<4>(),
    ) else {
        return;
    };
    if let Some(mut gizmos) = world.get_resource_mut::<PendingDebugGizmos>() {
        gizmos.items.push(GizmoRecord {
            kind,
            radius,
            p0,
            p1,
            color,
        });
    }
}
