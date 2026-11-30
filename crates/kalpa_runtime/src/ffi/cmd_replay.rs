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
//!     └── ReplayContext (per-pass HandleId -> ComponentId/meta LUT + reusable scratch buffers)
//!            └── CmdRecordIter  ->  (CmdOpcode, flags, payload: &[u8])
//!                   ├── Spawn / SpawnBatch / Insert -> single-move `insert_by_id`/`insert_by_ids`
//!                   ├── Despawn / Remove / InsertRes / RemoveRes / SetState
//!                   ├── SendMsg (coalesced contiguous channel pushes)
//!                   ├── AddRelation / RemoveRelation / Observe / DebugGizmo
//!                   └── Trigger / OnAdd / OnRemove  ->  zero-alloc synchronous observer dispatch
//!                                                        └── nested `CmdBuf` replay (`depth + 1`)
//!                                                            capped strictly at `MAX_OBSERVER_DEPTH = 16`
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Single-archetype placement:** Explicit components and transitive `required_comps` defaults
//!   are merged before calling `EntityWorldMut::insert_by_ids` once per entity (or `insert_by_id`
//!   for single-component fast paths).
//! - **Zero-copy fast path:** Payloads inside a 16 B-aligned slab with `align <= 16` whose slice
//!   pointer satisfies alignment are borrowed directly; higher alignments or unaligned default
//!   bytes reuse `ReplayContext`'s scratch `AlignedPodBuf`s.
//! - **Bounded re-entrancy:** `replay_cmd_slabs_slice` and `run_matched_observers` abort nested
//!   cascades above `MAX_OBSERVER_DEPTH = 16` to prevent stack overflow from cyclic observers.
//! - **Panic-free decoding:** `CmdReader` checks every byte range with `.get(..)` and checked
//!   arithmetic so malformed or truncated slabs fail softly.
//!
//! # Outcomes
//!
//! Deferred spawns can reference earlier spawns in the same slab via 1-based `TempSlot` indices
//! (`ENTITY_REF_TEMP`), `EntityName` auto-syncs to Bevy `Name`, and lifecycle observers (`on add` /
//! `on remove`) fire synchronously inside the replay loop with zero per-record heap churn.
//!
//! # Why `unsafe` Is Needed Here
//!
//! - `EntityWorldMut::insert_by_id` / `insert_by_ids` accept untyped [`OwningPtr`] values and
//!   require proving alignment, validity, and layout match against each `ComponentId`.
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
use std::collections::VecDeque;
use std::sync::Arc;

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
    COMP_FLAG_OPAQUE_RES, CmdCompHeader, CmdHeader, CmdOpcode, ENTITY_REF_EXISTING,
    ENTITY_REF_ROOT, ENTITY_REF_TEMP, EntityBits, ExportedEntryFn, GIZMO_KIND_AABB,
    GIZMO_KIND_LINE, GIZMO_KIND_SPHERE, HandleId, InlineStr, KalpaResult, OBS_FLAG_ON_ADD,
    OBS_FLAG_ON_REMOVE,
};

use super::chunk_push::{OwnedCmdSlab, SharedSysData, WorkerScratch};
use super::lifecycle_ffi::{CompiledObserver, KalpaRuntimeState};
use super::registry::{
    AlignedPodBuf, DynamicMessageQueues, HandleKind, KalpaHostRegistry, MAX_POD_STACK_ALIGN,
    PodBytes, RelationEdges, bytes_as_uninit, insert_dynamic_resource_bytes,
    write_live_resource_bytes,
};
use crate::states::DynamicStates;
use crate::types::{KalpaRegistryRevision, ModId};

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
    #[inline]
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    /// Consumes `len` bytes and returns its `(start, len)` range within `self.bytes`.
    #[inline]
    fn take_range(&mut self, len: usize) -> Option<(usize, usize)> {
        let start = self.pos;
        let end = start.checked_add(len)?;
        if end > self.bytes.len() {
            return None;
        }
        self.pos = end;
        Some((start, len))
    }

    /// Advances the cursor by `len` padding/reserved bytes without returning a slice.
    #[inline]
    fn skip(&mut self, len: usize) -> Option<()> {
        let end = self.pos.checked_add(len)?;
        if end > self.bytes.len() {
            return None;
        }
        self.pos = end;
        Some(())
    }

    /// Reads one `u8`.
    #[inline]
    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    /// Reads a native-endian `u32`.
    #[inline]
    fn read_u32(&mut self) -> Option<u32> {
        let arr: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_ne_bytes(arr))
    }

    /// Reads a native-endian `u64`.
    #[inline]
    fn read_u64(&mut self) -> Option<u64> {
        let arr: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_ne_bytes(arr))
    }

    /// Reads a native-endian `f32`.
    #[inline]
    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.read_u32()?))
    }

    /// Reads a fixed `[f32; N]` vector.
    #[inline]
    fn read_f32_array<const N: usize>(&mut self) -> Option<[f32; N]> {
        let mut out = [0.0f32; N];
        for slot in &mut out {
            *slot = self.read_f32()?;
        }
        Some(out)
    }

    /// Reads a `#[repr(C)]` `Copy` POD value unaligned from the next `size_of::<T>()` bytes.
    #[inline]
    fn read_pod<T: Copy>(&mut self) -> Option<T> {
        let slice = self.take(size_of::<T>())?;
        read_unaligned_pod::<T>(slice)
    }

    /// Reads `count` `CmdCompHeader` + 16-byte-padded payload ranges into `out` without allocating.
    fn read_comp_ranges_into(&mut self, count: usize, out: &mut Vec<RawCompRange>) -> Option<()> {
        out.clear();
        for _ in 0..count {
            let ch = self.read_pod::<CmdCompHeader>()?;
            let len = ch.byte_len as usize;
            let (start, _) = self.take_range(len)?;
            out.push(RawCompRange {
                handle: ch.comp,
                start,
                len,
                align: ch.align.max(1) as usize,
            });
            // Advance past 16 B alignment padding without rejecting if the final record ended right
            // at `payload_len` (the next header read will fail cleanly if more entries remain).
            let pad = align16(len) - len;
            self.pos = self.pos.checked_add(pad)?;
        }
        Some(())
    }
}

/// Copies a `T: Copy` value out of an arbitrarily aligned byte slice via `MaybeUninit`.
#[inline]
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

    /// Consumes the next record immediately if it is a valid `CmdOpcode::SendMsg` targeting
    /// `expected_handle`, enabling contiguous message batching without re-acquiring resources.
    #[inline]
    fn next_if_send_msg_for(&mut self, expected_handle: HandleId) -> Option<&'a [u8]> {
        let hdr_bytes = self.buf.get(self.offset..self.offset + 16)?;
        let hdr = read_unaligned_pod::<CmdHeader>(hdr_bytes)?;
        if hdr.opcode != CmdOpcode::SendMsg as u8 {
            return None;
        }
        let payload_len = hdr.payload_len as usize;
        let record_total = 16usize.checked_add(align16(payload_len))?;
        let end = self.offset.checked_add(record_total)?;
        if end > self.buf.len() {
            return None;
        }
        let payload = self
            .buf
            .get(self.offset + 16..self.offset + 16 + payload_len)?;
        let mut r = CmdReader::new(payload);
        let (msg_raw, byte_len, ()) = (r.read_u32()?, r.read_u32()?, r.skip(8)?);
        if msg_raw != expected_handle.0 {
            return None;
        }
        let bytes = r.take(byte_len as usize)?;
        self.offset = end;
        Some(bytes)
    }
}

impl<'a> Iterator for CmdRecordIter<'a> {
    type Item = (CmdOpcode, u8, &'a [u8]);

    #[inline]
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
    #[inline]
    fn clear(&mut self) {
        self.0.clear();
    }

    #[inline]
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
    #[inline]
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
// Per-Replay Metadata Cache & Zero-Alloc Scratch Buffers
// ---------------------------------------------------------------------------

#[derive(Copy, Clone)]
struct RawCompRange {
    handle: HandleId,
    start: usize,
    len: usize,
    align: usize,
}

#[derive(Clone)]
struct CachedRequiredComp {
    handle: HandleId,
    comp_id: ComponentId,
    align: usize,
    default_bytes: PodBytes,
}

#[derive(Clone)]
struct CachedCompMeta {
    comp_id: ComponentId,
    size: usize,
    align: usize,
    is_entity_name: bool,
    required_closure: Vec<CachedRequiredComp>,
}

#[derive(Copy, Clone)]
struct CachedMsgMeta {
    size: usize,
    schema_hash: u64,
}

#[derive(Copy, Clone)]
enum PreparedSource {
    Slab { start: usize, len: usize },
    OwnedClosure { comp_idx: usize, req_idx: usize },
}

#[derive(Copy, Clone)]
struct PreparedItem {
    handle: HandleId,
    comp_id: ComponentId,
    align: usize,
    already_on_entity: bool,
    source: PreparedSource,
}

enum BatchColData {
    Column {
        start: usize,
        stride: usize,
        zero_copy: bool,
    },
    Default(AlignedPodBuf),
}

struct BatchColumnPlan {
    handle: HandleId,
    comp_id: ComponentId,
    align: usize,
    is_entity_name: bool,
    data: BatchColData,
}

/// Host resource caching a reusable [`ReplayContext`] across `apply_deferred` / one-shot replays
/// so metadata LUTs (`comp_cache`, `msg_cache`, `event_cache`) and scratch buffers stay warm with
/// zero per-frame heap allocations.
#[derive(Resource, Default)]
pub(crate) struct CachedReplayContext(Option<ReplayContext>);

/// Replay-pass cache and reusable scratch buffers eliminating per-command heap allocations.
struct ReplayContext {
    cached_registry_revision: u64,
    cached_registry_len: usize,
    comp_cache: Vec<Option<CachedCompMeta>>,
    msg_cache: Vec<Option<CachedMsgMeta>>,
    event_cache: Vec<Option<usize>>,
    entity_name_handle: HandleId,
    app_exit_handle: HandleId,
    #[cfg_attr(not(feature = "bevy_audio"), allow(dead_code))]
    play_sound_handle: HandleId,
    child_of_handle: HandleId,
    exported: Arc<Vec<Option<ExportedEntryFn>>>,
    has_on_add: bool,
    has_on_remove: bool,
    has_entity_observers: bool,
    has_relation_edges: bool,
    current_mod_id: Option<ModId>,
    temp_slots: TempSlots,
    raw_comps: Vec<RawCompRange>,
    prepared: Vec<PreparedItem>,
    comp_ids: Vec<ComponentId>,
    ptr_slots: Vec<NonNull<u8>>,
    fast_batch_cols: Vec<(NonNull<u8>, usize)>,
    aligned_bufs: Vec<AlignedPodBuf>,
    batch_cols: Vec<BatchColumnPlan>,
    despawn_handles: Vec<HandleId>,
    matched_obs: Vec<Arc<CompiledObserver>>,
    observer_cmd_slab: OwnedCmdSlab,
    observer_worker_scratch: WorkerScratch,
    observer_slabs: Vec<OwnedCmdSlab>,
    wave_vec_pool: Vec<Vec<OwnedCmdSlab>>,
    wave_queue: VecDeque<(Vec<OwnedCmdSlab>, usize)>,
}

// SAFETY: Transient raw pointers (`ptr_slots`, `fast_batch_cols`, `aligned_bufs`, `batch_cols`)
// are always cleared before `ReplayContext` is stored back into `CachedReplayContext`; only
// owned buffers (`Vec` capacities, `OwnedCmdSlab`, `Arc` snapshots) persist across ticks.
unsafe impl Send for ReplayContext {}
// SAFETY: Accessed exclusively through `&mut CachedReplayContext` on `&mut World`.
unsafe impl Sync for ReplayContext {}

impl ReplayContext {
    fn new(world: &World) -> Self {
        let mut ctx = Self {
            cached_registry_revision: u64::MAX,
            cached_registry_len: usize::MAX,
            comp_cache: Vec::new(),
            msg_cache: Vec::new(),
            event_cache: Vec::new(),
            entity_name_handle: HandleId::INVALID,
            app_exit_handle: HandleId::INVALID,
            play_sound_handle: HandleId::INVALID,
            child_of_handle: HandleId::INVALID,
            exported: Arc::default(),
            has_on_add: false,
            has_on_remove: false,
            has_entity_observers: false,
            has_relation_edges: false,
            current_mod_id: None,
            temp_slots: TempSlots::default(),
            raw_comps: Vec::new(),
            prepared: Vec::new(),
            comp_ids: Vec::new(),
            ptr_slots: Vec::new(),
            fast_batch_cols: Vec::new(),
            aligned_bufs: Vec::new(),
            batch_cols: Vec::new(),
            despawn_handles: Vec::new(),
            matched_obs: Vec::new(),
            observer_cmd_slab: OwnedCmdSlab::empty(),
            observer_worker_scratch: WorkerScratch::default(),
            observer_slabs: Vec::new(),
            wave_vec_pool: Vec::new(),
            wave_queue: VecDeque::new(),
        };
        ctx.sync_with_world(world);
        ctx
    }

    /// Synchronizes cached handles and observer/relation fast-path flags with `world`, preserving
    /// all metadata LUT entries whenever the host registry has not changed.
    #[inline]
    fn sync_with_world(&mut self, world: &World) {
        let rev = world
            .get_resource::<KalpaRegistryRevision>()
            .map_or(u64::MAX - 1, |r| r.0);
        let reg = world.get_resource::<KalpaHostRegistry>();
        let reg_len = reg.map_or(0, |r| r.entries().len());
        if self.cached_registry_revision != rev || self.cached_registry_len != reg_len {
            self.cached_registry_revision = rev;
            self.cached_registry_len = reg_len;
            self.comp_cache.clear();
            self.msg_cache.clear();
            self.event_cache.clear();
            self.observer_worker_scratch.clear_query_cache();
            if let Some(reg) = reg {
                self.entity_name_handle = reg.entity_name_handle;
                self.app_exit_handle = reg.app_exit_handle;
                self.play_sound_handle = reg.play_sound_handle;
                self.child_of_handle = reg.child_of_handle;
                self.exported = reg.exported_snapshot();
            } else {
                self.entity_name_handle = HandleId::INVALID;
                self.app_exit_handle = HandleId::INVALID;
                self.play_sound_handle = HandleId::INVALID;
                self.child_of_handle = HandleId::INVALID;
                self.exported = Arc::default();
            }
        }
        self.refresh_observer_flags(world);
        self.has_relation_edges = world
            .get_resource::<RelationEdges>()
            .is_some_and(|e| !e.is_empty());
    }

    /// Clears transient pointer/slab scratch vectors before caching `self` back on `World`.
    #[inline]
    fn clear_transient(&mut self) {
        self.current_mod_id = None;
        self.temp_slots.clear();
        self.raw_comps.clear();
        self.prepared.clear();
        self.comp_ids.clear();
        self.ptr_slots.clear();
        self.fast_batch_cols.clear();
        self.aligned_bufs.clear();
        self.batch_cols.clear();
        self.despawn_handles.clear();
        self.matched_obs.clear();
        self.observer_slabs.clear();
        self.wave_queue.clear();
    }

    #[inline]
    fn refresh_observer_flags(&mut self, world: &World) {
        if let Some(rt) = world.get_resource::<KalpaRuntimeState>() {
            self.has_on_add = rt.has_lifecycle_observers(OBS_FLAG_ON_ADD);
            self.has_on_remove = rt.has_lifecycle_observers(OBS_FLAG_ON_REMOVE);
            self.has_entity_observers = rt.has_entity_observers();
        } else {
            self.has_on_add = false;
            self.has_on_remove = false;
            self.has_entity_observers = false;
        }
    }

    /// Resolves and caches expected payload byte size for event `handle`.
    #[inline]
    fn event_size(&mut self, world: &World, handle: HandleId) -> Option<usize> {
        let idx = handle.0 as usize;
        if let Some(Some(sz)) = self.event_cache.get(idx) {
            return Some(*sz);
        }
        let reg = world.get_resource::<KalpaHostRegistry>()?;
        let sz = reg
            .get(handle)
            .filter(|e| e.kind == HandleKind::Event)
            .map(|e| e.size)?;
        if self.event_cache.len() <= idx {
            self.event_cache.resize(idx + 1, None);
        }
        self.event_cache[idx] = Some(sz);
        Some(sz)
    }

    /// Resolves and caches component metadata for `handle` once per replay pass.
    #[inline]
    fn ensure_comp_meta(&mut self, world: &World, handle: HandleId) -> Result<usize, KalpaResult> {
        let idx = handle.0 as usize;
        if let Some(Some(_)) = self.comp_cache.get(idx) {
            return Ok(idx);
        }
        let reg = world
            .get_resource::<KalpaHostRegistry>()
            .ok_or(KalpaResult::ERR_NOT_FOUND)?;
        let entry = reg.get(handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if entry.kind != HandleKind::Component || entry.readonly {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        let comp_id = entry.comp_id.ok_or(KalpaResult::ERR_NOT_FOUND)?;
        let closure_handles = reg.required_closure(handle);
        let mut required_closure = Vec::with_capacity(closure_handles.len());
        for &req_h in closure_handles {
            let Some(req_entry) = reg.get(req_h) else {
                continue;
            };
            if req_entry.readonly {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            let Some(req_cid) = req_entry.comp_id else {
                continue;
            };
            let Some(def_bytes) = reg.default_bytes_for(req_h) else {
                continue;
            };
            required_closure.push(CachedRequiredComp {
                handle: req_h,
                comp_id: req_cid,
                align: req_entry.align.max(1),
                default_bytes: def_bytes,
            });
        }
        if self.comp_cache.len() <= idx {
            self.comp_cache.resize(idx + 1, None);
        }
        self.comp_cache[idx] = Some(CachedCompMeta {
            comp_id,
            size: entry.size,
            align: entry.align.max(1),
            is_entity_name: handle == reg.entity_name_handle,
            required_closure,
        });
        Ok(idx)
    }

    /// Resolves and caches message metadata for `handle` once per replay pass.
    #[inline]
    fn msg_meta(&mut self, world: &World, handle: HandleId) -> Option<CachedMsgMeta> {
        let idx = handle.0 as usize;
        if let Some(Some(cached)) = self.msg_cache.get(idx) {
            return Some(*cached);
        }
        let reg = world.get_resource::<KalpaHostRegistry>()?;
        let entry = reg.get(handle).filter(|e| e.kind == HandleKind::Message)?;
        let meta = CachedMsgMeta {
            size: entry.size,
            schema_hash: entry.schema_hash,
        };
        if self.msg_cache.len() <= idx {
            self.msg_cache.resize(idx + 1, None);
        }
        self.msg_cache[idx] = Some(meta);
        Some(meta)
    }
}

// ---------------------------------------------------------------------------
// Single-Move Component Insertion & EntityName Sync
// ---------------------------------------------------------------------------

/// Creates an [`OwningPtr`] directly from a POD byte slice known to be aligned and non-dropping.
///
/// # Safety
/// - `slice` MUST be properly aligned for the target component (`slice.is_empty()` uses dangling)
///   and valid for the component's byte size (`drop = None`).
#[inline]
unsafe fn pod_slice_owning_ptr(slice: &[u8]) -> OwningPtr<'_> {
    let nn = if slice.is_empty() {
        NonNull::<u8>::dangling()
    } else {
        // SAFETY: `slice.as_ptr()` is non-null, aligned per caller contract, and valid for reading.
        unsafe { NonNull::new_unchecked(slice.as_ptr().cast_mut()) }
    };
    // SAFETY: `nn` points to valid POD bytes matching the target `ComponentId`'s layout.
    unsafe { OwningPtr::new(nn) }
}

/// Extracts a UTF-8 entity name when `handle` matches `EntityName`.
fn extract_entity_name(
    handle: HandleId,
    entity_name_handle: HandleId,
    bytes: &[u8],
) -> Option<InlineStr<64>> {
    if handle == entity_name_handle && bytes.len() == size_of::<InlineStr<64>>() {
        read_unaligned_pod::<InlineStr<64>>(bytes)
    } else {
        None
    }
}

/// Immediately mirrors `EntityName` into Bevy's [`Name`] on spawn/insert (avoiding a 1-frame delay).
fn sync_bevy_name(world: &mut World, entity: Entity, name: Option<InlineStr<64>>, overwrite: bool) {
    if let Some(inline) = name
        && let Ok(mut em) = world.get_entity_mut(entity)
        && (overwrite || !em.contains::<Name>())
    {
        em.insert(Name::new(inline.as_str().to_owned()));
    }
}

/// Resolves explicit components + cached `required_comps` into `ctx.prepared` without heap churn.
fn prepare_components_into(
    world: &World,
    ctx: &mut ReplayContext,
    payload: &[u8],
    existing_entity: Option<Entity>,
) -> Result<Option<InlineStr<64>>, KalpaResult> {
    ctx.prepared.clear();
    let mut synced_name: Option<InlineStr<64>> = None;
    let ent_ref = existing_entity.and_then(|e| world.get_entity(e).ok());

    for idx in 0..ctx.raw_comps.len() {
        let raw = ctx.raw_comps[idx];
        let bytes = payload
            .get(raw.start..raw.start + raw.len)
            .ok_or(KalpaResult::ERR_INVALID_ARG)?;
        let cache_idx = ctx.ensure_comp_meta(world, raw.handle)?;
        let meta = ctx.comp_cache[cache_idx]
            .as_ref()
            .ok_or(KalpaResult::ERR_NOT_FOUND)?;
        if bytes.len() != meta.size {
            return Err(KalpaResult::ERR_SCHEMA_MISMATCH);
        }
        if ctx.prepared.iter().any(|p| p.handle == raw.handle) {
            continue;
        }
        if meta.is_entity_name {
            synced_name = extract_entity_name(raw.handle, ctx.entity_name_handle, bytes);
        }
        let already = ctx.has_on_add
            && ent_ref
                .as_ref()
                .is_some_and(|er| er.contains_id(meta.comp_id));
        ctx.prepared.push(PreparedItem {
            handle: raw.handle,
            comp_id: meta.comp_id,
            align: meta.align.max(raw.align).max(1),
            already_on_entity: already,
            source: PreparedSource::Slab {
                start: raw.start,
                len: raw.len,
            },
        });
    }

    // Expand transitive `required_comps` from cache into the same batch for 1 archetype move.
    for idx in 0..ctx.raw_comps.len() {
        let handle = ctx.raw_comps[idx].handle;
        let cache_idx = handle.0 as usize;
        let req_len = ctx
            .comp_cache
            .get(cache_idx)
            .and_then(|m| m.as_ref())
            .map_or(0, |m| m.required_closure.len());
        for req_idx in 0..req_len {
            let (req_handle, req_comp_id, req_align) = {
                let Some(meta) = ctx.comp_cache[cache_idx].as_ref() else {
                    continue;
                };
                let r = &meta.required_closure[req_idx];
                (r.handle, r.comp_id, r.align)
            };
            if ctx.prepared.iter().any(|p| p.handle == req_handle) {
                continue;
            }
            if ent_ref
                .as_ref()
                .is_some_and(|er| er.contains_id(req_comp_id))
            {
                continue;
            }
            ctx.prepared.push(PreparedItem {
                handle: req_handle,
                comp_id: req_comp_id,
                align: req_align,
                already_on_entity: false,
                source: PreparedSource::OwnedClosure {
                    comp_idx: cache_idx,
                    req_idx,
                },
            });
        }
    }

    // Sort by ComponentId when small/multi-component to maximize Bevy's bundle-cache hit rate.
    if ctx.prepared.len() > 1 {
        ctx.prepared.sort_unstable_by_key(|p| p.comp_id);
    }

    Ok(synced_name)
}

/// Inserts all `ctx.prepared` components into `entity` in a single `insert_by_id` / `insert_by_ids`
/// move using `ctx`'s reusable buffers (zero per-call `Vec` allocations).
fn insert_prepared_ctx(
    world: &mut World,
    ctx: &mut ReplayContext,
    entity: Entity,
    payload: &[u8],
) -> Result<(), KalpaResult> {
    if ctx.prepared.is_empty() {
        return Ok(());
    }
    ctx.comp_ids.clear();
    ctx.ptr_slots.clear();
    ctx.aligned_bufs.clear();

    for i in 0..ctx.prepared.len() {
        let item = ctx.prepared[i];
        ctx.comp_ids.push(item.comp_id);
        match item.source {
            PreparedSource::Slab { start, len } => {
                let slice = payload
                    .get(start..start + len)
                    .ok_or(KalpaResult::ERR_INVALID_ARG)?;
                if item.align <= MAX_POD_STACK_ALIGN
                    && (slice.is_empty() || (slice.as_ptr() as usize).is_multiple_of(item.align))
                {
                    let nn = if slice.is_empty() {
                        NonNull::<u8>::dangling()
                    } else {
                        // SAFETY: `slice.as_ptr()` is non-null, aligned to `item.align <= 16`, and
                        // valid inside the live `CmdBuf` slab for the duration of `insert_by_ids`.
                        unsafe { NonNull::new_unchecked(slice.as_ptr().cast_mut()) }
                    };
                    ctx.ptr_slots.push(nn);
                } else {
                    let mut buf = AlignedPodBuf::from_slice(slice, item.align)?;
                    let nn = NonNull::from_ptr_nonnull(buf.owning_ptr().as_ptr());
                    ctx.ptr_slots.push(nn);
                    ctx.aligned_bufs.push(buf);
                }
            }
            PreparedSource::OwnedClosure { comp_idx, req_idx } => {
                let pod = &ctx.comp_cache[comp_idx]
                    .as_ref()
                    .ok_or(KalpaResult::ERR_NOT_FOUND)?
                    .required_closure[req_idx]
                    .default_bytes;
                let mut buf = AlignedPodBuf::from_pod(pod.as_slice(), item.align)?;
                let nn = NonNull::from_ptr_nonnull(buf.owning_ptr().as_ptr());
                ctx.ptr_slots.push(nn);
                ctx.aligned_bufs.push(buf);
            }
        }
    }

    let mut em = world
        .get_entity_mut(entity)
        .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;
    if ctx.comp_ids.len() == 1 {
        // SAFETY: `ctx.comp_ids[0]` is registered in `world` and `ctx.ptr_slots[0]` points to
        // aligned, valid POD bytes (`drop = None`) matching its layout.
        unsafe { em.insert_by_id(ctx.comp_ids[0], OwningPtr::new(ctx.ptr_slots[0])) };
    } else {
        // SAFETY: Every `ComponentId` in `ctx.comp_ids` was registered in `world`, and every paired
        // `OwningPtr` is aligned and sized to match that `ComponentId`'s POD layout.
        unsafe {
            em.insert_by_ids(
                &ctx.comp_ids,
                ctx.ptr_slots.iter().map(|&nn| OwningPtr::new(nn)),
            )
        };
    }
    Ok(())
}

trait NonNullExt {
    fn from_ptr_nonnull(p: *mut u8) -> Self;
}

impl NonNullExt for NonNull<u8> {
    #[inline]
    fn from_ptr_nonnull(p: *mut u8) -> Self {
        // SAFETY: Caller only passes non-null pointers derived from `OwningPtr` / `AlignedPodBuf`.
        unsafe { NonNull::new_unchecked(p) }
    }
}

// ---------------------------------------------------------------------------
// Top-Level Replay Entry Points & Per-Opcode Handlers
// ---------------------------------------------------------------------------

/// Borrows or creates the cached [`ReplayContext`] on `world` and synchronizes its fast-path flags.
#[inline]
fn take_replay_ctx(world: &mut World) -> ReplayContext {
    let existing = world
        .get_resource_mut::<CachedReplayContext>()
        .and_then(|mut cache| cache.0.take());
    match existing {
        Some(mut ctx) => {
            ctx.sync_with_world(world);
            ctx
        }
        None => ReplayContext::new(world),
    }
}

/// Clears transient pointers and returns `ctx` to [`CachedReplayContext`] for steady-state reuse.
#[inline]
fn restore_replay_ctx(world: &mut World, mut ctx: ReplayContext) {
    ctx.clear_transient();
    if let Some(mut cache) = world.get_resource_mut::<CachedReplayContext>() {
        cache.0 = Some(ctx);
    }
}

/// Replays one or more owned worker `CmdBuf` slabs with FIFO breadth-first observer waves
/// capped at `MAX_OBSERVER_DEPTH = 16`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn replay_cmd_slabs(world: &mut World, slabs: Vec<OwnedCmdSlab>, depth: usize) {
    if slabs.is_empty() || slabs.iter().all(|s| s.cursor == 0) {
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
    let mut ctx = take_replay_ctx(world);
    ctx.wave_queue.push_back((slabs, depth));
    drain_wave_queue(world, &mut ctx);
    restore_replay_ctx(world, ctx);
}

/// Replays a slice of worker `CmdBuf` slabs without taking ownership of the caller's slab storage,
/// draining all subsequent observer waves in strict FIFO breadth-first order.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn replay_cmd_slabs_slice(world: &mut World, slabs: &[OwnedCmdSlab], depth: usize) {
    if slabs.is_empty() || slabs.iter().all(|s| s.cursor == 0) {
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

    let mut ctx = take_replay_ctx(world);
    replay_slab_slice_at_depth(world, &mut ctx, slabs, depth);
    drain_wave_queue(world, &mut ctx);
    restore_replay_ctx(world, ctx);
}

/// Replays a single wave of slabs at `depth`, pushing any triggered observer slabs into `ctx.wave_queue`
/// at `depth + 1`.
fn replay_slab_slice_at_depth(
    world: &mut World,
    ctx: &mut ReplayContext,
    slabs: &[OwnedCmdSlab],
    depth: usize,
) {
    for slab in slabs {
        let buf = slab.as_written_slice();
        if buf.is_empty() {
            continue;
        }
        ctx.current_mod_id = slab.issuer_mod_id;
        ctx.temp_slots.clear();
        let mut records = CmdRecordIter::new(buf);
        while let Some((opcode, flags, payload)) = records.next() {
            if opcode == CmdOpcode::SendMsg {
                replay_send_msg_coalesced(world, ctx, payload, &mut records);
            } else {
                replay_one_cmd(world, ctx, opcode, flags, payload, depth);
            }
        }
    }
}

/// Drains `ctx.wave_queue` in strict FIFO breadth-first order up to `MAX_OBSERVER_DEPTH`.
fn drain_wave_queue(world: &mut World, ctx: &mut ReplayContext) {
    while let Some((mut wave_slabs, wave_depth)) = ctx.wave_queue.pop_front() {
        if wave_depth > MAX_OBSERVER_DEPTH {
            tracing::error!(
                depth = wave_depth,
                max = MAX_OBSERVER_DEPTH,
                "kalpa: observer cascade exceeded MAX_OBSERVER_DEPTH; aborting nested CmdBuf replay"
            );
        } else {
            replay_slab_slice_at_depth(world, ctx, &wave_slabs, wave_depth);
        }
        for mut slab in wave_slabs.drain(..) {
            slab.clear_keep_cap();
            if slab.cap() > ctx.observer_cmd_slab.cap() {
                ctx.observer_cmd_slab = slab;
            }
        }
        if ctx.wave_vec_pool.len() < 8 {
            ctx.wave_vec_pool.push(wave_slabs);
        }
    }
}

/// Triggers registered Kratu `entity event` observers for `(event_name, target)` with raw POD
/// `payload` bytes, optionally bubbling up `ChildOf` ancestors unless `OBS_CTX_STOP_PROPAGATE`
/// is set, and drains emitted observer commands through the FIFO breadth-first wave queue.
///
/// Returns `true` if any observer halted propagation via `OBS_CTX_STOP_PROPAGATE`.
pub(crate) fn trigger_kalpa_entity_event_bytes_impl(
    world: &mut World,
    event_name: &str,
    target: Entity,
    payload: &[u8],
    bubble: bool,
) -> bool {
    let ev_ptr = if payload.is_empty() {
        ptr::null()
    } else {
        payload.as_ptr()
    };
    // SAFETY: `ev_ptr` is null (when empty) or valid for `payload.len()` readable bytes.
    unsafe { trigger_kalpa_entity_event_raw(world, event_name, target, ev_ptr, payload.len(), bubble) }
}

/// Shared internal entry point dispatching `(ev_ptr, ev_len)` to `event_name` observers on `target`.
///
/// # Safety
/// - `ev_ptr` MUST be null when `ev_len == 0` or point to `ev_len` readable bytes.
unsafe fn trigger_kalpa_entity_event_raw(
    world: &mut World,
    event_name: &str,
    target: Entity,
    ev_ptr: *const u8,
    ev_len: usize,
    bubble: bool,
) -> bool {
    if !world.entities().contains(target) {
        return false;
    }
    let Some(event_handle) = world.get_resource::<KalpaHostRegistry>().and_then(|reg| {
        let h = reg.lookup_by_name(HandleKind::Event, event_name)?;
        let entry = reg.get(h)?;
        if entry.size != ev_len {
            return None;
        }
        Some(h)
    }) else {
        return false;
    };

    let mut ctx = take_replay_ctx(world);
    // SAFETY: Caller guarantees `(ev_ptr, ev_len)` validity across observer execution.
    let stopped = unsafe {
        dispatch_entity_event_with_ctx(
            world,
            &mut ctx,
            event_handle,
            Some(target),
            ev_ptr,
            ev_len,
            0,
            bubble,
        )
    };
    drain_wave_queue(world, &mut ctx);
    restore_replay_ctx(world, ctx);
    stopped
}

/// Dispatches `event_handle` on `target` (or global if `None`), optionally bubbling along
/// `ChildOf` ancestors for up to 256 hops unless `OBS_CTX_STOP_PROPAGATE` is set.
///
/// # Safety
/// - `ev_ptr` MUST be null when `ev_len == 0` or readable for `ev_len` bytes.
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_entity_event_with_ctx(
    world: &mut World,
    ctx: &mut ReplayContext,
    event_handle: HandleId,
    target: Option<Entity>,
    ev_ptr: *const u8,
    ev_len: usize,
    depth: usize,
    bubble: bool,
) -> bool {
    let mut cur = target;
    let max_hops = if bubble && cur.is_some() { 256 } else { 1 };
    let mut stopped = false;

    for hop in 0..max_hops {
        let cur_bits = cur.map_or(EntityBits::INVALID, |e| EntityBits(e.to_bits()));
        if let Some(rt) = world.get_resource::<KalpaRuntimeState>() {
            if hop == 0 {
                rt.matching_observers_into(event_handle, 0, cur_bits, &mut ctx.matched_obs);
            } else {
                rt.matching_entity_observers_into(event_handle, cur_bits, &mut ctx.matched_obs);
            }
        } else {
            ctx.matched_obs.clear();
        }
        if !ctx.matched_obs.is_empty() {
            // SAFETY: Caller upholds `(ev_ptr, ev_len)` readability.
            if unsafe {
                run_matched_observers_raw(world, ctx, cur_bits, ev_ptr, ev_len, depth)
            } {
                stopped = true;
                break;
            }
        }
        if !bubble {
            break;
        }
        cur = cur.and_then(|e| {
            world
                .get_entity(e)
                .ok()
                .and_then(|er| er.get::<ChildOf>().map(ChildOf::parent))
        });
        if cur.is_none() {
            break;
        }
    }
    stopped
}

/// Triggers registered Kratu `entity event` observers for `(event_name, target)` with POD `payload`
/// and drains emitted observer commands through the FIFO breadth-first wave queue.
pub(crate) fn trigger_kalpa_entity_event_impl<T: Copy + Send + Sync + 'static>(
    world: &mut World,
    event_name: &str,
    target: Entity,
    payload: &T,
) {
    let ev_ptr = if size_of::<T>() == 0 {
        ptr::null()
    } else {
        ptr::from_ref(payload).cast::<u8>()
    };
    // SAFETY: `ev_ptr` is null (when ZST) or points to `payload` for the duration of this call.
    unsafe {
        let _ = trigger_kalpa_entity_event_raw(
            world,
            event_name,
            target,
            ev_ptr,
            size_of::<T>(),
            false,
        );
    }
}

/// Dispatches one decoded `CmdOpcode` record against `world` and `ctx`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_one_cmd(
    world: &mut World,
    ctx: &mut ReplayContext,
    opcode: CmdOpcode,
    flags: u8,
    payload: &[u8],
    depth: usize,
) {
    match opcode {
        CmdOpcode::Spawn => replay_spawn(world, ctx, flags, payload, depth),
        CmdOpcode::SpawnBatch => replay_spawn_batch(world, ctx, payload, depth),
        CmdOpcode::Despawn => replay_despawn(world, ctx, flags, payload, depth),
        CmdOpcode::Insert => replay_insert(world, ctx, flags, payload, depth),
        CmdOpcode::Remove => replay_remove(world, ctx, flags, payload, depth),
        CmdOpcode::InsertRes => replay_insert_res(world, payload),
        CmdOpcode::RemoveRes => replay_remove_res(world, payload),
        CmdOpcode::SetState => replay_set_state(world, flags, payload),
        CmdOpcode::Trigger => replay_trigger(world, ctx, flags, payload, depth),
        CmdOpcode::SendMsg => replay_send_msg(world, ctx, payload),
        CmdOpcode::Observe => replay_observe(world, ctx, payload),
        CmdOpcode::AddRelation => replay_relation(world, ctx, payload, true),
        CmdOpcode::RemoveRelation => replay_relation(world, ctx, payload, false),
        CmdOpcode::DebugGizmo => replay_debug_gizmo(world, payload),
    }
}

/// Replays `CmdOpcode::Spawn`: spawns an entity, optionally attaches `ChildOf`, inserts
/// components + `required_comps` in one move, records `temp_slot`, and fires `on add` observers.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_spawn(
    world: &mut World,
    ctx: &mut ReplayContext,
    parent_kind: u8,
    payload: &[u8],
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(parent_ref), Some(temp_slot), Some(comp_count)) =
        (r.read_u64(), r.read_u32(), r.read_u32())
    else {
        return;
    };
    if r.read_comp_ranges_into(comp_count as usize, &mut ctx.raw_comps)
        .is_none()
    {
        tracing::error!("kalpa: malformed Spawn CmdBuf record");
        return;
    }

    let parent_entity = if parent_kind == ENTITY_REF_ROOT {
        None
    } else {
        ctx.temp_slots.resolve(parent_kind, parent_ref)
    };

    let Ok(synced_name) = prepare_components_into(world, ctx, payload, None) else {
        return;
    };

    let entity = world.spawn_empty().id();
    if let Some(parent) = parent_entity
        && world.entities().contains(parent)
        && let Ok(mut em) = world.get_entity_mut(entity)
    {
        em.insert(ChildOf(parent));
    }
    if insert_prepared_ctx(world, ctx, entity, payload).is_err() {
        world.despawn(entity);
        return;
    }
    sync_bevy_name(world, entity, synced_name, false);
    ctx.temp_slots.set(temp_slot, entity);

    if ctx.has_on_add {
        for i in 0..ctx.prepared.len() {
            let h = ctx.prepared[i].handle;
            fire_lifecycle_observers(world, ctx, h, OBS_FLAG_ON_ADD, entity, depth);
        }
    }
}

/// Replays `CmdOpcode::SpawnBatch`: spawns `count` entities from columnar component slices with
/// pre-sorted `ComponentId`s and zero per-row heap allocations.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_spawn_batch(world: &mut World, ctx: &mut ReplayContext, payload: &[u8], depth: usize) {
    let mut r = CmdReader::new(payload);
    let (Some(count), Some(comp_count), Some(())) = (r.read_u32(), r.read_u32(), r.skip(8)) else {
        return;
    };
    let count = count as usize;
    if r.read_comp_ranges_into(comp_count as usize, &mut ctx.raw_comps)
        .is_none()
    {
        tracing::error!("kalpa: malformed SpawnBatch CmdBuf record");
        return;
    }
    if count == 0 {
        return;
    }

    ctx.batch_cols.clear();
    for idx in 0..ctx.raw_comps.len() {
        let raw = ctx.raw_comps[idx];
        let Ok(cache_idx) = ctx.ensure_comp_meta(world, raw.handle) else {
            return;
        };
        let Some(meta) = ctx.comp_cache[cache_idx].as_ref() else {
            return;
        };
        let Some(expected) = count.checked_mul(meta.size) else {
            return;
        };
        if raw.len != expected {
            return;
        }
        if ctx.batch_cols.iter().any(|c| c.handle == raw.handle) {
            continue;
        }
        let align = meta.align.max(raw.align).max(1);
        let Some(slice) = payload.get(raw.start..raw.start + raw.len) else {
            return;
        };
        let zero_copy = align <= MAX_POD_STACK_ALIGN
            && (meta.size == 0
                || ((slice.as_ptr() as usize).is_multiple_of(align)
                    && meta.size.is_multiple_of(align)));
        ctx.batch_cols.push(BatchColumnPlan {
            handle: raw.handle,
            comp_id: meta.comp_id,
            align,
            is_entity_name: meta.is_entity_name,
            data: BatchColData::Column {
                start: raw.start,
                stride: meta.size,
                zero_copy,
            },
        });
    }

    // Expand cached transitive `required_comps` ONCE for the entire batch.
    for idx in 0..ctx.raw_comps.len() {
        let handle = ctx.raw_comps[idx].handle;
        let cache_idx = handle.0 as usize;
        let req_len = ctx
            .comp_cache
            .get(cache_idx)
            .and_then(|m| m.as_ref())
            .map_or(0, |m| m.required_closure.len());
        for req_idx in 0..req_len {
            let Some(meta) = ctx.comp_cache[cache_idx].as_ref() else {
                continue;
            };
            let req = &meta.required_closure[req_idx];
            if ctx.batch_cols.iter().any(|c| c.handle == req.handle) {
                continue;
            }
            let Ok(def_buf) = AlignedPodBuf::from_pod(req.default_bytes.as_slice(), req.align)
            else {
                return;
            };
            ctx.batch_cols.push(BatchColumnPlan {
                handle: req.handle,
                comp_id: req.comp_id,
                align: req.align,
                is_entity_name: req.handle == ctx.entity_name_handle,
                data: BatchColData::Default(def_buf),
            });
        }
    }

    // Sort columns once by `ComponentId` so every `insert_by_ids` hits Bevy's sorted bundle cache.
    if ctx.batch_cols.len() > 1 {
        ctx.batch_cols.sort_unstable_by_key(|c| c.comp_id);
    }

    ctx.comp_ids.clear();
    let mut has_entity_name = false;
    let mut all_fast = true;
    for col in &ctx.batch_cols {
        ctx.comp_ids.push(col.comp_id);
        has_entity_name |= col.is_entity_name;
        if let BatchColData::Column { zero_copy, .. } = col.data
            && !zero_copy
        {
            all_fast = false;
        }
    }

    // Fast path: all columns are zero-copy (align <= 16) or cached defaults, with no `EntityName`
    // mirroring and no `on add` lifecycle observers. Pre-compute `(base_ptr, stride)` once so the
    // `0..count` loop avoids per-row `Vec` clearing, slice bounds checks, and enum matching.
    if all_fast && !has_entity_name && !ctx.has_on_add {
        if ctx.comp_ids.len() > 1 {
            let _ = world.register_dynamic_bundle(&ctx.comp_ids);
        }
        ctx.fast_batch_cols.clear();
        for col in &mut ctx.batch_cols {
            match &mut col.data {
                BatchColData::Column { start, stride, .. } => {
                    let base = if *stride == 0 {
                        NonNull::<u8>::dangling()
                    } else {
                        // SAFETY: `raw.start + count * stride <= payload.len()` was validated above
                        // and `zero_copy` proved `payload.as_ptr().add(start)` is aligned to `col.align`.
                        unsafe { NonNull::new_unchecked(payload.as_ptr().add(*start).cast_mut()) }
                    };
                    ctx.fast_batch_cols.push((base, *stride));
                }
                BatchColData::Default(def_buf) => {
                    let base = NonNull::from_ptr_nonnull(def_buf.owning_ptr().as_ptr());
                    ctx.fast_batch_cols.push((base, 0));
                }
            }
        }
        if ctx.comp_ids.len() == 1 {
            let cid = ctx.comp_ids[0];
            let (base, stride) = ctx.fast_batch_cols[0];
            for row in 0..count {
                let mut em = world.spawn_empty();
                // SAFETY: `row < count`, so `row * stride < raw.len`, `base + row * stride` is
                // aligned to `col.align` and valid for `stride` POD bytes (`drop = None`).
                let ptr = unsafe { NonNull::new_unchecked(base.as_ptr().add(row * stride)) };
                // SAFETY: `cid` is registered in `world` and `ptr` holds valid POD bytes.
                unsafe { em.insert_by_id(cid, OwningPtr::new(ptr)) };
            }
        } else {
            let comp_ids = &ctx.comp_ids;
            let fast_cols = &ctx.fast_batch_cols;
            for row in 0..count {
                let mut em = world.spawn_empty();
                // SAFETY: Every `ComponentId` in `comp_ids` is registered in `world`, and every
                // `base + row * stride` points to valid, aligned POD bytes (`drop = None`).
                unsafe {
                    em.insert_by_ids(
                        comp_ids,
                        fast_cols.iter().map(|&(base, stride)| {
                            OwningPtr::new(NonNull::new_unchecked(base.as_ptr().add(row * stride)))
                        }),
                    );
                }
            }
        }
        ctx.fast_batch_cols.clear();
        return;
    }

    let mut batch_cols = core::mem::take(&mut ctx.batch_cols);
    let comp_ids = core::mem::take(&mut ctx.comp_ids);
    let mut ptr_slots = core::mem::take(&mut ctx.ptr_slots);
    let mut aligned_bufs = core::mem::take(&mut ctx.aligned_bufs);

    for row in 0..count {
        ptr_slots.clear();
        aligned_bufs.clear();
        let mut synced_name: Option<InlineStr<64>> = None;

        for col in &mut batch_cols {
            match &mut col.data {
                BatchColData::Column {
                    start,
                    stride,
                    zero_copy,
                } => {
                    let row_start = *start + row * *stride;
                    let row_bytes = &payload[row_start..row_start + *stride];
                    if has_entity_name && col.is_entity_name {
                        synced_name =
                            extract_entity_name(col.handle, ctx.entity_name_handle, row_bytes);
                    }
                    if *zero_copy {
                        let nn = if row_bytes.is_empty() {
                            NonNull::<u8>::dangling()
                        } else {
                            // SAFETY: `zero_copy` proved `row_bytes.as_ptr()` is aligned to
                            // `col.align <= 16` and valid for `stride` POD bytes.
                            unsafe { NonNull::new_unchecked(row_bytes.as_ptr().cast_mut()) }
                        };
                        ptr_slots.push(nn);
                    } else {
                        let Ok(mut buf) = AlignedPodBuf::from_slice(row_bytes, col.align) else {
                            ctx.batch_cols = batch_cols;
                            ctx.comp_ids = comp_ids;
                            ctx.ptr_slots = ptr_slots;
                            ctx.aligned_bufs = aligned_bufs;
                            return;
                        };
                        ptr_slots.push(NonNull::from_ptr_nonnull(buf.owning_ptr().as_ptr()));
                        aligned_bufs.push(buf);
                    }
                }
                BatchColData::Default(def_buf) => {
                    ptr_slots.push(NonNull::from_ptr_nonnull(def_buf.owning_ptr().as_ptr()));
                }
            }
        }

        let mut em = world.spawn_empty();
        let entity = em.id();
        if comp_ids.len() == 1 {
            // SAFETY: `comp_ids[0]` is registered and `ptr_slots[0]` holds valid POD bytes (`drop = None`).
            unsafe { em.insert_by_id(comp_ids[0], OwningPtr::new(ptr_slots[0])) };
        } else {
            // SAFETY: `comp_ids` are registered and `ptr_slots` hold valid POD bytes (`drop = None`).
            unsafe {
                em.insert_by_ids(&comp_ids, ptr_slots.iter().map(|&nn| OwningPtr::new(nn)));
            }
        }
        if has_entity_name {
            sync_bevy_name(world, entity, synced_name, false);
        }
        if ctx.has_on_add {
            for col in &batch_cols {
                fire_lifecycle_observers(world, ctx, col.handle, OBS_FLAG_ON_ADD, entity, depth);
            }
        }
    }

    ctx.batch_cols = batch_cols;
    ctx.comp_ids = comp_ids;
    ctx.ptr_slots = ptr_slots;
    ctx.aligned_bufs = aligned_bufs;
}

/// Replays `CmdOpcode::Despawn`: fires `on remove` observers for tracked components when active,
/// then despawns `entity`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_despawn(
    world: &mut World,
    ctx: &mut ReplayContext,
    target_kind: u8,
    payload: &[u8],
    depth: usize,
) {
    let Some(bits) = CmdReader::new(payload).read_u64() else {
        return;
    };
    let Some(entity) = ctx.temp_slots.resolve(target_kind, bits) else {
        return;
    };
    if !ctx.has_on_remove {
        if ctx.has_relation_edges
            && let Some(mut edges) = world.get_resource_mut::<RelationEdges>()
        {
            edges.remove_entity(entity);
            ctx.has_relation_edges = !edges.is_empty();
        }
        if ctx.has_entity_observers {
            let pruned = world
                .get_resource_mut::<KalpaRuntimeState>()
                .is_some_and(|mut rt| rt.prune_entity_observers(EntityBits(entity.to_bits())));
            if pruned {
                ctx.refresh_observer_flags(world);
            }
        }
        let _ = world.despawn(entity);
        return;
    }

    if !world.entities().contains(entity) {
        return;
    }
    ctx.despawn_handles.clear();
    {
        let Ok(er) = world.get_entity(entity) else {
            return;
        };
        let Some(reg) = world.get_resource::<KalpaHostRegistry>() else {
            if let Some(mut edges) = world.get_resource_mut::<RelationEdges>() {
                edges.remove_entity(entity);
            }
            if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
                rt.prune_entity_observers(EntityBits(entity.to_bits()));
            }
            ctx.refresh_observer_flags(world);
            world.despawn(entity);
            return;
        };
        for &cid in er.archetype().components() {
            if let Some(h) = reg.get_handle_for_comp_id(cid) {
                ctx.despawn_handles.push(h);
            }
        }
    }

    for i in 0..ctx.despawn_handles.len() {
        let h = ctx.despawn_handles[i];
        fire_lifecycle_observers(world, ctx, h, OBS_FLAG_ON_REMOVE, entity, depth);
    }
    if ctx.has_relation_edges
        && let Some(mut edges) = world.get_resource_mut::<RelationEdges>()
    {
        edges.remove_entity(entity);
        ctx.has_relation_edges = !edges.is_empty();
    }
    if ctx.has_entity_observers {
        let pruned = world
            .get_resource_mut::<KalpaRuntimeState>()
            .is_some_and(|mut rt| rt.prune_entity_observers(EntityBits(entity.to_bits())));
        if pruned {
            ctx.refresh_observer_flags(world);
        }
    }
    if world.entities().contains(entity) {
        world.despawn(entity);
    }
}

/// Replays `CmdOpcode::Insert`: inserts components + missing `required_comps` and fires `on add`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_insert(
    world: &mut World,
    ctx: &mut ReplayContext,
    target_kind: u8,
    payload: &[u8],
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(bits), Some(comp_count), Some(())) = (r.read_u64(), r.read_u32(), r.skip(4)) else {
        return;
    };
    let Some(entity) = ctx.temp_slots.resolve(target_kind, bits) else {
        return;
    };

    // Fast path: 1 component, no `required_comps`, not `EntityName`, no `on add` observers.
    if comp_count == 1 {
        let Some(ch) = r.read_pod::<CmdCompHeader>() else {
            return;
        };
        let Some(bytes) = r.take(ch.byte_len as usize) else {
            return;
        };
        let Ok(cache_idx) = ctx.ensure_comp_meta(world, ch.comp) else {
            return;
        };
        let Some(meta) = ctx.comp_cache[cache_idx].as_ref() else {
            return;
        };
        if bytes.len() != meta.size {
            return;
        }
        if meta.required_closure.is_empty() && !meta.is_entity_name && !ctx.has_on_add {
            let align = meta.align.max(ch.align.max(1) as usize);
            let comp_id = meta.comp_id;
            let need_owned = align > MAX_POD_STACK_ALIGN
                || (!bytes.is_empty() && !(bytes.as_ptr() as usize).is_multiple_of(align));
            if !need_owned {
                if let Ok(mut em) = world.get_entity_mut(entity) {
                    // SAFETY: `bytes` is aligned to `align` and valid for `meta.size` POD bytes (`drop = None`).
                    let ptr = unsafe { pod_slice_owning_ptr(bytes) };
                    // SAFETY: `comp_id` is registered in `world` and `ptr` owns matching POD bytes.
                    unsafe { em.insert_by_id(comp_id, ptr) };
                }
            } else if let Ok(mut owned_buf) = AlignedPodBuf::from_slice(bytes, align)
                && let Ok(mut em) = world.get_entity_mut(entity)
            {
                let ptr = owned_buf.owning_ptr();
                // SAFETY: `comp_id` is registered in `world` and `ptr` owns matching POD bytes.
                unsafe { em.insert_by_id(comp_id, ptr) };
            }
            return;
        }
        if !world.entities().contains(entity) {
            return;
        }
        // Fallback into general path for single component with required_comps / EntityName / on_add.
        ctx.raw_comps.clear();
        let start = payload.len() - bytes.len();
        // Recover exact offset of `bytes` inside `payload`:
        let payload_base = payload.as_ptr() as usize;
        let bytes_base = bytes.as_ptr() as usize;
        let rel_start = bytes_base.saturating_sub(payload_base);
        let _ = start;
        ctx.raw_comps.push(RawCompRange {
            handle: ch.comp,
            start: rel_start,
            len: bytes.len(),
            align: ch.align.max(1) as usize,
        });
    } else {
        if !world.entities().contains(entity) {
            return;
        }
        if r.read_comp_ranges_into(comp_count as usize, &mut ctx.raw_comps)
            .is_none()
        {
            return;
        }
    }

    let Ok(synced_name) = prepare_components_into(world, ctx, payload, Some(entity)) else {
        return;
    };
    if insert_prepared_ctx(world, ctx, entity, payload).is_err() {
        return;
    }
    sync_bevy_name(world, entity, synced_name, true);
    if ctx.has_on_add {
        for i in 0..ctx.prepared.len() {
            let p = ctx.prepared[i];
            if !p.already_on_entity {
                fire_lifecycle_observers(world, ctx, p.handle, OBS_FLAG_ON_ADD, entity, depth);
            }
        }
    }
}

/// Replays `CmdOpcode::Remove`: fires `on remove` observers while component data still exists, then removes.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_remove(
    world: &mut World,
    ctx: &mut ReplayContext,
    target_kind: u8,
    payload: &[u8],
    depth: usize,
) {
    let mut r = CmdReader::new(payload);
    let (Some(bits), Some(comp_raw)) = (r.read_u64(), r.read_u32()) else {
        return;
    };
    let Some(entity) = ctx.temp_slots.resolve(target_kind, bits) else {
        return;
    };
    let handle = HandleId(comp_raw);
    let Ok(cache_idx) = ctx.ensure_comp_meta(world, handle) else {
        return;
    };
    let Some(comp_id) = ctx.comp_cache[cache_idx].as_ref().map(|m| m.comp_id) else {
        return;
    };

    if !ctx.has_on_remove {
        if let Ok(mut em) = world.get_entity_mut(entity)
            && em.contains_id(comp_id)
        {
            em.remove_by_id(comp_id);
        }
        return;
    }

    if !world
        .get_entity(entity)
        .is_ok_and(|er| er.contains_id(comp_id))
    {
        return;
    }
    fire_lifecycle_observers(world, ctx, handle, OBS_FLAG_ON_REMOVE, entity, depth);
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
        .filter(|e| {
            e.kind == HandleKind::Resource
                && (e.comp_flags & COMP_FLAG_OPAQUE_RES) == 0
                && !e.readonly
        })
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
        .filter(|e| {
            e.kind == HandleKind::Resource
                && (e.comp_flags & COMP_FLAG_OPAQUE_RES) == 0
                && !e.readonly
        })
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
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_trigger(
    world: &mut World,
    ctx: &mut ReplayContext,
    target_kind: u8,
    payload: &[u8],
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
    let Some(resolved) = ctx.temp_slots.resolve_or_root(target_kind, target_ref) else {
        return;
    };
    if let Some(target_ent) = resolved
        && !world.entities().contains(target_ent)
    {
        return;
    }
    let event_handle = HandleId(event_raw);
    let Some(expected_size) = ctx.event_size(world, event_handle) else {
        return;
    };
    if event_bytes.len() != expected_size {
        tracing::error!(
            event_handle = event_raw,
            got = event_bytes.len(),
            expected = expected_size,
            "kalpa: Trigger payload byte length mismatch; skipping observer dispatch"
        );
        return;
    }
    let ev_ptr = if event_bytes.is_empty() {
        ptr::null()
    } else {
        event_bytes.as_ptr()
    };
    let bubble = resolved.is_some();
    // SAFETY: `ev_ptr` is null (when empty) or valid for `event_bytes.len()` readable bytes.
    let _ = unsafe {
        dispatch_entity_event_with_ctx(
            world,
            ctx,
            event_handle,
            resolved,
            ev_ptr,
            event_bytes.len(),
            depth,
            bubble,
        )
    };
}

/// Dispatches `OBS_FLAG_ON_ADD` or `OBS_FLAG_ON_REMOVE` lifecycle observers for `(comp_handle, entity)`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn fire_lifecycle_observers(
    world: &mut World,
    ctx: &mut ReplayContext,
    comp_handle: HandleId,
    obs_flag: u32,
    entity: Entity,
    depth: usize,
) {
    let target_bits = EntityBits(entity.to_bits());
    if let Some(rt) = world.get_resource::<KalpaRuntimeState>() {
        rt.matching_observers_into(comp_handle, obs_flag, target_bits, &mut ctx.matched_obs);
    } else {
        ctx.matched_obs.clear();
    }
    if !ctx.matched_obs.is_empty() {
        let _ = run_matched_observers(world, ctx, target_bits, &[], depth);
    }
}

/// Executes matched observers synchronously and enqueues any emitted `CmdBuf` slabs into
/// `ctx.wave_queue` at `depth + 1` for FIFO breadth-first wave replay.
/// Returns `true` if any observer set [`kalpa_abi::OBS_CTX_STOP_PROPAGATE`].
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn run_matched_observers(
    world: &mut World,
    ctx: &mut ReplayContext,
    target_bits: EntityBits,
    event_bytes: &[u8],
    depth: usize,
) -> bool {
    let ev_ptr = if event_bytes.is_empty() {
        ptr::null()
    } else {
        event_bytes.as_ptr()
    };
    // SAFETY: `ev_ptr` is null (when empty) or valid for `event_bytes.len()` readable bytes for
    // the duration of `run_matched_observers_raw`.
    unsafe { run_matched_observers_raw(world, ctx, target_bits, ev_ptr, event_bytes.len(), depth) }
}

/// Executes matched observers synchronously with raw event pointer `(ev_ptr, ev_len)` and pushes
/// emitted non-empty command slabs to `ctx.wave_queue` at `depth + 1`.
/// Returns `true` if any observer set [`kalpa_abi::OBS_CTX_STOP_PROPAGATE`].
///
/// # Safety
/// - `ev_ptr` MUST be null (when `ev_len == 0`) or readable for `ev_len` bytes for the duration
///   of this call.
unsafe fn run_matched_observers_raw(
    world: &mut World,
    ctx: &mut ReplayContext,
    target_bits: EntityBits,
    ev_ptr: *const u8,
    ev_len: usize,
    depth: usize,
) -> bool {
    if ctx.matched_obs.is_empty() {
        return false;
    }
    if depth + 1 > MAX_OBSERVER_DEPTH {
        tracing::error!(
            depth = depth + 1,
            max = MAX_OBSERVER_DEPTH,
            "kalpa: observer cascade exceeded MAX_OBSERVER_DEPTH; skipping observer execution"
        );
        return false;
    }

    let mut stopped = false;
    let observers = core::mem::take(&mut ctx.matched_obs);
    for obs in &observers {
        let this_run = world.change_tick();
        let last_run = world.last_change_tick();
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            issuer_mod_id: Some(obs.mod_id),
            mod_name: &obs.mod_name,
            sys_name: &obs.name,
            last_run,
            this_run,
            queries: &obs.queries,
            resources: &obs.resources,
            exported_fns: &ctx.exported,
            faulted: &obs.faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        ctx.observer_slabs.clear();
        let obs_flags = shared.exec_with_reused_worker_flags(
            &mut ctx.observer_cmd_slab,
            &mut ctx.observer_worker_scratch,
            &mut ctx.observer_slabs,
            |sys_ctx_ptr| {
                // SAFETY: `sys_ctx_ptr` points to a live stack `WorkerSysCtx` for this invocation, and
                // `ev_ptr` satisfies caller preconditions for `ev_len` readable bytes.
                unsafe { (obs.entry_fn)(sys_ctx_ptr, target_bits, ev_ptr, ev_len) };
            },
        );
        if (obs_flags & kalpa_abi::OBS_CTX_STOP_PROPAGATE) != 0 {
            stopped = true;
        }

        if !ctx.observer_slabs.is_empty() {
            let mut next_wave = ctx.wave_vec_pool.pop().unwrap_or_default();
            next_wave.clear();
            for mut slab in ctx.observer_slabs.drain(..) {
                if slab.cursor > 0 {
                    next_wave.push(slab);
                } else {
                    slab.clear_keep_cap();
                    if slab.cap() > ctx.observer_cmd_slab.cap() {
                        ctx.observer_cmd_slab = slab;
                    }
                }
            }
            if !next_wave.is_empty() {
                ctx.wave_queue.push_back((next_wave, depth + 1));
            } else if ctx.wave_vec_pool.len() < 8 {
                ctx.wave_vec_pool.push(next_wave);
            }
        }
        if stopped {
            break;
        }
    }
    ctx.matched_obs = observers;
    stopped
}

#[cfg(feature = "bevy_audio")]
fn forward_play_sound_msg(world: &mut World, bytes: &[u8]) {
    use core::mem::{offset_of, size_of};
    use kalpa_abi::InlineStr;
    use kalpa_sync::PlaySound;
    if bytes.len() < size_of::<PlaySound>() {
        return;
    }
    let path_off = offset_of!(PlaySound, path);
    let str_len = u32::from_le_bytes([
        bytes[path_off],
        bytes[path_off + 1],
        bytes[path_off + 2],
        bytes[path_off + 3],
    ]) as usize;
    let clamped = str_len.min(128);
    let path_str = core::str::from_utf8(&bytes[path_off + 4..path_off + 4 + clamped]).unwrap_or("");
    let vol_off = offset_of!(PlaySound, volume);
    let spd_off = offset_of!(PlaySound, speed);
    let spa_off = offset_of!(PlaySound, spatial);
    let volume = f32::from_le_bytes([
        bytes[vol_off],
        bytes[vol_off + 1],
        bytes[vol_off + 2],
        bytes[vol_off + 3],
    ]);
    let speed = f32::from_le_bytes([
        bytes[spd_off],
        bytes[spd_off + 1],
        bytes[spd_off + 2],
        bytes[spd_off + 3],
    ]);
    world.write_message(PlaySound {
        path: InlineStr::from_str_trunc(path_str),
        volume,
        speed,
        spatial: bytes[spa_off],
        _pad: [0; 3],
    });
}

/// Replays one `CmdOpcode::SendMsg` and coalesces any immediately following `SendMsg` records for
/// the same `HandleId` into a single `DynamicMessageQueues` channel borrow.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_send_msg_coalesced<'a>(
    world: &mut World,
    ctx: &mut ReplayContext,
    payload: &'a [u8],
    records: &mut CmdRecordIter<'a>,
) {
    let mut r = CmdReader::new(payload);
    let (Some(msg_raw), Some(byte_len), Some(())) = (r.read_u32(), r.read_u32(), r.skip(8)) else {
        return;
    };
    let Some(bytes) = r.take(byte_len as usize) else {
        return;
    };
    let msg_handle = HandleId(msg_raw);
    if msg_handle == ctx.app_exit_handle {
        let code = bytes.first().copied().unwrap_or(0);
        world.write_message(AppExit::from_code(code));
        if let Some(meta) = ctx.msg_meta(world, msg_handle)
            && let Some(mut queues) = world.get_resource_mut::<DynamicMessageQueues>()
        {
            let _ = queues.push(msg_handle, meta.size, meta.schema_hash, bytes);
        }
        return;
    }

    #[cfg(feature = "bevy_audio")]
    let is_play_sound = msg_handle == ctx.play_sound_handle && msg_handle != HandleId::INVALID;
    #[cfg(not(feature = "bevy_audio"))]
    let is_play_sound = false;
    #[cfg(feature = "bevy_audio")]
    if is_play_sound {
        forward_play_sound_msg(world, bytes);
    }

    let Some(meta) = ctx.msg_meta(world, msg_handle) else {
        return;
    };
    let Some(mut queues) = world.get_resource_mut::<DynamicMessageQueues>() else {
        return;
    };
    queues.ensure_channel(msg_handle, meta.size, meta.schema_hash);
    let Some(ch) = queues.channel_mut(msg_handle) else {
        return;
    };
    let _ = ch.push(bytes);
    if !is_play_sound {
        while let Some(next_bytes) = records.next_if_send_msg_for(msg_handle) {
            let _ = ch.push(next_bytes);
        }
    }
}

/// Replays a single `CmdOpcode::SendMsg` record.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn replay_send_msg(world: &mut World, ctx: &mut ReplayContext, payload: &[u8]) {
    let mut r = CmdReader::new(payload);
    let (Some(msg_raw), Some(byte_len), Some(())) = (r.read_u32(), r.read_u32(), r.skip(8)) else {
        return;
    };
    let Some(bytes) = r.take(byte_len as usize) else {
        return;
    };
    let msg_handle = HandleId(msg_raw);
    if msg_handle == ctx.app_exit_handle {
        let code = bytes.first().copied().unwrap_or(0);
        world.write_message(AppExit::from_code(code));
    }
    #[cfg(feature = "bevy_audio")]
    if msg_handle == ctx.play_sound_handle && msg_handle != HandleId::INVALID {
        forward_play_sound_msg(world, bytes);
    }
    if let Some(meta) = ctx.msg_meta(world, msg_handle)
        && let Some(mut queues) = world.get_resource_mut::<DynamicMessageQueues>()
    {
        let _ = queues.push(msg_handle, meta.size, meta.schema_hash, bytes);
    }
}

/// Replays `CmdOpcode::Observe`: attaches a module-local entity-scoped observer index to `target_ref`.
fn replay_observe(world: &mut World, ctx: &mut ReplayContext, payload: &[u8]) {
    let mut r = CmdReader::new(payload);
    let (Some(target_ref), Some(observer_idx)) = (r.read_u64(), r.read_u32()) else {
        return;
    };
    let target_kind = r.read_u8().unwrap_or(ENTITY_REF_ROOT);
    let Some(resolved) = ctx.temp_slots.resolve_or_root(target_kind, target_ref) else {
        return;
    };
    if let Some(target_ent) = resolved
        && !world.entities().contains(target_ent)
    {
        return;
    }
    let target = resolved.map_or(EntityBits::INVALID, |e| EntityBits(e.to_bits()));
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.attach_observer_index(ctx.current_mod_id, observer_idx, target);
    }
    ctx.refresh_observer_flags(world);
}

/// Replays `CmdOpcode::AddRelation` / `RemoveRelation`: updates Bevy `ChildOf` or custom relation
/// components and `RelationEdges` (strictly after validating handles and entity liveness).
fn replay_relation(world: &mut World, ctx: &mut ReplayContext, payload: &[u8], add: bool) {
    let mut r = CmdReader::new(payload);
    let (Some(src_ref), Some(dst_ref), Some(rel_raw)) = (r.read_u64(), r.read_u64(), r.read_u32())
    else {
        return;
    };
    let src_kind = r.read_u8().unwrap_or(0);
    let dst_kind = r.read_u8().unwrap_or(0);
    let (Some(src), Some(dst)) = (
        ctx.temp_slots.resolve(src_kind, src_ref),
        ctx.temp_slots.resolve(dst_kind, dst_ref),
    ) else {
        return;
    };
    let rel_h = HandleId(rel_raw);

    let is_child_of = rel_h == ctx.child_of_handle;
    let comp_id_opt = if is_child_of {
        None
    } else {
        let Some(cid) = world
            .get_resource::<KalpaHostRegistry>()
            .and_then(|reg| reg.get(rel_h))
            .filter(|e| e.kind == HandleKind::Relation)
            .and_then(|e| e.comp_id)
        else {
            return;
        };
        Some(cid)
    };
    if !world.entities().contains(src) {
        return;
    }
    if add && !world.entities().contains(dst) {
        return;
    }

    if is_child_of {
        // `ChildOf` uses Bevy's native `Children` reverse index; never pollute `RelationEdges`.
        if add {
            if let Ok(mut em) = world.get_entity_mut(src) {
                em.insert(ChildOf(dst));
            }
        } else if let Ok(mut em) = world.get_entity_mut(src)
            && em.get::<ChildOf>().is_some_and(|c| c.parent() == dst)
        {
            em.remove::<ChildOf>();
        }
    } else if let Some(comp_id) = comp_id_opt {
        if add {
            let prev_dst = world.get_entity(src).ok().and_then(|er| {
                let ptr = er.get_by_id(comp_id).ok()?;
                // SAFETY: `comp_id` is an 8 B relation component storing `EntityBits(u64)`.
                let bits = unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<u64>()) };
                Entity::try_from_bits(bits)
            });
            let bytes = EntityBits(dst.to_bits()).0.to_ne_bytes();
            let mut inserted = false;
            if let Ok(mut buf) = AlignedPodBuf::from_slice(&bytes, 8)
                && let Ok(mut em) = world.get_entity_mut(src)
            {
                let ptr = buf.owning_ptr();
                // SAFETY: `ptr` owns an initialized 8 B / align 8 `EntityBits` matching `comp_id`.
                unsafe { em.insert_by_id(comp_id, ptr) };
                inserted = true;
            }
            if inserted && let Some(mut edges) = world.get_resource_mut::<RelationEdges>() {
                if let Some(old_dst) = prev_dst
                    && old_dst != dst
                {
                    edges.remove(src, rel_h, old_dst);
                }
                edges.add(src, rel_h, dst);
                ctx.has_relation_edges = !edges.is_empty();
            }
        } else {
            let mut removed = false;
            if let Ok(mut em) = world.get_entity_mut(src) {
                let matches_dst = em.get_by_id(comp_id).is_ok_and(|ptr| {
                    // SAFETY: `comp_id` is an 8 B relation component storing `EntityBits(u64)`.
                    let bits = unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<u64>()) };
                    bits == dst.to_bits()
                });
                if matches_dst {
                    em.remove_by_id(comp_id);
                    removed = true;
                }
            }
            if removed && let Some(mut edges) = world.get_resource_mut::<RelationEdges>() {
                edges.remove(src, rel_h, dst);
                ctx.has_relation_edges = !edges.is_empty();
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
