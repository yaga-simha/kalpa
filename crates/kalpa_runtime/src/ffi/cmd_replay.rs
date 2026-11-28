//! Re-entrant 16-byte-aligned `CmdBuf` replayer with `TempSlot` resolution and `MAX_OBSERVER_DEPTH = 16`.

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

use super::chunk_push::{OwnedCmdSlab, SharedSysData, WorkerSysCtx};
use super::lifecycle_ffi::{CompiledObserver, KalpaRuntimeState};
use super::registry::{
    AlignedPodBuf, DynamicMessageQueues, HandleKind, KalpaHostRegistry, MAX_POD_STACK_ALIGN,
    RelationEdges, insert_dynamic_resource_bytes, write_live_resource_bytes,
};
use crate::states::DynamicStates;

/// Maximum re-entrant synchronous observer cascade depth before aborting nested replay.
pub(crate) const MAX_OBSERVER_DEPTH: usize = 16;
const MAX_TEMP_SLOTS: usize = 65_536;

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

    if !world.contains_resource::<GizmoConfigStore>() {
        return;
    }

    let _ = world.run_system_once_with(draw_gizmos_helper, items);
}

fn draw_gizmos_helper(
    bevy::ecs::system::In(items): bevy::ecs::system::In<Vec<GizmoRecord>>,
    mut gizmos: Gizmos,
) {
    for g in items {
        let color = Color::linear_rgba(g.color[0], g.color[1], g.color[2], g.color[3]);
        match g.kind {
            GIZMO_KIND_LINE => {
                gizmos.line(Vec3::from_array(g.p0), Vec3::from_array(g.p1), color);
            }
            GIZMO_KIND_SPHERE => {
                gizmos.sphere(
                    Isometry3d::from_translation(Vec3::from_array(g.p0)),
                    g.radius,
                    color,
                );
            }
            GIZMO_KIND_AABB => {
                let center = Vec3::from_array(g.p0);
                let half = Vec3::from_array(g.p1);
                gizmos.cube(
                    Transform::from_translation(center).with_scale(half * 2.0),
                    color,
                );
            }
            _ => {}
        }
    }
}

const fn align16(n: usize) -> usize {
    (n + 15) & !15
}

fn read_unaligned_struct<T: Copy>(bytes: &[u8]) -> Option<T> {
    if bytes.len() < size_of::<T>() {
        return None;
    }
    let mut tmp = MaybeUninit::<T>::uninit();
    // SAFETY: `bytes.len() >= size_of::<T>()` and `tmp` is writable for `size_of::<T>()` bytes.
    unsafe {
        ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            tmp.as_mut_ptr().cast::<u8>(),
            size_of::<T>(),
        );
        Some(tmp.assume_init())
    }
}

fn read_u32_ne(bytes: &[u8]) -> Option<u32> {
    let arr: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
    Some(u32::from_ne_bytes(arr))
}

fn read_u64_ne(bytes: &[u8]) -> Option<u64> {
    let arr: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
    Some(u64::from_ne_bytes(arr))
}

fn read_f32_ne(bytes: &[u8]) -> Option<f32> {
    Some(f32::from_bits(read_u32_ne(bytes)?))
}

fn resolve_target(kind: u8, raw: u64, temp_slots: &[Option<Entity>]) -> Option<Entity> {
    match kind {
        ENTITY_REF_EXISTING => Entity::try_from_bits(raw),
        ENTITY_REF_TEMP => {
            let slot = usize::try_from(raw).ok()?.checked_sub(1)?;
            temp_slots.get(slot).copied().flatten()
        }
        _ => None,
    }
}

/// Replays one or more worker `CmdBuf` slabs with bounded re-entrant observer flushing (`MAX_OBSERVER_DEPTH = 16`).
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
        let mut temp_slots: Vec<Option<Entity>> = Vec::new();
        let mut offset = 0usize;
        while offset + 16 <= buf.len() {
            let Some(hdr) = read_unaligned_struct::<CmdHeader>(&buf[offset..offset + 16]) else {
                break;
            };
            let payload_len = hdr.payload_len as usize;
            let Some(record_total) = 16usize.checked_add(align16(payload_len)) else {
                tracing::error!("kalpa: CmdBuf record length overflow");
                break;
            };
            let Some(end) = offset.checked_add(record_total) else {
                tracing::error!("kalpa: CmdBuf record end overflow");
                break;
            };
            if end > buf.len() {
                tracing::error!("kalpa: truncated CmdBuf record");
                break;
            }
            let payload = &buf[offset + 16..offset + 16 + payload_len];
            let Some(opcode) = CmdOpcode::from_u8(hdr.opcode) else {
                tracing::error!(opcode = hdr.opcode, "kalpa: unknown CmdOpcode");
                offset = end;
                continue;
            };
            replay_one_cmd(world, opcode, hdr.flags, payload, &mut temp_slots, depth);
            offset = end;
        }
    }
}

struct PreparedComp {
    handle: HandleId,
    comp_id: ComponentId,
    align: usize,
    bytes: Vec<u8>,
}

fn prepare_spawn_or_insert_comps(
    registry: &KalpaHostRegistry,
    explicit: &[(HandleId, &[u8], usize)],
    existing_on_entity: Option<&HashSet<ComponentId>>,
) -> Result<(Vec<PreparedComp>, Option<String>), KalpaResult> {
    let mut seen_handles = HashSet::new();
    let mut prepared = Vec::with_capacity(explicit.len());
    let mut synced_name: Option<String> = None;

    for &(handle, bytes, req_align) in explicit {
        let Some(entry) = registry.get(handle) else {
            return Err(KalpaResult::ERR_NOT_FOUND);
        };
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
        if handle == registry.entity_name_handle
            && bytes.len() == size_of::<InlineStr<64>>()
            && let Some(inline) = read_unaligned_struct::<InlineStr<64>>(bytes)
        {
            synced_name = Some(inline.as_str().to_owned());
        }
        prepared.push(PreparedComp {
            handle,
            comp_id,
            align: entry.align.max(req_align).max(1),
            bytes: bytes.to_vec(),
        });
    }

    // Expand transitive `required_comps` in a single batch so `insert_by_ids` lands in one archetype move.
    for &(handle, _, _) in explicit {
        let closure = registry.expand_required_closure(handle)?;
        for req_handle in closure {
            if !seen_handles.insert(req_handle) {
                continue;
            }
            let Some(req_entry) = registry.get(req_handle) else {
                continue;
            };
            let Some(req_comp_id) = req_entry.comp_id else {
                continue;
            };
            if let Some(existing) = existing_on_entity
                && existing.contains(&req_comp_id)
            {
                continue;
            }
            let Some(def_bytes) = registry.default_bytes_for(req_handle) else {
                continue;
            };
            prepared.push(PreparedComp {
                handle: req_handle,
                comp_id: req_comp_id,
                align: req_entry.align.max(1),
                bytes: def_bytes,
            });
        }
    }

    Ok((prepared, synced_name))
}

fn insert_prepared_into_entity(
    world: &mut World,
    entity: Entity,
    prepared: &[PreparedComp],
    slab_aligned_slices: Option<&[&[u8]]>,
) -> Result<(), KalpaResult> {
    let mut comp_ids = Vec::with_capacity(prepared.len());
    let mut scratch_bufs: Vec<Option<AlignedPodBuf>> = Vec::with_capacity(prepared.len());

    for (i, item) in prepared.iter().enumerate() {
        comp_ids.push(item.comp_id);
        let can_borrow_slab = slab_aligned_slices
            .and_then(|s| s.get(i))
            .is_some_and(|slice| {
                item.align <= MAX_POD_STACK_ALIGN
                    && (slice.is_empty() || (slice.as_ptr() as usize).is_multiple_of(item.align))
            });
        if can_borrow_slab {
            scratch_bufs.push(None);
        } else {
            scratch_bufs.push(Some(AlignedPodBuf::from_slice(&item.bytes, item.align)?));
        }
    }

    let mut em = world
        .get_entity_mut(entity)
        .map_err(|_| KalpaResult::ERR_NOT_FOUND)?;

    // Build OwningPtrs right before calling `insert_by_ids` so lifetimes remain valid across the call.
    let mut ptrs: Vec<OwningPtr<'_>> = Vec::with_capacity(prepared.len());
    for (i, buf_opt) in scratch_bufs.iter_mut().enumerate() {
        if let Some(buf) = buf_opt {
            ptrs.push(buf.owning_ptr());
        } else if let Some(slice) = slab_aligned_slices.and_then(|s| s.get(i)) {
            let nn = if slice.is_empty() {
                NonNull::<u8>::dangling()
            } else {
                // SAFETY: `slice.as_ptr()` is non-null, aligned to `item.align <= 16`, and valid for `slice.len()`.
                unsafe { NonNull::new_unchecked(slice.as_ptr() as *mut u8) }
            };
            // SAFETY: `nn` points to valid POD component bytes inside the `CmdBuf` slab (`Drop = None`).
            ptrs.push(unsafe { OwningPtr::new(nn) });
        }
    }

    // SAFETY: Each `ComponentId` belongs to `world` and each `OwningPtr` matches its `ComponentId` layout.
    unsafe {
        em.insert_by_ids(&comp_ids, ptrs.into_iter());
    }
    Ok(())
}

fn replay_one_cmd(
    world: &mut World,
    opcode: CmdOpcode,
    flags: u8,
    payload: &[u8],
    temp_slots: &mut Vec<Option<Entity>>,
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

fn parse_comp_entries(
    payload: &[u8],
    mut pos: usize,
    comp_count: usize,
) -> Option<Vec<(HandleId, &[u8], usize)>> {
    let mut out = Vec::with_capacity(comp_count);
    for _ in 0..comp_count {
        let ch = read_unaligned_struct::<CmdCompHeader>(payload.get(pos..pos + 16)?)?;
        pos += 16;
        let len = ch.byte_len as usize;
        let data = payload.get(pos..pos + len)?;
        out.push((ch.comp, data, ch.align.max(1) as usize));
        pos = pos.checked_add(align16(len))?;
    }
    Some(out)
}

fn replay_spawn(
    world: &mut World,
    parent_kind: u8,
    payload: &[u8],
    temp_slots: &mut Vec<Option<Entity>>,
    depth: usize,
) {
    let Some(parent_ref) = read_u64_ne(payload) else {
        return;
    };
    let Some(temp_slot) = read_u32_ne(&payload[8..]) else {
        return;
    };
    let Some(comp_count) = read_u32_ne(&payload[12..]) else {
        return;
    };
    let Some(raw_comps) = parse_comp_entries(payload, 16, comp_count as usize) else {
        tracing::error!("kalpa: malformed Spawn CmdBuf record");
        return;
    };

    let parent_entity = if parent_kind == ENTITY_REF_ROOT {
        None
    } else {
        resolve_target(parent_kind, parent_ref, temp_slots)
    };

    let Ok((prepared, synced_name)) =
        world.resource_scope(|_w, reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            prepare_spawn_or_insert_comps(&reg, &raw_comps, None)
        })
    else {
        return;
    };

    let slab_slices: Vec<&[u8]> = raw_comps.iter().map(|(_, s, _)| *s).collect();
    let entity = world.spawn_empty().id();
    if let Some(parent) = parent_entity
        && world.entities().contains(parent)
        && let Ok(mut em) = world.get_entity_mut(entity)
    {
        em.insert(ChildOf(parent));
    }
    if insert_prepared_into_entity(world, entity, &prepared, Some(&slab_slices)).is_err() {
        world.despawn(entity);
        return;
    }
    if let Some(name_str) = synced_name
        && let Ok(mut em) = world.get_entity_mut(entity)
        && !em.contains::<Name>()
    {
        em.insert(Name::new(name_str));
    }

    if temp_slot > 0 && (temp_slot as usize) <= MAX_TEMP_SLOTS {
        let idx = temp_slot as usize - 1;
        if temp_slots.len() <= idx {
            temp_slots.resize(idx + 1, None);
        }
        temp_slots[idx] = Some(entity);
    }

    let handles: Vec<HandleId> = prepared.iter().map(|p| p.handle).collect();
    for h in handles {
        fire_lifecycle_observers(world, h, OBS_FLAG_ON_ADD, entity, depth);
    }
}

fn replay_spawn_batch(world: &mut World, payload: &[u8], depth: usize) {
    let Some(count) = read_u32_ne(payload) else {
        return;
    };
    let Some(comp_count) = read_u32_ne(&payload[4..]) else {
        return;
    };
    let count = count as usize;
    let Some(raw_cols) = parse_comp_entries(payload, 16, comp_count as usize) else {
        tracing::error!("kalpa: malformed SpawnBatch CmdBuf record");
        return;
    };
    if count == 0 {
        return;
    }

    struct BatchMeta {
        handle: HandleId,
        comp_id: ComponentId,
        stride: usize,
        align: usize,
        col_bytes_idx: usize,
        default_bytes: Vec<u8>,
    }

    let meta_res: Result<(Vec<BatchMeta>, Option<HandleId>), KalpaResult> =
        world.resource_scope(|_w, reg: bevy::prelude::Mut<KalpaHostRegistry>| {
            let mut seen = HashSet::new();
            let mut metas = Vec::with_capacity(raw_cols.len());
            for (idx, &(handle, bytes, req_align)) in raw_cols.iter().enumerate() {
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
                        stride: entry.size,
                        align: entry.align.max(req_align).max(1),
                        col_bytes_idx: idx,
                        default_bytes: Vec::new(),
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
                        stride: req_entry.size,
                        align: req_entry.align.max(1),
                        col_bytes_idx: usize::MAX,
                        default_bytes: def,
                    });
                }
            }
            Ok((metas, Some(reg.entity_name_handle)))
        });

    let Ok((metas, entity_name_handle)) = meta_res else {
        return;
    };

    for row in 0..count {
        let mut prepared = Vec::with_capacity(metas.len());
        let mut synced_name: Option<String> = None;
        for m in &metas {
            let bytes = if m.col_bytes_idx == usize::MAX {
                m.default_bytes.clone()
            } else {
                let col_slice = raw_cols[m.col_bytes_idx].1;
                let start = row * m.stride;
                col_slice[start..start + m.stride].to_vec()
            };
            if Some(m.handle) == entity_name_handle
                && bytes.len() == size_of::<InlineStr<64>>()
                && let Some(inline) = read_unaligned_struct::<InlineStr<64>>(&bytes)
            {
                synced_name = Some(inline.as_str().to_owned());
            }
            prepared.push(PreparedComp {
                handle: m.handle,
                comp_id: m.comp_id,
                align: m.align,
                bytes,
            });
        }
        let entity = world.spawn_empty().id();
        if insert_prepared_into_entity(world, entity, &prepared, None).is_err() {
            world.despawn(entity);
            return;
        }
        if let Some(name_str) = synced_name
            && let Ok(mut em) = world.get_entity_mut(entity)
            && !em.contains::<Name>()
        {
            em.insert(Name::new(name_str));
        }
        for m in &metas {
            fire_lifecycle_observers(world, m.handle, OBS_FLAG_ON_ADD, entity, depth);
        }
    }
}

fn replay_despawn(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &[Option<Entity>],
    depth: usize,
) {
    let Some(bits) = read_u64_ne(payload) else {
        return;
    };
    let Some(entity) = resolve_target(target_kind, bits, temp_slots) else {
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

fn replay_insert(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &[Option<Entity>],
    depth: usize,
) {
    let Some(bits) = read_u64_ne(payload) else {
        return;
    };
    let Some(comp_count) = read_u32_ne(&payload[8..]) else {
        return;
    };
    let Some(entity) = resolve_target(target_kind, bits, temp_slots) else {
        return;
    };
    if !world.entities().contains(entity) {
        return;
    }
    let Some(raw_comps) = parse_comp_entries(payload, 16, comp_count as usize) else {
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
    let slab_slices: Vec<&[u8]> = raw_comps.iter().map(|(_, s, _)| *s).collect();
    if insert_prepared_into_entity(world, entity, &prepared, Some(&slab_slices)).is_err() {
        return;
    }
    if let Some(name_str) = synced_name
        && let Ok(mut em) = world.get_entity_mut(entity)
    {
        em.insert(Name::new(name_str));
    }
    for p in prepared {
        if !existing.contains(&p.comp_id) {
            fire_lifecycle_observers(world, p.handle, OBS_FLAG_ON_ADD, entity, depth);
        }
    }
}

fn replay_remove(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &[Option<Entity>],
    depth: usize,
) {
    let Some(bits) = read_u64_ne(payload) else {
        return;
    };
    let Some(comp_raw) = read_u32_ne(&payload[8..]) else {
        return;
    };
    let Some(entity) = resolve_target(target_kind, bits, temp_slots) else {
        return;
    };
    let handle = HandleId(comp_raw);
    let comp_id = world
        .get_resource::<KalpaHostRegistry>()
        .and_then(|reg| reg.get(handle))
        .and_then(|e| e.comp_id);
    let Some(comp_id) = comp_id else {
        return;
    };
    let has_comp = world
        .get_entity(entity)
        .is_ok_and(|er| er.contains_id(comp_id));
    if !has_comp {
        return;
    }
    fire_lifecycle_observers(world, handle, OBS_FLAG_ON_REMOVE, entity, depth);
    if let Ok(mut em) = world.get_entity_mut(entity) {
        em.remove_by_id(comp_id);
    }
}

fn replay_insert_res(world: &mut World, payload: &[u8]) {
    let Some(ch) = read_unaligned_struct::<CmdCompHeader>(payload.get(..16).unwrap_or(&[])) else {
        return;
    };
    let len = ch.byte_len as usize;
    let Some(bytes) = payload.get(16..16 + len) else {
        return;
    };
    let meta = world
        .get_resource::<KalpaHostRegistry>()
        .and_then(|reg| reg.get(ch.comp))
        .filter(|e| e.kind == HandleKind::Resource)
        .and_then(|e| Some((e.comp_id?, e.size, e.align.max(ch.align.max(1) as usize))));
    let Some((comp_id, expected_size, align)) = meta else {
        return;
    };
    if bytes.len() != expected_size {
        return;
    }
    if world.resource_entities().get(comp_id).is_some() {
        write_live_resource_bytes(world, comp_id, bytes);
    } else {
        let _ = insert_dynamic_resource_bytes(world, comp_id, bytes, align);
    }
}

fn replay_remove_res(world: &mut World, payload: &[u8]) {
    let Some(raw) = read_u32_ne(payload) else {
        return;
    };
    let comp_id = world
        .get_resource::<KalpaHostRegistry>()
        .and_then(|reg| reg.get(HandleId(raw)))
        .filter(|e| e.kind == HandleKind::Resource)
        .and_then(|e| e.comp_id);
    if let Some(cid) = comp_id {
        world.remove_resource_by_id(cid);
    }
}

fn replay_set_state(world: &mut World, flags: u8, payload: &[u8]) {
    let Some(state_raw) = read_u32_ne(payload) else {
        return;
    };
    let Some(next_variant) = read_u32_ne(&payload[4..]) else {
        return;
    };
    let forced = (flags & 1) != 0;
    if let Some(mut states) = world.get_resource_mut::<DynamicStates>() {
        states.set_next_state(HandleId(state_raw), next_variant, forced);
    }
}

fn replay_trigger(
    world: &mut World,
    target_kind: u8,
    payload: &[u8],
    temp_slots: &[Option<Entity>],
    depth: usize,
) {
    let Some(target_ref) = read_u64_ne(payload) else {
        return;
    };
    let Some(event_raw) = read_u32_ne(&payload[8..]) else {
        return;
    };
    let Some(byte_len) = read_u32_ne(&payload[12..]) else {
        return;
    };
    let Some(event_bytes) = payload.get(16..16 + byte_len as usize) else {
        return;
    };

    let target_bits = if target_kind == ENTITY_REF_ROOT {
        EntityBits::INVALID
    } else if let Some(e) = resolve_target(target_kind, target_ref, temp_slots) {
        EntityBits(e.to_bits())
    } else {
        return;
    };

    let event_handle = HandleId(event_raw);
    let observers = matching_observers(world, event_handle, 0, target_bits);
    run_matched_observers(world, observers, target_bits, event_bytes, depth);
}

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

fn matching_observers(
    world: &World,
    event_handle: HandleId,
    required_flag: u32,
    target_bits: EntityBits,
) -> Vec<CompiledObserver> {
    let Some(rt) = world.get_resource::<KalpaRuntimeState>() else {
        return Vec::new();
    };
    rt.matching_observers(event_handle, required_flag, target_bits)
}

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
        let mut nested_slabs = Vec::new();
        {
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
            let mut worker = WorkerSysCtx::new(&shared);
            let sys_ctx_ptr =
                (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<kalpa_abi::SysCtx>();
            let ev_ptr = if event_bytes.is_empty() {
                ptr::null()
            } else {
                event_bytes.as_ptr()
            };
            // SAFETY: `sys_ctx_ptr` points to a live `WorkerSysCtx`, and `ev_ptr` is valid for `event_bytes.len()` bytes.
            unsafe {
                (obs.entry_fn)(sys_ctx_ptr, target_bits, ev_ptr, event_bytes.len());
            }
            worker.finish_into(&mut nested_slabs);
            nested_slabs.extend(shared.worker_cmds.into_inner());
        }
        if !nested_slabs.is_empty() {
            replay_cmd_slabs(world, nested_slabs, depth + 1);
        }
    }
}

fn replay_send_msg(world: &mut World, payload: &[u8]) {
    let Some(msg_raw) = read_u32_ne(payload) else {
        return;
    };
    let Some(byte_len) = read_u32_ne(&payload[4..]) else {
        return;
    };
    let Some(bytes) = payload.get(16..16 + byte_len as usize) else {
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

fn replay_observe(world: &mut World, payload: &[u8], temp_slots: &[Option<Entity>]) {
    let Some(target_ref) = read_u64_ne(payload) else {
        return;
    };
    let Some(observer_idx) = read_u32_ne(&payload[8..]) else {
        return;
    };
    let target_kind = *payload.get(12).unwrap_or(&ENTITY_REF_ROOT);
    let target = if target_kind == ENTITY_REF_ROOT {
        EntityBits::INVALID
    } else if let Some(e) = resolve_target(target_kind, target_ref, temp_slots) {
        EntityBits(e.to_bits())
    } else {
        return;
    };
    if let Some(mut rt) = world.get_resource_mut::<KalpaRuntimeState>() {
        rt.attach_observer_index(observer_idx, target);
    }
}

fn replay_relation(world: &mut World, payload: &[u8], temp_slots: &[Option<Entity>], add: bool) {
    let Some(src_ref) = read_u64_ne(payload) else {
        return;
    };
    let Some(dst_ref) = read_u64_ne(&payload[8..]) else {
        return;
    };
    let Some(rel_raw) = read_u32_ne(&payload[16..]) else {
        return;
    };
    let src_kind = *payload.get(20).unwrap_or(&0);
    let dst_kind = *payload.get(21).unwrap_or(&0);
    let Some(src) = resolve_target(src_kind, src_ref, temp_slots) else {
        return;
    };
    let Some(dst) = resolve_target(dst_kind, dst_ref, temp_slots) else {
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

    let rel_meta = world.get_resource::<KalpaHostRegistry>().and_then(|reg| {
        if rel_h == reg.child_of_handle {
            return Some((true, None));
        }
        reg.get(rel_h)
            .filter(|e| e.kind == HandleKind::Relation)
            .and_then(|e| e.comp_id)
            .map(|cid| (false, Some(cid)))
    });
    let Some((is_child_of, comp_id_opt)) = rel_meta else {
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
            let bits = EntityBits(dst.to_bits());
            let bytes = bits.0.to_ne_bytes();
            if let Ok(mut buf) = AlignedPodBuf::from_slice(&bytes, 8)
                && let Ok(mut em) = world.get_entity_mut(src)
            {
                let ptr = buf.owning_ptr();
                // SAFETY: `ptr` owns an initialized 8 B / align 8 `EntityBits` matching `comp_id`'s layout.
                unsafe {
                    em.insert_by_ids(&[comp_id], core::iter::once(ptr));
                }
            }
        } else if let Ok(mut em) = world.get_entity_mut(src) {
            let matches_dst = em.get_by_id(comp_id).is_ok_and(|ptr| {
                // SAFETY: `ptr` points to 8 readable bytes of the relation `EntityBits`.
                let bits = unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<u64>()) };
                bits == dst.to_bits()
            });
            if matches_dst {
                em.remove_by_id(comp_id);
            }
        }
    }
}

fn replay_debug_gizmo(world: &mut World, payload: &[u8]) {
    if payload.len() < 48 {
        return;
    }
    let kind = payload[0];
    let Some(radius) = read_f32_ne(&payload[4..]) else {
        return;
    };
    let (Some(p0x), Some(p0y), Some(p0z)) = (
        read_f32_ne(&payload[8..]),
        read_f32_ne(&payload[12..]),
        read_f32_ne(&payload[16..]),
    ) else {
        return;
    };
    let (Some(p1x), Some(p1y), Some(p1z)) = (
        read_f32_ne(&payload[20..]),
        read_f32_ne(&payload[24..]),
        read_f32_ne(&payload[28..]),
    ) else {
        return;
    };
    let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
        read_f32_ne(&payload[32..]),
        read_f32_ne(&payload[36..]),
        read_f32_ne(&payload[40..]),
        read_f32_ne(&payload[44..]),
    ) else {
        return;
    };
    if let Some(mut gizmos) = world.get_resource_mut::<PendingDebugGizmos>() {
        gizmos.items.push(GizmoRecord {
            kind,
            radius,
            p0: [p0x, p0y, p0z],
            p1: [p1x, p1y, p1z],
            color: [c0, c1, c2, c3],
        });
    }
}
