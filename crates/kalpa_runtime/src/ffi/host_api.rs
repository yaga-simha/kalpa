//! Frozen 13-slot `KalpaHostApi` dispatch table (`0..=12`), strictly `nounwind`.

use core::ffi::c_void;
use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use bevy::prelude::World;
use kalpa_abi::{
    ABI_VERSION, ChunkCallbackFn, ChunkView, CmdBuf, ComponentDesc, EntityBits, ExportedFnDesc,
    HandleId, HostCtx, KalpaHostApi, KalpaResult, LOG_LEVEL_DEBUG, LOG_LEVEL_ERROR,
    LOG_LEVEL_FAULT, LOG_LEVEL_INFO, LOG_LEVEL_TRACE, LOG_LEVEL_WARN, LoadCtx, ModCtx, ModuleDesc,
    ObserverDesc, QUERY_KIND_MESSAGE, QueryDesc, QueryTermDesc, ResourceAccessDesc, StateDesc,
    StrView, SysCtx, SystemDesc, SystemEntryFn, TERM_FILTER_WITH, TERM_FILTER_WITHOUT, TaskFn,
};

use super::chunk_push::{
    CompiledQuery, CompiledQueryTerm, CompiledResAccess, WorkerSysCtx, entity_get_impl,
    for_each_chunk_impl, res_ptr_impl,
};
use super::mod_heap::ModHeap;
use super::registry::{DynamicMessageQueues, HandleKind, KalpaHostRegistry, str_from_view};
use crate::states::DynamicStates;

const STACK_LOG_CAP: usize = 512;

#[repr(C, align(16))]
struct StackLogBuf {
    bytes: [u8; STACK_LOG_CAP],
}

/// Host-side per-module context passed as `*mut ModCtx` (Slots 7..=9).
pub(crate) struct ModCtxData {
    pub(crate) heap: ModHeap,
}

/// Host-side per-module general context passed as `*const HostCtx` (Slots 1 and 12).
pub(crate) struct HostCtxData {
    pub(crate) faulted: Arc<AtomicBool>,
    pub(crate) registry_during_init: AtomicPtr<KalpaHostRegistry>,
}

/// Host-side registration context active during `kalpa_module_init` (Slot 0).
pub(crate) struct LoadCtxData<'w> {
    pub(crate) world: &'w mut World,
    pub(crate) staged: Option<StagedModule>,
    pub(crate) last_error: Option<(KalpaResult, String)>,
}

/// Validated, pre-compiled module registration staged before swapping into `KalpaRuntimeState`.
pub(crate) struct StagedModule {
    pub(crate) name: String,
    pub(crate) systems: Vec<StagedSystem>,
    pub(crate) observers: Vec<StagedObserver>,
    pub(crate) exported_handles: Vec<HandleId>,
}

#[derive(Clone, Debug)]
pub(crate) struct StagedSystem {
    pub(crate) name: String,
    pub(crate) schedule_name: String,
    pub(crate) set_name: String,
    pub(crate) before_set: String,
    pub(crate) after_set: String,
    pub(crate) entry_fn: SystemEntryFn,
    pub(crate) queries: Vec<CompiledQuery>,
    pub(crate) resources: Vec<CompiledResAccess>,
    pub(crate) schedule_state_handle: HandleId,
    pub(crate) schedule_state_variant: u32,
    pub(crate) when_state_handle: HandleId,
    pub(crate) when_state_variant: u32,
    pub(crate) flags: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct StagedObserver {
    pub(crate) name: String,
    pub(crate) event_handle: HandleId,
    pub(crate) target_entity: EntityBits,
    pub(crate) entry_fn: kalpa_abi::ObserverEntryFn,
    pub(crate) queries: Vec<CompiledQuery>,
    pub(crate) resources: Vec<CompiledResAccess>,
    pub(crate) flags: u32,
}

/// Frozen 13-slot host ABI function table (`0..=12`).
pub(crate) static HOST_API: KalpaHostApi = KalpaHostApi {
    struct_size: size_of::<KalpaHostApi>() as u32,
    abi_version: ABI_VERSION,
    register_module: Some(slot_register_module),
    resolve_handle: Some(slot_resolve_handle),
    for_each_chunk: Some(slot_for_each_chunk),
    iter_next_chunk: Some(slot_iter_next_chunk),
    res_ptr: Some(slot_res_ptr),
    entity_get: Some(slot_entity_get),
    cmd_flush_or_grow: Some(slot_cmd_flush_or_grow),
    mem_alloc: Some(slot_mem_alloc),
    mem_realloc: Some(slot_mem_realloc),
    mem_dealloc: Some(slot_mem_dealloc),
    spawn_task: Some(slot_spawn_task),
    call_exported: Some(slot_call_exported),
    log_or_fault: Some(slot_log_or_fault),
};

/// Converts a raw `(ptr, count)` pair from a guest descriptor into a shared slice.
///
/// # Safety
/// - When `count > 0`, `ptr` MUST be non-null, properly aligned for `T`, and valid for `count`
///   contiguous initialized elements of `T` for the lifetime `'a`.
unsafe fn slice_from_raw<'a, T>(ptr: *const T, count: usize) -> Result<&'a [T], KalpaResult> {
    if count == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(KalpaResult::ERR_NULL_PTR);
    }
    // SAFETY: Caller verified `ptr` is non-null and guest `ModuleDesc` guarantees `count` valid elements.
    Ok(unsafe { core::slice::from_raw_parts(ptr, count) })
}

fn compile_queries(
    raw_queries: &[QueryDesc],
    registry: &KalpaHostRegistry,
) -> Result<Vec<CompiledQuery>, KalpaResult> {
    let mut out = Vec::with_capacity(raw_queries.len());
    for q in raw_queries {
        // SAFETY: `q.terms` is checked for null when `q.term_count > 0`.
        let raw_terms = unsafe { slice_from_raw::<QueryTermDesc>(q.terms, q.term_count as usize)? };
        let mut terms = Vec::with_capacity(raw_terms.len());
        let mut data_term_indices = Vec::new();
        let mut schema_hash = 0u64;

        for (idx, t) in raw_terms.iter().enumerate() {
            let entry = registry
                .get(t.component)
                .ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if (q.flags & QUERY_KIND_MESSAGE) != 0 {
                if entry.kind != HandleKind::Message {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
                if idx == 0 {
                    schema_hash = entry.schema_hash;
                }
            } else if !matches!(entry.kind, HandleKind::Component | HandleKind::Relation) {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            if (t.flags & (TERM_FILTER_WITH | TERM_FILTER_WITHOUT)) == 0 {
                data_term_indices.push(idx);
            }
            terms.push(CompiledQueryTerm {
                handle: t.component,
                comp_id: entry.comp_id,
                stride: entry.size as u32,
                is_sparse: entry.storage_type == bevy::ecs::component::StorageType::SparseSet,
                flags: t.flags,
            });
        }

        if data_term_indices.len() > 63 {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }

        out.push(CompiledQuery {
            kind: q.flags,
            schema_hash,
            terms,
            data_term_indices,
        });
    }
    Ok(out)
}

fn compile_resources(
    raw_res: &[ResourceAccessDesc],
    registry: &KalpaHostRegistry,
    states: Option<&DynamicStates>,
) -> Result<Vec<CompiledResAccess>, KalpaResult> {
    let mut out = Vec::with_capacity(raw_res.len());
    for r in raw_res {
        let entry = registry.get(r.handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        let writable = (r.flags & kalpa_abi::COL_FLAG_WRITE) != 0;
        match entry.kind {
            HandleKind::Resource => {
                out.push(CompiledResAccess {
                    handle: r.handle,
                    comp_id: entry.comp_id,
                    is_state: false,
                    state_slot_ptr: None,
                    writable,
                });
            }
            HandleKind::State => {
                if writable {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
                let ptr = states
                    .and_then(|s| s.pod_slot_ptr(r.handle))
                    .map(|p| p as usize);
                out.push(CompiledResAccess {
                    handle: r.handle,
                    comp_id: None,
                    is_state: true,
                    state_slot_ptr: ptr,
                    writable: false,
                });
            }
            _ => return Err(KalpaResult::ERR_INVALID_ARG),
        }
    }
    Ok(out)
}

/// Slot 0: Validates and registers a `ModuleDesc` atomically (no partial commit on error).
///
/// # Safety
/// - `load_ctx` MUST be the valid host `*mut LoadCtx` passed to `kalpa_module_init`.
/// - `desc` MUST be a valid pointer to an initialized `ModuleDesc`.
unsafe extern "C" fn slot_register_module(
    load_ctx: *mut LoadCtx,
    desc: *const ModuleDesc,
) -> KalpaResult {
    catch_unwind(AssertUnwindSafe(|| {
        if load_ctx.is_null() || desc.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        // SAFETY: Checked non-null; `load_ctx` was created on the host stack for `kalpa_module_init`.
        let ctx = unsafe { &mut *load_ctx.cast::<LoadCtxData<'_>>() };
        // SAFETY: `desc` is non-null and caller guarantees valid `ModuleDesc` bytes.
        let mut md = MaybeUninit::<ModuleDesc>::uninit();
        // SAFETY: `desc` is readable for `size_of::<ModuleDesc>()` bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                desc.cast::<u8>(),
                md.as_mut_ptr().cast::<u8>(),
                size_of::<ModuleDesc>(),
            );
        }
        // SAFETY: Just copied all bytes of `ModuleDesc`.
        let md = unsafe { md.assume_init() };
        if md.struct_size != size_of::<ModuleDesc>() as u32 || md.abi_version != ABI_VERSION {
            ctx.last_error = Some((KalpaResult::ERR_SCHEMA_MISMATCH, "ABI".to_owned()));
            return KalpaResult::ERR_SCHEMA_MISMATCH;
        }

        let mod_name = match str_from_view(md.name) {
            Ok(s) if !s.is_empty() => s.to_owned(),
            Ok(_) => return KalpaResult::ERR_INVALID_ARG,
            Err(e) => return e,
        };

        // SAFETY: Slice lengths and non-null preconditions are validated by `slice_from_raw`.
        let Ok(comps) = (unsafe {
            slice_from_raw::<ComponentDesc>(md.components, md.component_count as usize)
        }) else {
            return KalpaResult::ERR_NULL_PTR;
        };
        // SAFETY: Validated by `slice_from_raw`.
        let Ok(states) =
            (unsafe { slice_from_raw::<StateDesc>(md.states, md.state_count as usize) })
        else {
            return KalpaResult::ERR_NULL_PTR;
        };
        // SAFETY: Validated by `slice_from_raw`.
        let Ok(systems) =
            (unsafe { slice_from_raw::<SystemDesc>(md.systems, md.system_count as usize) })
        else {
            return KalpaResult::ERR_NULL_PTR;
        };
        // SAFETY: Validated by `slice_from_raw`.
        let Ok(observers) =
            (unsafe { slice_from_raw::<ObserverDesc>(md.observers, md.observer_count as usize) })
        else {
            return KalpaResult::ERR_NULL_PTR;
        };
        // SAFETY: Validated by `slice_from_raw`.
        let Ok(exports) =
            (unsafe { slice_from_raw::<ExportedFnDesc>(md.exports, md.export_count as usize) })
        else {
            return KalpaResult::ERR_NULL_PTR;
        };

        // Phase 1: Pure validation before touching any world or registry state.
        if let Some(reg) = ctx.world.get_resource::<KalpaHostRegistry>()
            && let Err((code, name)) = reg.validate_components(comps)
        {
            ctx.last_error = Some((code, name));
            return code;
        }
        for s in states {
            if str_from_view(s.name).is_err() || str_from_view(s.parent_state).is_err() {
                return KalpaResult::ERR_INVALID_ARG;
            }
        }
        for sys in systems {
            if sys.entry_fn.is_none()
                || str_from_view(sys.name).is_err()
                || str_from_view(sys.schedule_name).is_err()
            {
                return KalpaResult::ERR_INVALID_ARG;
            }
        }
        for obs in observers {
            if obs.entry_fn.is_none() || str_from_view(obs.name).is_err() {
                return KalpaResult::ERR_INVALID_ARG;
            }
        }
        for ex in exports {
            if ex.func.is_none() || str_from_view(ex.name).is_err() {
                return KalpaResult::ERR_INVALID_ARG;
            }
        }

        // Phase 2: Commit components, resources, message channels, states, and exports.
        let world_ptr: *mut World = ctx.world;
        let commit_res =
            ctx.world
                .resource_scope(|world, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
                    let local_handles = reg.commit_components(world, comps)?;
                    if let Some(mut queues) = world.get_resource_mut::<DynamicMessageQueues>() {
                        for &h in &local_handles {
                            if let Some(entry) = reg.get(h)
                                && entry.kind == HandleKind::Message
                            {
                                queues.ensure_channel(h, entry.size, entry.schema_hash);
                            }
                        }
                    }
                    for s in states {
                        let sname = str_from_view(s.name).map_err(|e| (e, String::new()))?;
                        let pname =
                            str_from_view(s.parent_state).map_err(|e| (e, String::new()))?;
                        let parent = if pname.is_empty() {
                            None
                        } else {
                            let ph = reg
                                .lookup_by_name(HandleKind::State, pname)
                                .ok_or_else(|| (KalpaResult::ERR_NOT_FOUND, pname.to_owned()))?;
                            Some((ph, s.parent_variant))
                        };
                        let sh = reg.register_or_reuse_state(sname);
                        if let Some(mut dyn_states) = world.get_resource_mut::<DynamicStates>() {
                            dyn_states.register_state(
                                sh,
                                parent,
                                s.variant_count,
                                s.default_variant,
                            );
                        }
                    }
                    let mut exported_handles = Vec::with_capacity(exports.len());
                    for ex in exports {
                        let ename = str_from_view(ex.name).map_err(|e| (e, String::new()))?;
                        if let Some(func) = ex.func {
                            exported_handles.push(reg.register_exported_fn(
                                ename,
                                ex.sig_hash,
                                func,
                            ));
                        }
                    }
                    reg.refresh_exported_snapshot();
                    Ok::<_, (KalpaResult, String)>(exported_handles)
                });

        let exported_handles = match commit_res {
            Ok(handles) => handles,
            Err((code, name)) => {
                ctx.last_error = Some((code, name));
                return code;
            }
        };

        // Phase 3: Compile system and observer descriptors against updated registry.
        // SAFETY: `world_ptr` came from `&mut World` and `resource_scope` has returned.
        let world_ref = unsafe { &*world_ptr };
        let Some(reg) = world_ref.get_resource::<KalpaHostRegistry>() else {
            return KalpaResult::ERR_NOT_FOUND;
        };
        let dyn_states = world_ref.get_resource::<DynamicStates>();

        let mut staged_systems = Vec::with_capacity(systems.len());
        for sys in systems {
            let Some(entry_fn) = sys.entry_fn else {
                return KalpaResult::ERR_INVALID_ARG;
            };
            let Ok(name) = str_from_view(sys.name) else {
                return KalpaResult::ERR_INVALID_ARG;
            };
            let Ok(schedule_name) = str_from_view(sys.schedule_name) else {
                return KalpaResult::ERR_INVALID_ARG;
            };
            let set_name = str_from_view(sys.set_name).unwrap_or("").to_owned();
            let before_set = str_from_view(sys.before_set).unwrap_or("").to_owned();
            let after_set = str_from_view(sys.after_set).unwrap_or("").to_owned();

            // SAFETY: Validated by `slice_from_raw`.
            let Ok(raw_q) =
                (unsafe { slice_from_raw::<QueryDesc>(sys.queries, sys.query_count as usize) })
            else {
                return KalpaResult::ERR_NULL_PTR;
            };
            // SAFETY: Validated by `slice_from_raw`.
            let Ok(raw_r) = (unsafe {
                slice_from_raw::<ResourceAccessDesc>(sys.resources, sys.res_count as usize)
            }) else {
                return KalpaResult::ERR_NULL_PTR;
            };
            let queries = match compile_queries(raw_q, reg) {
                Ok(q) => q,
                Err(e) => return e,
            };
            let resources = match compile_resources(raw_r, reg, dyn_states) {
                Ok(r) => r,
                Err(e) => return e,
            };
            staged_systems.push(StagedSystem {
                name: name.to_owned(),
                schedule_name: schedule_name.to_owned(),
                set_name,
                before_set,
                after_set,
                entry_fn,
                queries,
                resources,
                schedule_state_handle: sys.schedule_state_handle,
                schedule_state_variant: sys.schedule_state_variant,
                when_state_handle: sys.when_state_handle,
                when_state_variant: sys.when_state_variant,
                flags: sys.flags,
            });
        }

        let mut staged_observers = Vec::with_capacity(observers.len());
        for obs in observers {
            let Some(entry_fn) = obs.entry_fn else {
                return KalpaResult::ERR_INVALID_ARG;
            };
            let Ok(name) = str_from_view(obs.name) else {
                return KalpaResult::ERR_INVALID_ARG;
            };
            // SAFETY: Validated by `slice_from_raw`.
            let Ok(raw_q) =
                (unsafe { slice_from_raw::<QueryDesc>(obs.queries, obs.query_count as usize) })
            else {
                return KalpaResult::ERR_NULL_PTR;
            };
            // SAFETY: Validated by `slice_from_raw`.
            let Ok(raw_r) = (unsafe {
                slice_from_raw::<ResourceAccessDesc>(obs.resources, obs.res_count as usize)
            }) else {
                return KalpaResult::ERR_NULL_PTR;
            };
            let queries = match compile_queries(raw_q, reg) {
                Ok(q) => q,
                Err(e) => return e,
            };
            let resources = match compile_resources(raw_r, reg, dyn_states) {
                Ok(r) => r,
                Err(e) => return e,
            };
            staged_observers.push(StagedObserver {
                name: name.to_owned(),
                event_handle: obs.event_handle,
                target_entity: obs.target_entity,
                entry_fn,
                queries,
                resources,
                flags: obs.flags,
            });
        }

        ctx.staged = Some(StagedModule {
            name: mod_name,
            systems: staged_systems,
            observers: staged_observers,
            exported_handles,
        });
        KalpaResult::OK
    }))
    .unwrap_or(KalpaResult::ERR_FAULT)
}

/// Slot 1: Init-time handle resolution by `(kind, name, expected_hash)`.
///
/// # Safety
/// - `host_ctx` MUST be the valid `*const HostCtx` passed to `kalpa_module_init`.
/// - `out_id` MUST be non-null and writable for one `HandleId`.
unsafe extern "C" fn slot_resolve_handle(
    host_ctx: *const HostCtx,
    kind: u32,
    name: StrView,
    expected_hash: u64,
    out_id: *mut HandleId,
) -> KalpaResult {
    catch_unwind(AssertUnwindSafe(|| {
        if host_ctx.is_null() || out_id.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        let Some(hkind) = HandleKind::from_resolve_kind(kind) else {
            return KalpaResult::ERR_INVALID_ARG;
        };
        let Ok(name_str) = str_from_view(name) else {
            return KalpaResult::ERR_INVALID_ARG;
        };
        // SAFETY: `host_ctx` points to a valid `HostCtxData` owned by the loading module.
        let hctx = unsafe { &*host_ctx.cast::<HostCtxData>() };
        let reg_ptr = hctx.registry_during_init.load(Ordering::Acquire);
        if reg_ptr.is_null() {
            return KalpaResult::ERR_INVALID_ARG;
        }
        // SAFETY: `registry_during_init` is non-null only while `kalpa_module_init` holds `&World` / `&KalpaHostRegistry`.
        let reg = unsafe { &*reg_ptr };
        match reg.resolve(hkind, name_str, expected_hash) {
            Ok(id) => {
                // SAFETY: `out_id` is non-null and writable per caller contract.
                unsafe { out_id.write(id) };
                KalpaResult::OK
            }
            Err(e) => e,
        }
    }))
    .unwrap_or(KalpaResult::ERR_FAULT)
}

/// Slot 2: Unified sequential and parallel chunk push (`FOR_EACH_SEQ`, `FOR_EACH_PAR`, `QUERY_KIND_MESSAGE`).
///
/// # Safety
/// - `sys_ctx` MUST be a valid host-owned `*mut SysCtx` for the active system/observer invocation.
/// - `cb` and `user_data` MUST uphold [`ChunkCallbackFn`] thread-safety when `FOR_EACH_PAR` is set.
unsafe extern "C" fn slot_for_each_chunk(
    sys_ctx: *mut SysCtx,
    query_idx: u32,
    flags: u32,
    cb: ChunkCallbackFn,
    user_data: *mut c_void,
) -> KalpaResult {
    catch_unwind(AssertUnwindSafe(|| {
        if sys_ctx.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        // SAFETY: `sys_ctx` points to the active stack-resident `WorkerSysCtx`.
        let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        for_each_chunk_impl(worker, query_idx, flags, cb, user_data)
    }))
    .unwrap_or(KalpaResult::ERR_FAULT)
}

/// Slot 3: Reserved pull-iterator slot (`ERR_UNSUPPORTED` in Run 1).
///
/// # Safety
/// - ABI stub; never dereferences arguments.
unsafe extern "C" fn slot_iter_next_chunk(
    _sys_ctx: *mut SysCtx,
    _query_idx: u32,
    _out_chunk: *mut ChunkView,
) -> KalpaResult {
    KalpaResult::ERR_UNSUPPORTED
}

/// Slot 4: Declared singleton POD resource pointer lookup.
///
/// # Safety
/// - `sys_ctx` MUST be a valid host-owned `*mut SysCtx`.
unsafe extern "C" fn slot_res_ptr(sys_ctx: *mut SysCtx, res_idx: u32, is_mut: u8) -> *mut u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if sys_ctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `sys_ctx` points to the active `WorkerSysCtx`.
        let worker = unsafe { &*sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        res_ptr_impl(worker, res_idx, is_mut)
    }))
    .unwrap_or(ptr::null_mut())
}

/// Slot 5: O(1) random entity component lookup (`is_mut == 1` stamps `changed_tick` + `summary_tick`).
///
/// # Safety
/// - `sys_ctx` MUST be a valid host-owned `*mut SysCtx`.
unsafe extern "C" fn slot_entity_get(
    sys_ctx: *mut SysCtx,
    query_idx: u32,
    entity: EntityBits,
    term_idx: u32,
    is_mut: u8,
) -> *mut u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if sys_ctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `sys_ctx` points to the active `WorkerSysCtx`.
        let worker = unsafe { &*sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        entity_get_impl(worker, query_idx, entity, term_idx, is_mut)
    }))
    .unwrap_or(ptr::null_mut())
}

/// Slot 6: Grows the thread-local 16-byte-aligned `CmdBuf` slab.
///
/// # Safety
/// - `sys_ctx` MUST be a valid host-owned `*mut SysCtx`.
/// - `cmd_buf` MUST point to a valid `CmdBuf` owned by the current worker.
unsafe extern "C" fn slot_cmd_flush_or_grow(
    sys_ctx: *mut SysCtx,
    cmd_buf: *mut CmdBuf,
    min_bytes: usize,
) -> KalpaResult {
    catch_unwind(AssertUnwindSafe(|| {
        if sys_ctx.is_null() || cmd_buf.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        // SAFETY: `sys_ctx` and `cmd_buf` are valid, unaliased worker pointers.
        let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        // SAFETY: `cmd_buf` points to a valid `CmdBuf`.
        let buf = unsafe { &mut *cmd_buf };
        worker.grow_cmd_buf(buf, min_bytes)
    }))
    .unwrap_or(KalpaResult::ERR_FAULT)
}

/// Slot 7: Per-module isolated heap allocation (`ModHeap`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned `*mut ModCtx` (or null returns null).
unsafe extern "C" fn slot_mem_alloc(mod_ctx: *mut ModCtx, size: usize, align: usize) -> *mut u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if mod_ctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `mod_ctx` points to a live `ModCtxData`.
        let ctx = unsafe { &*mod_ctx.cast::<ModCtxData>() };
        ctx.heap.alloc(size, align)
    }))
    .unwrap_or(ptr::null_mut())
}

/// Slot 8: Per-module isolated heap reallocation (`ModHeap`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned `*mut ModCtx`.
/// - If `ptr` is non-null and `old_size > 0`, `ptr` MUST have been allocated by this module's `ModHeap`.
unsafe extern "C" fn slot_mem_realloc(
    mod_ctx: *mut ModCtx,
    ptr_in: *mut u8,
    old_size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if mod_ctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `mod_ctx` points to a live `ModCtxData`.
        let ctx = unsafe { &*mod_ctx.cast::<ModCtxData>() };
        // SAFETY: Caller upholds allocation ownership preconditions for `ptr_in`.
        unsafe { ctx.heap.realloc(ptr_in, old_size, align, new_size) }
    }))
    .unwrap_or(ptr::null_mut())
}

/// Slot 9: Per-module isolated heap deallocation (`ModHeap`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned `*mut ModCtx`.
/// - If `ptr` is non-null and `size > 0`, `ptr` MUST have been allocated by this module's `ModHeap`.
unsafe extern "C" fn slot_mem_dealloc(
    mod_ctx: *mut ModCtx,
    ptr_in: *mut u8,
    size: usize,
    align: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if mod_ctx.is_null() {
            return;
        }
        // SAFETY: `mod_ctx` points to a live `ModCtxData`.
        let ctx = unsafe { &*mod_ctx.cast::<ModCtxData>() };
        // SAFETY: Caller upholds allocation ownership preconditions for `ptr_in`.
        unsafe { ctx.heap.dealloc(ptr_in, size, align) };
    }));
}

/// Slot 10: Reserved async task-pool slot (`ERR_UNSUPPORTED` in Run 1).
///
/// # Safety
/// - ABI stub; never dereferences arguments.
unsafe extern "C" fn slot_spawn_task(
    _mod_ctx: *mut ModCtx,
    _pool_kind: u32,
    _task_fn: TaskFn,
    _args_ptr: *const u8,
    _args_len: usize,
) -> KalpaResult {
    KalpaResult::ERR_UNSUPPORTED
}

/// Slot 11: Zero-atomic synchronous dispatch to registered [`ExportedEntryFn`].
///
/// # Safety
/// - `sys_ctx` MUST be a valid host-owned `*mut SysCtx`.
/// - `args_ptr`, `ret_ptr`, and `out_ret_len` MUST satisfy [`ExportedEntryFn`] preconditions.
unsafe extern "C" fn slot_call_exported(
    sys_ctx: *mut SysCtx,
    fn_handle: HandleId,
    args_ptr: *const u8,
    args_len: usize,
    ret_ptr: *mut u8,
    ret_cap: usize,
    out_ret_len: *mut usize,
) -> KalpaResult {
    catch_unwind(AssertUnwindSafe(|| {
        if sys_ctx.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        // SAFETY: `sys_ctx` points to the active `WorkerSysCtx`.
        let worker = unsafe { &*sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        let Some(Some(func)) = worker
            .shared
            .exported_fns
            .get(fn_handle.0 as usize)
            .copied()
        else {
            return KalpaResult::ERR_NOT_FOUND;
        };
        // SAFETY: `sys_ctx` and buffer pointers satisfy `ExportedEntryFn` preconditions per caller.
        unsafe { func(sys_ctx, args_ptr, args_len, ret_ptr, ret_cap, out_ret_len) }
    }))
    .unwrap_or(KalpaResult::ERR_FAULT)
}

/// Slot 12: Structured tracing log (`0..=4`) or non-panicking module fault disarm (`0xFF`).
///
/// # Safety
/// - `host_ctx` MUST be null or a valid host-owned `*const HostCtx`.
/// - `target` and `msg` MUST be valid UTF-8 `StrView`s (or empty).
unsafe extern "C" fn slot_log_or_fault(
    host_ctx: *const HostCtx,
    level: u32,
    target: StrView,
    msg: StrView,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut target_buf = StackLogBuf {
            bytes: [0u8; STACK_LOG_CAP],
        };
        let mut msg_buf = StackLogBuf {
            bytes: [0u8; STACK_LOG_CAP],
        };
        let tgt = copy_str_to_stack(&target, &mut target_buf.bytes);
        let txt = copy_str_to_stack(&msg, &mut msg_buf.bytes);

        match level {
            LOG_LEVEL_TRACE => tracing::trace!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
            LOG_LEVEL_DEBUG => tracing::debug!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
            LOG_LEVEL_INFO => tracing::info!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
            LOG_LEVEL_WARN => tracing::warn!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
            LOG_LEVEL_ERROR => tracing::error!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
            LOG_LEVEL_FAULT => {
                tracing::error!(target: "kalpa_guest", mod_target = tgt, "module fault: {txt}");
                if !host_ctx.is_null() {
                    // SAFETY: `host_ctx` points to a valid `HostCtxData` owned by the module.
                    let hctx = unsafe { &*host_ctx.cast::<HostCtxData>() };
                    hctx.faulted.store(true, Ordering::Release);
                }
            }
            _ => tracing::info!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
        }
    }));
}

fn copy_str_to_stack<'a>(view: &StrView, buf: &'a mut [u8; STACK_LOG_CAP]) -> &'a str {
    let Ok(s) = str_from_view(*view) else {
        return "<invalid-utf8>";
    };
    let mut len = s.len().min(STACK_LOG_CAP);
    while len > 0 && !s.is_char_boundary(len) {
        len -= 1;
    }
    buf[..len].copy_from_slice(&s.as_bytes()[..len]);
    core::str::from_utf8(&buf[..len]).unwrap_or("")
}
