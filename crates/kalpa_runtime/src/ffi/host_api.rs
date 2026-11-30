//! Frozen 13-slot `KalpaHostApi` C-ABI dispatch table (`0..=12`), strictly `nounwind`.
//!
//! # Intent
//!
//! Serve as the **single, permanent C-ABI contract** between the host `kalpa_runtime` and all
//! guest modules (`.kratu` JIT code and native `.cdylib` libraries), eliminating ABI version churn
//! as new commands, properties, or math leaves are added.
//!
//! # How It Delivers
//!
//! Every guest interaction flows through [`HOST_API`] (or the matching direct-linked symbols in
//! `jit_loader::host_api_syms`):
//!
//! | Slot | Function            | Context    | Purpose                                                 |
//! |------|---------------------|------------|---------------------------------------------------------|
//! | 0    | `register_module`   | `LoadCtx`  | Atomic 3-step registration of `ModuleDesc`              |
//! | 1    | `resolve_handle`    | `HostCtx`  | Init-time `(kind, name, hash) -> HandleId` lookup       |
//! | 2    | `for_each_chunk`    | `SysCtx`   | Unified sequential, parallel, and message-queue push    |
//! | 3    | `iter_next_chunk`   | `SysCtx`   | Reserved pull-iterator slot (returns `ERR_UNSUPPORTED`) |
//! | 4    | `res_ptr`           | `SysCtx`   | Declared singleton POD resource / state slot pointer    |
//! | 5    | `entity_get`        | `SysCtx`   | O(1) random entity lookup (`is_mut == 1` stamps ticks)  |
//! | 6    | `cmd_flush_or_grow` | `SysCtx`   | Grows worker-local 16 B-aligned `CmdBuf` slab           |
//! | 7    | `mem_alloc`         | `ModCtx`   | Per-module `ModHeap` allocation                         |
//! | 8    | `mem_realloc`       | `ModCtx`   | Per-module `ModHeap` reallocation                       |
//! | 9    | `mem_dealloc`       | `ModCtx`   | Per-module `ModHeap` deallocation                       |
//! | 10   | `spawn_task`        | `ModCtx`   | Reserved async task slot (returns `ERR_UNSUPPORTED`)    |
//! | 11   | `call_exported`     | `SysCtx`   | Zero-atomic synchronous call into registered export     |
//! | 12   | `log_or_fault`      | `HostCtx`  | Tracing log (`0..=4`) or fault disarm (`0xFF`)          |
//!
//! # Constraints & Order of Operations
//!
//! - **13-slot freeze:** Never add a 14th slot. New structural commands use `CmdBuf` opcodes; new
//!   async reads use `QUERY_KIND_MESSAGE`; new pure math uses direct-linked leaves or Slot 11.
//! - **`nounwind` panic barrier:** Every active slot runs inside [`ffi_guard`] (`catch_unwind`) so
//!   no Rust panic can unwind across `extern "C"`.
//! - **macOS stack-probe safety:** Slot 12 copies target/message strings into 512 B
//!   [`StackLogBuf`]s (`#[repr(C, align(16))]`) so FFI frames never trip `___chkstk_darwin`.
//! - **Atomic 3-step Slot 0 registration:**
//!   1. Validation (`validate_module_descs`): Pure validation before mutating any `World` state.
//!   2. Commit (`commit_module_descs`): Commit components, resources, message channels, states,
//!      and Slot 11 exports.
//!   3. System Compilation (`stage_systems` / `stage_observers`): Compile query/resource access
//!      tables into `LoadCtxData::staged`.
//!
//! # Outcomes
//!
//! Native `.cdylib` modules receive `&HOST_API` during `kalpa_module_init`, while Cranelift JIT
//! code calls the exact same `slot_*` implementations via direct symbol resolution.
//!
//! # Why `unsafe` Is Needed Here
//!
//! Every slot receives opaque C-ABI pointers (`*mut LoadCtx`, `*const HostCtx`, `*mut SysCtx`,
//! `*mut ModCtx`) and descriptor pointers from guest code, downcasting them through [`ctx_ref`] /
//! [`ctx_mut`] and forwarding `extern "C"` callbacks cleanly back into safe host helpers.
//!
//! # Examples
//!
//! ```rust,ignore
//! // Inside a native .cdylib module's `kalpa_module_init`:
//! let rc = unsafe { ((*api).register_module.unwrap())(load_ctx, &module_desc) };
//! assert_eq!(rc, KalpaResult::OK);
//! ```

use core::ffi::c_void;
use core::mem::{MaybeUninit, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use bevy::prelude::World;
use kalpa_abi::{
    ABI_VERSION, COL_FLAG_WRITE, COMP_FLAG_STATE, ChunkCallbackFn, ChunkView, CmdBuf,
    ComponentDesc, EntityBits, ExportedFnDesc, HandleId, HostCtx, KalpaHostApi, KalpaResult,
    LOG_LEVEL_DEBUG, LOG_LEVEL_ERROR, LOG_LEVEL_FAULT, LOG_LEVEL_INFO, LOG_LEVEL_TRACE,
    LOG_LEVEL_WARN, LoadCtx, ModCtx, ModuleDesc, ObserverDesc, QUERY_KIND_MESSAGE,
    QUERY_KIND_RELATION_TARGET, QueryDesc, QueryTermDesc, ResourceAccessDesc, StateDesc, StrView,
    SysCtx, SystemDesc, SystemEntryFn, TERM_FILTER_WITH, TERM_FILTER_WITHOUT, TaskFn,
};

use super::chunk_push::{
    CompiledQuery, CompiledQueryTerm, CompiledResAccess, WorkerSysCtx, entity_get_impl,
    for_each_chunk_impl, res_ptr_impl,
};
use super::mod_heap::ModHeap;
use super::registry::{
    DynamicMessageQueues, HandleKind, KalpaHostRegistry, slice_from_raw, str_from_view,
};
use crate::states::DynamicStates;

/// Stack scratch cap (`512 B`) keeping Slot 12 frames below macOS `___chkstk_darwin` probes.
const STACK_LOG_CAP: usize = 512;

/// 16-byte-aligned stack buffer holding truncated log target/message UTF-8 bytes in Slot 12.
#[repr(C, align(16))]
struct StackLogBuf {
    bytes: [u8; STACK_LOG_CAP],
}

/// Host-side per-module heap context passed to guests as `*mut ModCtx` (Slots `7..=9`).
pub(crate) struct ModCtxData {
    pub(crate) heap: ModHeap,
}

/// Host-side per-module general context passed to guests as `*const HostCtx` (Slots 1 and 12).
///
/// `registry_during_init` is populated strictly during `kalpa_module_init` and cleared back to
/// null via an RAII guard immediately upon return.
pub(crate) struct HostCtxData {
    pub(crate) faulted: Arc<AtomicBool>,
    pub(crate) registry_during_init: AtomicPtr<KalpaHostRegistry>,
}

/// Host-side registration context active exclusively during `kalpa_module_init` (Slot 0).
pub(crate) struct LoadCtxData<'w, 'h> {
    pub(crate) world: &'w mut World,
    pub(crate) registry_during_init: &'h AtomicPtr<KalpaHostRegistry>,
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

/// Pre-compiled system registration emitted by Slot 0 and installed by [`super::lifecycle_ffi`].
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

/// Pre-compiled observer registration emitted by Slot 0 and installed by [`super::lifecycle_ffi`].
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

// ---------------------------------------------------------------------------
// FFI Boundary Helpers (`nounwind` Guard & Typed Opaque Context Casts)
// ---------------------------------------------------------------------------

/// Prevents any Rust panic from unwinding across an `extern "C"` boundary, returning `fallback`.
#[inline]
fn ffi_guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Downcasts an opaque C-ABI const context pointer to `&T`, returning `None` on null.
///
/// # Safety
/// - When non-null, `ptr` MUST point to a live, properly aligned `T` valid for shared access over `'a`.
#[inline]
unsafe fn ctx_ref<'a, Opaque, T>(ptr: *const Opaque) -> Option<&'a T> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `ptr` points to a live, aligned `T` for `'a`.
    Some(unsafe { &*ptr.cast::<T>() })
}

/// Downcasts an opaque C-ABI mutable context pointer to `&mut T`, returning `None` on null.
///
/// # Safety
/// - When non-null, `ptr` MUST point to a live, unaliased, properly aligned `T` valid for `'a`.
#[inline]
unsafe fn ctx_mut<'a, Opaque, T>(ptr: *mut Opaque) -> Option<&'a mut T> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees non-null `ptr` points to a live, unaliased, aligned `T` for `'a`.
    Some(unsafe { &mut *ptr.cast::<T>() })
}

/// Copies a guest `ModuleDesc` safely through `MaybeUninit<ModuleDesc>` without forming `&ModuleDesc`
/// over potentially unaligned memory.
///
/// # Safety
/// - When non-null, `desc` MUST be readable for `size_of::<ModuleDesc>()` initialized bytes.
unsafe fn copy_module_desc(desc: *const ModuleDesc) -> Result<ModuleDesc, KalpaResult> {
    if desc.is_null() {
        return Err(KalpaResult::ERR_NULL_PTR);
    }
    let mut md = MaybeUninit::<ModuleDesc>::uninit();
    // SAFETY: `desc` is non-null and readable for `size_of::<ModuleDesc>()` bytes per caller contract.
    unsafe {
        ptr::copy_nonoverlapping(
            desc.cast::<u8>(),
            md.as_mut_ptr().cast::<u8>(),
            size_of::<ModuleDesc>(),
        );
        Ok(md.assume_init())
    }
}

// ---------------------------------------------------------------------------
// Module Registration Phases (Used by Slot 0)
// ---------------------------------------------------------------------------

/// Resolves each [`QueryDesc`] term against `registry` into a [`CompiledQuery`].
///
/// Enforces the `<= 63` data-term cap (`ChunkCallbackFn` uses bit 63 for `CHUNK_STOP`).
fn compile_queries(
    raw_queries: &[QueryDesc],
    registry: &KalpaHostRegistry,
) -> Result<Vec<CompiledQuery>, KalpaResult> {
    let mut out = Vec::with_capacity(raw_queries.len());
    for q in raw_queries {
        // SAFETY: `slice_from_raw` validates non-null when `term_count > 0`; `ModuleDesc` guarantees slice validity.
        let raw_terms = unsafe { slice_from_raw::<QueryTermDesc>(q.terms, q.term_count as usize)? };
        let is_message = (q.flags & QUERY_KIND_MESSAGE) != 0;
        let is_rel_target = (q.flags & QUERY_KIND_RELATION_TARGET) != 0;
        if is_rel_target && raw_terms.is_empty() {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        let mut terms = Vec::with_capacity(raw_terms.len());
        let mut data_term_indices = Vec::new();
        let mut schema_hash = 0u64;

        for (idx, t) in raw_terms.iter().enumerate() {
            let entry = registry
                .get(t.component)
                .ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if is_message {
                if entry.kind != HandleKind::Message {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
                if idx == 0 {
                    schema_hash = entry.schema_hash;
                }
            } else if is_rel_target && idx == 0 {
                if entry.kind != HandleKind::Relation && t.component != registry.child_of_handle {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
            } else if !matches!(entry.kind, HandleKind::Component | HandleKind::Relation) {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            let is_rel_header = is_rel_target && idx == 0;
            if !is_rel_header && (t.flags & COL_FLAG_WRITE) != 0 && entry.readonly {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            if !is_rel_header && (t.flags & (TERM_FILTER_WITH | TERM_FILTER_WITHOUT)) == 0 {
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

/// Resolves each [`ResourceAccessDesc`] into a [`CompiledResAccess`] (rejecting mutable state reads).
fn compile_resources(
    raw_res: &[ResourceAccessDesc],
    registry: &KalpaHostRegistry,
    states: Option<&DynamicStates>,
) -> Result<Vec<CompiledResAccess>, KalpaResult> {
    let mut out = Vec::with_capacity(raw_res.len());
    for r in raw_res {
        let entry = registry.get(r.handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        let writable = (r.flags & COL_FLAG_WRITE) != 0;
        match entry.kind {
            HandleKind::Resource => {
                if writable && entry.readonly {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
                out.push(CompiledResAccess {
                    handle: r.handle,
                    comp_id: entry.comp_id,
                    is_state: false,
                    state_slot_ptr: None,
                    writable,
                })
            }
            HandleKind::State => {
                if writable {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
                out.push(CompiledResAccess {
                    handle: r.handle,
                    comp_id: None,
                    is_state: true,
                    state_slot_ptr: states
                        .and_then(|s| s.pod_slot_ptr(r.handle))
                        .map(|p| p as usize),
                    writable: false,
                });
            }
            _ => return Err(KalpaResult::ERR_INVALID_ARG),
        }
    }
    Ok(out)
}

/// Decodes and compiles the `(queries, resources)` slices attached to either a `SystemDesc` or
/// `ObserverDesc`.
///
/// # Safety
/// - `q_ptr` (when `q_count > 0`) and `r_ptr` (when `r_count > 0`) MUST point to valid guest slices.
unsafe fn compile_accesses(
    q_ptr: *const QueryDesc,
    q_count: usize,
    r_ptr: *const ResourceAccessDesc,
    r_count: usize,
    reg: &KalpaHostRegistry,
    dyn_states: Option<&DynamicStates>,
) -> Result<(Vec<CompiledQuery>, Vec<CompiledResAccess>), KalpaResult> {
    // SAFETY: Caller guarantees descriptor slice validity when counts are non-zero.
    let raw_q = unsafe { slice_from_raw(q_ptr, q_count)? };
    // SAFETY: Caller guarantees descriptor slice validity when counts are non-zero.
    let raw_r = unsafe { slice_from_raw(r_ptr, r_count)? };
    Ok((
        compile_queries(raw_q, reg)?,
        compile_resources(raw_r, reg, dyn_states)?,
    ))
}

/// Dry-run validation of a system/observer's `(queries, resources)` slices against the current
/// registry plus projected handles from `comps`/`states` before `World` is mutated.
///
/// # Safety
/// - `q_ptr` (when `q_count > 0`) and `r_ptr` (when `r_count > 0`) MUST point to valid guest slices.
unsafe fn validate_accesses(
    q_ptr: *const QueryDesc,
    q_count: usize,
    r_ptr: *const ResourceAccessDesc,
    r_count: usize,
    reg: &KalpaHostRegistry,
    projected: &HashMap<HandleId, (HandleKind, bool)>,
) -> Result<(), KalpaResult> {
    // SAFETY: Caller guarantees descriptor slice validity when counts are non-zero.
    let raw_q = unsafe { slice_from_raw(q_ptr, q_count)? };
    // SAFETY: Caller guarantees descriptor slice validity when counts are non-zero.
    let raw_r = unsafe { slice_from_raw(r_ptr, r_count)? };

    let resolve_kind_ro = |h: HandleId| -> Option<(HandleKind, bool)> {
        reg.get(h)
            .map(|e| (e.kind, e.readonly))
            .or_else(|| projected.get(&h).copied())
    };

    for q in raw_q {
        // SAFETY: `slice_from_raw` validates non-null when `term_count > 0`; `ModuleDesc` guarantees slice validity.
        let raw_terms = unsafe { slice_from_raw::<QueryTermDesc>(q.terms, q.term_count as usize)? };
        let is_message = (q.flags & QUERY_KIND_MESSAGE) != 0;
        let is_rel_target = (q.flags & QUERY_KIND_RELATION_TARGET) != 0;
        if is_rel_target && raw_terms.is_empty() {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        let mut data_count = 0usize;
        for (idx, t) in raw_terms.iter().enumerate() {
            let (kind, readonly) =
                resolve_kind_ro(t.component).ok_or(KalpaResult::ERR_NOT_FOUND)?;
            if is_message {
                if kind != HandleKind::Message {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
            } else if is_rel_target && idx == 0 {
                if kind != HandleKind::Relation && t.component != reg.child_of_handle {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
            } else if !matches!(kind, HandleKind::Component | HandleKind::Relation) {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            let is_rel_header = is_rel_target && idx == 0;
            if !is_rel_header && (t.flags & COL_FLAG_WRITE) != 0 && readonly {
                return Err(KalpaResult::ERR_INVALID_ARG);
            }
            if !is_rel_header && (t.flags & (TERM_FILTER_WITH | TERM_FILTER_WITHOUT)) == 0 {
                data_count += 1;
            }
        }
        if data_count > 63 {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
    }

    for r in raw_r {
        let (kind, readonly) = resolve_kind_ro(r.handle).ok_or(KalpaResult::ERR_NOT_FOUND)?;
        let writable = (r.flags & COL_FLAG_WRITE) != 0;
        match kind {
            HandleKind::Resource => {
                if writable && readonly {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
            }
            HandleKind::State => {
                if writable {
                    return Err(KalpaResult::ERR_INVALID_ARG);
                }
            }
            _ => return Err(KalpaResult::ERR_INVALID_ARG),
        }
    }

    Ok(())
}

/// Validation step of Slot 0: pure checks on all module descriptors before touching `World`.
fn validate_module_descs(
    world: &World,
    comps: &[ComponentDesc],
    states: &[StateDesc],
    systems: &[SystemDesc],
    observers: &[ObserverDesc],
    exports: &[ExportedFnDesc],
) -> Result<(), (KalpaResult, String)> {
    let Some(reg) = world.get_resource::<KalpaHostRegistry>() else {
        return Err((KalpaResult::ERR_NOT_FOUND, "KalpaHostRegistry".to_owned()));
    };
    let mut projected = reg.validate_components(comps)?;

    let mut known_states: HashSet<&str> = HashSet::new();
    for desc in comps {
        if (desc.flags & COMP_FLAG_STATE) != 0
            && let Ok(name) = str_from_view(desc.name)
        {
            known_states.insert(name);
        }
    }
    let mut next_handle = (reg.entries().len() + 1 + projected.len()) as u32;

    let bad_arg = || (KalpaResult::ERR_INVALID_ARG, String::new());
    for s in states {
        let sname = str_from_view(s.name).map_err(|_| bad_arg())?;
        let pname = str_from_view(s.parent_state).map_err(|_| bad_arg())?;
        if !pname.is_empty()
            && !known_states.contains(pname)
            && reg.lookup_by_name(HandleKind::State, pname).is_none()
        {
            return Err((KalpaResult::ERR_NOT_FOUND, pname.to_owned()));
        }
        if !known_states.contains(sname) && reg.lookup_by_name(HandleKind::State, sname).is_none() {
            projected.insert(HandleId(next_handle), (HandleKind::State, false));
            next_handle = next_handle.saturating_add(1);
        }
        known_states.insert(sname);
    }
    for sys in systems {
        if sys.entry_fn.is_none()
            || str_from_view(sys.name).is_err()
            || str_from_view(sys.schedule_name).is_err()
        {
            return Err(bad_arg());
        }
        // SAFETY: `sys.queries` and `sys.resources` come from `ModuleDesc` validated by caller.
        unsafe {
            validate_accesses(
                sys.queries,
                sys.query_count as usize,
                sys.resources,
                sys.res_count as usize,
                reg,
                &projected,
            )
            .map_err(|e| (e, String::new()))?;
        }
    }
    for obs in observers {
        if obs.entry_fn.is_none() || str_from_view(obs.name).is_err() {
            return Err(bad_arg());
        }
        // SAFETY: `obs.queries` and `obs.resources` come from `ModuleDesc` validated by caller.
        unsafe {
            validate_accesses(
                obs.queries,
                obs.query_count as usize,
                obs.resources,
                obs.res_count as usize,
                reg,
                &projected,
            )
            .map_err(|e| (e, String::new()))?;
        }
    }
    for ex in exports {
        if ex.func.is_none() || str_from_view(ex.name).is_err() {
            return Err(bad_arg());
        }
    }
    Ok(())
}

/// Commit step of Slot 0: registers components, resources, message channels, states, and Slot 11 exports.
fn commit_module_descs(
    ctx: &mut LoadCtxData<'_, '_>,
    comps: &[ComponentDesc],
    states: &[StateDesc],
    exports: &[ExportedFnDesc],
) -> Result<Vec<HandleId>, (KalpaResult, String)> {
    // Clear `registry_during_init` before `try_resource_scope` temporarily removes
    // `KalpaHostRegistry` from `World`, then immediately refresh it with live provenance afterward.
    ctx.registry_during_init
        .store(ptr::null_mut(), Ordering::Release);
    let scope_res =
        ctx.world
            .try_resource_scope(|world, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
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
                    let pname = str_from_view(s.parent_state).map_err(|e| (e, String::new()))?;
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
                        dyn_states.register_state(sh, parent, s.variant_count, s.default_variant);
                        dyn_states.set_state_metadata(sh, sname, Vec::new());
                    }
                }
                let mut exported_handles = Vec::with_capacity(exports.len());
                for ex in exports {
                    let ename = str_from_view(ex.name).map_err(|e| (e, String::new()))?;
                    if let Some(func) = ex.func {
                        exported_handles.push(reg.register_exported_fn(ename, ex.sig_hash, func));
                    }
                }
                reg.refresh_exported_snapshot();
                Ok(exported_handles)
            });

    let refreshed_ptr = ctx
        .world
        .get_resource::<KalpaHostRegistry>()
        .map_or(ptr::null_mut(), |r| ptr::from_ref(r).cast_mut());
    ctx.registry_during_init
        .store(refreshed_ptr, Ordering::Release);

    scope_res.unwrap_or_else(|| Err((KalpaResult::ERR_NOT_FOUND, "KalpaHostRegistry".to_owned())))
}

/// System Compilation step of Slot 0: compiles raw [`SystemDesc`] slices into [`StagedSystem`] entries.
fn stage_systems(
    systems: &[SystemDesc],
    reg: &KalpaHostRegistry,
    dyn_states: Option<&DynamicStates>,
) -> Result<Vec<StagedSystem>, KalpaResult> {
    let mut staged = Vec::with_capacity(systems.len());
    for sys in systems {
        let entry_fn = sys.entry_fn.ok_or(KalpaResult::ERR_INVALID_ARG)?;
        let name = str_from_view(sys.name)
            .map_err(|_| KalpaResult::ERR_INVALID_ARG)?
            .to_owned();
        let schedule_name = str_from_view(sys.schedule_name)
            .map_err(|_| KalpaResult::ERR_INVALID_ARG)?
            .to_owned();
        // SAFETY: `sys.queries` and `sys.resources` come from a validated `ModuleDesc`.
        let (queries, resources) = unsafe {
            compile_accesses(
                sys.queries,
                sys.query_count as usize,
                sys.resources,
                sys.res_count as usize,
                reg,
                dyn_states,
            )?
        };
        staged.push(StagedSystem {
            name,
            schedule_name,
            set_name: str_from_view(sys.set_name).unwrap_or("").to_owned(),
            before_set: str_from_view(sys.before_set).unwrap_or("").to_owned(),
            after_set: str_from_view(sys.after_set).unwrap_or("").to_owned(),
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
    Ok(staged)
}

/// System Compilation step of Slot 0: compiles raw [`ObserverDesc`] slices into [`StagedObserver`] entries.
fn stage_observers(
    observers: &[ObserverDesc],
    reg: &KalpaHostRegistry,
    dyn_states: Option<&DynamicStates>,
) -> Result<Vec<StagedObserver>, KalpaResult> {
    let mut staged = Vec::with_capacity(observers.len());
    for obs in observers {
        let entry_fn = obs.entry_fn.ok_or(KalpaResult::ERR_INVALID_ARG)?;
        let name = str_from_view(obs.name)
            .map_err(|_| KalpaResult::ERR_INVALID_ARG)?
            .to_owned();
        // SAFETY: `obs.queries` and `obs.resources` come from a validated `ModuleDesc`.
        let (queries, resources) = unsafe {
            compile_accesses(
                obs.queries,
                obs.query_count as usize,
                obs.resources,
                obs.res_count as usize,
                reg,
                dyn_states,
            )?
        };
        staged.push(StagedObserver {
            name,
            event_handle: obs.event_handle,
            target_entity: obs.target_entity,
            entry_fn,
            queries,
            resources,
            flags: obs.flags,
        });
    }
    Ok(staged)
}

/// Executes the 3-step Slot 0 `register_module` pipeline against an aligned stack `ModuleDesc`.
fn register_module_inner(ctx: &mut LoadCtxData<'_, '_>, md: &ModuleDesc) -> KalpaResult {
    if md.struct_size != size_of::<ModuleDesc>() as u32 || md.abi_version != ABI_VERSION {
        ctx.last_error = Some((KalpaResult::ERR_SCHEMA_MISMATCH, "ABI".to_owned()));
        return KalpaResult::ERR_SCHEMA_MISMATCH;
    }

    let mod_name = match str_from_view(md.name) {
        Ok(s) if !s.is_empty() => s.to_owned(),
        Ok(_) => return KalpaResult::ERR_INVALID_ARG,
        Err(e) => return e,
    };

    // SAFETY: `slice_from_raw` validates non-null when count > 0; `ModuleDesc` guarantees slice validity.
    let (Ok(comps), Ok(states), Ok(systems), Ok(observers), Ok(exports)) = (unsafe {
        (
            slice_from_raw::<ComponentDesc>(md.components, md.component_count as usize),
            slice_from_raw::<StateDesc>(md.states, md.state_count as usize),
            slice_from_raw::<SystemDesc>(md.systems, md.system_count as usize),
            slice_from_raw::<ObserverDesc>(md.observers, md.observer_count as usize),
            slice_from_raw::<ExportedFnDesc>(md.exports, md.export_count as usize),
        )
    }) else {
        return KalpaResult::ERR_NULL_PTR;
    };

    // Validation: pure checks before mutating any world or registry state.
    if let Err((code, name)) =
        validate_module_descs(ctx.world, comps, states, systems, observers, exports)
    {
        if !name.is_empty() || code == KalpaResult::ERR_SCHEMA_MISMATCH {
            ctx.last_error = Some((code, name));
        }
        return code;
    }

    // Commit: register components, resources, message channels, states, and exported functions.
    let exported_handles = match commit_module_descs(ctx, comps, states, exports) {
        Ok(handles) => handles,
        Err((code, name)) => {
            ctx.last_error = Some((code, name));
            return code;
        }
    };

    // System Compilation: resolve system and observer descriptors against the updated registry.
    let Some(reg) = ctx.world.get_resource::<KalpaHostRegistry>() else {
        return KalpaResult::ERR_NOT_FOUND;
    };
    let dyn_states = ctx.world.get_resource::<DynamicStates>();
    let staged_systems = match stage_systems(systems, reg, dyn_states) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let staged_observers = match stage_observers(observers, reg, dyn_states) {
        Ok(o) => o,
        Err(e) => return e,
    };

    ctx.staged = Some(StagedModule {
        name: mod_name,
        systems: staged_systems,
        observers: staged_observers,
        exported_handles,
    });
    KalpaResult::OK
}

// ---------------------------------------------------------------------------
// Frozen 13-Slot `extern "C"` Entry Points (`0..=12`)
// ---------------------------------------------------------------------------

/// Slot 0: Validates and registers a `ModuleDesc` atomically (no partial commit on error).
///
/// # Safety
/// - `load_ctx` MUST be the valid host `*mut LoadCtx` passed to `kalpa_module_init`.
/// - `desc` MUST be a valid pointer to an initialized `ModuleDesc`.
unsafe extern "C" fn slot_register_module(
    load_ctx: *mut LoadCtx,
    desc: *const ModuleDesc,
) -> KalpaResult {
    ffi_guard(KalpaResult::ERR_FAULT, || {
        // SAFETY: `load_ctx` was created on the host stack exclusively for `kalpa_module_init`.
        let Some(ctx) = (unsafe { ctx_mut::<LoadCtx, LoadCtxData<'_, '_>>(load_ctx) }) else {
            return KalpaResult::ERR_NULL_PTR;
        };
        // SAFETY: Caller guarantees `desc` points to an initialized `ModuleDesc`.
        let md = match unsafe { copy_module_desc(desc) } {
            Ok(md) => md,
            Err(e) => return e,
        };
        register_module_inner(ctx, &md)
    })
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
    ffi_guard(KalpaResult::ERR_FAULT, || {
        if out_id.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        // SAFETY: `host_ctx` points to a live `HostCtxData` owned by the loading module.
        let Some(hctx) = (unsafe { ctx_ref::<HostCtx, HostCtxData>(host_ctx) }) else {
            return KalpaResult::ERR_NULL_PTR;
        };
        let Some(hkind) = HandleKind::from_resolve_kind(kind) else {
            return KalpaResult::ERR_INVALID_ARG;
        };
        let Ok(name_str) = str_from_view(name) else {
            return KalpaResult::ERR_INVALID_ARG;
        };
        let reg_ptr = hctx.registry_during_init.load(Ordering::Acquire);
        // SAFETY: `registry_during_init` is non-null only while `kalpa_module_init` borrows `World`.
        let Some(reg) = (unsafe { ctx_ref::<KalpaHostRegistry, KalpaHostRegistry>(reg_ptr) })
        else {
            return KalpaResult::ERR_INVALID_ARG;
        };
        match reg.resolve(hkind, name_str, expected_hash) {
            Ok(id) => {
                // SAFETY: `out_id` was checked non-null and is writable for one `HandleId`.
                unsafe { out_id.write(id) };
                KalpaResult::OK
            }
            Err(e) => e,
        }
    })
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
    ffi_guard(KalpaResult::ERR_FAULT, || {
        // SAFETY: `sys_ctx` points to the active stack-resident `WorkerSysCtx`.
        let Some(worker) = (unsafe { ctx_mut::<SysCtx, WorkerSysCtx<'_, '_>>(sys_ctx) }) else {
            return KalpaResult::ERR_NULL_PTR;
        };
        for_each_chunk_impl(worker, query_idx, flags, cb, user_data)
    })
}

/// Slot 3: Reserved pull-iterator slot (returns `ERR_UNSUPPORTED`).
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
    ffi_guard(ptr::null_mut(), || {
        // SAFETY: `sys_ctx` points to the active stack-resident `WorkerSysCtx`.
        let Some(worker) = (unsafe { ctx_ref::<SysCtx, WorkerSysCtx<'_, '_>>(sys_ctx) }) else {
            return ptr::null_mut();
        };
        res_ptr_impl(worker, res_idx, is_mut)
    })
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
    ffi_guard(ptr::null_mut(), || {
        // SAFETY: `sys_ctx` points to the active stack-resident `WorkerSysCtx`.
        let Some(worker) = (unsafe { ctx_ref::<SysCtx, WorkerSysCtx<'_, '_>>(sys_ctx) }) else {
            return ptr::null_mut();
        };
        entity_get_impl(worker, query_idx, entity, term_idx, is_mut)
    })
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
    ffi_guard(KalpaResult::ERR_FAULT, || {
        if sys_ctx.is_null() || cmd_buf.is_null() {
            return KalpaResult::ERR_NULL_PTR;
        }
        // SAFETY: `sys_ctx` points to a live stack-resident `WorkerSysCtx` and `cmd_buf` points to
        // a valid `CmdBuf` (which may alias `(*worker).cmd_buf`); `grow_cmd_buf_raw` accesses both
        // via disjoint field projection and raw reads/writes without co-existing `&mut` aliases.
        unsafe {
            WorkerSysCtx::grow_cmd_buf_raw(
                sys_ctx.cast::<WorkerSysCtx<'_, '_>>(),
                cmd_buf,
                min_bytes,
            )
        }
    })
}

/// Slot 7: Per-module isolated heap allocation (`ModHeap`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned `*mut ModCtx` (or null returns null).
unsafe extern "C" fn slot_mem_alloc(mod_ctx: *mut ModCtx, size: usize, align: usize) -> *mut u8 {
    ffi_guard(ptr::null_mut(), || {
        // SAFETY: `mod_ctx` points to a live `ModCtxData` owned by the calling module.
        let Some(ctx) = (unsafe { ctx_ref::<ModCtx, ModCtxData>(mod_ctx) }) else {
            return ptr::null_mut();
        };
        ctx.heap.alloc(size, align)
    })
}

/// Slot 8: Per-module isolated heap reallocation (`ModHeap`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned `*mut ModCtx`.
/// - If `ptr_in` is non-null and `old_size > 0`, `ptr_in` MUST have been allocated by this module's `ModHeap`.
unsafe extern "C" fn slot_mem_realloc(
    mod_ctx: *mut ModCtx,
    ptr_in: *mut u8,
    old_size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    ffi_guard(ptr::null_mut(), || {
        // SAFETY: `mod_ctx` points to a live `ModCtxData` owned by the calling module.
        let Some(ctx) = (unsafe { ctx_ref::<ModCtx, ModCtxData>(mod_ctx) }) else {
            return ptr::null_mut();
        };
        // SAFETY: Caller upholds allocation provenance preconditions for `ptr_in`.
        unsafe { ctx.heap.realloc(ptr_in, old_size, align, new_size) }
    })
}

/// Slot 9: Per-module isolated heap deallocation (`ModHeap`).
///
/// # Safety
/// - `mod_ctx` MUST be a valid host-owned `*mut ModCtx`.
/// - If `ptr_in` is non-null and `size > 0`, `ptr_in` MUST have been allocated by this module's `ModHeap`.
unsafe extern "C" fn slot_mem_dealloc(
    mod_ctx: *mut ModCtx,
    ptr_in: *mut u8,
    size: usize,
    align: usize,
) {
    ffi_guard((), || {
        // SAFETY: `mod_ctx` points to a live `ModCtxData` owned by the calling module.
        let Some(ctx) = (unsafe { ctx_ref::<ModCtx, ModCtxData>(mod_ctx) }) else {
            return;
        };
        // SAFETY: Caller upholds allocation provenance preconditions for `ptr_in`.
        unsafe { ctx.heap.dealloc(ptr_in, size, align) };
    });
}

/// Slot 10: Reserved async task-pool slot (returns `ERR_UNSUPPORTED`).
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

/// Slot 11: Zero-atomic synchronous dispatch to registered [`kalpa_abi::ExportedEntryFn`].
///
/// Unloads only happen at `ModLifecycleFlush` after `Last`, so reading from the immutable
/// `exported_fns` snapshot inside `Update`/`FixedUpdate` requires zero per-call atomics.
///
/// # Safety
/// - `sys_ctx` MUST be a valid host-owned `*mut SysCtx`.
/// - `args_ptr`, `ret_ptr`, and `out_ret_len` MUST satisfy [`kalpa_abi::ExportedEntryFn`] preconditions.
unsafe extern "C" fn slot_call_exported(
    sys_ctx: *mut SysCtx,
    fn_handle: HandleId,
    args_ptr: *const u8,
    args_len: usize,
    ret_ptr: *mut u8,
    ret_cap: usize,
    out_ret_len: *mut usize,
) -> KalpaResult {
    ffi_guard(KalpaResult::ERR_FAULT, || {
        // SAFETY: `sys_ctx` points to the active stack-resident `WorkerSysCtx`.
        let Some(worker) = (unsafe { ctx_ref::<SysCtx, WorkerSysCtx<'_, '_>>(sys_ctx) }) else {
            return KalpaResult::ERR_NULL_PTR;
        };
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
    })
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
    ffi_guard((), || {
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
                // SAFETY: `host_ctx` is either null or points to a live `HostCtxData`.
                if let Some(hctx) = unsafe { ctx_ref::<HostCtx, HostCtxData>(host_ctx) } {
                    hctx.faulted.store(true, Ordering::Release);
                }
            }
            _ => tracing::info!(target: "kalpa_guest", mod_target = tgt, "{txt}"),
        }
    });
}

/// Copies up to `STACK_LOG_CAP` valid UTF-8 bytes from a guest `StrView` into a stack buffer.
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
