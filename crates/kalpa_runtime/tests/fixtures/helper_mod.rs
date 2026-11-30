//! Native `.cdylib` test fixture compiled on-the-fly by `tests/helper_dll_e2e.rs`.
//!
//! # Intent
//!
//! Act as a realistic, self-contained C-ABI guest library exercising all active slots of the
//! frozen 13-slot `KalpaHostApi` contract without checking prebuilt binary `.dylib`/`.so`/`.dll`
//! artifacts into git.
//!
//! # How It Delivers
//!
//! This single source file is compiled into **three** distinct `.cdylib` binaries using `rustc`
//! `--cfg` flags:
//!
//! 1. **Default (`v1`)**: Exercises all 5 E2E integration checks in `helper_dll_e2e.rs`:
//!    - **ModHeap sandboxing**: Installs [`ModAllocator`] as `#[global_allocator]` routing
//!      `Vec`/`HashMap` churn through Slots `7..=9`, then intentionally triggers a quota-breaching
//!      8 MiB allocation to prove the host returns null cleanly.
//!    - **Resource migration & survivor retention**: Registers POD resource `HelperCfg` (`v1`),
//!      tunes it live via Slot 4 `res_ptr`, and spawns a POD `survivor` entity (`HelperPod` +
//!      `SurfaceParams`) that must outlive module unload.
//!    - **Dynamic states**: Registers `GameState` (`0` default, `1` active), handles
//!      `OnEnter(0)`, `OnExit(0)`, `OnEnter(1)`, spawns `state0_doomed` with `KalpaDespawnOnExit`,
//!      and transitions `0 -> 1` via `KalpaCmd::SetState`.
//!    - **Observer depth cap**: Registers `obs_loop` on `LoopEvent`, which triggers
//!      itself synchronously until `kalpa_runtime` halts recursion at `MAX_OBSERVER_DEPTH = 16`.
//!    - **TempSlot hierarchy, messages, TransformLayout, summary_tick**: Builds a
//!      `parent_node -> child_node` hierarchy via `EntityTarget::Temp(1)`, reads `TransformLayout`
//!      via Slot 4, sends/reads `PingMsg` across ticks via `QUERY_KIND_MESSAGE` persistent cursors,
//!      and validates Bevy `0.20.1` `Changed<Counter>` gating via `ChunkCallbackFn`'s dirty bitmask.
//! 2. **`--cfg feature="v2"`**: Hot-reload successor with a **reordered and extended** `HelperCfg`
//!    layout (`beta`, `alpha`, new `gamma: u64` default `0xCAFE_BABE_1234_5678`) verifying in-place
//!    field-wise POD resource migration.
//! 3. **`--cfg feature="bad_comp"`**: Resizes dense component `HelperPod` (adding `extra: u32`) to
//!    verify that live component layout changes are rejected with `ModLoadError::SchemaMismatch`.
//!
//! # Constraints & Two-Step Registration Handshake (`kalpa_module_init`)
//!
//! 1. **Schema declaration**: Call Slot 0 (`register_module`) with component/resource/message/event/state
//!    descriptors so the host allocates `HandleId`s for every type.
//! 2. **Handle resolution**: Call Slot 1 (`resolve_handle`) to fetch each `HandleId` into static atomics.
//! 3. **System & observer binding**: Call Slot 0 again with system/observer descriptors referencing
//!    those resolved handles.
//!
//! # Outcomes
//!
//! Each check writes observable POD results (`heap_report`, `v2_migrated`, `state1_entered`,
//! `obs_report`, `layout_report`, `msg_report_t*`, `dirty_report`) into Bevy entities so
//! `helper_dll_e2e.rs` can verify behavior cleanly across the C-ABI boundary.

use core::alloc::{GlobalAlloc, Layout};
use core::mem::{align_of, offset_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
#[cfg(not(feature = "v2"))]
use {core::ffi::c_void, std::collections::HashMap};

#[cfg(feature = "v2")]
use kalpa_abi::FIELD_TYPE_U64;
use kalpa_abi::{
    ABI_VERSION, COL_FLAG_READ, COMP_FLAG_DENSE, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE,
    COMP_FLAG_RESOURCE, CmdBuf, CmdComp, CmdWriter, ComponentDesc, EntityTarget, FIELD_TYPE_F32,
    FIELD_TYPE_U32, FieldDesc, HandleId, HostCtx, InlineStr, KalpaCmd, KalpaHostApi, KalpaResult,
    LoadCtx, ModCtx, ModuleDesc, RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG,
    RESOLVE_KIND_RES, RESOLVE_KIND_STATE, ResourceAccessDesc, StateDesc, StrView, SysCtx,
    SystemDesc, SystemEntryFn,
};
#[cfg(not(feature = "v2"))]
use kalpa_abi::{
    COL_FLAG_WRITE, ChunkView, EntityBits, FOR_EACH_SEQ, ObserverDesc, QUERY_KIND_ECS,
    QUERY_KIND_MESSAGE, QueryDesc, QueryTermDesc, TERM_FILTER_CHANGED, TransformLayout,
};

// ---------------------------------------------------------------------------
// Sandboxed Global Allocator (Slots 7..=9 -> host TalcLock ModHeap)
// ---------------------------------------------------------------------------

/// Custom `#[global_allocator]` forwarding all Rust heap allocations through ABI Slots `7..=9`.
struct ModAllocator;

/// Cached host vtable pointer stored during `kalpa_module_init`.
static API_PTR: AtomicPtr<KalpaHostApi> = AtomicPtr::new(ptr::null_mut());
/// Cached `*const HostCtx` stored during `kalpa_module_init` for Slot 12 logging/faults.
static HOST_CTX: AtomicPtr<HostCtx> = AtomicPtr::new(ptr::null_mut());
/// Cached `*mut ModCtx` stored during `kalpa_module_init` for Slots `7..=9` (`ModHeap`).
static MOD_CTX: AtomicPtr<ModCtx> = AtomicPtr::new(ptr::null_mut());

/// Loads the host API dispatch table if `kalpa_module_init` has initialized it.
fn host_api() -> Option<&'static KalpaHostApi> {
    let ptr = API_PTR.load(Ordering::Acquire);
    // SAFETY: `API_PTR` is written once in `kalpa_module_init` with a pointer to the host's
    // static `HOST_API` vtable, which remains valid for the entire loaded module lifetime.
    unsafe { ptr.as_ref() }
}

// SAFETY: Forwards guest allocations exclusively through frozen KalpaHostApi Slots 7..=9.
unsafe impl GlobalAlloc for ModAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(api) = host_api() else {
            return ptr::null_mut();
        };
        let mctx = MOD_CTX.load(Ordering::Acquire);
        let Some(f) = api.mem_alloc else {
            return ptr::null_mut();
        };
        if mctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `mctx` is the host-owned `ModCtx` for this DLL.
        unsafe { f(mctx, layout.size(), layout.align()) }
    }

    unsafe fn dealloc(&self, ptr_in: *mut u8, layout: Layout) {
        let Some(api) = host_api() else { return };
        let mctx = MOD_CTX.load(Ordering::Acquire);
        let Some(f) = api.mem_dealloc else { return };
        if mctx.is_null() || ptr_in.is_null() {
            return;
        }
        // SAFETY: `ptr_in` was allocated by `mem_alloc` with `layout`.
        unsafe { f(mctx, ptr_in, layout.size(), layout.align()) };
    }

    unsafe fn realloc(&self, ptr_in: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Some(api) = host_api() else {
            return ptr::null_mut();
        };
        let mctx = MOD_CTX.load(Ordering::Acquire);
        let Some(f) = api.mem_realloc else {
            return ptr::null_mut();
        };
        if mctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `ptr_in` was allocated by `mem_alloc` with `layout`.
        unsafe { f(mctx, ptr_in, layout.size(), layout.align(), new_size) }
    }
}

#[global_allocator]
static ALLOC: ModAllocator = ModAllocator;

// ---------------------------------------------------------------------------
// ABI-Matching POD Component, Resource & Message Layouts
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone)]
struct SurfaceParamsPod {
    base_color: [f32; 4],
    emissive: [f32; 4],
    metallic: f32,
    roughness: f32,
    unlit: u8,
    alpha_mode: u8,
    cull_mode: u8,
    _pad: u8,
    shader_defs: u32,
    uv_scale: [f32; 2],
    uv_offset: [f32; 2],
}

impl Default for SurfaceParamsPod {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            unlit: 0,
            alpha_mode: 0,
            cull_mode: 0,
            _pad: 0,
            shader_defs: 0,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct ShaderUniformsPod {
    params: [[f32; 4]; 8],
}

#[cfg(not(feature = "v2"))]
#[repr(C)]
#[derive(Copy, Clone)]
struct KalpaDespawnOnExitPod {
    state: HandleId,
    variant: u32,
}

#[cfg(not(feature = "v2"))]
#[repr(C)]
#[derive(Copy, Clone)]
struct HelperCfg {
    alpha: f32,
    beta: u32,
}

#[cfg(feature = "v2")]
#[repr(C)]
#[derive(Copy, Clone)]
struct HelperCfg {
    beta: u32,
    alpha: f32,
    gamma: u64,
}

#[cfg(not(feature = "bad_comp"))]
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct HelperPod {
    val: u32,
}

#[cfg(feature = "bad_comp")]
#[repr(C)]
#[derive(Copy, Clone, Default)]
struct HelperPod {
    val: u32,
    #[allow(dead_code)]
    extra: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct Counter {
    val: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct PingMsg {
    val: u32,
}

// ---------------------------------------------------------------------------
// Resolved Handles & Cross-Tick Test Counters
// ---------------------------------------------------------------------------

static H_SURFACE: AtomicU32 = AtomicU32::new(0);
static H_UNIFORMS: AtomicU32 = AtomicU32::new(0);
static H_ENTITY_NAME: AtomicU32 = AtomicU32::new(0);
static H_DESPAWN_EXIT: AtomicU32 = AtomicU32::new(0);
static H_TRANSFORM_LAYOUT: AtomicU32 = AtomicU32::new(0);
static H_HELPER_CFG: AtomicU32 = AtomicU32::new(0);
static H_HELPER_POD: AtomicU32 = AtomicU32::new(0);
static H_COUNTER: AtomicU32 = AtomicU32::new(0);
static H_PING_MSG: AtomicU32 = AtomicU32::new(0);
static H_LOOP_EV: AtomicU32 = AtomicU32::new(0);
static H_GAME_STATE: AtomicU32 = AtomicU32::new(0);

#[cfg(not(feature = "v2"))]
static TICK: AtomicU32 = AtomicU32::new(0);
#[cfg(not(feature = "v2"))]
static OBS_DEPTH_HITS: AtomicU32 = AtomicU32::new(0);
#[cfg(not(feature = "v2"))]
static STATE_TRANSITION_LOG: AtomicU32 = AtomicU32::new(0);
#[cfg(not(feature = "v2"))]
static MSG_COUNT: AtomicU32 = AtomicU32::new(0);
#[cfg(not(feature = "v2"))]
static MSG_SUM: AtomicU32 = AtomicU32::new(0);
#[cfg(not(feature = "v2"))]
static DIRTY_SEEN_BITS: AtomicU32 = AtomicU32::new(0);
#[cfg(not(feature = "v2"))]
static LAST_COUNTER_VAL: AtomicU32 = AtomicU32::new(0);

/// Helper reading a resolved [`HandleId`] out of a static `AtomicU32` slot.
fn h(a: &AtomicU32) -> HandleId {
    HandleId(a.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// CmdBuf & Descriptor Construction Helpers
// ---------------------------------------------------------------------------

/// Views a fully initialized `#[repr(C)]` POD value as a raw byte slice.
///
/// # Safety
/// - `val` must be a `#[repr(C)]` POD value with no uninitialized padding bytes.
unsafe fn as_bytes<T>(val: &T) -> &[u8] {
    // SAFETY: Caller guarantees `val` has fully initialized POD bytes of size `size_of::<T>()`.
    unsafe { core::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Builds a [`CmdComp`] borrowing the raw bytes and alignment of a POD component value.
///
/// # Safety
/// - `val` must be a `#[repr(C)]` POD value with no uninitialized padding bytes.
unsafe fn pod_comp<'a, T>(handle: &AtomicU32, val: &'a T) -> CmdComp<'a> {
    CmdComp {
        comp: h(handle),
        align: align_of::<T>() as u32,
        // SAFETY: Forwarded from caller precondition.
        bytes: unsafe { as_bytes(val) },
    }
}

/// Initializes an empty [`CmdBuf`] sentinel ready for Slot 6 (`cmd_flush_or_grow`).
fn new_cmd_buf() -> CmdBuf {
    CmdBuf {
        ptr: NonNull::<u8>::dangling().as_ptr(),
        cursor: 0,
        cap: 0,
    }
}

/// Grows a worker-local [`CmdBuf`] via Slot 6 (`cmd_flush_or_grow`), runs `f` against a safe
/// [`CmdWriter`], and syncs the updated cursor back to the host.
fn with_cmd_writer(
    sys_ctx: *mut SysCtx,
    buf: &mut CmdBuf,
    min_bytes: usize,
    f: impl FnOnce(&mut CmdWriter<'_>),
) {
    let Some(api) = host_api() else { return };
    let Some(grow) = api.cmd_flush_or_grow else {
        return;
    };
    // SAFETY: `sys_ctx` and `buf` are valid pointers for this system invocation.
    if unsafe { grow(sys_ctx, buf, min_bytes) } != KalpaResult::OK {
        return;
    }
    // SAFETY: `buf` was just grown by `cmd_flush_or_grow` to at least `min_bytes`.
    if let Ok(mut writer) = unsafe { CmdWriter::from_cmd_buf(buf) } {
        f(&mut writer);
    }
    // Sync updated `buf.cursor` back into `WorkerSysCtx` (`min_bytes = 0` avoids reallocating).
    // SAFETY: `sys_ctx` and `buf` remain valid pointers.
    let _ = unsafe { grow(sys_ctx, buf, 0) };
}

/// Writes a `KalpaCmd::Spawn` record into `w` with the given parent, `TempSlot`, and components.
fn write_spawn(w: &mut CmdWriter<'_>, parent: EntityTarget, temp_slot: u32, comps: &[CmdComp<'_>]) {
    let _ = w.write(KalpaCmd::Spawn {
        parent,
        temp_slot,
        comps,
    });
}

/// Spawns a named report entity with `EntityName`, `SurfaceParams`, and optional `ShaderUniforms`.
fn spawn_named_surface(
    w: &mut CmdWriter<'_>,
    name: &str,
    surface: &SurfaceParamsPod,
    uniforms: Option<&ShaderUniformsPod>,
) {
    let ename = InlineStr::<64>::from_str_trunc(name);
    // SAFETY: `ename`, `surface`, and `uniforms` are fully initialized `#[repr(C)]` POD values.
    unsafe {
        let c0 = pod_comp(&H_ENTITY_NAME, &ename);
        let c1 = pod_comp(&H_SURFACE, surface);
        if let Some(u) = uniforms {
            let c2 = pod_comp(&H_UNIFORMS, u);
            write_spawn(w, EntityTarget::Root, 0, &[c0, c1, c2]);
        } else {
            write_spawn(w, EntityTarget::Root, 0, &[c0, c1]);
        }
    }
}

/// Builds a [`FieldDesc`] for a field on a `#[repr(C)]` struct using compile-time `offset_of!`.
macro_rules! pod_field {
    ($struct_ty:ty, $field:ident, $tag:expr, $field_ty:ty, $hash:expr) => {
        FieldDesc {
            name: StrView::from_static(stringify!($field)),
            type_hash: $hash,
            type_tag: $tag,
            offset: offset_of!($struct_ty, $field) as u32,
            size: size_of::<$field_ty>() as u32,
            align: align_of::<$field_ty>() as u32,
        }
    };
}

/// Builds a [`ComponentDesc`] for a plain POD component or message without reflection fields.
fn simple_comp_desc<T>(name: &'static str, schema_hash: u64, flags: u32) -> ComponentDesc {
    ComponentDesc {
        name: StrView::from_static(name),
        schema_hash,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size: size_of::<T>() as u32,
        align: align_of::<T>() as u32,
        flags,
        field_count: 0,
        required_count: 0,
    }
}

/// Builds a zero-sized [`ComponentDesc`] for a tag or empty global event.
fn zst_comp_desc(name: &'static str, schema_hash: u64, flags: u32) -> ComponentDesc {
    ComponentDesc {
        name: StrView::from_static(name),
        schema_hash,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size: 0,
        align: 1,
        flags,
        field_count: 0,
        required_count: 0,
    }
}

/// Builds an empty [`ModuleDesc`] pre-filled with the host ABI version and `"helper_mod"` name.
fn base_module_desc() -> ModuleDesc {
    ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("helper_mod"),
        components: ptr::null(),
        component_count: 0,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    }
}

/// Builds a baseline [`SystemDesc`] with no queries, resources, set edges, or state gates.
fn base_system_desc(
    name: &'static str,
    schedule: &'static str,
    entry: SystemEntryFn,
) -> SystemDesc {
    SystemDesc {
        name: StrView::from_static(name),
        schedule_name: StrView::from_static(schedule),
        set_name: StrView::EMPTY,
        before_set: StrView::EMPTY,
        after_set: StrView::EMPTY,
        entry_fn: Some(entry),
        queries: ptr::null(),
        resources: ptr::null(),
        schedule_state_handle: HandleId::INVALID,
        schedule_state_variant: 0,
        when_state_handle: HandleId::INVALID,
        when_state_variant: 0,
        query_count: 0,
        res_count: 0,
        flags: 0,
    }
}

// ---------------------------------------------------------------------------
// Version 1 Dynamic Systems & Recursive Observer
// ---------------------------------------------------------------------------

/// Runs tick-driven verification steps for `ModHeap`, `HelperCfg` tuning, `LoopEvent` recursion,
/// `TempSlot` hierarchies, `PingMsg` cursors, and `Counter` `summary_tick` gating.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_v1_main(sys_ctx: *mut SysCtx) {
    let Some(api) = host_api() else { return };
    let (Some(res_ptr_fn), Some(for_each_fn)) = (api.res_ptr, api.for_each_chunk) else {
        return;
    };

    let mut cmd_buf = new_cmd_buf();
    let tick = TICK.fetch_add(1, Ordering::Relaxed) + 1;

    match tick {
        1 => run_v1_tick1(sys_ctx, res_ptr_fn, &mut cmd_buf),
        2 => run_v1_tick2(sys_ctx, for_each_fn, &mut cmd_buf),
        3 => run_v1_tick3(sys_ctx, for_each_fn),
        _ => {}
    }

    // Read messages via Query 1 (`QUERY_KIND_MESSAGE`) on every tick to verify persistent cursors.
    unsafe extern "C" fn msg_cb(chunk: *const ChunkView, _ud: *mut c_void) -> u64 {
        // SAFETY: `chunk` points to a valid `QUERY_KIND_MESSAGE` `ChunkView`.
        unsafe {
            let ch = &*chunk;
            if (ch.flags & QUERY_KIND_MESSAGE) == 0 || !ch.entities.is_null() {
                return 0;
            }
            let col = &*ch.cols;
            for i in 0..ch.len {
                let m =
                    ptr::read_unaligned(col.ptr.add(i * size_of::<PingMsg>()).cast::<PingMsg>());
                MSG_COUNT.fetch_add(1, Ordering::Relaxed);
                MSG_SUM.fetch_add(m.val, Ordering::Relaxed);
            }
        }
        0
    }
    // SAFETY: `query_idx = 1` is `PingMsg` (`QUERY_KIND_MESSAGE`).
    let _ = unsafe { for_each_fn(sys_ctx, 1, FOR_EACH_SEQ, msg_cb, ptr::null_mut()) };

    with_cmd_writer(sys_ctx, &mut cmd_buf, 256, |w| {
        let mut msg_surf = SurfaceParamsPod::default();
        msg_surf.base_color = [
            MSG_COUNT.load(Ordering::Relaxed) as f32,
            MSG_SUM.load(Ordering::Relaxed) as f32,
            tick as f32,
            1.0,
        ];
        spawn_named_surface(w, &format!("msg_report_t{tick}"), &msg_surf, None);
    });
}

/// Tick 1: exercises `ModHeap` + OOM null, tunes `HelperCfg`, reads `TransformLayout`, spawns
/// `survivor`, `parent_node`/`child_node`, `dirty_target`, triggers `LoopEvent`, sends `[10, 20]`.
#[cfg(not(feature = "v2"))]
fn run_v1_tick1(
    sys_ctx: *mut SysCtx,
    res_ptr_fn: unsafe extern "C" fn(*mut SysCtx, u32, u8) -> *mut u8,
    cmd_buf: &mut CmdBuf,
) {
    // (a) ModHeap Vec + HashMap churn and clean OOM null return on 8 MiB quota breach.
    let mut vec_vals = Vec::with_capacity(64);
    let mut map = HashMap::new();
    for i in 0..32u32 {
        vec_vals.push(i * 2);
        map.insert(i, i + 1);
    }
    let churn_sum: u32 = vec_vals.iter().sum::<u32>() + map.values().sum::<u32>();
    let huge_layout = Layout::from_size_align(8 * 1024 * 1024, 16).ok();
    // SAFETY: Deliberately exceeds ModHeap quota; host returns null without aborting.
    let oom_ptr = huge_layout.map_or(ptr::null_mut(), |l| unsafe { std::alloc::alloc(l) });
    let oom_null = oom_ptr.is_null();
    if let (Some(l), false) = (huge_layout, oom_null) {
        // SAFETY: Only reached if unexpectedly allocated.
        unsafe { std::alloc::dealloc(oom_ptr, l) };
    }

    // (b) Tune HelperCfg live via Slot 4 `res_ptr(res_idx = 0, is_mut = 1)`.
    // SAFETY: `res_idx = 0` is mutable `HelperCfg`.
    let cfg_ptr = unsafe { res_ptr_fn(sys_ctx, 0, 1) };
    if !cfg_ptr.is_null() {
        // SAFETY: `cfg_ptr` points to `HelperCfg`.
        unsafe {
            ptr::write_unaligned(
                cfg_ptr.cast::<HelperCfg>(),
                HelperCfg {
                    alpha: 42.5,
                    beta: 777,
                },
            );
        }
    }

    // (e) Read TransformLayout via Slot 4 `res_ptr(res_idx = 1, is_mut = 0)`.
    // SAFETY: `res_idx = 1` is read-only `TransformLayout`.
    let tl_ptr = unsafe { res_ptr_fn(sys_ctx, 1, 0) };
    let tl = if tl_ptr.is_null() {
        TransformLayout::default()
    } else {
        // SAFETY: `tl_ptr` points to `TransformLayout`.
        unsafe { ptr::read_unaligned(tl_ptr.cast::<TransformLayout>()) }
    };

    with_cmd_writer(sys_ctx, cmd_buf, 4096, |w| {
        let mut heap_surf = SurfaceParamsPod::default();
        heap_surf.base_color = [churn_sum as f32, if oom_null { 1.0 } else { 0.0 }, 0.0, 1.0];
        spawn_named_surface(w, "heap_report", &heap_surf, None);

        // (b) Surviving POD entity (`HelperPod` + `SurfaceParams`) kept after unload.
        let surv_name = InlineStr::<64>::from_str_trunc("survivor");
        let pod = HelperPod {
            val: 99,
            ..Default::default()
        };
        let mut surv_surf = SurfaceParamsPod::default();
        surv_surf.roughness = 0.25;
        // SAFETY: POD structs have exact initialized byte representations.
        let surv_comps = unsafe {
            [
                pod_comp(&H_ENTITY_NAME, &surv_name),
                pod_comp(&H_HELPER_POD, &pod),
                pod_comp(&H_SURFACE, &surv_surf),
            ]
        };
        write_spawn(w, EntityTarget::Root, 0, &surv_comps);

        // (e) TransformLayout report entity.
        let mut u = ShaderUniformsPod::default();
        u.params[0] = [
            tl.size as f32,
            tl.align as f32,
            tl.translation_offset as f32,
            tl.rotation_offset as f32,
        ];
        u.params[1][0] = tl.scale_offset as f32;
        spawn_named_surface(w, "layout_report", &SurfaceParamsPod::default(), Some(&u));

        // (e) TempSlot parent + child hierarchy resolved during a single CmdBuf replay.
        let p_name = InlineStr::<64>::from_str_trunc("parent_node");
        let c_name = InlineStr::<64>::from_str_trunc("child_node");
        // SAFETY: `InlineStr<64>` is POD.
        let (p_comp, c_comp) = unsafe {
            (
                pod_comp(&H_ENTITY_NAME, &p_name),
                pod_comp(&H_ENTITY_NAME, &c_name),
            )
        };
        write_spawn(w, EntityTarget::Root, 1, &[p_comp]);
        write_spawn(w, EntityTarget::Temp(1), 2, &[c_comp]);

        // (d) Trigger self-recursive LoopEvent (capped at MAX_OBSERVER_DEPTH = 16).
        let _ = w.write(KalpaCmd::Trigger {
            target: EntityTarget::Root,
            event: h(&H_LOOP_EV),
            bytes: &[],
        });

        // (e) Send initial messages [10, 20] and spawn `Counter { val: 1 }`.
        for val in [10u32, 20u32] {
            let msg = PingMsg { val };
            // SAFETY: `PingMsg` is POD.
            let _ = w.write(KalpaCmd::SendMsg {
                msg: h(&H_PING_MSG),
                bytes: unsafe { as_bytes(&msg) },
            });
        }
        let cnt = Counter { val: 1 };
        let cnt_name = InlineStr::<64>::from_str_trunc("dirty_target");
        // SAFETY: `InlineStr<64>` and `Counter` are POD.
        let cnt_comps = unsafe {
            [
                pod_comp(&H_ENTITY_NAME, &cnt_name),
                pod_comp(&H_COUNTER, &cnt),
            ]
        };
        write_spawn(w, EntityTarget::Root, 0, &cnt_comps);
    });
}

/// Tick 2: visits `Counter` returning dirty mask `0` (keeps `Changed<Counter>` quiet), sends `[30]`,
/// and reports observer depth hits from Tick 1.
#[cfg(not(feature = "v2"))]
fn run_v1_tick2(
    sys_ctx: *mut SysCtx,
    for_each_fn: unsafe extern "C" fn(
        *mut SysCtx,
        u32,
        u32,
        kalpa_abi::ChunkCallbackFn,
        *mut c_void,
    ) -> KalpaResult,
    cmd_buf: &mut CmdBuf,
) {
    unsafe extern "C" fn clean_cb(_chunk: *const ChunkView, _ud: *mut c_void) -> u64 {
        0
    }
    // SAFETY: `query_idx = 0` is `Counter (WRITE)`. Returning 0 keeps `summary_tick` clean.
    let _ = unsafe { for_each_fn(sys_ctx, 0, FOR_EACH_SEQ, clean_cb, ptr::null_mut()) };

    with_cmd_writer(sys_ctx, cmd_buf, 512, |w| {
        let m3 = PingMsg { val: 30 };
        // SAFETY: `PingMsg` is POD.
        let _ = w.write(KalpaCmd::SendMsg {
            msg: h(&H_PING_MSG),
            bytes: unsafe { as_bytes(&m3) },
        });
        let mut obs_surf = SurfaceParamsPod::default();
        obs_surf.metallic = OBS_DEPTH_HITS.load(Ordering::Relaxed) as f32;
        spawn_named_surface(w, "obs_report", &obs_surf, None);
    });
}

/// Tick 3: mutates `Counter (+= 10)`, stamps per-row `changed_ticks`, and returns dirty mask `1<<0`
/// so Bevy's `summary_tick` wakes `sys_changed_reader`.
#[cfg(not(feature = "v2"))]
fn run_v1_tick3(
    sys_ctx: *mut SysCtx,
    for_each_fn: unsafe extern "C" fn(
        *mut SysCtx,
        u32,
        u32,
        kalpa_abi::ChunkCallbackFn,
        *mut c_void,
    ) -> KalpaResult,
) {
    unsafe extern "C" fn dirty_cb(chunk: *const ChunkView, _ud: *mut c_void) -> u64 {
        // SAFETY: `chunk` and `col` are valid for `ch.len` rows.
        unsafe {
            let ch = &*chunk;
            let col = &*ch.cols;
            for i in 0..ch.len {
                let c = col.ptr.add(i * size_of::<Counter>()).cast::<Counter>();
                let mut val = ptr::read_unaligned(c);
                val.val += 10;
                ptr::write_unaligned(c, val);
                ptr::write_unaligned(col.changed_ticks.add(i), ch.this_run_tick);
            }
        }
        1u64 << 0
    }
    // SAFETY: `query_idx = 0` is `Counter (WRITE)`. Returning `1 << 0` bumps `summary_tick`.
    let _ = unsafe { for_each_fn(sys_ctx, 0, FOR_EACH_SEQ, dirty_cb, ptr::null_mut()) };
}

/// Runs after `writer_set` and records which ticks (`1..=3`) triggered `Changed<Counter>`.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_changed_reader(sys_ctx: *mut SysCtx) {
    let Some(api) = host_api() else { return };
    let Some(for_each_fn) = api.for_each_chunk else {
        return;
    };
    let tick = TICK.load(Ordering::Relaxed);
    let mut hit = 0u32;

    unsafe extern "C" fn changed_cb(chunk: *const ChunkView, ud: *mut c_void) -> u64 {
        // SAFETY: `ud` points to stack `hit: u32`, `chunk` is valid.
        unsafe {
            let ch = &*chunk;
            let col = &*ch.cols;
            if ch.len > 0 {
                let c = ptr::read_unaligned(col.ptr.cast::<Counter>());
                LAST_COUNTER_VAL.store(c.val, Ordering::Relaxed);
                *ud.cast::<u32>() = 1;
            }
        }
        0
    }
    // SAFETY: `query_idx = 0` is `Counter (READ | TERM_FILTER_CHANGED)`.
    let _ = unsafe {
        for_each_fn(
            sys_ctx,
            0,
            FOR_EACH_SEQ,
            changed_cb,
            (&mut hit as *mut u32).cast(),
        )
    };
    if hit != 0 && (1..=3).contains(&tick) {
        DIRTY_SEEN_BITS.fetch_or(1 << (tick - 1), Ordering::Relaxed);
    }
    if tick == 3 {
        let bits = DIRTY_SEEN_BITS.load(Ordering::Relaxed);
        let mut cmd_buf = new_cmd_buf();
        with_cmd_writer(sys_ctx, &mut cmd_buf, 256, |w| {
            let mut surf = SurfaceParamsPod::default();
            surf.base_color = [
                (bits & 1) as f32,
                ((bits >> 1) & 1) as f32,
                ((bits >> 2) & 1) as f32,
                LAST_COUNTER_VAL.load(Ordering::Relaxed) as f32,
            ];
            spawn_named_surface(w, "dirty_report", &surf, None);
        });
    }
}

/// `OnEnter(GameState::0)`: marks bit 0 and spawns `state0_doomed` tagged with `KalpaDespawnOnExit`.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_on_enter_0(sys_ctx: *mut SysCtx) {
    STATE_TRANSITION_LOG.fetch_or(1 << 0, Ordering::Relaxed);
    let mut cmd_buf = new_cmd_buf();
    with_cmd_writer(sys_ctx, &mut cmd_buf, 256, |w| {
        let name = InlineStr::<64>::from_str_trunc("state0_doomed");
        let despawn = KalpaDespawnOnExitPod {
            state: h(&H_GAME_STATE),
            variant: 0,
        };
        // SAFETY: `InlineStr<64>` and `KalpaDespawnOnExitPod` are POD.
        let comps = unsafe {
            [
                pod_comp(&H_ENTITY_NAME, &name),
                pod_comp(&H_DESPAWN_EXIT, &despawn),
            ]
        };
        write_spawn(w, EntityTarget::Root, 0, &comps);
    });
}

/// `OnExit(GameState::0)`: marks bit 1.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_on_exit_0(_sys_ctx: *mut SysCtx) {
    STATE_TRANSITION_LOG.fetch_or(1 << 1, Ordering::Relaxed);
}

/// `OnEnter(GameState::1)`: marks bit 2 and spawns `state1_entered` reporting transition mask `0b111`.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_on_enter_1(sys_ctx: *mut SysCtx) {
    let bits = STATE_TRANSITION_LOG.fetch_or(1 << 2, Ordering::Relaxed) | (1 << 2);
    let mut cmd_buf = new_cmd_buf();
    with_cmd_writer(sys_ctx, &mut cmd_buf, 256, |w| {
        let mut surf = SurfaceParamsPod::default();
        surf.base_color = [bits as f32, 0.0, 0.0, 1.0];
        spawn_named_surface(w, "state1_entered", &surf, None);
    });
}

/// Runs while `in_state(GameState::0)` and queues a transition into `GameState::1`.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_state0_driver(sys_ctx: *mut SysCtx) {
    let mut cmd_buf = new_cmd_buf();
    with_cmd_writer(sys_ctx, &mut cmd_buf, 64, |w| {
        let _ = w.write(KalpaCmd::SetState {
            state: h(&H_GAME_STATE),
            next_variant: 1,
            force: false,
        });
    });
}

/// Self-triggering synchronous observer validating `MAX_OBSERVER_DEPTH = 16`.
#[cfg(not(feature = "v2"))]
unsafe extern "C" fn obs_loop(
    sys_ctx: *mut SysCtx,
    _target: EntityBits,
    _event_ptr: *const u8,
    _event_len: usize,
) {
    OBS_DEPTH_HITS.fetch_add(1, Ordering::Relaxed);
    let mut cmd_buf = new_cmd_buf();
    with_cmd_writer(sys_ctx, &mut cmd_buf, 64, |w| {
        let _ = w.write(KalpaCmd::Trigger {
            target: EntityTarget::Root,
            event: h(&H_LOOP_EV),
            bytes: &[],
        });
    });
}

// ---------------------------------------------------------------------------
// Version 2 Dynamic System (Hot-Reload POD Resource Migration Verification)
// ---------------------------------------------------------------------------

/// Reads migrated `HelperCfg` v2 via Slot 4 and writes its fields into `v2_migrated`'s uniforms.
#[cfg(feature = "v2")]
unsafe extern "C" fn sys_v2_report(sys_ctx: *mut SysCtx) {
    let Some(api) = host_api() else { return };
    let Some(res_ptr_fn) = api.res_ptr else {
        return;
    };
    // SAFETY: `res_idx = 0` is read-only `HelperCfg` (v2).
    let ptr = unsafe { res_ptr_fn(sys_ctx, 0, 0) };
    if ptr.is_null() {
        return;
    }
    // SAFETY: `ptr` points to migrated `HelperCfg` v2.
    let cfg = unsafe { ptr::read_unaligned(ptr.cast::<HelperCfg>()) };
    let mut cmd_buf = new_cmd_buf();
    with_cmd_writer(sys_ctx, &mut cmd_buf, 256, |w| {
        let mut u = ShaderUniformsPod::default();
        u.params[0] = [
            cfg.alpha,
            cfg.beta as f32,
            (cfg.gamma >> 32) as f32,
            (cfg.gamma & 0xFFFF_FFFF) as f32,
        ];
        u.params[1] = [
            f32::from_bits((cfg.gamma >> 32) as u32),
            f32::from_bits((cfg.gamma & 0xFFFF_FFFF) as u32),
            0.0,
            0.0,
        ];
        spawn_named_surface(w, "v2_migrated", &SurfaceParamsPod::default(), Some(&u));
    });
}

// ---------------------------------------------------------------------------
// Two-Step Module Registration Entrypoint
// ---------------------------------------------------------------------------

/// Resolves all builtin and fixture handles via Slot 1 (`resolve_handle`) into static atomics.
fn resolve_all(
    resolve: unsafe extern "C" fn(*const HostCtx, u32, StrView, u64, *mut HandleId) -> KalpaResult,
    hctx: *const HostCtx,
) -> KalpaResult {
    let items: &[(u32, &str, &AtomicU32)] = &[
        (RESOLVE_KIND_COMP, "SurfaceParams", &H_SURFACE),
        (RESOLVE_KIND_COMP, "ShaderUniforms", &H_UNIFORMS),
        (RESOLVE_KIND_COMP, "EntityName", &H_ENTITY_NAME),
        (RESOLVE_KIND_COMP, "KalpaDespawnOnExit", &H_DESPAWN_EXIT),
        (RESOLVE_KIND_RES, "TransformLayout", &H_TRANSFORM_LAYOUT),
        (RESOLVE_KIND_RES, "HelperCfg", &H_HELPER_CFG),
        (RESOLVE_KIND_COMP, "HelperPod", &H_HELPER_POD),
        (RESOLVE_KIND_COMP, "Counter", &H_COUNTER),
        (RESOLVE_KIND_MSG, "PingMsg", &H_PING_MSG),
        (RESOLVE_KIND_EVENT, "LoopEvent", &H_LOOP_EV),
        (RESOLVE_KIND_STATE, "GameState", &H_GAME_STATE),
    ];
    for &(kind, name, slot) in items {
        let mut out = HandleId::INVALID;
        // SAFETY: `hctx` and `&mut out` are valid pointers.
        let rc = unsafe {
            resolve(
                hctx,
                kind,
                StrView::from_raw(name.as_ptr(), name.len()),
                0,
                &mut out,
            )
        };
        if rc != KalpaResult::OK {
            return rc;
        }
        slot.store(out.0, Ordering::Relaxed);
    }
    KalpaResult::OK
}

/// Registers systems and observers for the default (`v1` / `bad_comp`) build after handle resolution.
#[cfg(not(feature = "v2"))]
fn register_systems_and_observers(
    register_module: unsafe extern "C" fn(*mut LoadCtx, *const ModuleDesc) -> KalpaResult,
    load_ctx: *mut LoadCtx,
) -> KalpaResult {
    let q_counter_rw_term = QueryTermDesc {
        component: h(&H_COUNTER),
        flags: COL_FLAG_WRITE,
    };
    let q_ping_term = QueryTermDesc {
        component: h(&H_PING_MSG),
        flags: COL_FLAG_READ,
    };
    let q_main = [
        QueryDesc {
            terms: &q_counter_rw_term,
            term_count: 1,
            flags: QUERY_KIND_ECS,
        },
        QueryDesc {
            terms: &q_ping_term,
            term_count: 1,
            flags: QUERY_KIND_MESSAGE,
        },
    ];
    let r_main = [
        ResourceAccessDesc {
            handle: h(&H_HELPER_CFG),
            flags: COL_FLAG_WRITE,
        },
        ResourceAccessDesc {
            handle: h(&H_TRANSFORM_LAYOUT),
            flags: COL_FLAG_READ,
        },
    ];
    let q_changed_term = QueryTermDesc {
        component: h(&H_COUNTER),
        flags: COL_FLAG_READ | TERM_FILTER_CHANGED,
    };
    let q_changed = [QueryDesc {
        terms: &q_changed_term,
        term_count: 1,
        flags: QUERY_KIND_ECS,
    }];

    let mut s_main = base_system_desc("sys_v1_main", "Update", sys_v1_main);
    s_main.set_name = StrView::from_static("writer_set");
    s_main.queries = q_main.as_ptr();
    s_main.query_count = q_main.len() as u16;
    s_main.resources = r_main.as_ptr();
    s_main.res_count = r_main.len() as u16;

    let mut s_changed = base_system_desc("sys_changed_reader", "Update", sys_changed_reader);
    s_changed.after_set = StrView::from_static("writer_set");
    s_changed.queries = q_changed.as_ptr();
    s_changed.query_count = q_changed.len() as u16;

    let state_sys = |name, sched, variant, entry| {
        let mut s = base_system_desc(name, sched, entry);
        s.schedule_state_handle = h(&H_GAME_STATE);
        s.schedule_state_variant = variant;
        s
    };
    let mut s_drv = base_system_desc("sys_state0_driver", "Update", sys_state0_driver);
    s_drv.when_state_handle = h(&H_GAME_STATE);
    s_drv.when_state_variant = 0;

    let systems = [
        s_main,
        s_changed,
        state_sys("sys_on_enter_0", "OnEnter", 0, sys_on_enter_0),
        state_sys("sys_on_exit_0", "OnExit", 0, sys_on_exit_0),
        state_sys("sys_on_enter_1", "OnEnter", 1, sys_on_enter_1),
        s_drv,
    ];
    let observers = [ObserverDesc {
        name: StrView::from_static("obs_loop"),
        event_handle: h(&H_LOOP_EV),
        query_count: 0,
        target_entity: EntityBits::INVALID,
        entry_fn: Some(obs_loop),
        queries: ptr::null(),
        resources: ptr::null(),
        res_count: 0,
        flags: 0,
    }];

    let mut runtime_desc = base_module_desc();
    runtime_desc.systems = systems.as_ptr();
    runtime_desc.system_count = systems.len() as u32;
    runtime_desc.observers = observers.as_ptr();
    runtime_desc.observer_count = observers.len() as u32;

    // SAFETY: `load_ctx` and `&runtime_desc` are valid pointers for Slot 0 registration.
    unsafe { register_module(load_ctx, &runtime_desc) }
}

/// Registers the `v2` hot-reload reporting system after handle resolution.
#[cfg(feature = "v2")]
fn register_systems_and_observers(
    register_module: unsafe extern "C" fn(*mut LoadCtx, *const ModuleDesc) -> KalpaResult,
    load_ctx: *mut LoadCtx,
) -> KalpaResult {
    let r_v2 = [ResourceAccessDesc {
        handle: h(&H_HELPER_CFG),
        flags: COL_FLAG_READ,
    }];
    let mut s_v2 = base_system_desc("sys_v2_report", "Update", sys_v2_report);
    s_v2.resources = r_v2.as_ptr();
    s_v2.res_count = r_v2.len() as u16;
    let systems = [s_v2];

    let mut runtime_desc = base_module_desc();
    runtime_desc.systems = systems.as_ptr();
    runtime_desc.system_count = systems.len() as u32;

    // SAFETY: `load_ctx` and `&runtime_desc` are valid pointers for Slot 0 registration.
    unsafe { register_module(load_ctx, &runtime_desc) }
}

/// Native `.cdylib` entrypoint resolved by `World::load_native_dll`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kalpa_module_init(
    api: *const KalpaHostApi,
    load_ctx: *mut LoadCtx,
    host_ctx: *const HostCtx,
    mod_ctx: *mut ModCtx,
) -> KalpaResult {
    if api.is_null() || load_ctx.is_null() || host_ctx.is_null() || mod_ctx.is_null() {
        return KalpaResult::ERR_NULL_PTR;
    }
    API_PTR.store(api.cast_mut(), Ordering::Release);
    HOST_CTX.store(host_ctx.cast_mut(), Ordering::Release);
    MOD_CTX.store(mod_ctx, Ordering::Release);

    // SAFETY: `api` is non-null and matches the host's static `KalpaHostApi` vtable.
    let (register_module, resolve_handle) = unsafe {
        let Some(reg) = (*api).register_module else {
            return KalpaResult::ERR_UNSUPPORTED;
        };
        let Some(res) = (*api).resolve_handle else {
            return KalpaResult::ERR_UNSUPPORTED;
        };
        (reg, res)
    };

    #[cfg(not(feature = "v2"))]
    let (cfg_fields, cfg_default, cfg_hash) = (
        [
            pod_field!(HelperCfg, alpha, FIELD_TYPE_F32, f32, 0xA1F0_0001),
            pod_field!(HelperCfg, beta, FIELD_TYPE_U32, u32, 0xB37A_0002),
        ],
        HelperCfg {
            alpha: 1.0,
            beta: 10,
        },
        0x1111_0001u64,
    );

    #[cfg(feature = "v2")]
    let (cfg_fields, cfg_default, cfg_hash) = (
        [
            pod_field!(HelperCfg, beta, FIELD_TYPE_U32, u32, 0xB37A_0002),
            pod_field!(HelperCfg, alpha, FIELD_TYPE_F32, f32, 0xA1F0_0001),
            pod_field!(HelperCfg, gamma, FIELD_TYPE_U64, u64, 0x6AAA_0003),
        ],
        HelperCfg {
            beta: 0,
            alpha: 0.0,
            gamma: 0xCAFE_BABE_1234_5678,
        },
        0x2222_0002u64,
    );

    let pod_hash = if cfg!(feature = "bad_comp") {
        0x3333_0002u64
    } else {
        0x3333_0001u64
    };

    let comps = [
        ComponentDesc {
            name: StrView::from_static("HelperCfg"),
            schema_hash: cfg_hash,
            fields: cfg_fields.as_ptr(),
            default_bytes: (&cfg_default as *const HelperCfg).cast::<u8>(),
            required_comps: ptr::null(),
            size: size_of::<HelperCfg>() as u32,
            align: align_of::<HelperCfg>() as u32,
            flags: COMP_FLAG_RESOURCE,
            field_count: cfg_fields.len() as u16,
            required_count: 0,
        },
        simple_comp_desc::<HelperPod>("HelperPod", pod_hash, COMP_FLAG_DENSE),
        simple_comp_desc::<Counter>("Counter", 0x4444_0001, COMP_FLAG_DENSE),
        simple_comp_desc::<PingMsg>("PingMsg", 0x5555_0001, COMP_FLAG_MESSAGE),
        zst_comp_desc("LoopEvent", 0x6666_0001, COMP_FLAG_GLOBAL_EVENT),
    ];
    let states = [StateDesc {
        name: StrView::from_static("GameState"),
        parent_state: StrView::EMPTY,
        parent_variant: 0,
        variant_count: 2,
        default_variant: 0,
        _pad: 0,
    }];

    // Step 1 (Schema Declaration): register components, resources, messages, events, and states.
    let mut schema_desc = base_module_desc();
    schema_desc.components = comps.as_ptr();
    schema_desc.component_count = comps.len() as u32;
    schema_desc.states = states.as_ptr();
    schema_desc.state_count = states.len() as u32;

    // SAFETY: `load_ctx` and `&schema_desc` are valid pointers for Slot 0 registration.
    let schema_rc = unsafe { register_module(load_ctx, &schema_desc) };
    if schema_rc != KalpaResult::OK {
        return schema_rc;
    }

    // Resolve all handles before building system/observer descriptors.
    let rc_res = resolve_all(resolve_handle, host_ctx);
    if rc_res != KalpaResult::OK {
        return rc_res;
    }

    // Step 2 (Runtime Binding): register systems and observers referencing the resolved handles.
    register_systems_and_observers(register_module, load_ctx)
}
