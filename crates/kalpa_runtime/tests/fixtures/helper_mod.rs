use core::alloc::{GlobalAlloc, Layout};
use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::collections::HashMap;

use kalpa_abi::{
    ABI_VERSION, COL_FLAG_READ, COL_FLAG_WRITE, COMP_FLAG_DENSE, COMP_FLAG_GLOBAL_EVENT,
    COMP_FLAG_MESSAGE, COMP_FLAG_RESOURCE, ChunkView, CmdBuf, CmdComp, CmdWriter, ComponentDesc,
    EntityBits, EntityTarget, FIELD_TYPE_F32, FIELD_TYPE_U32, FOR_EACH_SEQ, FieldDesc, HandleId,
    HostCtx, InlineStr, KalpaCmd, KalpaHostApi, KalpaResult, LoadCtx, ModCtx, ModuleDesc,
    ObserverDesc, QUERY_KIND_ECS, QUERY_KIND_MESSAGE, QueryDesc, QueryTermDesc, RESOLVE_KIND_COMP,
    RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG, RESOLVE_KIND_RES, RESOLVE_KIND_STATE, ResourceAccessDesc,
    StateDesc, StrView, SysCtx, SystemDesc, TERM_FILTER_CHANGED, TransformLayout,
};
#[cfg(feature = "v2")]
use kalpa_abi::FIELD_TYPE_U64;

struct ModAllocator;

static API_PTR: AtomicPtr<KalpaHostApi> = AtomicPtr::new(ptr::null_mut());
static HOST_CTX: AtomicPtr<HostCtx> = AtomicPtr::new(ptr::null_mut());
static MOD_CTX: AtomicPtr<ModCtx> = AtomicPtr::new(ptr::null_mut());

// SAFETY: Forwards guest allocations exclusively through frozen KalpaHostApi Slots 7..=9.
unsafe impl GlobalAlloc for ModAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let api = API_PTR.load(Ordering::Acquire);
        let mctx = MOD_CTX.load(Ordering::Acquire);
        if api.is_null() || mctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `api` and `mctx` remain valid for the loaded module lifetime.
        let Some(f) = (unsafe { (*api).mem_alloc }) else {
            return ptr::null_mut();
        };
        // SAFETY: `mctx` is the host-owned `ModCtx` for this DLL.
        unsafe { f(mctx, layout.size(), layout.align()) }
    }

    unsafe fn dealloc(&self, ptr_in: *mut u8, layout: Layout) {
        let api = API_PTR.load(Ordering::Acquire);
        let mctx = MOD_CTX.load(Ordering::Acquire);
        if api.is_null() || mctx.is_null() || ptr_in.is_null() {
            return;
        }
        // SAFETY: `api` and `mctx` remain valid for the loaded module lifetime.
        let Some(f) = (unsafe { (*api).mem_dealloc }) else {
            return;
        };
        // SAFETY: `ptr_in` was allocated by `mem_alloc` with `layout`.
        unsafe { f(mctx, ptr_in, layout.size(), layout.align()) };
    }

    unsafe fn realloc(&self, ptr_in: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let api = API_PTR.load(Ordering::Acquire);
        let mctx = MOD_CTX.load(Ordering::Acquire);
        if api.is_null() || mctx.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `api` and `mctx` remain valid for the loaded module lifetime.
        let Some(f) = (unsafe { (*api).mem_realloc }) else {
            return ptr::null_mut();
        };
        // SAFETY: `ptr_in` was allocated by `mem_alloc` with `layout`.
        unsafe { f(mctx, ptr_in, layout.size(), layout.align(), new_size) }
    }
}

#[global_allocator]
static ALLOC: ModAllocator = ModAllocator;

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
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct ShaderUniformsPod {
    params: [[f32; 4]; 8],
}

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

// Resolved handles populated in `kalpa_module_init`.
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

static TICK: AtomicU32 = AtomicU32::new(0);
static OBS_DEPTH_HITS: AtomicU32 = AtomicU32::new(0);
static STATE_TRANSITION_LOG: AtomicU32 = AtomicU32::new(0);
static MSG_COUNT: AtomicU32 = AtomicU32::new(0);
static MSG_SUM: AtomicU32 = AtomicU32::new(0);
static DIRTY_SEEN_BITS: AtomicU32 = AtomicU32::new(0);
static LAST_COUNTER_VAL: AtomicU32 = AtomicU32::new(0);

fn h(a: &AtomicU32) -> HandleId {
    HandleId(a.load(Ordering::Relaxed))
}

unsafe fn as_bytes<T>(val: &T) -> &[u8] {
    // SAFETY: Caller passes a valid POD struct reference `val` of size `size_of::<T>()`.
    unsafe { core::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

fn new_cmd_buf() -> CmdBuf {
    CmdBuf {
        ptr: NonNull::<u8>::dangling().as_ptr(),
        cursor: 0,
        cap: 0,
    }
}

fn with_cmd_writer(
    sys_ctx: *mut SysCtx,
    buf: &mut CmdBuf,
    min_bytes: usize,
    f: impl FnOnce(&mut CmdWriter<'_>),
) {
    let api = API_PTR.load(Ordering::Acquire);
    if api.is_null() {
        return;
    }
    // SAFETY: `api` is valid for the loaded module lifetime.
    let Some(grow) = (unsafe { (*api).cmd_flush_or_grow }) else {
        return;
    };
    // SAFETY: `sys_ctx` and `buf` are valid pointers.
    if unsafe { grow(sys_ctx, buf, min_bytes) } != KalpaResult::OK {
        return;
    }
    // SAFETY: `buf` was just grown by `cmd_flush_or_grow` to >= `min_bytes`.
    if let Ok(mut writer) = unsafe { CmdWriter::from_cmd_buf(buf) } {
        f(&mut writer);
    }
    // Sync updated `buf.cursor` back into `WorkerSysCtx`.
    // SAFETY: `sys_ctx` and `buf` remain valid pointers; `min_bytes = 0` syncs cursor without reallocating.
    let _ = unsafe { grow(sys_ctx, buf, 0) };
}

fn spawn_named_surface(
    w: &mut CmdWriter<'_>,
    name: &str,
    surface: &SurfaceParamsPod,
    uniforms: Option<&ShaderUniformsPod>,
) {
    let ename = InlineStr::<64>::from_str_trunc(name);
    // SAFETY: `ename` and `surface` are valid `#[repr(C)]` POD values.
    let c0 = CmdComp {
        comp: h(&H_ENTITY_NAME),
        align: align_of::<InlineStr<64>>() as u32,
        bytes: unsafe { as_bytes(&ename) },
    };
    // SAFETY: `surface` is a valid `#[repr(C)]` POD value.
    let c1 = CmdComp {
        comp: h(&H_SURFACE),
        align: align_of::<SurfaceParamsPod>() as u32,
        bytes: unsafe { as_bytes(surface) },
    };
    if let Some(u) = uniforms {
        // SAFETY: `u` is a valid `#[repr(C)]` POD value.
        let c2 = CmdComp {
            comp: h(&H_UNIFORMS),
            align: align_of::<ShaderUniformsPod>() as u32,
            bytes: unsafe { as_bytes(u) },
        };
        let _ = w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 0,
            comps: &[c0, c1, c2],
        });
    } else {
        let _ = w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 0,
            comps: &[c0, c1],
        });
    }
}

#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_v1_main(sys_ctx: *mut SysCtx) {
    let api = API_PTR.load(Ordering::Acquire);
    if api.is_null() {
        return;
    }
    // SAFETY: `api` is valid for the loaded module lifetime.
    let (res_ptr_fn, for_each_fn) = unsafe {
        let Some(r) = (*api).res_ptr else { return };
        let Some(fe) = (*api).for_each_chunk else { return };
        (r, fe)
    };

    let mut cmd_buf = new_cmd_buf();
    let tick = TICK.fetch_add(1, Ordering::Relaxed) + 1;
    if tick == 1 {
        // (a) ModHeap Vec + HashMap churn and clean OOM null return.
        let mut vec_vals = Vec::with_capacity(64);
        let mut map = HashMap::new();
        for i in 0..32u32 {
            vec_vals.push(i * 2);
            map.insert(i, i + 1);
        }
        let churn_sum: u32 = vec_vals.iter().sum::<u32>() + map.values().sum::<u32>();
        let huge_layout = Layout::from_size_align(8 * 1024 * 1024, 16).ok();
        // SAFETY: Testing quota breach returns null without crashing host.
        let oom_ptr = huge_layout.map_or(ptr::null_mut(), |l| unsafe { std::alloc::alloc(l) });
        let oom_null = oom_ptr.is_null();
        if let (Some(l), false) = (huge_layout, oom_null) {
            // SAFETY: Only reached if unexpectedly allocated.
            unsafe { std::alloc::dealloc(oom_ptr, l) };
        }

        // (b) Tune HelperCfg live via Slot 4 `res_ptr(..., is_mut=1)`.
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

        // (e) Read TransformLayout via Slot 4 `res_ptr(..., is_mut=0)`.
        // SAFETY: `res_idx = 1` is read-only `TransformLayout`.
        let tl_ptr = unsafe { res_ptr_fn(sys_ctx, 1, 0) };
        let tl = if tl_ptr.is_null() {
            TransformLayout::default()
        } else {
            // SAFETY: `tl_ptr` points to `TransformLayout`.
            unsafe { ptr::read_unaligned(tl_ptr.cast::<TransformLayout>()) }
        };

        with_cmd_writer(sys_ctx, &mut cmd_buf, 4096, |w| {
            let mut heap_surf = SurfaceParamsPod::default();
            heap_surf.base_color = [churn_sum as f32, if oom_null { 1.0 } else { 0.0 }, 0.0, 1.0];
            spawn_named_surface(w, "heap_report", &heap_surf, None);

            // (b) Surviving POD entity with HelperPod + SurfaceParams.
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
                    CmdComp {
                        comp: h(&H_ENTITY_NAME),
                        align: align_of::<InlineStr<64>>() as u32,
                        bytes: as_bytes(&surv_name),
                    },
                    CmdComp {
                        comp: h(&H_HELPER_POD),
                        align: align_of::<HelperPod>() as u32,
                        bytes: as_bytes(&pod),
                    },
                    CmdComp {
                        comp: h(&H_SURFACE),
                        align: align_of::<SurfaceParamsPod>() as u32,
                        bytes: as_bytes(&surv_surf),
                    },
                ]
            };
            let _ = w.write(KalpaCmd::Spawn {
                parent: EntityTarget::Root,
                temp_slot: 0,
                comps: &surv_comps,
            });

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

            // (e) TempSlot parent + child hierarchy.
            let p_name = InlineStr::<64>::from_str_trunc("parent_node");
            let c_name = InlineStr::<64>::from_str_trunc("child_node");
            // SAFETY: Valid `InlineStr<64>` POD bytes.
            let p_comp = unsafe {
                CmdComp {
                    comp: h(&H_ENTITY_NAME),
                    align: align_of::<InlineStr<64>>() as u32,
                    bytes: as_bytes(&p_name),
                }
            };
            // SAFETY: Valid `InlineStr<64>` POD bytes.
            let c_comp = unsafe {
                CmdComp {
                    comp: h(&H_ENTITY_NAME),
                    align: align_of::<InlineStr<64>>() as u32,
                    bytes: as_bytes(&c_name),
                }
            };
            let _ = w.write(KalpaCmd::Spawn {
                parent: EntityTarget::Root,
                temp_slot: 1,
                comps: &[p_comp],
            });
            let _ = w.write(KalpaCmd::Spawn {
                parent: EntityTarget::Temp(1),
                temp_slot: 2,
                comps: &[c_comp],
            });

            // (d) Trigger recursive LoopEvent.
            let _ = w.write(KalpaCmd::Trigger {
                target: EntityTarget::Root,
                event: h(&H_LOOP_EV),
                bytes: &[],
            });

            // (e) Send initial messages [10, 20] and spawn Counter { val: 1 }.
            let m1 = PingMsg { val: 10 };
            let m2 = PingMsg { val: 20 };
            // SAFETY: `PingMsg` is a `#[repr(C)]` POD value.
            unsafe {
                let _ = w.write(KalpaCmd::SendMsg {
                    msg: h(&H_PING_MSG),
                    bytes: as_bytes(&m1),
                });
                let _ = w.write(KalpaCmd::SendMsg {
                    msg: h(&H_PING_MSG),
                    bytes: as_bytes(&m2),
                });
            }
            let cnt = Counter { val: 1 };
            let cnt_name = InlineStr::<64>::from_str_trunc("dirty_target");
            // SAFETY: `cnt_name` and `cnt` are `#[repr(C)]` POD values.
            let cnt_comps = unsafe {
                [
                    CmdComp {
                        comp: h(&H_ENTITY_NAME),
                        align: align_of::<InlineStr<64>>() as u32,
                        bytes: as_bytes(&cnt_name),
                    },
                    CmdComp {
                        comp: h(&H_COUNTER),
                        align: align_of::<Counter>() as u32,
                        bytes: as_bytes(&cnt),
                    },
                ]
            };
            let _ = w.write(KalpaCmd::Spawn {
                parent: EntityTarget::Root,
                temp_slot: 0,
                comps: &cnt_comps,
            });
        });
    } else if tick == 2 {
        unsafe extern "C" fn clean_cb(_chunk: *const ChunkView, _ud: *mut c_void) -> u64 {
            0
        }
        // SAFETY: `query_idx = 0` is `Counter (WRITE)`. Returning 0 keeps `summary_tick` clean.
        let _ = unsafe { for_each_fn(sys_ctx, 0, FOR_EACH_SEQ, clean_cb, ptr::null_mut()) };

        with_cmd_writer(sys_ctx, &mut cmd_buf, 512, |w| {
            let m3 = PingMsg { val: 30 };
            // SAFETY: `PingMsg` is POD.
            unsafe {
                let _ = w.write(KalpaCmd::SendMsg {
                    msg: h(&H_PING_MSG),
                    bytes: as_bytes(&m3),
                });
            }
            let mut obs_surf = SurfaceParamsPod::default();
            obs_surf.metallic = OBS_DEPTH_HITS.load(Ordering::Relaxed) as f32;
            spawn_named_surface(w, "obs_report", &obs_surf, None);
        });
    } else if tick == 3 {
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

    // Read messages via Query 1 (`QUERY_KIND_MESSAGE`) every tick.
    unsafe extern "C" fn msg_cb(chunk: *const ChunkView, _ud: *mut c_void) -> u64 {
        // SAFETY: `chunk` points to valid `QUERY_KIND_MESSAGE` `ChunkView`.
        unsafe {
            let ch = &*chunk;
            if (ch.flags & QUERY_KIND_MESSAGE) == 0 || !ch.entities.is_null() {
                return 0;
            }
            let col = &*ch.cols;
            for i in 0..ch.len {
                let m = ptr::read_unaligned(col.ptr.add(i * size_of::<PingMsg>()).cast::<PingMsg>());
                MSG_COUNT.fetch_add(1, Ordering::Relaxed);
                MSG_SUM.fetch_add(m.val, Ordering::Relaxed);
            }
        }
        0
    }
    // SAFETY: `query_idx = 1` is `PingMsg` `QUERY_KIND_MESSAGE`.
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

#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_changed_reader(sys_ctx: *mut SysCtx) {
    let api = API_PTR.load(Ordering::Acquire);
    if api.is_null() {
        return;
    }
    // SAFETY: `api` is valid.
    let Some(for_each_fn) = (unsafe { (*api).for_each_chunk }) else {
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
        // SAFETY: POD structs have exact byte representations.
        let comps = unsafe {
            [
                CmdComp {
                    comp: h(&H_ENTITY_NAME),
                    align: align_of::<InlineStr<64>>() as u32,
                    bytes: as_bytes(&name),
                },
                CmdComp {
                    comp: h(&H_DESPAWN_EXIT),
                    align: align_of::<KalpaDespawnOnExitPod>() as u32,
                    bytes: as_bytes(&despawn),
                },
            ]
        };
        let _ = w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 0,
            comps: &comps,
        });
    });
}

#[cfg(not(feature = "v2"))]
unsafe extern "C" fn sys_on_exit_0(_sys_ctx: *mut SysCtx) {
    STATE_TRANSITION_LOG.fetch_or(1 << 1, Ordering::Relaxed);
}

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

#[cfg(feature = "v2")]
unsafe extern "C" fn sys_v2_report(sys_ctx: *mut SysCtx) {
    let api = API_PTR.load(Ordering::Acquire);
    if api.is_null() {
        return;
    }
    // SAFETY: `api` is valid.
    let Some(res_ptr_fn) = (unsafe { (*api).res_ptr }) else {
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

    // SAFETY: `api` is checked non-null and matches `KalpaHostApi`.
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
    let cfg_fields = [
        FieldDesc {
            name: StrView::from_static("alpha"),
            type_hash: 0xA1F0_0001,
            type_tag: FIELD_TYPE_F32,
            offset: offset_of!(HelperCfg, alpha) as u32,
            size: size_of::<f32>() as u32,
            align: align_of::<f32>() as u32,
        },
        FieldDesc {
            name: StrView::from_static("beta"),
            type_hash: 0xB37A_0002,
            type_tag: FIELD_TYPE_U32,
            offset: offset_of!(HelperCfg, beta) as u32,
            size: size_of::<u32>() as u32,
            align: align_of::<u32>() as u32,
        },
    ];
    #[cfg(not(feature = "v2"))]
    let cfg_default = HelperCfg {
        alpha: 1.0,
        beta: 10,
    };
    #[cfg(not(feature = "v2"))]
    let cfg_hash = 0x1111_0001u64;

    #[cfg(feature = "v2")]
    let cfg_fields = [
        FieldDesc {
            name: StrView::from_static("beta"),
            type_hash: 0xB37A_0002,
            type_tag: FIELD_TYPE_U32,
            offset: offset_of!(HelperCfg, beta) as u32,
            size: size_of::<u32>() as u32,
            align: align_of::<u32>() as u32,
        },
        FieldDesc {
            name: StrView::from_static("alpha"),
            type_hash: 0xA1F0_0001,
            type_tag: FIELD_TYPE_F32,
            offset: offset_of!(HelperCfg, alpha) as u32,
            size: size_of::<f32>() as u32,
            align: align_of::<f32>() as u32,
        },
        FieldDesc {
            name: StrView::from_static("gamma"),
            type_hash: 0x6AAA_0003,
            type_tag: FIELD_TYPE_U64,
            offset: offset_of!(HelperCfg, gamma) as u32,
            size: size_of::<u64>() as u32,
            align: align_of::<u64>() as u32,
        },
    ];
    #[cfg(feature = "v2")]
    let cfg_default = HelperCfg {
        beta: 0,
        alpha: 0.0,
        gamma: 0xCAFE_BABE_1234_5678,
    };
    #[cfg(feature = "v2")]
    let cfg_hash = 0x2222_0002u64;

    #[cfg(not(feature = "bad_comp"))]
    let pod_hash = 0x3333_0001u64;
    #[cfg(feature = "bad_comp")]
    let pod_hash = 0x3333_0002u64;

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
        ComponentDesc {
            name: StrView::from_static("HelperPod"),
            schema_hash: pod_hash,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: ptr::null(),
            size: size_of::<HelperPod>() as u32,
            align: align_of::<HelperPod>() as u32,
            flags: COMP_FLAG_DENSE,
            field_count: 0,
            required_count: 0,
        },
        ComponentDesc {
            name: StrView::from_static("Counter"),
            schema_hash: 0x4444_0001,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: ptr::null(),
            size: size_of::<Counter>() as u32,
            align: align_of::<Counter>() as u32,
            flags: COMP_FLAG_DENSE,
            field_count: 0,
            required_count: 0,
        },
        ComponentDesc {
            name: StrView::from_static("PingMsg"),
            schema_hash: 0x5555_0001,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: ptr::null(),
            size: size_of::<PingMsg>() as u32,
            align: align_of::<PingMsg>() as u32,
            flags: COMP_FLAG_MESSAGE,
            field_count: 0,
            required_count: 0,
        },
        ComponentDesc {
            name: StrView::from_static("LoopEvent"),
            schema_hash: 0x6666_0001,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: ptr::null(),
            size: 0,
            align: 1,
            flags: COMP_FLAG_GLOBAL_EVENT,
            field_count: 0,
            required_count: 0,
        },
    ];
    let states = [StateDesc {
        name: StrView::from_static("GameState"),
        parent_state: StrView::EMPTY,
        parent_variant: 0,
        variant_count: 2,
        default_variant: 0,
        _pad: 0,
    }];

    let phase1 = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("helper_mod"),
        components: comps.as_ptr(),
        component_count: comps.len() as u32,
        state_count: states.len() as u32,
        states: states.as_ptr(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    // SAFETY: `load_ctx` and `&phase1` are valid for Slot 0 registration.
    let rc1 = unsafe { register_module(load_ctx, &phase1) };
    if rc1 != KalpaResult::OK {
        return rc1;
    }
    let rc_res = resolve_all(resolve_handle, host_ctx);
    if rc_res != KalpaResult::OK {
        return rc_res;
    }

    #[cfg(not(feature = "v2"))]
    {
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
        let empty_sys = |name: &'static str, sched: &'static str, entry: kalpa_abi::SystemEntryFn| SystemDesc {
            name: StrView::from_static(name),
            schedule_name: StrView::from_static(sched),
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
        };
        let mut s_main = empty_sys("sys_v1_main", "Update", sys_v1_main);
        s_main.set_name = StrView::from_static("writer_set");
        s_main.queries = q_main.as_ptr();
        s_main.query_count = q_main.len() as u16;
        s_main.resources = r_main.as_ptr();
        s_main.res_count = r_main.len() as u16;

        let mut s_changed = empty_sys("sys_changed_reader", "Update", sys_changed_reader);
        s_changed.after_set = StrView::from_static("writer_set");
        s_changed.queries = q_changed.as_ptr();
        s_changed.query_count = q_changed.len() as u16;

        let mut s_enter0 = empty_sys("sys_on_enter_0", "OnEnter", sys_on_enter_0);
        s_enter0.schedule_state_handle = h(&H_GAME_STATE);
        s_enter0.schedule_state_variant = 0;

        let mut s_exit0 = empty_sys("sys_on_exit_0", "OnExit", sys_on_exit_0);
        s_exit0.schedule_state_handle = h(&H_GAME_STATE);
        s_exit0.schedule_state_variant = 0;

        let mut s_enter1 = empty_sys("sys_on_enter_1", "OnEnter", sys_on_enter_1);
        s_enter1.schedule_state_handle = h(&H_GAME_STATE);
        s_enter1.schedule_state_variant = 1;

        let mut s_drv = empty_sys("sys_state0_driver", "Update", sys_state0_driver);
        s_drv.when_state_handle = h(&H_GAME_STATE);
        s_drv.when_state_variant = 0;

        let systems = [s_main, s_changed, s_enter0, s_exit0, s_enter1, s_drv];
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
        let phase2 = ModuleDesc {
            struct_size: size_of::<ModuleDesc>() as u32,
            abi_version: ABI_VERSION,
            name: StrView::from_static("helper_mod"),
            components: ptr::null(),
            component_count: 0,
            state_count: 0,
            states: ptr::null(),
            systems: systems.as_ptr(),
            system_count: systems.len() as u32,
            observer_count: observers.len() as u32,
            observers: observers.as_ptr(),
            exports: ptr::null(),
            export_count: 0,
            _pad: 0,
        };
        // SAFETY: `load_ctx` and `&phase2` are valid pointers.
        return unsafe { register_module(load_ctx, &phase2) };
    }

    #[cfg(feature = "v2")]
    {
        let r_v2 = [ResourceAccessDesc {
            handle: h(&H_HELPER_CFG),
            flags: COL_FLAG_READ,
        }];
        let s_v2 = SystemDesc {
            name: StrView::from_static("sys_v2_report"),
            schedule_name: StrView::from_static("Update"),
            set_name: StrView::EMPTY,
            before_set: StrView::EMPTY,
            after_set: StrView::EMPTY,
            entry_fn: Some(sys_v2_report),
            queries: ptr::null(),
            resources: r_v2.as_ptr(),
            schedule_state_handle: HandleId::INVALID,
            schedule_state_variant: 0,
            when_state_handle: HandleId::INVALID,
            when_state_variant: 0,
            query_count: 0,
            res_count: r_v2.len() as u16,
            flags: 0,
        };
        let systems = [s_v2];
        let phase2 = ModuleDesc {
            struct_size: size_of::<ModuleDesc>() as u32,
            abi_version: ABI_VERSION,
            name: StrView::from_static("helper_mod"),
            components: ptr::null(),
            component_count: 0,
            state_count: 0,
            states: ptr::null(),
            systems: systems.as_ptr(),
            system_count: systems.len() as u32,
            observer_count: 0,
            observers: ptr::null(),
            exports: ptr::null(),
            export_count: 0,
            _pad: 0,
        };
        // SAFETY: `load_ctx` and `&phase2` are valid pointers.
        unsafe { register_module(load_ctx, &phase2) }
    }
}
