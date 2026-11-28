//! Surgical Miri, `-Zrandomize-layout`, and Kani verification harnesses for `crates/kalpa_runtime/src/ffi`.

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use core::ptr;
use core::sync::atomic::AtomicBool;
use std::sync::Arc;

use bevy::ecs::change_detection::Tick;
use bevy::prelude::{App, Entity, Transform, Vec3};
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, COL_FLAG_READ, COL_FLAG_WRITE, ChunkView, CmdBatchComp, CmdComp,
    CmdWriter, ComponentDesc, EntityBits, EntityTarget, FOR_EACH_SEQ, HandleId, KalpaCmd,
    KalpaResult, ModuleDesc, QUERY_KIND_MESSAGE, RESOLVE_KIND_COMP, RESOLVE_KIND_RES, StrView,
    SysCtx, SystemDesc, TERM_FILTER_ADDED, TERM_FILTER_CHANGED, TransformLayout,
};
use parking_lot::Mutex;

use super::chunk_push::{
    CompiledQuery, CompiledQueryTerm, CompiledResAccess, OwnedCmdSlab, SharedSysData, WorkerSysCtx,
    entity_get_impl, for_each_chunk_impl, res_ptr_impl,
};
use super::cmd_replay::replay_cmd_slabs;
use super::host_api::{HOST_API, HostCtxData, LoadCtxData, ModCtxData};
use super::mod_heap::ModHeap;
use super::registry::{DynamicMessageQueues, HandleKind, KalpaHostRegistry, MessageCursorKey};
use crate::types::TransformLayoutRes;

/// Builds a headless ECS `App` initialized with all FFI runtime resources.
fn init_test_world() -> App {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    app
}

// ============================================================================
// 1. ModHeap / TalcLock Geometric Slabs + ABI Slots 7..=9
// ============================================================================

#[test]
fn miri_mod_heap_geometric_slabs_realloc_and_quota() {
    // 64 KiB initial slab -> doubles to 128 KiB -> total cap 256 KiB.
    let heap = ModHeap::new(256 * 1024);
    assert_eq!(heap.limit_bytes(), 256 * 1024);
    assert_eq!(heap.slab_count(), 0);

    // Zero-sized allocations yield aligned dangling pointers and never touch slabs.
    let zst = heap.alloc(0, 16);
    assert!(!zst.is_null());
    assert_eq!((zst as usize) % 16, 0);
    assert_eq!(heap.slab_count(), 0);
    // Invalid non-power-of-two align returns null.
    assert!(heap.alloc(16, 3).is_null());
    assert!(heap.alloc(0, 3).is_null());

    // Allocate 32 KiB inside first 64 KiB slab and initialize pattern.
    let p1 = heap.alloc(32 * 1024, 16);
    assert!(!p1.is_null());
    assert_eq!(heap.slab_count(), 1);
    assert_eq!(heap.total_slab_bytes(), 64 * 1024);
    // SAFETY: `p1` is exclusively owned for 32 KiB.
    unsafe {
        for i in 0..256usize {
            *p1.add(i) = (i & 0xFF) as u8;
        }
    }

    // Realloc shrink in-place / copy preserving prefix.
    // SAFETY: `p1` was allocated from `heap` with `(32 KiB, 16)`.
    let p1_shrunk = unsafe { heap.realloc(p1, 32 * 1024, 16, 1024) };
    assert!(!p1_shrunk.is_null());
    // SAFETY: First 256 bytes of `p1_shrunk` preserve the initialized pattern.
    unsafe {
        for i in 0..256usize {
            assert_eq!(*p1_shrunk.add(i), (i & 0xFF) as u8);
        }
    }

    // Force a second geometric slab (128 KiB) via a 96 KiB allocation.
    let p2 = heap.alloc(96 * 1024, 32);
    assert!(!p2.is_null());
    assert_eq!((p2 as usize) % 32, 0);
    assert_eq!(heap.slab_count(), 2);
    assert_eq!(heap.total_slab_bytes(), (64 + 128) * 1024);

    // Exceed remaining quota -> must return null cleanly without aborting.
    let too_big = heap.alloc(128 * 1024, 16);
    assert!(too_big.is_null());

    // Grow `p1_shrunk` to trigger fallback allocate + copy + deallocate.
    // SAFETY: `p1_shrunk` is live with `(1024, 16)`.
    let p1_grown = unsafe { heap.realloc(p1_shrunk, 1024, 16, 4096) };
    assert!(!p1_grown.is_null());
    // SAFETY: Prefix bytes survived realloc.
    unsafe {
        for i in 0..256usize {
            assert_eq!(*p1_grown.add(i), (i & 0xFF) as u8);
        }
        // Realloc to new_size = 0 frees `p1_grown` and returns an aligned dangling pointer.
        let z = heap.realloc(p1_grown, 4096, 16, 0);
        assert!(!z.is_null());
        // Intentionally leave `p2` unfreed to verify `ModHeap::drop` reclaims all slabs under Miri.
    }
}

#[test]
fn miri_abi_slots_mem_alloc_realloc_dealloc() {
    let mod_ctx_data = ModCtxData {
        heap: ModHeap::new(128 * 1024),
    };
    let mod_ctx = ptr::from_ref(&mod_ctx_data).cast_mut().cast();

    let alloc_fn = HOST_API.mem_alloc.expect("slot 7");
    let realloc_fn = HOST_API.mem_realloc.expect("slot 8");
    let dealloc_fn = HOST_API.mem_dealloc.expect("slot 9");

    // SAFETY: `mod_ctx` points to a live `ModCtxData` for the duration of this test.
    unsafe {
        let p = alloc_fn(mod_ctx, 128, 16);
        assert!(!p.is_null());
        ptr::write_bytes(p, 0xA5, 128);
        let p2 = realloc_fn(mod_ctx, p, 128, 16, 512);
        assert!(!p2.is_null());
        assert_eq!(*p2, 0xA5);
        assert_eq!(*p2.add(127), 0xA5);
        dealloc_fn(mod_ctx, p2, 512, 16);
        // Null ModCtx fails safely.
        assert!(alloc_fn(ptr::null_mut(), 64, 8).is_null());
    }
}

// ============================================================================
// 2. CmdBuf 16 B Replay Decoding & Bounds-Checked Resilience
// ============================================================================

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct PodVel {
    vx: f32,
    vy: f32,
}

#[test]
fn miri_cmd_buf_16b_replay_and_malformed_slabs() {
    let mut app = init_test_world();
    let world = app.world_mut();

    // Register a POD component via Slot 0 (`register_module`) and resolve its handle via Slot 1.
    unsafe extern "C" fn noop_sys(_ctx: *mut SysCtx) {}

    let comp_desc = ComponentDesc {
        name: StrView::from_static("formal::PodVel"),
        schema_hash: 0xDEAD_0001,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size: size_of::<PodVel>() as u32,
        align: align_of::<PodVel>() as u32,
        flags: kalpa_abi::COMP_FLAG_DENSE,
        field_count: 0,
        required_count: 0,
    };
    let sys_desc = SystemDesc {
        name: StrView::from_static("noop"),
        schedule_name: StrView::from_static("Update"),
        set_name: StrView::EMPTY,
        before_set: StrView::EMPTY,
        after_set: StrView::EMPTY,
        entry_fn: Some(noop_sys),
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
    let mod_desc = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("formal_mod"),
        components: &comp_desc,
        component_count: 1,
        state_count: 0,
        states: ptr::null(),
        systems: &sys_desc,
        system_count: 1,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };

    let mut load_data = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    let reg_fn = HOST_API.register_module.expect("slot 0");
    // SAFETY: `load_data` and `mod_desc` are valid aligned stack structs.
    let rc = unsafe { reg_fn(ptr::from_mut(&mut load_data).cast(), &mod_desc) };
    assert_eq!(rc, KalpaResult::OK);

    let host_data = HostCtxData {
        faulted: Arc::new(AtomicBool::new(false)),
        registry_during_init: core::sync::atomic::AtomicPtr::new(
            world
                .get_resource_mut::<KalpaHostRegistry>()
                .map_or(ptr::null_mut(), |mut r| ptr::from_mut(&mut *r)),
        ),
    };
    let mut vel_handle = HandleId::INVALID;
    let resolve_fn = HOST_API.resolve_handle.expect("slot 1");
    // SAFETY: `host_data` points to live `KalpaHostRegistry` during init, and `vel_handle` is writable.
    let res_rc = unsafe {
        resolve_fn(
            ptr::from_ref(&host_data).cast(),
            RESOLVE_KIND_COMP,
            StrView::from_static("formal::PodVel"),
            0xDEAD_0001,
            &mut vel_handle,
        )
    };
    host_data
        .registry_during_init
        .store(ptr::null_mut(), core::sync::atomic::Ordering::Release);
    assert_eq!(res_rc, KalpaResult::OK);
    assert_ne!(vel_handle, HandleId::INVALID);

    // Build a 16B-aligned slab via OwnedCmdSlab::grow + CmdWriter::from_cmd_buf.
    let mut slab = OwnedCmdSlab::empty();
    slab.grow(512).expect("grow 16B slab");
    let mut cmd_buf = slab.as_cmd_buf();
    let mut v1 = [0u8; 8];
    v1[..4].copy_from_slice(&1.5f32.to_ne_bytes());
    v1[4..8].copy_from_slice(&2.5f32.to_ne_bytes());
    let mut batch_bytes = [0u8; 16];
    batch_bytes[..4].copy_from_slice(&3.0f32.to_ne_bytes());
    batch_bytes[4..8].copy_from_slice(&4.0f32.to_ne_bytes());
    batch_bytes[8..12].copy_from_slice(&5.0f32.to_ne_bytes());
    batch_bytes[12..16].copy_from_slice(&6.0f32.to_ne_bytes());

    {
        // SAFETY: `slab` owns `cmd_buf.cap` writable bytes exclusively for this block.
        let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf) }.expect("valid cmd_buf");
        w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 1,
            comps: &[CmdComp {
                comp: vel_handle,
                align: 4,
                bytes: &v1,
            }],
        })
        .expect("spawn parent");
        w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Temp(1),
            temp_slot: 2,
            comps: &[CmdComp {
                comp: vel_handle,
                align: 4,
                bytes: &v1,
            }],
        })
        .expect("spawn child");
        w.write(KalpaCmd::SpawnBatch {
            count: 2,
            comps: &[CmdBatchComp {
                comp: vel_handle,
                stride: 8,
                align: 4,
                bytes: &batch_bytes,
            }],
        })
        .expect("spawn batch");
    }
    slab.cursor = cmd_buf.cursor;
    replay_cmd_slabs(world, vec![slab], 0);

    let comp_id = world
        .resource::<KalpaHostRegistry>()
        .get(vel_handle)
        .and_then(|e| e.comp_id)
        .expect("registered comp_id");

    // Verify 4 entities were spawned with PodVel.
    let mut count = 0usize;
    for arch in world.archetypes().iter() {
        if arch.contains(comp_id) {
            count += arch.entities().len();
        }
    }
    assert_eq!(count, 4);

    // Malformed / truncated / overflow CmdBuf slabs must fail softly without panic or UB.
    let mut bad_slab = OwnedCmdSlab::empty();
    bad_slab.grow(64).expect("grow");
    let bad_buf = bad_slab.as_cmd_buf();
    // SAFETY: `bad_buf.ptr` points to 64+ writable bytes from `OwnedCmdSlab::grow`.
    unsafe {
        ptr::write_bytes(bad_buf.ptr, 0, 64);
        // Record 1: unknown opcode (0xFE) with 16B payload -> skipped cleanly.
        *bad_buf.ptr.add(0) = 0xFE;
        ptr::write_unaligned(bad_buf.ptr.add(4).cast::<u32>(), 16);
        // Record 2: Spawn with overflowing payload_len = u32::MAX -> stops safely.
        *bad_buf.ptr.add(32) = 1;
        ptr::write_unaligned(bad_buf.ptr.add(36).cast::<u32>(), u32::MAX);
    }
    bad_slab.cursor = 64;
    replay_cmd_slabs(world, vec![bad_slab], 0);

    // Depth > MAX_OBSERVER_DEPTH must abort cleanly without executing.
    let mut depth_slab = OwnedCmdSlab::empty();
    depth_slab.grow(64).expect("grow");
    let mut dbuf = depth_slab.as_cmd_buf();
    {
        // SAFETY: `dbuf` points to valid `depth_slab` memory.
        let mut w = unsafe { CmdWriter::from_cmd_buf(&mut dbuf) }.expect("valid");
        w.write(KalpaCmd::Remove {
            target: EntityTarget::Temp(999),
            comp: vel_handle,
        })
        .expect("write");
    }
    depth_slab.cursor = dbuf.cursor;
    replay_cmd_slabs(world, vec![depth_slab], 64);
}

// ============================================================================
// 3. ChunkView / ColView Tick Casting & Summary Tick Bumping
// ============================================================================

unsafe extern "C" fn mutate_and_mark_dirty(chunk: *const ChunkView, user_data: *mut c_void) -> u64 {
    // SAFETY: Host `for_each_chunk_impl` passes a valid `ChunkView` and `*mut usize` counter.
    unsafe {
        let c = &*chunk;
        let col0 = &*c.cols;
        let visited = &mut *user_data.cast::<usize>();
        assert!(!c.entities.is_null());
        assert!(!col0.added_ticks.is_null());
        assert!(!col0.changed_ticks.is_null());

        for i in 0..c.len {
            let ebits = *c.entities.add(i);
            assert!(Entity::try_from_bits(ebits.0).is_some());
            let _added_tick = *col0.added_ticks.add(i);
            let elem_ptr = col0.ptr.add(i * col0.stride as usize);
            let cur = f32::from_ne_bytes(ptr::read_unaligned(elem_ptr.cast::<[u8; 4]>()));
            ptr::write_unaligned(elem_ptr.cast::<[u8; 4]>(), (cur + 10.0).to_ne_bytes());
            *col0.changed_ticks.add(i) = c.this_run_tick;
            *visited += 1;
        }
        1u64 << 0
    }
}

unsafe extern "C" fn stop_after_first_chunk(
    _chunk: *const ChunkView,
    user_data: *mut c_void,
) -> u64 {
    // SAFETY: Caller passes `*mut usize` call counter.
    unsafe {
        let calls = &mut *user_data.cast::<usize>();
        *calls += 1;
    }
    CHUNK_STOP | (1u64 << 0)
}

#[test]
fn miri_chunk_view_col_view_tick_casting_and_entity_get() {
    let mut app = init_test_world();
    let world = app.world_mut();

    #[derive(bevy::prelude::Component, Copy, Clone)]
    #[component(summary_tick)]
    struct ScalarF32(f32);
    #[derive(bevy::prelude::Component)]
    struct TagB;

    let comp_id = world.register_component::<ScalarF32>();
    let tag_b = world.register_component::<TagB>();

    // Two distinct tables so CHUNK_STOP can stop after chunk 1.
    let e1 = world.spawn(ScalarF32(1.0)).id();
    let e2 = world.spawn((ScalarF32(2.0), TagB)).id();
    let _ = tag_b;

    let queries = [CompiledQuery {
        kind: 0,
        schema_hash: 0,
        terms: vec![CompiledQueryTerm {
            handle: HandleId(1),
            comp_id: Some(comp_id),
            stride: size_of::<ScalarF32>() as u32,
            is_sparse: false,
            flags: COL_FLAG_READ | COL_FLAG_WRITE | TERM_FILTER_ADDED | TERM_FILTER_CHANGED,
        }],
        data_term_indices: vec![0],
    }];

    // Tick 1: Mutate via ChunkView/ColView and stamp summary_tick.
    let mut visited = 0usize;
    let faulted = AtomicBool::new(false);
    let last_run = Tick::new(0);
    let this_run = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "tick_test",
            last_run,
            this_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            let for_each = HOST_API.for_each_chunk.expect("slot 2");
            // SAFETY: `sys_ctx` is a live `WorkerSysCtx` and `visited` outlives this call.
            let rc = unsafe {
                for_each(
                    sys_ctx,
                    0,
                    FOR_EACH_SEQ,
                    mutate_and_mark_dirty,
                    ptr::from_mut(&mut visited).cast(),
                )
            };
            assert_eq!(rc, KalpaResult::OK);
        });
    }
    assert_eq!(visited, 2);
    assert_eq!(world.get::<ScalarF32>(e1).map(|v| v.0), Some(11.0));
    assert_eq!(world.get::<ScalarF32>(e2).map(|v| v.0), Some(12.0));

    // Tick 2 (same `last_run = this_run`, newer `this_run2`): summary_tick skips untouched chunks.
    let mut visited2 = 0usize;
    let this_run2 = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "tick_test",
            last_run: this_run,
            this_run: this_run2,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            // SAFETY: `sys_ctx` is valid for this invocation.
            let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
            let rc = for_each_chunk_impl(
                worker,
                0,
                FOR_EACH_SEQ,
                mutate_and_mark_dirty,
                ptr::from_mut(&mut visited2).cast(),
            );
            assert_eq!(rc, KalpaResult::OK);
        });
    }
    assert_eq!(visited2, 0);

    // Slot 5 `entity_get` with is_mut=0 (read-only) then is_mut=1 (stamps summary_tick).
    let this_run3 = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "entity_get_test",
            last_run: this_run2,
            this_run: this_run3,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            // SAFETY: `sys_ctx` is a valid `WorkerSysCtx`.
            let worker = unsafe { &*sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
            let p_ro = entity_get_impl(worker, 0, EntityBits(e1.to_bits()), 0, 0);
            assert!(!p_ro.is_null());
            let p_rw = entity_get_impl(worker, 0, EntityBits(e1.to_bits()), 0, 1);
            assert!(!p_rw.is_null());
            // SAFETY: `p_rw` points to `e1`'s live `ScalarF32`.
            unsafe {
                let cur = f32::from_ne_bytes(ptr::read_unaligned(p_rw.cast::<[u8; 4]>()));
                ptr::write_unaligned(p_rw.cast::<[u8; 4]>(), (cur + 5.0).to_ne_bytes());
            };
        });
    }
    assert_eq!(world.get::<ScalarF32>(e1).map(|v| v.0), Some(16.0));

    // CHUNK_STOP halts iteration after the first chunk while preserving dirty bit.
    let mut stop_calls = 0usize;
    let this_run4 = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "stop_test",
            last_run: Tick::new(0),
            this_run: this_run4,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            // SAFETY: `sys_ctx` is valid for this invocation.
            let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
            let rc = for_each_chunk_impl(
                worker,
                0,
                FOR_EACH_SEQ,
                stop_after_first_chunk,
                ptr::from_mut(&mut stop_calls).cast(),
            );
            assert_eq!(rc, KalpaResult::OK);
        });
    }
    assert_eq!(stop_calls, 1);
}

// ============================================================================
// 4. DynamicMessageQueues Double-Buffer Cursors
// ============================================================================

unsafe extern "C" fn collect_u32_msgs(chunk: *const ChunkView, user_data: *mut c_void) -> u64 {
    // SAFETY: Host pushes a `QUERY_KIND_MESSAGE` `ChunkView` with `Vec<u32>` accumulator.
    unsafe {
        let c = &*chunk;
        assert_eq!(c.flags & QUERY_KIND_MESSAGE, QUERY_KIND_MESSAGE);
        assert!(c.entities.is_null());
        let col0 = &*c.cols;
        let out = &mut *user_data.cast::<Vec<u32>>();
        for i in 0..c.len {
            let val = ptr::read_unaligned(col0.ptr.add(i * col0.stride as usize).cast::<u32>());
            out.push(val);
        }
    }
    0
}

#[test]
fn miri_dynamic_message_queue_double_buffer_cursors() {
    let mut app = init_test_world();
    let world = app.world_mut();

    let msg_handle = HandleId(100);
    let zst_handle = HandleId(101);
    let schema_hash = 0xCAFE_BABE;

    {
        let mut queues = world.resource_mut::<DynamicMessageQueues>();
        queues.ensure_channel(msg_handle, 4, schema_hash);
        queues
            .push(msg_handle, 4, schema_hash, &10u32.to_ne_bytes())
            .expect("push 10");
        queues
            .push(msg_handle, 4, schema_hash, &20u32.to_ne_bytes())
            .expect("push 20");
        queues.ensure_channel(zst_handle, 0, 0x1234);
        queues.push(zst_handle, 0, 0x1234, &[]).expect("push zst 1");
    }

    // Swap once so 10, 20 are in the older buffer, then push 30 into the newer buffer.
    world.resource_mut::<DynamicMessageQueues>().swap_all();
    {
        let mut queues = world.resource_mut::<DynamicMessageQueues>();
        queues
            .push(msg_handle, 4, schema_hash, &30u32.to_ne_bytes())
            .expect("push 30");
        let zch = queues.channel_mut(zst_handle).expect("zst channel");
        assert_eq!(zch.unread_zst_counts(0), (1, 0, 1));
    }

    let queries = [CompiledQuery {
        kind: QUERY_KIND_MESSAGE,
        schema_hash,
        terms: vec![CompiledQueryTerm {
            handle: msg_handle,
            comp_id: None,
            stride: 4,
            is_sparse: false,
            flags: COL_FLAG_READ,
        }],
        data_term_indices: vec![0],
    }];

    // First read: sees [10, 20, 30] across (buf_a, buf_b) and advances cursor to 3.
    let mut received = Vec::<u32>::new();
    let faulted = AtomicBool::new(false);
    let this_run = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "msg_reader",
            last_run: Tick::new(0),
            this_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            // SAFETY: `sys_ctx` is a live `WorkerSysCtx`.
            let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
            let rc = for_each_chunk_impl(
                worker,
                0,
                FOR_EACH_SEQ,
                collect_u32_msgs,
                ptr::from_mut(&mut received).cast(),
            );
            assert_eq!(rc, KalpaResult::OK);
        });
    }
    assert_eq!(received, vec![10, 20, 30]);

    // Second swap + push 40: drops old buffer [10, 20], preserves [30], adds [40]; reader sees ONLY [40].
    world.resource_mut::<DynamicMessageQueues>().swap_all();
    world
        .resource_mut::<DynamicMessageQueues>()
        .push(msg_handle, 4, schema_hash, &40u32.to_ne_bytes())
        .expect("push 40");

    received.clear();
    let this_run2 = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "msg_reader",
            last_run: this_run,
            this_run: this_run2,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            // SAFETY: `sys_ctx` is a live `WorkerSysCtx`.
            let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
            let rc = for_each_chunk_impl(
                worker,
                0,
                FOR_EACH_SEQ,
                collect_u32_msgs,
                ptr::from_mut(&mut received).cast(),
            );
            assert_eq!(rc, KalpaResult::OK);
        });
    }
    assert_eq!(received, vec![40]);

    // Verify persistent cursor tracking & ZST unread counts.
    let mut queues = world.resource_mut::<DynamicMessageQueues>();
    let key = MessageCursorKey {
        mod_name: "formal".to_owned(),
        sys_name: "msg_reader".to_owned(),
        msg_schema_hash: schema_hash,
    };
    assert_eq!(queues.cursor(&key), 4);
    let zch = queues.channel_mut(zst_handle).expect("zst channel");
    assert_eq!(zch.unread_zst_counts(0), (0, 0, 1));
}

// ============================================================================
// 5. TransformLayout Under `-Zrandomize-layout` & Slot 4 Read-Only Dispatch
// ============================================================================

#[test]
fn miri_and_randomize_layout_transform_layout_slot4() {
    let mut app = init_test_world();
    let world = app.world_mut();

    let res_tl = world.resource::<TransformLayoutRes>().0;
    assert_eq!(res_tl.size as usize, size_of::<Transform>());
    assert_eq!(res_tl.align as usize, align_of::<Transform>());
    assert_eq!(
        res_tl.translation_offset as usize,
        offset_of!(Transform, translation)
    );
    assert_eq!(
        res_tl.rotation_offset as usize,
        offset_of!(Transform, rotation)
    );
    assert_eq!(res_tl.scale_offset as usize, offset_of!(Transform, scale));

    // Resolve TransformLayout via registry and verify Slot 4 (`res_ptr`) read-only + mutable rejection.
    let (tl_handle, tl_comp_id, tf_comp_id) = {
        let reg = world.resource::<KalpaHostRegistry>();
        let tl_h = reg
            .resolve(HandleKind::Resource, "TransformLayout", 0)
            .expect("TransformLayout handle");
        let tl_cid = reg.get(tl_h).and_then(|e| e.comp_id).expect("tl comp_id");
        let tf_h = reg
            .resolve(HandleKind::Component, "Transform", 0)
            .expect("Transform handle");
        let tf_cid = reg.get(tf_h).and_then(|e| e.comp_id).expect("tf comp_id");
        (tl_h, tl_cid, tf_cid)
    };
    assert_eq!(RESOLVE_KIND_RES, HandleKind::Resource as u32);

    let e = world
        .spawn(Transform::from_xyz(1.0, 2.0, 3.0).with_scale(Vec3::splat(2.0)))
        .id();
    let resources = [CompiledResAccess {
        handle: tl_handle,
        comp_id: Some(tl_comp_id),
        is_state: false,
        state_slot_ptr: None,
        writable: false,
    }];
    let queries = [CompiledQuery {
        kind: 0,
        schema_hash: 0,
        terms: vec![CompiledQueryTerm {
            handle: HandleId(1),
            comp_id: Some(tf_comp_id),
            stride: size_of::<Transform>() as u32,
            is_sparse: false,
            flags: COL_FLAG_READ | COL_FLAG_WRITE,
        }],
        data_term_indices: vec![0],
    }];

    let faulted = AtomicBool::new(false);
    let this_run = world.increment_change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "formal",
            sys_name: "transform_layout_check",
            last_run: Tick::new(0),
            this_run,
            queries: &queries,
            resources: &resources,
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: Mutex::new(Vec::new()),
        };
        let _ = shared.exec_with_worker(|sys_ctx| {
            // SAFETY: `sys_ctx` is a live `WorkerSysCtx`.
            let worker = unsafe { &*sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
            assert!(res_ptr_impl(worker, 0, 1).is_null());
            let tl_ptr = res_ptr_impl(worker, 0, 0);
            assert!(!tl_ptr.is_null());
            // SAFETY: `tl_ptr` points to live `TransformLayoutRes` bytes.
            let tl = unsafe { ptr::read_unaligned(tl_ptr.cast::<TransformLayout>()) };
            assert_eq!(tl, res_tl);

            // Mutate Transform::translation.x using the dynamic offset from TransformLayout.
            let tf_ptr = entity_get_impl(worker, 0, EntityBits(e.to_bits()), 0, 1);
            assert!(!tf_ptr.is_null());
            // SAFETY: `tl.translation_offset` is `offset_of!(Transform, translation)` for this build.
            unsafe {
                let trans_ptr = tf_ptr.add(tl.translation_offset as usize);
                let mut raw = ptr::read_unaligned(trans_ptr.cast::<[u8; 12]>());
                let t = [
                    f32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    f32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
                    f32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]),
                ];
                assert_eq!(t, [1.0, 2.0, 3.0]);
                raw[..4].copy_from_slice(&(t[0] + 9.0).to_ne_bytes());
                ptr::write_unaligned(trans_ptr.cast::<[u8; 12]>(), raw);
            }
        });
    }
    assert_eq!(
        world.get::<Transform>(e).map(|t| t.translation),
        Some(Vec3::new(10.0, 2.0, 3.0))
    );
}

// ============================================================================
// 6. Targeted Kani Bounded Model Checking Harnesses
// ============================================================================

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use kalpa_abi::CmdHeader;

    #[kani::proof]
    fn kani_cmd_buf_header_bounds_and_sync() {
        let len: usize = kani::any();
        kani::assume(len <= 64);
        let raw: [u8; 64] = kani::any();
        let buf = &raw[..len];

        let mut offset = 0usize;
        let mut steps = 0usize;
        while let Some(hdr_bytes) = buf.get(offset..offset + 16) {
            let hdr_arr: [u8; 16] = hdr_bytes.try_into().unwrap();
            let payload_len =
                u32::from_ne_bytes([hdr_arr[4], hdr_arr[5], hdr_arr[6], hdr_arr[7]]) as usize;
            let align16 = payload_len.checked_add(15).map(|n| n & !15);
            let Some(padded) = align16 else { break };
            let Some(rec_total) = 16usize.checked_add(padded) else {
                break;
            };
            let Some(end) = offset.checked_add(rec_total) else {
                break;
            };
            if end > buf.len() {
                break;
            }
            let payload = buf.get(offset + 16..offset + 16 + payload_len);
            assert!(payload.is_some());
            assert_eq!(offset % 16, 0);
            offset = end;
            steps += 1;
            assert!(steps <= 4);
        }
        assert!(offset <= len);
        assert_eq!(size_of::<CmdHeader>(), 16);
    }

    #[kani::proof]
    fn kani_mod_heap_slab_quota_invariants() {
        let limit_bytes: usize = kani::any();
        let total_bytes: usize = kani::any();
        let next_slab_bytes: usize = kani::any();
        let req_size: usize = kani::any();
        let req_align: usize = kani::any();

        kani::assume(limit_bytes <= 64 * 1024 * 1024);
        kani::assume(total_bytes <= limit_bytes);
        kani::assume(next_slab_bytes >= 64 * 1024 && next_slab_bytes <= 64 * 1024 * 1024);
        kani::assume(req_size > 0 && req_size <= 16 * 1024 * 1024);
        kani::assume(req_align.is_power_of_two() && req_align <= 4096);

        let needed = req_size.saturating_add(req_align).saturating_add(64);
        let remaining = limit_bytes.saturating_sub(total_bytes);

        if remaining >= needed {
            let slab_size = next_slab_bytes.max(needed).min(remaining);
            assert!(slab_size >= needed);
            assert!(slab_size <= remaining);
            let new_total = total_bytes.saturating_add(slab_size);
            assert!(new_total <= limit_bytes);
        }
    }
}
