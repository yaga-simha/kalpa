//! Unit tests for the quarantined FFI boundary (`ModHeap`, 13-slot `KalpaHostApi`,
//! `ChunkView` push, `CmdBuf` replay, `DynamicMessageQueues`, POD migration, and lifecycle swaps).
//!
//! # Intent
//!
//! Exercise every low-level ABI slot and FFI invariant directly against an in-memory Bevy `World`
//! without needing an external `.cdylib` compiler or Cranelift JIT pass.
//!
//! # Coverage Matrix
//!
//! - `mod_heap_churn_quota_and_o1_drop`: `TalcLock` v5 alignment, `realloc`, partial frees, OOM null, O(1) drop.
//! - `slots_3_and_10_return_err_unsupported`: Reserved Slots 3 & 10 return `ERR_UNSUPPORTED`.
//! - `builtin_handles_and_transform_layout_slot4_read`: Built-in handle lookup and read-only `TransformLayout` via Slot 4.
//! - `cmd_buf_replay_temp_slot_required_comps_and_max_observer_depth`: `TempSlot` parent/child, `required_comps`, `RelationEdges`, and `MAX_OBSERVER_DEPTH = 16`.
//! - `resource_pod_field_migration_and_component_schema_mismatch`: Singleton `resource` field migration vs. `ERR_SCHEMA_MISMATCH` on resized components.
//! - `summary_tick_dirtying_chunk_stop_and_slot5_entity_get`: Dirty-mask `summary_tick`, `CHUNK_STOP`, and Slot 5 `is_mut` tick stamping.
//! - `dynamic_message_queue_persistent_cursors_and_par_push`: `QUERY_KIND_MESSAGE` persistent cursors and `FOR_EACH_PAR`.
//! - `slot11_call_exported_slot12_fault_once_queues_and_leased_guard`: Slot 11 dispatch, Slot 12 `LOG_LEVEL_FAULT`, `OnceQueues`, and `ScheduleLeased`.
//! - `topology_changing_commit_preserves_reexported_handles_and_clears_removed`: Export handle preservation across topology-changing reload.

use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;

use bevy::app::{App, Update};
use bevy::ecs::change_detection::Tick;
use bevy::ecs::component::ComponentId;
use bevy::ecs::schedule::Schedules;
use bevy::prelude::{Transform, World};
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, COL_FLAG_READ, COL_FLAG_SPARSE, COL_FLAG_WRITE, ChunkView, CmdBuf,
    CmdWriter, ComponentDesc, EntityBits, EntityTarget, ExportedEntryFn, ExportedFnDesc,
    FIELD_TYPE_F32, FIELD_TYPE_U32, FOR_EACH_PAR, FOR_EACH_SEQ, FieldDesc, HandleId, KalpaCmd,
    KalpaResult, LOCAL_COMP_HANDLE_BIT, ModuleDesc, QUERY_KIND_ECS, QUERY_KIND_MESSAGE, QueryDesc,
    QueryTermDesc, RESOLVE_KIND_COMP, RESOLVE_KIND_FN, RESOLVE_KIND_MSG, RESOLVE_KIND_RES,
    ResourceAccessDesc, StrView, SysCtx, SystemDesc, TransformLayout,
};

use super::chunk_push::{
    CompiledQuery, CompiledQueryTerm, CompiledResAccess, OwnedCmdSlab, SharedSysData, WorkerSysCtx,
};
use super::cmd_replay::{MAX_OBSERVER_DEPTH, replay_cmd_slabs};
use super::host_api::{HOST_API, HostCtxData, LoadCtxData, ModCtxData, StagedModule, StagedSystem};
use super::lifecycle_ffi::{
    CompiledObserver, KalpaRuntimeState, ModuleBackend, commit_staged_module,
};
use super::mod_heap::ModHeap;
use super::registry::{
    DynamicMessageQueues, HandleKind, KalpaHostRegistry, MessageCursorKey, PodBytes, RelationEdges,
    write_live_resource_bytes,
};
use crate::types::{
    KalpaWorldExt, ModId, ModLoadError, OncePhase, ScheduleControl, TransformLayoutRes,
};

/// Sample 2D velocity POD component used in `required_comps` replay tests.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct Vel {
    vx: f32,
    vy: f32,
}

/// Pre-reload configuration resource POD layout (`speed`, `count`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct OldCfg {
    speed: f32,
    count: u32,
}

/// Post-reload configuration resource POD layout with reordered fields and new `extra` field.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct NewCfg {
    count: u32,
    extra: f32,
    speed: f32,
}

// ---------------------------------------------------------------------------
// Reusable Test Builders (Deduplicating World, ABI Descriptor & SysCtx Setup)
// ---------------------------------------------------------------------------

/// Creates a minimal Bevy `App` initialized with FFI runtime resources and an empty `Update` schedule.
fn test_app() -> App {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    app.add_systems(Update, || {});
    app
}

/// Builds a [`ComponentDesc`] without reflection fields, defaults, or required components.
fn comp_desc(
    name: &'static str,
    schema_hash: u64,
    size: u32,
    align: u32,
    flags: u32,
) -> ComponentDesc {
    ComponentDesc {
        name: StrView::from_static(name),
        schema_hash,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size,
        align,
        flags,
        field_count: 0,
        required_count: 0,
    }
}

/// Builds a 4-byte-aligned [`FieldDesc`] for POD resource migration unit tests.
fn field_desc(name: &'static str, type_hash: u64, type_tag: u32, offset: u32) -> FieldDesc {
    FieldDesc {
        name: StrView::from_static(name),
        type_hash,
        type_tag,
        offset,
        size: 4,
        align: 4,
    }
}

/// Registers a test [`ModuleDesc`] directly through Slot 0 (`HOST_API.register_module`).
fn register_test_module(
    world: &mut World,
    name: &'static str,
    comps: &[ComponentDesc],
    exports: &[ExportedFnDesc],
) -> KalpaResult {
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static(name),
        components: if comps.is_empty() {
            ptr::null()
        } else {
            comps.as_ptr()
        },
        component_count: comps.len() as u32,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: if exports.is_empty() {
            ptr::null()
        } else {
            exports.as_ptr()
        },
        export_count: exports.len() as u32,
        _pad: 0,
    };
    let reg_during_init = AtomicPtr::new(
        world
            .get_resource::<KalpaHostRegistry>()
            .map_or(ptr::null_mut(), |r| ptr::from_ref(r).cast_mut()),
    );
    let mut load_ctx = LoadCtxData {
        world,
        registry_during_init: &reg_during_init,
        staged: None,
        last_error: None,
    };
    // SAFETY: `load_ctx` and `md` are valid stack-allocated descriptors for `register_module`.
    unsafe {
        (HOST_API.register_module.unwrap())((&mut load_ctx as *mut LoadCtxData<'_, '_>).cast(), &md)
    }
}

/// Allocates a 16 B-aligned [`OwnedCmdSlab`], runs `build` to encode commands, and replays them on `world`.
fn replay_cmds(world: &mut World, capacity: usize, build: impl FnOnce(&mut CmdWriter<'_>)) {
    let mut slab = OwnedCmdSlab::empty();
    slab.grow(capacity).unwrap();
    let mut cmd_buf = slab.as_cmd_buf();
    // SAFETY: `cmd_buf` points to valid 16B-aligned slab memory grown to `capacity` bytes.
    let mut writer = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf).unwrap() };
    build(&mut writer);
    drop(writer);
    slab.cursor = cmd_buf.cursor;
    replay_cmd_slabs(world, vec![slab], 0);
}

/// Invokes `call` with a stack-resident [`WorkerSysCtx`] (`*mut SysCtx`) wired to `world`.
#[allow(clippy::too_many_arguments)]
fn with_test_sys_ctx(
    world: &mut World,
    mod_name: &str,
    sys_name: &str,
    ticks: Option<(Tick, Tick)>,
    queries: &[CompiledQuery],
    resources: &[CompiledResAccess],
    exported_fns: &[Option<ExportedEntryFn>],
    call: impl FnOnce(*mut SysCtx),
) {
    let (last_run, this_run) =
        ticks.unwrap_or_else(|| (world.last_change_tick(), world.change_tick()));
    let faulted = AtomicBool::new(false);
    let shared = SharedSysData {
        world_cell: world.as_unsafe_world_cell(),
        issuer_mod_id: None,
        mod_name,
        sys_name,
        last_run,
        this_run,
        queries,
        resources,
        exported_fns,
        faulted: &faulted,
        worker_cmds: parking_lot::Mutex::new(Vec::new()),
    };
    let _ = shared.exec_with_worker(call);
}

/// Reads the Bevy `0.20.1` column `summary_tick` for the table holding `expected_count` rows of `comp_id`.
fn table_summary_tick(world: &World, comp_id: ComponentId, expected_count: u32) -> Tick {
    world
        .storages()
        .tables
        .iter()
        .find(|t| t.has_column(comp_id) && t.entity_count() == expected_count)
        .unwrap()
        .get_column(comp_id)
        .unwrap()
        .get_summary_tick()
        .unwrap()
        .get()
}

/// Commits a synthetic [`StagedModule`] backed by [`ModuleBackend::Dummy`] for lifecycle tests.
fn commit_dummy_module(world: &mut World, staged: StagedModule) -> ModId {
    let faulted = Arc::new(AtomicBool::new(false));
    let mod_ctx = Box::new(ModCtxData {
        heap: ModHeap::new(4096),
    });
    let host_ctx = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted),
        registry_during_init: AtomicPtr::new(ptr::null_mut()),
    });
    commit_staged_module(
        world,
        staged,
        faulted,
        mod_ctx,
        host_ctx,
        ModuleBackend::Dummy,
    )
    .expect("commit dummy module")
}

// ---------------------------------------------------------------------------
// FFI Kernel Unit Tests
// ---------------------------------------------------------------------------

/// Verifies `ModHeap` (`TalcLock` v5) 16-byte alignment, in-place/fallback `realloc`, partial
/// `dealloc` churn, non-panicking `NULL` return on quota exhaustion, and O(1) bulk slab drop.
#[test]
fn mod_heap_churn_quota_and_o1_drop() {
    let heap = ModHeap::new(128 * 1024);
    let mut ptrs = Vec::new();
    for _ in 0..32 {
        let p = heap.alloc(1024, 16);
        assert!(!p.is_null());
        assert_eq!((p as usize) % 16, 0);
        ptrs.push(p);
    }
    // SAFETY: `ptrs[0]` was allocated by `heap` with `(1024, 16)`.
    let grown = unsafe { heap.realloc(ptrs[0], 1024, 16, 2048) };
    assert!(!grown.is_null());
    ptrs[0] = grown;

    for p in ptrs.drain(1..16) {
        // SAFETY: Each pointer in `ptrs[1..16]` was allocated by `heap` with `(1024, 16)`.
        unsafe { heap.dealloc(p, 1024, 16) };
    }
    // Exhaust quota cleanly (returns null, never panics).
    assert!(heap.alloc(512 * 1024, 16).is_null());
    assert!(heap.total_slab_bytes() <= heap.limit_bytes());
    assert!(heap.slab_count() >= 1);
    drop(heap);
}

/// Verifies frozen ABI Slots 3 (`iter_next_chunk`) and 10 (`spawn_task`) return
/// `KalpaResult::ERR_UNSUPPORTED` without dereferencing arguments or invoking callbacks.
#[test]
fn slots_3_and_10_return_err_unsupported() {
    let mut chunk = ChunkView {
        sys_ctx: ptr::null_mut(),
        entities: ptr::null(),
        cols: ptr::null(),
        cmd_buf: ptr::null_mut(),
        len: 0,
        col_count: 0,
        last_run_tick: 0,
        this_run_tick: 0,
        flags: 0,
        dirty_col_mask: 0,
    };
    // SAFETY: Slot 3 returns `ERR_UNSUPPORTED` without dereferencing pointers.
    let r3 = unsafe { (HOST_API.iter_next_chunk.unwrap())(ptr::null_mut(), 0, &mut chunk) };
    assert_eq!(r3, KalpaResult::ERR_UNSUPPORTED);

    unsafe extern "C" fn dummy_task(_ctx: *mut kalpa_abi::ModCtx, _p: *const u8, _n: usize) {}
    // SAFETY: Slot 10 returns `ERR_UNSUPPORTED` without invoking `dummy_task`.
    let r10 =
        unsafe { (HOST_API.spawn_task.unwrap())(ptr::null_mut(), 0, dummy_task, ptr::null(), 0) };
    assert_eq!(r10, KalpaResult::ERR_UNSUPPORTED);
}

/// Verifies all built-in components, resources, and `AppExit` resolve in `KalpaHostRegistry`,
/// and that Slot 4 (`res_ptr`) exposes `TransformLayout` read-only while rejecting `is_mut == 1`.
#[test]
fn builtin_handles_and_transform_layout_slot4_read() {
    let mut app = test_app();
    let world = app.world_mut();
    let reg = world.resource::<KalpaHostRegistry>();

    for name in [
        "Transform",
        "GlobalTransform",
        "SurfaceParams",
        "ShaderUniforms",
        "SurfaceAssets",
        "MeshSource",
        "LightParams",
        "CameraParams",
        "EntityName",
        "KalpaDespawnOnExit",
    ] {
        assert!(reg.resolve(HandleKind::Component, name, 0).is_ok());
    }
    for name in ["FrameTime", "InputSnapshot", "TransformLayout"] {
        assert!(reg.resolve(HandleKind::Resource, name, 0).is_ok());
    }
    assert!(reg.resolve(HandleKind::Message, "AppExit", 0).is_ok());

    let layout_h = reg
        .resolve(HandleKind::Resource, "TransformLayout", 0)
        .unwrap();
    let comp_id = reg.get(layout_h).unwrap().comp_id.unwrap();
    let res_access = [CompiledResAccess {
        handle: layout_h,
        comp_id: Some(comp_id),
        is_state: false,
        state_slot_ptr: None,
        writable: false,
    }];

    with_test_sys_ctx(
        world,
        "test",
        "read_layout",
        None,
        &[],
        &res_access,
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` points to a live stack `WorkerSysCtx` and `res_idx = 0` is valid.
            let ptr = unsafe { (HOST_API.res_ptr.unwrap())(sys_ctx, 0, 0) };
            assert!(!ptr.is_null());
            // SAFETY: `ptr` points to the live `TransformLayoutRes` resource bytes.
            let read_layout = unsafe { ptr::read_unaligned(ptr.cast::<TransformLayout>()) };
            assert_eq!(read_layout, TransformLayoutRes::default().0);
            assert_eq!(read_layout.size as usize, size_of::<Transform>());
            // SAFETY: Mutable request on a read-only resource must return null.
            assert!(unsafe { (HOST_API.res_ptr.unwrap())(sys_ctx, 0, 1) }.is_null());
        },
    );
}

/// Verifies `CmdBuf` replay resolves `TempSlot` parent/child hierarchies, auto-expands
/// intra-module `required_comps` (`LOCAL_COMP_HANDLE_BIT`) from `default_bytes`, records
/// `RelationEdges`, and halts re-entrant observer cascades strictly at `MAX_OBSERVER_DEPTH = 16`.
#[test]
fn cmd_buf_replay_temp_slot_required_comps_and_max_observer_depth() {
    let mut app = test_app();
    app.init_resource::<ScheduleControl>();

    static OBS_COUNT: AtomicUsize = AtomicUsize::new(0);
    static EVENT_HANDLE_RAW: AtomicUsize = AtomicUsize::new(0);
    OBS_COUNT.store(0, Ordering::SeqCst);

    unsafe extern "C" fn recursive_observer(
        sys_ctx: *mut SysCtx,
        _target: EntityBits,
        _ev: *const u8,
        _len: usize,
    ) {
        OBS_COUNT.fetch_add(1, Ordering::SeqCst);
        // SAFETY: `sys_ctx` is a valid host-owned `WorkerSysCtx` for this observer invocation.
        let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        let ev_h = HandleId(EVENT_HANDLE_RAW.load(Ordering::SeqCst) as u32);
        let mut buf = CmdBuf {
            ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
            cursor: 0,
            cap: 0,
        };
        // SAFETY: `sys_ctx` and `&mut buf` are valid pointers.
        let rc = unsafe { (HOST_API.cmd_flush_or_grow.unwrap())(sys_ctx, &mut buf, 128) };
        assert_eq!(rc, KalpaResult::OK);
        // SAFETY: `buf` was just grown by `cmd_flush_or_grow` to >= 128 bytes.
        let mut writer = unsafe { CmdWriter::from_cmd_buf(&mut buf).unwrap() };
        writer
            .write(KalpaCmd::Trigger {
                target: EntityTarget::Root,
                event: ev_h,
                bytes: &[],
            })
            .unwrap();
        drop(writer);
        worker.sync_cmd_cursor(&buf);
    }

    let world = app.world_mut();
    let req_default = Vel { vx: 7.0, vy: -3.0 };
    let req_handle = HandleId(LOCAL_COMP_HANDLE_BIT | 1);
    let comp_descs = [
        ComponentDesc {
            required_comps: &req_handle,
            required_count: 1,
            ..comp_desc("TagA", 11, 0, 1, 0)
        },
        ComponentDesc {
            default_bytes: ptr::from_ref(&req_default).cast::<u8>(),
            ..comp_desc(
                "VelComp",
                22,
                size_of::<Vel>() as u32,
                align_of::<Vel>() as u32,
                0,
            )
        },
        comp_desc("PulseEvent", 33, 0, 1, kalpa_abi::COMP_FLAG_GLOBAL_EVENT),
        comp_desc("FollowsRel", 44, 8, 8, kalpa_abi::COMP_FLAG_RELATION),
    ];

    assert_eq!(
        register_test_module(world, "test_obs_mod", &comp_descs, &[]),
        KalpaResult::OK
    );

    let (tag_h, vel_cid, ev_h, rel_h) = {
        let reg = world.resource::<KalpaHostRegistry>();
        let tag_h = reg.resolve(HandleKind::Component, "TagA", 11).unwrap();
        let vel_h = reg.resolve(HandleKind::Component, "VelComp", 22).unwrap();
        let ev_h = reg.resolve(HandleKind::Event, "PulseEvent", 33).unwrap();
        let rel_h = reg.resolve(HandleKind::Relation, "FollowsRel", 44).unwrap();
        (tag_h, reg.get(vel_h).unwrap().comp_id.unwrap(), ev_h, rel_h)
    };
    EVENT_HANDLE_RAW.store(ev_h.0 as usize, Ordering::SeqCst);

    replay_cmds(world, 1024, |w| {
        w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 1,
            comps: &[kalpa_abi::CmdComp {
                comp: tag_h,
                align: 1,
                bytes: &[],
            }],
        })
        .unwrap();
        w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Temp(1),
            temp_slot: 2,
            comps: &[],
        })
        .unwrap();
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Temp(2),
            target: EntityTarget::Temp(1),
            rel: rel_h,
        })
        .unwrap();
    });

    let mut vel_vals = Vec::new();
    let mut parent_count = 0usize;
    let mut child_ent = None;
    let mut parent_ent = None;
    let child_of_cid = world.component_id::<bevy::prelude::ChildOf>().unwrap();
    for arch in world.archetypes().iter().filter(|a| !a.is_empty()) {
        if arch.contains(vel_cid) {
            let tbl = world.storages().tables.get(arch.table_id()).unwrap();
            let e = tbl.entities()[0];
            parent_ent = Some(e);
            let row0 = world.entities().get(e).unwrap().unwrap().table_row;
            // SAFETY: `row0` is in bounds for `tbl` and `vel_cid` is present in this archetype.
            let ptr = unsafe { tbl.get_column(vel_cid).unwrap().get_data_unchecked(row0) };
            // SAFETY: `ptr` points to initialized `Vel` bytes.
            vel_vals.push(unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<Vel>()) });
        }
        if arch.contains(child_of_cid) {
            parent_count += arch.entities().len();
            let tbl = world.storages().tables.get(arch.table_id()).unwrap();
            child_ent = Some(tbl.entities()[0]);
        }
    }
    assert_eq!(vel_vals, vec![req_default]);
    assert_eq!(parent_count, 1);
    assert!(world.resource::<RelationEdges>().contains(
        child_ent.unwrap(),
        rel_h,
        parent_ent.unwrap()
    ));

    world
        .resource_mut::<KalpaRuntimeState>()
        .push_test_observer(CompiledObserver {
            mod_id: ModId(99),
            module_observer_idx: Some(0),
            mod_name: Arc::from("obs_mod"),
            name: Arc::from("rec_obs"),
            event_handle: ev_h,
            target_entity: EntityBits::INVALID,
            entry_fn: recursive_observer,
            queries: Arc::from([]),
            resources: Arc::from([]),
            flags: 0,
            active: true,
            faulted: Arc::new(AtomicBool::new(false)),
        });

    replay_cmds(world, 256, |w| {
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Root,
            event: ev_h,
            bytes: &[],
        })
        .unwrap();
    });
    assert_eq!(OBS_COUNT.load(Ordering::SeqCst), MAX_OBSERVER_DEPTH);
}

/// Verifies hot-reload field-wise POD migration on singleton `resource`s (preserving matching
/// `(name, type_hash, size)` fields across reorders/resizes while seeding new fields from
/// `default_bytes`) and verifies resized ECS `component`s return `ERR_SCHEMA_MISMATCH`.
#[test]
fn resource_pod_field_migration_and_component_schema_mismatch() {
    let mut app = test_app();
    let world = app.world_mut();

    let old_fields = [
        field_desc("speed", 101, FIELD_TYPE_F32, 0),
        field_desc("count", 102, FIELD_TYPE_U32, 4),
    ];
    let old_def = OldCfg {
        speed: 1.0,
        count: 1,
    };
    let old_comp = ComponentDesc {
        fields: old_fields.as_ptr(),
        default_bytes: ptr::from_ref(&old_def).cast::<u8>(),
        field_count: 2,
        ..comp_desc(
            "SimCfg",
            0xAAAA,
            size_of::<OldCfg>() as u32,
            align_of::<OldCfg>() as u32,
            kalpa_abi::COMP_FLAG_RESOURCE,
        )
    };
    assert_eq!(
        register_test_module(world, "res_mod", &[old_comp], &[]),
        KalpaResult::OK
    );

    let res_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::Resource, "SimCfg", 0xAAAA)
        .unwrap();
    let cid1 = world
        .resource::<KalpaHostRegistry>()
        .get(res_h)
        .unwrap()
        .comp_id
        .unwrap();
    let live_pod = PodBytes::from_value(OldCfg {
        speed: 42.5,
        count: 99,
    });
    write_live_resource_bytes(world, cid1, live_pod.as_slice());

    let new_fields = [
        field_desc("count", 102, FIELD_TYPE_U32, 0),
        field_desc("extra", 101, FIELD_TYPE_F32, 4),
        field_desc("speed", 101, FIELD_TYPE_F32, 8),
    ];
    let new_def = NewCfg {
        count: 0,
        extra: 3.25,
        speed: 0.0,
    };
    let new_comp = ComponentDesc {
        fields: new_fields.as_ptr(),
        default_bytes: ptr::from_ref(&new_def).cast::<u8>(),
        field_count: 3,
        ..comp_desc(
            "SimCfg",
            0xBBBB,
            size_of::<NewCfg>() as u32,
            align_of::<NewCfg>() as u32,
            kalpa_abi::COMP_FLAG_RESOURCE,
        )
    };
    assert_eq!(
        register_test_module(world, "res_mod", &[new_comp], &[]),
        KalpaResult::OK
    );

    let cid2 = world
        .resource::<KalpaHostRegistry>()
        .get(res_h)
        .unwrap()
        .comp_id
        .unwrap();
    let ptr = world.get_resource_by_id(cid2).unwrap();
    // SAFETY: `ptr` points to the migrated `NewCfg` resource bytes.
    let migrated = unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<NewCfg>()) };
    assert_eq!(
        migrated,
        NewCfg {
            count: 99,
            extra: 3.25,
            speed: 42.5,
        }
    );

    // Dense component resize MUST return ERR_SCHEMA_MISMATCH.
    let c1 = comp_desc("DenseItem", 1, 4, 4, 0);
    assert_eq!(
        register_test_module(world, "res_mod", &[c1], &[]),
        KalpaResult::OK
    );
    let c2 = ComponentDesc {
        schema_hash: 2,
        size: 8,
        ..c1
    };
    assert_eq!(
        register_test_module(world, "res_mod", &[c2], &[]),
        KalpaResult::ERR_SCHEMA_MISMATCH
    );
}

/// Verifies Slot 2 `for_each_chunk` dirty-mask `summary_tick` stamping and `CHUNK_STOP` early exit,
/// plus Slot 5 `entity_get` change detection (`is_mut == 0` leaves `summary_tick` untouched while
/// `is_mut == 1` stamps `changed_tick` and `summary_tick`).
#[test]
fn summary_tick_dirtying_chunk_stop_and_slot5_entity_get() {
    let mut app = test_app();
    let world = app.world_mut();

    let comp = comp_desc("Health", 77, 4, 4, 0);
    assert_eq!(
        register_test_module(world, "tick_mod", &[comp], &[]),
        KalpaResult::OK
    );

    let health_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::Component, "Health", 77)
        .unwrap();
    let health_cid = world
        .resource::<KalpaHostRegistry>()
        .get(health_h)
        .unwrap()
        .comp_id
        .unwrap();

    replay_cmds(world, 512, |w| {
        let mut batch = Vec::new();
        batch.extend_from_slice(&10u32.to_ne_bytes());
        batch.extend_from_slice(&20u32.to_ne_bytes());
        w.write(KalpaCmd::SpawnBatch {
            count: 2,
            comps: &[kalpa_abi::CmdBatchComp {
                comp: health_h,
                stride: 4,
                align: 4,
                bytes: &batch,
            }],
        })
        .unwrap();
    });

    world.increment_change_tick();
    let this_run = world.change_tick();
    let last_run = world.last_change_tick();

    let queries = [CompiledQuery {
        kind: QUERY_KIND_ECS,
        schema_hash: 0,
        terms: vec![CompiledQueryTerm {
            handle: health_h,
            comp_id: Some(health_cid),
            stride: 4,
            is_sparse: false,
            flags: COL_FLAG_WRITE,
        }],
        data_term_indices: vec![0],
    }];

    unsafe extern "C" fn chunk_cb(chunk: *const ChunkView, count_ptr: *mut c_void) -> u64 {
        // SAFETY: `chunk` is a valid host-initialized `ChunkView` and `count_ptr` points to `AtomicUsize`.
        let ch = unsafe { &*chunk };
        assert_eq!(ch.len, 2);
        // SAFETY: `ch.cols` has `col_count == 1` valid `ColView`.
        let col = unsafe { &*ch.cols };
        // SAFETY: `col.ptr` holds `ch.len` `u32` values and `col.changed_ticks` holds `ch.len` `u32` ticks.
        unsafe {
            let v0 = ptr::read_unaligned(col.ptr.cast::<u32>()) + 5;
            ptr::write_unaligned(col.ptr.cast::<u32>(), v0);
            ptr::write_unaligned(col.changed_ticks, ch.this_run_tick);
            (*count_ptr.cast::<AtomicUsize>()).fetch_add(1, Ordering::SeqCst);
        }
        1u64 | CHUNK_STOP
    }

    let seen_chunks = AtomicUsize::new(0);
    with_test_sys_ctx(
        world,
        "tick_mod",
        "dirty_sys",
        Some((last_run, this_run)),
        &queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` and `seen_chunks` are valid for this `for_each_chunk` call.
            let rc_fe = unsafe {
                (HOST_API.for_each_chunk.unwrap())(
                    sys_ctx,
                    0,
                    FOR_EACH_SEQ,
                    chunk_cb,
                    ptr::from_ref(&seen_chunks).cast_mut().cast(),
                )
            };
            assert_eq!(rc_fe, KalpaResult::OK);
        },
    );
    assert_eq!(seen_chunks.load(Ordering::SeqCst), 1);
    assert_eq!(table_summary_tick(world, health_cid, 2), this_run);

    let e0 = world
        .storages()
        .tables
        .iter()
        .find(|t| t.has_column(health_cid) && t.entity_count() == 2)
        .unwrap()
        .entities()[0];

    world.increment_change_tick();
    let next_run = world.change_tick();

    with_test_sys_ctx(
        world,
        "tick_mod",
        "entity_get_sys",
        Some((this_run, next_run)),
        &queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` is valid; `is_mut == 0` must NOT bump `summary_tick`.
            let ro = unsafe {
                (HOST_API.entity_get.unwrap())(sys_ctx, 0, EntityBits(e0.to_bits()), 0, 0)
            };
            assert!(!ro.is_null());
        },
    );
    assert_eq!(table_summary_tick(world, health_cid, 2), this_run);

    with_test_sys_ctx(
        world,
        "tick_mod",
        "entity_get_sys",
        Some((this_run, next_run)),
        &queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` is valid; `is_mut == 1` bumps both `changed_tick` and `summary_tick`.
            let rw = unsafe {
                (HOST_API.entity_get.unwrap())(sys_ctx, 0, EntityBits(e0.to_bits()), 0, 1)
            };
            assert!(!rw.is_null());
        },
    );
    assert_eq!(table_summary_tick(world, health_cid, 2), next_run);
}

/// Verifies `QUERY_KIND_MESSAGE` unified push over `DynamicMessageQueues` delivers contiguous POD
/// slices and advances persistent per-`(mod_name, sys_name, msg_schema_hash)` reader cursors so a
/// subsequent read observes zero already-consumed messages.
#[test]
fn dynamic_message_queue_persistent_cursors_and_par_push() {
    let mut app = test_app();
    let world = app.world_mut();

    let msg_desc = comp_desc("HitMsg", 0xDEAD_BEEF, 4, 4, kalpa_abi::COMP_FLAG_MESSAGE);
    assert_eq!(
        register_test_module(world, "msg_mod", &[msg_desc], &[]),
        KalpaResult::OK
    );

    let msg_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::Message, "HitMsg", 0xDEAD_BEEF)
        .unwrap();
    for val in [123u32, 456u32] {
        world
            .resource_mut::<DynamicMessageQueues>()
            .push(msg_h, 4, 0xDEAD_BEEF, &val.to_ne_bytes())
            .unwrap();
    }

    let queries = [CompiledQuery {
        kind: QUERY_KIND_MESSAGE,
        schema_hash: 0xDEAD_BEEF,
        terms: vec![CompiledQueryTerm {
            handle: msg_h,
            comp_id: None,
            stride: 4,
            is_sparse: false,
            flags: COL_FLAG_READ,
        }],
        data_term_indices: vec![0],
    }];

    unsafe extern "C" fn msg_cb(chunk: *const ChunkView, sum_ptr: *mut c_void) -> u64 {
        // SAFETY: `chunk` points to a valid `ChunkView` and `sum_ptr` points to `AtomicUsize`.
        let ch = unsafe { &*chunk };
        assert_eq!(ch.flags & QUERY_KIND_MESSAGE, QUERY_KIND_MESSAGE);
        assert!(ch.entities.is_null());
        // SAFETY: `ch.cols` has 1 valid `ColView` pointing to `ch.len` contiguous `u32` elements.
        let acc: usize = unsafe {
            let col = &*ch.cols;
            (0..ch.len)
                .map(|i| ptr::read_unaligned(col.ptr.add(i * 4).cast::<u32>()) as usize)
                .sum()
        };
        // SAFETY: `sum_ptr` points to a live `AtomicUsize`.
        unsafe { (*sum_ptr.cast::<AtomicUsize>()).fetch_add(acc, Ordering::SeqCst) };
        0
    }

    for (flags, expected_sum) in [(FOR_EACH_PAR, 579usize), (FOR_EACH_SEQ, 0usize)] {
        let sum = AtomicUsize::new(0);
        with_test_sys_ctx(
            world,
            "msg_mod",
            "reader_sys",
            None,
            &queries,
            &[],
            &[],
            |sys_ctx| {
                // SAFETY: `sys_ctx` and `sum` are valid for `for_each_chunk`.
                let rc = unsafe {
                    (HOST_API.for_each_chunk.unwrap())(
                        sys_ctx,
                        0,
                        flags,
                        msg_cb,
                        ptr::from_ref(&sum).cast_mut().cast(),
                    )
                };
                assert_eq!(rc, KalpaResult::OK);
            },
        );
        assert_eq!(sum.load(Ordering::SeqCst), expected_sum);
    }

    assert_eq!(
        world
            .resource::<DynamicMessageQueues>()
            .cursor(&MessageCursorKey {
                mod_name: "msg_mod".to_owned(),
                sys_name: "reader_sys".to_owned(),
                msg_schema_hash: 0xDEAD_BEEF,
            }),
        2
    );
}

/// Verifies Slot 11 (`call_exported`) zero-atomic synchronous dispatch, Slot 12 (`log_or_fault`)
/// `LOG_LEVEL_FAULT` module disarm, permanent `OnceQueues` enqueue/drain lifecycle, and the
/// leased-schedule guard returning `ModLoadError::ScheduleLeased`.
#[test]
fn slot11_call_exported_slot12_fault_once_queues_and_leased_guard() {
    let mut app = test_app();

    static ONCE_RAN: AtomicUsize = AtomicUsize::new(0);
    ONCE_RAN.store(0, Ordering::SeqCst);

    unsafe extern "C" fn add_two(
        _sys: *mut SysCtx,
        args_ptr: *const u8,
        args_len: usize,
        ret_ptr: *mut u8,
        ret_cap: usize,
        out_ret_len: *mut usize,
    ) -> KalpaResult {
        if args_len != 4 || ret_cap < 4 {
            return KalpaResult::ERR_INVALID_ARG;
        }
        let mut buf = [0u8; 4];
        // SAFETY: `args_ptr` is readable for 4 bytes and `ret_ptr` is writable for 4 bytes.
        unsafe {
            ptr::copy_nonoverlapping(args_ptr, buf.as_mut_ptr(), 4);
            let val = u32::from_ne_bytes(buf) + 2;
            ptr::copy_nonoverlapping(val.to_ne_bytes().as_ptr(), ret_ptr, 4);
            if !out_ret_len.is_null() {
                out_ret_len.write(4);
            }
        }
        KalpaResult::OK
    }

    unsafe extern "C" fn once_fn(_sys: *mut SysCtx) {
        ONCE_RAN.fetch_add(1, Ordering::SeqCst);
    }

    let world = app.world_mut();
    let ex = ExportedFnDesc {
        name: StrView::from_static("add_two"),
        sig_hash: 999,
        func: Some(add_two),
    };
    assert_eq!(
        register_test_module(world, "exp_mod", &[], &[ex]),
        KalpaResult::OK
    );

    let fn_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::ExportedFn, "add_two", 999)
        .unwrap();
    let exported = world.resource::<KalpaHostRegistry>().exported_snapshot();

    with_test_sys_ctx(
        world,
        "exp_mod",
        "caller",
        None,
        &[],
        &[],
        &exported,
        |sys_ctx| {
            let arg = 40u32.to_ne_bytes();
            let mut ret = [0u8; 4];
            let mut ret_len = 0usize;
            // SAFETY: `sys_ctx`, `arg`, `ret`, and `ret_len` satisfy Slot 11 preconditions.
            let rc_call = unsafe {
                (HOST_API.call_exported.unwrap())(
                    sys_ctx,
                    fn_h,
                    arg.as_ptr(),
                    4,
                    ret.as_mut_ptr(),
                    4,
                    &mut ret_len,
                )
            };
            assert_eq!(rc_call, KalpaResult::OK);
            assert_eq!(ret_len, 4);
            assert_eq!(u32::from_ne_bytes(ret), 42);
        },
    );

    let host_ctx = HostCtxData {
        faulted: Arc::new(AtomicBool::new(false)),
        registry_during_init: AtomicPtr::new(ptr::null_mut()),
    };
    // SAFETY: `host_ctx` is a valid `HostCtxData` for `log_or_fault`.
    unsafe {
        (HOST_API.log_or_fault.unwrap())(
            ptr::from_ref(&host_ctx).cast(),
            kalpa_abi::LOG_LEVEL_FAULT,
            StrView::from_static("exp_mod"),
            StrView::from_static("intentional test fault"),
        );
    }
    assert!(host_ctx.faulted.load(Ordering::Acquire));

    assert!(!super::once_queue_non_empty(
        world,
        "Update",
        OncePhase::Post
    ));
    world.enqueue_once_fn("Update", OncePhase::Post, once_fn);
    assert!(super::once_queue_non_empty(
        world,
        "Update",
        OncePhase::Post
    ));
    super::run_once_queue(world, "Update", OncePhase::Post);
    assert_eq!(ONCE_RAN.load(Ordering::SeqCst), 1);
    assert!(!super::once_queue_non_empty(
        world,
        "Update",
        OncePhase::Post
    ));

    let removed = world.resource_mut::<Schedules>().remove_temporarily(Update);
    let res = world.load_native_dll(std::path::Path::new("nonexistent.dylib"), 0);
    assert!(matches!(res, Err(ModLoadError::ScheduleLeased)));
    if let Some(sched) = removed {
        world.resource_mut::<Schedules>().reinsert(sched);
    }
    let _ = (
        COL_FLAG_SPARSE,
        RESOLVE_KIND_COMP,
        RESOLVE_KIND_RES,
        RESOLVE_KIND_MSG,
        RESOLVE_KIND_FN,
    );
}

/// Smoke-checks that the core ABI descriptor types remain sized and importable from `kalpa_abi`.
#[test]
fn system_desc_smoke_compile_checks() {
    let _ = size_of::<SystemDesc>();
    let _ = size_of::<QueryDesc>();
    let _ = size_of::<QueryTermDesc>();
    let _ = size_of::<ResourceAccessDesc>();
}

/// Verifies that a topology-changing module reload preserves Slot 11 handles re-exported by v2
/// (pointing at v2's updated function) while clearing handles dropped between v1 and v2.
#[test]
fn topology_changing_commit_preserves_reexported_handles_and_clears_removed() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    let world = app.world_mut();

    unsafe extern "C" fn fn_v1(
        _sys: *mut SysCtx,
        _args_ptr: *const u8,
        _args_len: usize,
        _ret_ptr: *mut u8,
        _ret_cap: usize,
        _out_ret_len: *mut usize,
    ) -> KalpaResult {
        KalpaResult::OK
    }

    unsafe extern "C" fn fn_v2(
        _sys: *mut SysCtx,
        _args_ptr: *const u8,
        _args_len: usize,
        _ret_ptr: *mut u8,
        _ret_cap: usize,
        _out_ret_len: *mut usize,
    ) -> KalpaResult {
        KalpaResult::ERR_UNSUPPORTED
    }

    unsafe extern "C" fn sys_stub(_sys: *mut SysCtx) {}

    // Commit v1 with two exports: `kept_fn` and `dropped_fn`.
    let (h_kept, h_dropped) = {
        let mut reg = world.resource_mut::<KalpaHostRegistry>();
        let h1 = reg.register_exported_fn("kept_fn", 1, fn_v1);
        let h2 = reg.register_exported_fn("dropped_fn", 2, fn_v1);
        reg.refresh_exported_snapshot();
        (h1, h2)
    };
    let id1 = commit_dummy_module(
        world,
        StagedModule {
            name: "exp_reload_mod".to_owned(),
            systems: Vec::new(),
            observers: Vec::new(),
            exported_handles: vec![h_kept, h_dropped],
        },
    );

    // Simulate v2: re-registers `kept_fn` -> `fn_v2`, omits `dropped_fn`, and changes topology.
    let h_kept_v2 = {
        let mut reg = world.resource_mut::<KalpaHostRegistry>();
        let h = reg.register_exported_fn("kept_fn", 1, fn_v2);
        reg.refresh_exported_snapshot();
        h
    };
    assert_eq!(h_kept_v2, h_kept);

    let id2 = commit_dummy_module(
        world,
        StagedModule {
            name: "exp_reload_mod".to_owned(),
            systems: vec![StagedSystem {
                name: "s1".to_owned(),
                schedule_name: "Update".to_owned(),
                set_name: String::new(),
                before_set: String::new(),
                after_set: String::new(),
                entry_fn: sys_stub,
                queries: Vec::new(),
                resources: Vec::new(),
                schedule_state_handle: HandleId::INVALID,
                schedule_state_variant: 0,
                when_state_handle: HandleId::INVALID,
                when_state_variant: 0,
                flags: 0,
            }],
            observers: Vec::new(),
            exported_handles: vec![h_kept_v2],
        },
    );
    assert_ne!(id1, id2);

    let snap = world.resource::<KalpaHostRegistry>().exported_snapshot();
    let kept_fn = snap
        .get(h_kept.0 as usize)
        .and_then(|x| *x)
        .expect("re-exported kept_fn must NOT be cleared on topology-changing reload");
    // SAFETY: `fn_v2` ignores pointers and returns `KalpaResult::ERR_UNSUPPORTED`.
    let rc = unsafe {
        kept_fn(
            ptr::null_mut(),
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
        )
    };
    assert_eq!(rc, KalpaResult::ERR_UNSUPPORTED);
    assert!(
        snap.get(h_dropped.0 as usize).copied().flatten().is_none(),
        "dropped_fn must be cleared when omitted from v2"
    );
}

#[test]
fn inspector_ext_reads_writes_pod_stamps_summary_tick_and_records_duration() {
    use crate::types::KalpaInspectorExt;
    use bevy::prelude::{Changed, Entity, QueryState};
    use kalpa_abi::COMP_FLAG_RESOURCE;

    let mut app = test_app();
    app.init_resource::<ScheduleControl>();

    let speed_default = 4.25_f32;
    let vel_default = Vel { vx: 1.0, vy: 2.0 };
    let vel_fields = [
        FieldDesc {
            name: StrView::from_static("vx"),
            type_hash: 1,
            type_tag: FIELD_TYPE_F32,
            offset: 0,
            size: 4,
            align: 4,
        },
        FieldDesc {
            name: StrView::from_static("vy"),
            type_hash: 1,
            type_tag: FIELD_TYPE_F32,
            offset: 4,
            size: 4,
            align: 4,
        },
    ];
    let res_fields = [FieldDesc {
        name: StrView::from_static("speed"),
        type_hash: 1,
        type_tag: FIELD_TYPE_F32,
        offset: 0,
        size: 4,
        align: 4,
    }];

    let comp_descs = [
        ComponentDesc {
            fields: vel_fields.as_ptr(),
            field_count: 2,
            default_bytes: ptr::from_ref(&vel_default).cast::<u8>(),
            ..comp_desc("InspectorVel", 901, 8, 4, 0)
        },
        ComponentDesc {
            fields: res_fields.as_ptr(),
            field_count: 1,
            default_bytes: ptr::from_ref(&speed_default).cast::<u8>(),
            ..comp_desc("InspectorRes", 902, 4, 4, COMP_FLAG_RESOURCE)
        },
    ];

    let handles =
        app.world_mut()
            .resource_scope(|w, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
                reg.commit_components(w, &comp_descs).unwrap()
            });
    let vel_h = handles[0];
    let res_h = handles[1];

    // Verify `FieldDesc::type_tag` preserved in cached `kalpa_types()`.
    let types = app.world().kalpa_types();
    let vel_meta = types.iter().find(|t| t.handle == vel_h).unwrap();
    assert_eq!(vel_meta.fields.len(), 2);
    assert_eq!(vel_meta.fields[0].type_tag, FIELD_TYPE_F32);
    assert!(!vel_meta.is_resource);
    let res_meta = types.iter().find(|t| t.handle == res_h).unwrap();
    assert!(res_meta.is_resource);

    // Spawn an entity with `SurfaceParams` + dynamic `InspectorVel` via `CmdBuf` or direct insertion.
    let e = app.world_mut().spawn(crate::SurfaceParams::default()).id();
    let surf_h = app
        .world()
        .kalpa_types()
        .iter()
        .find(|t| t.name == "SurfaceParams")
        .unwrap()
        .handle;

    // Advance one update so `Changed<SurfaceParams>` clears.
    let mut changed_q: QueryState<Entity, Changed<crate::SurfaceParams>> =
        app.world_mut().query_filtered();
    assert_eq!(changed_q.iter(app.world()).count(), 1);
    app.update();
    assert_eq!(changed_q.iter(app.world()).count(), 0);

    // `write_pod_component` must stamp `changed_ticks` + `summary_tick` so `Changed<SurfaceParams>` fires!
    let mut buf = Vec::new();
    assert!(
        app.world()
            .read_pod_component_into(e, surf_h, &mut buf)
            .is_some()
    );
    assert_eq!(buf.len(), size_of::<crate::SurfaceParams>());
    // Mutate roughness at offset 36 -> 0.77.
    buf[36..40].copy_from_slice(&0.77_f32.to_le_bytes());
    app.world_mut()
        .write_pod_component(e, surf_h, &buf)
        .unwrap();
    assert_eq!(changed_q.iter(app.world()).count(), 1);
    assert!(
        (app.world()
            .get::<crate::SurfaceParams>(e)
            .unwrap()
            .roughness
            - 0.77)
            .abs()
            < 1e-6
    );

    // Resource read/write round-trip.
    assert!(app.world().read_pod_resource_into(res_h, &mut buf));
    assert_eq!(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]), 4.25);
    buf[0..4].copy_from_slice(&9.5_f32.to_le_bytes());
    app.world_mut().write_pod_resource(res_h, &buf).unwrap();
    assert!(app.world().read_pod_resource_into(res_h, &mut buf));
    assert_eq!(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]), 9.5);

    // Verify `archetype_handles_into` discovers `SurfaceParams` at archetype granularity.
    let mut arch_handles = Vec::new();
    let ent_ref = app.world().entity(e);
    let arch = ent_ref.archetype();
    app.world()
        .kalpa_archetype_handles_into(arch, &mut arch_handles);
    assert!(arch_handles.contains(&surf_h));
}

#[test]
fn inspector_ext_rejections_sparse_quat_revision_and_validate_errors() {
    use crate::types::{KalpaInspectorExt, KalpaRegistryRevision};
    use bevy::prelude::{Changed, Entity, Quat, QueryState, Transform, Vec3};
    use kalpa_abi::{COMP_FLAG_RELATION, COMP_FLAG_SPARSE};

    let mut app = test_app();
    let rev0 = app.world().resource::<KalpaRegistryRevision>().0;

    // Register a `@sparse` component and verify `validate_components` rejections.
    let sparse_field = [FieldDesc {
        name: StrView::from_static("shield"),
        type_hash: 1,
        type_tag: FIELD_TYPE_F32,
        offset: 0,
        size: 4,
        align: 4,
    }];
    let sparse_default = 25.0_f32;
    let sparse_desc = [ComponentDesc {
        fields: sparse_field.as_ptr(),
        field_count: 1,
        default_bytes: ptr::from_ref(&sparse_default).cast::<u8>(),
        ..comp_desc("SparseShield", 950, 4, 4, COMP_FLAG_SPARSE)
    }];

    app.world()
        .resource::<KalpaHostRegistry>()
        .validate_components(&sparse_desc)
        .unwrap();

    // Validation error checks: empty name, non-power-of-two align, unaligned size, bad relation, null ptrs.
    let reg = app.world().resource::<KalpaHostRegistry>();
    assert_eq!(
        reg.validate_components(&[comp_desc("", 1, 4, 4, 0)]),
        Err((KalpaResult::ERR_INVALID_ARG, String::new()))
    );
    assert_eq!(
        reg.validate_components(&[comp_desc("BadAlign", 1, 4, 3, 0)]),
        Err((KalpaResult::ERR_INVALID_ARG, "BadAlign".to_owned()))
    );
    assert_eq!(
        reg.validate_components(&[comp_desc("UnalignedSize", 1, 6, 4, 0)]),
        Err((KalpaResult::ERR_INVALID_ARG, "UnalignedSize".to_owned()))
    );
    assert_eq!(
        reg.validate_components(&[comp_desc("BadRel", 1, 4, 4, COMP_FLAG_RELATION)]),
        Err((KalpaResult::ERR_INVALID_ARG, "BadRel".to_owned()))
    );
    let mut null_fields_desc = comp_desc("NullFields", 1, 4, 4, 0);
    null_fields_desc.field_count = 1;
    assert_eq!(
        reg.validate_components(&[null_fields_desc]),
        Err((KalpaResult::ERR_NULL_PTR, "NullFields".to_owned()))
    );
    let mut null_req_desc = comp_desc("NullReq", 1, 4, 4, 0);
    null_req_desc.required_count = 1;
    assert_eq!(
        reg.validate_components(&[null_req_desc]),
        Err((KalpaResult::ERR_NULL_PTR, "NullReq".to_owned()))
    );

    let sparse_h =
        app.world_mut()
            .resource_scope(|w, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
                reg.commit_components(w, &sparse_desc).unwrap()[0]
            });

    let staged = StagedModule {
        name: "rev_test".to_owned(),
        systems: Vec::new(),
        observers: Vec::new(),
        exported_handles: Vec::new(),
    };
    let mid = commit_dummy_module(app.world_mut(), staged);
    let rev1 = app.world().resource::<KalpaRegistryRevision>().0;
    assert!(rev1 > rev0);
    app.world_mut().unload_mod(mid).unwrap();
    let rev2 = app.world().resource::<KalpaRegistryRevision>().0;
    assert!(rev2 > rev1);

    // Spawn entity with Transform + GlobalTransform + SparseShield.
    let e = app
        .world_mut()
        .spawn((
            Transform::from_xyz(1.0, 2.0, 3.0),
            bevy::prelude::GlobalTransform::from_xyz(4.0, 5.0, 6.0),
        ))
        .id();
    replay_cmds(app.world_mut(), 1024, |w| {
        w.write(KalpaCmd::Insert {
            target: EntityTarget::Existing(EntityBits(e.to_bits())),
            comps: &[kalpa_abi::CmdComp {
                comp: sparse_h,
                align: 4,
                bytes: &50.0_f32.to_le_bytes(),
            }],
        })
        .unwrap();
    });

    let tf_h = app
        .world()
        .kalpa_types()
        .iter()
        .find(|t| t.name == "Transform")
        .unwrap()
        .handle;
    let gt_h = app
        .world()
        .kalpa_types()
        .iter()
        .find(|t| t.name == "GlobalTransform")
        .unwrap()
        .handle;
    let ft_h = app
        .world()
        .kalpa_types()
        .iter()
        .find(|t| t.name == "FrameTime")
        .unwrap()
        .handle;

    // Unknown handle, invalid handle, wrong kind, wrong byte length, and read-only GlobalTransform.
    let mut buf = Vec::new();
    assert!(
        app.world()
            .read_pod_component_into(e, HandleId::INVALID, &mut buf)
            .is_none()
    );
    assert!(
        app.world()
            .read_pod_component_into(e, HandleId(999_999), &mut buf)
            .is_none()
    );
    assert!(
        app.world()
            .read_pod_component_into(e, ft_h, &mut buf)
            .is_none()
    );
    assert_eq!(
        app.world_mut()
            .write_pod_component(e, HandleId(999_999), &[]),
        Err(KalpaResult::ERR_NOT_FOUND)
    );
    assert_eq!(
        app.world_mut().write_pod_component(e, ft_h, &[0u8; 24]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut().write_pod_component(e, gt_h, &[0u8; 64]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut().write_pod_component(e, sparse_h, &[0u8; 2]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert!(!app.world().read_pod_resource_into(tf_h, &mut buf));
    assert!(
        !app.world()
            .read_pod_resource_into(HandleId(999_999), &mut buf)
    );
    assert_eq!(
        app.world_mut().write_pod_resource(tf_h, &[0u8; 48]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut().write_pod_resource(ft_h, &[0u8; 4]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );

    // Read GlobalTransform 64B Mat4 and SparseShield.
    assert!(
        app.world()
            .read_pod_component_into(e, gt_h, &mut buf)
            .is_some()
    );
    assert_eq!(buf.len(), 64);
    assert!(
        app.world()
            .read_pod_component_into(e, sparse_h, &mut buf)
            .is_some()
    );
    assert_eq!(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]), 50.0);
    app.world_mut()
        .write_pod_component(e, sparse_h, &75.0_f32.to_le_bytes())
        .unwrap();
    assert!(
        app.world()
            .read_pod_component_into(e, sparse_h, &mut buf)
            .is_some()
    );
    assert_eq!(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]), 75.0);

    // `Transform` write normalizes zero-length quaternion to `Quat::IDENTITY` and bumps `Changed<Transform>`.
    let mut changed_tf: QueryState<Entity, Changed<Transform>> = app.world_mut().query_filtered();
    app.update();
    assert_eq!(changed_tf.iter(app.world()).count(), 0);
    assert!(
        app.world()
            .read_pod_component_into(e, tf_h, &mut buf)
            .is_some()
    );
    let rot_off = core::mem::offset_of!(Transform, rotation);
    buf[rot_off..rot_off + 16].fill(0);
    app.world_mut().write_pod_component(e, tf_h, &buf).unwrap();
    assert_eq!(changed_tf.iter(app.world()).count(), 1);
    let tf = app.world().get::<Transform>(e).unwrap();
    assert_eq!(tf.translation, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(tf.rotation, Quat::IDENTITY);

    // Despawned entity yields empty handles and ERR_NOT_FOUND on write.
    assert!(app.world_mut().despawn(e));
    let mut handles_out = vec![HandleId(1)];
    app.world().entity_kalpa_handles_into(e, &mut handles_out);
    assert!(handles_out.is_empty());
    assert_eq!(
        app.world_mut().write_pod_component(e, tf_h, &buf),
        Err(KalpaResult::ERR_NOT_FOUND)
    );
}

#[test]
fn once_pre_post_multi_schedule_ordering_and_faulted_skip() {
    use super::lifecycle_ffi::{OnceEntry, OnceQueues, enqueue_once_entry_impl};
    use bevy::app::FixedUpdate;
    use bevy::prelude::IntoScheduleConfigs;

    static TRACE: parking_lot::Mutex<Vec<&'static str>> = parking_lot::Mutex::new(Vec::new());

    unsafe extern "C" fn once_pre_cb(_ctx: *mut SysCtx) {
        TRACE.lock().push("pre");
    }
    unsafe extern "C" fn once_post_cb(_ctx: *mut SysCtx) {
        TRACE.lock().push("post");
    }
    unsafe extern "C" fn once_faulted_cb(_ctx: *mut SysCtx) {
        TRACE.lock().push("faulted_should_not_run");
    }

    fn dyn_marker() {
        TRACE.lock().push("dyn");
    }

    TRACE.lock().clear();
    let mut app = App::new();
    app.add_plugins(crate::KalpaPlugin::default());
    app.add_systems(
        FixedUpdate,
        dyn_marker.in_set(crate::types::KalpaDynamicSet),
    );

    // Enqueue Post before Pre and verify Pre -> Dyn -> Post execution order.
    app.world_mut()
        .enqueue_once_fn("FixedUpdate", OncePhase::Post, once_post_cb);
    app.world_mut()
        .enqueue_once_fn("FixedUpdate", OncePhase::Pre, once_pre_cb);

    // Push a faulted OnceEntry onto PreUpdate alongside a valid entry and verify faulted is skipped.
    enqueue_once_entry_impl(
        app.world_mut(),
        OnceEntry {
            mod_id: None,
            mod_name: "faulted_mod".to_owned(),
            sys_name: "bad".to_owned(),
            schedule_name: "PreUpdate".to_owned(),
            phase: OncePhase::Pre,
            entry_fn: once_faulted_cb,
            queries: Vec::new(),
            resources: Vec::new(),
            faulted: Arc::new(AtomicBool::new(true)),
        },
    );
    app.world_mut()
        .enqueue_once_fn("PreUpdate", OncePhase::Pre, once_pre_cb);

    app.world_mut().run_schedule(FixedUpdate);
    assert_eq!(*TRACE.lock(), vec!["pre", "dyn", "post"]);

    TRACE.lock().clear();
    app.world_mut().run_schedule(bevy::app::PreUpdate);
    assert_eq!(*TRACE.lock(), vec!["pre"]);
    assert!(
        !app.world()
            .resource::<OnceQueues>()
            .non_empty("PreUpdate", OncePhase::Pre)
    );
}

#[test]
fn fifo_breadth_first_observer_wave_order() {
    let mut app = test_app();
    let world = app.world_mut();

    static ORDER: parking_lot::Mutex<Vec<&'static str>> = parking_lot::Mutex::new(Vec::new());
    static HANDLES: parking_lot::Mutex<[u32; 5]> = parking_lot::Mutex::new([0; 5]);
    ORDER.lock().clear();

    let descs = [
        comp_desc("Ev1", 1, 0, 1, kalpa_abi::COMP_FLAG_GLOBAL_EVENT),
        comp_desc("Ev2", 2, 0, 1, kalpa_abi::COMP_FLAG_GLOBAL_EVENT),
        comp_desc("Ev1Child", 3, 0, 1, kalpa_abi::COMP_FLAG_GLOBAL_EVENT),
        comp_desc("Ev2Child", 4, 0, 1, kalpa_abi::COMP_FLAG_GLOBAL_EVENT),
        comp_desc("EvGrandchild", 5, 0, 1, kalpa_abi::COMP_FLAG_GLOBAL_EVENT),
    ];
    let hs = world.resource_scope(|w, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
        reg.commit_components(w, &descs).unwrap()
    });
    *HANDLES.lock() = [hs[0].0, hs[1].0, hs[2].0, hs[3].0, hs[4].0];

    /// # Safety
    /// - `sys_ctx` must be a valid host-owned `*mut SysCtx` for the active observer invocation.
    unsafe fn emit_trigger(sys_ctx: *mut SysCtx, ev_handle: HandleId) {
        // SAFETY: `sys_ctx` is a valid host-owned `WorkerSysCtx`.
        let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        let mut buf = CmdBuf {
            ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
            cursor: 0,
            cap: 0,
        };
        // SAFETY: `sys_ctx` and `&mut buf` are valid pointers for Slot 6.
        let grow_res = unsafe { (HOST_API.cmd_flush_or_grow.unwrap())(sys_ctx, &mut buf, 128) };
        assert_eq!(grow_res, KalpaResult::OK);
        // SAFETY: `buf` was grown to >= 128 bytes.
        let mut writer = unsafe { CmdWriter::from_cmd_buf(&mut buf) }.unwrap();
        writer
            .write(KalpaCmd::Trigger {
                target: EntityTarget::Root,
                event: ev_handle,
                bytes: &[],
            })
            .unwrap();
        drop(writer);
        worker.sync_cmd_cursor(&buf);
    }

    unsafe extern "C" fn obs_1(sys_ctx: *mut SysCtx, _: EntityBits, _: *const u8, _: usize) {
        ORDER.lock().push("O1");
        let child = HandleId(HANDLES.lock()[2]);
        // SAFETY: `sys_ctx` is valid for this observer invocation.
        unsafe { emit_trigger(sys_ctx, child) };
    }
    unsafe extern "C" fn obs_2(sys_ctx: *mut SysCtx, _: EntityBits, _: *const u8, _: usize) {
        ORDER.lock().push("O2");
        let child = HandleId(HANDLES.lock()[3]);
        // SAFETY: `sys_ctx` is valid for this observer invocation.
        unsafe { emit_trigger(sys_ctx, child) };
    }
    unsafe extern "C" fn obs_1_child(sys_ctx: *mut SysCtx, _: EntityBits, _: *const u8, _: usize) {
        ORDER.lock().push("O1_child");
        let grand = HandleId(HANDLES.lock()[4]);
        // SAFETY: `sys_ctx` is valid for this observer invocation.
        unsafe { emit_trigger(sys_ctx, grand) };
    }
    unsafe extern "C" fn obs_2_child(_: *mut SysCtx, _: EntityBits, _: *const u8, _: usize) {
        ORDER.lock().push("O2_child");
    }
    unsafe extern "C" fn obs_grandchild(_: *mut SysCtx, _: EntityBits, _: *const u8, _: usize) {
        ORDER.lock().push("O_grandchild");
    }

    let obs_defs = [
        (hs[0], "obs1", obs_1 as kalpa_abi::ObserverEntryFn),
        (hs[1], "obs2", obs_2 as kalpa_abi::ObserverEntryFn),
        (hs[2], "obs1_c", obs_1_child as kalpa_abi::ObserverEntryFn),
        (hs[3], "obs2_c", obs_2_child as kalpa_abi::ObserverEntryFn),
        (hs[4], "obs_g", obs_grandchild as kalpa_abi::ObserverEntryFn),
    ];
    for (ev_h, name, fn_ptr) in obs_defs {
        world
            .resource_mut::<KalpaRuntimeState>()
            .push_test_observer(CompiledObserver {
                mod_id: ModId(77),
                module_observer_idx: None,
                mod_name: Arc::from("bfs_mod"),
                name: Arc::from(name),
                event_handle: ev_h,
                target_entity: EntityBits::INVALID,
                entry_fn: fn_ptr,
                queries: Arc::from([]),
                resources: Arc::from([]),
                flags: 0,
                active: true,
                faulted: Arc::new(AtomicBool::new(false)),
            });
    }

    replay_cmds(world, 256, |w| {
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Root,
            event: hs[0],
            bytes: &[],
        })
        .unwrap();
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Root,
            event: hs[1],
            bytes: &[],
        })
        .unwrap();
    });

    assert_eq!(
        *ORDER.lock(),
        vec!["O1", "O2", "O1_child", "O2_child", "O_grandchild"]
    );
}

#[test]
fn opaque_resource_filtered_access_and_slot4_res_ptr() {
    use crate::types::{KalpaAppExt, KalpaInspectorExt};
    use bevy::ecs::system::{System, SystemAccess};

    #[derive(bevy::prelude::Resource)]
    struct OpaqueSpatialWorld {
        label: String,
        counter: u32,
    }

    unsafe extern "C" fn noop_sys(_: *mut SysCtx) {}

    let mut app = test_app();
    app.insert_resource(OpaqueSpatialWorld {
        label: "bvh".to_owned(),
        counter: 10,
    });
    app.register_kalpa_opaque_resource::<OpaqueSpatialWorld>(
        "SpatialWorld",
        "kalpa_avian3d::SpatialWorld",
        Some("kalpa_avian3d::KalpaAvianPlugin"),
    );

    let res_h = app
        .world()
        .resource::<KalpaHostRegistry>()
        .lookup_by_name(HandleKind::Resource, "SpatialWorld")
        .unwrap();
    let entry = app
        .world()
        .resource::<KalpaHostRegistry>()
        .get(res_h)
        .unwrap();
    assert_ne!(entry.comp_flags & kalpa_abi::COMP_FLAG_OPAQUE_RES, 0);
    assert!(entry.default_bytes.is_empty());
    let mut pod_buf = Vec::new();
    assert!(!app.world().read_pod_resource_into(res_h, &mut pod_buf));
    assert_eq!(
        app.world_mut().write_pod_resource(res_h, &[]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );

    // Stage two readers and one writer using Slot 0 -> verify FilteredAccessSet compatibility/conflict.
    let res_read_desc = [ResourceAccessDesc {
        handle: res_h,
        flags: COL_FLAG_READ,
    }];
    let res_write_desc = [ResourceAccessDesc {
        handle: res_h,
        flags: COL_FLAG_WRITE,
    }];
    let sys_descs = [
        SystemDesc {
            name: StrView::from_static("reader_a"),
            schedule_name: StrView::from_static("Update"),
            set_name: StrView::EMPTY,
            before_set: StrView::EMPTY,
            after_set: StrView::EMPTY,
            entry_fn: Some(noop_sys),
            queries: ptr::null(),
            resources: res_read_desc.as_ptr(),
            schedule_state_handle: HandleId::INVALID,
            schedule_state_variant: 0,
            when_state_handle: HandleId::INVALID,
            when_state_variant: 0,
            query_count: 0,
            res_count: 1,
            flags: kalpa_abi::SYS_FLAG_PARALLEL,
        },
        SystemDesc {
            name: StrView::from_static("reader_b"),
            schedule_name: StrView::from_static("Update"),
            set_name: StrView::EMPTY,
            before_set: StrView::EMPTY,
            after_set: StrView::EMPTY,
            entry_fn: Some(noop_sys),
            queries: ptr::null(),
            resources: res_read_desc.as_ptr(),
            schedule_state_handle: HandleId::INVALID,
            schedule_state_variant: 0,
            when_state_handle: HandleId::INVALID,
            when_state_variant: 0,
            query_count: 0,
            res_count: 1,
            flags: kalpa_abi::SYS_FLAG_PARALLEL,
        },
        SystemDesc {
            name: StrView::from_static("writer"),
            schedule_name: StrView::from_static("Update"),
            set_name: StrView::EMPTY,
            before_set: StrView::EMPTY,
            after_set: StrView::EMPTY,
            entry_fn: Some(noop_sys),
            queries: ptr::null(),
            resources: res_write_desc.as_ptr(),
            schedule_state_handle: HandleId::INVALID,
            schedule_state_variant: 0,
            when_state_handle: HandleId::INVALID,
            when_state_variant: 0,
            query_count: 0,
            res_count: 1,
            flags: 0,
        },
    ];
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("opaque_sched_mod"),
        components: ptr::null(),
        component_count: 0,
        state_count: 0,
        states: ptr::null(),
        systems: sys_descs.as_ptr(),
        system_count: 3,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };

    let faulted = Arc::new(AtomicBool::new(false));
    let mod_ctx = Box::new(ModCtxData {
        heap: ModHeap::new(4096),
    });
    let host_ctx = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted),
        registry_during_init: AtomicPtr::new(ptr::null_mut()),
    });
    let mut load_ctx = LoadCtxData {
        world: app.world_mut(),
        registry_during_init: &host_ctx.registry_during_init,
        staged: None,
        last_error: None,
    };
    // SAFETY: `load_ctx` and `&md` are valid for Slot 0.
    let rc =
        unsafe { (HOST_API.register_module.unwrap())(ptr::from_mut(&mut load_ctx).cast(), &md) };
    assert_eq!(rc, KalpaResult::OK);
    let staged = load_ctx.staged.unwrap();

    // Check compatibility via KalpaDynamicSystem::initialize directly.
    let mut dyn_systems: Vec<super::lifecycle_ffi::KalpaDynamicSystem> = staged
        .systems
        .iter()
        .map(|s| super::lifecycle_ffi::KalpaDynamicSystem::new_for_test("opaque_sched_mod", s))
        .collect();
    let acc_r1 = dyn_systems[0].initialize(app.world_mut());
    let acc_r2 = dyn_systems[1].initialize(app.world_mut());
    let acc_w = dyn_systems[2].initialize(app.world_mut());
    let (SystemAccess::Shared(s_r1), SystemAccess::Shared(s_r2), SystemAccess::Shared(s_w)) =
        (acc_r1, acc_r2, acc_w)
    else {
        panic!("expected Shared SystemAccess");
    };
    assert!(s_r1.is_compatible(&s_r2));
    assert!(!s_r1.is_compatible(&s_w));
    assert!(!s_w.is_compatible(&s_r1));
    drop(mod_ctx);
    drop(host_ctx);

    // Verify Slot 4 res_ptr read and mut tick bumping.
    let comp_id = app
        .world()
        .resource::<KalpaHostRegistry>()
        .get(res_h)
        .unwrap()
        .comp_id
        .unwrap();
    let expected_ptr = ptr::from_ref(app.world().resource::<OpaqueSpatialWorld>()).cast::<u8>();
    let res_acc_rw = [CompiledResAccess {
        handle: res_h,
        comp_id: Some(comp_id),
        is_state: false,
        state_slot_ptr: None,
        writable: true,
    }];
    app.world_mut().increment_change_tick();
    let tick_before = app
        .world()
        .get_resource_change_ticks::<OpaqueSpatialWorld>()
        .unwrap()
        .changed;
    with_test_sys_ctx(
        app.world_mut(),
        "opaque",
        "slot4",
        None,
        &[],
        &res_acc_rw,
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` is valid for Slot 4.
            let ro_ptr = unsafe { (HOST_API.res_ptr.unwrap())(sys_ctx, 0, 0) };
            assert_eq!(ro_ptr.cast_const(), expected_ptr);
        },
    );
    let tick_after_ro = app
        .world()
        .get_resource_change_ticks::<OpaqueSpatialWorld>()
        .unwrap()
        .changed;
    assert_eq!(tick_after_ro, tick_before);

    app.world_mut().increment_change_tick();
    with_test_sys_ctx(
        app.world_mut(),
        "opaque",
        "slot4",
        None,
        &[],
        &res_acc_rw,
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` is valid for Slot 4 mutable access.
            let rw_ptr = unsafe { (HOST_API.res_ptr.unwrap())(sys_ctx, 0, 1) };
            assert_eq!(rw_ptr.cast_const(), expected_ptr);
            // SAFETY: `rw_ptr` points to live `OpaqueSpatialWorld`.
            #[allow(clippy::cast_ptr_alignment)]
            unsafe {
                (*rw_ptr.cast::<OpaqueSpatialWorld>()).counter += 5
            };
        },
    );
    let tick_after_rw = app
        .world()
        .get_resource_change_ticks::<OpaqueSpatialWorld>()
        .unwrap()
        .changed;
    assert_ne!(tick_after_rw, tick_before);
    assert_eq!(app.world().resource::<OpaqueSpatialWorld>().counter, 15);
    assert_eq!(app.world().resource::<OpaqueSpatialWorld>().label, "bvh");
}

#[test]
fn relation_target_query_children_and_custom_relation_with_filters_and_ticks() {
    use kalpa_abi::{
        COMP_FLAG_RELATION, QUERY_KIND_RELATION_TARGET, RelationTargetQueryEnv, TERM_FILTER_WITHOUT,
    };

    let mut app = test_app();
    let world = app.world_mut();

    let descs = [
        comp_desc("Hp", 101, 4, 4, 0),
        comp_desc("Ignored", 102, 0, 1, 0),
        comp_desc("Targeting", 103, 8, 8, COMP_FLAG_RELATION),
    ];
    let hs = world.resource_scope(|w, mut reg: bevy::prelude::Mut<KalpaHostRegistry>| {
        reg.commit_components(w, &descs).unwrap()
    });
    let hp_h = hs[0];
    let ign_h = hs[1];
    let rel_h = hs[2];
    let (child_of_h, hp_cid, ign_cid, rel_cid) = {
        let reg = world.resource::<KalpaHostRegistry>();
        (
            reg.child_of_handle,
            reg.get(hp_h).unwrap().comp_id.unwrap(),
            reg.get(ign_h).unwrap().comp_id.unwrap(),
            reg.get(rel_h).unwrap().comp_id.unwrap(),
        )
    };
    let child_of_cid = world
        .components()
        .get_valid_id(core::any::TypeId::of::<bevy::prelude::ChildOf>())
        .unwrap();

    // 1. Test `ChildOf` (`Children`) target query with `Hp` write + `Without<Ignored>`.
    let parent = world.spawn_empty().id();
    let c1 = world.spawn_empty().id();
    let c2 = world.spawn_empty().id();
    let c3 = world.spawn_empty().id();
    replay_cmds(world, 1024, |w| {
        for (child, hp, with_ignored) in [
            (c1, 10.0_f32, false),
            (c2, 20.0_f32, true),
            (c3, 30.0_f32, false),
        ] {
            w.write(KalpaCmd::AddRelation {
                source: EntityTarget::Existing(EntityBits(child.to_bits())),
                target: EntityTarget::Existing(EntityBits(parent.to_bits())),
                rel: child_of_h,
            })
            .unwrap();
            let comp_hp = kalpa_abi::CmdComp {
                comp: hp_h,
                align: 4,
                bytes: &hp.to_le_bytes(),
            };
            if with_ignored {
                w.write(KalpaCmd::Insert {
                    target: EntityTarget::Existing(EntityBits(child.to_bits())),
                    comps: &[
                        comp_hp,
                        kalpa_abi::CmdComp {
                            comp: ign_h,
                            align: 1,
                            bytes: &[],
                        },
                    ],
                })
                .unwrap();
            } else {
                w.write(KalpaCmd::Insert {
                    target: EntityTarget::Existing(EntityBits(child.to_bits())),
                    comps: &[comp_hp],
                })
                .unwrap();
            }
        }
    });

    let child_queries = [CompiledQuery {
        kind: QUERY_KIND_RELATION_TARGET,
        schema_hash: 0,
        terms: vec![
            CompiledQueryTerm {
                handle: child_of_h,
                comp_id: Some(child_of_cid),
                stride: 8,
                is_sparse: false,
                flags: 0,
            },
            CompiledQueryTerm {
                handle: hp_h,
                comp_id: Some(hp_cid),
                stride: 4,
                is_sparse: false,
                flags: COL_FLAG_READ | COL_FLAG_WRITE,
            },
            CompiledQueryTerm {
                handle: ign_h,
                comp_id: Some(ign_cid),
                stride: 0,
                is_sparse: false,
                flags: TERM_FILTER_WITHOUT,
            },
        ],
        data_term_indices: vec![1],
    }];

    struct HitLog {
        entities: Vec<u64>,
    }
    #[allow(clippy::cast_ptr_alignment)]
    unsafe extern "C" fn bump_rel_children(chunk: *const ChunkView, ud: *mut c_void) -> u64 {
        // SAFETY: Host initialized `ChunkView` and `ud` points to `HitLog`.
        let (c, log) = unsafe { (&*chunk, &mut *ud.cast::<HitLog>()) };
        assert_ne!(c.flags & QUERY_KIND_RELATION_TARGET, 0);
        // SAFETY: `c.cols` has 1 column.
        let col = unsafe { &*c.cols };
        assert_ne!(col.flags & COL_FLAG_SPARSE, 0);
        let gather = col.ptr.cast::<*mut u8>().cast_const();
        for row in 0..c.len {
            // SAFETY: `c.entities` and `gather` have `c.len` entries.
            let eb = unsafe { *c.entities.add(row) };
            log.entities.push(eb.0);
            // SAFETY: `gather[row]` points to `f32` `Hp`.
            let hp_ptr = unsafe { *gather.add(row) }.cast::<f32>();
            // SAFETY: Mutable write access declared for `Hp`.
            unsafe { *hp_ptr += 5.0 };
            if !col.changed_ticks.is_null() && row == 0 {
                // SAFETY: `changed_ticks` has `c.len` entries.
                unsafe { *col.changed_ticks.add(row) = c.this_run_tick };
            }
        }
        1u64 << 0
    }

    world.increment_change_tick();
    let tick_before = world.change_tick();
    let mut hit_log = HitLog {
        entities: Vec::new(),
    };
    let mut env = RelationTargetQueryEnv {
        target_entity: EntityBits(parent.to_bits()),
        inner_user_data: ptr::from_mut(&mut hit_log).cast::<c_void>(),
        #[cfg(target_pointer_width = "32")]
        _wasm_pad: 0,
    };
    with_test_sys_ctx(
        world,
        "rel_test",
        "child_q",
        None,
        &child_queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` and `&mut env` are valid for `for_each_chunk`.
            let rc = unsafe {
                (HOST_API.for_each_chunk.unwrap())(
                    sys_ctx,
                    0,
                    FOR_EACH_SEQ,
                    bump_rel_children,
                    ptr::from_mut(&mut env).cast::<c_void>(),
                )
            };
            assert_eq!(rc, KalpaResult::OK);
        },
    );
    assert_eq!(hit_log.entities, vec![c1.to_bits(), c3.to_bits()]);
    let c1_ticks = world
        .get_entity(c1)
        .unwrap()
        .get_change_ticks_by_id(hp_cid)
        .unwrap();
    let c3_ticks = world
        .get_entity(c3)
        .unwrap()
        .get_change_ticks_by_id(hp_cid)
        .unwrap();
    assert_eq!(c1_ticks.changed, tick_before);
    assert_ne!(c3_ticks.changed, tick_before);

    // 2. Test custom `Relation` (`Targeting`) + `Despawn` cleanup of reverse index.
    let tgt = world.spawn_empty().id();
    let s1 = world.spawn_empty().id();
    let s2 = world.spawn_empty().id();
    replay_cmds(world, 1024, |w| {
        for (src, hp) in [(s1, 1.0_f32), (s2, 2.0_f32)] {
            w.write(KalpaCmd::AddRelation {
                source: EntityTarget::Existing(EntityBits(src.to_bits())),
                target: EntityTarget::Existing(EntityBits(tgt.to_bits())),
                rel: rel_h,
            })
            .unwrap();
            w.write(KalpaCmd::Insert {
                target: EntityTarget::Existing(EntityBits(src.to_bits())),
                comps: &[kalpa_abi::CmdComp {
                    comp: hp_h,
                    align: 4,
                    bytes: &hp.to_le_bytes(),
                }],
            })
            .unwrap();
        }
        w.write(KalpaCmd::Despawn {
            target: EntityTarget::Existing(EntityBits(s1.to_bits())),
        })
        .unwrap();
    });
    assert_eq!(
        world
            .resource::<RelationEdges>()
            .sources_for_target(rel_h, EntityBits(tgt.to_bits())),
        &[EntityBits(s2.to_bits())]
    );

    let rel_queries = [CompiledQuery {
        kind: QUERY_KIND_RELATION_TARGET,
        schema_hash: 0,
        terms: vec![
            CompiledQueryTerm {
                handle: rel_h,
                comp_id: Some(rel_cid),
                stride: 8,
                is_sparse: false,
                flags: 0,
            },
            CompiledQueryTerm {
                handle: hp_h,
                comp_id: Some(hp_cid),
                stride: 4,
                is_sparse: false,
                flags: COL_FLAG_READ | COL_FLAG_WRITE,
            },
        ],
        data_term_indices: vec![1],
    }];
    hit_log.entities.clear();
    let mut env2 = RelationTargetQueryEnv {
        target_entity: EntityBits(tgt.to_bits()),
        inner_user_data: ptr::from_mut(&mut hit_log).cast::<c_void>(),
        #[cfg(target_pointer_width = "32")]
        _wasm_pad: 0,
    };
    with_test_sys_ctx(
        world,
        "rel_test",
        "custom_rel_q",
        None,
        &rel_queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` and `&mut env2` are valid for `for_each_chunk`.
            let rc = unsafe {
                (HOST_API.for_each_chunk.unwrap())(
                    sys_ctx,
                    0,
                    FOR_EACH_SEQ,
                    bump_rel_children,
                    ptr::from_mut(&mut env2).cast::<c_void>(),
                )
            };
            assert_eq!(rc, KalpaResult::OK);
        },
    );
    assert_eq!(hit_log.entities, vec![s2.to_bits()]);
}

#[test]
fn safe_registration_builders_trigger_entity_event_and_manifest() {
    use crate::types::{KalpaAppExt, KalpaLeafParam, KalpaSchemaFieldInput, KalpaWorldExt};
    use bevy::prelude::{Component, Resource, SystemSet};

    #[derive(Component, Copy, Clone, Default)]
    #[repr(C)]
    struct CustomBody {
        mass: f32,
    }
    #[derive(Component)]
    struct CustomReadOnly {
        _v: u32,
    }
    #[derive(Component, Copy, Clone, Default)]
    #[component(storage = "SparseSet")]
    #[repr(C)]
    struct CustomSparse {
        flag: u8,
    }
    #[derive(Resource, Copy, Clone, Default)]
    #[repr(C)]
    struct CustomRes {
        gravity: f32,
    }
    #[derive(Resource)]
    struct CustomOpaque {
        _inner: String,
    }
    #[derive(Copy, Clone, Default)]
    #[repr(C)]
    struct HitEv {
        impulse: f32,
    }
    #[derive(Copy, Clone, Default)]
    #[repr(C)]
    struct CustomMsg {
        code: u32,
    }
    #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct CustomSet;

    extern "C" fn leaf_double(x: f32) -> f32 {
        x * 2.0
    }

    let mut app = App::new();
    app.add_plugins(crate::KalpaPlugin::default());
    app.register_kalpa_external_set("Update", "custom::CustomSet", CustomSet)
        .register_kalpa_pod_component::<CustomBody>(
            "CustomBody",
            &[KalpaSchemaFieldInput {
                name: "mass",
                type_name: "f32",
                type_tag: FIELD_TYPE_F32,
                offset: 0,
                size: 4,
                align: 4,
                readonly: false,
            }],
            "my_mod::CustomBody",
            None,
        )
        .register_kalpa_readonly_component::<CustomReadOnly>(
            "CustomReadOnly",
            &[],
            "my_mod::CustomReadOnly",
            None,
        )
        .register_kalpa_sparse_component::<CustomSparse>(
            "CustomSparse",
            &[],
            "my_mod::CustomSparse",
            None,
        )
        .register_kalpa_pod_resource::<CustomRes>(
            "CustomRes",
            &[KalpaSchemaFieldInput {
                name: "gravity",
                type_name: "f32",
                type_tag: FIELD_TYPE_F32,
                offset: 0,
                size: 4,
                align: 4,
                readonly: false,
            }],
            "my_mod::CustomRes",
            None,
        )
        .register_kalpa_opaque_resource::<CustomOpaque>(
            "CustomOpaque",
            "my_mod::CustomOpaque",
            Some("my_mod::MyPlugin"),
        )
        .register_kalpa_entity_event::<HitEv>(
            "HitEv",
            &[KalpaSchemaFieldInput {
                name: "impulse",
                type_name: "f32",
                type_tag: FIELD_TYPE_F32,
                offset: 0,
                size: 4,
                align: 4,
                readonly: false,
            }],
            "my_mod::HitEv",
            None,
        )
        .register_kalpa_message::<CustomMsg>(
            "CustomMsg",
            &[KalpaSchemaFieldInput {
                name: "code",
                type_name: "u32",
                type_tag: FIELD_TYPE_U32,
                offset: 0,
                size: 4,
                align: 4,
                readonly: false,
            }],
            "my_mod::CustomMsg",
            None,
        )
        .register_kalpa_leaf_fn(
            "math::leaf_double",
            "host_leaf_double",
            leaf_double as *const u8,
            &[KalpaLeafParam {
                type_name: "f32",
                mode: 0,
            }],
            "f32",
            Some("my_mod::leaf_double"),
        );

    // Trigger entity event and verify observer fires + replays emitted CmdBuf.
    static GOT_IMPULSE: AtomicUsize = AtomicUsize::new(0);
    static MSG_HANDLE_RAW: AtomicUsize = AtomicUsize::new(0);
    GOT_IMPULSE.store(0, Ordering::SeqCst);

    let ev_h = app
        .world()
        .resource::<KalpaHostRegistry>()
        .lookup_by_name(HandleKind::Event, "HitEv")
        .unwrap();
    let msg_h = app
        .world()
        .resource::<KalpaHostRegistry>()
        .lookup_by_name(HandleKind::Message, "CustomMsg")
        .unwrap();
    MSG_HANDLE_RAW.store(msg_h.0 as usize, Ordering::SeqCst);

    unsafe extern "C" fn on_hit_ev(
        sys_ctx: *mut SysCtx,
        _target: EntityBits,
        ev_ptr: *const u8,
        ev_len: usize,
    ) {
        assert_eq!(ev_len, size_of::<HitEv>());
        // SAFETY: `ev_ptr` points to a valid `HitEv`.
        let ev = unsafe { ptr::read_unaligned(ev_ptr.cast::<HitEv>()) };
        GOT_IMPULSE.store(ev.impulse as usize, Ordering::SeqCst);

        // Emit a SendMsg command to verify replay via `trigger_kalpa_entity_event`.
        // SAFETY: `sys_ctx` is a valid host `WorkerSysCtx`.
        let worker = unsafe { &mut *sys_ctx.cast::<WorkerSysCtx<'_, '_>>() };
        let mut buf = CmdBuf {
            ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
            cursor: 0,
            cap: 0,
        };
        // SAFETY: Slot 6 grows `buf`.
        let grow_res = unsafe { (HOST_API.cmd_flush_or_grow.unwrap())(sys_ctx, &mut buf, 128) };
        assert_eq!(grow_res, KalpaResult::OK);
        // SAFETY: `buf` has >= 128 bytes capacity.
        let mut writer = unsafe { CmdWriter::from_cmd_buf(&mut buf) }.unwrap();
        writer
            .write(KalpaCmd::SendMsg {
                msg: HandleId(MSG_HANDLE_RAW.load(Ordering::SeqCst) as u32),
                bytes: &99u32.to_le_bytes(),
            })
            .unwrap();
        drop(writer);
        worker.sync_cmd_cursor(&buf);
    }

    let target = app.world_mut().spawn_empty().id();
    app.world_mut()
        .resource_mut::<KalpaRuntimeState>()
        .push_test_observer(CompiledObserver {
            mod_id: ModId(88),
            module_observer_idx: Some(0),
            mod_name: Arc::from("ev_mod"),
            name: Arc::from("on_hit"),
            event_handle: ev_h,
            target_entity: EntityBits(target.to_bits()),
            entry_fn: on_hit_ev,
            queries: Arc::from([]),
            resources: Arc::from([]),
            flags: 0,
            active: true,
            faulted: Arc::new(AtomicBool::new(false)),
        });

    app.world_mut()
        .trigger_kalpa_entity_event("HitEv", target, &HitEv { impulse: 42.0 });
    assert_eq!(GOT_IMPULSE.load(Ordering::SeqCst), 42);
    let mut msgs = app.world_mut().resource_mut::<DynamicMessageQueues>();
    let q_ch = msgs.channel_mut(msg_h).unwrap().unread_slices(0);
    assert_eq!(q_ch.1, &99u32.to_le_bytes());

    app.world_mut()
        .resource_mut::<KalpaHostRegistry>()
        .push_disabled_symbol(
            "SpriteParams",
            super::registry::ManifestHostItemKind::Component,
            "kalpa/bevy_sprite",
        );

    // Write manifest JSON and verify valid structure.
    let manifest_path = std::env::temp_dir().join(format!(
        "kalpa_runtime_manifest_{}.json",
        std::process::id()
    ));
    app.world().write_schema_manifest(&manifest_path).unwrap();
    let raw_json = std::fs::read_to_string(&manifest_path).unwrap();
    assert!(raw_json.contains("CustomBody"));
    assert!(raw_json.contains("CustomOpaque"));
    assert!(raw_json.contains("HitEv"));
    assert!(raw_json.contains("CustomMsg"));
    assert!(raw_json.contains("custom::CustomSet"));
    assert!(raw_json.contains("host_leaf_double"));
    assert!(raw_json.contains("host_ease_cubic_in_out"));
    assert!(raw_json.contains("gamepad_left_stick"));
    assert!(raw_json.contains("SpriteParams"));

    #[cfg(feature = "kratu-jit")]
    {
        let loaded = kratu::HostSchema::load_manifest(&manifest_path).unwrap();
        let built = crate::build_host_schema(app.world());
        assert_eq!(loaded, built);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let syms = crate::host_api_syms_for_world(app.world());
            assert!(syms.iter().any(|(name, _)| *name == "host_leaf_double"));
            assert!(
                syms.iter()
                    .any(|(name, _)| *name == "host_ease_cubic_in_out")
            );
            assert!(
                syms.iter()
                    .any(|(name, _)| *name == "host_frame_time_wrapped_secs")
            );
        }
    }
    let _ = std::fs::remove_file(&manifest_path);
}

// ============================================================================
// Targeted Regression Tests for Runtime Audit Fixes (Bugs #4, #7–#15 & Step 1)
// ============================================================================

/// Helper registering a `ModuleDesc` carrying both `ComponentDesc`s and `SystemDesc`s via Slot 0.
fn register_test_module_with_systems(
    world: &mut World,
    name: &str,
    comps: &[ComponentDesc],
    systems: &[SystemDesc],
) -> KalpaResult {
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView {
            ptr: name.as_ptr(),
            len: name.len(),
        },
        components: if comps.is_empty() {
            ptr::null()
        } else {
            comps.as_ptr()
        },
        component_count: comps.len() as u32,
        states: ptr::null(),
        state_count: 0,
        systems: if systems.is_empty() {
            ptr::null()
        } else {
            systems.as_ptr()
        },
        system_count: systems.len() as u32,
        observers: ptr::null(),
        observer_count: 0,
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    let reg_during_init = AtomicPtr::new(
        world
            .get_resource::<KalpaHostRegistry>()
            .map_or(ptr::null_mut(), |r| ptr::from_ref(r).cast_mut()),
    );
    let mut load_ctx = LoadCtxData {
        world,
        registry_during_init: &reg_during_init,
        staged: None,
        last_error: None,
    };
    // SAFETY: `load_ctx` and `&md` are valid stack structs for Slot 0.
    unsafe { (HOST_API.register_module.unwrap())(ptr::from_mut(&mut load_ctx).cast(), &md) }
}

/// Bug #4 regression: `COL_FLAG_OPTIONAL` (`Option<&B>`) MUST NOT call `and_with(B)` in
/// `KalpaDynamicSystem::initialize`, so `(&mut A, Option<&B>)` conflicts with `(&mut A, Without<B>)`;
/// and `TERM_FILTER_WITH | TERM_FILTER_CHANGED` MUST declare read access on `B` so it conflicts
/// with `&mut B`.
#[test]
fn optional_col_filtered_access_conflicts_with_without_and_with_changed_reads() {
    use bevy::ecs::system::{System, SystemAccess};
    use bevy::prelude::Component;
    use kalpa_abi::{
        COL_FLAG_OPTIONAL, TERM_FILTER_CHANGED, TERM_FILTER_WITH, TERM_FILTER_WITHOUT,
    };

    #[derive(Component)]
    struct CompA;
    #[derive(Component)]
    struct CompB;

    unsafe extern "C" fn noop_sys(_sys_ctx: *mut SysCtx) {}

    let mut app = test_app();
    let cid_a = app.world_mut().register_component::<CompA>();
    let cid_b = app.world_mut().register_component::<CompB>();

    let sys_opt = StagedSystem {
        name: "sys_opt".to_owned(),
        schedule_name: "Update".to_owned(),
        set_name: String::new(),
        before_set: String::new(),
        after_set: String::new(),
        entry_fn: noop_sys,
        queries: vec![CompiledQuery {
            kind: QUERY_KIND_ECS,
            schema_hash: 0,
            terms: vec![
                CompiledQueryTerm {
                    handle: HandleId(1),
                    comp_id: Some(cid_a),
                    stride: 0,
                    is_sparse: false,
                    flags: COL_FLAG_READ | COL_FLAG_WRITE,
                },
                CompiledQueryTerm {
                    handle: HandleId(2),
                    comp_id: Some(cid_b),
                    stride: 0,
                    is_sparse: false,
                    flags: COL_FLAG_READ | COL_FLAG_OPTIONAL,
                },
            ],
            data_term_indices: vec![0, 1],
        }],
        resources: Vec::new(),
        schedule_state_handle: HandleId::INVALID,
        schedule_state_variant: 0,
        when_state_handle: HandleId::INVALID,
        when_state_variant: 0,
        flags: 0,
    };
    let sys_without = StagedSystem {
        name: "sys_without".to_owned(),
        queries: vec![CompiledQuery {
            kind: QUERY_KIND_ECS,
            schema_hash: 0,
            terms: vec![
                CompiledQueryTerm {
                    handle: HandleId(1),
                    comp_id: Some(cid_a),
                    stride: 0,
                    is_sparse: false,
                    flags: COL_FLAG_READ | COL_FLAG_WRITE,
                },
                CompiledQueryTerm {
                    handle: HandleId(2),
                    comp_id: Some(cid_b),
                    stride: 0,
                    is_sparse: false,
                    flags: TERM_FILTER_WITHOUT,
                },
            ],
            data_term_indices: vec![0],
        }],
        ..sys_opt.clone()
    };
    let sys_with_changed = StagedSystem {
        name: "sys_with_changed".to_owned(),
        queries: vec![CompiledQuery {
            kind: QUERY_KIND_ECS,
            schema_hash: 0,
            terms: vec![
                CompiledQueryTerm {
                    handle: HandleId(1),
                    comp_id: Some(cid_a),
                    stride: 0,
                    is_sparse: false,
                    flags: COL_FLAG_READ,
                },
                CompiledQueryTerm {
                    handle: HandleId(2),
                    comp_id: Some(cid_b),
                    stride: 0,
                    is_sparse: false,
                    flags: TERM_FILTER_WITH | TERM_FILTER_CHANGED,
                },
            ],
            data_term_indices: vec![0],
        }],
        ..sys_opt.clone()
    };
    let sys_write_b = StagedSystem {
        name: "sys_write_b".to_owned(),
        queries: vec![CompiledQuery {
            kind: QUERY_KIND_ECS,
            schema_hash: 0,
            terms: vec![CompiledQueryTerm {
                handle: HandleId(2),
                comp_id: Some(cid_b),
                stride: 0,
                is_sparse: false,
                flags: COL_FLAG_READ | COL_FLAG_WRITE,
            }],
            data_term_indices: vec![0],
        }],
        ..sys_opt.clone()
    };

    let mut d_opt = super::lifecycle_ffi::KalpaDynamicSystem::new_for_test("m", &sys_opt);
    let mut d_without = super::lifecycle_ffi::KalpaDynamicSystem::new_for_test("m", &sys_without);
    let mut d_wc = super::lifecycle_ffi::KalpaDynamicSystem::new_for_test("m", &sys_with_changed);
    let mut d_wb = super::lifecycle_ffi::KalpaDynamicSystem::new_for_test("m", &sys_write_b);

    let (
        SystemAccess::Shared(a_opt),
        SystemAccess::Shared(a_without),
        SystemAccess::Shared(a_wc),
        SystemAccess::Shared(a_wb),
    ) = (
        d_opt.initialize(app.world_mut()),
        d_without.initialize(app.world_mut()),
        d_wc.initialize(app.world_mut()),
        d_wb.initialize(app.world_mut()),
    )
    else {
        panic!("expected Shared SystemAccess");
    };

    assert!(
        !a_opt.is_compatible(&a_without),
        "(&mut A, Option<&B>) MUST conflict with (&mut A, Without<B>)"
    );
    assert!(
        !a_wc.is_compatible(&a_wb),
        "(&A, With<B> + Changed<B>) MUST conflict with (&mut B)"
    );
}

/// Bug #7 regression: `readonly` enforcement blocks `COL_FLAG_WRITE` in Slot 0 queries/resources,
/// blocks `Spawn`/`Insert`/`Remove` on readonly (including non-POD `Drop`) components, blocks
/// `write_pod_component`/`write_pod_resource`, and blocks `InsertRes`/`RemoveRes` on `FrameTime`
/// and `InputSnapshot`.
#[test]
fn readonly_enforcement_blocks_write_insert_remove_and_remove_res() {
    use crate::types::{FrameTime, InputSnapshot, KalpaAppExt, KalpaInspectorExt};
    use bevy::prelude::Component;
    use kalpa_abi::CmdComp;

    #[derive(Component)]
    #[allow(dead_code)]
    struct HostDropComp(String);

    unsafe extern "C" fn dummy_sys(_sys_ctx: *mut SysCtx) {}

    let mut app = App::new();
    app.add_plugins(crate::KalpaPlugin::default());
    app.register_kalpa_readonly_component::<HostDropComp>(
        "HostDropComp",
        &[],
        "test::HostDropComp",
        None,
    );

    let (drop_h, gt_h, child_of_h, ft_h, inp_h) = {
        let reg = app.world().resource::<KalpaHostRegistry>();
        (
            reg.resolve(HandleKind::Component, "HostDropComp", 0)
                .unwrap(),
            reg.resolve(HandleKind::Component, "GlobalTransform", 0)
                .unwrap(),
            reg.resolve(HandleKind::Component, "ChildOf", 0).unwrap(),
            reg.resolve(HandleKind::Resource, "FrameTime", 0).unwrap(),
            reg.resolve(HandleKind::Resource, "InputSnapshot", 0)
                .unwrap(),
        )
    };

    // 1. Slot 0 rejects `COL_FLAG_WRITE` on readonly components and readonly resources.
    for ro_comp in [drop_h, gt_h, child_of_h] {
        let term = QueryTermDesc {
            component: ro_comp,
            flags: COL_FLAG_READ | COL_FLAG_WRITE,
        };
        let q = QueryDesc {
            terms: &term,
            term_count: 1,
            flags: QUERY_KIND_ECS,
        };
        let sys = SystemDesc {
            name: StrView {
                ptr: "bad_ro_w".as_ptr(),
                len: 8,
            },
            schedule_name: StrView {
                ptr: "Update".as_ptr(),
                len: 6,
            },
            set_name: StrView::EMPTY,
            before_set: StrView::EMPTY,
            after_set: StrView::EMPTY,
            entry_fn: Some(dummy_sys),
            queries: &q,
            query_count: 1,
            resources: ptr::null(),
            res_count: 0,
            schedule_state_handle: HandleId::INVALID,
            schedule_state_variant: 0,
            when_state_handle: HandleId::INVALID,
            when_state_variant: 0,
            flags: 0,
        };
        let rc = register_test_module_with_systems(app.world_mut(), "ro_comp_test", &[], &[sys]);
        assert_eq!(rc, KalpaResult::ERR_INVALID_ARG);
    }

    for ro_res in [ft_h, inp_h] {
        let r = ResourceAccessDesc {
            handle: ro_res,
            flags: COL_FLAG_READ | COL_FLAG_WRITE,
        };
        let sys = SystemDesc {
            name: StrView {
                ptr: "bad_res_w".as_ptr(),
                len: 9,
            },
            schedule_name: StrView {
                ptr: "Update".as_ptr(),
                len: 6,
            },
            set_name: StrView::EMPTY,
            before_set: StrView::EMPTY,
            after_set: StrView::EMPTY,
            entry_fn: Some(dummy_sys),
            queries: ptr::null(),
            query_count: 0,
            resources: &r,
            res_count: 1,
            schedule_state_handle: HandleId::INVALID,
            schedule_state_variant: 0,
            when_state_handle: HandleId::INVALID,
            when_state_variant: 0,
            flags: 0,
        };
        let rc = register_test_module_with_systems(app.world_mut(), "ro_res_test", &[], &[sys]);
        assert_eq!(rc, KalpaResult::ERR_INVALID_ARG);
    }

    // 2. Inspector write_pod_component / write_pod_resource reject readonly entries.
    let e = app.world_mut().spawn(HostDropComp("safe".to_owned())).id();
    let fake_bytes = vec![0u8; size_of::<HostDropComp>()];
    assert_eq!(
        app.world_mut().write_pod_component(e, drop_h, &fake_bytes),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut().write_pod_component(
            e,
            child_of_h,
            &[0u8; size_of::<bevy::prelude::ChildOf>()]
        ),
        Err(KalpaResult::ERR_INVALID_ARG)
    );
    assert_eq!(
        app.world_mut()
            .write_pod_resource(ft_h, &[0u8; size_of::<FrameTime>()]),
        Err(KalpaResult::ERR_INVALID_ARG)
    );

    // 3. CmdBuf Spawn/Insert/Remove on HostDropComp and InsertRes/RemoveRes on FrameTime/InputSnapshot are rejected.
    replay_cmds(app.world_mut(), 1024, |w| {
        w.write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 0,
            comps: &[CmdComp {
                comp: drop_h,
                align: align_of::<HostDropComp>() as u32,
                bytes: &fake_bytes,
            }],
        })
        .unwrap();
        w.write(KalpaCmd::Insert {
            target: EntityTarget::Existing(EntityBits(e.to_bits())),
            comps: &[CmdComp {
                comp: drop_h,
                align: align_of::<HostDropComp>() as u32,
                bytes: &fake_bytes,
            }],
        })
        .unwrap();
        w.write(KalpaCmd::Remove {
            target: EntityTarget::Existing(EntityBits(e.to_bits())),
            comp: drop_h,
        })
        .unwrap();
        w.write(KalpaCmd::RemoveRes { res: ft_h }).unwrap();
        w.write(KalpaCmd::RemoveRes { res: inp_h }).unwrap();
        w.write(KalpaCmd::InsertRes {
            comp: CmdComp {
                comp: ft_h,
                align: 8,
                bytes: &[0xAAu8; size_of::<FrameTime>()],
            },
        })
        .unwrap();
    });

    // `HostDropComp` was NOT corrupted or removed, and `FrameTime`/`InputSnapshot` survive `app.update()`.
    assert_eq!(
        app.world().get::<HostDropComp>(e).map(|c| c.0.as_str()),
        Some("safe")
    );
    assert!(app.world().contains_resource::<FrameTime>());
    assert!(app.world().contains_resource::<InputSnapshot>());
    app.update();
}

/// Bug #8 regression: `FOR_EACH_PAR` parallel workers MUST return NULL for `Slot 4 res_ptr(..., 1)`
/// and `Slot 5 entity_get(..., 1)` while still permitting read-only `res_ptr(..., 0)`.
#[test]
fn for_each_par_rejects_mut_res_ptr_and_mut_entity_get() {
    use bevy::prelude::{Component, Resource};

    #[derive(Component, Copy, Clone)]
    #[repr(C)]
    struct ParItem(u32);
    #[derive(Component)]
    struct ParSplitTag;
    #[derive(Resource, Copy, Clone, Default)]
    #[repr(C)]
    struct ParCounter(u32);

    struct ParCheck {
        chunks: AtomicUsize,
        saw_null_mut_res: AtomicUsize,
        saw_nonnull_ro_res: AtomicUsize,
        saw_null_mut_ent: AtomicUsize,
    }

    unsafe extern "C" fn par_probe_cb(chunk: *const ChunkView, user_data: *mut c_void) -> u64 {
        // SAFETY: Host provides valid `ChunkView` and `&ParCheck` (`Sync`).
        unsafe {
            let c = &*chunk;
            let st = &*user_data.cast::<ParCheck>();
            st.chunks.fetch_add(1, Ordering::Relaxed);
            let res_mut = (HOST_API.res_ptr.unwrap())(c.sys_ctx, 0, 1);
            let res_ro = (HOST_API.res_ptr.unwrap())(c.sys_ctx, 0, 0);
            let e0 = *c.entities;
            let ent_mut = (HOST_API.entity_get.unwrap())(c.sys_ctx, 0, e0, 0, 1);
            if res_mut.is_null() {
                st.saw_null_mut_res.fetch_add(1, Ordering::Relaxed);
            }
            if !res_ro.is_null() {
                st.saw_nonnull_ro_res.fetch_add(1, Ordering::Relaxed);
            }
            if ent_mut.is_null() {
                st.saw_null_mut_ent.fetch_add(1, Ordering::Relaxed);
            }
        }
        0
    }

    bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
    let mut app = test_app();
    let world = app.world_mut();
    let item_cid = world.register_component::<ParItem>();
    let res_cid = world.init_resource::<ParCounter>();
    // Spawn 2 distinct tables totaling 80 rows (>= 64 threshold for `FOR_EACH_PAR`).
    for i in 0..40u32 {
        world.spawn(ParItem(i));
        world.spawn((ParItem(i + 100), ParSplitTag));
    }

    let queries = [CompiledQuery {
        kind: QUERY_KIND_ECS,
        schema_hash: 0,
        terms: vec![CompiledQueryTerm {
            handle: HandleId(1),
            comp_id: Some(item_cid),
            stride: 4,
            is_sparse: false,
            flags: COL_FLAG_READ | COL_FLAG_WRITE,
        }],
        data_term_indices: vec![0],
    }];
    let resources = [CompiledResAccess {
        handle: HandleId(2),
        comp_id: Some(res_cid),
        is_state: false,
        state_slot_ptr: None,
        writable: true,
    }];
    let check = ParCheck {
        chunks: AtomicUsize::new(0),
        saw_null_mut_res: AtomicUsize::new(0),
        saw_nonnull_ro_res: AtomicUsize::new(0),
        saw_null_mut_ent: AtomicUsize::new(0),
    };

    with_test_sys_ctx(
        world,
        "par_mod",
        "par_sys",
        None,
        &queries,
        &resources,
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` is a valid `WorkerSysCtx` and `&check` outlives the call.
            let rc = unsafe {
                (HOST_API.for_each_chunk.unwrap())(
                    sys_ctx,
                    0,
                    FOR_EACH_PAR,
                    par_probe_cb,
                    ptr::from_ref(&check).cast_mut().cast(),
                )
            };
            assert_eq!(rc, KalpaResult::OK);
        },
    );

    assert_eq!(check.chunks.load(Ordering::Relaxed), 2);
    assert_eq!(check.saw_null_mut_res.load(Ordering::Relaxed), 2);
    assert_eq!(check.saw_nonnull_ro_res.load(Ordering::Relaxed), 2);
    assert_eq!(check.saw_null_mut_ent.load(Ordering::Relaxed), 2);
}

/// Bug #9 regression: `replay_relation` validates handles and entity liveness before mutating
/// `RelationEdges`, skips `RelationEdges` for `ChildOf`, and removes the old edge when re-pointing.
#[test]
fn replay_relation_validates_liveness_skips_child_of_and_repoints_cleanly() {
    let mut app = test_app();
    let world = app.world_mut();
    let rel_descs = [comp_desc(
        "Targets",
        0x9911,
        8,
        8,
        kalpa_abi::COMP_FLAG_RELATION,
    )];
    assert_eq!(
        register_test_module(world, "rel_bug9", &rel_descs, &[]),
        KalpaResult::OK
    );
    let (rel_h, child_of_h) = {
        let reg = world.resource::<KalpaHostRegistry>();
        (
            reg.resolve(HandleKind::Relation, "Targets", 0).unwrap(),
            reg.child_of_handle,
        )
    };

    let src = world.spawn_empty().id();
    let dst1 = world.spawn_empty().id();
    let dst2 = world.spawn_empty().id();
    let dead = world.spawn_empty().id();
    world.despawn(dead);

    // 1. Invalid handle, dead src, dead dst, and ChildOf MUST NOT pollute RelationEdges.
    replay_cmds(world, 1024, |w| {
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Existing(EntityBits(src.to_bits())),
            target: EntityTarget::Existing(EntityBits(dst1.to_bits())),
            rel: HandleId(99999),
        })
        .unwrap();
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Existing(EntityBits(dead.to_bits())),
            target: EntityTarget::Existing(EntityBits(dst1.to_bits())),
            rel: rel_h,
        })
        .unwrap();
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Existing(EntityBits(src.to_bits())),
            target: EntityTarget::Existing(EntityBits(dead.to_bits())),
            rel: rel_h,
        })
        .unwrap();
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Existing(EntityBits(src.to_bits())),
            target: EntityTarget::Existing(EntityBits(dst1.to_bits())),
            rel: child_of_h,
        })
        .unwrap();
    });
    assert!(
        world
            .resource::<RelationEdges>()
            .sources_for_target(rel_h, EntityBits(dst1.to_bits()))
            .is_empty()
    );
    assert!(
        world
            .resource::<RelationEdges>()
            .sources_for_target(child_of_h, EntityBits(dst1.to_bits()))
            .is_empty()
    );
    assert_eq!(
        world.get::<bevy::prelude::ChildOf>(src).map(|c| c.parent()),
        Some(dst1)
    );

    // 2. Add (src -> dst1) then re-point (src -> dst2): old edge (src -> dst1) MUST be evicted.
    replay_cmds(world, 512, |w| {
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Existing(EntityBits(src.to_bits())),
            target: EntityTarget::Existing(EntityBits(dst1.to_bits())),
            rel: rel_h,
        })
        .unwrap();
        w.write(KalpaCmd::AddRelation {
            source: EntityTarget::Existing(EntityBits(src.to_bits())),
            target: EntityTarget::Existing(EntityBits(dst2.to_bits())),
            rel: rel_h,
        })
        .unwrap();
    });
    let edges = world.resource::<RelationEdges>();
    assert!(!edges.contains(src, rel_h, dst1));
    assert!(edges.contains(src, rel_h, dst2));
    assert!(
        edges
            .sources_for_target(rel_h, EntityBits(dst1.to_bits()))
            .is_empty()
    );
}

/// Bug #10 regression: `CmdOpcode::Observe` scopes indices per `mod_id` and clones per-entity
/// bindings without detaching earlier targets; despawn prunes entity observers and dead targets
/// never fire; `replay_trigger` validates `event_bytes.len() == registered_event.size`.
#[test]
fn observe_per_module_scoping_clone_despawn_prune_and_trigger_size_check() {
    static MOD_A_HITS: AtomicUsize = AtomicUsize::new(0);
    static MOD_B_HITS: AtomicUsize = AtomicUsize::new(0);
    MOD_A_HITS.store(0, Ordering::SeqCst);
    MOD_B_HITS.store(0, Ordering::SeqCst);

    unsafe extern "C" fn obs_a(_: *mut SysCtx, _: EntityBits, _: *const u8, _: usize) {
        MOD_A_HITS.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "C" fn obs_b(_: *mut SysCtx, _: EntityBits, ev_ptr: *const u8, ev_len: usize) {
        assert_eq!(ev_len, 4);
        // SAFETY: `replay_trigger` validated `ev_len == 4`.
        let val = unsafe { ptr::read_unaligned(ev_ptr.cast::<u32>()) };
        MOD_B_HITS.fetch_add(val as usize, Ordering::SeqCst);
    }

    let mut app = test_app();
    let world = app.world_mut();
    let ev_descs = [comp_desc(
        "PingEv",
        0xBEEF_0010,
        4,
        4,
        kalpa_abi::COMP_FLAG_ENTITY_EVENT,
    )];
    assert_eq!(
        register_test_module(world, "obs_ev_reg", &ev_descs, &[]),
        KalpaResult::OK
    );
    let ev_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::Event, "PingEv", 0)
        .unwrap();

    // Register two modules' inactive entity-scoped templates both at module-local observer index 0.
    let mod_a = ModId(101);
    let mod_b = ModId(202);
    {
        let mut rt = world.resource_mut::<KalpaRuntimeState>();
        rt.push_test_observer(CompiledObserver {
            mod_id: mod_a,
            module_observer_idx: Some(0),
            mod_name: Arc::from("mod_a"),
            name: Arc::from("obs_a"),
            event_handle: ev_h,
            target_entity: EntityBits(0),
            entry_fn: obs_a,
            queries: Arc::from([]),
            resources: Arc::from([]),
            flags: 0,
            active: false,
            faulted: Arc::new(AtomicBool::new(false)),
        });
        rt.push_test_observer(CompiledObserver {
            mod_id: mod_b,
            module_observer_idx: Some(0),
            mod_name: Arc::from("mod_b"),
            name: Arc::from("obs_b"),
            event_handle: ev_h,
            target_entity: EntityBits(0),
            entry_fn: obs_b,
            queries: Arc::from([]),
            resources: Arc::from([]),
            flags: 0,
            active: false,
            faulted: Arc::new(AtomicBool::new(false)),
        });
    }

    let e1 = world.spawn_empty().id();
    let e2 = world.spawn_empty().id();

    // Attach Mod B's observer index 0 to BOTH e1 and e2 via Mod B's slab.
    let mut slab = OwnedCmdSlab::empty();
    slab.issuer_mod_id = Some(mod_b);
    slab.grow(512).unwrap();
    let mut cmd_buf = slab.as_cmd_buf();
    // SAFETY: `cmd_buf` points to 512 writable 16B-aligned bytes.
    let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf).unwrap() };
    w.write(KalpaCmd::Observe {
        target: EntityTarget::Existing(EntityBits(e1.to_bits())),
        observer_idx: 0,
    })
    .unwrap();
    w.write(KalpaCmd::Observe {
        target: EntityTarget::Existing(EntityBits(e2.to_bits())),
        observer_idx: 0,
    })
    .unwrap();
    drop(w);
    slab.cursor = cmd_buf.cursor;
    replay_cmd_slabs(world, vec![slab], 0);

    // Trigger on e1 (+10) and e2 (+20), PLUS a malformed 2-byte trigger on e1 (MUST be rejected!).
    replay_cmds(world, 512, |w| {
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Existing(EntityBits(e1.to_bits())),
            event: ev_h,
            bytes: &10u32.to_ne_bytes(),
        })
        .unwrap();
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Existing(EntityBits(e2.to_bits())),
            event: ev_h,
            bytes: &20u32.to_ne_bytes(),
        })
        .unwrap();
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Existing(EntityBits(e1.to_bits())),
            event: ev_h,
            bytes: &[1u8, 2u8],
        })
        .unwrap();
    });
    assert_eq!(MOD_A_HITS.load(Ordering::SeqCst), 0);
    assert_eq!(MOD_B_HITS.load(Ordering::SeqCst), 30);

    // Despawn e1 and verify e1's observer is pruned and neither Trigger nor trigger_kalpa_entity_event fires on e1.
    replay_cmds(world, 256, |w| {
        w.write(KalpaCmd::Despawn {
            target: EntityTarget::Existing(EntityBits(e1.to_bits())),
        })
        .unwrap();
        w.write(KalpaCmd::Trigger {
            target: EntityTarget::Existing(EntityBits(e1.to_bits())),
            event: ev_h,
            bytes: &5u32.to_ne_bytes(),
        })
        .unwrap();
    });
    world.trigger_kalpa_entity_event("PingEv", e1, &5u32);
    assert_eq!(MOD_B_HITS.load(Ordering::SeqCst), 30);

    // e2's cloned observer MUST still be active!
    world.trigger_kalpa_entity_event("PingEv", e2, &7u32);
    assert_eq!(MOD_B_HITS.load(Ordering::SeqCst), 37);
}

/// Bug #11 regression: Slot 0 `register_module` validates `Event`/`Message` schemas and
/// `SystemDesc` handles in Step 1 BEFORE mutating `World` so a failing reload that also resizes a
/// `resource` NEVER removes or corrupts the surviving LKG module's live resource.
#[test]
fn slot0_rollback_atomicity_preserves_lkg_resource_on_validation_failure() {
    unsafe extern "C" fn dummy_sys(_sys_ctx: *mut SysCtx) {}

    let mut app = test_app();
    let world = app.world_mut();
    let init_val = 42u32.to_ne_bytes();
    let v1_descs = [
        ComponentDesc {
            default_bytes: init_val.as_ptr(),
            ..comp_desc("AtomicRes", 0x1111, 4, 4, kalpa_abi::COMP_FLAG_RESOURCE)
        },
        comp_desc("AtomicEv", 0x2222, 4, 4, kalpa_abi::COMP_FLAG_ENTITY_EVENT),
    ];
    assert_eq!(
        register_test_module(world, "atomic_mod", &v1_descs, &[]),
        KalpaResult::OK
    );

    let (res_h, old_cid) = {
        let reg = world.resource::<KalpaHostRegistry>();
        let h = reg.resolve(HandleKind::Resource, "AtomicRes", 0).unwrap();
        (h, reg.get(h).unwrap().comp_id.unwrap())
    };
    assert!(world.resource_entities().get(old_cid).is_some());

    // Attempt 1: Resize `AtomicRes` to 8 B while mismatching `AtomicEv` (8 B vs 4 B).
    let bad_ev_reload = [
        comp_desc("AtomicRes", 0x1112, 8, 4, kalpa_abi::COMP_FLAG_RESOURCE),
        comp_desc("AtomicEv", 0x2223, 8, 4, kalpa_abi::COMP_FLAG_ENTITY_EVENT),
    ];
    assert_eq!(
        register_test_module(world, "atomic_mod", &bad_ev_reload, &[]),
        KalpaResult::ERR_SCHEMA_MISMATCH
    );

    // Attempt 2: Resize `AtomicRes` to 8 B while passing an invalid SystemDesc resource handle.
    let bad_res_access = ResourceAccessDesc {
        handle: HandleId(99999),
        flags: COL_FLAG_READ,
    };
    let bad_sys = SystemDesc {
        name: StrView {
            ptr: "bad_sys".as_ptr(),
            len: 7,
        },
        schedule_name: StrView {
            ptr: "Update".as_ptr(),
            len: 6,
        },
        set_name: StrView::EMPTY,
        before_set: StrView::EMPTY,
        after_set: StrView::EMPTY,
        entry_fn: Some(dummy_sys),
        queries: ptr::null(),
        query_count: 0,
        resources: &bad_res_access,
        res_count: 1,
        schedule_state_handle: HandleId::INVALID,
        schedule_state_variant: 0,
        when_state_handle: HandleId::INVALID,
        when_state_variant: 0,
        flags: 0,
    };
    let bad_sys_reload = [comp_desc(
        "AtomicRes",
        0x1112,
        8,
        4,
        kalpa_abi::COMP_FLAG_RESOURCE,
    )];
    assert_eq!(
        register_test_module_with_systems(world, "atomic_mod", &bad_sys_reload, &[bad_sys]),
        KalpaResult::ERR_NOT_FOUND
    );

    // Surviving LKG resource MUST still have `old_cid`, size 4, and live value 42!
    let entry = world.resource::<KalpaHostRegistry>().get(res_h).unwrap();
    assert_eq!(entry.comp_id, Some(old_cid));
    assert_eq!(entry.size, 4);
    let live_ptr = world
        .get_resource_by_id(old_cid)
        .expect("LKG resource still live");
    // SAFETY: `live_ptr` points to the 4-byte `AtomicRes` resource.
    let live_val = unsafe { ptr::read_unaligned(live_ptr.as_ptr().cast::<u32>()) };
    assert_eq!(live_val, 42);
}

/// Bug #14 regression: `hot_swap_same_topology` MUST remove previous `OnEnter`/`OnExit` entries
/// from `ScheduleControl::entries` (no duplicates) and bump `KalpaRegistryRevision`.
#[test]
fn hot_swap_same_topology_dedups_state_schedule_control_and_bumps_revision() {
    use crate::types::KalpaRegistryRevision;

    unsafe extern "C" fn v1_sys(_: *mut SysCtx) {}
    unsafe extern "C" fn v2_sys(_: *mut SysCtx) {}

    let mut app = App::new();
    app.add_plugins(crate::KalpaPlugin::default());
    let world = app.world_mut();
    let state_h = world
        .resource_mut::<KalpaHostRegistry>()
        .register_or_reuse_state("SwapState");

    let make_staged = |entry_fn| StagedModule {
        name: "swap_state_mod".to_owned(),
        systems: vec![
            StagedSystem {
                name: "tick".to_owned(),
                schedule_name: "Update".to_owned(),
                set_name: String::new(),
                before_set: String::new(),
                after_set: String::new(),
                entry_fn,
                queries: Vec::new(),
                resources: Vec::new(),
                schedule_state_handle: HandleId::INVALID,
                schedule_state_variant: 0,
                when_state_handle: HandleId::INVALID,
                when_state_variant: 0,
                flags: 0,
            },
            StagedSystem {
                name: "on_enter_play".to_owned(),
                schedule_name: "OnEnter".to_owned(),
                set_name: String::new(),
                before_set: String::new(),
                after_set: String::new(),
                entry_fn,
                queries: Vec::new(),
                resources: Vec::new(),
                schedule_state_handle: state_h,
                schedule_state_variant: 0,
                when_state_handle: HandleId::INVALID,
                when_state_variant: 0,
                flags: 0,
            },
        ],
        observers: Vec::new(),
        exported_handles: Vec::new(),
    };

    let commit_once = |world: &mut World, entry_fn| {
        let faulted = Arc::new(AtomicBool::new(false));
        let mod_ctx = Box::new(ModCtxData {
            heap: ModHeap::new(4096),
        });
        let host_ctx = Box::new(HostCtxData {
            faulted: Arc::clone(&faulted),
            registry_during_init: AtomicPtr::new(ptr::null_mut()),
        });
        commit_staged_module(
            world,
            make_staged(entry_fn),
            faulted,
            mod_ctx,
            host_ctx,
            ModuleBackend::Dummy,
        )
        .unwrap()
    };

    let id1 = commit_once(world, v1_sys);
    let rev1 = world.resource::<KalpaRegistryRevision>().0;
    let count1 = world
        .resource::<ScheduleControl>()
        .entries
        .iter()
        .filter(|e| e.mod_id == id1)
        .count();
    assert_eq!(count1, 2);

    // Same-topology hot-swap 3 times: ModId stays identical, ScheduleControl stays at 2 entries,
    // and KalpaRegistryRevision advances every time.
    let mut prev_rev = rev1;
    for _ in 0..3 {
        let id_next = commit_once(world, v2_sys);
        assert_eq!(id_next, id1);
        let cur_rev = world.resource::<KalpaRegistryRevision>().0;
        assert!(
            cur_rev > prev_rev,
            "hot_swap_same_topology must bump revision"
        );
        prev_rev = cur_rev;
        let count_now = world
            .resource::<ScheduleControl>()
            .entries
            .iter()
            .filter(|e| e.mod_id == id1)
            .count();
        assert_eq!(
            count_now, 2,
            "OnEnter ScheduleControl entries must not duplicate"
        );
    }
}

/// Bug #15 regression: `push_relation_target_chunks` fallback MUST stamp row 1 even when row 0
/// already had `changed == this_run` before `cb` ran; and `stamp_dirty_summary_ticks` MUST NOT
/// bump `summary_tick` on read-only or `COL_FLAG_UNTRACKED` columns.
#[test]
fn relation_target_dirty_tick_fallback_and_summary_tick_write_untracked_guards() {
    use bevy::prelude::Component;
    use kalpa_abi::{COL_FLAG_UNTRACKED, QUERY_KIND_RELATION_TARGET, RelationTargetQueryEnv};

    #[derive(Component, Copy, Clone)]
    #[repr(C)]
    struct RelVal(u32);

    // Callback mutates row 1 and returns dirty bit `1 << 0` WITHOUT writing `changed_ticks`.
    unsafe extern "C" fn mutate_without_writing_ticks(
        chunk: *const ChunkView,
        _user_data: *mut c_void,
    ) -> u64 {
        // SAFETY: Host pushes a `QUERY_KIND_RELATION_TARGET` chunk with 2 rows.
        unsafe {
            let c = &*chunk;
            assert_eq!(c.len, 2);
            let col0 = &*c.cols;
            let p1 = ptr::read_unaligned(col0.ptr.add(size_of::<*mut u8>()).cast::<*mut u8>());
            ptr::write_unaligned(p1.cast::<u32>(), 777);
        }
        1u64 << 0
    }

    unsafe extern "C" fn return_dirty_on_readonly(
        _chunk: *const ChunkView,
        _user_data: *mut c_void,
    ) -> u64 {
        1u64 << 0
    }

    let mut app = test_app();
    let world = app.world_mut();
    let val_cid = world.register_component::<RelVal>();
    let child_of_cid = world.component_id::<bevy::prelude::ChildOf>().unwrap();

    let parent = world.spawn_empty().id();
    let c0 = world
        .spawn((RelVal(1), bevy::prelude::ChildOf(parent)))
        .id();
    let c1 = world
        .spawn((RelVal(2), bevy::prelude::ChildOf(parent)))
        .id();

    let last_run = world.change_tick();
    world.increment_change_tick();
    let this_run = world.change_tick();
    // Pre-stamp ONLY c0's changed tick to `this_run` while c1 stays older than `last_run`.
    world
        .get_entity_mut(c0)
        .unwrap()
        .get_mut::<RelVal>()
        .unwrap()
        .0 = 10;
    assert!(
        world
            .get_entity(c0)
            .unwrap()
            .get_change_ticks::<RelVal>()
            .unwrap()
            .changed
            .is_newer_than(last_run, this_run)
    );
    assert!(
        !world
            .get_entity(c1)
            .unwrap()
            .get_change_ticks::<RelVal>()
            .unwrap()
            .changed
            .is_newer_than(last_run, this_run)
    );

    let rel_query = CompiledQuery {
        kind: QUERY_KIND_RELATION_TARGET,
        schema_hash: 0,
        terms: vec![
            CompiledQueryTerm {
                handle: world.resource::<KalpaHostRegistry>().child_of_handle,
                comp_id: Some(child_of_cid),
                stride: 8,
                is_sparse: false,
                flags: COL_FLAG_READ,
            },
            CompiledQueryTerm {
                handle: HandleId(1),
                comp_id: Some(val_cid),
                stride: 4,
                is_sparse: false,
                flags: COL_FLAG_READ | COL_FLAG_WRITE,
            },
        ],
        data_term_indices: vec![1],
    };
    let queries = [rel_query];

    let mut env = RelationTargetQueryEnv {
        target_entity: EntityBits(parent.to_bits()),
        inner_user_data: ptr::null_mut(),
    };
    with_test_sys_ctx(
        world,
        "bug15_mod",
        "rel_fallback",
        Some((last_run, this_run)),
        &queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` and `&mut env` are valid for `QUERY_KIND_RELATION_TARGET`.
            let rc = unsafe {
                (HOST_API.for_each_chunk.unwrap())(
                    sys_ctx,
                    0,
                    FOR_EACH_SEQ,
                    mutate_without_writing_ticks,
                    ptr::from_mut(&mut env).cast(),
                )
            };
            assert_eq!(rc, KalpaResult::OK);
        },
    );
    // Row 1 MUST have been stamped by the fallback even though row 0 already had `changed == this_run`!
    assert_eq!(world.get::<RelVal>(c1).map(|v| v.0), Some(777));
    assert!(
        world
            .get_entity(c1)
            .unwrap()
            .get_change_ticks::<RelVal>()
            .unwrap()
            .changed
            .is_newer_than(last_run, this_run)
    );

    // Now test `stamp_dirty_summary_ticks` guards on a dynamic dense component (`summary_tick = true`):
    // neither read-only nor `COL_FLAG_UNTRACKED` queries may advance `summary_tick` when `cb` returns a dirty bit.
    let dyn_comp = comp_desc("SummaryGuardVal", 0xB150, 4, 4, 0);
    assert_eq!(
        register_test_module(world, "bug15_summary_mod", &[dyn_comp], &[]),
        KalpaResult::OK
    );
    let dyn_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::Component, "SummaryGuardVal", 0xB150)
        .unwrap();
    let dyn_cid = world
        .resource::<KalpaHostRegistry>()
        .get(dyn_h)
        .unwrap()
        .comp_id
        .unwrap();
    replay_cmds(world, 256, |w| {
        for v in [1u32, 2u32] {
            w.write(KalpaCmd::Spawn {
                parent: EntityTarget::Root,
                temp_slot: 0,
                comps: &[kalpa_abi::CmdComp {
                    comp: dyn_h,
                    align: 4,
                    bytes: &v.to_ne_bytes(),
                }],
            })
            .unwrap();
        }
    });
    let summary_queries = [
        CompiledQuery {
            kind: QUERY_KIND_ECS,
            schema_hash: 0,
            terms: vec![CompiledQueryTerm {
                handle: dyn_h,
                comp_id: Some(dyn_cid),
                stride: 4,
                is_sparse: false,
                flags: COL_FLAG_READ,
            }],
            data_term_indices: vec![0],
        },
        CompiledQuery {
            kind: QUERY_KIND_ECS,
            schema_hash: 0,
            terms: vec![CompiledQueryTerm {
                handle: dyn_h,
                comp_id: Some(dyn_cid),
                stride: 4,
                is_sparse: false,
                flags: COL_FLAG_READ | COL_FLAG_WRITE | COL_FLAG_UNTRACKED,
            }],
            data_term_indices: vec![0],
        },
    ];
    let before_summary = table_summary_tick(world, dyn_cid, 2);
    world.increment_change_tick();
    let next_run = world.change_tick();
    assert_ne!(before_summary, next_run);
    with_test_sys_ctx(
        world,
        "bug15_mod",
        "summary_guards",
        Some((this_run, next_run)),
        &summary_queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` is a valid `WorkerSysCtx`.
            unsafe {
                assert_eq!(
                    (HOST_API.for_each_chunk.unwrap())(
                        sys_ctx,
                        0,
                        FOR_EACH_SEQ,
                        return_dirty_on_readonly,
                        ptr::null_mut(),
                    ),
                    KalpaResult::OK
                );
                assert_eq!(
                    (HOST_API.for_each_chunk.unwrap())(
                        sys_ctx,
                        1,
                        FOR_EACH_SEQ,
                        return_dirty_on_readonly,
                        ptr::null_mut(),
                    ),
                    KalpaResult::OK
                );
            }
        },
    );
    assert_eq!(table_summary_tick(world, dyn_cid, 2), before_summary);
}

/// Step 1 + Bugs #12 & #13 regression: `KalpaAppExt::register_kalpa_disabled_symbol`,
/// `set_kalpa_symbol_required_feature`, 5 `pointer_*` disabled entries when `bevy_picking` is
/// disabled, `register_kalpa_sparse_component` `is_sparse` accuracy on `Table` components, and
/// `#[repr(transparent)]` layout on `TransformLayoutRes`.
#[test]
fn kalpa_app_ext_disabled_symbol_required_feature_and_sparse_table_meta() {
    use crate::types::{KalpaAppExt, KalpaHostItemKind, KalpaLeafParam};
    use bevy::prelude::Component;

    #[derive(Component, Copy, Clone, Default)]
    #[repr(C)]
    struct TableCompRegisteredViaSparse(u32);

    unsafe extern "C" fn leaf_nop(x: f32) -> f32 {
        x
    }

    assert_eq!(
        size_of::<TransformLayoutRes>(),
        size_of::<TransformLayout>()
    );
    assert_eq!(
        align_of::<TransformLayoutRes>(),
        align_of::<TransformLayout>()
    );

    let mut app = App::new();
    app.add_plugins(crate::KalpaPlugin::default());
    app.register_kalpa_sparse_component::<TableCompRegisteredViaSparse>(
        "TableCompRegisteredViaSparse",
        &[],
        "test::TableCompRegisteredViaSparse",
        None,
    )
    .set_kalpa_symbol_required_feature("TableCompRegisteredViaSparse", "kalpa/custom_feat")
    .register_kalpa_leaf_fn(
        "custom::nop",
        "test_leaf_nop",
        leaf_nop as *const u8,
        &[KalpaLeafParam {
            type_name: "f32",
            mode: 0,
        }],
        "f32",
        None,
    )
    .set_kalpa_symbol_required_feature("custom::nop", "kalpa/custom_feat")
    .register_kalpa_disabled_symbol(
        "avian::raycast",
        KalpaHostItemKind::ExternFn,
        "kalpa/avian3d",
    )
    .register_kalpa_disabled_symbol(
        "avian::PhysicsSystems",
        KalpaHostItemKind::Set,
        "kalpa/avian3d",
    );

    let reg = app.world().resource::<KalpaHostRegistry>();
    let h = reg
        .resolve(HandleKind::Component, "TableCompRegisteredViaSparse", 0)
        .unwrap();
    let meta = reg.get(h).unwrap().host_meta.as_ref().unwrap();
    assert!(
        !meta.is_sparse,
        "Table-stored component passed to register_kalpa_sparse_component must have is_sparse == false"
    );
    assert_eq!(meta.required_feature.as_deref(), Some("kalpa/custom_feat"));

    let leaf = reg
        .host_leaf_fns()
        .iter()
        .find(|f| f.path == "custom::nop")
        .unwrap();
    assert_eq!(leaf.required_feature.as_deref(), Some("kalpa/custom_feat"));

    let manifest_path = std::env::temp_dir().join(format!(
        "kalpa_runtime_step1_manifest_{}.json",
        std::process::id()
    ));
    app.world().write_schema_manifest(&manifest_path).unwrap();
    let raw_json = std::fs::read_to_string(&manifest_path).unwrap();
    assert!(raw_json.contains("\"avian::raycast\""));
    assert!(raw_json.contains("\"ExternFn\""));
    assert!(raw_json.contains("\"avian::PhysicsSystems\""));
    assert!(raw_json.contains("\"Set\""));
    assert!(raw_json.contains("\"kalpa/custom_feat\""));
    #[cfg(not(feature = "bevy_picking"))]
    for ev in [
        "\"pointer_press\"",
        "\"pointer_release\"",
        "\"pointer_click\"",
        "\"pointer_over\"",
        "\"pointer_out\"",
    ] {
        assert!(raw_json.contains(ev), "missing disabled picking event {ev}");
    }
    let _ = std::fs::remove_file(&manifest_path);
}

/// Verifies single-table intra-table `FOR_EACH_PAR` splitting across `ComputeTaskPool`: every row
/// in a large homogeneous table is visited exactly once, receives exact entity/data/tick pointers,
/// stamps `changed_ticks` without false sharing, and bumps `Column::get_summary_tick()` once.
#[test]
fn single_table_intra_table_for_each_par_visits_all_rows_once_and_stamps_summary_tick() {
    #[derive(bevy::prelude::Component)]
    #[component(summary_tick)]
    #[repr(C)]
    struct ParVal(u32);

    bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::new);
    let mut app = test_app();
    let cid = app.world_mut().register_component::<ParVal>();

    const COUNT: usize = 5000;
    app.world_mut().spawn_batch((0..COUNT as u32).map(ParVal));
    app.update();

    let world = app.world_mut();
    let tick_before = world.change_tick();
    world.increment_change_tick();

    let queries = [CompiledQuery {
        kind: 0,
        schema_hash: 0,
        terms: vec![CompiledQueryTerm {
            handle: HandleId(1),
            comp_id: Some(cid),
            stride: size_of::<ParVal>() as u32,
            is_sparse: false,
            flags: COL_FLAG_WRITE,
        }],
        data_term_indices: vec![0],
    }];

    struct ParCounters {
        rows: AtomicUsize,
        chunks: AtomicUsize,
    }

    unsafe extern "C" fn add_one_cb(chunk: *const ChunkView, ud: *mut c_void) -> u64 {
        // SAFETY: Host passes a valid `ChunkView` for the duration of the callback.
        let ch = unsafe { &*chunk };
        // SAFETY: Test passes `&ParCounters` as `user_data`.
        let counters = unsafe { &*ud.cast::<ParCounters>() };
        counters.rows.fetch_add(ch.len, Ordering::Relaxed);
        counters.chunks.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Column 0 is `ParVal(u32)` (`stride = 4`) with `ch.len` contiguous elements.
        unsafe {
            let col = &*ch.cols;
            assert!(!ch.entities.is_null());
            assert!(!col.changed_ticks.is_null());
            for i in 0..ch.len {
                let raw = col.ptr.add(i * col.stride as usize);
                let prev = ptr::read_unaligned(raw.cast::<u32>());
                ptr::write_unaligned(raw.cast::<u32>(), prev.wrapping_add(10));
                *col.changed_ticks.add(i) = ch.this_run_tick;
            }
        }
        1u64
    }

    let counters = ParCounters {
        rows: AtomicUsize::new(0),
        chunks: AtomicUsize::new(0),
    };
    with_test_sys_ctx(
        world,
        "par_single_table",
        "bump_all",
        None,
        &queries,
        &[],
        &[],
        |sys_ctx| {
            // SAFETY: `sys_ctx` and `counters` remain live across `for_each_chunk`.
            let rc = unsafe {
                (HOST_API.for_each_chunk.unwrap())(
                    sys_ctx,
                    0,
                    FOR_EACH_PAR,
                    add_one_cb,
                    ptr::from_ref(&counters).cast_mut().cast(),
                )
            };
            assert_eq!(rc, KalpaResult::OK);
        },
    );

    assert_eq!(counters.rows.load(Ordering::Relaxed), COUNT);
    assert!(
        counters.chunks.load(Ordering::Relaxed) >= 1,
        "at least one chunk must execute"
    );

    let mut q = world.query::<&ParVal>();
    let mut vals: Vec<u32> = q.iter(world).map(|v| v.0).collect();
    vals.sort_unstable();
    assert_eq!(vals.len(), COUNT);
    for (i, v) in vals.into_iter().enumerate() {
        assert_eq!(v, (i as u32) + 10);
    }

    // Verify `summary_tick` was stamped to `> tick_before`.
    let tick_after = world.change_tick();
    let mut found_summary = false;
    for table in world.storages().tables.iter() {
        if let Some(col) = table.get_column(cid)
            && let Some(summary) = col.get_summary_tick()
        {
            assert!(summary.get().is_newer_than(tick_before, tick_after));
            found_summary = true;
        }
    }
    assert!(found_summary, "dense table column should have summary_tick");
}

#[test]
fn track_a_template_observer_bubbling_stop_propagation_fifo_and_unload() {
    use bevy::prelude::{ChildOf, Entity, With};
    use super::cmd_replay::trigger_kalpa_entity_event_bytes_impl;
    use super::lifecycle_ffi::unload_mod_impl;

    static CHILD_HITS: AtomicUsize = AtomicUsize::new(0);
    static PARENT_HITS: AtomicUsize = AtomicUsize::new(0);
    static UNLOAD_HITS: AtomicUsize = AtomicUsize::new(0);
    CHILD_HITS.store(0, Ordering::SeqCst);
    PARENT_HITS.store(0, Ordering::SeqCst);
    UNLOAD_HITS.store(0, Ordering::SeqCst);

    unsafe extern "C" fn child_obs(
        sys_ctx: *mut SysCtx,
        _target: EntityBits,
        ev_ptr: *const u8,
        ev_len: usize,
    ) {
        assert_eq!(ev_len, 4);
        // SAFETY: `ev_ptr` points to 4 readable bytes (`u32` flag: non-zero stops propagation).
        let stop = unsafe { ptr::read_unaligned(ev_ptr.cast::<u32>()) };
        CHILD_HITS.fetch_add(1, Ordering::SeqCst);
        if stop != 0 {
            // SAFETY: `sys_ctx` points to `#[repr(C)] WorkerSysCtx` whose field 0 is `SysCtxHeader`.
            unsafe {
                let flags_ptr = sys_ctx.cast::<u32>();
                *flags_ptr |= kalpa_abi::OBS_CTX_STOP_PROPAGATE;
            }
            // Grow `cmd_buf` via Slot 6 and queue a nested FIFO `Spawn` command.
            // SAFETY: `sys_ctx` is a valid worker context pointer.
            unsafe {
                let mut cmd_buf = (*sys_ctx.cast::<crate::ffi::chunk_push::WorkerSysCtx<'_, '_>>()).cmd_buf;
                let rc = (HOST_API.cmd_flush_or_grow.unwrap())(sys_ctx, &mut cmd_buf, 64);
                assert_eq!(rc, KalpaResult::OK);
                let mut cw = CmdWriter::from_cmd_buf(&mut cmd_buf).unwrap();
                cw.write(KalpaCmd::Spawn {
                    parent: EntityTarget::Root,
                    temp_slot: 1,
                    comps: &[],
                })
                .unwrap();
                drop(cw);
                let w = &mut *sys_ctx.cast::<crate::ffi::chunk_push::WorkerSysCtx<'_, '_>>();
                w.sync_cmd_cursor(&cmd_buf);
            }
        }
    }

    unsafe extern "C" fn parent_obs(
        _sys_ctx: *mut SysCtx,
        _target: EntityBits,
        _ev_ptr: *const u8,
        _ev_len: usize,
    ) {
        PARENT_HITS.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "C" fn unload_obs(
        _sys_ctx: *mut SysCtx,
        _target: EntityBits,
        _ev_ptr: *const u8,
        _ev_len: usize,
    ) {
        UNLOAD_HITS.fetch_add(1, Ordering::SeqCst);
    }

    let mut app = test_app();
    let world = app.world_mut();
    let ev_descs = [comp_desc(
        "UiPing",
        0xCAFE_0001,
        4,
        4,
        kalpa_abi::COMP_FLAG_ENTITY_EVENT,
    )];
    assert_eq!(
        register_test_module(world, "track_a_ev", &ev_descs, &[]),
        KalpaResult::OK
    );
    let ev_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(HandleKind::Event, "UiPing", 0)
        .unwrap();

    // Verify `compile_observer` keeps `OBS_FLAG_TEMPLATE` observers inactive (`active == false`).
    let obs_descs = [
        kalpa_abi::ObserverDesc {
            name: StrView::from_static("on_child"),
            event_handle: ev_h,
            query_count: 0,
            target_entity: EntityBits::INVALID,
            entry_fn: Some(child_obs),
            queries: ptr::null(),
            resources: ptr::null(),
            res_count: 0,
            flags: kalpa_abi::OBS_FLAG_TEMPLATE,
        },
        kalpa_abi::ObserverDesc {
            name: StrView::from_static("on_parent"),
            event_handle: ev_h,
            query_count: 0,
            target_entity: EntityBits::INVALID,
            entry_fn: Some(parent_obs),
            queries: ptr::null(),
            resources: ptr::null(),
            res_count: 0,
            flags: kalpa_abi::OBS_FLAG_TEMPLATE,
        },
        kalpa_abi::ObserverDesc {
            name: StrView::from_static("on_unload"),
            event_handle: ev_h,
            query_count: 0,
            target_entity: EntityBits::INVALID,
            entry_fn: Some(unload_obs),
            queries: ptr::null(),
            resources: ptr::null(),
            res_count: 0,
            flags: kalpa_abi::OBS_FLAG_TEMPLATE,
        },
    ];
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: kalpa_abi::ABI_VERSION,
        name: StrView::from_static("track_a_tpl"),
        components: ptr::null(),
        component_count: 0,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observers: obs_descs.as_ptr(),
        observer_count: obs_descs.len() as u32,
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    let reg_ptr = AtomicPtr::new(
        world
            .get_resource::<KalpaHostRegistry>()
            .map_or(ptr::null_mut(), |r| ptr::from_ref(r).cast_mut()),
    );
    let mut load_ctx = LoadCtxData {
        world,
        registry_during_init: &reg_ptr,
        staged: None,
        last_error: None,
    };
    // SAFETY: `load_ctx` and `md` are valid stack descriptors.
    let rc = unsafe {
        (HOST_API.register_module.unwrap())((&mut load_ctx as *mut LoadCtxData<'_, '_>).cast(), &md)
    };
    assert_eq!(rc, KalpaResult::OK);
    let staged = load_ctx.staged.unwrap();
    let mod_id = commit_dummy_module(world, staged);

    // 1. Before CmdOpcode::Observe, template observers MUST NOT fire globally!
    let dummy = world.spawn_empty().id();
    let stopped_before =
        trigger_kalpa_entity_event_bytes_impl(world, "UiPing", dummy, &0u32.to_ne_bytes(), true);
    assert!(!stopped_before);
    assert_eq!(CHILD_HITS.load(Ordering::SeqCst), 0);
    assert_eq!(PARENT_HITS.load(Ordering::SeqCst), 0);

    // 2. Spawn parent (temp_slot = 1) + child (temp_slot = 2, ChildOf(Temp(1))) and bind
    //    `on_parent` via `Temp(1)`, `on_child` via `Temp(2)`, plus `on_unload` via Existing!
    let mut slab = OwnedCmdSlab::empty();
    slab.issuer_mod_id = Some(mod_id);
    slab.grow(1024).unwrap();
    let mut cmd_buf = slab.as_cmd_buf();
    // SAFETY: valid 16B-aligned slab buffer.
    let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf).unwrap() };
    w.write(KalpaCmd::Spawn {
        parent: EntityTarget::Root,
        temp_slot: 1,
        comps: &[],
    })
    .unwrap();
    w.write(KalpaCmd::Observe {
        target: EntityTarget::Temp(1),
        observer_idx: 1,
    })
    .unwrap();
    w.write(KalpaCmd::Spawn {
        parent: EntityTarget::Temp(1),
        temp_slot: 2,
        comps: &[],
    })
    .unwrap();
    w.write(KalpaCmd::Observe {
        target: EntityTarget::Temp(2),
        observer_idx: 0,
    })
    .unwrap();
    w.write(KalpaCmd::Observe {
        target: EntityTarget::Existing(EntityBits(dummy.to_bits())),
        observer_idx: 2,
    })
    .unwrap();
    drop(w);
    slab.cursor = cmd_buf.cursor;
    replay_cmd_slabs(world, vec![slab], 0);

    let child_ent = world
        .query_filtered::<Entity, With<ChildOf>>()
        .iter(world)
        .next()
        .expect("spawned child entity with ChildOf");
    let ent_count_before = world.query::<Entity>().iter(world).count();

    // 3. Fire with stop = 0 on child -> bubbles to parent!
    let stopped0 = trigger_kalpa_entity_event_bytes_impl(
        world,
        "UiPing",
        child_ent,
        &0u32.to_ne_bytes(),
        true,
    );
    assert!(!stopped0);
    assert_eq!(CHILD_HITS.load(Ordering::SeqCst), 1);
    assert_eq!(PARENT_HITS.load(Ordering::SeqCst), 1);

    // 4. Fire with stop = 1 on child -> OBS_CTX_STOP_PROPAGATE halts bubbling AND nested FIFO spawn runs!
    let stopped1 = trigger_kalpa_entity_event_bytes_impl(
        world,
        "UiPing",
        child_ent,
        &1u32.to_ne_bytes(),
        true,
    );
    assert!(stopped1);
    assert_eq!(CHILD_HITS.load(Ordering::SeqCst), 2);
    assert_eq!(PARENT_HITS.load(Ordering::SeqCst), 1);
    assert_eq!(
        world.query::<Entity>().iter(world).count(),
        ent_count_before + 1,
        "FIFO observer wave must spawn 1 entity"
    );

    // 5. Existing target fires before unload, and unload_mod_impl cleans up all dynamic entity observers.
    trigger_kalpa_entity_event_bytes_impl(world, "UiPing", dummy, &0u32.to_ne_bytes(), false);
    assert_eq!(UNLOAD_HITS.load(Ordering::SeqCst), 1);
    unload_mod_impl(world, mod_id).unwrap();
    trigger_kalpa_entity_event_bytes_impl(world, "UiPing", child_ent, &0u32.to_ne_bytes(), true);
    trigger_kalpa_entity_event_bytes_impl(world, "UiPing", dummy, &0u32.to_ne_bytes(), false);
    assert_eq!(CHILD_HITS.load(Ordering::SeqCst), 2);
    assert_eq!(PARENT_HITS.load(Ordering::SeqCst), 1);
    assert_eq!(UNLOAD_HITS.load(Ordering::SeqCst), 1);
}
