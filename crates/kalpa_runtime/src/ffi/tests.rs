//! Unit tests for the quarantined FFI boundary (`ModHeap`, `CmdBuf`, `ChunkView`, `DynamicMessageQueue`, POD migration).

use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::Arc;

use bevy::app::{App, Update};
use bevy::ecs::schedule::Schedules;
use bevy::prelude::Transform;
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, COL_FLAG_READ, COL_FLAG_SPARSE, COL_FLAG_WRITE, ChunkView, CmdBuf,
    CmdWriter, ComponentDesc, EntityBits, EntityTarget, ExportedFnDesc, FIELD_TYPE_F32,
    FIELD_TYPE_U32, FOR_EACH_PAR, FOR_EACH_SEQ, FieldDesc, HandleId, KalpaCmd, KalpaResult,
    LOCAL_COMP_HANDLE_BIT, ModuleDesc, QUERY_KIND_ECS, QUERY_KIND_MESSAGE, QueryDesc,
    QueryTermDesc, RESOLVE_KIND_COMP, RESOLVE_KIND_FN, RESOLVE_KIND_MSG, RESOLVE_KIND_RES,
    ResourceAccessDesc, StrView, SysCtx, SystemDesc, TransformLayout,
};

use super::chunk_push::{OwnedCmdSlab, SharedSysData, WorkerSysCtx};
use super::cmd_replay::{MAX_OBSERVER_DEPTH, replay_cmd_slabs};
use super::host_api::{HOST_API, HostCtxData, LoadCtxData};
use super::lifecycle_ffi::{CompiledObserver, KalpaRuntimeState};
use super::mod_heap::ModHeap;
use super::registry::{DynamicMessageQueues, KalpaHostRegistry, MessageCursorKey, RelationEdges};
use crate::types::{
    KalpaWorldExt, ModId, ModLoadError, OncePhase, ScheduleControl, TransformLayoutRes,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct Vel {
    vx: f32,
    vy: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct OldCfg {
    speed: f32,
    count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
struct NewCfg {
    count: u32,
    extra: f32,
    speed: f32,
}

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
    let oom = heap.alloc(512 * 1024, 16);
    assert!(oom.is_null());
    assert!(heap.total_slab_bytes() <= heap.limit_bytes());
    assert!(heap.slab_count() >= 1);
    drop(heap);
}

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

#[test]
fn builtin_handles_and_transform_layout_slot4_read() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    app.add_systems(Update, || {});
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
        assert!(
            reg.resolve(super::registry::HandleKind::Component, name, 0)
                .is_ok()
        );
    }
    for name in ["FrameTime", "InputSnapshot", "TransformLayout"] {
        assert!(
            reg.resolve(super::registry::HandleKind::Resource, name, 0)
                .is_ok()
        );
    }
    assert!(
        reg.resolve(super::registry::HandleKind::Message, "AppExit", 0)
            .is_ok()
    );

    let layout_h = reg
        .resolve(super::registry::HandleKind::Resource, "TransformLayout", 0)
        .unwrap();
    let comp_id = reg.get(layout_h).unwrap().comp_id.unwrap();
    let res_access = [super::chunk_push::CompiledResAccess {
        handle: layout_h,
        comp_id: Some(comp_id),
        is_state: false,
        state_slot_ptr: None,
        writable: false,
    }];
    let faulted = AtomicBool::new(false);
    let last_run = world.last_change_tick();
    let this_run = world.change_tick();
    let shared = SharedSysData {
        world_cell: world.as_unsafe_world_cell(),
        mod_name: "test",
        sys_name: "read_layout",
        last_run,
        this_run,
        queries: &[],
        resources: &res_access,
        exported_fns: &[],
        faulted: &faulted,
        worker_cmds: parking_lot::Mutex::new(Vec::new()),
    };
    let mut worker = WorkerSysCtx::new(&shared);
    let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
    // SAFETY: `sys_ctx` points to a valid stack `WorkerSysCtx` and `res_idx = 0` is in bounds.
    let ptr = unsafe { (HOST_API.res_ptr.unwrap())(sys_ctx, 0, 0) };
    assert!(!ptr.is_null());
    // SAFETY: `ptr` points to the valid `TransformLayoutRes` resource bytes.
    let read_layout = unsafe { ptr::read_unaligned(ptr.cast::<TransformLayout>()) };
    assert_eq!(read_layout, TransformLayoutRes::default().0);
    assert_eq!(read_layout.size as usize, size_of::<Transform>());
    // SAFETY: `sys_ctx` is valid; mutable request on read-only resource must return null.
    assert!(unsafe { (HOST_API.res_ptr.unwrap())(sys_ctx, 0, 1) }.is_null());
}

#[test]
fn cmd_buf_replay_temp_slot_required_comps_and_max_observer_depth() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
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

    app.add_systems(Update, || {});
    let world = app.world_mut();
    let req_default = Vel { vx: 7.0, vy: -3.0 };
    let comp_descs = [
        ComponentDesc {
            name: StrView::from_static("TagA"),
            schema_hash: 11,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: &HandleId(LOCAL_COMP_HANDLE_BIT | 1),
            size: 0,
            align: 1,
            flags: 0,
            field_count: 0,
            required_count: 1,
        },
        ComponentDesc {
            name: StrView::from_static("VelComp"),
            schema_hash: 22,
            fields: ptr::null(),
            default_bytes: (&req_default as *const Vel).cast::<u8>(),
            required_comps: ptr::null(),
            size: size_of::<Vel>() as u32,
            align: align_of::<Vel>() as u32,
            flags: 0,
            field_count: 0,
            required_count: 0,
        },
        ComponentDesc {
            name: StrView::from_static("PulseEvent"),
            schema_hash: 33,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: ptr::null(),
            size: 0,
            align: 1,
            flags: kalpa_abi::COMP_FLAG_GLOBAL_EVENT,
            field_count: 0,
            required_count: 0,
        },
        ComponentDesc {
            name: StrView::from_static("FollowsRel"),
            schema_hash: 44,
            fields: ptr::null(),
            default_bytes: ptr::null(),
            required_comps: ptr::null(),
            size: 8,
            align: 8,
            flags: kalpa_abi::COMP_FLAG_RELATION,
            field_count: 0,
            required_count: 0,
        },
    ];

    let mut load_ctx = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("test_obs_mod"),
        components: comp_descs.as_ptr(),
        component_count: comp_descs.len() as u32,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    // SAFETY: `load_ctx` and `md` are valid pointers for `register_module`.
    let rc = unsafe {
        (HOST_API.register_module.unwrap())((&mut load_ctx as *mut LoadCtxData<'_>).cast(), &md)
    };
    assert_eq!(rc, KalpaResult::OK);
    let reg = load_ctx.world.resource::<KalpaHostRegistry>();
    let tag_h = reg
        .resolve(super::registry::HandleKind::Component, "TagA", 11)
        .unwrap();
    let vel_h = reg
        .resolve(super::registry::HandleKind::Component, "VelComp", 22)
        .unwrap();
    let ev_h = reg
        .resolve(super::registry::HandleKind::Event, "PulseEvent", 33)
        .unwrap();
    let rel_h = reg
        .resolve(super::registry::HandleKind::Relation, "FollowsRel", 44)
        .unwrap();
    let vel_cid = reg.get(vel_h).unwrap().comp_id.unwrap();
    let _ = vel_h;
    EVENT_HANDLE_RAW.store(ev_h.0 as usize, Ordering::SeqCst);

    // Spawn parent/child via TempSlot + required component + relation edge.
    let mut slab = OwnedCmdSlab::empty();
    slab.grow(1024).unwrap();
    let mut cmd_buf = slab.as_cmd_buf();
    // SAFETY: `cmd_buf` points to valid 16B-aligned slab memory.
    let mut writer = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf).unwrap() };
    writer
        .write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 1,
            comps: &[kalpa_abi::CmdComp {
                comp: tag_h,
                align: 1,
                bytes: &[],
            }],
        })
        .unwrap();
    writer
        .write(KalpaCmd::Spawn {
            parent: EntityTarget::Temp(1),
            temp_slot: 2,
            comps: &[],
        })
        .unwrap();
    writer
        .write(KalpaCmd::AddRelation {
            source: EntityTarget::Temp(2),
            target: EntityTarget::Temp(1),
            rel: rel_h,
        })
        .unwrap();
    drop(writer);
    slab.cursor = cmd_buf.cursor;
    replay_cmd_slabs(world, vec![slab], 0);

    let mut vel_vals = Vec::new();
    let mut parent_count = 0usize;
    let mut child_ent = None;
    let mut parent_ent = None;
    for arch in world.archetypes().iter() {
        if arch.is_empty() {
            continue;
        }
        if arch.contains(vel_cid) {
            let tid = arch.table_id();
            let tbl = world.storages().tables.get(tid).unwrap();
            let e = tbl.entities()[0];
            parent_ent = Some(e);
            let row0 = world.entities().get(e).unwrap().unwrap().table_row;
            // SAFETY: `row0` is in bounds for `tbl` and `vel_cid` is present.
            let ptr = unsafe { tbl.get_column(vel_cid).unwrap().get_data_unchecked(row0) };
            // SAFETY: `ptr` points to initialized `Vel` bytes.
            vel_vals.push(unsafe { ptr::read_unaligned(ptr.as_ptr().cast::<Vel>()) });
        }
        let child_of_cid = world.component_id::<bevy::prelude::ChildOf>().unwrap();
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

    // Register recursive observer and trigger cascade: stops strictly at `MAX_OBSERVER_DEPTH = 16`.
    world
        .resource_mut::<KalpaRuntimeState>()
        .push_test_observer(CompiledObserver {
            mod_id: ModId(99),
            mod_name: "obs_mod".to_owned(),
            name: "rec_obs".to_owned(),
            event_handle: ev_h,
            target_entity: EntityBits::INVALID,
            entry_fn: recursive_observer,
            queries: Vec::new(),
            resources: Vec::new(),
            flags: 0,
            active: true,
            faulted: Arc::new(AtomicBool::new(false)),
        });

    let mut obs_slab = OwnedCmdSlab::empty();
    obs_slab.grow(256).unwrap();
    let mut ob = obs_slab.as_cmd_buf();
    // SAFETY: `ob` points to valid 16B-aligned slab memory.
    let mut w2 = unsafe { CmdWriter::from_cmd_buf(&mut ob).unwrap() };
    w2.write(KalpaCmd::Trigger {
        target: EntityTarget::Root,
        event: ev_h,
        bytes: &[],
    })
    .unwrap();
    drop(w2);
    obs_slab.cursor = ob.cursor;
    replay_cmd_slabs(world, vec![obs_slab], 0);
    assert_eq!(OBS_COUNT.load(Ordering::SeqCst), MAX_OBSERVER_DEPTH);
}

#[test]
fn resource_pod_field_migration_and_component_schema_mismatch() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    app.add_systems(Update, || {});
    let world = app.world_mut();

    let old_fields = [
        FieldDesc {
            name: StrView::from_static("speed"),
            type_hash: 101,
            type_tag: FIELD_TYPE_F32,
            offset: 0,
            size: 4,
            align: 4,
        },
        FieldDesc {
            name: StrView::from_static("count"),
            type_hash: 102,
            type_tag: FIELD_TYPE_U32,
            offset: 4,
            size: 4,
            align: 4,
        },
    ];
    let old_def = OldCfg {
        speed: 1.0,
        count: 1,
    };
    let old_comp = ComponentDesc {
        name: StrView::from_static("SimCfg"),
        schema_hash: 0xAAAA,
        fields: old_fields.as_ptr(),
        default_bytes: (&old_def as *const OldCfg).cast::<u8>(),
        required_comps: ptr::null(),
        size: size_of::<OldCfg>() as u32,
        align: align_of::<OldCfg>() as u32,
        flags: kalpa_abi::COMP_FLAG_RESOURCE,
        field_count: 2,
        required_count: 0,
    };

    let md1 = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("res_mod"),
        components: &old_comp,
        component_count: 1,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    let mut l1 = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    // SAFETY: `l1` and `md1` are valid pointers for `register_module`.
    let rc1 = unsafe {
        (HOST_API.register_module.unwrap())((&mut l1 as *mut LoadCtxData<'_>).cast(), &md1)
    };
    assert_eq!(rc1, KalpaResult::OK);

    let res_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(super::registry::HandleKind::Resource, "SimCfg", 0xAAAA)
        .unwrap();
    let cid1 = world
        .resource::<KalpaHostRegistry>()
        .get(res_h)
        .unwrap()
        .comp_id
        .unwrap();
    let live_val = OldCfg {
        speed: 42.5,
        count: 99,
    };
    // SAFETY: `live_val` is `OldCfg` (`8 B`, initialized POD) valid for reading `size_of::<OldCfg>()` bytes.
    super::registry::write_live_resource_bytes(world, cid1, unsafe {
        core::slice::from_raw_parts(
            (&live_val as *const OldCfg).cast::<u8>(),
            size_of::<OldCfg>(),
        )
    });

    // Hot-reload with reordered + new field -> preserves `speed` & `count`, initializes `extra` from default_bytes.
    let new_fields = [
        FieldDesc {
            name: StrView::from_static("count"),
            type_hash: 102,
            type_tag: FIELD_TYPE_U32,
            offset: 0,
            size: 4,
            align: 4,
        },
        FieldDesc {
            name: StrView::from_static("extra"),
            type_hash: 101,
            type_tag: FIELD_TYPE_F32,
            offset: 4,
            size: 4,
            align: 4,
        },
        FieldDesc {
            name: StrView::from_static("speed"),
            type_hash: 101,
            type_tag: FIELD_TYPE_F32,
            offset: 8,
            size: 4,
            align: 4,
        },
    ];
    let new_def = NewCfg {
        count: 0,
        extra: 3.25,
        speed: 0.0,
    };
    let new_comp = ComponentDesc {
        name: StrView::from_static("SimCfg"),
        schema_hash: 0xBBBB,
        fields: new_fields.as_ptr(),
        default_bytes: (&new_def as *const NewCfg).cast::<u8>(),
        required_comps: ptr::null(),
        size: size_of::<NewCfg>() as u32,
        align: align_of::<NewCfg>() as u32,
        flags: kalpa_abi::COMP_FLAG_RESOURCE,
        field_count: 3,
        required_count: 0,
    };
    let md2 = ModuleDesc {
        components: &new_comp,
        ..md1
    };
    let mut l2 = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    // SAFETY: `l2` and `md2` are valid pointers for `register_module`.
    let rc2 = unsafe {
        (HOST_API.register_module.unwrap())((&mut l2 as *mut LoadCtxData<'_>).cast(), &md2)
    };
    assert_eq!(rc2, KalpaResult::OK);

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
    let c1 = ComponentDesc {
        name: StrView::from_static("DenseItem"),
        schema_hash: 1,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size: 4,
        align: 4,
        flags: 0,
        field_count: 0,
        required_count: 0,
    };
    let mut lc1 = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    let mdc1 = ModuleDesc {
        components: &c1,
        ..md1
    };
    // SAFETY: `lc1` and `mdc1` are valid pointers.
    let rc_c1 = unsafe {
        (HOST_API.register_module.unwrap())((&mut lc1 as *mut LoadCtxData<'_>).cast(), &mdc1)
    };
    assert_eq!(rc_c1, KalpaResult::OK);

    let c2 = ComponentDesc {
        schema_hash: 2,
        size: 8,
        ..c1
    };
    let mut lc2 = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    let mdc2 = ModuleDesc {
        components: &c2,
        ..md1
    };
    // SAFETY: `lc2` and `mdc2` are valid pointers.
    let rc_c2 = unsafe {
        (HOST_API.register_module.unwrap())((&mut lc2 as *mut LoadCtxData<'_>).cast(), &mdc2)
    };
    assert_eq!(rc_c2, KalpaResult::ERR_SCHEMA_MISMATCH);
}

#[test]
fn summary_tick_dirtying_chunk_stop_and_slot5_entity_get() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    app.add_systems(Update, || {});
    let world = app.world_mut();

    let comp_desc = ComponentDesc {
        name: StrView::from_static("Health"),
        schema_hash: 77,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size: 4,
        align: 4,
        flags: 0,
        field_count: 0,
        required_count: 0,
    };
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("tick_mod"),
        components: &comp_desc,
        component_count: 1,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    let mut l = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    // SAFETY: `l` and `md` are valid pointers.
    let rc_reg = unsafe {
        (HOST_API.register_module.unwrap())((&mut l as *mut LoadCtxData<'_>).cast(), &md)
    };
    assert_eq!(rc_reg, KalpaResult::OK);

    let health_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(super::registry::HandleKind::Component, "Health", 77)
        .unwrap();
    let health_cid = world
        .resource::<KalpaHostRegistry>()
        .get(health_h)
        .unwrap()
        .comp_id
        .unwrap();

    let mut slab = OwnedCmdSlab::empty();
    slab.grow(512).unwrap();
    let mut cb = slab.as_cmd_buf();
    // SAFETY: `cb` points to valid 16B-aligned slab memory.
    let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cb).unwrap() };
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
    drop(w);
    slab.cursor = cb.cursor;
    replay_cmd_slabs(world, vec![slab], 0);

    world.increment_change_tick();
    let this_run = world.change_tick();
    let last_run = world.last_change_tick();

    let queries = [super::chunk_push::CompiledQuery {
        kind: QUERY_KIND_ECS,
        schema_hash: 0,
        terms: vec![super::chunk_push::CompiledQueryTerm {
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
        // SAFETY: `col.changed_ticks` is valid for `ch.len` `u32` ticks and `col.ptr` for `ch.len` `u32` values.
        unsafe {
            let mut v0 = ptr::read_unaligned(col.ptr.cast::<u32>());
            v0 += 5;
            ptr::write_unaligned(col.ptr.cast::<u32>(), v0);
            ptr::write_unaligned(col.changed_ticks, ch.this_run_tick);
            (*count_ptr.cast::<AtomicUsize>()).fetch_add(1, Ordering::SeqCst);
        }
        1u64 | CHUNK_STOP
    }

    let seen_chunks = AtomicUsize::new(0);
    let faulted = AtomicBool::new(false);
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "tick_mod",
            sys_name: "dirty_sys",
            last_run,
            this_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
        // SAFETY: `sys_ctx` and `seen_chunks` are valid for this `for_each_chunk` call.
        let rc_fe = unsafe {
            (HOST_API.for_each_chunk.unwrap())(
                sys_ctx,
                0,
                FOR_EACH_SEQ,
                chunk_cb,
                (&seen_chunks as *const AtomicUsize).cast_mut().cast(),
            )
        };
        assert_eq!(rc_fe, KalpaResult::OK);
    }
    assert_eq!(seen_chunks.load(Ordering::SeqCst), 1);

    let e0 = {
        let table = world
            .storages()
            .tables
            .iter()
            .find(|t| t.has_column(health_cid) && t.entity_count() == 2)
            .unwrap();
        let summary = table
            .get_column(health_cid)
            .unwrap()
            .get_summary_tick()
            .unwrap()
            .get();
        assert_eq!(summary, this_run);
        table.entities()[0]
    };

    world.increment_change_tick();
    let next_run = world.change_tick();
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "tick_mod",
            sys_name: "entity_get_sys",
            last_run: this_run,
            this_run: next_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
        // SAFETY: `sys_ctx` is valid; `is_mut == 0` must not bump `summary_tick`.
        let ro_ptr =
            unsafe { (HOST_API.entity_get.unwrap())(sys_ctx, 0, EntityBits(e0.to_bits()), 0, 0) };
        assert!(!ro_ptr.is_null());
    }
    assert_eq!(
        world
            .storages()
            .tables
            .iter()
            .find(|t| t.has_column(health_cid) && t.entity_count() == 2)
            .unwrap()
            .get_column(health_cid)
            .unwrap()
            .get_summary_tick()
            .unwrap()
            .get(),
        this_run
    );
    {
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "tick_mod",
            sys_name: "entity_get_sys",
            last_run: this_run,
            this_run: next_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
        // SAFETY: `sys_ctx` is valid; `is_mut == 1` bumps both `changed_tick` and `summary_tick`.
        let rw_ptr =
            unsafe { (HOST_API.entity_get.unwrap())(sys_ctx, 0, EntityBits(e0.to_bits()), 0, 1) };
        assert!(!rw_ptr.is_null());
    }
    let summary_after = world
        .storages()
        .tables
        .iter()
        .find(|t| t.has_column(health_cid) && t.entity_count() == 2)
        .unwrap()
        .get_column(health_cid)
        .unwrap()
        .get_summary_tick()
        .unwrap()
        .get();
    assert_eq!(summary_after, next_run);
}

#[test]
fn dynamic_message_queue_persistent_cursors_and_par_push() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);
    app.add_systems(Update, || {});
    let world = app.world_mut();

    let msg_desc = ComponentDesc {
        name: StrView::from_static("HitMsg"),
        schema_hash: 0xDEAD_BEEF,
        fields: ptr::null(),
        default_bytes: ptr::null(),
        required_comps: ptr::null(),
        size: 4,
        align: 4,
        flags: kalpa_abi::COMP_FLAG_MESSAGE,
        field_count: 0,
        required_count: 0,
    };
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("msg_mod"),
        components: &msg_desc,
        component_count: 1,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    let mut l = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    // SAFETY: `l` and `md` are valid pointers.
    let rc_reg = unsafe {
        (HOST_API.register_module.unwrap())((&mut l as *mut LoadCtxData<'_>).cast(), &md)
    };
    assert_eq!(rc_reg, KalpaResult::OK);

    let msg_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(super::registry::HandleKind::Message, "HitMsg", 0xDEAD_BEEF)
        .unwrap();

    world
        .resource_mut::<DynamicMessageQueues>()
        .push(msg_h, 4, 0xDEAD_BEEF, &123u32.to_ne_bytes())
        .unwrap();
    world
        .resource_mut::<DynamicMessageQueues>()
        .push(msg_h, 4, 0xDEAD_BEEF, &456u32.to_ne_bytes())
        .unwrap();

    let queries = [super::chunk_push::CompiledQuery {
        kind: QUERY_KIND_MESSAGE,
        schema_hash: 0xDEAD_BEEF,
        terms: vec![super::chunk_push::CompiledQueryTerm {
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

    let sum = AtomicUsize::new(0);
    let faulted = AtomicBool::new(false);
    {
        let last_run = world.last_change_tick();
        let this_run = world.change_tick();
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "msg_mod",
            sys_name: "reader_sys",
            last_run,
            this_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
        // SAFETY: `sys_ctx` and `sum` are valid for `for_each_chunk`.
        let rc_par = unsafe {
            (HOST_API.for_each_chunk.unwrap())(
                sys_ctx,
                0,
                FOR_EACH_PAR,
                msg_cb,
                (&sum as *const AtomicUsize).cast_mut().cast(),
            )
        };
        assert_eq!(rc_par, KalpaResult::OK);
    }
    assert_eq!(sum.load(Ordering::SeqCst), 579);

    let sum2 = AtomicUsize::new(0);
    {
        let last_run = world.last_change_tick();
        let this_run = world.change_tick();
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "msg_mod",
            sys_name: "reader_sys",
            last_run,
            this_run,
            queries: &queries,
            resources: &[],
            exported_fns: &[],
            faulted: &faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
        // SAFETY: `sys_ctx` and `sum2` are valid for `for_each_chunk`.
        let rc_seq = unsafe {
            (HOST_API.for_each_chunk.unwrap())(
                sys_ctx,
                0,
                FOR_EACH_SEQ,
                msg_cb,
                (&sum2 as *const AtomicUsize).cast_mut().cast(),
            )
        };
        assert_eq!(rc_seq, KalpaResult::OK);
    }
    assert_eq!(sum2.load(Ordering::SeqCst), 0);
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

#[test]
fn slot11_call_exported_slot12_fault_once_queues_and_leased_guard() {
    let mut app = App::new();
    super::init_ffi_resources(&mut app);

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

    app.add_systems(Update, || {});
    let world = app.world_mut();
    let ex = ExportedFnDesc {
        name: StrView::from_static("add_two"),
        sig_hash: 999,
        func: Some(add_two),
    };
    let md = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("exp_mod"),
        components: ptr::null(),
        component_count: 0,
        state_count: 0,
        states: ptr::null(),
        systems: ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: ptr::null(),
        exports: &ex,
        export_count: 1,
        _pad: 0,
    };
    let mut l = LoadCtxData {
        world,
        staged: None,
        last_error: None,
    };
    // SAFETY: `l` and `md` are valid pointers.
    let rc_reg = unsafe {
        (HOST_API.register_module.unwrap())((&mut l as *mut LoadCtxData<'_>).cast(), &md)
    };
    assert_eq!(rc_reg, KalpaResult::OK);
    let fn_h = world
        .resource::<KalpaHostRegistry>()
        .resolve(super::registry::HandleKind::ExportedFn, "add_two", 999)
        .unwrap();

    let exported = world.resource::<KalpaHostRegistry>().exported_snapshot();
    let faulted = AtomicBool::new(false);
    {
        let last_run = world.last_change_tick();
        let this_run = world.change_tick();
        let shared = SharedSysData {
            world_cell: world.as_unsafe_world_cell(),
            mod_name: "exp_mod",
            sys_name: "caller",
            last_run,
            this_run,
            queries: &[],
            resources: &[],
            exported_fns: &exported,
            faulted: &faulted,
            worker_cmds: parking_lot::Mutex::new(Vec::new()),
        };
        let mut worker = WorkerSysCtx::new(&shared);
        let sys_ctx = (&mut worker as *mut WorkerSysCtx<'_, '_>).cast::<SysCtx>();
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
    }

    let host_ctx = HostCtxData {
        faulted: Arc::new(AtomicBool::new(false)),
        registry_during_init: AtomicPtr::new(ptr::null_mut()),
    };
    // SAFETY: `host_ctx` is a valid `HostCtxData` for `log_or_fault`.
    unsafe {
        (HOST_API.log_or_fault.unwrap())(
            (&host_ctx as *const HostCtxData).cast(),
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

#[test]
fn system_desc_smoke_compile_checks() {
    let _ = size_of::<SystemDesc>();
    let _ = size_of::<QueryDesc>();
    let _ = size_of::<QueryTermDesc>();
    let _ = size_of::<ResourceAccessDesc>();
}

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

    let staged_v1 = super::host_api::StagedModule {
        name: "exp_reload_mod".to_owned(),
        systems: Vec::new(),
        observers: Vec::new(),
        exported_handles: vec![h_kept, h_dropped],
    };
    let faulted_v1 = Arc::new(AtomicBool::new(false));
    let mod_ctx_v1 = Box::new(super::host_api::ModCtxData {
        heap: super::mod_heap::ModHeap::new(4096),
    });
    let host_ctx_v1 = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted_v1),
        registry_during_init: AtomicPtr::new(ptr::null_mut()),
    });
    let id1 = super::lifecycle_ffi::commit_staged_module(
        world,
        staged_v1,
        faulted_v1,
        mod_ctx_v1,
        host_ctx_v1,
        super::lifecycle_ffi::ModuleBackend::Dummy,
    )
    .expect("commit v1");

    // Simulate v2 `slot_register_module`: re-registers `kept_fn` with `fn_v2`, drops `dropped_fn`,
    // and changes system topology by adding a `sys_stub` system.
    let h_kept_v2 = {
        let mut reg = world.resource_mut::<KalpaHostRegistry>();
        let h = reg.register_exported_fn("kept_fn", 1, fn_v2);
        reg.refresh_exported_snapshot();
        h
    };
    assert_eq!(h_kept_v2, h_kept);

    let staged_v2 = super::host_api::StagedModule {
        name: "exp_reload_mod".to_owned(),
        systems: vec![super::host_api::StagedSystem {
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
    };
    let faulted_v2 = Arc::new(AtomicBool::new(false));
    let mod_ctx_v2 = Box::new(super::host_api::ModCtxData {
        heap: super::mod_heap::ModHeap::new(4096),
    });
    let host_ctx_v2 = Box::new(HostCtxData {
        faulted: Arc::clone(&faulted_v2),
        registry_during_init: AtomicPtr::new(ptr::null_mut()),
    });
    let id2 = super::lifecycle_ffi::commit_staged_module(
        world,
        staged_v2,
        faulted_v2,
        mod_ctx_v2,
        host_ctx_v2,
        super::lifecycle_ffi::ModuleBackend::Dummy,
    )
    .expect("commit v2");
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
