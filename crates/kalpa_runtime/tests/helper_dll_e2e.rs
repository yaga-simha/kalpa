#![deny(unsafe_code)]
//! End-to-end integration tests loading compiled `.cdylib` helper modules via `World::load_native_dll`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use bevy::prelude::{App, ChildOf, Children, Entity, IntoScheduleConfigs, Name, Transform, Update};
use kalpa_abi::SysCtx;
use kalpa_runtime::{
    DynamicStates, EntityName, KalpaDespawnOnExit, KalpaDynamicSet, KalpaPlugin, KalpaWorldExt,
    ModLifecycleFlush, ModLoadError, OncePhase, ShaderUniforms, SurfaceParams,
};

struct CompiledFixtures {
    v1: PathBuf,
    v2: PathBuf,
    bad_comp: PathBuf,
}

static FIXTURES: OnceLock<CompiledFixtures> = OnceLock::new();
static ONCE_ORDER: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

fn dylib_filename(stem: &str) -> String {
    if cfg!(target_os = "macos") {
        format!("lib{stem}.dylib")
    } else if cfg!(target_os = "windows") {
        format!("{stem}.dll")
    } else {
        format!("lib{stem}.so")
    }
}

fn compile_cdylib(rlib: &Path, src: &Path, out: &Path, cfgs: &[&str]) {
    let mut cmd = Command::new("rustc");
    cmd.args(["--crate-type", "cdylib", "--edition", "2024", "--extern"])
        .arg(format!("kalpa_abi={}", rlib.display()))
        .arg(src)
        .arg("-o")
        .arg(out);
    for cfg in cfgs {
        cmd.args(["--cfg", cfg]);
    }
    let output = cmd.output().expect("invoke rustc for helper cdylib");
    assert!(
        output.status.success(),
        "rustc helper cdylib failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixtures() -> &'static CompiledFixtures {
    FIXTURES.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root_dir = manifest_dir
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let abi_src = root_dir.join("crates/kalpa_abi/src/lib.rs");
        let fixture_src = manifest_dir.join("tests/fixtures/helper_mod.rs");

        let out_dir = std::env::temp_dir().join(format!("kalpa_dll_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&out_dir).expect("create fixture temp dir");

        let rlib = out_dir.join("libkalpa_abi.rlib");
        let abi_out = Command::new("rustc")
            .args(["--crate-type", "rlib", "--edition", "2024"])
            .arg(&abi_src)
            .arg("-o")
            .arg(&rlib)
            .output()
            .expect("invoke rustc for kalpa_abi rlib");
        assert!(
            abi_out.status.success(),
            "rustc kalpa_abi failed:\n{}",
            String::from_utf8_lossy(&abi_out.stderr)
        );

        let v1 = out_dir.join(dylib_filename("helper_v1"));
        let v2 = out_dir.join(dylib_filename("helper_v2"));
        let bad_comp = out_dir.join(dylib_filename("helper_bad"));

        compile_cdylib(&rlib, &fixture_src, &v1, &[]);
        compile_cdylib(&rlib, &fixture_src, &v2, &[r#"feature="v2""#]);
        compile_cdylib(&rlib, &fixture_src, &bad_comp, &[r#"feature="bad_comp""#]);

        CompiledFixtures { v1, v2, bad_comp }
    })
}

fn new_headless_app() -> App {
    let mut app = App::new();
    app.add_plugins((bevy::state::app::StatesPlugin, KalpaPlugin::default()));
    app
}

fn find_surface(
    app: &mut App,
    target: &str,
) -> Option<(Entity, SurfaceParams, Option<ShaderUniforms>)> {
    let world = app.world_mut();
    let mut q = world.query::<(
        Entity,
        Option<&EntityName>,
        Option<&Name>,
        &SurfaceParams,
        Option<&ShaderUniforms>,
    )>();
    for (e, en, bn, surf, uni) in q.iter(world) {
        let matches_en = en.is_some_and(|n| n.0.as_str() == target);
        let matches_bn = bn.is_some_and(|n| n.as_str() == target);
        if matches_en || matches_bn {
            return Some((e, *surf, uni.copied()));
        }
    }
    None
}

fn find_entity(app: &mut App, target: &str) -> Option<Entity> {
    let world = app.world_mut();
    let mut q = world.query::<(Entity, Option<&EntityName>, Option<&Name>)>();
    for (e, en, bn) in q.iter(world) {
        if en.is_some_and(|n| n.0.as_str() == target) || bn.is_some_and(|n| n.as_str() == target) {
            return Some(e);
        }
    }
    None
}

#[allow(unsafe_code)]
/// Test `OncePre` marker entry point.
///
/// # Safety
/// - Matches `SystemEntryFn` ABI signature; never dereferences `sys_ctx`.
unsafe extern "C" fn test_once_pre(_sys_ctx: *mut SysCtx) {
    ONCE_ORDER.lock().expect("lock").push("pre");
}

#[allow(unsafe_code)]
/// Test `OncePost` marker entry point.
///
/// # Safety
/// - Matches `SystemEntryFn` ABI signature; never dereferences `sys_ctx`.
unsafe extern "C" fn test_once_post(_sys_ctx: *mut SysCtx) {
    ONCE_ORDER.lock().expect("lock").push("post");
}

fn host_dyn_marker() {
    ONCE_ORDER.lock().expect("lock").push("dyn");
}

#[test]
fn scenario_a_global_allocator_mod_heap_and_quota_breach() {
    let fx = fixtures();
    let mut app = new_headless_app();
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 256 * 1024)
        .expect("load v1");

    app.update();

    let (_, surf, _) = find_surface(&mut app, "heap_report").expect("heap_report entity");
    let expected_sum: u32 = (0..32u32).map(|i| i * 2 + (i + 1)).sum();
    assert_eq!(surf.base_color[0], expected_sum as f32);
    assert_eq!(
        surf.base_color[1], 1.0,
        "quota breach must return null cleanly"
    );
}

#[test]
fn scenario_b_unload_eviction_survivors_resource_migration_and_schema_mismatch() {
    let fx = fixtures();
    let mut app = new_headless_app();
    let _v1 = app
        .world_mut()
        .load_native_dll(&fx.v1, 512 * 1024)
        .expect("load v1");

    app.update();

    // Schema mismatch on resized dense component rejects reload while keeping v1 intact.
    let err = app
        .world_mut()
        .load_native_dll(&fx.bad_comp, 512 * 1024)
        .expect_err("bad_comp must fail with SchemaMismatch");
    match err {
        ModLoadError::SchemaMismatch(name) => assert_eq!(name, "HelperPod"),
        other => panic!("unexpected error: {other:?}"),
    }

    // Hot-reload v1 -> v2: preserves tuned `HelperCfg` fields and initializes new `gamma` from default_bytes.
    let v2_id = app
        .world_mut()
        .load_native_dll(&fx.v2, 512 * 1024)
        .expect("hot-reload v2");
    app.update();

    let (_, _, uni) = find_surface(&mut app, "v2_migrated").expect("v2_migrated entity");
    let uni = uni.expect("ShaderUniforms");
    assert_eq!(uni.params[0][0], 42.5);
    assert_eq!(uni.params[0][1], 777.0);
    let gamma_hi = uni.params[1][0].to_bits() as u64;
    let gamma_lo = uni.params[1][1].to_bits() as u64;
    assert_eq!((gamma_hi << 32) | gamma_lo, 0xCAFE_BABE_1234_5678);

    // Unload DLL + run ModLifecycleFlush: POD survivor entity remains intact in Bevy World.
    app.world_mut().unload_mod(v2_id).expect("unload v2");
    app.world_mut().run_schedule(ModLifecycleFlush);

    let (_, surv_surf, _) = find_surface(&mut app, "survivor").expect("survivor must remain");
    assert_eq!(surv_surf.roughness, 0.25);
}

#[test]
fn scenario_c_once_anchors_dynamic_states_and_despawn_on_exit() {
    let fx = fixtures();
    ONCE_ORDER.lock().expect("lock").clear();

    let mut app = new_headless_app();
    app.add_systems(Update, host_dyn_marker.in_set(KalpaDynamicSet));
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 512 * 1024)
        .expect("load v1");

    app.world_mut()
        .enqueue_once_fn("Update", OncePhase::Pre, test_once_pre);
    app.world_mut()
        .enqueue_once_fn("Update", OncePhase::Post, test_once_post);

    // Tick 1: OncePre -> KalpaDynamicSet -> OncePost; StateTransition enters GameState::0.
    app.update();
    assert_eq!(
        *ONCE_ORDER.lock().expect("lock"),
        vec!["pre", "dyn", "post"]
    );
    let doomed = find_entity(&mut app, "state0_doomed").expect("state0_doomed");
    let state_h = app
        .world()
        .get::<KalpaDespawnOnExit>(doomed)
        .expect("KalpaDespawnOnExit")
        .state;
    assert!(
        app.world()
            .resource::<DynamicStates>()
            .is_in_state(state_h, 0)
    );

    // Tick 2: OncePre/OncePost do NOT re-run; SetState transitions 0 -> 1, despawns state0_doomed, runs OnExit(0)/OnEnter(1).
    app.update();
    assert_eq!(
        *ONCE_ORDER.lock().expect("lock"),
        vec!["pre", "dyn", "post", "dyn"]
    );
    assert!(
        app.world()
            .resource::<DynamicStates>()
            .is_in_state(state_h, 1)
    );
    assert!(find_entity(&mut app, "state0_doomed").is_none());
    let (_, st_surf, _) = find_surface(&mut app, "state1_entered").expect("OnEnter(1) entity");
    assert_eq!(st_surf.base_color[0], 0b111 as f32);
}

#[test]
fn scenario_d_reentrant_observer_depth_cap_16() {
    let fx = fixtures();
    let mut app = new_headless_app();
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 512 * 1024)
        .expect("load v1");

    app.update();
    app.update();

    let (_, obs_surf, _) = find_surface(&mut app, "obs_report").expect("obs_report");
    assert_eq!(obs_surf.metallic, 16.0);
}

#[test]
fn scenario_e_temp_slot_hierarchy_messages_transform_layout_and_summary_tick() {
    let fx = fixtures();
    let mut app = new_headless_app();
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 512 * 1024)
        .expect("load v1");

    // Tick 1: spawns TempSlot parent/child, sends [10, 20], reads TransformLayout, spawns Counter{1}.
    app.update();
    let parent = find_entity(&mut app, "parent_node").expect("parent_node");
    let child = find_entity(&mut app, "child_node").expect("child_node");
    assert_eq!(
        app.world().get::<ChildOf>(child).map(ChildOf::parent),
        Some(parent)
    );
    assert!(
        app.world()
            .get::<Children>(parent)
            .is_some_and(|c| c.contains(&child))
    );

    let (_, _, layout_u) = find_surface(&mut app, "layout_report").expect("layout_report");
    let lu = layout_u.expect("ShaderUniforms");
    assert_eq!(lu.params[0][0] as usize, core::mem::size_of::<Transform>());
    assert_eq!(lu.params[0][1] as usize, core::mem::align_of::<Transform>());
    assert_eq!(
        lu.params[0][2] as usize,
        core::mem::offset_of!(Transform, translation)
    );
    assert_eq!(
        lu.params[0][3] as usize,
        core::mem::offset_of!(Transform, rotation)
    );
    assert_eq!(
        lu.params[1][0] as usize,
        core::mem::offset_of!(Transform, scale)
    );

    let (_, msg_t1, _) = find_surface(&mut app, "msg_report_t1").expect("msg_report_t1");
    assert_eq!(msg_t1.base_color[0], 0.0);

    // Tick 2: reads [10, 20], sends [30]; dirty_mask=0 keeps Changed reader quiet.
    app.update();
    let (_, msg_t2, _) = find_surface(&mut app, "msg_report_t2").expect("msg_report_t2");
    assert_eq!((msg_t2.base_color[0], msg_t2.base_color[1]), (2.0, 30.0));

    // Tick 3: reads ONLY [30] (total 3, sum 60); dirty_mask=1<<0 wakes Changed reader with val=11.
    app.update();
    let (_, msg_t3, _) = find_surface(&mut app, "msg_report_t3").expect("msg_report_t3");
    assert_eq!((msg_t3.base_color[0], msg_t3.base_color[1]), (3.0, 60.0));

    let (_, dirty, _) = find_surface(&mut app, "dirty_report").expect("dirty_report");
    assert_eq!(dirty.base_color, [1.0, 0.0, 1.0, 11.0]);
}
