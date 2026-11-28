#![deny(unsafe_code)]
//! End-to-end integration tests loading compiled `.cdylib` helper modules via
//! [`KalpaWorldExt::load_native_dll`].
//!
//! # Intent
//!
//! Verify the complete native `.cdylib` host/guest contract—memory sandboxing, POD resource
//! hot-reload migration, component schema guards, `OncePre`/`OncePost` ordering, dynamic states,
//! observer recursion caps, `TempSlot` hierarchies, persistent message cursors, and Bevy `0.20.1`
//! `summary_tick` gating—against real compiled shared libraries.
//!
//! # How the `.cdylib` Harness Works
//!
//! On first use, `fixtures()` compiles `crates/kalpa_abi` once into a temporary `.rlib` and then
//! builds `tests/fixtures/helper_mod.rs` into three native shared libraries cached in a
//! process-scoped [`OnceLock`]:
//!
//! - `helper_v1`: baseline module exercising `ModHeap`, `HelperCfg` v1, dynamic states, recursive
//!   observers, `TempSlot` hierarchies, `PingMsg` cursors, `TransformLayout`, and `Changed` ticks.
//! - `helper_v2` (`--cfg feature="v2"`): hot-reload successor with reordered/extended `HelperCfg`
//!   fields verifying in-place field-wise POD resource migration.
//! - `helper_bad` (`--cfg feature="bad_comp"`): resized dense `HelperPod` verifying rejection with
//!   [`ModLoadError::SchemaMismatch`] while keeping `v1` active.
//!
//! # Constraints & Order of Operations
//!
//! - Keeps `#![deny(unsafe_code)]` across the test harness (allowing `unsafe` only on the two tiny
//!   `extern "C"` test `Once` callbacks).
//! - Uses `kalpa_runtime::KalpaWorldExt::load_native_dll`, which shadow-copies each `.cdylib`
//!   before `libloading::Library::new` and unloads strictly at `ModLifecycleFlush`.
//!
//! # Outcomes & Coverage Matrix
//!
//! - **ModHeap Sandboxing**: `#[global_allocator]` -> `TalcLock` `ModHeap` churn & graceful OOM null return.
//! - **Schema Guard & Resource Migration**: Component `SchemaMismatch` rejection, `v1 -> v2` POD
//!   resource migration, and POD survivor retention across unload + `ModLifecycleFlush`.
//! - **Once Anchors & Dynamic States**: `OncePre` / `KalpaDynamicSet` / `OncePost` ordering (one-shot
//!   semantics), dynamic `GameState` transitions, `KalpaDespawnOnExit`, and `OnExit`/`OnEnter` dispatch.
//! - **Observer Depth Cap**: Re-entrant synchronous observer recursion capped cleanly at depth `16`.
//! - **Data-Plane Bridges**: `TempSlot` parent/child hierarchy, Slot 4 `TransformLayout`, persistent
//!   `QUERY_KIND_MESSAGE` cursors, and Bevy `0.20.1` `summary_tick` `Changed` gating.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use bevy::prelude::{ChildOf, Children, IntoScheduleConfigs, Transform, Update};
use kalpa_abi::SysCtx;
use kalpa_runtime::{
    DynamicStates, KalpaDespawnOnExit, KalpaDynamicSet, KalpaWorldExt, ModLoadError, OncePhase,
};

use common::TestApp;

/// Paths to the three compiled native `.cdylib` test fixtures built from `fixtures/helper_mod.rs`.
struct CompiledFixtures {
    v1: PathBuf,
    v2: PathBuf,
    bad_comp: PathBuf,
}

static FIXTURES: OnceLock<CompiledFixtures> = OnceLock::new();
static ONCE_ORDER: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Formats a platform-appropriate dynamic library filename (`.dylib` / `.dll` / `.so`).
fn dylib_filename(stem: &str) -> String {
    if cfg!(target_os = "macos") {
        format!("lib{stem}.dylib")
    } else if cfg!(target_os = "windows") {
        format!("{stem}.dll")
    } else {
        format!("lib{stem}.so")
    }
}

/// Runs `rustc` with `args` and panics with full stderr on compilation failure.
fn run_rustc(label: &str, args: impl FnOnce(&mut Command)) {
    let mut cmd = Command::new("rustc");
    args(&mut cmd);
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("invoke rustc for {label}: {e}"));
    assert!(
        output.status.success(),
        "rustc {label} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Compiles `src` as a standalone Rust 2024 `.cdylib` linked against the prebuilt `kalpa_abi` rlib.
fn compile_cdylib(rlib: &Path, src: &Path, out: &Path, cfgs: &[&str]) {
    run_rustc(&out.display().to_string(), |cmd| {
        cmd.args(["--crate-type", "cdylib", "--edition", "2024", "--extern"])
            .arg(format!("kalpa_abi={}", rlib.display()))
            .arg(src)
            .arg("-o")
            .arg(out);
        for cfg in cfgs {
            cmd.args(["--cfg", cfg]);
        }
    });
}

/// Lazily compiles `kalpa_abi` and all three `helper_mod` `.cdylib` variants once per test process.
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
        run_rustc("kalpa_abi rlib", |cmd| {
            cmd.args(["--crate-type", "rlib", "--edition", "2024"])
                .arg(&abi_src)
                .arg("-o")
                .arg(&rlib);
        });

        let v1 = out_dir.join(dylib_filename("helper_v1"));
        let v2 = out_dir.join(dylib_filename("helper_v2"));
        let bad_comp = out_dir.join(dylib_filename("helper_bad"));

        compile_cdylib(&rlib, &fixture_src, &v1, &[]);
        compile_cdylib(&rlib, &fixture_src, &v2, &[r#"feature="v2""#]);
        compile_cdylib(&rlib, &fixture_src, &bad_comp, &[r#"feature="bad_comp""#]);

        CompiledFixtures { v1, v2, bad_comp }
    })
}

#[allow(unsafe_code)]
/// Test `OncePre` marker entry point recording `"pre"` into `ONCE_ORDER`.
///
/// # Safety
/// - Matches `SystemEntryFn` ABI signature; never dereferences `sys_ctx`.
unsafe extern "C" fn test_once_pre(_sys_ctx: *mut SysCtx) {
    ONCE_ORDER.lock().expect("lock").push("pre");
}

#[allow(unsafe_code)]
/// Test `OncePost` marker entry point recording `"post"` into `ONCE_ORDER`.
///
/// # Safety
/// - Matches `SystemEntryFn` ABI signature; never dereferences `sys_ctx`.
unsafe extern "C" fn test_once_post(_sys_ctx: *mut SysCtx) {
    ONCE_ORDER.lock().expect("lock").push("post");
}

/// Host system placed in [`KalpaDynamicSet`] to bracket `OncePre` and `OncePost`.
fn host_dyn_marker() {
    ONCE_ORDER.lock().expect("lock").push("dyn");
}

/// **Guest `#[global_allocator]` sandboxing & OOM quota enforcement.**
///
/// Why it matters: Native `.cdylib` helper modules must never leak or exhaust host memory.
///
/// Flow:
/// 1. Load `helper_v1` with a `256 KiB` `ModHeap` cap and run one frame.
/// 2. Inside `sys_v1_main`, the guest allocates a `Vec` and `HashMap` via Slots `7..=9`, computes
///    the checksum of inserted items, and requests an 8 MiB allocation exceeding its cap.
/// 3. Verify `heap_report` records both the exact checksum and `1.0` proving OOM returned null
///    without crashing the host.
#[test]
fn global_allocator_mod_heap_sandboxing_and_oom_quota_breach() {
    let fx = fixtures();
    let mut app = TestApp::bare();
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 256 * 1024)
        .expect("load v1");

    app.update();

    let (_, surf, _) = app.find_surface("heap_report").expect("heap_report entity");
    let expected_sum: u32 = (0..32u32).map(|i| i * 2 + (i + 1)).sum();
    assert_eq!(surf.base_color[0], expected_sum as f32);
    assert_eq!(
        surf.base_color[1], 1.0,
        "quota breach must return null cleanly"
    );
}

/// **Component schema guard, POD resource hot-reload migration, and unload survivors.**
///
/// Why it matters: Live iteration must preserve tuned singleton resources across field reorders /
/// additions, reject unsafe dense component resizing, and leave POD entities alive on unload.
///
/// Flow:
/// 1. Load `helper_v1` and tick once (`HelperCfg` tuned to `{ alpha: 42.5, beta: 777 }`; `survivor`
///    entity spawned with `roughness = 0.25`).
/// 2. Attempt to hot-reload `helper_bad` (resized `HelperPod`) -> assert
///    [`ModLoadError::SchemaMismatch`]`("HelperPod")`.
/// 3. Hot-reload `helper_v2` (reordered `beta`/`alpha` + new `gamma: u64` default) and tick ->
///    assert `v2_migrated` reports `alpha == 42.5`, `beta == 777.0`, and `gamma == 0xCAFE_BABE_1234_5678`.
/// 4. Unload `v2` and run [`kalpa_runtime::ModLifecycleFlush`] -> assert `survivor` remains intact.
#[test]
fn unload_eviction_survivors_resource_migration_and_schema_mismatch() {
    let fx = fixtures();
    let mut app = TestApp::bare();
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

    // Hot-reload v1 -> v2: preserves tuned `HelperCfg` fields and initializes `gamma` from default_bytes.
    let v2_id = app
        .world_mut()
        .load_native_dll(&fx.v2, 512 * 1024)
        .expect("hot-reload v2");
    app.update();

    let (_, _, uni) = app.find_surface("v2_migrated").expect("v2_migrated entity");
    let uni = uni.expect("ShaderUniforms");
    assert_eq!(uni.params[0][0], 42.5);
    assert_eq!(uni.params[0][1], 777.0);
    let gamma_hi = uni.params[1][0].to_bits() as u64;
    let gamma_lo = uni.params[1][1].to_bits() as u64;
    assert_eq!((gamma_hi << 32) | gamma_lo, 0xCAFE_BABE_1234_5678);

    // Unload DLL + run ModLifecycleFlush: POD survivor entity remains intact in Bevy World.
    app.world_mut().unload_mod(v2_id).expect("unload v2");
    app.run_flush();

    let (_, surv_surf, _) = app.find_surface("survivor").expect("survivor must remain");
    assert_eq!(surv_surf.roughness, 0.25);
}

/// **`OncePre`/`OncePost` ordering, dynamic `GameState`, and `KalpaDespawnOnExit`.**
///
/// Why it matters: One-shot scripts must bracket [`KalpaDynamicSet`] without mutating the Bevy
/// schedule graph, and dynamic states must drive `OnExit`/`OnEnter` and scoped despawns cleanly.
///
/// Flow:
/// 1. Register `host_dyn_marker` in [`KalpaDynamicSet`], load `helper_v1`, and enqueue
///    `OncePhase::Pre` and `OncePhase::Post` functions on `Update`.
/// 2. Tick 1: assert `ONCE_ORDER == ["pre", "dyn", "post"]`, `GameState` entered variant `0`,
///    and `OnEnter(0)` spawned `state0_doomed` with [`KalpaDespawnOnExit`].
/// 3. Tick 2: assert `OncePre`/`OncePost` do not re-run (`["pre", "dyn", "post", "dyn"]`),
///    `SetState(1)` transitioned `0 -> 1`, `state0_doomed` despawned, and `OnEnter(1)` recorded
///    transition bitmask `0b111` (`OnEnter(0)` | `OnExit(0)` | `OnEnter(1)`).
#[test]
fn once_anchors_dynamic_states_and_despawn_on_exit() {
    let fx = fixtures();
    ONCE_ORDER.lock().expect("lock").clear();

    let mut app = TestApp::bare();
    app.app_mut()
        .add_systems(Update, host_dyn_marker.in_set(KalpaDynamicSet));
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
    let doomed = app.expect_entity("state0_doomed");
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

    // Tick 2: OncePre/OncePost stay silent; SetState transitions 0 -> 1, despawns doomed, runs OnExit/OnEnter.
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
    assert!(app.find_entity("state0_doomed").is_none());
    let (_, st_surf, _) = app
        .find_surface("state1_entered")
        .expect("OnEnter(1) entity");
    assert_eq!(st_surf.base_color[0], 0b111 as f32);
}

/// **Re-entrant synchronous observer cascade depth cap (`MAX_OBSERVER_DEPTH = 16`).**
///
/// Why it matters: Buggy or cyclic guest observers must never overflow the host call stack.
///
/// Flow:
/// 1. Load `helper_v1` and run two frames (Tick 1 triggers `LoopEvent` whose observer re-triggers
///    itself; Tick 2 publishes the accumulated counter in `obs_report`).
/// 2. Assert `obs_report.metallic == 16.0`.
#[test]
fn reentrant_observer_depth_cap_16() {
    let fx = fixtures();
    let mut app = TestApp::bare();
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 512 * 1024)
        .expect("load v1");

    app.update();
    app.update();

    let (_, obs_surf, _) = app.find_surface("obs_report").expect("obs_report");
    assert_eq!(obs_surf.metallic, 16.0);
}

/// **`TempSlot` hierarchy, `TransformLayout`, message cursors, and `summary_tick`.**
///
/// Why it matters: Verifies the four core ECS data-plane bridges across `kalpa_abi`:
/// - Single-replay parent/child wiring via `EntityTarget::Temp(slot)`.
/// - Runtime `offset_of!(Transform, ...)` publication through Slot 4 (`TransformLayout`).
/// - Per-system persistent `QUERY_KIND_MESSAGE` cursors (no duplicate reads across ticks).
/// - Bevy `0.20.1` `Column::get_summary_tick()` updates driven by `ChunkCallbackFn`'s dirty mask.
///
/// Flow:
/// 1. Tick 1: verify `child_node` has `ChildOf(parent_node)`, `layout_report` matches Rust's
///    `Transform` layout exactly, and `msg_report_t1` sees 0 prior messages.
/// 2. Tick 2: verify `msg_report_t2` reads `[10, 20]` (count `2`, sum `30`) while returning dirty
///    mask `0` keeps `Changed<Counter>` silent.
/// 3. Tick 3: verify `msg_report_t3` reads only `[30]` (cumulative count `3`, sum `60`) and dirty
///    mask `1 << 0` wakes `sys_changed_reader` on tick 1 (added) and tick 3 (mutated to `11`),
///    staying silent on tick 2 (`[1.0, 0.0, 1.0, 11.0]`).
#[test]
fn temp_slot_hierarchy_messages_transform_layout_and_summary_tick() {
    let fx = fixtures();
    let mut app = TestApp::bare();
    let _id = app
        .world_mut()
        .load_native_dll(&fx.v1, 512 * 1024)
        .expect("load v1");

    // Tick 1: spawns TempSlot parent/child, sends [10, 20], reads TransformLayout, spawns Counter{1}.
    app.update();
    let parent = app.expect_entity("parent_node");
    let child = app.expect_entity("child_node");
    assert_eq!(
        app.world().get::<ChildOf>(child).map(ChildOf::parent),
        Some(parent)
    );
    assert!(
        app.world()
            .get::<Children>(parent)
            .is_some_and(|c| c.contains(&child))
    );

    let (_, _, layout_u) = app.find_surface("layout_report").expect("layout_report");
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

    let (_, msg_t1, _) = app.find_surface("msg_report_t1").expect("msg_report_t1");
    assert_eq!(msg_t1.base_color[0], 0.0);

    // Tick 2: reads [10, 20], sends [30]; dirty_mask=0 keeps Changed reader quiet.
    app.update();
    let (_, msg_t2, _) = app.find_surface("msg_report_t2").expect("msg_report_t2");
    assert_eq!((msg_t2.base_color[0], msg_t2.base_color[1]), (2.0, 30.0));

    // Tick 3: reads ONLY [30] (total 3, sum 60); dirty_mask=1<<0 wakes Changed reader with val=11.
    app.update();
    let (_, msg_t3, _) = app.find_surface("msg_report_t3").expect("msg_report_t3");
    assert_eq!((msg_t3.base_color[0], msg_t3.base_color[1]), (3.0, 60.0));

    let (_, dirty, _) = app.find_surface("dirty_report").expect("dirty_report");
    assert_eq!(dirty.base_color, [1.0, 0.0, 1.0, 11.0]);
}
