//! End-to-end integration tests for live `.kratu` JIT compilation, hot-swapping, rollback,
//! `once` execution, unloading, asset DAG cascades, and full multi-feature Kratu programs via
//! `kalpa_runtime`.
//!
//! # Intent
//!
//! Prove that real `.kratu` programs—from minimal hot-swapped systems up to the sandbox `cube.kratu`,
//! the state/substate/FSM/observer arena, and `@par` direct-linked `extern fn` fields—compile,
//! execute, hot-swap, roll back atomically on failure, and unload cleanly inside Bevy `0.20`.
//!
//! # How the Kratu JIT E2E Harness Works
//!
//! This test crate is compiled only when `--features kratu-jit` is enabled and enforces
//! `#![forbid(unsafe_code)]`. All tests drive a headless Bevy [`bevy::prelude::App`] through
//! [`KratuHarness`] (built atop `tests/common/mod.rs`'s [`common::TestApp`]):
//!
//! - **Direct source tests** (`KratuHarness::new()`) compile `.kratu` strings in-memory via
//!   `World::reload_kratu_source` or `KratuHarness::compile_and_load_timed` (verifying zero parse /
//!   sema warnings and measuring end-to-end compile+load latency).
//! - **Live asset DAG tests** (`KratuHarness::with_assets(&dir)`) spin up Bevy's real `AssetPlugin`
//!   against an RAII [`common::TempAssetDir`], load `.kratu` / `.blob` files asynchronously via
//!   `AssetServer`, simulate live edits via `AssetEvent::Modified`, and verify atomic topological
//!   cascades and last-known-good (LKG) rollbacks at `ModLifecycleFlush`.
//! - **Feature-integration tests** exercise complete multi-feature Kratu programs: the live
//!   sandbox `cube.kratu` script, the state/substate/FSM/relation/observer arena, and the `@par`
//!   hologram field calling a direct-linked `extern fn` leaf symbol.
//!
//! # Constraints & Outcomes
//!
//! - Enforces `#![forbid(unsafe_code)]` across the entire test suite.
//! - Verifies zero `OnceQueues` UAF on pending in-place swaps, interleaved `for_each` + standalone
//!   `CmdBuf` writes, deferred `Startup` batch rollback without entity leaks, and topology-changing
//!   reload `Startup` suppression.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use std::ops::{Deref, DerefMut};
use std::time::{Duration, Instant};

use bevy::asset::{AssetEvent, AssetServer, Handle};
use bevy::ecs::message::Messages;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::{Assets, ChildOf, Time, Transform, World};
use bevy::time::Fixed;
use kalpa_runtime::{
    BlobAsset, DEFAULT_MOD_HEAP_LIMIT, DynamicStates, FrameTime, KalpaDespawnOnExit,
    KalpaModuleAsset, KalpaWorldExt, KratuAssetRegistry, KratuLoadError, LightParams, MeshSource,
    ModId, ShaderUniforms, SurfaceAssets, SurfaceParams, build_host_schema, host_api_syms,
};

use common::{TempAssetDir, TestApp, assert_approx_f32};

/// Ergonomic `.kratu` JIT integration-test driver wrapping [`TestApp`].
struct KratuHarness {
    inner: TestApp,
}

impl Deref for KratuHarness {
    type Target = TestApp;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for KratuHarness {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl KratuHarness {
    /// Creates a headless Kratu test harness without filesystem `AssetPlugin`.
    fn new() -> Self {
        Self {
            inner: TestApp::minimal(),
        }
    }

    /// Creates a headless Kratu test harness backed by `AssetPlugin` rooted at `dir`.
    fn with_assets(dir: &TempAssetDir) -> Self {
        Self {
            inner: TestApp::with_asset_dir(dir.path()),
        }
    }

    /// Compiles and loads `src` via [`KalpaWorldExt::reload_kratu_source`], panicking on failure.
    fn load_source(&mut self, src: &str, file_name: &str) -> ModId {
        self.try_load_source(src, file_name)
            .unwrap_or_else(|e| panic!("failed to load `{file_name}`: {e}"))
    }

    /// Compiles and loads `src` via [`KalpaWorldExt::reload_kratu_source`], returning any error.
    fn try_load_source(&mut self, src: &str, file_name: &str) -> Result<ModId, KratuLoadError> {
        self.world_mut()
            .reload_kratu_source(src, file_name, DEFAULT_MOD_HEAP_LIMIT)
    }

    /// Parses, analyzes (requiring zero warnings), JIT-compiles, and loads `src` with optional
    /// host schema/symbol extensions, returning `(ModId, elapsed_ms)`.
    fn compile_and_load_timed(
        &mut self,
        src: &str,
        name: &str,
        extra_schema: impl FnOnce(&mut kratu::HostSchema),
        extra_syms: &[(&'static str, *const u8)],
    ) -> (ModId, f64) {
        let mut schema = build_host_schema(self.world());
        extra_schema(&mut schema);
        let mut syms = host_api_syms();
        syms.extend_from_slice(extra_syms);

        let t0 = Instant::now();
        let parsed = kratu::parse(src);
        assert!(
            parsed.diagnostics.is_empty(),
            "{name} parse diagnostics: {:?}",
            parsed.diagnostics
        );
        let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)
            .unwrap_or_else(|e| panic!("{name} sema failed: {e:#?}"));
        assert!(
            warnings.iter().all(|w| w.code == "W0105"),
            "{name} non-W0105 warnings: {warnings:#?}"
        );
        let compiled = kratu::compile_jit(&mir, &syms)
            .unwrap_or_else(|e| panic!("{name} compile_jit failed: {e}"));
        let mod_id = self
            .world_mut()
            .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
            .unwrap_or_else(|e| panic!("{name} load_compiled_kratu failed: {e}"));
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("[kratu_e2e] {name}: compile+load = {ms:.3} ms");
        (mod_id, ms)
    }

    /// Clones Bevy's [`AssetServer`] from the test world.
    fn asset_server(&self) -> AssetServer {
        self.world().resource::<AssetServer>().clone()
    }

    /// Borrows [`KratuAssetRegistry`] from the test world.
    fn registry(&self) -> &KratuAssetRegistry {
        self.world().resource::<KratuAssetRegistry>()
    }

    /// Runs `update()` in a bounded loop (up to 100 iterations, 5 ms pause) until `ready(world)`
    /// becomes `true` so async `AssetServer` background loads settle deterministically.
    fn spin_until(&mut self, mut ready: impl FnMut(&World) -> bool) {
        for _ in 0..100 {
            self.update();
            if ready(self.world()) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Emits a synthetic `AssetEvent<KalpaModuleAsset>` into Bevy's message queue.
    fn write_asset_event(&mut self, event: AssetEvent<KalpaModuleAsset>) {
        self.world_mut()
            .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
            .write(event);
    }

    /// Replaces the in-memory source of an existing [`KalpaModuleAsset`] without emitting an event.
    fn set_asset_source(&mut self, handle: &Handle<KalpaModuleAsset>, source: impl Into<String>) {
        self.world_mut()
            .resource_mut::<Assets<KalpaModuleAsset>>()
            .get_mut(handle)
            .expect("KalpaModuleAsset mut")
            .source = source.into();
    }

    /// Replaces an asset's source and emits `AssetEvent::Modified` to trigger a cascade reload.
    fn edit_asset_and_notify(
        &mut self,
        handle: &Handle<KalpaModuleAsset>,
        source: impl Into<String>,
    ) {
        self.set_asset_source(handle, source);
        self.write_asset_event(AssetEvent::Modified { id: handle.id() });
    }
}

/// Builds a two-system `test::mover` script parameterized by per-tick `x` and `steps` deltas.
fn mover_script(dx: &str, dsteps: &str) -> String {
    format!(
        r#"
module test::mover;
extern component Transform, EntityName;

component StepTag {{
    steps: u32 = 0,
}}

sys spawn_mover {{
    spawn {{
        EntityName("mover"),
        StepTag {{ steps: 10 }},
        Transform {{ translation: vec3(1.0, 2.0, 3.0) }},
    }};
}}

sys advance {{
    query(tf: &mut Transform, st: &mut StepTag)
        .update(|c| {{
            c.tf.translation.x += {dx};
            c.st.steps += {dsteps};
        }});
}}

schedule Startup {{ spawn_mover }}
schedule FixedUpdate {{ advance }}
"#
    )
}

/// Builds a `test::once_uaf` script whose `once` system adds `delta` to `once_uaf_box.x`.
fn once_uaf_script(delta: &str) -> String {
    format!(
        r#"
module test::once_uaf;
extern component Transform, EntityName;

sys setup {{
    spawn {{
        EntityName("once_uaf_box"),
        Transform {{ translation: vec3(0.0, 0.0, 0.0) }},
    }};
}}

sys once_step {{
    query(tf: &mut Transform).update(|c| {{
        c.tf.translation.x += {delta};
    }});
}}

schedule Startup {{ setup }}
schedule FixedUpdate {{ once once_step }}
"#
    )
}

/// **In-place hot-swap preserves entity state and `ModId` when schedule topology is unchanged.**
///
/// Why it matters: Editing system math during live development should swap only the compiled
/// function pointer (`SystemEntryFn`) without rebuilding Bevy's schedule or re-running `Startup`.
///
/// Flow:
/// 1. Compile and load `mover_v1` (`x += 1.0`), run `update()` + `FixedUpdate`, verify `x == 2.0`.
/// 2. Hot-swap `mover_v2` (`x += 10.0`) with identical system/query topology -> verify `id1 == id2`.
/// 3. Run `update()` + `FixedUpdate` -> verify no duplicate entity spawned and `x` advances `2.0 -> 12.0`.
#[test]
fn live_compile_load_tick_and_hot_swap_preserves_state() {
    let mut app = KratuHarness::new();

    let v1 = mover_script("1.0", "1");
    let (id1, ms1) = app.compile_and_load_timed(&v1, "mover_v1", |_| {}, &[]);
    assert!(
        ms1 < 15.0 || cfg!(debug_assertions),
        "compile took {ms1} ms"
    );

    app.update();
    app.run_fixed();

    let e = app.expect_entity("mover");
    assert_approx_f32(app.translation(e).x, 2.0, "v1 advance");

    // Hot-swap with unchanged topology: +10.0 per tick instead of +1.0, preserving existing state.
    let v2 = mover_script("10.0", "2");
    let (id2, _ms2) = app.compile_and_load_timed(&v2, "mover_v2", |_| {}, &[]);
    assert_eq!(id1, id2, "unchanged topology should hot-swap in-place");

    app.update();
    app.run_fixed();

    // Must NOT respawn a second mover; `x` advances from 2.0 -> 12.0.
    assert_approx_f32(app.translation(e).x, 12.0, "v2 hot-swapped advance");
}

/// **Compile-before-swap preserves the last-known-good (LKG) module on syntax and sema errors.**
///
/// Why it matters: Saving a half-typed `.kratu` file must surface compiler diagnostics cleanly
/// without halting or corrupting the live game world.
///
/// Flow:
/// 1. Load a valid LKG script incrementing `lkg_box.y += 1.0`, tick once (`y == 1.0`).
/// 2. Attempt reload with a syntax error -> expect `Err(KratuLoadError::Diagnostics(_))`.
/// 3. Attempt reload with a sema error (mutating read-only `GlobalTransform`) -> expect
///    `Err(KratuLoadError::Diagnostics(_))`.
/// 4. Run `FixedUpdate` again -> verify the original LKG system still runs (`y == 2.0`).
#[test]
fn syntax_and_sema_error_rollback_preserves_lkg() {
    let mut app = KratuHarness::new();

    let lkg = r#"
module test::lkg;
extern component Transform, EntityName;

sys init {
    spawn {
        EntityName("lkg_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys tick {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.y += 1.0;
    });
}

schedule Startup { init }
schedule FixedUpdate { tick }
"#;

    let _id = app.load_source(lkg, "lkg.kratu");
    app.update();
    app.run_fixed();

    let e = app.expect_entity("lkg_box");
    assert_approx_f32(app.translation(e).y, 1.0, "LKG initial tick");

    // Syntax error -> rejected cleanly, LKG keeps running.
    let syntax_err = "module test::lkg; sys broken { let x = ; }";
    assert!(matches!(
        app.try_load_source(syntax_err, "lkg.kratu"),
        Err(KratuLoadError::Diagnostics(_))
    ));

    // Sema error (mutable borrow on read-only GlobalTransform) -> rejected cleanly, LKG keeps running.
    let sema_err = r#"
module test::lkg;
extern component GlobalTransform;
sys bad {
    query(gt: &mut GlobalTransform).update(|c| {});
}
schedule FixedUpdate { bad }
"#;
    assert!(matches!(
        app.try_load_source(sema_err, "lkg.kratu"),
        Err(KratuLoadError::Diagnostics(_))
    ));

    app.run_fixed();
    assert_approx_f32(
        app.translation(e).y,
        2.0,
        "LKG system must continue executing after failed reloads",
    );
}

/// **`once` scripts execute exactly once on load and re-fire on demand via `trigger_once_systems`.**
///
/// Why it matters: One-shot inspection/migration scripts (`schedule FixedUpdate { once ... }`)
/// power live console checks and the sandbox's `O` hotkey without adding permanent schedule cost.
///
/// Flow:
/// 1. Load a script with `once bump_once(time: &FrameTime)` that asserts on `FrameTime` and query
///    count, increments `once_target.x += 1.0`, and logs via `info!`.
/// 2. Tick 1 (`update` + `FixedUpdate`): verify `x == 1.0`.
/// 3. Tick 2 (`FixedUpdate`): verify `once` does NOT auto-repeat (`x` remains `1.0`).
/// 4. Call `trigger_once_systems()` (returns `1`) and run `FixedUpdate`: verify `x == 2.0`.
#[test]
fn once_script_with_queries_resources_and_assert_plus_trigger_once() {
    let mut app = KratuHarness::new();

    let src = r#"
module test::once_check;
extern resource FrameTime;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("once_target"),
        Transform { translation: vec3(0.0, 5.0, 0.0) },
    };
}

sys bump_once(time: &FrameTime) {
    let dt_ok = time.fixed_dt >= 0.0;
    assert!(dt_ok, "fixed_dt must be non-negative");
    let count = query(e: Entity, tf: &mut Transform)
        .update(|c| {
            c.tf.translation.x += 1.0;
        });
    assert!(count == 1, "expected exactly 1 entity");
    info!("once bumped {} entity", count);
}

schedule Startup { setup }
schedule FixedUpdate { once bump_once }
"#;

    app.load_source(src, "once_check.kratu");

    // Tick 1: Startup spawns once_target; FixedUpdate runs `once bump_once` once.
    app.update();
    app.run_fixed();
    let e = app.expect_entity("once_target");
    assert_approx_f32(app.translation(e).x, 1.0, "first once run");

    // Tick 2: `once` does NOT auto-repeat.
    app.run_fixed();
    assert_approx_f32(app.translation(e).x, 1.0, "once must not repeat");

    // Re-trigger via `O`-hotkey helper (`trigger_once_systems`): runs once again on next FixedUpdate.
    assert_eq!(app.world_mut().trigger_once_systems(), 1);
    app.run_fixed();
    assert_approx_f32(app.translation(e).x, 2.0, "re-triggered once run");
}

/// **Unloading a Kratu JIT module disarms systems, frees JIT pages at flush, and keeps POD entities.**
///
/// Why it matters: Confirms the mandatory safe-point eviction sequence (disarm systems -> drop
/// `ModHeap` -> `JITModule::free_memory`) leaves surviving Bevy POD entities untouched.
///
/// Flow:
/// 1. Load `unloadable.kratu`, run `update()` + `FixedUpdate` -> `survivor.x` advances `3.0 -> 4.0`.
/// 2. Call `unload_mod(mod_id)` and run `ModLifecycleFlush`.
/// 3. Run `FixedUpdate` -> verify `step` no longer runs and `survivor.x` remains `4.0`.
#[test]
fn unload_mod_evicts_at_mod_lifecycle_flush_and_frees_jit_memory() {
    let mut app = KratuHarness::new();

    let src = r#"
module test::unloadable;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("survivor"),
        Transform { translation: vec3(3.0, 0.0, 0.0) },
    };
}

sys step {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 1.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;

    let mod_id = app.load_source(src, "unloadable.kratu");

    app.update();
    app.run_fixed();
    let e = app.expect_entity("survivor");
    assert_approx_f32(app.translation(e).x, 4.0, "before unload");

    app.world_mut().unload_mod(mod_id).expect("unload_mod");
    app.run_flush();

    // System no longer runs, and POD survivor entity remains intact.
    app.run_fixed();
    assert_approx_f32(app.translation(e).x, 4.0, "after unload + flush");
}

/// **AssetServer `.kratu` DAG cascade, `.blob` loading, in-place swap, and live edit LKG rollback.**
///
/// Why it matters: Exercises the full `KalpaModuleLoader` + `BlobAssetLoader` + `ModLifecycleFlush`
/// pipeline end-to-end with real files on disk.
///
/// Flow:
/// 1. Write `dep.kratu`, `main.kratu` (`use demo::dep;`), and `data.blob` to a temp asset dir.
/// 2. Load `main.kratu` and `data.blob` via Bevy `AssetServer` and spin until both settle.
/// 3. Verify `BlobAsset` bytes, `main.kratu`'s discovered import/dependency handle, and initial
///    `FixedUpdate` execution (`dag_cube.x == 2.0`).
/// 4. Emit `AssetEvent::Modified` on `dep.kratu` -> verify cascade hot-swaps `main.kratu` in-place
///    with identical `ModId`.
/// 5. Inject a syntax error into `main.kratu` and emit `AssetEvent::Modified` -> verify LKG stays
///    active and `FixedUpdate` still advances `dag_cube.x` to `4.0`.
#[test]
fn kalpa_module_asset_dag_cascade_and_blob_asset_and_lkg_rollback() {
    let tmp = TempAssetDir::new("dag");
    tmp.write("dep.kratu", "module demo::dep;\n");
    tmp.write(
        "main.kratu",
        r#"
module demo::main;
use demo::dep;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("dag_cube"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys move_it {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 2.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { move_it }
"#,
    );
    tmp.write("data.blob", [1u8, 2, 3, 4]);

    let mut app = KratuHarness::with_assets(&tmp);
    let server = app.asset_server();
    let main_handle = server.load::<KalpaModuleAsset>("main.kratu");
    let blob_handle = server.load::<BlobAsset>("data.blob");

    // Spin until AssetServer finishes async load and ModLifecycleFlush commits `main.kratu`.
    app.spin_until(|w| {
        !w.resource::<KratuAssetRegistry>().is_empty()
            && w.resource::<Assets<BlobAsset>>()
                .get(&blob_handle)
                .is_some()
    });

    assert_eq!(
        app.world()
            .resource::<Assets<BlobAsset>>()
            .get(&blob_handle)
            .expect("BlobAsset loaded")
            .bytes,
        vec![1, 2, 3, 4]
    );
    let main_asset = app
        .world()
        .resource::<Assets<KalpaModuleAsset>>()
        .get(&main_handle)
        .expect("main.kratu asset");
    assert_eq!(main_asset.imports, vec!["demo::dep".to_owned()]);
    assert_eq!(main_asset.dependencies.len(), 1);
    let dep_id = main_asset.dependencies[0].id();

    app.run_fixed();
    let cube = app.expect_entity("dag_cube");
    assert_approx_f32(app.translation(cube).x, 2.0, "initial move_it");

    // Edit dependency `dep.kratu` -> cascades to `main.kratu` in-place at ModLifecycleFlush.
    let prev_mod_id = app
        .registry()
        .mod_id_for(main_handle.id())
        .expect("main mod_id");
    app.write_asset_event(AssetEvent::Modified { id: dep_id });
    app.update();
    assert_eq!(
        app.registry().mod_id_for(main_handle.id()),
        Some(prev_mod_id),
        "cascade reload on unchanged topology hot-swaps in-place"
    );

    // Break `main.kratu` source -> logs `diag.render`, keeps LKG running.
    app.edit_asset_and_notify(&main_handle, "module demo::main; sys broken { let x = ; }");
    app.update();
    app.run_fixed();
    assert_approx_f32(
        app.translation(cube).x,
        4.0,
        "LKG must keep running when live asset edit fails compilation",
    );
}

/// **Live execution of the real `examples/sandbox/assets/scripts/cube.kratu` script.**
///
/// Why it matters: Regression guard ensuring the flagship sandbox script compiles with zero
/// warnings, spawns its hero cube + child orbit light + 12 `SpawnBatch` pillars, animates
/// `Transform` via `host_quat_from_euler`, and re-triggers `verify_scene` cleanly via `O`.
///
/// Flow:
/// 1. Run one initial `update()` to simulate `Startup` already having completed before async load.
/// 2. Compile & load `cube.kratu`, insert 60 Hz `Time<Fixed>`, and run `update()` + `FixedUpdate`.
/// 3. Verify `hero_cube` mesh/shader assets, `orbit_light` `ChildOf(hero_cube)` + `LightParams`,
///    non-identity hero rotation, 12 spawned pillars, and `trigger_once_systems() == 1`.
#[test]
fn sandbox_cube_kratu_live_execution() {
    let mut app = KratuHarness::new();
    // Simulate Startup already having run (async AssetServer load case).
    app.update();

    let cube_src = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
    let (_mod_id, ms) = app.compile_and_load_timed(cube_src, "sandbox_cube", |_| {}, &[]);
    assert!(ms < 15.0 || cfg!(debug_assertions), "compile took {ms} ms");

    // Advance FixedTime and run main update + FixedUpdate.
    app.world_mut()
        .insert_resource(Time::<Fixed>::from_hz(60.0));
    app.update();
    app.run_fixed();

    let hero = app.expect_entity("hero_cube");
    let light = app.expect_entity("orbit_light");
    assert_eq!(
        app.world().get::<ChildOf>(light).map(ChildOf::parent),
        Some(hero)
    );
    assert!(app.world().get::<LightParams>(light).is_some());

    let mesh = app.world().get::<MeshSource>(hero).expect("MeshSource");
    assert_eq!(mesh.kind, 0);
    assert_eq!(mesh.dims, [1.0, 1.0, 1.0, 0.0]);
    let assets = app
        .world()
        .get::<SurfaceAssets>(hero)
        .expect("SurfaceAssets");
    assert_eq!(assets.frag_shader.as_str(), "shaders/hologram.wesl");

    // Verify `orbit_cubes` wrote Transform.translation & rotation (`host_quat_from_euler`).
    let tf = *app.world().get::<Transform>(hero).expect("Transform");
    assert!((tf.translation.y - 1.35).abs() < 0.5);
    assert_ne!(tf.rotation, bevy::math::Quat::IDENTITY);

    // Verify `Pillar` count (12 spawned via SpawnBatch).
    let pillar_count = {
        let world = app.world_mut();
        let mut q = world.query::<(&MeshSource, &SurfaceParams)>();
        q.iter(world)
            .filter(|(m, _)| m.kind == 0 && m.dims == [0.5, 1.0, 0.5, 0.0])
            .count()
    };
    assert_eq!(pillar_count, 12);

    // Verify `O` hotkey re-triggers `verify_scene` cleanly.
    assert_eq!(app.world_mut().trigger_once_systems(), 1);
    app.run_fixed();
}

/// **States, substates, FSM, `@sparse` components, observers, messages, and `ChildOf`.**
///
/// Why it matters: End-to-end verification of Kratu's gameplay/ECS feature matrix working together
/// inside a single live module, plus dynamic `ChildOf` relation linking/unlinking.
///
/// Flow:
/// 1. Load `demo::arena`, press `KeyCode::Enter` to transition `MatchState::Ready -> Active` (which
///    activates `WavePhase::Fighting`, spawns `arena_boss` + 4 `Raider`s, and links `TargetOf` via
///    `on add<Raider>`).
/// 2. Run `FixedUpdate` twice so `AiState` transitions `Idle -> Chase -> Attack`, triggering
///    `Damaged` observers against `arena_boss`'s `@sparse Shield` + `Health`.
/// 3. In a second harness, verify `add_relation<ChildOf>` and `remove_relation<ChildOf>` round-trip.
/// 4. Exit `MatchState::Active` in the arena harness and assert `DespawnOnExit` despawns `arena_boss`.
#[test]
fn combat_arena_states_fsm_observers_and_child_of_live_execution() {
    let mut app = KratuHarness::new();

    let combat_arena_src = r#"
module demo::arena;

extern resource FrameTime, InputSnapshot;
extern component Transform, EntityName, DespawnOnExit;

state MatchState { @default Ready, Active }
substate WavePhase of MatchState::Active { @default Fighting }

tag Raider, Defeated;
relation TargetOf;

component Health { current: f32 = 100.0, max: f32 = 100.0 }
@sparse component Shield { points: f32 = 30.0 }
component TargetPos { pos: vec3 = vec3::ZERO }
component AttackCooldown { remaining: f32 = 0.0 }
resource ArenaScore { points: i32 = 0, eliminations: u32 = 0 }

entity event Damaged { amount: f32 }
message ScoreDelta { points: i32 }

fsm AiState for entity require(Transform, Health)
    query(tf: &Transform, target: &TargetPos, rel: ?&TargetOf, cd: ?&AttackCooldown)
{
    @default Idle,
    Chase,
    Attack,

    transition Idle -> Chase
        when |c| length(c.target.pos - c.tf.translation) < 12.0;

    transition Chase -> Attack
        when |c| length(c.target.pos - c.tf.translation) < 2.2
        do |c| {
            if let Some(r) = c.rel {
                trigger(r.target, Damaged { amount: 15.0 });
            }
            insert(c.entity, { AttackCooldown { remaining: 0.75 } });
        };

    transition Attack -> Idle
        when |c| if let Some(timer) = c.cd { timer.remaining <= 0.0 } else { true };
}

sys spawn_wave {
    spawn {
        EntityName("arena_boss"),
        DespawnOnExit(MatchState::Active),
        Transform { translation: vec3::ZERO },
        Health { current: 250.0, max: 250.0 },
        Shield { points: 40.0 },
    };
    spawn_batch(0..4, |i| {
        Raider,
        DespawnOnExit(MatchState::Active),
        AiState::Idle,
        TargetPos { pos: vec3::ZERO },
        Transform { translation: vec3((i as f32) * 0.5, 0.0, 1.5) },
        Health { current: 40.0, max: 40.0 },
    });
}

on add<Raider>(raider: Entity) {
    query(boss: Entity).named("arena_boss").for_each(|c| {
        add_relation<TargetOf>(raider, c.boss);
    });
}

sys begin_match(input: &InputSnapshot) {
    if input.just_pressed(Key::Enter) {
        set_state(MatchState::Active);
    }
}

sys tick_cooldowns(time: &FrameTime) {
    let dt = time.fixed_dt;
    query(cd: &mut AttackCooldown)
        .filter(|c| c.cd.remaining > 0.0)
        .update(|c| { c.cd.remaining = max(0.0, c.cd.remaining - dt); });
}

on Damaged(ev, target: Entity) {
    query(hp: &mut Health, sh: ?&mut Shield)
        .entity(target)
        .update(|c| {
            let mut dmg = ev.amount;
            if let Some(shield) = c.sh {
                if dmg > 0.0 && shield.points > 0.0 {
                    let absorbed = min(shield.points, dmg);
                    shield.points -= absorbed;
                    dmg -= absorbed;
                    if shield.points <= 0.0 {
                        remove<Shield>(target);
                    }
                }
            }
            if dmg > 0.0 {
                c.hp.current = max(0.0, c.hp.current - dmg);
                if c.hp.current <= 0.0 {
                    insert(target, { Defeated });
                }
            }
        });
}

on remove<Shield>(target: Entity) {
    info!("Shield shattered on entity {}", target);
}

sys reap_defeated(score: &mut ArenaScore) {
    let removed = query(e: Entity)
        .with<Raider>()
        .with<Defeated>()
        .for_each(|c| {
            send(ScoreDelta { points: 50 });
            despawn(c.e);
        });
    if removed > 0 {
        score.eliminations += removed as u32;
    }
}

sys tally_scores(score: &mut ArenaScore) {
    let delta = messages<ScoreDelta>().reduce(0, |acc, m| acc + m.points);
    if delta != 0 {
        score.points += delta;
        info!("Score updated: {}", score.points);
    }
}

schedule OnEnter(MatchState::Active) { spawn_wave }
schedule Update when in_state(MatchState::Ready) { begin_match }
schedule FixedUpdate when in_state(WavePhase::Fighting) {
    chain CombatTick {
        tick_cooldowns,
        AiState,
        reap_defeated,
        tally_scores,
    }
}
"#;

    let _id = app.compile_and_load_timed(combat_arena_src, "combat_arena", |_| {}, &[]);

    // Tick 1: enters Ready state.
    app.update();
    // Press Enter to transition Ready -> Active (and WavePhase::Fighting).
    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(KeyCode::Enter);
    app.world_mut().insert_resource(keys);
    app.update(); // PreUpdate refreshes InputSnapshot, Update runs begin_match (SetState Active).
    app.update(); // StateTransition enters Active -> spawn_wave -> on add<Raider> adds TargetOf.

    assert!(app.find_entity("arena_boss").is_some());

    // Run CombatTick chain steps so Raiders transition Idle -> Chase -> Attack, triggering 4*15 = 60 dmg
    // against boss's 40 Shield + 250 Health (shattering Shield).
    app.world_mut().resource_mut::<FrameTime>().fixed_dt = 0.8;
    app.run_fixed(); // Idle -> Chase
    app.run_fixed(); // Chase -> Attack (triggers Damaged x 4 -> 60 dmg)

    let boss = app.expect_entity("arena_boss");

    // Verify `add_relation<ChildOf>` and `remove_relation<ChildOf>` round-trip.
    let child_rel_src = r#"
module test::child_rel;
extern component ChildOf, EntityName;

sys make_tree {
    spawn { EntityName("p"), };
    spawn { EntityName("c"), };
}

sys link_tree {
    let mut parent: Option<Entity> = None;
    query(e: Entity).named("p").for_each(|x| { parent = Some(x.e); });
    if let Some(p) = parent {
        query(e: Entity).named("c").for_each(|x| {
            add_relation<ChildOf>(x.e, p);
        });
    }
}

sys verify_and_unlink {
    let seen = query(e: Entity, ch: &ChildOf).count();
    assert!(seen == 1, "expected 1 ChildOf entity");
    query(e: Entity, ch: &ChildOf).for_each(|x| {
        remove_relation<ChildOf>(x.e, x.ch.parent);
    });
}

schedule Startup { make_tree }
schedule Update { once link_tree }
schedule FixedUpdate { once verify_and_unlink }
"#;
    let mut app2 = KratuHarness::new();
    app2.load_source(child_rel_src, "child_rel.kratu");
    app2.update();
    let p = app2.expect_entity("p");
    let c = app2.expect_entity("c");
    assert_eq!(app2.world().get::<ChildOf>(c).map(ChildOf::parent), Some(p));
    app2.run_fixed();
    assert!(app2.world().get::<ChildOf>(c).is_none());

    // Test DespawnOnExit by exiting MatchState::Active via dynamic state handle.
    let match_state_h = app
        .world()
        .get::<KalpaDespawnOnExit>(boss)
        .expect("DespawnOnExit on boss")
        .state;
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(match_state_h, 0, false);
    app.update();
    assert!(
        app.find_entity("arena_boss").is_none(),
        "DespawnOnExit must despawn arena_boss when exiting MatchState::Active"
    );
}

/// Deterministic direct-linked `extern fn` leaf symbol used by the hologram field test (`noise::fbm3`).
extern "C" fn test_fbm3(px: f32, _py: f32, pz: f32, octaves: u32) -> f32 {
    (px + pz) * 0.1 + (octaves as f32) * 0.25
}

/// **`@par` parallel chunk iteration, `once(pre)`, `extern sys`, and direct-linked `extern fn`.**
///
/// Why it matters: Validates Cranelift JIT direct-linking of host pure leaf functions (`noise::fbm3`),
/// `require(...)` components, `once(pre)` anchor ordering, and parallel `FOR_EACH_PAR` chunk
/// execution across 64 hologram tile entities.
///
/// Flow:
/// 1. Register `noise::fbm3` and `host::sync_bounds` in `HostSchema` and bind `test_fbm3`.
/// 2. Load `demo::hologram_field`, run `update()` + `FixedUpdate`.
/// 3. Verify all 64 tiles spawned and `animate_field` wrote non-zero `Transform.y` and
///    `ShaderUniforms.params[0][3] == 1.25`.
#[test]
fn parallel_hologram_field_with_extern_fn_live_execution() {
    let mut app = KratuHarness::new();

    let hologram_field_src = r#"
module demo::hologram_field;

extern resource FrameTime, InputSnapshot;
extern component Transform, SurfaceParams, ShaderUniforms, SurfaceAssets, MeshSource;
extern sys host::sync_bounds;
extern fn noise::fbm3(p: vec3, octaves: u32) -> f32;

tag HoloTile;

component TileSeed require(Transform, SurfaceParams, ShaderUniforms) {
    phase: f32 = 0.0,
}

resource FieldTuning {
    frequency: f32 = 0.35,
    height_scale: f32 = 1.25,
    frozen: bool = false,
}

sys spawn_grid {
    spawn_batch(0..64, |i| {
        HoloTile,
        TileSeed { phase: (i as f32) * 0.17 },
        Transform { translation: vec3((i % 8) as f32 * 1.1 - 3.85, 0.0, (i / 8) as f32 * 1.1 - 3.85) },
        MeshSource { kind: 0, dims: vec4(0.45, 0.15, 0.45, 0.0) },
        SurfaceParams { base_color: vec4(0.2, 0.85, 1.0, 1.0), metallic: 0.2, roughness: 0.2 },
        ShaderUniforms {},
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    });
}

sys toggle_freeze(input: &InputSnapshot, tuning: &mut FieldTuning) {
    if input.just_pressed(Key::F) {
        tuning.frozen = !tuning.frozen;
        info!("Hologram field frozen = {}", tuning.frozen);
    }
}

@par
sys animate_field(time: &FrameTime, tuning: &FieldTuning) {
    if tuning.frozen {
        return;
    }
    let t = time.elapsed as f32;
    let freq = tuning.frequency;
    let amp = tuning.height_scale;

    query(seed: &TileSeed, tf: &mut Transform, uni: &mut ShaderUniforms)
        .with<HoloTile>()
        .update(|c| {
            let sample_p = vec3(c.tf.translation.x * freq, t * 0.45 + c.seed.phase, c.tf.translation.z * freq);
            let h = noise::fbm3(sample_p, 4_u32);
            c.tf.translation.y = h * amp;
            c.uni.params[0] = vec4(t, h, c.seed.phase, amp);
        });
}

sys reset_heights {
    let n = query(tf: &mut Transform)
        .with<HoloTile>()
        .update(|c| { c.tf.translation.y = 0.0; });
    info!("Reset {} hologram tiles via OncePre", n);
}

schedule Startup { spawn_grid }
schedule Update { toggle_freeze }
schedule FixedUpdate {
    once(pre) reset_heights,
    chain FieldUpdate {
        animate_field,
        host::sync_bounds,
    }
}
"#;

    let _id = app.compile_and_load_timed(
        hologram_field_src,
        "hologram_field",
        |schema| {
            schema.extern_fns.push(kratu::HostFnSig {
                path: "noise::fbm3".to_owned(),
                symbol: "noise_fbm3".to_owned(),
                params: vec![kratu::mir::MirType::Vec3, kratu::mir::MirType::U32],
                ret: kratu::mir::MirType::F32,
                ..kratu::HostFnSig::default()
            });
            schema.extern_systems.push("host::sync_bounds".to_owned());
        },
        &[("noise_fbm3", test_fbm3 as *const u8)],
    );

    app.update();
    app.run_fixed();

    let tiles: Vec<(Transform, ShaderUniforms)> = {
        let world = app.world_mut();
        let mut q = world.query::<(&Transform, &ShaderUniforms, &MeshSource)>();
        q.iter(world)
            .filter(|(_, _, m)| m.dims == [0.45, 0.15, 0.45, 0.0])
            .map(|(tf, u, _)| (*tf, *u))
            .collect()
    };
    assert_eq!(tiles.len(), 64);
    assert!(
        tiles
            .iter()
            .any(|(tf, u)| tf.translation.y.abs() > 0.01 && u.params[0][3] == 1.25),
        "animate_field must invoke noise::fbm3 and write Transform.y + ShaderUniforms"
    );
}

/// **In-place hot-swap while `OnceQueues` holds a pending entry avoids UAF and runs the new code.**
///
/// Why it matters: When an in-place swap frees the old `JITModule` pages before `FixedUpdate`
/// drains pending `once` entries, any stale raw function pointer in `OnceQueues` would SIGSEGV.
///
/// Flow:
/// 1. Load `v1` (`once_step` adds `+1.0`) and run `update()` (so `Startup` runs, but `FixedUpdate`
///    has NOT yet drained `OnceQueues`).
/// 2. In-place hot-swap `v2` (`+100.0`, asserting `id1 == id2`) and run `FixedUpdate` -> verify
///    no crash and `x == 100.0` (only `v2` executed).
/// 3. Call `trigger_once_systems()`, immediately hot-swap `v3` (`+1000.0`, `id2 == id3`), and run
///    `FixedUpdate` -> verify `x == 1100.0`.
#[test]
fn inplace_hotswap_with_pending_once_queue_avoids_uaf_and_runs_new_once() {
    let mut app = KratuHarness::new();

    let v1 = once_uaf_script("1.0");
    let id1 = app.load_source(&v1, "once_uaf_v1.kratu");

    // Startup runs and spawns entity, but FixedUpdate has NOT drained OnceQueues yet.
    app.update();
    let e = app.expect_entity("once_uaf_box");

    // In-place hot-swap while v1's OnceEntry is still pending in OnceQueues.
    let v2 = once_uaf_script("100.0");
    let id2 = app.load_source(&v2, "once_uaf_v2.kratu");
    assert_eq!(id1, id2, "same topology must hot-swap in-place");

    // Draining FixedUpdate must NOT UAF on freed v1 JIT pages, and must run only v2 (+100.0).
    app.run_fixed();
    assert_approx_f32(
        app.translation(e).x,
        100.0,
        "expected only v2 once_step (+100.0)",
    );

    // Repeat with explicit `trigger_once_systems()` followed by in-place hot-swap before drain.
    assert_eq!(app.world_mut().trigger_once_systems(), 1);
    let v3 = once_uaf_script("1000.0");
    let id3 = app.load_source(&v3, "once_uaf_v3.kratu");
    assert_eq!(id2, id3);

    app.run_fixed();
    assert_approx_f32(
        app.translation(e).x,
        1100.0,
        "expected v3 once_step (+1000.0) after v2 (+100.0)",
    );
}

/// **Interleaving `for_each` and standalone `CmdBuf` writes in one system preserves every command.**
///
/// Why it matters: Commands emitted inside a Slot 2 `for_each` worker context and standalone
/// system-level `spawn` commands must append into preserved slab lists rather than overwriting each
/// other's buffer cursor.
///
/// Flow:
/// 1. Run `mixed_cmds` which alternates: `for_each` (`insert` x=77) -> standalone `spawn` (`after_spawn`)
///    -> `for_each` (`insert` x=77, y=88) -> standalone `spawn` (`second_after_spawn`).
/// 2. Verify all four deferred mutations took effect cleanly after `FixedUpdate`.
#[test]
fn interleaved_foreach_and_standalone_cmdbuf_preserves_all_commands() {
    let mut app = KratuHarness::new();

    let src = r#"
module test::interleaved_cmds;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("target"),
        Transform { translation: vec3(1.0, 0.0, 0.0) },
    };
}

sys mixed_cmds {
    query(e: Entity).named("target").for_each(|c| {
        insert(c.e, { Transform { translation: vec3(77.0, 0.0, 0.0) } });
    });
    spawn {
        EntityName("after_spawn"),
        Transform { translation: vec3(5.0, 0.0, 0.0) },
    };
    query(e: Entity).named("target").for_each(|c| {
        insert(c.e, { Transform { translation: vec3(77.0, 88.0, 0.0) } });
    });
    spawn {
        EntityName("second_after_spawn"),
        Transform { translation: vec3(9.0, 0.0, 0.0) },
    };
}

schedule Startup { setup }
schedule FixedUpdate { once mixed_cmds }
"#;

    app.load_source(src, "interleaved_cmds.kratu");

    app.update();
    app.run_fixed();

    let target = app.expect_entity("target");
    let after1 = app.expect_entity("after_spawn");
    let after2 = app.expect_entity("second_after_spawn");

    let target_pos = app.translation(target);
    assert!(
        (target_pos.x - 77.0).abs() < 1e-6 && (target_pos.y - 88.0).abs() < 1e-6,
        "for_each insert must not be clobbered by subsequent standalone CmdBuf; got {target_pos:?}"
    );
    assert_approx_f32(app.translation(after1).x, 5.0, "after_spawn.x");
    assert_approx_f32(app.translation(after2).x, 9.0, "second_after_spawn.x");
}

/// **Mid-batch `SchemaMismatch` during a 3-module DAG cascade rolls back upstream commits to LKG.**
///
/// Why it matters: When `plib -> pmain -> pafter` all compile cleanly in the compile-all step, but
/// `pmain` fails runtime loading during atomic commit (`SchemaMismatch` on resized `MainTag`),
/// `plib` MUST roll back to its previous LKG implementation instead of leaving a half-upgraded
/// module graph.
///
/// Flow:
/// 1. Load `plib` (`x += 1.0`), `pmain` (`use plib`, `MainTag`), and `pafter` (`use pmain`, `y += 1.0`).
/// 2. Edit `plib` to `x += 10.0` AND resize `MainTag` in `pmain`, then notify `plib` modified.
/// 3. Verify `plib` rolled back to `+1.0` (`x == 2.0`), `Startup` did not duplicate `plib_box`, and
///    `pafter` kept running (`y == 2.0`).
/// 4. Fix `pmain`'s schema while keeping `plib_v2` (`+10.0`) -> verify the recovered cascade commits
///    cleanly (`x == 12.0`).
#[test]
fn dag_cascade_schema_mismatch_mid_batch_rolls_back_upstream_to_lkg() {
    let tmp = TempAssetDir::new("dag_atomic_rollback");

    let plib_v1 = r#"
module demo::plib;
extern component Transform, EntityName;

sys setup_lib {
    spawn {
        EntityName("plib_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys tick_lib {
    query(tf: &mut Transform).named("plib_box").update(|c| {
        c.tf.translation.x += 1.0;
    });
}

schedule Startup { setup_lib }
schedule FixedUpdate { tick_lib }
"#;

    let pmain_v1 = r#"
module demo::pmain;
use demo::plib;
extern component Transform, EntityName;

component MainTag {
    val: f32 = 1.0,
}

sys setup_main {
    spawn {
        EntityName("pmain_box"),
        MainTag { val: 1.0 },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

schedule Startup { setup_main }
"#;

    let pafter_v1 = r#"
module demo::pafter;
use demo::pmain;
extern component Transform, EntityName;

sys tick_after {
    query(tf: &mut Transform).named("pmain_box").update(|c| {
        c.tf.translation.y += 1.0;
    });
}

schedule FixedUpdate { tick_after }
"#;

    tmp.write("plib.kratu", plib_v1);
    tmp.write("pmain.kratu", pmain_v1);
    tmp.write("pafter.kratu", pafter_v1);

    let mut app = KratuHarness::with_assets(&tmp);
    let server = app.asset_server();
    let plib_h = server.load::<KalpaModuleAsset>("plib.kratu");
    let pmain_h = server.load::<KalpaModuleAsset>("pmain.kratu");
    let pafter_h = server.load::<KalpaModuleAsset>("pafter.kratu");

    app.spin_until(|w| w.resource::<KratuAssetRegistry>().len() == 3);
    assert_eq!(app.registry().len(), 3);

    app.run_fixed();
    let plib_box = app.expect_entity("plib_box");
    let pmain_box = app.expect_entity("pmain_box");
    assert_approx_f32(app.translation(plib_box).x, 1.0, "plib v1 initial");
    assert_approx_f32(app.translation(pmain_box).y, 1.0, "pafter v1 initial");

    // Edit `plib.kratu` (+10.0) AND break `pmain.kratu` with a runtime SchemaMismatch (`MainTag` resized).
    // Both compile cleanly via `kratu`, so failure occurs mid-batch inside `load_compiled_kratu` on `pmain`.
    let plib_v2 = plib_v1.replace("c.tf.translation.x += 1.0;", "c.tf.translation.x += 10.0;");
    let pmain_schema_mismatch = pmain_v1.replace(
        "component MainTag {\n    val: f32 = 1.0,\n}",
        "component MainTag {\n    val: f32 = 1.0,\n    extra: f32 = 2.0,\n}",
    );
    app.set_asset_source(&plib_h, plib_v2);
    app.set_asset_source(&pmain_h, pmain_schema_mismatch);
    app.write_asset_event(AssetEvent::Modified { id: plib_h.id() });
    app.update();

    // Verify `plib` rolled back atomically to LKG (+1.0, NOT +10.0) and `Startup` was not re-run.
    assert_eq!(app.count_named("plib_box"), 1);
    app.run_fixed();
    assert_approx_f32(
        app.translation(plib_box).x,
        2.0,
        "upstream plib must roll back atomically to LKG (+1.0 -> 2.0)",
    );
    assert_approx_f32(app.translation(pmain_box).y, 2.0, "pafter LKG tick");

    // Restore `pmain.kratu` to matching schema and keep `plib_v2` (+10.0); cascade now succeeds cleanly.
    app.set_asset_source(&pmain_h, pmain_v1);
    app.write_asset_event(AssetEvent::Modified { id: plib_h.id() });
    let _ = &pafter_h;
    app.update();

    app.run_fixed();
    assert_approx_f32(
        app.translation(plib_box).x,
        12.0,
        "recovered cascade must apply plib_v2 (+10.0 -> 12.0)",
    );
}

/// **Topology-changing hot-swap allocates a new `ModId` without re-running `Startup`.**
///
/// Why it matters: Adding a brand-new system (`step_y`) forces a full module swap rather than an
/// in-place pointer patch, yet existing world entities must NOT be duplicated by re-running `Startup`.
///
/// Flow:
/// 1. Advance one frame (`Startup` already ran), then load `v1` (`setup` + `step_x` adding `+2.0`).
/// 2. Verify 1 `topo_hero` exists at `x == 2.0`.
/// 3. Reload `v2` (updates `step_x` to `+3.0` and adds `step_y` adding `y += 5.0`) -> assert
///    `id1 != id2`, entity count remains `1`, and `topo_hero` moves to `(5.0, 5.0, 0.0)`.
#[test]
fn topology_changing_hotswap_does_not_rerun_startup() {
    let mut app = KratuHarness::new();
    // Advance once so `Startup` has already run before module load (simulating async AssetServer).
    app.update();

    let v1 = r#"
module test::topo_startup;
extern component Transform, EntityName;

fn scale_step(v: f32) -> f32 {
    return v * 2.0;
}

sys setup {
    spawn {
        EntityName("topo_hero"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys step_x {
    query(tf: &mut Transform).named("topo_hero").update(|c| {
        c.tf.translation.x += scale_step(1.0);
    });
}

schedule Startup { setup }
schedule FixedUpdate { step_x }
"#;

    let id1 = app.load_source(v1, "topo_startup_v1.kratu");

    app.update();
    app.run_fixed();
    assert_eq!(app.count_named("topo_hero"), 1);
    let hero = app.expect_entity("topo_hero");
    assert_approx_f32(app.translation(hero).x, 2.0, "v1 step_x");

    // Hot-swap with topology change (adds `step_y` system while keeping `Startup`).
    let v2 = r#"
module test::topo_startup;
extern component Transform, EntityName;

fn scale_step(v: f32) -> f32 {
    return v * 3.0;
}

sys setup {
    spawn {
        EntityName("topo_hero"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys step_x {
    query(tf: &mut Transform).named("topo_hero").update(|c| {
        c.tf.translation.x += scale_step(1.0);
    });
}

sys step_y {
    query(tf: &mut Transform).named("topo_hero").update(|c| {
        c.tf.translation.y += 5.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { step_x, step_y }
"#;

    let id2 = app.load_source(v2, "topo_startup_v2.kratu");
    assert_ne!(id1, id2, "topology change must allocate new ModId");

    app.update();
    app.run_fixed();

    assert_eq!(
        app.count_named("topo_hero"),
        1,
        "topology-changing hot-swap must NOT re-run Startup or duplicate topo_hero"
    );
    let pos = app.translation(hero);
    assert!(
        (pos.x - 5.0).abs() < 1e-6 && (pos.y - 5.0).abs() < 1e-6,
        "updated step_x (+3.0 -> 5.0) and new step_y (+5.0) must execute on existing entity; got {pos:?}"
    );
}

/// **Rolling back newly-added modules in a failed cascade neither leaks `Startup` entities nor duplicates them on recovery.**
///
/// Why it matters: Verifies the deferred `Startup` batch (`begin_startup_batch` /
/// `discard_startup_batch` / `commit_startup_batch`) in `assets.rs`. Without deferred `Startup`,
/// a newly-added upstream module `b.kratu` would spawn `b_box` before downstream `c.kratu` fails,
/// leaking an orphan entity into `World`.
///
/// Flow:
/// 1. Load `a.kratu` defining `SharedComp { x: f32 }` and wait for `a_box` to spawn.
/// 2. Add two brand-new assets `b.kratu` (`use a`, spawns `b_box` in `Startup`) and broken
///    `c.kratu` (`use b`, incompatible `SharedComp { x, extra }`), then run `update()`.
/// 3. Verify `c` fails, `b` rolls back cleanly (`registry.len() == 1`), and ZERO `b_box`/`c_box`
///    entities leaked into `World`.
/// 4. Fix `c.kratu`'s `SharedComp` and notify `Modified` on `c` -> verify unloaded `b` and `c` load
///    together (`registry.len() == 3`), spawning exactly 1 `b_box` and 1 `c_box`, and `b`'s
///    `FixedUpdate` system advances `b_box.x` from `1.0 -> 3.0`.
#[test]
fn dag_cascade_newly_added_startup_module_rolls_back_without_leaking_or_duplicating() {
    let tmp = TempAssetDir::new("dag_new_startup_rollback");

    let a_src = r#"
module demo::a;
extern component Transform, EntityName;

component SharedComp {
    x: f32 = 1.0,
}

sys setup_a {
    spawn {
        EntityName("a_box"),
        SharedComp { x: 1.0 },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

schedule Startup { setup_a }
"#;
    tmp.write("a.kratu", a_src);

    let mut app = KratuHarness::with_assets(&tmp);
    let a_h = app.asset_server().load::<KalpaModuleAsset>("a.kratu");

    // Spin until `a.kratu` is loaded and `Startup` has already run (`startup_ran == true`).
    app.spin_until(|w| w.resource::<KratuAssetRegistry>().len() == 1);
    assert_eq!(app.registry().len(), 1);
    assert_eq!(app.count_named("a_box"), 1);

    // Add TWO brand-new modules (`prev_lkg == None`):
    // - `b.kratu` (depends on `a`) with a `Startup` system spawning `b_box`
    // - `c.kratu` (depends on `b`) that compiles cleanly but fails `load_compiled_kratu` (`SchemaMismatch`)
    let b_src = r#"
module demo::b;
use demo::a;
extern component Transform, EntityName;

sys spawn_b_box {
    spawn {
        EntityName("b_box"),
        Transform { translation: vec3(1.0, 0.0, 0.0) },
    };
}

sys move_b {
    query(tf: &mut Transform).named("b_box").update(|c| {
        c.tf.translation.x += 2.0;
    });
}

schedule Startup { spawn_b_box }
schedule FixedUpdate { move_b }
"#;
    let c_broken_src = r#"
module demo::c;
use demo::b;
extern component Transform, EntityName;

component SharedComp {
    x: f32 = 1.0,
    extra: f32 = 9.0,
}

sys spawn_c_box {
    spawn {
        EntityName("c_box"),
        SharedComp { x: 1.0, extra: 9.0 },
        Transform { translation: vec3(2.0, 0.0, 0.0) },
    };
}

schedule Startup { spawn_c_box }
"#;
    let c_fixed_src = c_broken_src
        .replace(
            "    x: f32 = 1.0,\n    extra: f32 = 9.0,\n",
            "    x: f32 = 1.0,\n",
        )
        .replace("SharedComp { x: 1.0, extra: 9.0 }", "SharedComp { x: 1.0 }");

    let (b_h, c_h) = {
        let mut assets = app.world_mut().resource_mut::<Assets<KalpaModuleAsset>>();
        let b_h = assets.add(KalpaModuleAsset {
            path: "b.kratu".to_owned(),
            source: b_src.to_owned(),
            imports: vec!["demo::a".to_owned()],
            dependencies: vec![a_h],
        });
        let c_h = assets.add(KalpaModuleAsset {
            path: "c.kratu".to_owned(),
            source: c_broken_src.to_owned(),
            imports: vec!["demo::b".to_owned()],
            dependencies: vec![b_h.clone()],
        });
        (b_h, c_h)
    };

    app.write_asset_event(AssetEvent::Added { id: b_h.id() });
    app.write_asset_event(AssetEvent::Added { id: c_h.id() });
    app.update();

    // `c` failed `load_compiled_kratu`: `b` MUST roll back cleanly (`reg.len() == 1`)
    // and MUST NOT leak `b_box` into `World`.
    assert_eq!(app.registry().len(), 1);
    assert!(app.registry().mod_id_for(b_h.id()).is_none());
    assert!(app.registry().mod_id_for(c_h.id()).is_none());
    assert_eq!(
        app.count_named("b_box"),
        0,
        "rolled-back newly-added module must NOT execute Startup or leak b_box into World"
    );
    assert_eq!(app.count_named("c_box"), 0);

    // Fix `c.kratu` and emit `AssetEvent::Modified` on `c`: both unloaded `b` and `c` load atomically.
    app.edit_asset_and_notify(&c_h, c_fixed_src);
    app.update();

    assert_eq!(app.registry().len(), 3);
    assert_eq!(
        app.count_named("b_box"),
        1,
        "recovered cascade must spawn exactly 1 b_box (no leak, no duplicate)"
    );
    assert_eq!(app.count_named("c_box"), 1);

    app.run_fixed();
    let b_box = app.expect_entity("b_box");
    assert_approx_f32(
        app.translation(b_box).x,
        3.0,
        "recovered b.kratu FixedUpdate system must advance b_box.x (1.0 -> 3.0)",
    );
}

#[test]
fn runtime_semantics_reduce_any_div_clamp_and_512b_utf8_log() {
    let mut app = KratuHarness::new();
    let src = r#"
module test::runtime_semantics;
extern component Transform, EntityName, ShaderUniforms;

tag ChunkA, ChunkB, ChunkC;
component Item { val: i32 = 0, flag: bool = false }

sys setup {
    // Three distinct archetypes/chunks so `reduce` and `any` (`CHUNK_STOP`) span multiple chunks.
    spawn_batch(0..4, |i| {
        ChunkA,
        Item { val: (i as i32) + 1, flag: i == 2 },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
    spawn_batch(0..4, |i| {
        ChunkB,
        Item { val: (i as i32) + 10, flag: true },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
    spawn_batch(0..4, |i| {
        ChunkC,
        Item { val: (i as i32) + 100, flag: false },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
    spawn {
        EntityName("sem_probe"),
        ShaderUniforms {},
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys eval_semantics {
    // 1. Multi-chunk reduce: (1+2+3+4) + (10+11+12+13) + (100+101+102+103) = 10 + 46 + 406 = 462
    let total = query(it: &Item).reduce(0, |acc, c| acc + c.it.val);

    // 2. Multi-chunk `any` (`CHUNK_STOP`): marks tf.translation.x = 1.0 until first flag==true, then stops
    let found = query(it: &Item, tf: &mut Transform).any(|c| {
        c.tf.translation.x = 1.0;
        c.it.flag
    });

    // 3. Guarded div/rem/MIN/-1, f32 % 0.0, saturating casts, OOB array clamp
    let zero_i = 0;
    let neg_one = -1;
    let min_i = -2147483648;
    let div0 = 10 / zero_i;
    let rem0 = 10 % zero_i;
    let min_div = min_i / neg_one;
    let min_rem = min_i % neg_one;
    let f_rem0 = 5.0 % 0.0;

    let nan_f = 0.0 / 0.0;
    let nan_i = nan_f as i32;
    let sat_hi = (1.0e20 as i32);
    let sat_u8 = (999.0 as u8) as i32;

    let arr = [11, 22, 33];
    let idx_lo = -5;
    let idx_hi = 99;
    let oob_lo = arr[idx_lo];
    let oob_hi = arr[idx_hi];

    // 4. >512 B UTF-8 log with 4-byte emoji near byte 512 must not panic
    let big = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    info!("{}{}{}{}{}🦀🦀🦀🦀🦀🦀🦀🦀🦀🦀", big, big, big, big, big);

    query(uni: &mut ShaderUniforms, tf: &mut Transform).named("sem_probe").update(|c| {
        c.uni.params[0] = vec4(
            total as f32,
            if found { 1.0 } else { 0.0 },
            (div0 + rem0 + min_rem + nan_i) as f32,
            f_rem0,
        );
        c.uni.params[1] = vec4(
            if min_div == -2147483648 { 1.0 } else { 0.0 },
            if sat_hi == 2147483647 { 1.0 } else { 0.0 },
            sat_u8 as f32,
            (oob_lo * 100 + oob_hi) as f32,
        );
    });
}

schedule Startup { setup }
schedule FixedUpdate { eval_semantics }
"#;

    app.load_source(src, "runtime_semantics.kratu");
    app.update();
    app.run_fixed();

    let probe = app.expect_entity("sem_probe");
    let params = app
        .world()
        .get::<ShaderUniforms>(probe)
        .expect("sem_probe ShaderUniforms")
        .params;
    assert_approx_f32(params[0][0], 462.0, "multi-chunk reduce");
    assert_approx_f32(params[0][1], 1.0, "multi-chunk any");
    assert_approx_f32(params[0][2], 0.0, "div0/rem0/min_rem/nan_i");
    assert_approx_f32(params[0][3], 0.0, "f32 % 0.0");
    assert_approx_f32(params[1][0], 1.0, "i32::MIN / -1");
    assert_approx_f32(params[1][1], 1.0, "1e20 as i32");
    assert_approx_f32(params[1][2], 255.0, "999.0 as u8");
    assert_approx_f32(params[1][3], 1133.0, "oob_lo=11 oob_hi=33");
}

#[test]
fn runtime_e2e_global_event_substate_cascade_selective_dirty_once_order_and_res_migration() {
    let mut app = KratuHarness::new();
    let v1 = r#"
module test::e2e_gaps;
extern component Transform, EntityName, DespawnOnExit, ShaderUniforms;

state Mode { @default Off, On }
substate Phase of Mode::On { @default Active, Paused }

tag GrpA, GrpB;
component TwoCols { a: f32 = 0.0, b: f32 = 0.0 }
component OrderTrack { code: i32 = 0 }
resource HotCfg {
    first: i32 = 10,
    keep_f: f32 = 2.5,
}
event GlobalPing { amount: f32 = 0.0 }

sys setup {
    spawn {
        EntityName("probe"),
        ShaderUniforms {},
        OrderTrack { code: 0 },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
    // Two archetypes with TwoCols so selective_dirty_cols spans multi-chunk batches
    spawn_batch(0..4, |i| {
        GrpA,
        TwoCols { a: i as f32, b: 1.0 },
    });
    spawn_batch(0..4, |i| {
        GrpB,
        TwoCols { a: (i + 10) as f32, b: 2.0 },
    });
    set_state(Mode::On);
}

sys spawn_subscoped {
    spawn {
        EntityName("sub_scoped"),
        DespawnOnExit(Phase::Active),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys on_exit_phase {
    query(uni: &mut ShaderUniforms).named("probe").update(|c| {
        c.uni.params[1].z += 1.0;
    });
}

on GlobalPing(ev) {
    query(uni: &mut ShaderUniforms).named("probe").update(|c| {
        c.uni.params[1].x += ev.amount;
    });
}

sys step_pre {
    query(o: &mut OrderTrack).update(|c| { c.o.code = c.o.code * 10 + 1; });
}

sys step_mid(cfg: &HotCfg) {
    query(o: &mut OrderTrack).update(|c| { c.o.code = c.o.code * 10 + 2; });

    // Only write `a` conditionally on entities with a >= 10.0; never write `b`!
    query(tc: &mut TwoCols).update(|c| {
        if c.tc.a >= 10.0 {
            c.tc.a += 1.0;
        }
    });
    let chg_cnt = query(tc: &TwoCols).changed<TwoCols>().count();
    let cfg_sum = (cfg.first as f32) + cfg.keep_f;
    query(uni: &mut ShaderUniforms, o: &OrderTrack).named("probe").update(|c| {
        c.uni.params[0] = vec4(c.o.code as f32, chg_cnt as f32, cfg_sum, 0.0);
    });
}

sys step_post {
    query(o: &mut OrderTrack).update(|c| { c.o.code = c.o.code * 10 + 3; });
    trigger(GlobalPing { amount: 7.5 });
}

sys mutate_cfg(cfg: &mut HotCfg) {
    if cfg.first == 10 {
        cfg.first = 42;
        cfg.keep_f = 9.5;
    }
}

schedule Startup { setup }
schedule OnEnter(Phase::Active) { spawn_subscoped }
schedule OnExit(Phase::Active) { on_exit_phase }
schedule Update { mutate_cfg }
schedule FixedUpdate {
    once(pre) step_pre,
    step_mid,
    once(post) step_post,
}
"#;

    let (id1, _) = app.compile_and_load_timed(v1, "e2e_gaps", |_| {}, &[]);
    app.update();
    assert!(
        app.find_entity("sub_scoped").is_some(),
        "SubState OnEnter must spawn sub_scoped"
    );

    let probe = app.expect_entity("probe");
    // Tick 1: once(pre) -> step_mid -> once(post), so OrderTrack goes 0 -> 1 -> 12 -> 123
    app.run_fixed();
    let params1 = app
        .world()
        .get::<ShaderUniforms>(probe)
        .expect("probe ShaderUniforms")
        .params;
    assert_approx_f32(
        params1[1][0],
        7.5,
        "global event observer must receive trigger(GlobalPing)",
    );

    // Tick 2: `step_mid`'s `last_run_tick` is now >= Startup's spawn tick, so only the 4 `GrpB`
    // rows mutated on tick 2 satisfy `changed<TwoCols>()`; also `once(pre)`/`once(post)` do not re-run.
    app.run_fixed();
    let params2 = app
        .world()
        .get::<ShaderUniforms>(probe)
        .expect("probe ShaderUniforms")
        .params;
    assert_approx_f32(
        params2[0][0],
        1232.0,
        "once(pre)/once(post) must not re-run on tick 2",
    );
    assert_approx_f32(
        params2[0][1],
        4.0,
        "selective dirty cols on tick 2 must mark only 4 modified rows",
    );

    // Exit parent state Mode::On -> Mode::Off -> SubState Phase::Active exits (OnExit + DespawnOnExit)
    let mode_h = app
        .world()
        .resource::<DynamicStates>()
        .list_states()
        .into_iter()
        .find(|s| s.name == "Mode")
        .expect("Mode state handle")
        .handle;
    app.world_mut()
        .resource_mut::<DynamicStates>()
        .set_next_state(mode_h, 0, false);
    app.update();
    assert!(
        app.find_entity("sub_scoped").is_none(),
        "exiting parent Mode::On must cascade DespawnOnExit for SubState Phase::Active"
    );
    let exit_count = app
        .world()
        .get::<ShaderUniforms>(probe)
        .expect("probe ShaderUniforms")
        .params[1][2];
    assert_approx_f32(exit_count, 1.0, "SubState OnExit must fire on parent exit");

    // Resource hot-reload migration: reorder `first` & `keep_f` and add `added_i: i32 = 100`
    let v2 = v1.replace(
        "resource HotCfg {\n    first: i32 = 10,\n    keep_f: f32 = 2.5,\n}",
        "resource HotCfg {\n    keep_f: f32 = 0.0,\n    added_i: i32 = 100,\n    first: i32 = 0,\n}",
    ).replace(
        "let cfg_sum = (cfg.first as f32) + cfg.keep_f;",
        "let cfg_sum = (cfg.first as f32) + cfg.keep_f + (cfg.added_i as f32);",
    );
    let id2 = app.load_source(&v2, "e2e_gaps.kratu");
    assert_ne!(
        id1, id2,
        "resource schema expansion allocates a new ModId while migrating fields"
    );
    app.update();
    app.run_fixed();
    let migrated_sum = app
        .world()
        .get::<ShaderUniforms>(probe)
        .expect("probe ShaderUniforms")
        .params[0][2];
    // first=42 + keep_f=9.5 + added_i=100 = 151.5
    assert_approx_f32(
        migrated_sum,
        151.5,
        "HotCfg resource migration must preserve first=42, keep_f=9.5, and default added_i=100",
    );
}

#[test]
fn jit_and_spec_phase2_runtime_regressions() {
    let mut app = KratuHarness::new();
    let src = r#"
module test::phase2_jit_spec_regs;
extern component Transform, EntityName, ShaderUniforms;

component Hp { val: f32 = 10.0 }
component OptTag { bonus: f32 = 5.0 }
component TrCheck { x: f32 = 0.0, y: f32 = 0.0 }
component InnerTag { v: i32 = 1 }

fn burn_fuel(iters: i32) -> i32 {
    let mut c = 0;
    for _i in 0..iters {
        c += 1;
    }
    c
}

sys setup {
    spawn {
        EntityName("reg_probe"),
        ShaderUniforms {},
    };
    spawn_batch(0..4, |i| {
        Hp { val: (i as f32) * 10.0 },
        TrCheck { x: 0.0, y: 0.0 },
        InnerTag { v: 1 },
    });
}

sys run_regs {
    // 1. P0 #2 (jit): `return;` inside `.update` must only skip current row (row 0), updating rows 1..3
    query(hp: &mut Hp).update(|c| {
        if c.hp.val < 5.0 {
            return;
        }
        c.hp.val += 1.0;
    });

    // 2. P0 #3 (jit): `?&mut OptTag` absent column scalar & swizzle read must not SIGSEGV
    let mut opt_sum = 0.0;
    query(hp: &Hp, opt: ?&mut OptTag).for_each(|c| {
        if let Some(o) = c.opt {
            opt_sum += o.bonus;
        } else {
            opt_sum += 1.0;
        }
    });

    // 3. P0 #4 (jit): selective `Changed<T>` after `IfExpr` must still mark mutated TrCheck!
    query(hp: &Hp, tc: &mut TrCheck).update(|c| {
        let _v = if c.hp.val > 100.0 { c.tc.x = 1.0; 1.0 } else { 0.0 };
        c.tc.y = 2.0;
    });
    let tr_changed = query(tc: &TrCheck).changed<TrCheck>().count();

    // 4. P0 #7(b) (spec): `if let None = opt` runs `then` branch when `opt` is None
    let none_opt: Option<i32> = None;
    let mut none_branch = 0;
    if let None = none_opt {
        none_branch = 1;
    } else {
        none_branch = 2;
    }

    // 5. P0 #6 (jit): nested sequential `for_each` writing outer `let mut acc` (`UserDataScalar`)
    let mut nested_acc = 0;
    query(e: Entity, hp: &Hp).for_each(|outer| {
        query(it: &InnerTag).entity(outer.e).for_each(|inner| {
            nested_acc += inner.it.v * 4;
        });
    });

    // 6. P0 #1 (jit): shared `loop_fuel = 65_536` across helper `fn` calls must cap total iterations
    let mut total_burned = 0;
    for _j in 0..10 {
        total_burned += burn_fuel(20000);
    }

    let hp_sum = query(hp: &Hp).reduce(0.0, |acc, c| acc + c.hp.val);
    query(uni: &mut ShaderUniforms).named("reg_probe").update(|c| {
        c.uni.params[0] = vec4(hp_sum, opt_sum, none_branch as f32, nested_acc as f32);
        c.uni.params[1] = vec4(total_burned as f32, tr_changed as f32, 0.0, 0.0);
    });
}

schedule Startup { setup }
schedule FixedUpdate { run_regs }
"#;

    app.load_source(src, "phase2_jit_spec_regs.kratu");
    app.update();
    app.run_fixed();

    let probe = app.expect_entity("reg_probe");
    let params = app
        .world()
        .get::<ShaderUniforms>(probe)
        .expect("reg_probe ShaderUniforms")
        .params;
    // hp initial: 0, 10, 20, 30 -> row 0 skipped, rows 1..3 +1 -> 0 + 11 + 21 + 31 = 63
    assert_approx_f32(params[0][0], 63.0, "return in .update must only skip row 0");
    assert_approx_f32(params[0][1], 4.0, "absent ?&mut OptTag safe else branch");
    assert_approx_f32(params[0][2], 1.0, "if let None must enter then-branch");
    assert_approx_f32(
        params[0][3],
        16.0,
        "nested sequential for_each UserDataScalar acc",
    );
    assert!(
        params[1][0] <= 65_546.0,
        "shared loop_fuel must cap 10 * 20_000 helper loop iterations around 65_536, got {}",
        params[1][0]
    );
    assert_approx_f32(
        params[1][1],
        4.0,
        "Changed<TrCheck> after IfExpr must mark all 4 entities",
    );
}
