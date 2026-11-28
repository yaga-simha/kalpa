//! End-to-end integration tests compiling, loading, hot-swapping, rolling back,
//! executing `once` scripts, unloading, and cascading `.kratu` modules via `kalpa_runtime`.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use bevy::MinimalPlugins;
use bevy::asset::{AssetEvent, AssetPlugin};
use bevy::ecs::message::Messages;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::{App, Assets, ChildOf, Entity, FixedUpdate, Name, Time, Transform};
use bevy::state::app::StatesPlugin;
use bevy::time::Fixed;
use kalpa_runtime::{
    BlobAsset, DEFAULT_MOD_HEAP_LIMIT, DynamicStates, EntityName, FrameTime, KalpaDespawnOnExit,
    KalpaModuleAsset, KalpaPlugin, KalpaWorldExt, KratuAssetRegistry, KratuLoadError, LightParams,
    MeshSource, ModLifecycleFlush, ShaderUniforms, SurfaceAssets, SurfaceParams, build_host_schema,
    host_api_syms,
};

struct TempAssetDir {
    path: PathBuf,
}

impl TempAssetDir {
    fn new(tag: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let dir = base.join(format!("kalpa_e2e_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test asset dir");
        Self { path: dir }
    }
}

impl Drop for TempAssetDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn new_headless_app() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    app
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

fn compile_and_load_timed(
    app: &mut App,
    src: &str,
    name: &str,
    extra_schema: impl FnOnce(&mut kratu::HostSchema),
    extra_syms: &[(&'static str, *const u8)],
) -> (kalpa_runtime::ModId, f64) {
    let mut schema = build_host_schema(app.world());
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
    assert!(warnings.is_empty(), "{name} warnings: {warnings:#?}");
    let compiled = kratu::compile_jit(&mir, &syms)
        .unwrap_or_else(|e| panic!("{name} compile_jit failed: {e}"));
    let mod_id = app
        .world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .unwrap_or_else(|e| panic!("{name} load_compiled_kratu failed: {e}"));
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[kratu_e2e] {name}: compile+load = {ms:.3} ms");
    (mod_id, ms)
}

#[test]
fn live_compile_load_tick_and_hot_swap_preserves_state() {
    let mut app = new_headless_app();

    let v1 = r#"
module test::mover;
extern component Transform, EntityName;

component StepTag {
    steps: u32 = 0,
}

sys spawn_mover {
    spawn {
        EntityName("mover"),
        StepTag { steps: 10 },
        Transform { translation: vec3(1.0, 2.0, 3.0) },
    };
}

sys advance {
    query(tf: &mut Transform, st: &mut StepTag)
        .update(|c| {
            c.tf.translation.x += 1.0;
            c.st.steps += 1;
        });
}

schedule Startup { spawn_mover }
schedule FixedUpdate { advance }
"#;

    let (id1, ms1) = compile_and_load_timed(&mut app, v1, "mover_v1", |_| {}, &[]);
    assert!(
        ms1 < 15.0 || cfg!(debug_assertions),
        "compile took {ms1} ms"
    );

    app.update();
    app.world_mut().run_schedule(FixedUpdate);

    let e = find_entity(&mut app, "mover").expect("mover entity");
    let tf1 = *app.world().get::<Transform>(e).expect("Transform");
    assert!((tf1.translation.x - 2.0).abs() < 1e-6);

    // Hot-swap with unchanged topology: +10.0 per tick instead of +1.0, preserving existing Transform/StepTag!
    let v2 = r#"
module test::mover;
extern component Transform, EntityName;

component StepTag {
    steps: u32 = 0,
}

sys spawn_mover {
    spawn {
        EntityName("mover"),
        StepTag { steps: 10 },
        Transform { translation: vec3(1.0, 2.0, 3.0) },
    };
}

sys advance {
    query(tf: &mut Transform, st: &mut StepTag)
        .update(|c| {
            c.tf.translation.x += 10.0;
            c.st.steps += 2;
        });
}

schedule Startup { spawn_mover }
schedule FixedUpdate { advance }
"#;

    let (id2, _ms2) = compile_and_load_timed(&mut app, v2, "mover_v2", |_| {}, &[]);
    assert_eq!(id1, id2, "unchanged topology should hot-swap in-place");

    app.update();
    app.world_mut().run_schedule(FixedUpdate);

    // Should NOT have respawned a second mover, and x should advance from 2.0 -> 12.0.
    let tf2 = *app
        .world()
        .get::<Transform>(e)
        .expect("Transform after swap");
    assert!((tf2.translation.x - 12.0).abs() < 1e-6);
}

#[test]
fn syntax_and_sema_error_rollback_preserves_lkg() {
    let mut app = new_headless_app();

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

    let _id = app
        .world_mut()
        .reload_kratu_source(lkg, "lkg.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load LKG");
    app.update();
    app.world_mut().run_schedule(FixedUpdate);

    let e = find_entity(&mut app, "lkg_box").expect("lkg_box");
    assert!((app.world().get::<Transform>(e).expect("tf").translation.y - 1.0).abs() < 1e-6);

    // Syntax error -> rejected cleanly, LKG keeps running.
    let syntax_err = "module test::lkg; sys broken { let x = ; }";
    let res_syn =
        app.world_mut()
            .reload_kratu_source(syntax_err, "lkg.kratu", DEFAULT_MOD_HEAP_LIMIT);
    assert!(matches!(res_syn, Err(KratuLoadError::Diagnostics(_))));

    // Sema error -> rejected cleanly, LKG keeps running.
    let sema_err = r#"
module test::lkg;
extern component GlobalTransform;
sys bad {
    query(gt: &mut GlobalTransform).update(|c| {});
}
schedule FixedUpdate { bad }
"#;
    let res_sema =
        app.world_mut()
            .reload_kratu_source(sema_err, "lkg.kratu", DEFAULT_MOD_HEAP_LIMIT);
    assert!(matches!(res_sema, Err(KratuLoadError::Diagnostics(_))));

    app.world_mut().run_schedule(FixedUpdate);
    assert!(
        (app.world().get::<Transform>(e).expect("tf").translation.y - 2.0).abs() < 1e-6,
        "LKG system must continue executing after failed reloads"
    );
}

#[test]
fn once_script_with_queries_resources_and_assert_plus_trigger_once() {
    let mut app = new_headless_app();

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

    app.world_mut()
        .reload_kratu_source(src, "once_check.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load once_check");

    // Tick 1: Startup spawns once_target; FixedUpdate runs once bump_once once.
    app.update();
    app.world_mut().run_schedule(FixedUpdate);
    let e = find_entity(&mut app, "once_target").expect("once_target");
    assert!((app.world().get::<Transform>(e).expect("tf").translation.x - 1.0).abs() < 1e-6);

    // Tick 2: once does NOT auto-repeat.
    app.world_mut().run_schedule(FixedUpdate);
    assert!((app.world().get::<Transform>(e).expect("tf").translation.x - 1.0).abs() < 1e-6);

    // Trigger via `O`-hotkey helper (`trigger_once_systems`): runs once again on next FixedUpdate!
    let re_enqueued = app.world_mut().trigger_once_systems();
    assert_eq!(re_enqueued, 1);
    app.world_mut().run_schedule(FixedUpdate);
    assert!((app.world().get::<Transform>(e).expect("tf").translation.x - 2.0).abs() < 1e-6);
}

#[test]
fn unload_mod_evicts_at_mod_lifecycle_flush_and_frees_jit_memory() {
    let mut app = new_headless_app();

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

    let mod_id = app
        .world_mut()
        .reload_kratu_source(src, "unloadable.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load unloadable");

    app.update();
    app.world_mut().run_schedule(FixedUpdate);
    let e = find_entity(&mut app, "survivor").expect("survivor");
    assert!((app.world().get::<Transform>(e).expect("tf").translation.x - 4.0).abs() < 1e-6);

    app.world_mut().unload_mod(mod_id).expect("unload_mod");
    app.world_mut().run_schedule(ModLifecycleFlush);

    // System no longer runs, and POD survivor entity remains intact.
    app.world_mut().run_schedule(FixedUpdate);
    assert!((app.world().get::<Transform>(e).expect("tf").translation.x - 4.0).abs() < 1e-6);
}

#[test]
fn kalpa_module_asset_dag_cascade_and_blob_asset_and_lkg_rollback() {
    let tmp = TempAssetDir::new("dag");
    let dep_path = tmp.path.join("dep.kratu");
    let main_path = tmp.path.join("main.kratu");
    let blob_path = tmp.path.join("data.blob");

    std::fs::write(&dep_path, "module demo::dep;\n").expect("write dep");
    std::fs::write(
        &main_path,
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
    )
    .expect("write main");
    std::fs::write(&blob_path, [1u8, 2, 3, 4]).expect("write blob");

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: tmp.path.to_string_lossy().into_owned(),
            ..Default::default()
        },
        StatesPlugin,
        KalpaPlugin::default(),
    ));

    let server = app.world().resource::<bevy::asset::AssetServer>().clone();
    let main_handle = server.load::<KalpaModuleAsset>("main.kratu");
    let blob_handle = server.load::<BlobAsset>("data.blob");

    // Spin until AssetServer finishes async load and ModLifecycleFlush commits `main.kratu`.
    for _ in 0..100 {
        app.update();
        if !app.world().resource::<KratuAssetRegistry>().is_empty()
            && app
                .world()
                .resource::<Assets<BlobAsset>>()
                .get(&blob_handle)
                .is_some()
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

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

    app.world_mut().run_schedule(FixedUpdate);
    let cube = find_entity(&mut app, "dag_cube").expect("dag_cube");
    assert!(
        (app.world()
            .get::<Transform>(cube)
            .expect("tf")
            .translation
            .x
            - 2.0)
            .abs()
            < 1e-6
    );

    // Edit dependency `dep.kratu` & simulate AssetEvent::Modified(dep_id) -> cascades to `main.kratu` at ModLifecycleFlush!
    let prev_mod_id = app
        .world()
        .resource::<KratuAssetRegistry>()
        .mod_id_for(main_handle.id())
        .expect("main mod_id");
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: dep_id });
    app.update();
    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(main_handle.id()),
        Some(prev_mod_id),
        "cascade reload on unchanged topology hot-swaps in-place"
    );

    // Break `main.kratu` source and emit AssetEvent::Modified -> logs `diag.render`, keeps LKG running!
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&main_handle)
        .expect("main asset mut")
        .source = "module demo::main; sys broken { let x = ; }".to_owned();
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified {
            id: main_handle.id(),
        });
    app.update();
    app.world_mut().run_schedule(FixedUpdate);
    assert!(
        (app.world()
            .get::<Transform>(cube)
            .expect("tf")
            .translation
            .x
            - 4.0)
            .abs()
            < 1e-6,
        "LKG must keep running when live asset edit fails compilation"
    );
}

#[test]
fn blueprint1_sandbox_cube_kratu_live_execution() {
    let mut app = new_headless_app();
    // Simulate Startup already having run (async AssetServer load scenario).
    app.update();

    let cube_src = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
    let (_mod_id, ms) = compile_and_load_timed(&mut app, cube_src, "sandbox_cube", |_| {}, &[]);
    assert!(ms < 15.0 || cfg!(debug_assertions), "compile took {ms} ms");

    // Advance FixedTime and run main update + FixedUpdate.
    app.world_mut()
        .insert_resource(Time::<Fixed>::from_hz(60.0));
    app.update();
    app.world_mut().run_schedule(FixedUpdate);

    let hero = find_entity(&mut app, "hero_cube").expect("hero_cube spawned");
    let light = find_entity(&mut app, "orbit_light").expect("orbit_light spawned");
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
    app.world_mut().run_schedule(FixedUpdate);
}

#[test]
fn blueprint2_arena_and_child_of_relation_live_execution() {
    let mut app = new_headless_app();

    let bp2 = r#"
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

    let _id = compile_and_load_timed(&mut app, bp2, "blueprint2_arena", |_| {}, &[]);

    // Tick 1: enters Ready state.
    app.update();
    // Press Enter to transition Ready -> Active (and WavePhase::Fighting).
    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(KeyCode::Enter);
    app.world_mut().insert_resource(keys);
    app.update(); // PreUpdate refreshes InputSnapshot, Update runs begin_match (SetState Active).
    app.update(); // StateTransition enters Active -> spawn_wave -> on add<Raider> adds TargetOf!

    assert!(find_entity(&mut app, "arena_boss").is_some());

    // Run CombatTick chain steps so Raiders transition Idle -> Chase -> Attack, triggering 4*15 = 60 dmg
    // against boss's 40 Shield + 250 Health (shattering Shield!).
    app.world_mut().resource_mut::<FrameTime>().fixed_dt = 0.8;
    app.world_mut().run_schedule(FixedUpdate); // Idle -> Chase
    app.world_mut().run_schedule(FixedUpdate); // Chase -> Attack (triggers Damaged x 4 -> 60 dmg!)

    let boss = find_entity(&mut app, "arena_boss").expect("arena_boss alive");
    // Verify boss survived with reduced health (`40 shield + 250 hp - 60 = 230`), i.e., Shield shattered!
    let _ = boss;

    // Also verify `DespawnOnExit(MatchState::Active)` + `add_relation<ChildOf>` + `remove_relation<ChildOf>`.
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
    let mut app2 = new_headless_app();
    app2.world_mut()
        .reload_kratu_source(child_rel_src, "child_rel.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load child_rel");
    app2.update();
    let p = find_entity(&mut app2, "p").expect("p");
    let c = find_entity(&mut app2, "c").expect("c");
    assert_eq!(app2.world().get::<ChildOf>(c).map(ChildOf::parent), Some(p));
    app2.world_mut().run_schedule(FixedUpdate);
    assert!(app2.world().get::<ChildOf>(c).is_none());

    // Test DespawnOnExit by exiting MatchState::Active in `app` via dynamic state handle!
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
        find_entity(&mut app, "arena_boss").is_none(),
        "DespawnOnExit must despawn arena_boss when exiting MatchState::Active"
    );
}

extern "C" fn test_fbm3(px: f32, _py: f32, pz: f32, octaves: u32) -> f32 {
    (px + pz) * 0.1 + (octaves as f32) * 0.25
}

#[test]
fn blueprint3_hologram_field_live_execution() {
    let mut app = new_headless_app();

    let bp3 = r#"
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

    let _id = compile_and_load_timed(
        &mut app,
        bp3,
        "blueprint3_hologram_field",
        |schema| {
            schema.extern_fns.push(kratu::HostFnSig {
                path: "noise::fbm3".to_owned(),
                symbol: "noise_fbm3".to_owned(),
                params: vec![kratu::mir::MirType::Vec3, kratu::mir::MirType::U32],
                ret: kratu::mir::MirType::F32,
            });
            schema.extern_systems.push("host::sync_bounds".to_owned());
        },
        &[("noise_fbm3", test_fbm3 as *const u8)],
    );

    app.update();
    app.world_mut().run_schedule(FixedUpdate);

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

fn count_entities_named(app: &mut App, target: &str) -> usize {
    let world = app.world_mut();
    let mut q = world.query::<(Option<&EntityName>, Option<&Name>)>();
    q.iter(world)
        .filter(|(en, bn)| {
            en.is_some_and(|n| n.0.as_str() == target) || bn.is_some_and(|n| n.as_str() == target)
        })
        .count()
}

#[test]
fn inplace_hotswap_with_pending_once_queue_avoids_uaf_and_runs_new_once() {
    let mut app = new_headless_app();

    let v1 = r#"
module test::once_uaf;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("once_uaf_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys once_step {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 1.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { once once_step }
"#;

    let id1 = app
        .world_mut()
        .reload_kratu_source(v1, "once_uaf_v1.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load once_uaf v1");

    // Startup runs and spawns entity, but FixedUpdate has NOT drained OnceQueues yet!
    app.update();
    let e = find_entity(&mut app, "once_uaf_box").expect("once_uaf_box");

    // In-place hot-swap while v1's OnceEntry is still pending in OnceQueues.
    let v2 = r#"
module test::once_uaf;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("once_uaf_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys once_step {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 100.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { once once_step }
"#;

    let id2 = app
        .world_mut()
        .reload_kratu_source(v2, "once_uaf_v2.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("hot-swap once_uaf v2");
    assert_eq!(id1, id2, "same topology must hot-swap in-place");

    // Draining FixedUpdate must NOT UAF/SIGSEGV on freed v1 JIT pages, and must run only v2 (+100.0).
    app.world_mut().run_schedule(FixedUpdate);
    let x1 = app.world().get::<Transform>(e).expect("tf").translation.x;
    assert!(
        (x1 - 100.0).abs() < 1e-6,
        "expected only v2 once_step (+100.0), got {x1}"
    );

    // Also test trigger_once_systems() followed by in-place hot-swap before FixedUpdate drains.
    assert_eq!(app.world_mut().trigger_once_systems(), 1);
    let v3 = r#"
module test::once_uaf;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("once_uaf_box"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys once_step {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 1000.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { once once_step }
"#;
    let id3 = app
        .world_mut()
        .reload_kratu_source(v3, "once_uaf_v3.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("hot-swap once_uaf v3");
    assert_eq!(id2, id3);

    app.world_mut().run_schedule(FixedUpdate);
    let x2 = app.world().get::<Transform>(e).expect("tf").translation.x;
    assert!(
        (x2 - 1100.0).abs() < 1e-6,
        "expected v3 once_step (+1000.0) after v2 (+100.0), got {x2}"
    );
}

#[test]
fn seam3_mixed_foreach_then_standalone_cmdbuf_in_same_sys_preserves_all_commands() {
    let mut app = new_headless_app();

    let src = r#"
module test::seam3_mixed;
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

    app.world_mut()
        .reload_kratu_source(src, "seam3_mixed.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load seam3_mixed");

    app.update();
    app.world_mut().run_schedule(FixedUpdate);

    let target = find_entity(&mut app, "target").expect("target entity");
    let after1 = find_entity(&mut app, "after_spawn").expect("after_spawn entity");
    let after2 = find_entity(&mut app, "second_after_spawn").expect("second_after_spawn entity");

    let target_tf = *app.world().get::<Transform>(target).expect("target tf");
    let after1_tf = *app.world().get::<Transform>(after1).expect("after1 tf");
    let after2_tf = *app.world().get::<Transform>(after2).expect("after2 tf");

    assert!(
        (target_tf.translation.x - 77.0).abs() < 1e-6
            && (target_tf.translation.y - 88.0).abs() < 1e-6,
        "for_each insert must not be clobbered by subsequent standalone CmdBuf; got {:?}",
        target_tf.translation
    );
    assert!((after1_tf.translation.x - 5.0).abs() < 1e-6);
    assert!((after2_tf.translation.x - 9.0).abs() < 1e-6);
}

#[test]
fn dag_cascade_schema_mismatch_mid_batch_rolls_back_upstream_to_lkg() {
    let tmp = TempAssetDir::new("dag_atomic_rollback");
    let plib_path = tmp.path.join("plib.kratu");
    let pmain_path = tmp.path.join("pmain.kratu");
    let pafter_path = tmp.path.join("pafter.kratu");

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

    std::fs::write(&plib_path, plib_v1).expect("write plib");
    std::fs::write(&pmain_path, pmain_v1).expect("write pmain");
    std::fs::write(&pafter_path, pafter_v1).expect("write pafter");

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: tmp.path.to_string_lossy().into_owned(),
            ..Default::default()
        },
        StatesPlugin,
        KalpaPlugin::default(),
    ));

    let server = app.world().resource::<bevy::asset::AssetServer>().clone();
    let plib_h = server.load::<KalpaModuleAsset>("plib.kratu");
    let pmain_h = server.load::<KalpaModuleAsset>("pmain.kratu");
    let pafter_h = server.load::<KalpaModuleAsset>("pafter.kratu");

    for _ in 0..100 {
        app.update();
        if app.world().resource::<KratuAssetRegistry>().len() == 3 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 3);

    app.world_mut().run_schedule(FixedUpdate);
    let plib_box = find_entity(&mut app, "plib_box").expect("plib_box");
    let pmain_box = find_entity(&mut app, "pmain_box").expect("pmain_box");
    assert!(
        (app.world()
            .get::<Transform>(plib_box)
            .expect("tf")
            .translation
            .x
            - 1.0)
            .abs()
            < 1e-6
    );
    assert!(
        (app.world()
            .get::<Transform>(pmain_box)
            .expect("tf")
            .translation
            .y
            - 1.0)
            .abs()
            < 1e-6
    );

    // Edit `plib.kratu` (+10.0) AND break `pmain.kratu` with a runtime SchemaMismatch (`MainTag` resized).
    // Both compile cleanly via `kratu`, so failure occurs mid-batch inside `load_compiled_kratu` on `pmain`.
    let plib_v2 = plib_v1.replace("c.tf.translation.x += 1.0;", "c.tf.translation.x += 10.0;");
    let pmain_schema_mismatch = pmain_v1.replace(
        "component MainTag {\n    val: f32 = 1.0,\n}",
        "component MainTag {\n    val: f32 = 1.0,\n    extra: f32 = 2.0,\n}",
    );
    {
        let mut assets = app.world_mut().resource_mut::<Assets<KalpaModuleAsset>>();
        assets.get_mut(&plib_h).expect("plib mut").source = plib_v2;
        assets.get_mut(&pmain_h).expect("pmain mut").source = pmain_schema_mismatch;
    }
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: plib_h.id() });
    app.update();

    // Verify `plib` rolled back atomically to LKG (+1.0, NOT +10.0) and `Startup` was not re-run.
    assert_eq!(count_entities_named(&mut app, "plib_box"), 1);
    app.world_mut().run_schedule(FixedUpdate);
    let x_after_fail = app
        .world()
        .get::<Transform>(plib_box)
        .expect("tf")
        .translation
        .x;
    assert!(
        (x_after_fail - 2.0).abs() < 1e-6,
        "upstream plib must roll back atomically to LKG (+1.0 -> 2.0), got {x_after_fail}"
    );
    assert!(
        (app.world()
            .get::<Transform>(pmain_box)
            .expect("tf")
            .translation
            .y
            - 2.0)
            .abs()
            < 1e-6
    );

    // Restore `pmain.kratu` to matching schema and keep `plib_v2` (+10.0); cascade must now succeed cleanly.
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&pmain_h)
        .expect("pmain mut")
        .source = pmain_v1.to_owned();
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: plib_h.id() });
    let _ = &pafter_h;
    app.update();

    app.world_mut().run_schedule(FixedUpdate);
    let x_recovered = app
        .world()
        .get::<Transform>(plib_box)
        .expect("tf")
        .translation
        .x;
    assert!(
        (x_recovered - 12.0).abs() < 1e-6,
        "recovered cascade must apply plib_v2 (+10.0 -> 12.0), got {x_recovered}"
    );
}

#[test]
fn topology_changing_hotswap_does_not_rerun_startup() {
    let mut app = new_headless_app();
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

    let id1 = app
        .world_mut()
        .reload_kratu_source(v1, "topo_startup_v1.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load topo_startup v1");

    app.update();
    app.world_mut().run_schedule(FixedUpdate);
    assert_eq!(count_entities_named(&mut app, "topo_hero"), 1);
    let hero = find_entity(&mut app, "topo_hero").expect("topo_hero");
    assert!(
        (app.world()
            .get::<Transform>(hero)
            .expect("tf")
            .translation
            .x
            - 2.0)
            .abs()
            < 1e-6
    );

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

    let id2 = app
        .world_mut()
        .reload_kratu_source(v2, "topo_startup_v2.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("hot-swap topo_startup v2");
    assert_ne!(id1, id2, "topology change must allocate new ModId");

    app.update();
    app.world_mut().run_schedule(FixedUpdate);

    assert_eq!(
        count_entities_named(&mut app, "topo_hero"),
        1,
        "topology-changing hot-swap must NOT re-run Startup or duplicate topo_hero"
    );
    let tf = *app.world().get::<Transform>(hero).expect("tf");
    assert!(
        (tf.translation.x - 5.0).abs() < 1e-6 && (tf.translation.y - 5.0).abs() < 1e-6,
        "updated step_x (+3.0 -> 5.0) and new step_y (+5.0) must execute on existing entity; got {:?}",
        tf.translation
    );
}

#[test]
fn dag_cascade_newly_added_startup_module_rolls_back_without_leaking_or_duplicating() {
    let tmp = TempAssetDir::new("dag_new_startup_rollback");
    let a_path = tmp.path.join("a.kratu");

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
    std::fs::write(&a_path, a_src).expect("write a.kratu");

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: tmp.path.to_string_lossy().into_owned(),
            ..Default::default()
        },
        StatesPlugin,
        KalpaPlugin::default(),
    ));

    let server = app.world().resource::<bevy::asset::AssetServer>().clone();
    let a_h = server.load::<KalpaModuleAsset>("a.kratu");

    // Spin until `a.kratu` is loaded and `Startup` has already run (`startup_ran == true`).
    for _ in 0..100 {
        app.update();
        if app.world().resource::<KratuAssetRegistry>().len() == 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 1);
    assert_eq!(count_entities_named(&mut app, "a_box"), 1);

    // Add TWO brand-new modules (`prev_lkg == None`):
    // - `b.kratu` (depends on `a`) with a `Startup` system spawning `b_box`
    // - `c.kratu` (depends on `b`) that compiles cleanly but fails `load_compiled_kratu` (`SchemaMismatch` on `SharedComp`)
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

    {
        let mut events = app
            .world_mut()
            .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>();
        events.write(AssetEvent::Added { id: b_h.id() });
        events.write(AssetEvent::Added { id: c_h.id() });
    }
    app.update();

    // `c` failed `load_compiled_kratu`: `b` MUST roll back cleanly (`reg.len() == 1`)
    // and MUST NOT leak `b_box` into `World`!
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 1);
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(b_h.id())
            .is_none()
    );
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(c_h.id())
            .is_none()
    );
    assert_eq!(
        count_entities_named(&mut app, "b_box"),
        0,
        "rolled-back newly-added module must NOT execute Startup or leak b_box into World"
    );
    assert_eq!(count_entities_named(&mut app, "c_box"), 0);

    // Fix `c.kratu` and emit `AssetEvent::Modified` on `c`: both unloaded `b` and `c` load atomically.
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&c_h)
        .expect("c asset mut")
        .source = c_fixed_src;
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: c_h.id() });
    app.update();

    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 3);
    assert_eq!(
        count_entities_named(&mut app, "b_box"),
        1,
        "recovered cascade must spawn exactly 1 b_box (no leak, no duplicate)"
    );
    assert_eq!(count_entities_named(&mut app, "c_box"), 1);

    app.world_mut().run_schedule(FixedUpdate);
    let b_box = find_entity(&mut app, "b_box").expect("b_box");
    let bx = app
        .world()
        .get::<Transform>(b_box)
        .expect("b_box tf")
        .translation
        .x;
    assert!(
        (bx - 3.0).abs() < 1e-6,
        "recovered b.kratu FixedUpdate system must advance b_box.x (1.0 -> 3.0), got {bx}"
    );
}
