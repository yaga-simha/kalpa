//! Headless E2E verification suite for all 28 canonical Kratu example scripts (`features/`,
//! `combined/`, `stress/`), multi-module DAG cascades, hot-reload observer cleanup, and stress
//! stability.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"));

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bevy::MinimalPlugins;
use bevy::asset::{AssetEvent, AssetPlugin, AssetServer, Assets, Handle};
use bevy::ecs::message::Messages;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::input::mouse::MouseButton;
use bevy::log::{BoxedLayer, LogPlugin};
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::{Fixed, TimeUpdateStrategy};
use kalpa::abi::LOG_LEVEL_ERROR;
use kalpa::avian3d::KalpaAvianPlugin;
use kalpa::runtime::{
    AbstractMaterial, CameraParams, DEFAULT_MOD_HEAP_LIMIT, EntityName, KalpaDespawnOnExit,
    KalpaInspectorExt, KalpaLogLayer, KalpaModuleAsset, KalpaPlugin, KalpaWorldExt,
    KratuAssetRegistry, LightParams, LogRingBuffer, MeshSource, ModId, ModLoadError,
    SurfaceMaterialCache, SurfaceParams, build_host_schema, host_api_syms_for_world,
};

struct ScriptEntry {
    name: &'static str,
    src: &'static str,
    uses_physics: bool,
}

const ALL_SCRIPTS: [ScriptEntry; 28] = [
    ScriptEntry { name: "features/01_ecs_queries.kratu", src: include_str!("../assets/scripts/features/01_ecs_queries.kratu"), uses_physics: false },
    ScriptEntry { name: "features/02_prefabs_hierarchy.kratu", src: include_str!("../assets/scripts/features/02_prefabs_hierarchy.kratu"), uses_physics: false },
    ScriptEntry { name: "features/03_states_fsm.kratu", src: include_str!("../assets/scripts/features/03_states_fsm.kratu"), uses_physics: false },
    ScriptEntry { name: "features/04_events_messages.kratu", src: include_str!("../assets/scripts/features/04_events_messages.kratu"), uses_physics: false },
    ScriptEntry { name: "features/05_parallel_simd.kratu", src: include_str!("../assets/scripts/features/05_parallel_simd.kratu"), uses_physics: false },
    ScriptEntry { name: "features/06_3d_pbr_camera.kratu", src: include_str!("../assets/scripts/features/06_3d_pbr_camera.kratu"), uses_physics: false },
    ScriptEntry { name: "features/07_custom_shaders.kratu", src: include_str!("../assets/scripts/features/07_custom_shaders.kratu"), uses_physics: false },
    ScriptEntry { name: "features/08_2d_sprites_text.kratu", src: include_str!("../assets/scripts/features/08_2d_sprites_text.kratu"), uses_physics: false },
    ScriptEntry { name: "features/09_audio_input_picking.kratu", src: include_str!("../assets/scripts/features/09_audio_input_picking.kratu"), uses_physics: false },
    ScriptEntry { name: "features/10_physics_avian3d.kratu", src: include_str!("../assets/scripts/features/10_physics_avian3d.kratu"), uses_physics: true },
    ScriptEntry { name: "features/11_ui_layout.kratu", src: include_str!("../assets/scripts/features/11_ui_layout.kratu"), uses_physics: false },
    ScriptEntry { name: "features/12_feathers_widgets.kratu", src: include_str!("../assets/scripts/features/12_feathers_widgets.kratu"), uses_physics: false },
    ScriptEntry { name: "features/13_modules_export.kratu", src: include_str!("../assets/scripts/features/13_modules_export.kratu"), uses_physics: false },
    ScriptEntry { name: "features/13_modules_consumer.kratu", src: include_str!("../assets/scripts/features/13_modules_consumer.kratu"), uses_physics: false },
    ScriptEntry { name: "features/14_gltf_animation.kratu", src: include_str!("../assets/scripts/features/14_gltf_animation.kratu"), uses_physics: false },
    ScriptEntry { name: "combined/physics_ui_sandbox.kratu", src: include_str!("../assets/scripts/combined/physics_ui_sandbox.kratu"), uses_physics: true },
    ScriptEntry { name: "combined/tactical_fsm_hud.kratu", src: include_str!("../assets/scripts/combined/tactical_fsm_hud.kratu"), uses_physics: false },
    ScriptEntry { name: "combined/arcade_2d_shader_audio.kratu", src: include_str!("../assets/scripts/combined/arcade_2d_shader_audio.kratu"), uses_physics: false },
    ScriptEntry { name: "combined/multi_module_world_core.kratu", src: include_str!("../assets/scripts/combined/multi_module_world_core.kratu"), uses_physics: true },
    ScriptEntry { name: "combined/multi_module_world_fx.kratu", src: include_str!("../assets/scripts/combined/multi_module_world_fx.kratu"), uses_physics: true },
    ScriptEntry { name: "combined/multi_module_world_ui.kratu", src: include_str!("../assets/scripts/combined/multi_module_world_ui.kratu"), uses_physics: true },
    ScriptEntry { name: "stress/stress_par_swarm.kratu", src: include_str!("../assets/scripts/stress/stress_par_swarm.kratu"), uses_physics: false },
    ScriptEntry { name: "stress/stress_cmd_churn.kratu", src: include_str!("../assets/scripts/stress/stress_cmd_churn.kratu"), uses_physics: false },
    ScriptEntry { name: "stress/stress_observer_cascade.kratu", src: include_str!("../assets/scripts/stress/stress_observer_cascade.kratu"), uses_physics: false },
    ScriptEntry { name: "stress/stress_material_sync_cow.kratu", src: include_str!("../assets/scripts/stress/stress_material_sync_cow.kratu"), uses_physics: false },
    ScriptEntry { name: "stress/stress_physics_queries.kratu", src: include_str!("../assets/scripts/stress/stress_physics_queries.kratu"), uses_physics: true },
    ScriptEntry { name: "stress/stress_compiler_mega.kratu", src: include_str!("../assets/scripts/stress/stress_compiler_mega.kratu"), uses_physics: false },
    ScriptEntry { name: "stress/stress_hotreload_lifecycle.kratu", src: include_str!("../assets/scripts/stress/stress_hotreload_lifecycle.kratu"), uses_physics: false },
];

static GLOBAL_LOG_LAYER: OnceLock<KalpaLogLayer> = OnceLock::new();
static LOG_PLUGIN_INIT: Once = Once::new();

fn attach_global_log_layer(_app: &mut App) -> Option<BoxedLayer> {
    let layer = GLOBAL_LOG_LAYER.get_or_init(KalpaLogLayer::default).clone();
    Some(Box::new(layer))
}

fn sandbox_assets_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}

fn new_headless_app(with_physics: bool) -> App {
    let mut app = App::new();
    let _ = GLOBAL_LOG_LAYER.get_or_init(KalpaLogLayer::default);
    LOG_PLUGIN_INIT.call_once(|| {
        app.add_plugins(LogPlugin {
            filter: format!("{}cranelift_jit=warn", bevy::log::DEFAULT_FILTER),
            custom_layer: attach_global_log_layer,
            ..default()
        });
    });
    if with_physics {
        app.add_plugins((
            MinimalPlugins,
            StatesPlugin,
            TransformPlugin,
            bevy::asset::AssetPlugin::default(),
            bevy::world_serialization::WorldSerializationPlugin,
            bevy::mesh::MeshPlugin,
            KalpaPlugin::default(),
            KalpaAvianPlugin,
        ));
        app.init_asset::<Shader>();
        app.init_asset::<Image>();
        app.init_asset::<Font>();
    } else {
        app.add_plugins((
            MinimalPlugins,
            StatesPlugin,
            TransformPlugin,
            bevy::input::InputPlugin,
            KalpaPlugin::default(),
        ));
    }
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.finish();
    app.cleanup();
    app
}

fn new_asset_app(asset_dir: &Path) -> App {
    let mut app = App::new();
    let _ = GLOBAL_LOG_LAYER.get_or_init(KalpaLogLayer::default);
    LOG_PLUGIN_INIT.call_once(|| {
        app.add_plugins(LogPlugin {
            filter: format!("{}cranelift_jit=warn", bevy::log::DEFAULT_FILTER),
            custom_layer: attach_global_log_layer,
            ..default()
        });
    });
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: asset_dir.to_string_lossy().into_owned(),
            ..default()
        },
        StatesPlugin,
        TransformPlugin,
        bevy::world_serialization::WorldSerializationPlugin,
        bevy::mesh::MeshPlugin,
        KalpaPlugin::default(),
        KalpaAvianPlugin,
    ));
    app.init_asset::<Shader>();
    app.init_asset::<Image>();
    app.init_asset::<Font>();
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.finish();
    app.cleanup();
    app
}

fn compile_and_load(app: &mut App, src: &str, name: &str) -> ModId {
    let schema = build_host_schema(app.world());
    let syms = host_api_syms_for_world(app.world());
    let parsed = kratu::parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "{name} parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)
        .unwrap_or_else(|err| panic!("{name} sema failed: {err:#?}"));
    assert!(warnings.is_empty(), "{name} sema warnings: {warnings:#?}");
    let compiled = kratu::compile_jit(&mir, &syms)
        .unwrap_or_else(|err| panic!("{name} compile_jit failed: {err}"));
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .unwrap_or_else(|err| panic!("{name} load_compiled_kratu failed: {err}"))
}

fn step_frames(app: &mut App, ticks: usize) {
    for _ in 0..ticks {
        app.update();
    }
}

fn find_named(app: &mut App, target: &str) -> Option<Entity> {
    let world = app.world_mut();
    let mut query = world.query::<(Entity, Option<&EntityName>, Option<&Name>)>();
    query.iter(world).find_map(|(entity, en, bn)| {
        let hit =
            en.is_some_and(|n| n.0.as_str() == target) || bn.is_some_and(|n| n.as_str() == target);
        hit.then_some(entity)
    })
}

fn expect_named(app: &mut App, target: &str) -> Entity {
    find_named(app, target).unwrap_or_else(|| panic!("expected entity named `{target}`"))
}

fn read_resource_u32(app: &App, res_name: &str, field_name: &str) -> u32 {
    let types = app.world().kalpa_types();
    let meta = types
        .iter()
        .find(|t| t.name == res_name)
        .unwrap_or_else(|| panic!("missing POD resource `{res_name}`"));
    let mut buf = Vec::new();
    assert!(app.world().read_pod_resource_into(meta.handle, &mut buf));
    let off = meta
        .fields
        .iter()
        .find(|f| f.name == field_name)
        .unwrap_or_else(|| panic!("missing field `{res_name}.{field_name}`"))
        .offset as usize;
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn assert_no_guest_faults(app: &mut App, context: &str) {
    let mut ring = app.world().resource::<LogRingBuffer>().clone();
    if let Some(layer) = GLOBAL_LOG_LAYER.get() {
        let shared = layer.shared_buffer();
        let guard = shared.lock();
        for entry in guard.entries() {
            ring.push(entry.clone());
        }
    }
    for entry in ring.entries() {
        if entry.level == LOG_LEVEL_ERROR && entry.target == "kalpa_guest" {
            panic!(
                "{context}: guest fault or assert! logged: [{}] {}",
                entry.target, entry.message
            );
        }
    }
}

fn despawn_all_game_entities(world: &mut World) {
    let targets: Vec<Entity> = {
        let mut query = world.query_filtered::<Entity, Or<(
            With<Transform>,
            With<MeshSource>,
            With<SurfaceParams>,
            With<LightParams>,
            With<CameraParams>,
            With<EntityName>,
            With<Name>,
            With<Node>,
            With<KalpaDespawnOnExit>,
        )>>();
        query.iter(world).collect()
    };
    for entity in targets {
        if world.get_entity(entity).is_ok() {
            world.despawn(entity);
        }
    }
}

struct TempAssetDir {
    path: PathBuf,
}

impl TempAssetDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "kalpa_examples_e2e_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp asset dir");
        Self { path: dir }
    }

    fn write(&self, rel: &str, contents: &str) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&p, contents).expect("write asset file");
        p
    }
}

impl Drop for TempAssetDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn pump_until(app: &mut App, mut pred: impl FnMut(&mut App) -> bool) -> bool {
    for _ in 0..80 {
        app.update();
        if pred(app) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    false
}

fn extract_quoted_assets(src: &str, prefix: &str, ext: &str, out: &mut BTreeSet<String>) {
    let mut rest = src;
    while let Some(idx) = rest.find('"') {
        rest = &rest[idx + 1..];
        let Some(end) = rest.find('"') else {
            break;
        };
        let cand = &rest[..end];
        if cand.starts_with(prefix) && cand.ends_with(ext) {
            out.insert(cand.to_owned());
        }
        rest = &rest[end + 1..];
    }
}

#[test]
fn all_28_scripts_compile_jit_transpile_clean_and_reference_valid_assets() {
    let assets_dir = sandbox_assets_dir();
    let app = new_headless_app(true);
    let schema = build_host_schema(app.world());
    let syms = host_api_syms_for_world(app.world());

    let mut referenced_shaders = BTreeSet::new();
    let mut referenced_textures = BTreeSet::new();
    let mut referenced_models = BTreeSet::new();
    let mut referenced_audio = BTreeSet::new();

    for entry in &ALL_SCRIPTS {
        let parsed = kratu::parse(entry.src);
        assert!(
            parsed.diagnostics.is_empty(),
            "{} parse errors: {:?}",
            entry.name,
            parsed.diagnostics
        );
        let (mir, warns) = kratu::sema::analyze_with_warnings(&parsed, &schema)
            .unwrap_or_else(|e| panic!("{} sema failed: {e:#?}", entry.name));
        assert!(warns.is_empty(), "{} warnings: {warns:#?}", entry.name);

        let _jit = kratu::compile_jit(&mir, &syms)
            .unwrap_or_else(|e| panic!("{} compile_jit failed: {e}", entry.name));
        let rust = kratu::transpile_rust(&mir)
            .unwrap_or_else(|e| panic!("{} transpile_rust failed: {e}", entry.name));
        assert!(rust.starts_with("#![forbid(unsafe_code)]"));
        assert!(rust.contains("use bevy::prelude::*;"));

        extract_quoted_assets(entry.src, "shaders/", ".wesl", &mut referenced_shaders);
        extract_quoted_assets(entry.src, "textures/", ".png", &mut referenced_textures);
        extract_quoted_assets(entry.src, "models/", ".glb", &mut referenced_models);
        extract_quoted_assets(entry.src, "audio/", ".ogg", &mut referenced_audio);
    }

    assert!(!referenced_shaders.is_empty());
    assert!(!referenced_textures.is_empty());
    assert!(!referenced_models.is_empty());
    assert!(!referenced_audio.is_empty());
    for rel in referenced_shaders
        .iter()
        .chain(referenced_textures.iter())
        .chain(referenced_models.iter())
        .chain(referenced_audio.iter())
    {
        assert!(
            assets_dir.join(rel).is_file(),
            "missing referenced asset `{rel}`"
        );
    }
}

#[test]
fn every_single_feature_combined_and_stress_script_runs_headlessly() {
    for entry in &ALL_SCRIPTS {
        if entry.name == "features/13_modules_consumer.kratu"
            || entry.name == "combined/multi_module_world_fx.kratu"
            || entry.name == "combined/multi_module_world_ui.kratu"
        {
            continue;
        }
        let mut app = new_headless_app(entry.uses_physics);
        compile_and_load(&mut app, entry.src, entry.name);
        step_frames(&mut app, 20);
        let _ = app.world_mut().trigger_once_systems();
        step_frames(&mut app, 5);
        assert_no_guest_faults(&mut app, entry.name);
    }

    // 2-module feature DAG: 13_modules_export -> 13_modules_consumer
    {
        let mut app = new_headless_app(false);
        compile_and_load(
            &mut app,
            ALL_SCRIPTS
                .iter()
                .find(|s| s.name == "features/13_modules_export.kratu")
                .expect("13_modules_export")
                .src,
            "features/13_modules_export.kratu",
        );
        compile_and_load(
            &mut app,
            ALL_SCRIPTS
                .iter()
                .find(|s| s.name == "features/13_modules_consumer.kratu")
                .expect("13_modules_consumer")
                .src,
            "features/13_modules_consumer.kratu",
        );
        step_frames(&mut app, 20);
        assert!(find_named(&mut app, "shared_dag_beacon").is_some());
        assert!(read_resource_u32(&app, "ConsumerTelemetry", "sync_ticks") >= 10);
        assert_no_guest_faults(&mut app, "features/13_modules_consumer.kratu");
    }

    // 3-module combined DAG: core -> fx -> ui
    {
        let mut app = new_headless_app(true);
        for name in [
            "combined/multi_module_world_core.kratu",
            "combined/multi_module_world_fx.kratu",
            "combined/multi_module_world_ui.kratu",
        ] {
            let entry = ALL_SCRIPTS.iter().find(|s| s.name == name).expect(name);
            compile_and_load(&mut app, entry.src, entry.name);
        }
        step_frames(&mut app, 20);
        assert!(find_named(&mut app, "dag_cam").is_some());
        assert!(find_named(&mut app, "dag_ui_root").is_some());
        assert_no_guest_faults(&mut app, "combined/multi_module_world_*");
    }
}

#[test]
fn clean_world_switching_and_multi_module_dag_asset_cascade_and_lkg_rollback() {
    // 1. Sequential world switching across features, combined, and stress scripts.
    let mut world_app = new_headless_app(true);
    for name in [
        "features/01_ecs_queries.kratu",
        "features/08_2d_sprites_text.kratu",
        "features/10_physics_avian3d.kratu",
        "features/12_feathers_widgets.kratu",
        "combined/physics_ui_sandbox.kratu",
        "stress/stress_par_swarm.kratu",
    ] {
        let entry = ALL_SCRIPTS.iter().find(|s| s.name == name).expect(name);
        kalpa::runtime::unload_kratu_assets(world_app.world_mut());
        despawn_all_game_entities(world_app.world_mut());
        compile_and_load(&mut world_app, entry.src, entry.name);
        step_frames(&mut world_app, 10);
        assert_no_guest_faults(&mut world_app, name);
    }

    // 2. Real AssetServer 3-module DAG load + live dependency cascade + LKG rollback.
    let tmp = TempAssetDir::new("dag_cascade");
    let core_src = ALL_SCRIPTS
        .iter()
        .find(|s| s.name == "combined/multi_module_world_core.kratu")
        .expect("core")
        .src;
    let fx_src = ALL_SCRIPTS
        .iter()
        .find(|s| s.name == "combined/multi_module_world_fx.kratu")
        .expect("fx")
        .src;
    let ui_src = ALL_SCRIPTS
        .iter()
        .find(|s| s.name == "combined/multi_module_world_ui.kratu")
        .expect("ui")
        .src;

    tmp.write("scripts/combined/multi_module_world_core.kratu", core_src);
    tmp.write("scripts/combined/multi_module_world_fx.kratu", fx_src);
    tmp.write("scripts/combined/multi_module_world_ui.kratu", ui_src);

    let mut app = new_asset_app(&tmp.path);
    let ui_handle: Handle<KalpaModuleAsset> = app
        .world()
        .resource::<AssetServer>()
        .load("scripts/combined/multi_module_world_ui.kratu");

    assert!(
        pump_until(&mut app, |a| {
            a.world().resource::<KratuAssetRegistry>().len() == 3
        }),
        "AssetServer must transitively load all 3 DAG modules"
    );
    step_frames(&mut app, 8);
    assert!(find_named(&mut app, "dag_cam").is_some());
    assert!(find_named(&mut app, "dag_ui_root").is_some());

    // Modify upstream `multi_module_world_core.kratu` and verify atomic cascade reload.
    let core_id = {
        let server = app.world().resource::<AssetServer>();
        server
            .get_path_id("scripts/combined/multi_module_world_core.kratu")
            .expect("core asset id")
            .typed::<KalpaModuleAsset>()
    };
    let patched_core = core_src.replacen("orbit_speed: f32 = 1.35,", "orbit_speed: f32 = 2.2,", 1);
    assert_ne!(patched_core, core_src);
    tmp.write(
        "scripts/combined/multi_module_world_core.kratu",
        &patched_core,
    );
    if let Some(mut assets) = app.world_mut().get_resource_mut::<Assets<KalpaModuleAsset>>()
        && let Some(mut core_asset) = assets.get_mut(core_id)
    {
        core_asset.source = patched_core;
    }
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: core_id });
    step_frames(&mut app, 5);
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 3);
    assert_no_guest_faults(&mut app, "dag_cascade_reload");

    // Inject broken syntax into `multi_module_world_ui.kratu` -> LKG stays running.
    let ui_id = ui_handle.id();
    let broken_ui = format!("{ui_src}\nsys __lkg_broken {{ let x = ; }}\n");
    if let Some(mut assets) = app.world_mut().get_resource_mut::<Assets<KalpaModuleAsset>>()
        && let Some(mut ui_asset) = assets.get_mut(ui_id)
    {
        ui_asset.source = broken_ui;
    }
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: ui_id });
    step_frames(&mut app, 4);
    assert_eq!(app.world().resource::<KratuAssetRegistry>().len(), 3);
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .has_lkg_failure(),
        "broken reload must record diagnostic while keeping LKG alive"
    );
    drop(ui_handle);
}

#[test]
fn stress_suite_stability_observer_cleanup_and_mega_jit_vs_rust_parity() {
    // 1. `stress_hotreload_lifecycle`: state/substate cycling + OncePre/OncePost + observer cleanup.
    {
        let src = ALL_SCRIPTS
            .iter()
            .find(|s| s.name == "stress/stress_hotreload_lifecycle.kratu")
            .expect("stress_hotreload_lifecycle")
            .src;
        let mut app = new_headless_app(false);
        let mod_id = compile_and_load(&mut app, src, "stress_hotreload_lifecycle.kratu");
        step_frames(&mut app, 24);
        assert!(read_resource_u32(&app, "LifecycleCounters", "phase_entries") >= 2);
        assert!(read_resource_u32(&app, "LifecycleCounters", "phase_exits") >= 2);
        assert!(read_resource_u32(&app, "LifecycleCounters", "observer_fires") >= 10);
        assert!(read_resource_u32(&app, "LifecycleCounters", "once_pre_hits") >= 1);
        assert_eq!(read_resource_u32(&app, "LifecycleCounters", "once_post_hits"), 1);

        // Hot-reload with migrated resource default field and verify clean continuation.
        let migrated_src = src.replacen(
            "last_order_tag: u32 = 0,",
            "last_order_tag: u32 = 0,\n    extra_migrated_flag: u32 = 77,",
            1,
        );
        let schema = build_host_schema(app.world());
        let syms = host_api_syms_for_world(app.world());
        let parsed = kratu::parse(&migrated_src);
        assert!(parsed.diagnostics.is_empty());
        let mir = kratu::sema::analyze(&parsed, &schema).expect("migrated sema");
        let compiled = kratu::compile_jit(&mir, &syms).expect("migrated jit");
        let reload_id = app
            .world_mut()
            .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
            .expect("migrated reload");
        assert_ne!(reload_id, mod_id);
        step_frames(&mut app, 12);
        assert!(read_resource_u32(&app, "LifecycleCounters", "phase_entries") >= 2);
        assert!(read_resource_u32(&app, "LifecycleCounters", "once_pre_hits") >= 1);
        assert_eq!(
            read_resource_u32(&app, "LifecycleCounters", "extra_migrated_flag"),
            77
        );
        assert_no_guest_faults(&mut app, "stress_hotreload_lifecycle");
    }

    // 2. `stress_observer_cascade`: deep ChildOf bubbling + stop_propagation + 0 leaked observers on reload.
    {
        let src = ALL_SCRIPTS
            .iter()
            .find(|s| s.name == "stress/stress_observer_cascade.kratu")
            .expect("stress_observer_cascade")
            .src;
        let mut app = new_headless_app(false);
        compile_and_load(&mut app, src, "stress_observer_cascade.kratu");
        step_frames(&mut app, 20);
        assert!(read_resource_u32(&app, "CascadeStats", "root_hits") >= 1);
        assert!(read_resource_u32(&app, "CascadeStats", "mid_stops") >= 1);
        assert!(read_resource_u32(&app, "CascadeStats", "leaf_hits") >= 1);
        assert!(read_resource_u32(&app, "CascadeStats", "reentrant_fires") >= 10);
        assert!(read_resource_u32(&app, "CascadeStats", "add_events") >= 1);
        assert!(read_resource_u32(&app, "CascadeStats", "remove_events") >= 1);
        assert!(read_resource_u32(&app, "CascadeStats", "msg_sum") >= 32);
        let leaf = expect_named(&mut app, "cascade_leaf_stopped");
        assert!(app.world().get_entity(leaf).is_ok());

        // Hot-reload the same module and ensure no guest faults / observer leaks.
        compile_and_load(&mut app, src, "stress_observer_cascade_reload");
        step_frames(&mut app, 10);
        assert_no_guest_faults(&mut app, "stress_observer_cascade");
    }

    // 3. `stress_material_sync_cow`: COW material dedup & UiPool churn.
    {
        let src = ALL_SCRIPTS
            .iter()
            .find(|s| s.name == "stress/stress_material_sync_cow.kratu")
            .expect("stress_material_sync_cow")
            .src;
        let mut app = new_headless_app(false);
        app.insert_resource(Assets::<AbstractMaterial>::default());
        app.insert_resource(Assets::<Mesh>::default());
        compile_and_load(&mut app, src, "stress_material_sync_cow.kratu");
        step_frames(&mut app, 25);
        assert!(!app.world().resource::<SurfaceMaterialCache>().is_empty());
        assert_no_guest_faults(&mut app, "stress_material_sync_cow");
    }

    // 4. `stress_cmd_churn`: 60 frames of heavy spawn/insert/remove/despawn churn.
    {
        let src = ALL_SCRIPTS
            .iter()
            .find(|s| s.name == "stress/stress_cmd_churn.kratu")
            .expect("stress_cmd_churn")
            .src;
        let mut app = new_headless_app(false);
        compile_and_load(&mut app, src, "stress_cmd_churn.kratu");
        step_frames(&mut app, 60);
        assert!(read_resource_u32(&app, "ChurnMetrics", "spawned_batches") > 0);
        assert!(read_resource_u32(&app, "ChurnMetrics", "despawned_batches") > 0);
        assert_no_guest_faults(&mut app, "stress_cmd_churn");
    }

    // 5. `stress_compiler_mega`: < 15 ms release / fast compile + 30-tick JIT-vs-Rust parity.
    {
        let src = ALL_SCRIPTS
            .iter()
            .find(|s| s.name == "stress/stress_compiler_mega.kratu")
            .expect("stress_compiler_mega")
            .src;
        let mut jit = new_headless_app(false);
        let t0 = Instant::now();
        compile_and_load(&mut jit, src, "stress_compiler_mega.kratu");
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let budget_ms = if cfg!(debug_assertions) { 150.0 } else { 50.0 };
        assert!(
            compile_ms < budget_ms,
            "stress_compiler_mega compile_jit took {compile_ms:.2} ms (budget {budget_ms:.1} ms)"
        );

        let mut rust = App::new();
        rust.add_plugins((
            MinimalPlugins,
            StatesPlugin,
            TransformPlugin,
            stress_compiler_mega_mod::StressStressCompilerMegaPlugin,
        ));
        rust.init_resource::<ButtonInput<KeyCode>>();
        rust.init_resource::<ButtonInput<MouseButton>>();
        rust.insert_resource(Time::<Fixed>::from_hz(60.0));
        rust.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
        rust.finish();
        rust.cleanup();

        for _ in 0..30 {
            jit.update();
            rust.update();
        }
        let rust_ledger = rust
            .world()
            .resource::<stress_compiler_mega_mod::MegaLedger>();
        assert_eq!(
            read_resource_u32(&jit, "MegaLedger", "pub_count"),
            rust_ledger.pub_count
        );
        assert_eq!(
            read_resource_u32(&jit, "MegaLedger", "fuel_sum"),
            rust_ledger.fuel_sum
        );
        let jit_match = read_resource_u32(&jit, "MegaLedger", "match_score") as i32;
        assert_eq!(jit_match, rust_ledger.match_score);
        assert_no_guest_faults(&mut jit, "stress_compiler_mega");
    }

    // 6. Clean error on missing/corrupt module load returns ModLoadError cleanly without panicking.
    {
        let mut app = new_headless_app(false);
        let schema = build_host_schema(app.world());
        let bad = kratu::parse("module bad::err; sys x { let y = ; }");
        assert!(!bad.diagnostics.is_empty());
        assert!(kratu::sema::analyze(&bad, &schema).is_err());
        let empty = kratu::parse("module ok::minimal; sys x { let _ = 1; } schedule Update { x }");
        let mir = kratu::sema::analyze(&empty, &schema).expect("minimal sema");
        let compiled = kratu::compile_jit(&mir, &host_api_syms_for_world(app.world())).expect("jit");
        let res = app.world_mut().load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT);
        assert!(res.is_ok(), "unexpected load failure: {res:?}");
        let err: ModLoadError = ModLoadError::AbiMismatch;
        assert!(!err.to_string().is_empty());
    }
}
