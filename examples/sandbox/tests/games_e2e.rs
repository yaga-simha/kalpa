//! Headless E2E verification suite for all 8 playable Kratu arcade games (`coliseum_fx` + 8
//! cartridges) and live hot-reload / POD-migration / asset-sync contracts.
//!
//! # Intent
//! Prove that every game script under `examples/sandbox/assets/scripts/games/` compiles cleanly
//! with zero warnings, references valid PNG/WESL assets, executes interactively in a deterministic
//! 60 Hz headless Bevy `App`, switches cleanly in one `World`, and supports live `F10` hot-patching,
//! `ClmConfig` POD field migration, `coliseum_fx -> coliseum` DAG cascades, LKG rollbacks, and
//! `KalpaSyncPlugin` `PostUpdate` material synchronization.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Once, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
use kalpa::runtime::{
    AbstractMaterial, CameraParams, DEFAULT_MOD_HEAP_LIMIT, EntityName, KalpaDespawnOnExit,
    KalpaLogLayer, KalpaModuleAsset, KalpaPlugin, KalpaWorldExt, KratuAssetRegistry, LightParams,
    LogRingBuffer, MeshSource, ModId, ModLoadError, ShaderUniforms, SurfaceAssets, SurfaceParams,
    build_host_schema, host_api_syms,
};

/// Embedded `.kratu` scripts for all 9 game files (`coliseum_fx` + 8 playable games).
const NEON_BREAKER_SRC: &str = include_str!("../assets/scripts/games/neon_breaker.kratu");
const CYBER_SNAKE_SRC: &str = include_str!("../assets/scripts/games/cyber_snake.kratu");
const ASTRO_VECTOR_SRC: &str = include_str!("../assets/scripts/games/astro_vector.kratu");
const DUNGEON_TACTICS_SRC: &str = include_str!("../assets/scripts/games/dungeon_tactics.kratu");
const SKY_HOPPER_SRC: &str = include_str!("../assets/scripts/games/sky_hopper.kratu");
const ORBITAL_TD_SRC: &str = include_str!("../assets/scripts/games/orbital_td.kratu");
const MARBLE_LABYRINTH_SRC: &str = include_str!("../assets/scripts/games/marble_labyrinth.kratu");
const COLISEUM_FX_SRC: &str = include_str!("../assets/scripts/games/coliseum_fx.kratu");
const COLISEUM_SRC: &str = include_str!("../assets/scripts/games/coliseum.kratu");

/// Ordered list of all 9 `.kratu` files verified by compilation and asset checks.
const ALL_SCRIPTS: [(&str, &str); 9] = [
    ("neon_breaker.kratu", NEON_BREAKER_SRC),
    ("cyber_snake.kratu", CYBER_SNAKE_SRC),
    ("astro_vector.kratu", ASTRO_VECTOR_SRC),
    ("dungeon_tactics.kratu", DUNGEON_TACTICS_SRC),
    ("sky_hopper.kratu", SKY_HOPPER_SRC),
    ("orbital_td.kratu", ORBITAL_TD_SRC),
    ("marble_labyrinth.kratu", MARBLE_LABYRINTH_SRC),
    ("coliseum_fx.kratu", COLISEUM_FX_SRC),
    ("coliseum.kratu", COLISEUM_SRC),
];

/// PNG magic header (`\x89PNG\r\n\x1a\n`).
const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Shared `KalpaLogLayer` attached once to Bevy's global `tracing` subscriber.
static GLOBAL_LOG_LAYER: OnceLock<KalpaLogLayer> = OnceLock::new();
static LOG_PLUGIN_INIT: Once = Once::new();

fn attach_global_log_layer(_app: &mut App) -> Option<BoxedLayer> {
    let layer = GLOBAL_LOG_LAYER.get_or_init(KalpaLogLayer::default).clone();
    Some(Box::new(layer))
}

/// Resolves `examples/sandbox/assets` on disk from `CARGO_MANIFEST_DIR`.
fn sandbox_assets_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}

/// Builds a deterministic 60 Hz headless `App` matching Kalpa's E2E test harness conventions.
fn new_headless_app() -> App {
    let mut app = App::new();
    let _ = GLOBAL_LOG_LAYER.get_or_init(KalpaLogLayer::default);
    LOG_PLUGIN_INIT.call_once(|| {
        app.add_plugins(LogPlugin {
            filter: format!("{}cranelift_jit=warn", bevy::log::DEFAULT_FILTER),
            custom_layer: attach_global_log_layer,
            ..default()
        });
    });
    app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app
}

/// Builds a deterministic 60 Hz headless `App` backed by `AssetPlugin` rooted at `asset_dir`.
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
        KalpaPlugin::default(),
    ));
    app.init_asset::<Shader>();
    app.init_asset::<Image>();
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app
}

/// Compiles `src` with zero parse/sema warnings and loads it into `app` via `load_compiled_kratu`.
fn compile_and_load(app: &mut App, src: &str, name: &str) -> ModId {
    let schema = build_host_schema(app.world());
    let parsed = kratu::parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "{name} parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)
        .unwrap_or_else(|err| panic!("{name} sema failed: {err:#?}"));
    assert!(warnings.is_empty(), "{name} sema warnings: {warnings:#?}");
    let compiled = kratu::compile_jit(&mir, &host_api_syms())
        .unwrap_or_else(|err| panic!("{name} compile_jit failed: {err}"));
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .unwrap_or_else(|err| panic!("{name} load_compiled_kratu failed: {err}"))
}

/// Steps `app` for `ticks` deterministic frames.
fn step_frames(app: &mut App, ticks: usize) {
    for _ in 0..ticks {
        app.update();
    }
}

/// Presses `key`, updates one frame (`just_pressed`), then releases and clears input.
fn tap_key(app: &mut App, key: KeyCode) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    app.update();
    let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
    keys.release(key);
    keys.clear();
}

/// Holds `keys` across `ticks` consecutive frames, then releases and clears input.
fn hold_keys_for(app: &mut App, hold: &[KeyCode], ticks: usize) {
    {
        let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        for &key in hold {
            input.press(key);
        }
    }
    step_frames(app, ticks);
    {
        let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        for &key in hold {
            input.release(key);
        }
        input.clear();
    }
}

/// Finds the first entity whose [`EntityName`] or [`Name`] matches `target`.
fn find_named(app: &mut App, target: &str) -> Option<Entity> {
    let world = app.world_mut();
    let mut query = world.query::<(Entity, Option<&EntityName>, Option<&Name>)>();
    query.iter(world).find_map(|(entity, en, bn)| {
        let hit =
            en.is_some_and(|n| n.0.as_str() == target) || bn.is_some_and(|n| n.as_str() == target);
        hit.then_some(entity)
    })
}

/// Returns `find_named(app, target)` or panics with context.
fn expect_named(app: &mut App, target: &str) -> Entity {
    find_named(app, target).unwrap_or_else(|| panic!("expected entity named `{target}`"))
}

/// Counts entities carrying component `T`.
fn count_with<T: Component>(app: &mut App) -> usize {
    app.world_mut()
        .query_filtered::<Entity, With<T>>()
        .iter(app.world())
        .count()
}

/// Asserts that no guest `assert!` failure or `kratu_jit` module fault was logged into
/// `LogRingBuffer` / `KalpaLogLayer` for `context`.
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

/// Despawns all dynamic game entities in `world` while leaving non-game Bevy internals intact.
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

/// RAII temporary asset directory under `CARGO_TARGET_TMPDIR`.
struct TempAssetDir {
    path: PathBuf,
}

impl TempAssetDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "kalpa_games_e2e_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp asset dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, rel_path: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let full = self.path.join(rel_path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create temp asset subdir");
        }
        fs::write(&full, contents).expect("write temp asset file");
        full
    }
}

impl Drop for TempAssetDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Extracts all double-quoted string literals matching `"textures/*.png"` or `"shaders/*.wesl"`.
fn extract_asset_literals(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(start) = rest.find('"') {
        let after_start = &rest[start + 1..];
        let Some(end) = after_start.find('"') else {
            break;
        };
        let lit = &after_start[..end];
        if (lit.starts_with("textures/") && lit.ends_with(".png"))
            || (lit.starts_with("shaders/") && lit.ends_with(".wesl"))
        {
            out.push(lit.to_owned());
        }
        rest = &after_start[end + 1..];
    }
    out
}

/// Strips `//` line comments from `.wesl` shader source before checking binding syntax.
fn strip_line_comments(src: &str) -> String {
    src.lines()
        .map(|line| match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ============================================================================
// Suite 1: All 9 `.kratu` Scripts Zero-Warning Compile + JIT + Rust Transpile
// ============================================================================

#[test]
fn suite1_all_9_kratu_scripts_compile_jit_and_transpile_cleanly() {
    let app = new_headless_app();
    let schema = build_host_schema(app.world());
    let syms = host_api_syms();

    for (name, src) in ALL_SCRIPTS {
        let line_count = src.lines().count();
        assert!(
            line_count <= 300,
            "{name} exceeds 300 lines ({line_count} lines)"
        );

        let parsed = kratu::parse(src);
        assert!(
            parsed.diagnostics.is_empty(),
            "{name} parse diagnostics: {:?}",
            parsed.diagnostics
        );

        let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)
            .unwrap_or_else(|err| panic!("{name} sema failed: {err:#?}"));
        assert!(
            warnings.is_empty(),
            "{name} emitted semantic warnings: {warnings:#?}"
        );

        let compiled = kratu::compile_jit(&mir, &syms)
            .unwrap_or_else(|err| panic!("{name} compile_jit failed: {err}"));
        assert!(
            !compiled.metadata.name.is_empty(),
            "{name} compiled metadata name must not be empty"
        );

        let rust = kratu::transpile_rust(&mir)
            .unwrap_or_else(|err| panic!("{name} transpile_rust failed: {err}"));
        assert!(
            rust.starts_with("#![forbid(unsafe_code)]"),
            "{name} transpiled Rust must begin with #![forbid(unsafe_code)]"
        );
        assert!(
            rust.contains("use bevy::prelude::*;"),
            "{name} transpiled Rust missing `use bevy::prelude::*;`"
        );
        for forbidden in ["kalpa_runtime", "CmdBuf", ".probe(", "debug::gizmo_"] {
            assert!(
                !rust.contains(forbidden),
                "{name} transpiled Rust leaked forbidden token `{forbidden}`"
            );
        }
    }
}

// ============================================================================
// Suite 2: Asset Integrity Check
// ============================================================================

#[test]
fn suite2_asset_integrity_png_headers_and_wesl_bindings() {
    let assets_dir = sandbox_assets_dir();
    assert!(
        assets_dir.is_dir(),
        "missing sandbox assets dir at {}",
        assets_dir.display()
    );

    let mut referenced = BTreeSet::new();
    for (_, src) in ALL_SCRIPTS {
        for lit in extract_asset_literals(src) {
            referenced.insert(lit);
        }
    }
    // Include live F11 skin presets referenced by `arcade.rs`.
    for skin_rel in [
        "textures/skins/clm_aether_orig.png",
        "textures/skins/clm_solar_skin.png",
        "textures/skins/clm_void_skin.png",
    ] {
        referenced.insert(skin_rel.to_owned());
    }

    assert!(
        !referenced.is_empty(),
        "expected referenced texture and shader assets across the 9 scripts"
    );

    for rel in &referenced {
        let full = assets_dir.join(rel);
        assert!(full.is_file(), "missing referenced asset `{rel}`");
        let bytes = fs::read(&full).unwrap_or_else(|err| panic!("failed reading `{rel}`: {err}"));
        assert!(!bytes.is_empty(), "referenced asset `{rel}` is empty");
        if rel.ends_with(".png") {
            assert!(
                bytes.starts_with(&PNG_MAGIC),
                "PNG `{rel}` missing valid PNG magic header"
            );
        }
    }

    let shaders_dir = assets_dir.join("shaders");
    let entries = fs::read_dir(&shaders_dir).expect("read shaders dir");
    let mut wesl_count = 0usize;
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.extension().is_some_and(|ext| ext == "wesl") {
            wesl_count += 1;
            let raw = fs::read_to_string(&path).expect("read wesl file");
            let code = strip_line_comments(&raw);
            assert!(
                code.contains("@group(constants::MATERIAL_BIND_GROUP)"),
                "{} must use @group(constants::MATERIAL_BIND_GROUP)",
                path.display()
            );
            assert!(
                !code.contains("@group(2)"),
                "{} must never hardcode @group(2)",
                path.display()
            );
            assert!(
                !code.contains("#{MATERIAL_BIND_GROUP}"),
                "{} must never use legacy #{{MATERIAL_BIND_GROUP}}",
                path.display()
            );
            assert!(
                !code.contains("bevy_pbr::forward_io")
                    && !code.contains("bevy_pbr::mesh_view_bindings"),
                "{} must use Bevy 0.20.1 paths (`bevy_pbr::render::*`)",
                path.display()
            );
            assert!(
                code.contains("bevy_pbr::render::forward_io"),
                "{} must import `bevy_pbr::render::forward_io`",
                path.display()
            );
        }
    }
    let arcade_src =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/arcade.rs"))
            .expect("read arcade.rs");
    assert!(
        !arcade_src.contains("bevy_pbr::forward_io")
            && !arcade_src.contains("bevy_pbr::mesh_view_bindings"),
        "arcade.rs embedded presets must use `bevy_pbr::render::*`"
    );
    assert!(wesl_count >= 7, "expected at least 7 .wesl shaders on disk");
}

// ============================================================================
// Suite 3: All 8 Games Interactive Headless E2E Execution
// ============================================================================

#[test]
fn suite3_game1_neon_breaker_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, NEON_BREAKER_SRC, "neon_breaker");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let paddle = expect_named(&mut app, "brk_paddle");
    let ball = expect_named(&mut app, "brk_ball");
    let init_paddle_x = app
        .world()
        .get::<Transform>(paddle)
        .expect("tf")
        .translation
        .x;
    let init_ball_y = app
        .world()
        .get::<Transform>(ball)
        .expect("tf")
        .translation
        .y;

    hold_keys_for(&mut app, &[KeyCode::KeyD], 6);
    let moved_paddle_x = app
        .world()
        .get::<Transform>(paddle)
        .expect("tf")
        .translation
        .x;
    assert!(
        moved_paddle_x > init_paddle_x + 0.5,
        "paddle should move right on KeyD ({init_paddle_x} -> {moved_paddle_x})"
    );

    tap_key(&mut app, KeyCode::Space);
    step_frames(&mut app, 15);
    let launched_ball_y = app
        .world()
        .get::<Transform>(ball)
        .expect("tf")
        .translation
        .y;
    assert!(
        launched_ball_y > init_ball_y + 0.5,
        "ball should launch upward on Space ({init_ball_y} -> {launched_ball_y})"
    );

    tap_key(&mut app, KeyCode::KeyT);
    let skin = app
        .world()
        .get::<SurfaceAssets>(paddle)
        .expect("SurfaceAssets")
        .tex_paths[0]
        .as_str()
        .to_owned();
    assert_eq!(skin, "textures/brk_retro.png");

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game1 neon_breaker");
}

#[test]
fn suite3_game2_cyber_snake_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, CYBER_SNAKE_SRC, "cyber_snake");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let drone = expect_named(&mut app, "snk_drone");
    let apple = expect_named(&mut app, "snk_apple");
    let arena = expect_named(&mut app, "snk_arena_grid");
    let init_drone_pos = app.world().get::<Transform>(drone).expect("tf").translation;

    tap_key(&mut app, KeyCode::KeyW);
    step_frames(&mut app, 18);
    let moved_drone_pos = app.world().get::<Transform>(drone).expect("tf").translation;
    assert_ne!(
        moved_drone_pos, init_drone_pos,
        "drone should advance across 18 ticks"
    );

    tap_key(&mut app, KeyCode::KeyT);
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(apple)
            .expect("SurfaceAssets")
            .tex_paths[0]
            .as_str(),
        "textures/snk_jade.png"
    );
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(arena)
            .expect("SurfaceAssets")
            .frag_shader
            .as_str(),
        "shaders/live_fx.wesl"
    );

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game2 cyber_snake");
}

#[test]
fn suite3_game3_astro_vector_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, ASTRO_VECTOR_SRC, "astro_vector");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let ship = expect_named(&mut app, "ast_ship");
    let init_tf = *app.world().get::<Transform>(ship).expect("tf");

    hold_keys_for(
        &mut app,
        &[KeyCode::KeyA, KeyCode::KeyW, KeyCode::Space],
        16,
    );
    let next_tf = *app.world().get::<Transform>(ship).expect("tf");
    assert_ne!(
        next_tf.translation, init_tf.translation,
        "ship must thrust on KeyW"
    );
    assert_ne!(
        next_tf.rotation, init_tf.rotation,
        "ship must rotate on KeyA"
    );

    let bolt_count = {
        let world = app.world_mut();
        let mut q = world.query::<&MeshSource>();
        q.iter(world)
            .filter(|m| m.kind == 0 && m.dims == [0.32, 0.52, 0.06, 0.0])
            .count()
    };
    assert!(
        bolt_count >= 1,
        "firing Space should spawn AstBolt entities"
    );

    tap_key(&mut app, KeyCode::KeyT);
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(ship)
            .expect("SurfaceAssets")
            .tex_paths[0]
            .as_str(),
        "textures/ast_sheet_alt.png"
    );

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game3 astro_vector");
}

#[test]
fn suite3_game4_dungeon_tactics_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, DUNGEON_TACTICS_SRC, "dungeon_tactics");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let hero = expect_named(&mut app, "dng_hero");
    let init_x = app
        .world()
        .get::<Transform>(hero)
        .expect("tf")
        .translation
        .x;

    // Move right (tile (1,1) -> (2,1)), run EnemyTurn -> PlayerTurn, then cast firebolt (KeyJ).
    hold_keys_for(&mut app, &[KeyCode::KeyD], 2);
    step_frames(&mut app, 4);
    let moved_x = app
        .world()
        .get::<Transform>(hero)
        .expect("tf")
        .translation
        .x;
    assert!(
        moved_x > init_x + 0.5,
        "hero should step right on KeyD ({init_x} -> {moved_x})"
    );

    tap_key(&mut app, KeyCode::KeyJ);
    step_frames(&mut app, 12);

    tap_key(&mut app, KeyCode::KeyT);
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(hero)
            .expect("SurfaceAssets")
            .tex_paths[0]
            .as_str(),
        "textures/dng_tiles_ice.png"
    );

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game4 dungeon_tactics");
}

#[test]
fn suite3_game5_sky_hopper_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, SKY_HOPPER_SRC, "sky_hopper");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let craft = expect_named(&mut app, "hop_craft");
    let init_tf = *app.world().get::<Transform>(craft).expect("tf");

    tap_key(&mut app, KeyCode::KeyD);
    tap_key(&mut app, KeyCode::Space);
    step_frames(&mut app, 15);

    let next_tf = *app.world().get::<Transform>(craft).expect("tf");
    assert!(
        next_tf.translation.x > init_tf.translation.x + 0.5,
        "craft should shift right to lane +1 on KeyD"
    );
    assert!(
        next_tf.translation.y > init_tf.translation.y + 0.2,
        "craft should gain height on Space jump"
    );

    tap_key(&mut app, KeyCode::KeyT);
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(craft)
            .expect("SurfaceAssets")
            .tex_paths[0]
            .as_str(),
        "textures/hop_hull_alt.png"
    );

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game5 sky_hopper");
}

#[test]
fn suite3_game6_orbital_td_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, ORBITAL_TD_SRC, "orbital_td");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let cursor = expect_named(&mut app, "twd_cursor");
    let init_cursor_pos = app
        .world()
        .get::<Transform>(cursor)
        .expect("tf")
        .translation;

    // Place laser spire at pad 0, move cursor to pad 1, launch Wave 1.
    tap_key(&mut app, KeyCode::Digit1);
    tap_key(&mut app, KeyCode::KeyD);
    let moved_cursor_pos = app
        .world()
        .get::<Transform>(cursor)
        .expect("tf")
        .translation;
    assert_ne!(
        moved_cursor_pos, init_cursor_pos,
        "cursor should move to next pad on KeyD"
    );

    tap_key(&mut app, KeyCode::Space);
    step_frames(&mut app, 16);

    let (turrets, creeps) = {
        let world = app.world_mut();
        let mut q = world.query::<&MeshSource>();
        let mut turrets = 0usize;
        let mut creeps = 0usize;
        for m in q.iter(world) {
            if m.kind == 3 && m.dims == [0.3, 1.25, 0.0, 0.0] {
                turrets += 1;
            }
            if m.kind == 1 && m.dims == [0.42, 0.0, 0.0, 0.0] {
                creeps += 1;
            }
        }
        (turrets, creeps)
    };
    assert_eq!(turrets, 1, "Digit1 should build 1 laser turret");
    assert!(creeps >= 1, "Space should launch Wave 1 creeps");

    tap_key(&mut app, KeyCode::KeyT);
    let gold_skin_count = {
        let world = app.world_mut();
        let mut q = world.query::<&SurfaceAssets>();
        q.iter(world)
            .filter(|sa| sa.tex_paths[0].as_str() == "textures/twd_gold.png")
            .count()
    };
    assert!(
        gold_skin_count >= 9,
        "KeyT should switch 8 pads + turret to textures/twd_gold.png"
    );

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game6 orbital_td");
}

#[test]
fn suite3_game7_marble_labyrinth_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, MARBLE_LABYRINTH_SRC, "marble_labyrinth");
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let ball = expect_named(&mut app, "mrb_player");
    let init_x = app
        .world()
        .get::<Transform>(ball)
        .expect("tf")
        .translation
        .x;

    hold_keys_for(&mut app, &[KeyCode::KeyD], 16);
    let moved_x = app
        .world()
        .get::<Transform>(ball)
        .expect("tf")
        .translation
        .x;
    assert!(
        moved_x > init_x + 0.2,
        "marble should roll right on KeyD ({init_x} -> {moved_x})"
    );

    tap_key(&mut app, KeyCode::KeyT);
    let sa = app
        .world()
        .get::<SurfaceAssets>(ball)
        .expect("SurfaceAssets");
    assert_eq!(sa.tex_paths[0].as_str(), "textures/mrb_magma.png");
    assert_eq!(sa.frag_shader.as_str(), "shaders/plasma_core.wesl");

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game7 marble_labyrinth");
}

#[test]
fn suite3_game8_coliseum_interactive_e2e() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, COLISEUM_FX_SRC, "coliseum_fx");
    compile_and_load(&mut app, COLISEUM_SRC, "coliseum");
    app.update();
    app.update();

    assert!(count_with::<CameraParams>(&mut app) >= 1);
    let player = expect_named(&mut app, "clm_player");
    let boss = expect_named(&mut app, "clm_boss");
    let init_player_pos = app
        .world()
        .get::<Transform>(player)
        .expect("tf")
        .translation;
    let init_boss_pos = app.world().get::<Transform>(boss).expect("tf").translation;

    hold_keys_for(&mut app, &[KeyCode::KeyW, KeyCode::KeyD, KeyCode::KeyJ], 12);
    tap_key(&mut app, KeyCode::Digit1);
    step_frames(&mut app, 6);

    let next_player_pos = app
        .world()
        .get::<Transform>(player)
        .expect("tf")
        .translation;
    let next_boss_pos = app.world().get::<Transform>(boss).expect("tf").translation;
    assert_ne!(
        next_player_pos, init_player_pos,
        "player should move on KeyW+KeyD"
    );
    assert_ne!(
        next_boss_pos, init_boss_pos,
        "boss should orbit across frames"
    );

    let proj_count = {
        let world = app.world_mut();
        let mut q = world.query::<&MeshSource>();
        q.iter(world)
            .filter(|m| m.kind == 1 && (m.dims[0] == 0.18 || m.dims[0] == 0.24))
            .count()
    };
    assert!(proj_count >= 1, "KeyJ / Digit1 should spawn projectiles");

    tap_key(&mut app, KeyCode::KeyT);
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(player)
            .expect("SurfaceAssets")
            .tex_paths[0]
            .as_str(),
        "textures/clm_solar.png"
    );
    assert_eq!(
        app.world()
            .get::<SurfaceAssets>(boss)
            .expect("SurfaceAssets")
            .tex_paths[0]
            .as_str(),
        "textures/clm_solar.png"
    );

    assert!(app.world_mut().trigger_once_systems() >= 1);
    app.update();
    assert_no_guest_faults(&mut app, "game8 coliseum");
}

// ============================================================================
// Suite 4: Sequential 8-Game Cartridge Switching in ONE World
// ============================================================================

type CartridgeMods<'a> = &'a [(&'a str, &'a str)];
type CartridgeEntry<'a> = (&'a str, CartridgeMods<'a>, &'a str);

#[test]
fn suite4_sequential_8_game_cartridge_switching_in_one_world() {
    let mut app = new_headless_app();
    // Run one initial frame to simulate an already-running Arcade Studio host.
    app.update();

    let cartridges: [CartridgeEntry<'_>; 9] = [
        ("game1", &[("neon_breaker", NEON_BREAKER_SRC)], "brk_paddle"),
        ("game2", &[("cyber_snake", CYBER_SNAKE_SRC)], "snk_apple"),
        ("game3", &[("astro_vector", ASTRO_VECTOR_SRC)], "ast_ship"),
        (
            "game4",
            &[("dungeon_tactics", DUNGEON_TACTICS_SRC)],
            "dng_hero",
        ),
        ("game5", &[("sky_hopper", SKY_HOPPER_SRC)], "hop_craft"),
        ("game6", &[("orbital_td", ORBITAL_TD_SRC)], "twd_core"),
        (
            "game7",
            &[("marble_labyrinth", MARBLE_LABYRINTH_SRC)],
            "mrb_player",
        ),
        (
            "game8",
            &[("coliseum_fx", COLISEUM_FX_SRC), ("coliseum", COLISEUM_SRC)],
            "clm_player",
        ),
        (
            "game1_return",
            &[("neon_breaker", NEON_BREAKER_SRC)],
            "brk_paddle",
        ),
    ];

    for (label, mods, expected_entity) in cartridges {
        let mut loaded_ids = Vec::with_capacity(mods.len());
        for (mod_name, src) in mods {
            let schema = build_host_schema(app.world());
            let parsed = kratu::parse(src);
            assert!(parsed.diagnostics.is_empty(), "{label}:{mod_name} parse");
            let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)
                .unwrap_or_else(|e| panic!("{label}:{mod_name} sema failed: {e:#?}"));
            assert!(warnings.is_empty(), "{label}:{mod_name} warnings");
            let compiled = kratu::compile_jit(&mir, &host_api_syms())
                .unwrap_or_else(|e| panic!("{label}:{mod_name} compile failed: {e}"));
            match app
                .world_mut()
                .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
            {
                Ok(id) => loaded_ids.push(id),
                Err(ModLoadError::SchemaMismatch(name)) => {
                    panic!("{label}:{mod_name} hit unexpected SchemaMismatch({name})");
                }
                Err(err) => panic!("{label}:{mod_name} failed to load: {err}"),
            }
        }

        step_frames(&mut app, 3);
        assert!(
            find_named(&mut app, expected_entity).is_some(),
            "{label}: expected `{expected_entity}` to spawn after switching"
        );
        assert!(count_with::<CameraParams>(&mut app) >= 1, "{label}: camera");
        assert_no_guest_faults(&mut app, label);

        for id in loaded_ids.into_iter().rev() {
            app.world_mut()
                .unload_mod(id)
                .unwrap_or_else(|err| panic!("{label} unload_mod failed: {err}"));
        }
        despawn_all_game_entities(app.world_mut());
        app.update();
    }
}

// ============================================================================
// Suite 5: Hot-Patch, Resource POD Migration, DAG Cascade, LKG, & Sync
// ============================================================================

#[test]
fn suite5_neon_breaker_f10_hotpatch_preserves_mod_id_and_entities() {
    let mut app = new_headless_app();
    let mod_id = compile_and_load(&mut app, NEON_BREAKER_SRC, "neon_breaker_base");
    app.update();

    let ball = expect_named(&mut app, "brk_ball");
    let paddle = expect_named(&mut app, "brk_paddle");
    let brick_count = {
        let world = app.world_mut();
        let mut q = world.query::<&MeshSource>();
        q.iter(world)
            .filter(|m| m.kind == 0 && m.dims == [1.85, 0.62, 0.06, 0.0])
            .count()
    };
    assert_eq!(brick_count, 24);

    let patched = NEON_BREAKER_SRC.replacen(
        "const BRK_BALL_SPEED: f32 = 10.5; // @hotpatch-anchor",
        "const BRK_BALL_SPEED: f32 = 17.5; // @hotpatch-anchor",
        1,
    );
    assert_ne!(patched, NEON_BREAKER_SRC);
    let patched_id = compile_and_load(&mut app, &patched, "neon_breaker_f10");
    assert_eq!(
        patched_id, mod_id,
        "F10 hot-patch must swap in-place preserving ModId"
    );

    assert_eq!(expect_named(&mut app, "brk_ball"), ball);
    assert_eq!(expect_named(&mut app, "brk_paddle"), paddle);

    // Launch ball and confirm higher post-hotpatch speed (~17.5 vs 10.5) over 1 fixed tick.
    tap_key(&mut app, KeyCode::Space);
    let before = app.world().get::<Transform>(ball).expect("tf").translation;
    app.update();
    let after = app.world().get::<Transform>(ball).expect("tf").translation;
    let delta = (after - before).length();
    let expected_step = 17.5_f32 / 60.0;
    assert!(
        (delta - expected_step).abs() < 0.03,
        "post-hotpatch ball step should reflect 17.5 u/s (~{expected_step:.4}), got {delta:.4}"
    );
    assert_no_guest_faults(&mut app, "suite5 neon_breaker f10");
}

#[test]
fn suite5_coliseum_f10_hotpatch_migrates_clm_config_pod_fields() {
    let mut app = new_headless_app();
    compile_and_load(&mut app, COLISEUM_FX_SRC, "coliseum_fx");
    let _clm_id = compile_and_load(&mut app, COLISEUM_SRC, "coliseum_base");
    app.update();
    app.update();

    let player = expect_named(&mut app, "clm_player");
    let boss = expect_named(&mut app, "clm_boss");

    // Pre-hotpatch: 1 shot fires 1 projectile.
    tap_key(&mut app, KeyCode::KeyJ);
    let pre_proj = {
        let world = app.world_mut();
        let mut q = world.query::<&MeshSource>();
        q.iter(world)
            .filter(|m| m.kind == 1 && m.dims[0] == 0.18)
            .count()
    };
    assert_eq!(pre_proj, 1, "base Coliseum fires 1 projectile per shot");

    // Apply F10 hot-patch: CLM_OVERDRIVE 1.0 -> 2.2 AND append `overdrive_mult: f32 = 2.2` to ClmConfig.
    let mut patched = COLISEUM_SRC.replacen(
        "const CLM_OVERDRIVE: f32 = 1.0; // @hotpatch-anchor",
        "const CLM_OVERDRIVE: f32 = 2.2; // @hotpatch-anchor",
        1,
    );
    patched = patched.replacen(
        "} // @hotpatch-anchor-cfg",
        "    overdrive_mult: f32 = 2.2,\n} // @hotpatch-anchor-cfg",
        1,
    );
    assert_ne!(patched, COLISEUM_SRC);

    let _migrated_id = compile_and_load(&mut app, &patched, "coliseum_f10_migrated");
    app.update();

    assert_eq!(expect_named(&mut app, "clm_player"), player);
    assert_eq!(expect_named(&mut app, "clm_boss"), boss);

    // Wait out fire_cd and hold KeyW + KeyJ:
    // - ClmConfig.move_speed (8.5) must be preserved across POD resize migration!
    // - CLM_OVERDRIVE (2.2 > 1.5) must fire 3 projectiles!
    step_frames(&mut app, 12);
    let pos_before = app
        .world()
        .get::<Transform>(player)
        .expect("tf")
        .translation;
    hold_keys_for(&mut app, &[KeyCode::KeyW, KeyCode::KeyJ], 1);
    let pos_after = app
        .world()
        .get::<Transform>(player)
        .expect("tf")
        .translation;
    let dz = pos_before.z - pos_after.z;
    let expected_dz = 8.5_f32 / 60.0;
    assert!(
        (dz - expected_dz).abs() < 0.01,
        "preserved ClmConfig.move_speed=8.5 should advance z by ~{expected_dz:.4}, got {dz:.4}"
    );

    let post_proj = {
        let world = app.world_mut();
        let mut q = world.query::<&MeshSource>();
        q.iter(world)
            .filter(|m| m.kind == 1 && m.dims[0] == 0.18)
            .count()
    };
    assert!(
        post_proj >= 3,
        "CLM_OVERDRIVE=2.2 should spawn 3 projectiles on shot (got {post_proj})"
    );
    assert_no_guest_faults(&mut app, "suite5 coliseum f10 migration");
}

#[test]
fn suite5_coliseum_dag_cascade_lkg_rollback_and_sync_plugin() {
    let tmp = TempAssetDir::new("coliseum_dag_sync");
    tmp.write("scripts/games/coliseum_fx.kratu", COLISEUM_FX_SRC);
    tmp.write("scripts/games/coliseum.kratu", COLISEUM_SRC);

    // Copy referenced textures & shaders so `AssetServer` can also resolve them cleanly.
    let real_assets = sandbox_assets_dir();
    for rel in [
        "textures/clm_aether.png",
        "textures/clm_solar.png",
        "textures/clm_void.png",
        "shaders/neon_grid.wesl",
        "shaders/live_fx.wesl",
        "shaders/toon_rim.wesl",
        "shaders/hologram.wesl",
        "shaders/plasma_core.wesl",
    ] {
        let bytes = fs::read(real_assets.join(rel)).expect("read sandbox asset");
        tmp.write(rel, bytes);
    }

    let mut app = new_asset_app(tmp.path());
    let server = app.world().resource::<AssetServer>().clone();
    let clm_handle: Handle<KalpaModuleAsset> = server.load("scripts/games/coliseum.kratu");

    for _ in 0..120 {
        app.update();
        if app.world().resource::<KratuAssetRegistry>().len() >= 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        app.world().resource::<KratuAssetRegistry>().len(),
        2,
        "AssetServer must load both coliseum_fx and coliseum"
    );

    app.update();
    let player = expect_named(&mut app, "clm_player");
    let floor = expect_named(&mut app, "clm_floor");

    let fx_handle = {
        let clm_asset = app
            .world()
            .resource::<Assets<KalpaModuleAsset>>()
            .get(&clm_handle)
            .expect("coliseum asset");
        assert_eq!(clm_asset.imports, vec!["coliseum_fx".to_owned()]);
        assert_eq!(clm_asset.dependencies.len(), 1);
        clm_asset.dependencies[0].clone()
    };

    let prev_fx_mod = app
        .world()
        .resource::<KratuAssetRegistry>()
        .mod_id_for(fx_handle.id())
        .expect("fx mod id");
    let prev_clm_mod = app
        .world()
        .resource::<KratuAssetRegistry>()
        .mod_id_for(clm_handle.id())
        .expect("clm mod id");

    // 1. Live DAG cascade: edit `coliseum_fx.kratu` and emit AssetEvent::Modified.
    let patched_fx = COLISEUM_FX_SRC.replacen(
        "const CLM_FX_PULSE_AMP: f32 = 1.0; // @hotpatch-anchor-fx",
        "const CLM_FX_PULSE_AMP: f32 = 2.5; // @hotpatch-anchor-fx",
        1,
    );
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&fx_handle)
        .expect("fx asset mut")
        .source = patched_fx;
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: fx_handle.id() });
    // Frame 1 runs ModLifecycleFlush (compiling & swapping coliseum_fx -> coliseum);
    // Frame 2 runs FixedUpdate with the newly swapped CLM_FX_PULSE_AMP = 2.5.
    app.update();
    app.update();

    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(fx_handle.id()),
        Some(prev_fx_mod),
        "coliseum_fx should hot-swap in-place"
    );
    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(clm_handle.id()),
        Some(prev_clm_mod),
        "coliseum dependent should cascade in-place"
    );
    let floor_amp = app
        .world()
        .get::<ShaderUniforms>(floor)
        .expect("floor uniforms")
        .params[3][3];
    assert!(
        (floor_amp - 1.15 * 2.5).abs() < 1e-4,
        "expected floor pulse amplitude 2.875 after DAG cascade, got {floor_amp}"
    );

    // 2. Syntax-error LKG rollback: break `coliseum.kratu` and confirm gameplay stays alive.
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&clm_handle)
        .expect("clm asset mut")
        .source = format!("{COLISEUM_SRC}\nsys __lkg_broken {{ let x = ; }}\n");
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified {
            id: clm_handle.id(),
        });
    app.update();

    assert_eq!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(clm_handle.id()),
        Some(prev_clm_mod),
        "broken edit must preserve LKG coliseum ModId"
    );
    let pos_before = app
        .world()
        .get::<Transform>(player)
        .expect("tf")
        .translation;
    hold_keys_for(&mut app, &[KeyCode::KeyW], 3);
    let pos_after = app
        .world()
        .get::<Transform>(player)
        .expect("tf")
        .translation;
    assert!(
        pos_after.z < pos_before.z - 0.1,
        "LKG coliseum must remain playable after syntax-error rollback"
    );

    // 3. KalpaSyncPlugin PostUpdate sync on KeyT: verify `MeshMaterial3d<AbstractMaterial>` updates
    //    `extension.tex0` and `extension.frag_shader` cleanly.
    let obelisk = app
        .world_mut()
        .query_filtered::<Entity, With<SurfaceAssets>>()
        .iter(app.world())
        .find(|&e| {
            app.world()
                .get::<SurfaceAssets>(e)
                .is_some_and(|sa| sa.frag_shader.as_str() == "shaders/live_fx.wesl")
        })
        .expect("obelisk with live_fx.wesl");

    let pre_mat_handle = app
        .world()
        .get::<MeshMaterial3d<AbstractMaterial>>(obelisk)
        .expect("PostUpdate MeshMaterial3d")
        .0
        .clone();
    let (pre_tex0, pre_frag) = {
        let mats = app.world().resource::<Assets<AbstractMaterial>>();
        let mat = mats.get(&pre_mat_handle).expect("AbstractMaterial");
        (
            mat.extension.tex0.as_ref().map(|h| h.id()),
            mat.extension.frag_shader.as_ref().map(|h| h.id()),
        )
    };
    assert!(pre_tex0.is_some() && pre_frag.is_some());

    tap_key(&mut app, KeyCode::KeyT);
    let post_mat_handle = app
        .world()
        .get::<MeshMaterial3d<AbstractMaterial>>(obelisk)
        .expect("PostUpdate MeshMaterial3d after KeyT")
        .0
        .clone();
    let (post_tex0, post_frag) = {
        let mats = app.world().resource::<Assets<AbstractMaterial>>();
        let mat = mats
            .get(&post_mat_handle)
            .expect("AbstractMaterial after KeyT");
        (
            mat.extension.tex0.as_ref().map(|h| h.id()),
            mat.extension.frag_shader.as_ref().map(|h| h.id()),
        )
    };
    assert_ne!(
        post_tex0, pre_tex0,
        "KeyT SurfaceAssets.tex_paths[0] change must flow into AbstractMaterial.extension.tex0 in PostUpdate"
    );
    assert_ne!(
        post_frag, pre_frag,
        "KeyT SurfaceAssets.frag_shader change must flow into AbstractMaterial.extension.frag_shader in PostUpdate"
    );
    assert_no_guest_faults(&mut app, "suite5 dag cascade + sync");
}

#[test]
fn suite5_multi_reload_stress_lkg_rollback_and_recovery() {
    let tmp = TempAssetDir::new("multi_reload_stress");
    tmp.write("scripts/games/neon_breaker.kratu", NEON_BREAKER_SRC);

    let real_assets = sandbox_assets_dir();
    for rel in [
        "textures/brk_neon.png",
        "textures/brk_retro.png",
        "textures/brk_gold.png",
        "shaders/retro_crt_bg.wesl",
        "shaders/sprite_2d.wesl",
    ] {
        let bytes = fs::read(real_assets.join(rel)).expect("read sandbox asset");
        tmp.write(rel, bytes);
    }

    let mut app = new_asset_app(tmp.path());
    let server = app.world().resource::<AssetServer>().clone();
    let handle: Handle<KalpaModuleAsset> = server.load("scripts/games/neon_breaker.kratu");

    for _ in 0..120 {
        app.update();
        if !app.world().resource::<KratuAssetRegistry>().is_empty() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        app.world().resource::<KratuAssetRegistry>().len(),
        1,
        "AssetServer must load neon_breaker.kratu"
    );
    app.update();

    let initial_mod_id = app
        .world()
        .resource::<KratuAssetRegistry>()
        .mod_id_for(handle.id())
        .expect("initial neon_breaker ModId");
    let ball = expect_named(&mut app, "brk_ball");
    let paddle = expect_named(&mut app, "brk_paddle");

    // 1. Six consecutive valid in-place hot-reloads updating BRK_BALL_SPEED.
    for speed in [12.0_f32, 14.0, 16.0, 18.0, 20.0, 22.0] {
        let patched = NEON_BREAKER_SRC.replacen(
            "const BRK_BALL_SPEED: f32 = 10.5; // @hotpatch-anchor",
            &format!("const BRK_BALL_SPEED: f32 = {speed:.1}; // @hotpatch-anchor"),
            1,
        );
        assert_ne!(patched, NEON_BREAKER_SRC);
        app.world_mut()
            .resource_mut::<Assets<KalpaModuleAsset>>()
            .get_mut(&handle)
            .expect("asset mut")
            .source = patched;
        app.world_mut()
            .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
            .write(AssetEvent::Modified { id: handle.id() });
        app.update();
        app.update();

        let registry = app.world().resource::<KratuAssetRegistry>();
        assert!(
            !registry.has_lkg_failure(),
            "valid reload at speed={speed} must not set LKG failure"
        );
        assert_eq!(
            registry.mod_id_for(handle.id()),
            Some(initial_mod_id),
            "consecutive reload at speed={speed} must preserve ModId"
        );
        assert_eq!(expect_named(&mut app, "brk_ball"), ball);
        assert_eq!(expect_named(&mut app, "brk_paddle"), paddle);
    }

    // 2. Broken syntax edit followed by broken semantic edit: LKG must keep gameplay alive.
    for broken_src in [
        format!("{NEON_BREAKER_SRC}\nsys __lkg_broken {{ let x = ; }}\n"),
        NEON_BREAKER_SRC.replacen(
            "const BRK_BALL_SPEED: f32 = 10.5; // @hotpatch-anchor",
            "const BRK_BALL_SPEED: f32 = \"bad_type\"; // @hotpatch-anchor",
            1,
        ),
    ] {
        app.world_mut()
            .resource_mut::<Assets<KalpaModuleAsset>>()
            .get_mut(&handle)
            .expect("asset mut")
            .source = broken_src;
        app.world_mut()
            .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
            .write(AssetEvent::Modified { id: handle.id() });
        app.update();

        let registry = app.world().resource::<KratuAssetRegistry>();
        assert!(
            registry.has_lkg_failure(),
            "broken reload must record failure in KratuAssetRegistry"
        );
        assert_eq!(
            registry.mod_id_for(handle.id()),
            Some(initial_mod_id),
            "broken edit must retain LKG ModId"
        );
    }

    let paddle_x_before = app
        .world()
        .get::<Transform>(paddle)
        .expect("paddle tf")
        .translation
        .x;
    hold_keys_for(&mut app, &[KeyCode::KeyD], 4);
    let paddle_x_after = app
        .world()
        .get::<Transform>(paddle)
        .expect("paddle tf")
        .translation
        .x;
    assert!(
        paddle_x_after > paddle_x_before + 0.2,
        "LKG neon_breaker must stay responsive after consecutive broken edits"
    );

    // 3. Valid recovery edit clears LKG error and applies new speed (24.0 u/s).
    let recovered = NEON_BREAKER_SRC.replacen(
        "const BRK_BALL_SPEED: f32 = 10.5; // @hotpatch-anchor",
        "const BRK_BALL_SPEED: f32 = 24.0; // @hotpatch-anchor",
        1,
    );
    app.world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&handle)
        .expect("asset mut")
        .source = recovered;
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: handle.id() });
    app.update();
    app.update();

    {
        let registry = app.world().resource::<KratuAssetRegistry>();
        assert!(
            !registry.has_lkg_failure(),
            "valid recovery edit must clear LKG failure status"
        );
        assert_eq!(
            registry.mod_id_for(handle.id()),
            Some(initial_mod_id),
            "recovery after LKG must keep same ModId"
        );
    }

    tap_key(&mut app, KeyCode::Space);
    let before = app
        .world()
        .get::<Transform>(ball)
        .expect("ball tf")
        .translation;
    app.update();
    let after = app
        .world()
        .get::<Transform>(ball)
        .expect("ball tf")
        .translation;
    let step = (after - before).length();
    let expected = 24.0_f32 / 60.0;
    assert!(
        (step - expected).abs() < 0.04,
        "recovered ball speed should be ~{expected:.4}, got {step:.4}"
    );

    // 4. Consecutive direct JIT reloads on Coliseum (migration + follow-up constant patches).
    let mut clm_app = new_headless_app();
    compile_and_load(&mut clm_app, COLISEUM_FX_SRC, "coliseum_fx");
    let clm_id = compile_and_load(&mut clm_app, COLISEUM_SRC, "coliseum_base");
    clm_app.update();
    clm_app.update();
    let clm_player = expect_named(&mut clm_app, "clm_player");

    let mut migrated = COLISEUM_SRC.replacen(
        "} // @hotpatch-anchor-cfg",
        "    overdrive_mult: f32 = 2.2,\n} // @hotpatch-anchor-cfg",
        1,
    );
    for (idx, overdrive) in [1.8_f32, 2.2, 2.6].iter().enumerate() {
        let patched = migrated.replacen(
            "const CLM_OVERDRIVE: f32 = 1.0; // @hotpatch-anchor",
            &format!("const CLM_OVERDRIVE: f32 = {overdrive:.1}; // @hotpatch-anchor"),
            1,
        );
        let reloaded_id = compile_and_load(&mut clm_app, &patched, &format!("clm_reload_{idx}"));
        if idx == 0 {
            let _ = reloaded_id;
        }
        clm_app.update();
        assert_eq!(expect_named(&mut clm_app, "clm_player"), clm_player);
        migrated = patched;
    }
    let _ = clm_id;
    assert_no_guest_faults(&mut app, "suite5 multi-reload stress neon_breaker");
    assert_no_guest_faults(&mut clm_app, "suite5 multi-reload stress coliseum");
}

// ============================================================================
// Suite 6: Deterministic Multi-Tick Stability Across All 8 Games + coliseum_fx
// ============================================================================

fn assert_all_transforms_finite(app: &mut App, label: &str) {
    let world = app.world_mut();
    let mut q = world.query::<(Entity, &Transform)>();
    for (entity, tf) in q.iter(world) {
        assert!(
            tf.translation.is_finite(),
            "{label}: non-finite translation on {entity:?}: {:?}",
            tf.translation
        );
        assert!(
            tf.rotation.is_finite(),
            "{label}: non-finite rotation on {entity:?}: {:?}",
            tf.rotation
        );
        assert!(
            tf.scale.is_finite(),
            "{label}: non-finite scale on {entity:?}: {:?}",
            tf.scale
        );
    }
}

fn collect_sorted_named_transforms(app: &mut App) -> Vec<(String, Vec3, Quat)> {
    let world = app.world_mut();
    let mut q = world.query::<(&EntityName, &Transform)>();
    let mut rows: Vec<(String, Vec3, Quat)> = q
        .iter(world)
        .map(|(n, tf)| (n.0.as_str().to_owned(), tf.translation, tf.rotation))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

fn run_deterministic_pair(
    label: &str,
    mods: &[(&str, &str)],
    tap_sequence: &[KeyCode],
    hold_keys: &[KeyCode],
    hold_ticks: usize,
    tail_ticks: usize,
) {
    let mut app_a = new_headless_app();
    let mut app_b = new_headless_app();

    for &(mod_name, src) in mods {
        compile_and_load(&mut app_a, src, mod_name);
        compile_and_load(&mut app_b, src, mod_name);
    }

    step_frames(&mut app_a, 2);
    step_frames(&mut app_b, 2);

    for &key in tap_sequence {
        tap_key(&mut app_a, key);
        tap_key(&mut app_b, key);
    }
    if !hold_keys.is_empty() && hold_ticks > 0 {
        hold_keys_for(&mut app_a, hold_keys, hold_ticks);
        hold_keys_for(&mut app_b, hold_keys, hold_ticks);
    }

    step_frames(&mut app_a, tail_ticks);
    step_frames(&mut app_b, tail_ticks);

    assert_all_transforms_finite(&mut app_a, label);
    assert_all_transforms_finite(&mut app_b, label);
    assert_no_guest_faults(&mut app_a, label);
    assert_no_guest_faults(&mut app_b, label);

    assert_eq!(
        count_with::<Transform>(&mut app_a),
        count_with::<Transform>(&mut app_b),
        "{label}: Transform entity count diverged across deterministic runs"
    );

    let named_a = collect_sorted_named_transforms(&mut app_a);
    let named_b = collect_sorted_named_transforms(&mut app_b);
    assert_eq!(
        named_a.len(),
        named_b.len(),
        "{label}: named entity count diverged"
    );
    assert!(
        !named_a.is_empty(),
        "{label}: expected at least one named entity"
    );

    for ((na, pa, ra), (nb, pb, rb)) in named_a.iter().zip(named_b.iter()) {
        assert_eq!(na, nb, "{label}: named entity mismatch");
        assert!(
            pa.abs_diff_eq(*pb, 1e-5),
            "{label}: entity `{na}` translation diverged: {pa:?} vs {pb:?}"
        );
        assert!(
            ra.abs_diff_eq(*rb, 1e-5),
            "{label}: entity `{na}` rotation diverged: {ra:?} vs {rb:?}"
        );
    }
}

type DeterministicCase<'a> = (
    &'a str,
    CartridgeMods<'a>,
    &'a [KeyCode],
    &'a [KeyCode],
    usize,
    usize,
);

#[test]
fn suite6_all_games_deterministic_multi_tick_stability() {
    let cases: [DeterministicCase<'_>; 9] = [
        (
            "det_neon_breaker",
            &[("neon_breaker", NEON_BREAKER_SRC)],
            &[KeyCode::Space, KeyCode::KeyT],
            &[KeyCode::KeyD],
            12,
            60,
        ),
        (
            "det_cyber_snake",
            &[("cyber_snake", CYBER_SNAKE_SRC)],
            &[KeyCode::KeyW, KeyCode::KeyT],
            &[],
            0,
            60,
        ),
        (
            "det_astro_vector",
            &[("astro_vector", ASTRO_VECTOR_SRC)],
            &[KeyCode::KeyT],
            &[KeyCode::KeyA, KeyCode::KeyW, KeyCode::Space],
            15,
            60,
        ),
        (
            "det_dungeon_tactics",
            &[("dungeon_tactics", DUNGEON_TACTICS_SRC)],
            &[KeyCode::KeyJ, KeyCode::KeyT],
            &[KeyCode::KeyD],
            4,
            60,
        ),
        (
            "det_sky_hopper",
            &[("sky_hopper", SKY_HOPPER_SRC)],
            &[KeyCode::KeyD, KeyCode::Space, KeyCode::KeyT],
            &[],
            0,
            60,
        ),
        (
            "det_orbital_td",
            &[("orbital_td", ORBITAL_TD_SRC)],
            &[
                KeyCode::Digit1,
                KeyCode::KeyD,
                KeyCode::Space,
                KeyCode::KeyT,
            ],
            &[],
            0,
            60,
        ),
        (
            "det_marble_labyrinth",
            &[("marble_labyrinth", MARBLE_LABYRINTH_SRC)],
            &[KeyCode::KeyT],
            &[KeyCode::KeyD, KeyCode::KeyW],
            15,
            60,
        ),
        (
            "det_coliseum_fx",
            &[("coliseum_fx", COLISEUM_FX_SRC)],
            &[KeyCode::KeyT, KeyCode::KeyT],
            &[],
            0,
            90,
        ),
        (
            "det_coliseum_full",
            &[("coliseum_fx", COLISEUM_FX_SRC), ("coliseum", COLISEUM_SRC)],
            &[KeyCode::Digit1, KeyCode::KeyT],
            &[KeyCode::KeyW, KeyCode::KeyJ],
            10,
            60,
        ),
    ];

    for (label, mods, taps, holds, hold_ticks, tail_ticks) in cases {
        run_deterministic_pair(label, mods, taps, holds, hold_ticks, tail_ticks);
    }
}
