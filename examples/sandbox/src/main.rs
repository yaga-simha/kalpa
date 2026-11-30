#![forbid(unsafe_code)]
//! Kalpa + Kratu 3D starter sandbox (`KalpaPlugin` + `VedPlugin` + live `.kratu`/`.wesl`).
//!
//! # Intent
//! Demonstrate the canonical Kalpa developer workflow: start from an idiomatic native Bevy
//! `0.20.1` 3D scene, attach [`KalpaPlugin`] and [`VedPlugin`], and let live `.kratu` scripts and
//! `.wesl` shaders drive and augment the 3D scene with sub-15 ms hot-reloads while VEd handles
//! runtime inspection and transport controls (`F12`).
//!
//! # How It Delivers
//!
//! ```text
//!  ┌──────────────────────────┐        ┌────────────────────────────────────────────┐
//!  │ VEd Overlay (F12)        │───────►│ SimTransport / POD Components / Resources  │
//!  │ (VedPlugin::default())   │        │ (live tweaking + Detach Cam + Mute/Once)   │
//!  └──────────────────────────┘        └─────────────────────┬──────────────────────┘
//!                                                            │
//!  ┌──────────────────────────┐                              ▼
//!  │ assets/scripts/cube.kratu│───► KalpaPlugin ───► ECS World (POD components)
//!  │ (--features kratu-jit)   │     (hot-reload)             │
//!  └──────────────────────────┘                              ▼ PostUpdate (`kalpa_sync`)
//!                                                ┌───────────────────────────────┐
//!  ┌──────────────────────────┐                  │ AbstractMaterial (COW cache)  │
//!  │ assets/shaders/          │───AssetServer───►│ + Mesh3d + Lights + Camera3d  │
//!  │ hologram.wesl            │   (hot-reload)   └───────────────────────────────┘
//!  └──────────────────────────┘
//! ```
//!
//! - **Default (`cargo run -p sandbox`):** Spawns a pure-Rust `OrbitCube` fallback so you can
//!   exercise [`KalpaPlugin`], `kalpa_sync` (`SurfaceParams` / `SurfaceAssets` / `ShaderUniforms`),
//!   [`VedPlugin`], and live `hologram.wesl` hot-reload without `cranelift-jit`.
//! - **Live Kratu JIT (`cargo run -p sandbox --features kratu-jit`):** Loads
//!   `assets/scripts/cube.kratu` via `KalpaModuleAsset`. Editing `cube.kratu` or `hologram.wesl`
//!   hot-reloads the running scene in place at `ModLifecycleFlush`.
//! - **Fast Dev Relink:** Combine with `--features dev-dylib` for fast local Bevy relinking.
//!
//! # Constraints & Order of Operations
//! - **Strict safety & UI isolation:** Enforces `#![forbid(unsafe_code)]`; `bevy_feathers` lives
//!   strictly in `ved` / the app crate (never inside `kalpa_sync` or `kalpa_runtime`).
//! - **Hot/cold material split:** `update_shader_uniforms` advances `ShaderUniforms::params[0][0]`,
//!   keeping `792 B` [`SurfaceAssets`] untouched except when toggling `hologram.wesl` (`H`).
//! - **Deterministic simulation gating:** All `FixedUpdate` systems use `.run_if(sim_should_run)`
//!   so [`SimTransport`](kalpa_runtime::SimTransport) pause (`Space`) and single-tick stepping
//!   (`.`) in VEd govern both Rust and JIT.
//!
//! # Outcomes
//! A self-contained interactive 3D sandbox showcasing:
//! - `F12` / `` ` `` — Toggle VEd runtime overlay (`Space` pause, `.` step, `O` once, `R` reload, `C` detach cam)
//! - `H` — Toggle custom `hologram.wesl` fragment shader on the hero cube
//! - `R` (while VEd is collapsed) — Reset cube material/shader state (or reload `.kratu` assets if `"hero_cube"` is missing)
//!
//! # Examples
//!
//! ```text
//! cargo run -p sandbox --features kratu-jit
//! ```

use bevy::prelude::*;
use kalpa::KalpaDefaultPlugins;
use kalpa::abi::InlineStr;
#[cfg(feature = "kratu-jit")]
use kalpa::runtime::KalpaModuleAsset;
use kalpa::runtime::{
    CameraParams, EntityName, LightParams, MeshSource, ShaderUniforms, SurfaceAssets,
    SurfaceParams, sim_should_run,
};
use ved::{VedInputFocus, VedPlugin, VedState};

/// Asset-relative path to the live-reloaded custom fragment shader.
const HOLOGRAM_SHADER: &str = "shaders/hologram.wesl";
/// Default roughness for the pure-Rust fallback cube and soft resets.
const INITIAL_ROUGHNESS: f32 = 0.25;
/// Default orbital radius (meters) for the pure-Rust fallback cube (`not(feature = "kratu-jit")`).
#[cfg(not(feature = "kratu-jit"))]
const CUBE_RADIUS: f32 = 1.6;
/// Default vertical height (meters) for the pure-Rust fallback cube (`not(feature = "kratu-jit")`).
#[cfg(not(feature = "kratu-jit"))]
const CUBE_HEIGHT: f32 = 1.0;

/// Marker & orbit phase (radians) used by the non-JIT Rust fallback cube.
///
/// Kept compiled under `kratu-jit` so shortcut queries share one code path via [`for_each_target_cube`].
#[derive(Component, Default)]
struct OrbitCube(#[cfg_attr(feature = "kratu-jit", allow(dead_code))] f32);

/// Holds the strong [`Handle<KalpaModuleAsset>`] alive so Bevy's `AssetServer` watches
/// `assets/scripts/cube.kratu` for live file-system hot-reloads.
#[cfg(feature = "kratu-jit")]
#[derive(Resource)]
struct ActiveKratuScript {
    _handle: Handle<KalpaModuleAsset>,
}

/// Generic query alias selecting arbitrary cube data `D` alongside its mode-agnostic target tags.
type CubeQuery<'w, 's, D> = Query<
    'w,
    's,
    (D, Option<&'static EntityName>, Option<&'static OrbitCube>),
    Or<(With<OrbitCube>, With<EntityName>)>,
>;

/// Query item tuple used by keyboard actions that update both material params and shader paths.
type CubeSurfaceRow = (
    Entity,
    &'static mut SurfaceParams,
    &'static mut SurfaceAssets,
);

/// Resolves `examples/sandbox/assets` safely for `VedPlugin::assets_root`.
fn resolve_assets_dir() -> Option<std::path::PathBuf> {
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        let candidate = std::path::Path::new(manifest).join("assets");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let sandbox_assets = cwd.join("examples/sandbox/assets");
        if sandbox_assets.is_dir() {
            return Some(sandbox_assets);
        }
        let direct_assets = cwd.join("assets");
        if direct_assets.is_dir() {
            return Some(direct_assets);
        }
    }
    None
}

/// Builds and runs the Bevy `App` with [`DefaultPlugins`], [`KalpaPlugin`], [`VedPlugin`],
/// `Startup` scene setup, and transport-gated `FixedUpdate` loops.
fn main() {
    let mut app = App::new();
    let log_plugin = bevy::log::LogPlugin {
        filter: format!("{}cranelift_jit=warn", bevy::log::DEFAULT_FILTER),
        ..default()
    };
    #[cfg(target_arch = "wasm32")]
    let plugins = KalpaDefaultPlugins
        .set(log_plugin)
        .set(AssetPlugin {
            meta_check: bevy::asset::AssetMetaCheck::Never,
            ..default()
        })
        .set(WindowPlugin {
            primary_window: Some(Window {
                title: "Kalpa Sandbox — Live Kratu".into(),
                fit_canvas_to_parent: true,
                ..default()
            }),
            ..default()
        });
    #[cfg(not(target_arch = "wasm32"))]
    let plugins = KalpaDefaultPlugins.set(log_plugin);
    app.add_plugins((
        plugins,
        VedPlugin {
            assets_root: resolve_assets_dir(),
            ..Default::default()
        },
    ))
    .add_systems(Startup, setup_scene)
    .add_systems(Update, keyboard_shortcuts);

    #[cfg(not(feature = "kratu-jit"))]
    app.add_systems(
        FixedUpdate,
        (orbit_cube, update_shader_uniforms).run_if(sim_should_run),
    );

    #[cfg(feature = "kratu-jit")]
    app.add_systems(FixedUpdate, update_shader_uniforms.run_if(sim_should_run));

    app.run();
}

// ============================================================================
// 1. Scene Setup & Target Cube Matching
// ============================================================================

/// Helper wrapping a UTF-8 string into Kalpa's POD [`EntityName`] component.
fn name(s: &str) -> EntityName {
    EntityName(InlineStr::from_str_trunc(s))
}

/// Runs `f` for every hero cube (`OrbitCube` in default mode, `"hero_cube"` in `kratu-jit` mode),
/// returning `true` if at least one matching entity existed.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn for_each_target_cube<D: bevy::ecs::query::IterQueryData>(
    query: &mut CubeQuery<D>,
    mut f: impl FnMut(D::Item<'_, '_>),
) -> bool {
    let mut matched = false;
    for (item, entity_name, orbit) in query.iter_mut() {
        if orbit.is_some() || entity_name.is_some_and(|n| n.0.as_str() == "hero_cube") {
            f(item);
            matched = true;
        }
    }
    matched
}

/// Default Rust-side hero cube bundle used when `--features kratu-jit` is disabled.
#[cfg(not(feature = "kratu-jit"))]
fn cube_bundle() -> impl Bundle {
    (
        OrbitCube::default(),
        name("OrbitCube"),
        MeshSource {
            kind: 0,
            dims: [1.0, 1.0, 1.0, 0.0],
            ..Default::default()
        },
        SurfaceParams {
            base_color: [0.22, 0.75, 0.95, 1.0],
            metallic: 0.25,
            roughness: INITIAL_ROUGHNESS,
            alpha_mode: 2, // AlphaMode::Blend for translucent hologram edges
            ..Default::default()
        },
        ShaderUniforms {
            params: [
                [0.0, 48.0, 1.8, 0.0],   // [time, scanline_density, glow_intensity, _]
                [0.15, 0.85, 1.0, 0.85], // hologram RGBA tint
                [0.0; 4],
                [0.0; 4],
                [0.0; 4],
                [0.0; 4],
                [0.0; 4],
                [0.0; 4],
            ],
        },
        SurfaceAssets {
            frag_shader: InlineStr::from_str_trunc(HOLOGRAM_SHADER),
            ..Default::default()
        },
        Transform::from_xyz(CUBE_RADIUS, CUBE_HEIGHT, 0.0),
    )
}

/// Spawns the floor, lights, camera, and either the Rust fallback cube or live `scripts/cube.kratu`.
///
/// Notice every scene object uses `kalpa_sync`'s POD components (`MeshSource`, `SurfaceParams`,
/// `LightParams`, `CameraParams`), which `KalpaPlugin` synchronizes into Bevy render types in `PostUpdate`.
fn setup_scene(
    mut commands: Commands,
    #[cfg(feature = "kratu-jit")] asset_server: Res<AssetServer>,
) {
    commands.spawn((
        name("Floor"),
        MeshSource {
            kind: 2, // Plane3d (12 x 12)
            dims: [12.0, 0.0, 12.0, 0.0],
            ..Default::default()
        },
        SurfaceParams {
            base_color: [0.14, 0.16, 0.2, 1.0],
            roughness: 0.85,
            ..Default::default()
        },
        Transform::default(),
    ));
    commands.spawn((
        name("SunLight"),
        LightParams {
            kind: 1, // DirectionalLight
            color: [1.0, 0.98, 0.94, 1.0],
            intensity: 4500.0,
            ..Default::default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        name("AccentLight"),
        LightParams {
            kind: 0, // PointLight
            color: [0.3, 0.8, 1.0, 1.0],
            intensity: 14000.0,
            range: 24.0,
            shadows_enabled: 0,
            ..Default::default()
        },
        Transform::from_xyz(-2.5, 3.0, 2.5),
    ));
    commands.spawn((
        name("MainCamera"),
        CameraParams::default(),
        Transform::from_xyz(0.0, 3.4, 6.5).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    #[cfg(not(feature = "kratu-jit"))]
    commands.spawn(cube_bundle());

    #[cfg(feature = "kratu-jit")]
    {
        let handle = asset_server.load::<KalpaModuleAsset>("scripts/cube.kratu");
        commands.insert_resource(ActiveKratuScript { _handle: handle });
        bevy::log::info!("sandbox watching scripts/cube.kratu via KalpaModuleAsset");
    }
}

// ============================================================================
// 2. Sandbox Shortcuts & FixedUpdate Simulation
// ============================================================================

/// Switches the hero cube between the custom `hologram.wesl` fragment shader (alpha-blended)
/// and Bevy's default opaque PBR `StandardMaterial`.
fn toggle_hologram(surf: &mut SurfaceParams, assets: &mut SurfaceAssets) {
    let enable = assets.frag_shader.as_str().is_empty();
    assets.frag_shader = if enable {
        InlineStr::from_str_trunc(HOLOGRAM_SHADER)
    } else {
        InlineStr::new()
    };
    surf.alpha_mode = if enable { 2 } else { 0 };
    bevy::log::info!(hologram_enabled = enable, "sandbox toggled hologram shader");
}

/// Handles sandbox-specific keyboard shortcuts: hologram shader toggle (`H`) and soft-reset (`R`,
/// gated when VEd is collapsed so VEd's `R` script reload takes precedence while open).
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn keyboard_shortcuts(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    ved_focus: Res<VedInputFocus>,
    ved_state: Res<VedState>,
    asset_server: Res<AssetServer>,
    mut cubes: CubeQuery<CubeSurfaceRow>,
) {
    if *ved_focus == VedInputFocus::VedTextInput {
        return;
    }
    if keys.just_pressed(KeyCode::KeyH) {
        for_each_target_cube(&mut cubes, |(_, mut s, mut a)| {
            toggle_hologram(&mut s, &mut a)
        });
    }
    if keys.just_pressed(KeyCode::KeyR) && !ved_state.open {
        reset_sandbox(&mut commands, &mut cubes);
        #[cfg(feature = "kratu-jit")]
        asset_server.reload("scripts/cube.kratu");
        let _ = &asset_server;
    }
}

/// Restores default cube material/shader state (or reloads `.kratu` assets if `"hero_cube"` is missing).
fn reset_sandbox(commands: &mut Commands, cubes: &mut CubeQuery<CubeSurfaceRow>) {
    #[cfg(not(feature = "kratu-jit"))]
    for_each_target_cube(cubes, |(entity, _, _)| {
        commands.entity(entity).insert(cube_bundle());
    });

    #[cfg(feature = "kratu-jit")]
    {
        let found_hero = for_each_target_cube(cubes, |(_, mut surf, mut assets)| {
            surf.roughness = INITIAL_ROUGHNESS;
            surf.alpha_mode = 2;
            assets.frag_shader = InlineStr::from_str_trunc(HOLOGRAM_SHADER);
        });
        // If a broken reload despawned or failed to spawn "hero_cube", force a full script reload.
        if !found_hero {
            commands.queue(|world: &mut World| kalpa::runtime::reload_kratu_assets(world));
        }
    }

    bevy::log::info!("sandbox reset cube state and material");
}

/// Fallback `FixedUpdate` orbit animation used when `--features kratu-jit` is disabled.
#[cfg(not(feature = "kratu-jit"))]
fn orbit_cube(time: Res<Time>, mut query: Query<(&mut OrbitCube, &mut Transform)>) {
    let dt = time.delta_secs();
    for (mut cube, mut tf) in &mut query {
        cube.0 += dt * 1.1;
        tf.translation = Vec3::new(
            cube.0.cos() * CUBE_RADIUS,
            CUBE_HEIGHT + (cube.0 * 2.0).sin() * 0.2,
            cube.0.sin() * CUBE_RADIUS,
        );
        tf.rotate_y(dt * 1.4);
        tf.rotate_x(dt * 0.7);
    }
}

/// Advances `ShaderUniforms::params[0][0]` (elapsed time) each fixed tick for `hologram.wesl`.
///
/// Mutating `ShaderUniforms` triggers a one-time COW fork in `kalpa_sync`, after which all
/// subsequent frames update `Assets<AbstractMaterial>` in-place with zero heap/VRAM churn.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn update_shader_uniforms(time: Res<Time>, mut query: CubeQuery<&mut ShaderUniforms>) {
    let dt = time.delta_secs();
    for_each_target_cube(&mut query, |mut u| u.params[0][0] += dt);
}

#[cfg(all(test, feature = "profiling-alloc"))]
#[global_allocator]
static HOTPATH_ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn resolve_assets_dir_finds_sandbox_assets_and_hologram_shader() {
        let dir = resolve_assets_dir().expect("examples/sandbox/assets must resolve");
        assert!(dir.is_dir());
        assert!(dir.join(HOLOGRAM_SHADER).is_file());
        assert!(dir.join("scripts/cube.kratu").is_file());
    }

    #[test]
    fn name_helper_preserves_and_truncates_utf8_safely() {
        let short = name("hero_cube");
        assert_eq!(short.0.as_str(), "hero_cube");

        let long = "a".repeat(128);
        let trunc = name(&long);
        assert!(trunc.0.as_str().len() <= 64);
        assert!(!trunc.0.as_str().is_empty());
    }

    #[test]
    fn toggle_hologram_switches_shader_and_alpha_mode() {
        let mut surf = SurfaceParams {
            alpha_mode: 2,
            ..Default::default()
        };
        let mut assets = SurfaceAssets {
            frag_shader: InlineStr::from_str_trunc(HOLOGRAM_SHADER),
            ..Default::default()
        };

        toggle_hologram(&mut surf, &mut assets);
        assert!(assets.frag_shader.as_str().is_empty());
        assert_eq!(surf.alpha_mode, 0);

        toggle_hologram(&mut surf, &mut assets);
        assert_eq!(assets.frag_shader.as_str(), HOLOGRAM_SHADER);
        assert_eq!(surf.alpha_mode, 2);
    }

    #[test]
    fn target_cube_matching_and_uniform_advance_work_in_headless_app() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(0.25),
        ));
        app.add_systems(Update, update_shader_uniforms);

        let orbit_ent = app
            .world_mut()
            .spawn((OrbitCube::default(), ShaderUniforms::default()))
            .id();
        let hero_ent = app
            .world_mut()
            .spawn((name("hero_cube"), ShaderUniforms::default()))
            .id();
        let bystander_ent = app
            .world_mut()
            .spawn((name("Floor"), ShaderUniforms::default()))
            .id();

        app.update();
        app.update();

        let orbit_t = app
            .world()
            .get::<ShaderUniforms>(orbit_ent)
            .expect("orbit uniforms")
            .params[0][0];
        let hero_t = app
            .world()
            .get::<ShaderUniforms>(hero_ent)
            .expect("hero uniforms")
            .params[0][0];
        let bystander_t = app
            .world()
            .get::<ShaderUniforms>(bystander_ent)
            .expect("bystander uniforms")
            .params[0][0];

        assert!(orbit_t > 0.0, "OrbitCube shader time should advance");
        assert!(hero_t > 0.0, "hero_cube shader time should advance");
        assert_eq!(bystander_t, 0.0, "unrelated entities must remain untouched");
    }

    #[cfg(not(feature = "kratu-jit"))]
    #[test]
    fn fallback_cube_bundle_and_orbit_step_behave_cleanly() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(0.1),
        ));
        app.add_systems(Update, orbit_cube);

        let ent = app.world_mut().spawn(cube_bundle()).id();
        let init_tf = *app.world().get::<Transform>(ent).expect("tf");
        assert_eq!(
            app.world()
                .get::<SurfaceAssets>(ent)
                .expect("assets")
                .frag_shader
                .as_str(),
            HOLOGRAM_SHADER
        );

        app.update();
        app.update();

        let next_tf = *app.world().get::<Transform>(ent).expect("tf");
        assert_ne!(next_tf.translation, init_tf.translation);
        assert_ne!(next_tf.rotation, init_tf.rotation);
    }

    #[cfg(feature = "profiling")]
    #[test]
    fn hotpath_profile_sandbox_frame() {
        let _guard = hotpath::HotpathGuardBuilder::new("sandbox_main_profile")
            .functions_limit(20)
            .build();
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, KalpaPlugin::default()));
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<VedInputFocus>();
        app.init_resource::<VedState>();
        app.add_systems(Update, update_shader_uniforms);
        app.world_mut()
            .spawn((name("hero_cube"), ShaderUniforms::default()));
        for i in 0..24 {
            app.world_mut()
                .spawn((name(&format!("pillar_{i}")), Transform::default()));
        }
        for _ in 0..120 {
            app.update();
        }
    }
}
