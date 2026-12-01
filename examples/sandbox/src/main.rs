#![forbid(unsafe_code)]
//! Kalpa + Kratu 3D starter sandbox (`KalpaPlugin` + native `bevy_feathers` / live `.kratu`/`.wesl`).
//!
//! # Intent
//! Demonstrate the canonical Kalpa developer workflow: start from an idiomatic native Bevy
//! `0.20.1` 3D scene, attach [`KalpaPlugin`], and let live `.kratu` scripts and `.wesl` shaders
//! drive and augment the 3D scene with sub-15 ms hot-reloads.
//!
//! # How It Delivers
//! - **Default (`cargo run -p sandbox`):** Spawns a pure-Rust `OrbitCube` fallback so you can
//!   exercise [`KalpaPlugin`], `kalpa_sync` (`SurfaceParams` / `SurfaceAssets` / `ShaderUniforms`),
//!   and live `hologram.wesl` hot-reload without `cranelift-jit`.
//! - **Live Kratu JIT (`cargo run -p sandbox --features kratu-jit`):** Loads
//!   `assets/scripts/features/01_ecs_queries.kratu` (or any `--script <asset-rel-path>`) via
//!   `KalpaModuleAsset`. Editing the `.kratu` script or `hologram.wesl` hot-reloads the running
//!   scene in place at `ModLifecycleFlush`.
//! - **Fast Dev Relink:** Combine with `--features dev-dylib` for fast local Bevy relinking.
//!
//! # Outcomes
//! - `H` — Toggle custom `hologram.wesl` fragment shader on the target mesh
//! - `R` — Reset target material/shader state (or reload `.kratu` assets)
//! - `--script <path>` — Launch any script under `assets/` (e.g. `scripts/combined/physics_ui_sandbox.kratu`)
//! - `--bare` — Skip spawning the starter floor/lights/camera (useful for scripts that spawn their own)
//! - `--list` — Print all available `.kratu` examples under `assets/scripts/{features,combined,stress}`
//!
//! # Examples
//!
//! ```text
//! cargo run -p sandbox --features kratu-jit
//! cargo run -p sandbox --features kratu-jit -- --script scripts/combined/physics_ui_sandbox.kratu --bare
//! ```

use std::env;
use std::fs;
use std::path::Path;

use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::prelude::*;
use kalpa::KalpaDefaultPlugins;
use kalpa::abi::InlineStr;
#[cfg(feature = "kratu-jit")]
use kalpa::runtime::KalpaModuleAsset;
use kalpa::runtime::{
    AmbientParams, CameraParams, EntityName, LightParams, MeshSource, PostProcessParams,
    SceneSource, ShaderUniforms, SurfaceAssets, SurfaceParams, sim_should_run,
};

/// Asset-relative path to the live-reloaded custom fragment shader.
const HOLOGRAM_SHADER: &str = "shaders/hologram.wesl";
/// Default live Kratu script loaded when `--features kratu-jit` is enabled.
const DEFAULT_SCRIPT_PATH: &str = "scripts/features/01_ecs_queries.kratu";
/// Default roughness for the pure-Rust fallback cube and soft resets.
const INITIAL_ROUGHNESS: f32 = 0.25;
/// Default orbital radius (meters) for the pure-Rust fallback cube (`not(feature = "kratu-jit")`).
#[cfg(not(feature = "kratu-jit"))]
const CUBE_RADIUS: f32 = 1.6;
/// Default vertical height (meters) for the pure-Rust fallback cube (`not(feature = "kratu-jit")`).
#[cfg(not(feature = "kratu-jit"))]
const CUBE_HEIGHT: f32 = 1.0;

/// Parsed CLI options for the `sandbox` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SandboxCli {
    script_path: String,
    bare_world: bool,
    list_only: bool,
}

impl Default for SandboxCli {
    fn default() -> Self {
        Self {
            script_path: DEFAULT_SCRIPT_PATH.to_owned(),
            bare_world: false,
            list_only: false,
        }
    }
}

fn parse_cli_args<I>(iter: I) -> SandboxCli
where
    I: IntoIterator<Item = String>,
{
    let mut out = SandboxCli::default();
    let mut args = iter.into_iter();
    while let Some(arg) = args.next() {
        if let Some(val) = arg.strip_prefix("--script=") {
            if !val.is_empty() {
                out.script_path = val.to_owned();
            }
        } else if arg == "--script" {
            if let Some(val) = args.next()
                && !val.is_empty()
            {
                out.script_path = val;
            }
        } else if arg == "--bare" {
            out.bare_world = true;
        } else if arg == "--list" {
            out.list_only = true;
        }
    }
    out
}

fn collect_kratu_rel_paths(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_kratu_rel_paths(root, &path, out);
        } else if path.extension().is_some_and(|ext| ext == "kratu")
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn print_script_catalog() {
    let assets_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
    let scripts_dir = assets_root.join("scripts");
    let mut paths = Vec::new();
    collect_kratu_rel_paths(&assets_root, &scripts_dir, &mut paths);
    paths.sort();
    println!("Available Kratu examples under {}:", scripts_dir.display());
    for p in paths {
        println!("  {p}");
    }
}

/// Marker & orbit phase (radians) used by the non-JIT Rust fallback cube.
///
/// Kept compiled under `kratu-jit` so shortcut queries share one code path via [`for_each_target_cube`].
#[derive(Component, Default)]
struct OrbitCube(#[cfg_attr(feature = "kratu-jit", allow(dead_code))] f32);

/// Holds the active script asset path, starter-scene flag, and strong [`Handle<KalpaModuleAsset>`]
/// alive so Bevy's `AssetServer` watches the script for live file-system hot-reloads.
#[derive(Resource)]
struct ActiveKratuScript {
    script_path: String,
    bare_world: bool,
    #[cfg(feature = "kratu-jit")]
    _handle: Handle<KalpaModuleAsset>,
}

/// Generic query alias selecting arbitrary target data `D` alongside its mode-agnostic target tags.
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

/// Builds and runs the Bevy `App` with [`KalpaDefaultPlugins`],
/// `Startup` scene setup, and transport-gated `FixedUpdate` loops.
fn main() {
    let cli = parse_cli_args(env::args().skip(1));
    if cli.list_only {
        print_script_catalog();
        return;
    }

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
    app.add_plugins(plugins)
        .insert_resource(ActiveKratuScript {
            script_path: cli.script_path,
            bare_world: cli.bare_world,
            #[cfg(feature = "kratu-jit")]
            _handle: Handle::default(),
        })
        .init_resource::<SandboxOrbitCam>()
        .add_systems(Startup, setup_scene)
        .add_systems(Update, (keyboard_shortcuts, drive_sandbox_orbit_camera));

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

fn is_target_name(n: &str) -> bool {
    matches!(
        n,
        "hero_cube" | "ecs_anchor" | "shader_hologram" | "pbr_hero_sphere"
    )
}

/// Runs `f` for every target hero entity (`OrbitCube` in default mode, or canonical hero names in
/// `kratu-jit` mode), returning `true` if at least one matching entity existed.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn for_each_target_cube<D: bevy::ecs::query::IterQueryData>(
    query: &mut CubeQuery<D>,
    mut f: impl FnMut(D::Item<'_, '_>),
) -> bool {
    let mut matched = false;
    for (item, entity_name, orbit) in query.iter_mut() {
        if orbit.is_some() || entity_name.is_some_and(|n| is_target_name(n.0.as_str())) {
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

/// Spawns the starter floor, 3-point cinema lighting, HDR/AgX/Bloom camera (unless `bare_world`),
/// and either the Rust fallback artifact or live Kratu script.
fn setup_scene(
    mut commands: Commands,
    mut ambient: Option<ResMut<AmbientParams>>,
    #[cfg(feature = "kratu-jit")] asset_server: Res<AssetServer>,
    #[cfg_attr(not(feature = "kratu-jit"), allow(unused_mut))] mut active: ResMut<ActiveKratuScript>,
) {
    if !active.bare_world {
        if let Some(ref mut amb) = ambient {
            amb.color = [0.22, 0.30, 0.48, 1.0];
            amb.brightness = 240.0;
        }
        commands.spawn((
            name("Floor"),
            MeshSource {
                kind: 2, // Plane3d (28 x 28)
                dims: [28.0, 0.0, 28.0, 0.0],
                ..Default::default()
            },
            SurfaceParams {
                base_color: [0.06, 0.08, 0.13, 1.0],
                metallic: 0.35,
                roughness: 0.32,
                ..Default::default()
            },
            ShaderUniforms {
                params: [
                    [0.0, 1.0, 0.0, 0.032],
                    [0.18, 0.84, 1.0, 1.0],
                    [0.022, 0.030, 0.052, 1.0],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                ],
            },
            SurfaceAssets {
                frag_shader: InlineStr::from_str_trunc("shaders/neon_grid.wesl"),
                ..Default::default()
            },
            Transform::from_xyz(0.0, -0.02, 0.0),
        ));
        commands.spawn((
            name("StudioPlinth"),
            SceneSource {
                scene_index: 0,
                path: InlineStr::from_str_trunc("models/nexus_pedestal.glb"),
            },
            Transform::from_xyz(0.0, 0.0, 0.0),
        ));
        commands.spawn((
            name("SunLight"),
            LightParams {
                kind: 1, // DirectionalLight
                color: [1.0, 0.92, 0.80, 1.0],
                intensity: 76_000.0,
                shadows_enabled: 1,
                ..Default::default()
            },
            Transform::from_xyz(8.5, 9.5, 9.5).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        commands.spawn((
            name("AccentLight"),
            LightParams {
                kind: 0, // PointLight (cyan rim)
                color: [0.22, 0.86, 1.0, 1.0],
                intensity: 3_400_000.0,
                range: 34.0,
                shadows_enabled: 0,
                ..Default::default()
            },
            Transform::from_xyz(-5.5, 4.4, 4.5),
        ));
        commands.spawn((
            name("FillLight"),
            LightParams {
                kind: 0, // PointLight (warm fill)
                color: [1.0, 0.56, 0.34, 1.0],
                intensity: 2_400_000.0,
                range: 30.0,
                shadows_enabled: 0,
                ..Default::default()
            },
            Transform::from_xyz(5.5, 3.2, 4.0),
        ));
        commands.spawn((
            name("MainCamera"),
            CameraParams {
                clear_color: [0.018, 0.024, 0.044, 1.0],
                fov_deg: 44.0,
                hdr: 1,
                ..Default::default()
            },
            PostProcessParams {
                bloom_intensity: 0.22,
                bloom_threshold: 0.90,
                fog_color: [0.018, 0.024, 0.044, 1.0],
                fog_start: 14.0,
                fog_end: 42.0,
                fog_density: 0.016,
                tonemapping: 5, // AgX
                bloom_enabled: 1,
                fog_mode: 0,
                sky_mode: 2,
            },
            Transform::from_xyz(0.0, 3.8, 7.6).looking_at(Vec3::new(0.0, 1.0, 0.0), Vec3::Y),
        ));
    }

    #[cfg(not(feature = "kratu-jit"))]
    {
        let _ = active;
        commands.spawn(cube_bundle());
    }

    #[cfg(feature = "kratu-jit")]
    {
        let path = active.script_path.clone();
        let handle = asset_server.load::<KalpaModuleAsset>(path.clone());
        active._handle = handle;
        bevy::log::info!(path = %path, "sandbox watching Kratu script via KalpaModuleAsset");
    }
}

// ============================================================================
// 2. Sandbox Shortcuts & FixedUpdate Simulation
// ============================================================================

/// Orbit/zoom camera state for the standalone `sandbox` binary.
#[derive(Resource)]
struct SandboxOrbitCam {
    attached_cam: Option<Entity>,
    focus: Vec3,
    yaw: f32,
    pitch: f32,
    radius: f32,
    target_yaw: f32,
    target_pitch: f32,
    target_radius: f32,
}

impl Default for SandboxOrbitCam {
    fn default() -> Self {
        Self {
            attached_cam: None,
            focus: Vec3::new(0.0, 1.0, 0.0),
            yaw: 0.0,
            pitch: 0.36,
            radius: 8.2,
            target_yaw: 0.0,
            target_pitch: 0.36,
            target_radius: 8.2,
        }
    }
}

fn drive_sandbox_orbit_camera(
    time: Res<Time>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    mouse_scroll: Res<AccumulatedMouseScroll>,
    mut orbit: ResMut<SandboxOrbitCam>,
    mut cams: Query<(Entity, &Camera, &mut Transform), With<Camera3d>>,
) {
    let Some((cam_ent, _, mut tf)) = cams.iter_mut().find(|(_, c, _)| c.is_active) else {
        return;
    };
    if orbit.attached_cam != Some(cam_ent) {
        let offset = tf.translation - orbit.focus;
        let r = offset.length().max(2.0);
        orbit.attached_cam = Some(cam_ent);
        orbit.radius = r;
        orbit.target_radius = r;
        orbit.pitch = (offset.y / r).clamp(-0.98, 0.98).asin();
        orbit.target_pitch = orbit.pitch;
        orbit.yaw = offset.x.atan2(offset.z);
        orbit.target_yaw = orbit.yaw;
        return;
    }

    let alt = keys.pressed(KeyCode::AltLeft) || keys.pressed(KeyCode::AltRight);
    let mut moved = false;
    if (mouse_buttons.pressed(MouseButton::Right)
        || (alt && mouse_buttons.pressed(MouseButton::Left)))
        && mouse_motion.delta.length_squared() > 0.0
    {
        orbit.target_yaw -= mouse_motion.delta.x * 0.0065;
        orbit.target_pitch = (orbit.target_pitch + mouse_motion.delta.y * 0.0055).clamp(-1.42, 1.42);
        moved = true;
    }
    if mouse_scroll.delta.y.abs() > 0.001 {
        orbit.target_radius = (orbit.target_radius * (1.0 - mouse_scroll.delta.y * 0.08).clamp(0.75, 1.28)).clamp(2.2, 32.0);
        moved = true;
    }
    if keys.just_pressed(KeyCode::KeyC) {
        orbit.target_yaw = 0.0;
        orbit.target_pitch = 0.36;
        orbit.target_radius = 8.2;
        moved = true;
    }

    let settling = (orbit.yaw - orbit.target_yaw).abs() > 1e-4
        || (orbit.pitch - orbit.target_pitch).abs() > 1e-4
        || (orbit.radius - orbit.target_radius).abs() > 1e-3;
    if !moved && !settling {
        return;
    }
    let dt = time.delta_secs().min(0.05);
    let alpha = 1.0 - (-14.0 * dt).exp();
    orbit.yaw += (orbit.target_yaw - orbit.yaw) * alpha;
    orbit.pitch += (orbit.target_pitch - orbit.pitch) * alpha;
    orbit.radius += (orbit.target_radius - orbit.radius) * alpha;
    let cp = orbit.pitch.cos();
    tf.translation = orbit.focus
        + Vec3::new(
            orbit.yaw.sin() * cp * orbit.radius,
            orbit.pitch.sin() * orbit.radius,
            orbit.yaw.cos() * cp * orbit.radius,
        );
    tf.look_at(orbit.focus, Vec3::Y);
}

/// Switches the target mesh between the custom `hologram.wesl` fragment shader (alpha-blended)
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

/// Handles sandbox-specific keyboard shortcuts: hologram shader toggle (`H`) and soft-reset (`R`).
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn keyboard_shortcuts(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    asset_server: Res<AssetServer>,
    active: Res<ActiveKratuScript>,
    mut cubes: CubeQuery<CubeSurfaceRow>,
) {
    if keys.just_pressed(KeyCode::KeyH) {
        for_each_target_cube(&mut cubes, |(_, mut s, mut a)| {
            toggle_hologram(&mut s, &mut a)
        });
    }
    if keys.just_pressed(KeyCode::KeyR) {
        reset_sandbox(&mut commands, &mut cubes);
        #[cfg(feature = "kratu-jit")]
        asset_server.reload(active.script_path.clone());
        let _ = (&asset_server, &active);
    }
}

/// Restores default material/shader state (or reloads `.kratu` assets if target entity is missing).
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
        if !found_hero {
            commands.queue(|world: &mut World| kalpa::runtime::reload_kratu_assets(world));
        }
    }

    bevy::log::info!("sandbox reset target state and material");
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
    fn assets_dir_contains_hologram_shader_and_default_script() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
        assert!(manifest.is_dir());
        assert!(manifest.join(HOLOGRAM_SHADER).is_file());
        assert!(manifest.join(DEFAULT_SCRIPT_PATH).is_file());
    }

    #[test]
    fn cli_args_parse_script_bare_and_list() {
        let parsed = parse_cli_args([
            "--script".to_owned(),
            "scripts/combined/physics_ui_sandbox.kratu".to_owned(),
            "--bare".to_owned(),
        ]);
        assert_eq!(
            parsed,
            SandboxCli {
                script_path: "scripts/combined/physics_ui_sandbox.kratu".to_owned(),
                bare_world: true,
                list_only: false,
            }
        );

        let eq = parse_cli_args([
            "--script=scripts/stress/stress_par_swarm.kratu".to_owned(),
            "--list".to_owned(),
        ]);
        assert_eq!(
            eq,
            SandboxCli {
                script_path: "scripts/stress/stress_par_swarm.kratu".to_owned(),
                bare_world: false,
                list_only: true,
            }
        );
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
        app.add_plugins((MinimalPlugins, kalpa::runtime::KalpaPlugin::default()));
        app.init_resource::<ButtonInput<KeyCode>>();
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
