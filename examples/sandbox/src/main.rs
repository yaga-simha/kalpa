#![forbid(unsafe_code)]
//! Kalpa + Kratu 3D starter sandbox (`KalpaPlugin` + native `bevy_feathers` HUD + live `.kratu`/`.wesl`).
//!
//! # Intent
//! Demonstrate the canonical Kalpa developer workflow: start from a small, idiomatic native Bevy
//! `0.20.1` application with a `bevy_feathers` HUD, attach [`KalpaPlugin`], and let live `.kratu`
//! scripts and `.wesl` shaders drive and augment the 3D scene with sub-15 ms hot-reloads.
//!
//! # How It Delivers
//!
//! ```text
//!  ┌──────────────────────────┐        ┌────────────────────────────────────────────┐
//!  │ Native bevy_feathers HUD │───────►│ SimTransport / SurfaceParams / Assets      │
//!  │ (bsn! buttons & slider)  │        │ (mutated directly by HUD + keyboard)       │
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
//!   the `bevy_feathers` HUD, and live `hologram.wesl` hot-reload without `cranelift-jit`.
//! - **Live Kratu JIT (`cargo run -p sandbox --features kratu-jit`):** Loads
//!   `assets/scripts/cube.kratu` via `KalpaModuleAsset`. Editing `cube.kratu` or `hologram.wesl`
//!   hot-reloads the running scene in place at `ModLifecycleFlush`.
//! - **Fast Dev Relink:** Combine with `--features dev-dylib` for fast local Bevy relinking.
//!
//! # Constraints & Order of Operations
//! - **Strict safety & UI isolation:** Enforces `#![forbid(unsafe_code)]`; `bevy_feathers` lives
//!   strictly in this app crate (never inside `kalpa_sync` or `kalpa_runtime`).
//! - **Hot/cold material split:** The HUD slider mutates `48 B` `SurfaceParams::roughness` and
//!   `update_shader_uniforms` advances `ShaderUniforms::params[0][0]`, keeping `792 B`
//!   [`SurfaceAssets`] untouched except when toggling `hologram.wesl` (`H` or button click).
//! - **Deterministic simulation gating:** All `FixedUpdate` systems use `.run_if(sim_should_run)`
//!   so [`SimTransport`] pause (`Space`) and single-tick stepping (`.`) govern both Rust and JIT.
//!
//! # Outcomes
//! A self-contained interactive 3D sandbox showcasing:
//! - `Space` — Play / Pause `FixedUpdate` simulation ([`SimTransport`])
//! - `.` — Step exactly `+1` `FixedUpdate` tick while paused
//! - `H` — Toggle custom `hologram.wesl` fragment shader on the hero cube
//! - `O` — Trigger Kratu `once` verification systems (`--features kratu-jit`)
//! - `R` — Reset cube material/slider state (or reload `.kratu` assets if `"hero_cube"` is missing)
//!
//! # Examples
//!
//! ```text
//! cargo run -p sandbox --features kratu-jit
//! ```

use bevy::feathers::{
    FeathersPlugins,
    controls::{ButtonVariant, FeathersButton, FeathersSlider},
    dark_theme::create_dark_theme,
    display::caption,
    rounded_corners::RoundedCorners,
    theme::{ThemeBackgroundColor, UiTheme},
    tokens,
};
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, SliderValue, ValueChange, slider_self_update};
use kalpa_abi::InlineStr;
use kalpa_runtime::{
    CameraParams, EntityName, KalpaPlugin, LightParams, MeshSource, ShaderUniforms, SimTransport,
    SurfaceAssets, SurfaceParams, sim_should_run,
};
#[cfg(feature = "kratu-jit")]
use kalpa_runtime::{KalpaModuleAsset, KalpaWorldExt};

/// Asset-relative path to the live-reloaded custom fragment shader.
const HOLOGRAM_SHADER: &str = "shaders/hologram.wesl";
/// Default roughness shared by the hero cube and the Feathers HUD slider.
const INITIAL_ROUGHNESS: f32 = 0.25;
/// Default orbital radius (meters) for the pure-Rust fallback cube (`not(feature = "kratu-jit")`).
#[cfg(not(feature = "kratu-jit"))]
const CUBE_RADIUS: f32 = 1.6;
/// Default vertical height (meters) for the pure-Rust fallback cube (`not(feature = "kratu-jit")`).
#[cfg(not(feature = "kratu-jit"))]
const CUBE_HEIGHT: f32 = 1.0;

/// Marker & orbit phase (radians) used by the non-JIT Rust fallback cube.
///
/// Kept compiled under `kratu-jit` so HUD/shortcut queries share one code path via [`for_each_target_cube`].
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
type CubeQuery<'w, 's, D> =
    Query<'w, 's, (D, Option<&'static EntityName>, Option<&'static OrbitCube>)>;

/// Query item tuple used by HUD/keyboard actions that update both material params and shader paths.
type CubeSurfaceRow = (
    Entity,
    &'static mut SurfaceParams,
    &'static mut SurfaceAssets,
);

/// Builds and runs the Bevy `App` with [`DefaultPlugins`], [`KalpaPlugin`], `FeathersPlugins`,
/// the dark `UiTheme`, `Startup` scene/HUD builders, and transport-gated `FixedUpdate` loops.
fn main() {
    let mut app = App::new();
    app.add_plugins((DefaultPlugins, KalpaPlugin::default(), FeathersPlugins))
        .insert_resource(UiTheme(create_dark_theme()))
        .add_systems(Startup, (setup_scene, setup_hud))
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
// 2. Native `bevy_feathers` Starter HUD & Observers
// ============================================================================

/// Spawns a compact dark-themed `bevy_feathers` control panel using Bevy `0.20.1` `bsn!` scenes
/// and named `On<Activate>` / `On<ValueChange<f32>>` observers.
fn setup_hud(mut commands: Commands) {
    commands.queue_spawn_scene(bsn! {
        Node {
            position_type: PositionType::Absolute,
            left: px(12),
            top: px(12),
            width: px(220),
            padding: UiRect::all(px(12)),
            flex_direction: FlexDirection::Column,
            row_gap: px(8),
        }
        ThemeBackgroundColor(tokens::WINDOW_BG)
        Children [
            @FeathersButton {
                @variant: ButtonVariant::Primary,
                @caption: bsn! { @caption("Play / Pause") },
                @corners: RoundedCorners::All,
            }
            on(on_play_pause)
            --
            @FeathersButton {
                @caption: bsn! { @caption("Step +1 Tick") },
                @corners: RoundedCorners::All,
            }
            on(on_step_once)
            --
            @FeathersSlider { @min: 0.05, @max: 1.0 }
            SliderValue(INITIAL_ROUGHNESS)
            on(slider_self_update)
            on(on_roughness_change)
            --
            @FeathersButton {
                @caption: bsn! { @caption("Toggle Hologram") },
                @corners: RoundedCorners::All,
            }
            on(on_toggle_hologram)
        ]
    });
}

/// Feathers button observer: toggles [`SimTransport::paused`].
fn on_play_pause(_ev: On<Activate>, mut transport: ResMut<SimTransport>) {
    toggle_pause(&mut transport);
}

/// Feathers button observer: pauses and advances `FixedUpdate` by one tick.
fn on_step_once(_ev: On<Activate>, mut transport: ResMut<SimTransport>) {
    trigger_step(&mut transport);
}

/// Feathers slider observer: live-edits the hero cube's hot `SurfaceParams::roughness`.
fn on_roughness_change(ev: On<ValueChange<f32>>, mut query: CubeQuery<&mut SurfaceParams>) {
    for_each_target_cube(&mut query, |mut surf| surf.roughness = ev.value);
}

/// Feathers button observer: toggles `hologram.wesl` on the hero cube's cold `SurfaceAssets`.
fn on_toggle_hologram(_ev: On<Activate>, mut query: CubeQuery<CubeSurfaceRow>) {
    for_each_target_cube(&mut query, |(_, mut s, mut a)| {
        toggle_hologram(&mut s, &mut a)
    });
}

/// Toggles [`SimTransport::paused`] and logs the updated simulation transport state.
fn toggle_pause(transport: &mut SimTransport) {
    transport.paused = !transport.paused;
    bevy::log::info!(paused = transport.paused, "sandbox transport toggled");
}

/// Pauses continuous simulation and arms [`SimTransport::step_once`] for one `FixedUpdate` tick.
fn trigger_step(transport: &mut SimTransport) {
    transport.paused = true;
    transport.step_once = true;
    bevy::log::info!("sandbox stepped +1 fixed tick");
}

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

// ============================================================================
// 3. Keyboard Shortcuts & FixedUpdate Simulation
// ============================================================================

/// Handles keyboard transport (`Space`, `.`), shader toggle (`H`), Kratu `once` trigger (`O`),
/// and soft-reset (`R`).
fn keyboard_shortcuts(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut transport: ResMut<SimTransport>,
    mut cubes: CubeQuery<CubeSurfaceRow>,
    sliders: Query<Entity, With<SliderValue>>,
) {
    if keys.just_pressed(KeyCode::Space) {
        toggle_pause(&mut transport);
    }
    if keys.just_pressed(KeyCode::Period) {
        trigger_step(&mut transport);
    }
    if keys.just_pressed(KeyCode::KeyH) {
        for_each_target_cube(&mut cubes, |(_, mut s, mut a)| {
            toggle_hologram(&mut s, &mut a)
        });
    }
    #[cfg(feature = "kratu-jit")]
    if keys.just_pressed(KeyCode::KeyO) {
        commands.queue(|world: &mut World| {
            let triggered = world.trigger_once_systems();
            bevy::log::info!(count = triggered, "sandbox triggered Kratu once systems");
        });
    }
    if keys.just_pressed(KeyCode::KeyR) {
        reset_sandbox(&mut commands, &mut cubes, &sliders);
    }
}

/// Restores default cube material/shader state and resets the HUD roughness slider.
fn reset_sandbox(
    commands: &mut Commands,
    cubes: &mut CubeQuery<CubeSurfaceRow>,
    sliders: &Query<Entity, With<SliderValue>>,
) {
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
            commands.queue(|world: &mut World| kalpa_runtime::reload_kratu_assets(world));
        }
    }

    for slider_entity in sliders {
        commands
            .entity(slider_entity)
            .insert(SliderValue(INITIAL_ROUGHNESS));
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
fn update_shader_uniforms(time: Res<Time>, mut query: CubeQuery<&mut ShaderUniforms>) {
    let dt = time.delta_secs();
    for_each_target_cube(&mut query, |mut u| u.params[0][0] += dt);
}
