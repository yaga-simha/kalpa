#![forbid(unsafe_code)]
//! Kalpa + Kratu 3D starter app (`KalpaPlugin` + native `bevy_feathers` starter HUD + live `.kratu`/`.wesl`).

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

const HOLOGRAM_SHADER: &str = "shaders/hologram.wesl";
const CUBE_RADIUS: f32 = 1.6;
const CUBE_HEIGHT: f32 = 1.0;
const INITIAL_ROUGHNESS: f32 = 0.25;

#[derive(Component, Default)]
struct OrbitCube(f32);

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, KalpaPlugin::default(), FeathersPlugins))
        .insert_resource(UiTheme(create_dark_theme()))
        .add_systems(Startup, (setup_scene, setup_hud))
        .add_systems(Update, keyboard_shortcuts)
        .add_systems(
            FixedUpdate,
            (orbit_cube, update_shader_uniforms).run_if(sim_should_run),
        )
        .run();
}

fn name(s: &str) -> EntityName {
    EntityName(InlineStr::from_str_trunc(s))
}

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
            alpha_mode: 2,
            ..Default::default()
        },
        ShaderUniforms {
            params: [
                [0.0, 48.0, 1.8, 0.0],
                [0.15, 0.85, 1.0, 0.85],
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

fn setup_scene(mut commands: Commands) {
    commands.spawn((
        name("Floor"),
        MeshSource {
            kind: 2,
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
            kind: 1,
            color: [1.0, 0.98, 0.94, 1.0],
            intensity: 4500.0,
            ..Default::default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        name("AccentLight"),
        LightParams {
            kind: 0,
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
    commands.spawn(cube_bundle());
}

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
            on(|_ev: On<Activate>, mut t: ResMut<SimTransport>| toggle_pause(&mut t))
            --
            @FeathersButton {
                @caption: bsn! { @caption("Step +1 Tick") },
                @corners: RoundedCorners::All,
            }
            on(|_ev: On<Activate>, mut t: ResMut<SimTransport>| trigger_step(&mut t))
            --
            @FeathersSlider { @min: 0.05, @max: 1.0 }
            SliderValue(INITIAL_ROUGHNESS)
            on(slider_self_update)
            on(|ev: On<ValueChange<f32>>, mut q: Query<&mut SurfaceParams, With<OrbitCube>>| {
                for mut surf in &mut q { surf.roughness = ev.value; }
            })
            --
            @FeathersButton {
                @caption: bsn! { @caption("Toggle Hologram") },
                @corners: RoundedCorners::All,
            }
            on(|_ev: On<Activate>, mut q: Query<(&mut SurfaceParams, &mut SurfaceAssets), With<OrbitCube>>| {
                for (mut s, mut a) in &mut q { toggle_hologram(&mut s, &mut a); }
            })
        ]
    });
}

fn toggle_pause(transport: &mut SimTransport) {
    transport.paused = !transport.paused;
    bevy::log::info!(paused = transport.paused, "sandbox transport toggled");
}

fn trigger_step(transport: &mut SimTransport) {
    transport.paused = true;
    transport.step_once = true;
    bevy::log::info!("sandbox stepped +1 fixed tick");
}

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

fn keyboard_shortcuts(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut transport: ResMut<SimTransport>,
    mut cubes: Query<(Entity, &mut SurfaceParams, &mut SurfaceAssets), With<OrbitCube>>,
    sliders: Query<Entity, With<SliderValue>>,
) {
    if keys.just_pressed(KeyCode::Space) {
        toggle_pause(&mut transport);
    }
    if keys.just_pressed(KeyCode::Period) {
        trigger_step(&mut transport);
    }
    if keys.just_pressed(KeyCode::KeyH) {
        for (_, mut surf, mut assets) in &mut cubes {
            toggle_hologram(&mut surf, &mut assets);
        }
    }
    if keys.just_pressed(KeyCode::KeyR) {
        for (entity, _, _) in &cubes {
            commands.entity(entity).insert(cube_bundle());
        }
        for e in &sliders {
            commands.entity(e).insert(SliderValue(INITIAL_ROUGHNESS));
        }
        bevy::log::info!("sandbox reset OrbitCube transform and material");
    }
}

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

fn update_shader_uniforms(time: Res<Time>, mut query: Query<&mut ShaderUniforms, With<OrbitCube>>) {
    let dt = time.delta_secs();
    for mut uniforms in &mut query {
        uniforms.params[0][0] += dt;
    }
}
