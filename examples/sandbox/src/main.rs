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
#[cfg(feature = "kratu-jit")]
use kalpa_runtime::{KalpaModuleAsset, KalpaWorldExt};

const HOLOGRAM_SHADER: &str = "shaders/hologram.wesl";
#[cfg(not(feature = "kratu-jit"))]
const CUBE_RADIUS: f32 = 1.6;
#[cfg(not(feature = "kratu-jit"))]
const CUBE_HEIGHT: f32 = 1.0;
const INITIAL_ROUGHNESS: f32 = 0.25;

#[derive(Component, Default)]
struct OrbitCube(#[cfg_attr(feature = "kratu-jit", allow(dead_code))] f32);

#[cfg(feature = "kratu-jit")]
#[derive(Resource)]
struct ActiveKratuScript {
    _handle: Handle<KalpaModuleAsset>,
}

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

fn name(s: &str) -> EntityName {
    EntityName(InlineStr::from_str_trunc(s))
}

fn is_target_cube(entity_name: Option<&EntityName>, orbit: Option<&OrbitCube>) -> bool {
    orbit.is_some() || entity_name.is_some_and(|n| n.0.as_str() == "hero_cube")
}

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

fn setup_scene(
    mut commands: Commands,
    #[cfg(feature = "kratu-jit")] asset_server: Res<AssetServer>,
) {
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

    #[cfg(not(feature = "kratu-jit"))]
    commands.spawn(cube_bundle());

    #[cfg(feature = "kratu-jit")]
    {
        let handle = asset_server.load::<KalpaModuleAsset>("scripts/cube.kratu");
        commands.insert_resource(ActiveKratuScript { _handle: handle });
        bevy::log::info!("sandbox watching scripts/cube.kratu via KalpaModuleAsset");
    }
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
            on(|ev: On<ValueChange<f32>>, mut q: Query<(&mut SurfaceParams, Option<&EntityName>, Option<&OrbitCube>)>| {
                for (mut surf, en, ob) in &mut q {
                    if is_target_cube(en, ob) {
                        surf.roughness = ev.value;
                    }
                }
            })
            --
            @FeathersButton {
                @caption: bsn! { @caption("Toggle Hologram") },
                @corners: RoundedCorners::All,
            }
            on(|_ev: On<Activate>, mut q: Query<(&mut SurfaceParams, &mut SurfaceAssets, Option<&EntityName>, Option<&OrbitCube>)>| {
                for (mut s, mut a, en, ob) in &mut q {
                    if is_target_cube(en, ob) {
                        toggle_hologram(&mut s, &mut a);
                    }
                }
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

#[allow(clippy::type_complexity)]
fn keyboard_shortcuts(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut transport: ResMut<SimTransport>,
    mut cubes: Query<(
        Entity,
        &mut SurfaceParams,
        &mut SurfaceAssets,
        Option<&EntityName>,
        Option<&OrbitCube>,
    )>,
    sliders: Query<Entity, With<SliderValue>>,
) {
    if keys.just_pressed(KeyCode::Space) {
        toggle_pause(&mut transport);
    }
    if keys.just_pressed(KeyCode::Period) {
        trigger_step(&mut transport);
    }
    if keys.just_pressed(KeyCode::KeyH) {
        for (_, mut surf, mut assets, en, ob) in &mut cubes {
            if is_target_cube(en, ob) {
                toggle_hologram(&mut surf, &mut assets);
            }
        }
    }
    #[cfg(feature = "kratu-jit")]
    if keys.just_pressed(KeyCode::KeyO) {
        commands.queue(|world: &mut World| {
            let triggered = world.trigger_once_systems();
            bevy::log::info!(count = triggered, "sandbox triggered Kratu once systems");
        });
    }
    if keys.just_pressed(KeyCode::KeyR) {
        #[cfg(not(feature = "kratu-jit"))]
        for (entity, _, _, _, ob) in &cubes {
            if ob.is_some() {
                commands.entity(entity).insert(cube_bundle());
            }
        }
        #[cfg(feature = "kratu-jit")]
        {
            let mut found_hero = false;
            for (_, mut surf, mut assets, en, ob) in &mut cubes {
                if is_target_cube(en, ob) {
                    found_hero = true;
                    surf.roughness = INITIAL_ROUGHNESS;
                    surf.alpha_mode = 2;
                    assets.frag_shader = InlineStr::from_str_trunc(HOLOGRAM_SHADER);
                }
            }
            if !found_hero {
                commands.queue(|world: &mut World| {
                    kalpa_runtime::reload_kratu_assets(world);
                });
            }
        }
        for e in &sliders {
            commands.entity(e).insert(SliderValue(INITIAL_ROUGHNESS));
        }
        bevy::log::info!("sandbox reset cube state and material");
    }
}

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

#[allow(clippy::type_complexity)]
fn update_shader_uniforms(
    time: Res<Time>,
    mut query: Query<(&mut ShaderUniforms, Option<&EntityName>, Option<&OrbitCube>)>,
) {
    let dt = time.delta_secs();
    for (mut uniforms, en, ob) in &mut query {
        if is_target_cube(en, ob) {
            uniforms.params[0][0] += dt;
        }
    }
}
