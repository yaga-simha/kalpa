#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion benchmarks for the `examples/sandbox` Kratu arcade games and JIT-vs-transpiled-Rust
//! step parity (`--features kratu-jit`).

include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"));

use std::hint::black_box;
use std::time::Duration;

use bevy::MinimalPlugins;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::{Fixed, TimeUpdateStrategy};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use kalpa::runtime::{
    DEFAULT_MOD_HEAP_LIMIT, KalpaPlugin, KalpaWorldExt, build_host_schema, host_api_syms,
};

const CUBE_SRC: &str = include_str!("../assets/scripts/cube.kratu");
const ARENA_SRC: &str = include_str!("../tests/fixtures/arena.kratu");

const NEON_BREAKER_SRC: &str = include_str!("../assets/scripts/games/neon_breaker.kratu");
const CYBER_SNAKE_SRC: &str = include_str!("../assets/scripts/games/cyber_snake.kratu");
const ASTRO_VECTOR_SRC: &str = include_str!("../assets/scripts/games/astro_vector.kratu");
const DUNGEON_TACTICS_SRC: &str = include_str!("../assets/scripts/games/dungeon_tactics.kratu");
const SKY_HOPPER_SRC: &str = include_str!("../assets/scripts/games/sky_hopper.kratu");
const ORBITAL_TD_SRC: &str = include_str!("../assets/scripts/games/orbital_td.kratu");
const MARBLE_LABYRINTH_SRC: &str = include_str!("../assets/scripts/games/marble_labyrinth.kratu");
const COLISEUM_FX_SRC: &str = include_str!("../assets/scripts/games/coliseum_fx.kratu");
const COLISEUM_SRC: &str = include_str!("../assets/scripts/games/coliseum.kratu");

fn new_headless_app<P: Plugin>(plugin: P) -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, plugin));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app
}

fn compile_and_mount(app: &mut App, src: &str) {
    let schema = build_host_schema(app.world());
    let parsed = kratu::parse(src);
    assert!(parsed.diagnostics.is_empty());
    let (mir, _) = kratu::sema::analyze_with_warnings(&parsed, &schema).expect("sema");
    let compiled = kratu::compile_jit(&mir, &host_api_syms()).expect("compile_jit");
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .expect("load_compiled_kratu");
}

fn bench_arcade_compile_and_mount(c: &mut Criterion) {
    let mut group = c.benchmark_group("arcade_compile_and_mount");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(4));

    let single_games: [(&str, &str); 7] = [
        ("neon_breaker", NEON_BREAKER_SRC),
        ("cyber_snake", CYBER_SNAKE_SRC),
        ("astro_vector", ASTRO_VECTOR_SRC),
        ("dungeon_tactics", DUNGEON_TACTICS_SRC),
        ("sky_hopper", SKY_HOPPER_SRC),
        ("orbital_td", ORBITAL_TD_SRC),
        ("marble_labyrinth", MARBLE_LABYRINTH_SRC),
    ];

    for (name, src) in single_games {
        group.bench_function(name, |b| {
            b.iter_batched(
                || new_headless_app(KalpaPlugin::default()),
                |mut app| {
                    compile_and_mount(&mut app, black_box(src));
                    let _ = black_box(app);
                },
                BatchSize::PerIteration,
            );
        });
    }

    group.bench_function("coliseum_fx_plus_coliseum", |b| {
        b.iter_batched(
            || new_headless_app(KalpaPlugin::default()),
            |mut app| {
                compile_and_mount(&mut app, black_box(COLISEUM_FX_SRC));
                compile_and_mount(&mut app, black_box(COLISEUM_SRC));
                let _ = black_box(app);
            },
            BatchSize::PerIteration,
        );
    });

    group.finish();
}

fn bench_arcade_frame_tick_60hz(c: &mut Criterion) {
    let mut group = c.benchmark_group("arcade_frame_tick_60hz");
    group.sample_size(40);
    group.measurement_time(Duration::from_secs(3));

    let games: [(&str, &[&str]); 4] = [
        ("neon_breaker_2d", &[NEON_BREAKER_SRC]),
        ("cyber_snake_2d", &[CYBER_SNAKE_SRC]),
        ("orbital_td_3d", &[ORBITAL_TD_SRC]),
        ("coliseum_3d", &[COLISEUM_FX_SRC, COLISEUM_SRC]),
    ];

    for (label, srcs) in games {
        let mut app = new_headless_app(KalpaPlugin::default());
        for src in srcs {
            compile_and_mount(&mut app, src);
        }
        for _ in 0..3 {
            app.update();
        }
        group.bench_function(label, |b| {
            b.iter(|| {
                black_box(&mut app).update();
            });
        });
    }

    group.finish();
}

fn press_enter_once(app: &mut App) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Enter);
    app.update();
    let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
    keys.release(KeyCode::Enter);
    keys.clear();
    app.update();
}

/// Hand-written idiomatic Bevy `0.20.1` plugin mirroring `assets/scripts/cube.kratu`.
#[allow(unreachable_pub)]
mod native_orbit_cube {
    use bevy::prelude::*;
    use kalpa::abi::InlineStr;
    use kalpa::sync::{KalpaSyncPlugin, LightParams, MeshSource, SurfaceAssets, SurfaceParams};

    const COLOR_CYAN: Vec4 = Vec4::new(0.18, 0.76, 1.0, 1.0);
    const COLOR_MAGENTA: Vec4 = Vec4::new(0.96, 0.34, 0.74, 1.0);

    #[derive(Component, Copy, Clone, Default)]
    pub struct Cube;

    #[derive(Component, Copy, Clone, Default)]
    pub struct Frozen;

    #[derive(Component, Copy, Clone, Default)]
    pub struct Pillar;

    #[derive(Component, Copy, Clone)]
    #[require(Transform)]
    pub struct CubeMotion {
        pub euler: Vec3,
        pub active: bool,
    }

    impl Default for CubeMotion {
        fn default() -> Self {
            Self {
                euler: Vec3::ZERO,
                active: true,
            }
        }
    }

    #[derive(Resource, Copy, Clone)]
    pub struct SandboxConfig {
        pub orbit_speed: f32,
        pub pulse_amp: f32,
    }

    impl Default for SandboxConfig {
        fn default() -> Self {
            Self {
                orbit_speed: 1.4,
                pulse_amp: 0.28,
            }
        }
    }

    fn pulse_01(t: f32, freq: f32) -> f32 {
        0.5 + 0.5 * (t * freq).sin()
    }

    fn setup_scene(mut commands: Commands) {
        commands
            .spawn((
                Name::new("hero_cube"),
                Cube,
                CubeMotion::default(),
                Transform::from_xyz(0.0, 1.35, 0.0),
                MeshSource {
                    kind: 0,
                    dims: [1.0, 1.0, 1.0, 0.0],
                    ..Default::default()
                },
                SurfaceParams {
                    base_color: COLOR_CYAN.to_array(),
                    metallic: 0.35,
                    roughness: 0.25,
                    ..Default::default()
                },
                SurfaceAssets {
                    frag_shader: InlineStr::from_str_trunc("shaders/hologram.wesl"),
                    ..Default::default()
                },
            ))
            .with_children(|parent| {
                parent.spawn((
                    Name::new("orbit_light"),
                    Transform::from_xyz(1.8, 1.5, 1.8),
                    LightParams {
                        color: [1.0, 0.96, 0.9, 1.0],
                        intensity: 1_200_000.0,
                        range: 20.0,
                        shadows_enabled: 1,
                        ..Default::default()
                    },
                ));
            });

        let pillars: Vec<_> = (0..12)
            .map(|i| {
                (
                    Pillar,
                    Transform::from_xyz((i as f32 - 5.5) * 1.4, 0.5, -4.0),
                    MeshSource {
                        kind: 0,
                        dims: [0.5, 1.0, 0.5, 0.0],
                        ..Default::default()
                    },
                    SurfaceParams {
                        base_color: [0.25, 0.3, 0.4, 1.0],
                        roughness: 0.6,
                        ..Default::default()
                    },
                )
            })
            .collect();
        commands.spawn_batch(pillars);
    }

    #[allow(clippy::type_complexity)]
    fn orbit_cubes(
        time: Res<Time>,
        fixed_time: Res<Time<Fixed>>,
        cfg: Res<SandboxConfig>,
        mut q: Query<
            (&mut CubeMotion, &mut Transform, &mut SurfaceParams),
            (With<Cube>, Without<Frozen>),
        >,
    ) {
        let t = time.elapsed_secs_f64() as f32;
        let dt = fixed_time.delta_secs();
        let speed = cfg.orbit_speed;
        let amp = cfg.pulse_amp;

        q.par_iter_mut().for_each(|(mut m, mut tf, mut surf)| {
            if m.active {
                tf.translation = Vec3::new(
                    (t * speed).cos() * 0.75,
                    1.35 + (t * 2.6).sin() * amp,
                    (t * speed).sin() * 0.75,
                );
                m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
                tf.rotation = Quat::from_euler(EulerRot::XYZ, m.euler.x, m.euler.y, m.euler.z);
                surf.base_color = COLOR_CYAN.lerp(COLOR_MAGENTA, pulse_01(t, 1.8)).to_array();
            }
        });
    }

    pub struct NativeCubePlugin;

    impl Plugin for NativeCubePlugin {
        fn build(&self, app: &mut App) {
            app.add_plugins(KalpaSyncPlugin);
            app.init_resource::<SandboxConfig>();
            app.add_systems(Startup, setup_scene);
            app.add_systems(FixedUpdate, orbit_cubes);
        }
    }
}

/// Hand-written idiomatic Bevy `0.20.1` plugin mirroring `tests/fixtures/arena.kratu`.
#[allow(unreachable_pub)]
mod native_combat_arena {
    use bevy::input::ButtonInput;
    use bevy::input::keyboard::KeyCode;
    use bevy::prelude::*;
    use bevy::state::state_scoped::DespawnOnExit;

    #[derive(States, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub enum MatchState {
        #[default]
        Ready,
        Active,
    }

    #[derive(SubStates, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    #[source(MatchState = MatchState::Active)]
    pub enum WavePhase {
        #[default]
        Fighting,
    }

    #[derive(Component, Copy, Clone, Default)]
    pub struct Raider;

    #[derive(Component, Copy, Clone, Default)]
    pub struct Defeated;

    #[derive(Component, Copy, Clone, Debug)]
    #[relationship(relationship_target = TargetOfSources)]
    pub struct TargetOf(pub Entity);

    #[derive(Component, Debug, Default)]
    #[relationship_target(relationship = TargetOf)]
    pub struct TargetOfSources(Vec<Entity>);

    #[derive(Component, Copy, Clone)]
    #[allow(dead_code)]
    pub struct Health {
        pub current: f32,
        pub max: f32,
    }

    impl Default for Health {
        fn default() -> Self {
            Self {
                current: 100.0,
                max: 100.0,
            }
        }
    }

    #[derive(Component, Copy, Clone)]
    #[component(storage = "SparseSet")]
    pub struct Shield {
        pub points: f32,
    }

    #[derive(Component, Copy, Clone, Default)]
    pub struct TargetPos {
        pub pos: Vec3,
    }

    #[derive(Component, Copy, Clone, Default)]
    pub struct AttackCooldown {
        pub remaining: f32,
    }

    #[derive(Resource, Copy, Clone, Default)]
    pub struct ArenaScore {
        pub points: i32,
        pub eliminations: u32,
    }

    #[derive(EntityEvent, Copy, Clone, Debug)]
    pub struct Damaged {
        #[event_target]
        pub entity: Entity,
        pub amount: f32,
    }

    #[derive(Message, Copy, Clone, Debug)]
    pub struct ScoreDelta {
        pub points: i32,
    }

    #[repr(u8)]
    #[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
    #[require(Transform, Health)]
    pub enum AiState {
        #[default]
        Idle,
        Chase,
        Attack,
    }

    #[derive(SystemSet, Copy, Clone, Debug, PartialEq, Eq, Hash)]
    pub enum CombatSet {
        Cooldowns,
        Ai,
        Reap,
        Tally,
    }

    fn spawn_wave(mut commands: Commands) {
        commands.spawn((
            Name::new("arena_boss"),
            DespawnOnExit(MatchState::Active),
            Transform::default(),
            Health {
                current: 250.0,
                max: 250.0,
            },
            Shield { points: 40.0 },
        ));
        let raiders: Vec<_> = (0..4)
            .map(|i| {
                (
                    Raider,
                    DespawnOnExit(MatchState::Active),
                    AiState::Idle,
                    TargetPos { pos: Vec3::ZERO },
                    Transform::from_xyz((i as f32) * 0.5, 0.0, 1.5),
                    Health {
                        current: 40.0,
                        max: 40.0,
                    },
                )
            })
            .collect();
        commands.spawn_batch(raiders);
    }

    fn on_add_raider(
        trigger: On<Add<Raider>>,
        mut commands: Commands,
        boss_q: Query<(Entity, &Name)>,
    ) {
        let raider = trigger.event_target();
        for (boss, name) in &boss_q {
            if name.as_str() == "arena_boss" {
                commands.entity(raider).insert(TargetOf(boss));
            }
        }
    }

    fn begin_match(keys: Res<ButtonInput<KeyCode>>, mut next: ResMut<NextState<MatchState>>) {
        if keys.just_pressed(KeyCode::Enter) {
            next.set(MatchState::Active);
        }
    }

    fn tick_cooldowns(fixed_time: Res<Time<Fixed>>, mut q: Query<&mut AttackCooldown>) {
        let dt = fixed_time.delta_secs();
        for mut cd in &mut q {
            if cd.remaining > 0.0 {
                cd.remaining = (cd.remaining - dt).max(0.0);
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn update_ai_state(
        mut commands: Commands,
        mut q: Query<(
            Entity,
            &mut AiState,
            &Transform,
            &TargetPos,
            Option<&TargetOf>,
            Option<&AttackCooldown>,
        )>,
    ) {
        for (entity, mut ai, tf, target, rel, cd) in &mut q {
            *ai = match *ai {
                AiState::Idle if (target.pos - tf.translation).length() < 12.0 => AiState::Chase,
                AiState::Chase if (target.pos - tf.translation).length() < 2.2 => {
                    if let Some(r) = rel {
                        commands.trigger(Damaged {
                            entity: r.0,
                            amount: 15.0,
                        });
                    }
                    commands
                        .entity(entity)
                        .insert(AttackCooldown { remaining: 0.75 });
                    AiState::Attack
                }
                AiState::Attack if cd.is_none_or(|t| t.remaining <= 0.0) => AiState::Idle,
                other => other,
            };
        }
    }

    fn on_damaged(
        ev: On<Damaged>,
        mut commands: Commands,
        mut q: Query<(&mut Health, Option<&mut Shield>)>,
    ) {
        let target = ev.event_target();
        if let Ok((mut hp, sh)) = q.get_mut(target) {
            let mut dmg = ev.amount;
            if let Some(mut shield) = sh
                && dmg > 0.0
                && shield.points > 0.0
            {
                let absorbed = shield.points.min(dmg);
                shield.points -= absorbed;
                dmg -= absorbed;
                if shield.points <= 0.0 {
                    commands.entity(target).remove::<Shield>();
                }
            }
            if dmg > 0.0 {
                hp.current = (hp.current - dmg).max(0.0);
                if hp.current <= 0.0 {
                    commands.entity(target).insert(Defeated);
                }
            }
        }
    }

    fn on_remove_shield(_trigger: On<Remove<Shield>>) {}

    fn reap_defeated(
        mut commands: Commands,
        mut score: ResMut<ArenaScore>,
        mut writer: MessageWriter<ScoreDelta>,
        q: Query<Entity, (With<Raider>, With<Defeated>)>,
    ) {
        let mut removed = 0u32;
        for e in &q {
            writer.write(ScoreDelta { points: 50 });
            commands.entity(e).despawn();
            removed += 1;
        }
        if removed > 0 {
            score.eliminations += removed;
        }
    }

    fn tally_scores(mut score: ResMut<ArenaScore>, mut reader: MessageReader<ScoreDelta>) {
        let mut delta = 0i32;
        for m in reader.read() {
            delta += m.points;
        }
        if delta != 0 {
            score.points += delta;
        }
    }

    pub struct NativeArenaPlugin;

    impl Plugin for NativeArenaPlugin {
        fn build(&self, app: &mut App) {
            app.init_resource::<ArenaScore>();
            app.init_state::<MatchState>();
            app.add_sub_state::<WavePhase>();
            app.add_message::<ScoreDelta>();
            app.add_observer(on_add_raider);
            app.add_observer(on_damaged);
            app.add_observer(on_remove_shield);
            app.configure_sets(
                FixedUpdate,
                (
                    CombatSet::Cooldowns,
                    CombatSet::Ai,
                    CombatSet::Reap,
                    CombatSet::Tally,
                )
                    .chain(),
            );
            app.add_systems(OnEnter(MatchState::Active), spawn_wave);
            app.add_systems(Update, begin_match.run_if(in_state(MatchState::Ready)));
            app.add_systems(
                FixedUpdate,
                (
                    tick_cooldowns.in_set(CombatSet::Cooldowns),
                    update_ai_state.in_set(CombatSet::Ai),
                    reap_defeated.in_set(CombatSet::Reap),
                    tally_scores.in_set(CombatSet::Tally),
                )
                    .run_if(in_state(WavePhase::Fighting)),
            );
        }
    }
}

fn bench_native_vs_transpiled_vs_jit_10_ticks(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_transpiled_vs_jit_10_ticks");
    group.sample_size(30);
    group.measurement_time(Duration::from_secs(3));

    {
        let mut cube_native = new_headless_app(native_orbit_cube::NativeCubePlugin);
        cube_native.update();
        assert_eq!(
            cube_native
                .world_mut()
                .query_filtered::<Entity, With<native_orbit_cube::Pillar>>()
                .iter(cube_native.world())
                .count(),
            12
        );
        group.bench_function("orbit_cube_native_bevy", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut cube_native).update();
                }
            });
        });

        let mut cube_rust = new_headless_app(orbit_cube_mod::SandboxCubePlugin);
        cube_rust.update();
        assert_eq!(
            cube_rust
                .world_mut()
                .query_filtered::<Entity, With<orbit_cube_mod::Pillar>>()
                .iter(cube_rust.world())
                .count(),
            12
        );
        group.bench_function("orbit_cube_transpiled_rust", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut cube_rust).update();
                }
            });
        });

        let mut cube_jit = new_headless_app(KalpaPlugin::default());
        compile_and_mount(&mut cube_jit, CUBE_SRC);
        cube_jit.update();
        assert_eq!(
            cube_jit
                .world_mut()
                .query_filtered::<Entity, With<kalpa::runtime::SurfaceParams>>()
                .iter(cube_jit.world())
                .count(),
            13
        );
        group.bench_function("orbit_cube_kalpa_jit", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut cube_jit).update();
                }
            });
        });
    }

    {
        let mut arena_native = new_headless_app(native_combat_arena::NativeArenaPlugin);
        arena_native.update();
        press_enter_once(&mut arena_native);
        let check_arena_native = |app: &mut App| {
            assert_eq!(
                *app.world()
                    .resource::<State<native_combat_arena::MatchState>>()
                    .get(),
                native_combat_arena::MatchState::Active
            );
            assert_eq!(
                *app.world()
                    .resource::<State<native_combat_arena::WavePhase>>()
                    .get(),
                native_combat_arena::WavePhase::Fighting
            );
            assert_eq!(
                app.world_mut()
                    .query_filtered::<Entity, With<native_combat_arena::Raider>>()
                    .iter(app.world())
                    .count(),
                4
            );
        };
        check_arena_native(&mut arena_native);
        let reset_arena_native = |app: &mut App| {
            app.world_mut()
                .resource_mut::<NextState<native_combat_arena::MatchState>>()
                .set(native_combat_arena::MatchState::Ready);
            app.update();
            press_enter_once(app);
        };
        group.bench_function("combat_arena_native_bevy", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    if i > 0 && i % 10 == 0 {
                        reset_arena_native(&mut arena_native);
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..10 {
                        black_box(&mut arena_native).update();
                    }
                    total += t0.elapsed();
                }
                total
            });
        });

        let mut arena_rust = new_headless_app(combat_arena_mod::DemoArenaPlugin);
        arena_rust.update();
        press_enter_once(&mut arena_rust);
        let check_arena_rust = |app: &mut App| {
            assert_eq!(
                *app.world()
                    .resource::<State<combat_arena_mod::MatchState>>()
                    .get(),
                combat_arena_mod::MatchState::Active
            );
            assert_eq!(
                *app.world()
                    .resource::<State<combat_arena_mod::WavePhase>>()
                    .get(),
                combat_arena_mod::WavePhase::Fighting
            );
            assert_eq!(
                app.world_mut()
                    .query_filtered::<Entity, With<combat_arena_mod::Raider>>()
                    .iter(app.world())
                    .count(),
                4
            );
        };
        check_arena_rust(&mut arena_rust);
        let reset_arena_rust = |app: &mut App| {
            app.world_mut()
                .resource_mut::<NextState<combat_arena_mod::MatchState>>()
                .set(combat_arena_mod::MatchState::Ready);
            app.update();
            press_enter_once(app);
        };
        group.bench_function("combat_arena_transpiled_rust", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    if i > 0 && i % 10 == 0 {
                        reset_arena_rust(&mut arena_rust);
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..10 {
                        black_box(&mut arena_rust).update();
                    }
                    total += t0.elapsed();
                }
                total
            });
        });

        let mut arena_jit = new_headless_app(KalpaPlugin::default());
        compile_and_mount(&mut arena_jit, ARENA_SRC);
        arena_jit.update();
        press_enter_once(&mut arena_jit);
        let (match_h, wave_h) = {
            let states = arena_jit
                .world()
                .resource::<kalpa::runtime::DynamicStates>()
                .list_states();
            (
                states
                    .iter()
                    .find(|s| s.name == "MatchState")
                    .expect("MatchState")
                    .handle,
                states
                    .iter()
                    .find(|s| s.name == "WavePhase")
                    .expect("WavePhase")
                    .handle,
            )
        };
        let check_arena_jit = |app: &mut App| {
            let ds = app.world().resource::<kalpa::runtime::DynamicStates>();
            assert_eq!(ds.current_variant(match_h), Some(1));
            assert_eq!(ds.current_variant(wave_h), Some(0));
            let scoped = app
                .world_mut()
                .query_filtered::<Entity, With<kalpa::runtime::KalpaDespawnOnExit>>()
                .iter(app.world())
                .count();
            assert_eq!(scoped, 5); // 1 boss + 4 raiders
        };
        check_arena_jit(&mut arena_jit);
        let reset_arena_jit = |app: &mut App| {
            app.world_mut()
                .resource_mut::<kalpa::runtime::DynamicStates>()
                .set_next_state(match_h, 0, false);
            app.update();
            press_enter_once(app);
        };
        group.bench_function("combat_arena_kalpa_jit", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    if i > 0 && i % 10 == 0 {
                        reset_arena_jit(&mut arena_jit);
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..10 {
                        black_box(&mut arena_jit).update();
                    }
                    total += t0.elapsed();
                }
                total
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_arcade_compile_and_mount,
    bench_arcade_frame_tick_60hz,
    bench_native_vs_transpiled_vs_jit_10_ticks
);
criterion_main!(benches);
