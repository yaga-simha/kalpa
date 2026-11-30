#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion benchmarks for `examples/sandbox` canonical Kratu examples (`features/`, `combined/`,
//! `stress/`) and fair 3-way Native Bevy vs. Transpiled Rust vs. Kalpa JIT parity (`--features kratu-jit`).

include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"));

use std::hint::black_box;
use std::time::{Duration, Instant};

use bevy::MinimalPlugins;
use bevy::app::Plugins;
use bevy::ecs::batching::BatchingStrategy;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::tasks::ComputeTaskPool;
use bevy::time::{Fixed, TimeUpdateStrategy};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use kalpa::avian3d::KalpaAvianPlugin;
use kalpa::runtime::{
    DEFAULT_MOD_HEAP_LIMIT, KalpaPlugin, KalpaWorldExt, MeshSource, SurfaceParams,
    build_host_schema, host_api_syms_for_world,
};

const ARENA_SRC: &str = include_str!("../tests/fixtures/arena.kratu");

// Feature highlights
const FEAT_01_ECS_SRC: &str = include_str!("../assets/scripts/features/01_ecs_queries.kratu");
const FEAT_05_SIMD_SRC: &str = include_str!("../assets/scripts/features/05_parallel_simd.kratu");
const FEAT_06_PBR_SRC: &str = include_str!("../assets/scripts/features/06_3d_pbr_camera.kratu");
const FEAT_10_AVIAN_SRC: &str = include_str!("../assets/scripts/features/10_physics_avian3d.kratu");
const FEAT_11_UI_SRC: &str = include_str!("../assets/scripts/features/11_ui_layout.kratu");
const FEAT_12_FEATHERS_SRC: &str =
    include_str!("../assets/scripts/features/12_feathers_widgets.kratu");

// Combined multi-feature projects (4 projects, 6 files)
const COMB_PHYSICS_UI_SRC: &str =
    include_str!("../assets/scripts/combined/physics_ui_sandbox.kratu");
const COMB_TACTICAL_FSM_SRC: &str =
    include_str!("../assets/scripts/combined/tactical_fsm_hud.kratu");
const COMB_ARCADE_2D_SRC: &str =
    include_str!("../assets/scripts/combined/arcade_2d_shader_audio.kratu");
const COMB_DAG_CORE_SRC: &str =
    include_str!("../assets/scripts/combined/multi_module_world_core.kratu");
const COMB_DAG_FX_SRC: &str =
    include_str!("../assets/scripts/combined/multi_module_world_fx.kratu");
const COMB_DAG_UI_SRC: &str =
    include_str!("../assets/scripts/combined/multi_module_world_ui.kratu");

// Stress scripts (7)
const STRESS_PAR_SWARM_SRC: &str =
    include_str!("../assets/scripts/stress/stress_par_swarm.kratu");
const STRESS_CMD_CHURN_SRC: &str =
    include_str!("../assets/scripts/stress/stress_cmd_churn.kratu");
const STRESS_OBSERVER_CASCADE_SRC: &str =
    include_str!("../assets/scripts/stress/stress_observer_cascade.kratu");
const STRESS_MATERIAL_COW_SRC: &str =
    include_str!("../assets/scripts/stress/stress_material_sync_cow.kratu");
const STRESS_PHYSICS_QUERIES_SRC: &str =
    include_str!("../assets/scripts/stress/stress_physics_queries.kratu");
const STRESS_COMPILER_MEGA_SRC: &str =
    include_str!("../assets/scripts/stress/stress_compiler_mega.kratu");
const STRESS_HOTRELOAD_SRC: &str =
    include_str!("../assets/scripts/stress/stress_hotreload_lifecycle.kratu");

/// Exact 3-step Cody-Waite + degree-7 minimax `(sin(x), cos(x))` matching `crates/kratu/src/jit/expr.rs`.
#[inline(always)]
fn minimax_sin_cos(x: f32) -> (f32, f32) {
    let q_f = (x * core::f32::consts::FRAC_2_PI).round_ties_even();
    let neg_p1 = -f32::from_bits(0x3fc9_0000);
    let neg_p2 = -f32::from_bits(0x39fd_a000);
    let neg_p3 = -f32::from_bits(0x33a2_2169);
    let r = q_f.mul_add(neg_p3, q_f.mul_add(neg_p2, q_f.mul_add(neg_p1, x)));
    let r2 = r * r;
    let r3 = r * r2;
    let r4 = r2 * r2;

    let s1 = -1.666_665_5e-1_f32;
    let s2 = 8.332_161e-3_f32;
    let s3 = -1.951_529_6e-4_f32;
    let sin_r = r3.mul_add(r2.mul_add(r2.mul_add(s3, s2), s1), r);

    let c1 = 4.166_664_6e-2_f32;
    let c2 = -1.388_731_6e-3_f32;
    let c3 = 2.443_315_7e-5_f32;
    let cos_r = r4.mul_add(r2.mul_add(r2.mul_add(c3, c2), c1), (-0.5_f32).mul_add(r2, 1.0));

    let q_i = q_f as i32;
    let use_cos = (q_i & 1) != 0;
    let sin_mag = if use_cos { cos_r } else { sin_r };
    let cos_mag = if use_cos { sin_r } else { cos_r };
    let sign_sin = ((q_i & 2) as u32) << 30;
    let sign_cos = (((q_i.wrapping_add(1)) & 2) as u32) << 30;
    (
        f32::from_bits(sin_mag.to_bits() ^ sign_sin),
        f32::from_bits(cos_mag.to_bits() ^ sign_cos),
    )
}

#[inline(always)]
fn minimax_quat_from_euler(e: Vec3) -> Quat {
    let half = e * 0.5;
    let (sx, cx) = minimax_sin_cos(half.x);
    let (sy, cy) = minimax_sin_cos(half.y);
    let (sz, cz) = minimax_sin_cos(half.z);
    Quat::from_xyzw(
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    )
}

fn new_headless_app<M>(plugin: impl Plugins<M>) -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, plugin));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.finish();
    app.cleanup();
    app
}

fn new_headless_full_app<M>(plugin: impl Plugins<M>) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        StatesPlugin,
        TransformPlugin,
        bevy::asset::AssetPlugin {
            file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").to_owned(),
            ..default()
        },
        bevy::world_serialization::WorldSerializationPlugin,
        bevy::mesh::MeshPlugin,
        plugin,
    ));
    app.init_asset::<Shader>();
    app.init_asset::<Image>();
    app.init_asset::<Font>();
    app.init_asset::<bevy::audio::AudioSource>();
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app.finish();
    app.cleanup();
    app
}

fn compile_and_mount(app: &mut App, src: &str) {
    let schema = build_host_schema(app.world());
    let syms = host_api_syms_for_world(app.world());
    let parsed = kratu::parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema).expect("sema");
    let unexpected: Vec<_> = warnings
        .into_iter()
        .filter(|d| d.code != "W0105")
        .collect();
    assert!(unexpected.is_empty(), "sema warnings: {unexpected:#?}");
    let compiled = kratu::compile_jit(&mir, &syms).expect("compile_jit");
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .expect("load_compiled_kratu");
}

fn bench_sandbox_compile_and_mount(c: &mut Criterion) {
    let mut group = c.benchmark_group("sandbox_compile_and_mount");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(4));

    let single_scripts: [(&str, &str); 16] = [
        ("feat_01_ecs_queries", FEAT_01_ECS_SRC),
        ("feat_05_parallel_simd", FEAT_05_SIMD_SRC),
        ("feat_06_3d_pbr_camera", FEAT_06_PBR_SRC),
        ("feat_10_physics_avian3d", FEAT_10_AVIAN_SRC),
        ("feat_11_ui_layout", FEAT_11_UI_SRC),
        ("feat_12_feathers_widgets", FEAT_12_FEATHERS_SRC),
        ("combined_physics_ui_sandbox", COMB_PHYSICS_UI_SRC),
        ("combined_tactical_fsm_hud", COMB_TACTICAL_FSM_SRC),
        ("combined_arcade_2d_shader_audio", COMB_ARCADE_2D_SRC),
        ("stress_par_swarm", STRESS_PAR_SWARM_SRC),
        ("stress_cmd_churn", STRESS_CMD_CHURN_SRC),
        ("stress_observer_cascade", STRESS_OBSERVER_CASCADE_SRC),
        ("stress_material_sync_cow", STRESS_MATERIAL_COW_SRC),
        ("stress_physics_queries", STRESS_PHYSICS_QUERIES_SRC),
        ("stress_compiler_mega", STRESS_COMPILER_MEGA_SRC),
        ("stress_hotreload_lifecycle", STRESS_HOTRELOAD_SRC),
    ];

    for (name, src) in single_scripts {
        group.bench_function(name, |b| {
            b.iter_batched(
                || new_headless_full_app((KalpaPlugin::default(), KalpaAvianPlugin)),
                |mut app| {
                    compile_and_mount(&mut app, black_box(src));
                    let _ = black_box(app);
                },
                BatchSize::PerIteration,
            );
        });
    }

    group.bench_function("combined_multi_module_world_3_file_dag", |b| {
        b.iter_batched(
            || new_headless_full_app((KalpaPlugin::default(), KalpaAvianPlugin)),
            |mut app| {
                compile_and_mount(&mut app, black_box(COMB_DAG_CORE_SRC));
                compile_and_mount(&mut app, black_box(COMB_DAG_FX_SRC));
                compile_and_mount(&mut app, black_box(COMB_DAG_UI_SRC));
                let _ = black_box(app);
            },
            BatchSize::PerIteration,
        );
    });

    group.finish();
}

fn bench_sandbox_frame_tick_60hz(c: &mut Criterion) {
    let mut group = c.benchmark_group("sandbox_frame_tick_60hz");
    group.sample_size(25);
    group.measurement_time(Duration::from_secs(3));

    let scenarios: [(&str, &[&str]); 11] = [
        ("combined_physics_ui_sandbox", &[COMB_PHYSICS_UI_SRC]),
        ("combined_tactical_fsm_hud", &[COMB_TACTICAL_FSM_SRC]),
        ("combined_arcade_2d_shader_audio", &[COMB_ARCADE_2D_SRC]),
        (
            "combined_multi_module_world_dag",
            &[COMB_DAG_CORE_SRC, COMB_DAG_FX_SRC, COMB_DAG_UI_SRC],
        ),
        ("stress_par_swarm", &[STRESS_PAR_SWARM_SRC]),
        ("stress_cmd_churn", &[STRESS_CMD_CHURN_SRC]),
        ("stress_observer_cascade", &[STRESS_OBSERVER_CASCADE_SRC]),
        ("stress_material_sync_cow", &[STRESS_MATERIAL_COW_SRC]),
        ("stress_physics_queries", &[STRESS_PHYSICS_QUERIES_SRC]),
        ("stress_compiler_mega", &[STRESS_COMPILER_MEGA_SRC]),
        ("stress_hotreload_lifecycle", &[STRESS_HOTRELOAD_SRC]),
    ];

    for (label, srcs) in scenarios {
        let mut app = new_headless_full_app((KalpaPlugin::default(), KalpaAvianPlugin));
        for src in srcs {
            compile_and_mount(&mut app, src);
        }
        for _ in 0..4 {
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

/// Hand-written idiomatic Bevy `0.20.1` plugin mirroring `assets/scripts/features/05_parallel_simd.kratu`.
#[allow(unreachable_pub)]
mod native_parallel_simd {
    use super::*;
    use kalpa::sync::KalpaSyncPlugin;

    const COLOR_LO: Vec4 = Vec4::new(0.16, 0.68, 0.98, 1.0);
    const COLOR_HI: Vec4 = Vec4::new(0.98, 0.36, 0.68, 1.0);

    #[derive(Component, Copy, Clone, Default)]
    pub struct SimdParticle;

    #[derive(Component, Copy, Clone)]
    #[require(Transform, SurfaceParams)]
    pub struct SimdBody {
        pub phase: f32,
        pub orbit_radius: f32,
        pub uv_vel: Vec2,
        pub active: bool,
    }

    #[derive(Resource, Copy, Clone, Default)]
    pub struct SimdSummary {
        pub energy_sum: f32,
        pub active_count: u32,
        pub changed_count: u32,
    }

    #[derive(SystemSet, Copy, Clone, Debug, PartialEq, Eq, Hash)]
    pub enum SimdSet {
        Integrate,
        Reduce,
    }

    fn spawn_simd_ring(mut commands: Commands) {
        let batch: Vec<_> = (0..32u32)
            .map(|i| {
                let ph = (i as f32) * 0.19635;
                (
                    SimdParticle,
                    SimdBody {
                        phase: ph,
                        orbit_radius: 1.8 + ((i % 4) as f32) * 0.45,
                        uv_vel: Vec2::new(0.15, 0.25),
                        active: i % 8 != 7,
                    },
                    Transform::from_xyz(ph.cos() * 2.0, 1.0, ph.sin() * 2.0),
                    MeshSource {
                        kind: 0,
                        dims: [0.24, 0.24, 0.24, 0.0],
                        ..Default::default()
                    },
                    SurfaceParams {
                        base_color: COLOR_LO.to_array(),
                        metallic: 0.3,
                        roughness: 0.25,
                        ..Default::default()
                    },
                )
            })
            .collect();
        commands.spawn_batch(batch);
    }

    #[inline(always)]
    fn update_row(
        b: &mut SimdBody,
        tf: &mut Transform,
        surf: &mut SurfaceParams,
        dt: f32,
        t: f32,
        minimax: bool,
    ) {
        if !b.active {
            return;
        }
        b.phase += dt * 1.35;
        let (p, rot, alignment) = if minimax {
            let (s1, c1) = minimax_sin_cos(b.phase);
            let (s2, _) = minimax_sin_cos(b.phase * 2.0 + t);
            let pos = Vec3::new(c1 * b.orbit_radius, 1.0 + s2 * 0.35, s1 * b.orbit_radius);
            let tangent = Vec3::Y.cross(pos).normalize();
            let alignment = (0.5 + 0.5 * tangent.dot(Vec3::X)).clamp(0.0, 1.0);
            (
                pos,
                minimax_quat_from_euler(Vec3::new(0.0, b.phase, alignment * 0.5)),
                alignment,
            )
        } else {
            let pos = Vec3::new(
                b.phase.cos() * b.orbit_radius,
                1.0 + (b.phase * 2.0 + t).sin() * 0.35,
                b.phase.sin() * b.orbit_radius,
            );
            let tangent = Vec3::Y.cross(pos).normalize();
            let alignment = (0.5 + 0.5 * tangent.dot(Vec3::X)).clamp(0.0, 1.0);
            (
                pos,
                Quat::from_euler(EulerRot::XYZ, 0.0, b.phase, alignment * 0.5),
                alignment,
            )
        };
        let transformed = Mat4::IDENTITY * Vec4::new(p.x, p.y, p.z, 1.0);
        tf.translation = transformed.truncate();
        tf.rotation = rot * Quat::IDENTITY;
        let speed_mag = b.uv_vel.length();
        let factor = dt * speed_mag.clamp(0.1, 1.0);
        surf.uv_offset[0] += b.uv_vel.x * factor;
        surf.uv_offset[1] += b.uv_vel.y * factor;
        surf.base_color = COLOR_LO.lerp(COLOR_HI, alignment).to_array();
    }

    fn integrate_libm_default(
        fixed_time: Res<Time<Fixed>>,
        time: Res<Time>,
        mut q: Query<(&mut SimdBody, &mut Transform, &mut SurfaceParams), With<SimdParticle>>,
    ) {
        let dt = fixed_time.timestep().as_secs_f32();
        let t = time.elapsed_secs_f64() as f32;
        q.par_iter_mut().for_each(|(mut b, mut tf, mut surf)| {
            if !b.active {
                return;
            }
            update_row(&mut b, &mut tf, &mut surf, dt, t, false);
        });
    }

    fn integrate_minimax_chunked(
        fixed_time: Res<Time<Fixed>>,
        time: Res<Time>,
        mut q: Query<(&mut SimdBody, &mut Transform, &mut SurfaceParams), With<SimdParticle>>,
    ) {
        let dt = fixed_time.timestep().as_secs_f32();
        let t = time.elapsed_secs_f64() as f32;
        let threads = ComputeTaskPool::try_get().map_or(1, |p| p.thread_num()).max(1);
        let bs = 32usize.div_ceil(threads).max(1);
        if let Ok(iter) = q.contiguous_par_iter_mut() {
            iter.batching_strategy(BatchingStrategy::fixed(bs))
                .for_each(|(mut bs_s, mut tfs_s, mut surfs_s)| {
                    let b_slice: &mut [SimdBody] = &mut bs_s;
                    let tf_slice: &mut [Transform] = &mut tfs_s;
                    let s_slice: &mut [SurfaceParams] = &mut surfs_s;
                    for ((b, tf), surf) in b_slice
                        .iter_mut()
                        .zip(tf_slice.iter_mut())
                        .zip(s_slice.iter_mut())
                    {
                        update_row(b, tf, surf, dt, t, true);
                    }
                });
        }
    }

    fn reduce_simd_summary(
        mut summary: ResMut<SimdSummary>,
        tf_all: Query<&Transform, With<SimdParticle>>,
        body_all: Query<&SimdBody, With<SimdParticle>>,
        tf_changed: Query<&Transform, (With<SimdParticle>, Changed<Transform>)>,
    ) {
        summary.energy_sum = tf_all.iter().map(|tf| tf.translation.length()).sum();
        summary.active_count = body_all.iter().filter(|b| b.active).count() as u32;
        summary.changed_count = tf_changed.iter().count() as u32;
    }

    pub struct NativeSimdPlugin {
        pub minimax_chunked: bool,
    }

    impl Plugin for NativeSimdPlugin {
        fn build(&self, app: &mut App) {
            app.add_plugins(KalpaSyncPlugin);
            app.init_resource::<SimdSummary>();
            app.configure_sets(FixedUpdate, (SimdSet::Integrate, SimdSet::Reduce).chain());
            app.add_systems(Startup, spawn_simd_ring);
            if self.minimax_chunked {
                app.add_systems(
                    FixedUpdate,
                    integrate_minimax_chunked.in_set(SimdSet::Integrate),
                );
            } else {
                app.add_systems(FixedUpdate, integrate_libm_default.in_set(SimdSet::Integrate));
            }
            app.add_systems(FixedUpdate, reduce_simd_summary.in_set(SimdSet::Reduce));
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

fn sum_simd_translations(app: &mut App) -> Vec3 {
    let world = app.world_mut();
    let mut q = world.query::<(&Transform, &SurfaceParams)>();
    q.iter(world).fold(Vec3::ZERO, |acc, (tf, _)| acc + tf.translation)
}

fn bench_native_vs_transpiled_vs_jit_10_ticks(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_transpiled_vs_jit_10_ticks");
    group.sample_size(30);
    group.measurement_time(Duration::from_secs(3));

    // 1. `05_parallel_simd.kratu`: 32 @par entities + trig/mat4/quat + reduce/count/changed
    {
        let mut simd_nat_libm =
            new_headless_app(native_parallel_simd::NativeSimdPlugin { minimax_chunked: false });
        let mut simd_nat_mm =
            new_headless_app(native_parallel_simd::NativeSimdPlugin { minimax_chunked: true });
        let mut simd_tr =
            new_headless_app(features_05_parallel_simd_mod::FeaturesParallelSimdPlugin);
        let mut simd_jit = new_headless_app(KalpaPlugin::default());
        compile_and_mount(&mut simd_jit, FEAT_05_SIMD_SRC);

        for _ in 0..10 {
            simd_nat_libm.update();
            simd_nat_mm.update();
            simd_tr.update();
            simd_jit.update();
        }

        // Pre-bench numerical + count parity assertions across all 4 targets
        let sum_libm = simd_nat_libm
            .world()
            .resource::<native_parallel_simd::SimdSummary>();
        let sum_mm = simd_nat_mm
            .world()
            .resource::<native_parallel_simd::SimdSummary>();
        let sum_tr = simd_tr
            .world()
            .resource::<features_05_parallel_simd_mod::SimdSummary>();
        assert_eq!(sum_libm.active_count, 28);
        assert_eq!(sum_libm.changed_count, 28);
        assert_eq!(sum_mm.active_count, 28);
        assert_eq!(sum_tr.active_count, 28);
        assert_eq!(sum_tr.changed_count, 28);
        assert!((sum_libm.energy_sum - sum_mm.energy_sum).abs() < 1e-3);
        assert!((sum_libm.energy_sum - sum_tr.energy_sum).abs() < 1e-3);

        let pos_libm = sum_simd_translations(&mut simd_nat_libm);
        let pos_mm = sum_simd_translations(&mut simd_nat_mm);
        let pos_tr = sum_simd_translations(&mut simd_tr);
        let pos_jit = sum_simd_translations(&mut simd_jit);
        assert!(pos_libm.abs_diff_eq(pos_mm, 1e-3));
        assert!(pos_libm.abs_diff_eq(pos_tr, 1e-3));
        assert!(
            pos_libm.abs_diff_eq(pos_jit, 1e-2),
            "parallel_simd parity mismatch: libm={pos_libm:?} jit={pos_jit:?}"
        );

        group.bench_function("parallel_simd_native_libm", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut simd_nat_libm).update();
                }
            });
        });
        group.bench_function("parallel_simd_native_minimax_chunked", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut simd_nat_mm).update();
                }
            });
        });
        group.bench_function("parallel_simd_transpiled_rust", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut simd_tr).update();
                }
            });
        });
        group.bench_function("parallel_simd_kalpa_jit", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut simd_jit).update();
                }
            });
        });
    }

    // 2. `tests/fixtures/arena.kratu`: States/SubStates, FSM, @sparse Shield, Relations, EntityEvent, Messages
    {
        let mut arena_native = new_headless_app(native_combat_arena::NativeArenaPlugin);
        arena_native.update();
        press_enter_once(&mut arena_native);
        let reset_arena_native = |app: &mut App| {
            app.world_mut()
                .resource_mut::<NextState<native_combat_arena::MatchState>>()
                .set(native_combat_arena::MatchState::Ready);
            app.update();
            press_enter_once(app);
        };

        let mut arena_rust = new_headless_app(combat_arena_mod::DemoArenaPlugin);
        arena_rust.update();
        press_enter_once(&mut arena_rust);
        let reset_arena_rust = |app: &mut App| {
            app.world_mut()
                .resource_mut::<NextState<combat_arena_mod::MatchState>>()
                .set(combat_arena_mod::MatchState::Ready);
            app.update();
            press_enter_once(app);
        };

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
        let reset_arena_jit = |app: &mut App| {
            app.world_mut()
                .resource_mut::<kalpa::runtime::DynamicStates>()
                .set_next_state(match_h, 0, false);
            app.update();
            press_enter_once(app);
        };

        // Pre-bench 10-tick parity assertion across Native, Transpiled, and JIT
        for _ in 0..10 {
            arena_native.update();
            arena_rust.update();
            arena_jit.update();
        }
        assert_eq!(
            arena_native
                .world_mut()
                .query_filtered::<Entity, With<native_combat_arena::Raider>>()
                .iter(arena_native.world())
                .count(),
            4
        );
        assert_eq!(
            arena_rust
                .world_mut()
                .query_filtered::<Entity, With<combat_arena_mod::Raider>>()
                .iter(arena_rust.world())
                .count(),
            4
        );
        let ds = arena_jit
            .world()
            .resource::<kalpa::runtime::DynamicStates>();
        assert_eq!(ds.current_variant(match_h), Some(1));
        assert_eq!(ds.current_variant(wave_h), Some(0));
        assert_eq!(
            arena_jit
                .world_mut()
                .query_filtered::<Entity, With<kalpa::runtime::KalpaDespawnOnExit>>()
                .iter(arena_jit.world())
                .count(),
            5
        );
        // Verify boss took 4 * 15 = 60 damage (40 absorbed by Shield -> Shield shattered, 230 HP left)
        let nat_boss_hp = arena_native
            .world_mut()
            .query::<(&Name, &native_combat_arena::Health)>()
            .iter(arena_native.world())
            .find(|(n, _)| n.as_str() == "arena_boss")
            .expect("native boss")
            .1
            .current;
        let tr_boss_hp = arena_rust
            .world_mut()
            .query::<(&Name, &combat_arena_mod::Health)>()
            .iter(arena_rust.world())
            .find(|(n, _)| n.as_str() == "arena_boss")
            .expect("tr boss")
            .1
            .current;
        assert!((nat_boss_hp - 230.0).abs() < 1e-4);
        assert!((tr_boss_hp - 230.0).abs() < 1e-4);

        reset_arena_native(&mut arena_native);
        reset_arena_rust(&mut arena_rust);
        reset_arena_jit(&mut arena_jit);

        group.bench_function("combat_arena_native_bevy", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    if i > 0 && i % 10 == 0 {
                        reset_arena_native(&mut arena_native);
                    }
                    let t0 = Instant::now();
                    for _ in 0..10 {
                        black_box(&mut arena_native).update();
                    }
                    total += t0.elapsed();
                }
                total
            });
        });

        group.bench_function("combat_arena_transpiled_rust", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    if i > 0 && i % 10 == 0 {
                        reset_arena_rust(&mut arena_rust);
                    }
                    let t0 = Instant::now();
                    for _ in 0..10 {
                        black_box(&mut arena_rust).update();
                    }
                    total += t0.elapsed();
                }
                total
            });
        });

        group.bench_function("combat_arena_kalpa_jit", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    if i > 0 && i % 10 == 0 {
                        reset_arena_jit(&mut arena_jit);
                    }
                    let t0 = Instant::now();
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
    bench_sandbox_compile_and_mount,
    bench_sandbox_frame_tick_60hz,
    bench_native_vs_transpiled_vs_jit_10_ticks
);
criterion_main!(benches);
