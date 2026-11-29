#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Head-to-head Criterion benchmarks comparing **Native Bevy `0.20.1` Rust**,
//! **Kratu Transpiled Rust (`kratu::transpile_rust`)**, and **Kalpa + Kratu Cranelift JIT**
//! (`--features kratu-jit`) across all core runtime axes and isolated 100k SIMD/reduce kernels:
//! 1. `@par` & serial ECS query updates (including trig orbit & 10% sparse filter)
//! 2. ECS `reduce` aggregations and filtered `count` (10k & 100k)
//! 3. Isolated 100k kernels (`par_sin_cos_100k`, `par_quat_euler_100k`, `par_vec3_12b_add_100k`, `reduce_i32_100k`)
//! 4. Structural commands (`spawn_batch`, ZST `insert`, `despawn`) via 16 B `CmdBuf` vs. `Commands`
//! 5. `States` (`DespawnOnExit`) and `fsm` entity state-machine transitions
//! 6. `MessageWriter`/`MessageReader` vs. `messages<M>()` (`run_schedule(FixedUpdate)`, `i32` total)
//!    and `EntityEvent` observers

use std::hint::black_box;
use std::time::{Duration, Instant};

use bevy::MinimalPlugins;
use bevy::ecs::message::Messages;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::state::state_scoped::DespawnOnExit;
use bevy::time::{Fixed, TimeUpdateStrategy};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, FrameTime, KalpaPlugin, KalpaWorldExt, SurfaceParams,
    build_host_schema, host_api_syms,
};

// ---------------------------------------------------------------------------
// Headless App Builders & Shared Helpers
// ---------------------------------------------------------------------------

fn new_headless_kalpa_app() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app
}

fn new_headless_native_app() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin));
    app.insert_resource(FrameTime {
        dt: 1.0 / 60.0,
        fixed_dt: 1.0 / 60.0,
        elapsed: 0.25,
        frame: 1,
    });
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app
}

fn setup_jit_app(src: &str, name: &str) -> App {
    let mut app = new_headless_kalpa_app();
    let schema = build_host_schema(app.world());
    let parsed = kratu::parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "{name} parse diagnostics: {:?}",
        parsed.diagnostics
    );
    let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &schema)
        .unwrap_or_else(|e| panic!("{name} sema failed: {e:#?}"));
    assert!(warnings.is_empty(), "{name} warnings: {warnings:#?}");
    let compiled = kratu::compile_jit(&mir, &host_api_syms())
        .unwrap_or_else(|e| panic!("{name} compile_jit failed: {e}"));
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .unwrap_or_else(|e| panic!("{name} load_compiled_kratu failed: {e}"));
    app.update();
    app
}

fn setup_transpiled_app<P: Plugin>(plugin: P) -> App {
    let mut app = new_headless_native_app();
    app.add_plugins(plugin);
    app.update();
    app
}

fn advance_bench_elapsed(app: &mut App, dt: f64) {
    if let Some(mut ft) = app.world_mut().get_resource_mut::<FrameTime>() {
        ft.elapsed += dt;
        ft.frame = ft.frame.wrapping_add(1);
    }
    if let Some(mut t) = app.world_mut().get_resource_mut::<Time>() {
        t.advance_by(Duration::from_secs_f64(dt));
    }
}

fn read_probe_translation_x(app: &mut App, target: &str) -> f32 {
    let world = app.world_mut();
    let mut q = world.query::<(&kalpa_runtime::EntityName, &Transform)>();
    q.iter(world)
        .find(|(n, _)| n.0.as_str() == target)
        .unwrap_or_else(|| panic!("missing probe `{target}`"))
        .1
        .translation
        .x
}

// ---------------------------------------------------------------------------
// 1. Native Components, Resources, States, Events & Messages
// ---------------------------------------------------------------------------

#[derive(Component, Copy, Clone)]
struct NativeTag;

#[derive(Component, Copy, Clone)]
struct NativeTagged;

#[derive(Component, Copy, Clone)]
struct NativeVel {
    v: Vec3,
}

#[derive(Component, Copy, Clone)]
struct NativeMotion {
    euler: Vec3,
    active: bool,
}

#[derive(Component, Copy, Clone)]
struct NativeTrigState {
    phase: f32,
    s: f32,
    c: f32,
}

#[derive(Component, Copy, Clone)]
struct NativeEulerState {
    euler: Vec3,
}

#[derive(Component, Copy, Clone)]
struct NativeIntVal {
    x: i32,
}

#[derive(Component, Copy, Clone)]
struct NativeHp {
    cur: f32,
}

#[derive(Resource, Default)]
struct NativeAccum {
    sum: f32,
    count: u32,
    int_sum: i32,
}

#[derive(Resource, Default)]
struct NativeCmdCtrl {
    active: bool,
}

#[derive(States, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
enum NativePhase {
    #[default]
    Idle,
    Active,
}

#[derive(Resource, Default)]
struct NativeStateCtrl {
    exit_now: bool,
}

#[repr(u8)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
enum NativeAi {
    #[default]
    Idle,
    Chase,
    Attack,
}

#[derive(Message, Copy, Clone, Debug)]
struct NativeScoreMsg {
    points: i32,
}

#[derive(Resource, Default)]
struct NativeScoreTotal {
    total: i32,
    last_batch: i32,
}

#[derive(EntityEvent, Copy, Clone, Debug)]
struct NativeHit {
    #[event_target]
    entity: Entity,
    dmg: f32,
}

// ---------------------------------------------------------------------------
// 1b. Transpiled Rust Benchmark Plugins (Generated via `kratu::transpile_rust`)
// ---------------------------------------------------------------------------

#[allow(unreachable_pub, dead_code, unused_variables, unused_mut)]
mod transpiled_benches {
    pub mod vec_integrate {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct BenchTag;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct Vel {
            pub v: Vec3,
        }
        impl Default for Vel {
            fn default() -> Self {
                Self {
                    v: Vec3::new(0.5, -0.25, 0.75),
                }
            }
        }

        pub fn spawn_entities<const N: u32>(mut commands: Commands) {
            commands.spawn_batch((0_u32..N).map(move |i| {
                (
                    BenchTag,
                    Vel {
                        v: Vec3::new(0.5_f32 + i as f32 * 0.0001_f32, -0.25_f32, 0.75),
                    },
                    Transform {
                        translation: Vec3::new(0.0, 1.0, 0.0),
                        ..default()
                    },
                )
            }));
        }

        pub fn integrate_par(
            fixed_time: Res<Time<Fixed>>,
            mut query: Query<(&mut Transform, &Vel), With<BenchTag>>,
        ) {
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            query.par_iter_mut().for_each(|(mut tf, vel)| {
                let delta = tf.rotation * (vel.v * dt);
                tf.translation += delta;
            });
        }

        pub fn integrate_serial(
            fixed_time: Res<Time<Fixed>>,
            mut query: Query<(&mut Transform, &Vel), With<BenchTag>>,
        ) {
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            for (mut tf, vel) in &mut query {
                let delta = tf.rotation * (vel.v * dt);
                tf.translation += delta;
            }
        }

        pub struct BenchVecIntegratePlugin<const N: u32, const PAR: bool>;
        impl<const N: u32, const PAR: bool> Plugin for BenchVecIntegratePlugin<N, PAR> {
            fn build(&self, app: &mut App) {
                app.add_systems(Startup, spawn_entities::<N>);
                if PAR {
                    app.add_systems(FixedUpdate, integrate_par);
                } else {
                    app.add_systems(FixedUpdate, integrate_serial);
                }
            }
        }
    }

    pub mod trig_orbit {
        use bevy::prelude::*;
        use kalpa_sync::{KalpaSyncPlugin, SurfaceParams};

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct OrbitTag;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct OrbitMotion {
            pub euler: Vec3,
            pub active: bool,
        }
        impl Default for OrbitMotion {
            fn default() -> Self {
                Self {
                    euler: Vec3::ZERO,
                    active: true,
                }
            }
        }

        pub fn spawn_entities<const N: u32>(mut commands: Commands) {
            commands.spawn_batch((0_u32..N).map(move |i| {
                (
                    OrbitTag,
                    OrbitMotion {
                        euler: Vec3::new(i as f32 * 0.001_f32, 0.0, 0.0),
                        active: true,
                    },
                    Transform {
                        translation: Vec3::new(0.0, 1.35, 0.0),
                        ..default()
                    },
                    SurfaceParams {
                        base_color: Vec4::new(0.18, 0.76, 1.0, 1.0).to_array(),
                        roughness: 0.25,
                        ..default()
                    },
                )
            }));
        }

        #[allow(clippy::type_complexity)]
        pub fn orbit_step(
            time: Res<Time>,
            fixed_time: Res<Time<Fixed>>,
            mut query: Query<(&mut OrbitMotion, &mut Transform, &mut SurfaceParams), With<OrbitTag>>,
        ) {
            let t: f32 = time.elapsed_secs_f64() as f32;
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            query.par_iter_mut().for_each(|(mut m, mut tf, mut surf)| {
                if m.active {
                    let phase: f32 = t + m.euler.x;
                    tf.translation = Vec3::new(
                        (phase * 1.4_f32).cos() * 0.75_f32,
                        1.35_f32 + (phase * 2.6_f32).sin() * 0.28_f32,
                        (phase * 1.4_f32).sin() * 0.75_f32,
                    );
                    m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
                    tf.rotation = Quat::from_euler(EulerRot::XYZ, m.euler.x, m.euler.y, m.euler.z);
                    surf.base_color = Vec4::new(0.18, 0.76, 1.0, 1.0)
                        .lerp(
                            Vec4::new(0.96, 0.34, 0.74, 1.0),
                            0.5_f32 + 0.5_f32 * (phase * 1.8_f32).sin(),
                        )
                        .to_array();
                }
            });
        }

        pub struct BenchTrigOrbitPlugin<const N: u32>;
        impl<const N: u32> Plugin for BenchTrigOrbitPlugin<N> {
            fn build(&self, app: &mut App) {
                app.add_plugins(KalpaSyncPlugin);
                app.add_systems(Startup, spawn_entities::<N>);
                app.add_systems(FixedUpdate, orbit_step);
            }
        }
    }

    pub mod sparse_filter {
        use bevy::prelude::*;
        use kalpa_sync::{KalpaSyncPlugin, SurfaceParams};

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct FilterTag;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct MotionFlag {
            pub active: bool,
        }

        pub fn spawn_entities<const N: u32>(mut commands: Commands) {
            commands.spawn_batch((0_u32..N).map(move |i| {
                (
                    FilterTag,
                    MotionFlag {
                        active: i % 10_u32 == 0_u32,
                    },
                    Transform {
                        translation: Vec3::new(0.0, 1.0, 0.0),
                        ..default()
                    },
                    SurfaceParams {
                        roughness: 0.5,
                        ..default()
                    },
                )
            }));
        }

        #[allow(clippy::type_complexity)]
        pub fn update_sparse(
            fixed_time: Res<Time<Fixed>>,
            mut query: Query<(&MotionFlag, &mut Transform, &mut SurfaceParams), With<FilterTag>>,
        ) {
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            query.par_iter_mut().for_each(|(m, mut tf, mut surf)| {
                if m.active {
                    tf.translation.x += 0.5_f32 * dt;
                    surf.roughness = 0.25;
                }
            });
        }

        pub struct BenchSparseFilterPlugin<const N: u32>;
        impl<const N: u32> Plugin for BenchSparseFilterPlugin<N> {
            fn build(&self, app: &mut App) {
                app.add_plugins(KalpaSyncPlugin);
                app.add_systems(Startup, spawn_entities::<N>);
                app.add_systems(FixedUpdate, update_sparse);
            }
        }
    }

    pub mod reduce_sum {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct BenchTag;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct Vel {
            pub v: Vec3,
        }
        impl Default for Vel {
            fn default() -> Self {
                Self {
                    v: Vec3::new(1.0, 0.5, 0.25),
                }
            }
        }

        #[derive(Resource, Copy, Clone, Debug, Default)]
        pub struct Accum {
            pub sum: f32,
        }

        pub fn spawn_entities<const N: u32>(mut commands: Commands) {
            commands.spawn_batch((0_u32..N).map(move |i| {
                (
                    BenchTag,
                    Vel {
                        v: Vec3::new(1.0_f32 + i as f32 * 0.001_f32, 0.5, 0.25),
                    },
                )
            }));
        }

        pub fn compute_sum(mut acc: ResMut<Accum>, query: Query<&Vel, With<BenchTag>>) {
            let total: f32 = {
                let mut s = 0.0_f32;
                for vel in &query {
                    s = s + vel.v.x + vel.v.y;
                }
                s
            };
            acc.sum = total;
        }

        pub struct BenchReduceSumPlugin<const N: u32>;
        impl<const N: u32> Plugin for BenchReduceSumPlugin<N> {
            fn build(&self, app: &mut App) {
                app.init_resource::<Accum>();
                app.add_systems(Startup, spawn_entities::<N>);
                app.add_systems(FixedUpdate, compute_sum);
            }
        }
    }

    pub mod count_filtered {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct CountTag;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct MotionFlag {
            pub active: bool,
        }

        #[derive(Resource, Copy, Clone, Debug, Default)]
        pub struct CountAccum {
            pub total: u32,
        }

        pub fn spawn_entities<const N: u32>(mut commands: Commands) {
            commands.spawn_batch(
                (0_u32..N).map(move |i| (CountTag, MotionFlag { active: i % 4_u32 == 0_u32 })),
            );
        }

        pub fn compute_count(
            mut acc: ResMut<CountAccum>,
            query: Query<&MotionFlag, With<CountTag>>,
        ) {
            let n: usize = {
                let mut cnt: usize = 0;
                for m in &query {
                    if m.active {
                        cnt += 1;
                    }
                }
                cnt
            };
            acc.total = n as u32;
        }

        pub struct BenchCountFilteredPlugin<const N: u32>;
        impl<const N: u32> Plugin for BenchCountFilteredPlugin<N> {
            fn build(&self, app: &mut App) {
                app.init_resource::<CountAccum>();
                app.add_systems(Startup, spawn_entities::<N>);
                app.add_systems(FixedUpdate, compute_count);
            }
        }
    }

    pub mod cmd_spawn {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct SpawnTag;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct Vel {
            pub v: Vec3,
        }
        impl Default for Vel {
            fn default() -> Self {
                Self {
                    v: Vec3::new(1.0, 0.0, 0.0),
                }
            }
        }

        pub fn spawn_1000(mut commands: Commands) {
            commands.spawn_batch((0_u32..1000_u32).map(move |i| {
                (
                    SpawnTag,
                    Transform {
                        translation: Vec3::new(i as f32, 0.0, 0.0),
                        ..default()
                    },
                    Vel {
                        v: Vec3::new(1.0, 0.0, 0.0),
                    },
                )
            }));
        }

        pub struct BenchCmdSpawn1000Plugin;
        impl Plugin for BenchCmdSpawn1000Plugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Update, spawn_1000);
            }
        }
    }

    pub mod cmd_insert {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct BaseTag;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct ExtraTag;

        pub fn setup_1000(mut commands: Commands) {
            commands.spawn_batch((0_u32..1000_u32).map(move |i| {
                (
                    BaseTag,
                    Transform {
                        translation: Vec3::new(i as f32, 0.0, 0.0),
                        ..default()
                    },
                )
            }));
        }

        pub fn insert_1000(
            mut commands: Commands,
            query: Query<Entity, (With<BaseTag>, Without<ExtraTag>)>,
        ) {
            for e in &query {
                commands.entity(e).try_insert(ExtraTag);
            }
        }

        pub fn remove_1000(mut commands: Commands, query: Query<Entity, With<ExtraTag>>) {
            for e in &query {
                commands.entity(e).try_remove::<ExtraTag>();
            }
        }

        pub struct BenchCmdInsert1000Plugin;
        impl Plugin for BenchCmdInsert1000Plugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Startup, setup_1000);
                app.add_systems(Update, insert_1000);
                app.add_systems(FixedUpdate, remove_1000);
            }
        }
    }

    pub mod cmd_despawn {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct TempTag;

        pub fn seed_1000(mut commands: Commands) {
            commands.spawn_batch((0_u32..1000_u32).map(move |i| {
                (
                    TempTag,
                    Transform {
                        translation: Vec3::new(i as f32, 0.0, 0.0),
                        ..default()
                    },
                )
            }));
        }

        pub fn despawn_1000(mut commands: Commands, query: Query<Entity, With<TempTag>>) {
            for e in &query {
                commands.entity(e).try_despawn();
            }
        }

        pub struct BenchCmdDespawnClean1000Plugin;
        impl Plugin for BenchCmdDespawnClean1000Plugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Update, seed_1000);
                app.add_systems(FixedUpdate, despawn_1000);
            }
        }
    }

    pub mod state_despawn {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct ScopedTag;

        #[derive(States, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
        pub enum Phase {
            #[default]
            Idle,
            Active,
        }

        #[derive(Resource, Copy, Clone, Debug)]
        pub struct PhaseCtrl {
            pub want_active: bool,
        }
        impl Default for PhaseCtrl {
            fn default() -> Self {
                Self { want_active: true }
            }
        }

        pub fn spawn_scoped(mut commands: Commands) {
            commands.spawn_batch((0_u32..1000_u32).map(move |i| {
                (
                    ScopedTag,
                    bevy::state::state_scoped::DespawnOnExit(Phase::Active),
                    Transform {
                        translation: Vec3::new(i as f32, 0.0, 0.0),
                        ..default()
                    },
                )
            }));
        }

        pub fn enter_active(mut ctrl: ResMut<PhaseCtrl>, mut next_phase: ResMut<NextState<Phase>>) {
            if ctrl.want_active {
                ctrl.want_active = false;
                next_phase.set_if_different(Phase::Active);
            }
        }

        pub fn exit_active(mut next_phase: ResMut<NextState<Phase>>) {
            next_phase.set_if_different(Phase::Idle);
        }

        pub struct BenchStateDespawn1000Plugin;
        impl Plugin for BenchStateDespawn1000Plugin {
            fn build(&self, app: &mut App) {
                app.init_resource::<PhaseCtrl>();
                app.init_state::<Phase>();
                app.add_systems(OnEnter(Phase::Active), spawn_scoped);
                app.add_systems(Update, enter_active.run_if(in_state(Phase::Idle)));
                app.add_systems(Update, exit_active.run_if(in_state(Phase::Active)));
            }
        }
    }

    pub mod fsm_1000 {
        use bevy::prelude::*;

        #[repr(u8)]
        #[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
        #[component(summary_tick)]
        #[require(Transform)]
        pub enum AiState {
            #[default]
            Idle = 0,
            Chase = 1,
            Attack = 2,
        }

        pub fn spawn_agents(mut commands: Commands) {
            commands.spawn_batch((0_u32..1000_u32).map(move |_i| {
                (
                    AiState::Idle,
                    Transform {
                        translation: Vec3::new(1.0, 0.0, 0.0),
                        ..default()
                    },
                )
            }));
        }

        pub fn update_ai_state(mut query: Query<(&mut AiState, &Transform)>) {
            query
                .par_iter_mut()
                .for_each(|(mut state, tf)| match *state {
                    AiState::Idle => {
                        if tf.translation.x < 10.0_f32 {
                            *state = AiState::Chase;
                        }
                    }
                    AiState::Chase => {
                        if tf.translation.x < 5.0_f32 {
                            *state = AiState::Attack;
                        }
                    }
                    AiState::Attack => {
                        if tf.translation.x >= 0.0_f32 {
                            *state = AiState::Idle;
                        }
                    }
                });
        }

        pub struct BenchFsm1000Plugin;
        impl Plugin for BenchFsm1000Plugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Startup, spawn_agents);
                app.add_systems(FixedUpdate, update_ai_state);
            }
        }
    }

    pub mod messages_1000 {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct MsgSource;

        #[derive(Resource, Copy, Clone, Debug, Default)]
        pub struct ScoreTotal {
            pub total: i32,
        }

        #[derive(Message, Copy, Clone, Debug, Default)]
        pub struct ScoreMsg {
            pub points: i32,
        }

        #[derive(SystemSet, Copy, Clone, Debug, PartialEq, Eq, Hash)]
        pub enum KratuSet {
            MsgTick0,
            MsgTick1,
        }

        pub fn setup_sources(mut commands: Commands) {
            commands.spawn_batch((0_u32..1000_u32).map(move |_i| MsgSource));
        }

        pub fn emit_scores(
            mut score_msg_events: MessageWriter<ScoreMsg>,
            query: Query<Entity, With<MsgSource>>,
        ) {
            for _e in &query {
                score_msg_events.write(ScoreMsg { points: 1_i32 });
            }
        }

        pub fn read_scores(
            mut res: ResMut<ScoreTotal>,
            mut score_msg_reader: MessageReader<ScoreMsg>,
        ) {
            let delta: i32 = {
                let mut acc = 0_i32;
                for msg in score_msg_reader.read() {
                    acc += msg.points;
                }
                acc
            };
            res.total += delta;
        }

        pub struct BenchMessages1000Plugin;
        impl Plugin for BenchMessages1000Plugin {
            fn build(&self, app: &mut App) {
                app.init_resource::<ScoreTotal>();
                app.add_message::<ScoreMsg>();
                app.add_systems(Startup, setup_sources);
                app.add_systems(FixedUpdate, emit_scores.in_set(KratuSet::MsgTick0));
                app.add_systems(
                    FixedUpdate,
                    read_scores
                        .in_set(KratuSet::MsgTick1)
                        .after(KratuSet::MsgTick0),
                );
            }
        }
    }

    pub mod entity_event_256 {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct TargetHp {
            pub cur: f32,
        }
        impl Default for TargetHp {
            fn default() -> Self {
                Self { cur: 10000.0 }
            }
        }

        #[derive(EntityEvent, Copy, Clone, Debug)]
        pub struct Hit {
            #[event_target]
            pub entity: Entity,
            pub dmg: f32,
        }
        impl Default for Hit {
            fn default() -> Self {
                Self {
                    entity: Entity::PLACEHOLDER,
                    dmg: 0.0,
                }
            }
        }

        pub fn spawn_targets(mut commands: Commands) {
            commands.spawn_batch((0_u32..256_u32).map(move |_i| TargetHp { cur: 10000.0 }));
        }

        pub fn fire_hits(mut commands: Commands, query: Query<(&TargetHp, Entity)>) {
            for (_hp, e) in &query {
                commands.trigger(Hit {
                    entity: e,
                    dmg: 1.0,
                });
            }
        }

        pub fn on_hit(ev: On<Hit>, mut query: Query<&mut TargetHp>) {
            if let Ok(mut hp) = query.get_mut(ev.event_target()) {
                hp.cur -= ev.dmg;
            }
        }

        pub struct BenchEntityEvent256Plugin;
        impl Plugin for BenchEntityEvent256Plugin {
            fn build(&self, app: &mut App) {
                app.add_observer(on_hit);
                app.add_systems(Startup, spawn_targets);
                app.add_systems(FixedUpdate, fire_hits);
            }
        }
    }

    pub mod par_sin_cos_100k {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct TrigState {
            pub phase: f32,
            pub s: f32,
            pub c: f32,
        }

        pub fn spawn_trig(mut commands: Commands) {
            commands.spawn_batch((0_u32..100000_u32).map(move |i| TrigState {
                phase: i as f32 * 0.001_f32,
                s: 0.0,
                c: 1.0,
            }));
        }

        pub fn step_sin_cos(
            time: Res<Time>,
            fixed_time: Res<Time<Fixed>>,
            mut query: Query<&mut TrigState>,
        ) {
            let t: f32 = time.elapsed_secs_f64() as f32;
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            query.par_iter_mut().for_each(|mut st| {
                let p: f32 = st.phase + t;
                st.s = p.sin();
                st.c = p.cos();
                st.phase += dt;
            });
        }

        pub struct BenchParSinCos100kPlugin;
        impl Plugin for BenchParSinCos100kPlugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Startup, spawn_trig);
                app.add_systems(FixedUpdate, step_sin_cos);
            }
        }
    }

    pub mod par_quat_euler_100k {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug, Default)]
        #[component(summary_tick)]
        pub struct EulerState {
            pub euler: Vec3,
        }

        pub fn spawn_quats(mut commands: Commands) {
            commands.spawn_batch((0_u32..100000_u32).map(move |i| {
                (
                    EulerState {
                        euler: Vec3::new(i as f32 * 0.001_f32, 0.2, 0.4),
                    },
                    Transform {
                        translation: Vec3::ZERO,
                        ..default()
                    },
                )
            }));
        }

        pub fn step_quat(
            fixed_time: Res<Time<Fixed>>,
            mut query: Query<(&mut EulerState, &mut Transform)>,
        ) {
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            query.par_iter_mut().for_each(|(mut es, mut tf)| {
                es.euler += Vec3::new(0.5, 1.0, 0.25) * dt;
                tf.rotation = Quat::from_euler(EulerRot::XYZ, es.euler.x, es.euler.y, es.euler.z);
            });
        }

        pub struct BenchParQuatEuler100kPlugin;
        impl Plugin for BenchParQuatEuler100kPlugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Startup, spawn_quats);
                app.add_systems(FixedUpdate, step_quat);
            }
        }
    }

    pub mod par_vec3_12b_add_100k {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct LinVel {
            pub v: Vec3,
        }
        impl Default for LinVel {
            fn default() -> Self {
                Self {
                    v: Vec3::new(1.0, -0.5, 0.25),
                }
            }
        }

        pub fn spawn_vecs(mut commands: Commands) {
            commands.spawn_batch((0_u32..100000_u32).map(move |i| {
                (
                    LinVel {
                        v: Vec3::new(0.5_f32 + i as f32 * 0.0001_f32, -0.25_f32, 0.75),
                    },
                    Transform {
                        translation: Vec3::ZERO,
                        ..default()
                    },
                )
            }));
        }

        pub fn step_vec3_add(fixed_time: Res<Time<Fixed>>, mut query: Query<(&mut Transform, &LinVel)>) {
            let dt: f32 = fixed_time.timestep().as_secs_f32();
            query.par_iter_mut().for_each(|(mut tf, vel)| {
                tf.translation += vel.v * dt;
            });
        }

        pub struct BenchParVec312bAdd100kPlugin;
        impl Plugin for BenchParVec312bAdd100kPlugin {
            fn build(&self, app: &mut App) {
                app.add_systems(Startup, spawn_vecs);
                app.add_systems(FixedUpdate, step_vec3_add);
            }
        }
    }

    pub mod reduce_i32_100k {
        use bevy::prelude::*;

        #[derive(Component, Copy, Clone, Debug)]
        #[component(summary_tick)]
        pub struct IntVal {
            pub x: i32,
        }
        impl Default for IntVal {
            fn default() -> Self {
                Self { x: 1_i32 }
            }
        }

        #[derive(Resource, Copy, Clone, Debug, Default)]
        pub struct IntAccum {
            pub total: i32,
        }

        pub fn spawn_ints(mut commands: Commands) {
            commands.spawn_batch((0_u32..100000_u32).map(move |i| IntVal {
                x: (i % 7_u32) as i32 + 1_i32,
            }));
        }

        pub fn sum_ints(mut acc: ResMut<IntAccum>, query: Query<&IntVal>) {
            acc.total = {
                let mut s = 0_i32;
                for v in &query {
                    s += v.x;
                }
                s
            };
        }

        pub struct BenchReduceI32100kPlugin;
        impl Plugin for BenchReduceI32100kPlugin {
            fn build(&self, app: &mut App) {
                app.init_resource::<IntAccum>();
                app.add_systems(Startup, spawn_ints);
                app.add_systems(FixedUpdate, sum_ints);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Group 1: Query Updates (@par, serial, trig_orbit, 10% sparse filter)
// ---------------------------------------------------------------------------

fn split_startup_spawns(count: usize, body_fn: impl Fn(&str, usize, usize) -> String) -> (String, String) {
    if count <= 50_000 {
        (body_fn("spawn_entities_0", 0, count), "spawn_entities_0".to_owned())
    } else {
        let mid = count / 2;
        let s0 = body_fn("spawn_entities_0", 0, mid);
        let s1 = body_fn("spawn_entities_1", mid, count);
        (
            format!("{s0}\n{s1}"),
            "spawn_entities_0, spawn_entities_1".to_owned(),
        )
    }
}

fn jit_vec_integrate_script(count: usize, parallel: bool) -> String {
    let par_attr = if parallel { "@par\n" } else { "" };
    let (spawns, sched) = split_startup_spawns(count, |name, a, b| {
        format!(
            r#"sys {name} {{
    spawn_batch({a}..{b}, |i| {{
        BenchTag,
        Vel {{ v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
    }});
}}"#
        )
    });
    format!(
        r#"
module bench::vec_integrate;
extern resource FrameTime;
extern component Transform;

tag BenchTag;
component Vel {{ v: vec3 = vec3(0.5, -0.25, 0.75) }}

{spawns}

{par_attr}sys integrate(time: &FrameTime) {{
    let dt = time.fixed_dt;
    query(tf: &mut Transform, vel: &Vel)
        .with<BenchTag>()
        .update(|c| {{
            c.tf.translation += c.tf.rotation * (c.vel.v * dt);
        }});
}}

schedule Startup {{ {sched} }}
schedule FixedUpdate {{ integrate }}
"#
    )
}

fn jit_trig_orbit_script(count: usize) -> String {
    let (spawns, sched) = split_startup_spawns(count, |name, a, b| {
        format!(
            r#"sys {name} {{
    spawn_batch({a}..{b}, |i| {{
        OrbitTag,
        OrbitMotion {{ euler: vec3((i as f32) * 0.001, 0.0, 0.0) }},
        Transform {{ translation: vec3(0.0, 1.35, 0.0) }},
        SurfaceParams {{ base_color: COLOR_CYAN, roughness: 0.25 }},
    }});
}}"#
        )
    });
    format!(
        r#"
module bench::trig_orbit;
extern resource FrameTime;
extern component Transform, SurfaceParams;
extern fn math::quat_from_euler(v: vec3) -> quat;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag OrbitTag;
component OrbitMotion {{
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}}

{spawns}

@par
sys orbit_step(time: &FrameTime) {{
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    query(m: &mut OrbitMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<OrbitTag>()
        .filter(|c| c.m.active)
        .update(|c| {{
            let phase = t + c.m.euler.x;
            c.tf.translation = vec3(cos(phase * 1.4) * 0.75, 1.35 + sin(phase * 2.6) * 0.28, sin(phase * 1.4) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
            c.surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, 0.5 + 0.5 * sin(phase * 1.8));
        }});
}}

schedule Startup {{ {sched} }}
schedule FixedUpdate {{ orbit_step }}
"#
    )
}

fn jit_sparse_filter_script(count: usize) -> String {
    format!(
        r#"
module bench::sparse_filter;
extern resource FrameTime;
extern component Transform, SurfaceParams;

tag FilterTag;
component MotionFlag {{ active: bool = false }}

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        FilterTag,
        MotionFlag {{ active: (i % 10) == 0 }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
        SurfaceParams {{ roughness: 0.5 }},
    }});
}}

@par
sys update_sparse(time: &FrameTime) {{
    let dt = time.fixed_dt;
    query(m: &MotionFlag, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<FilterTag>()
        .filter(|c| c.m.active)
        .update(|c| {{
            c.tf.translation.x += 0.5 * dt;
            c.surf.roughness = 0.25;
        }});
}}

schedule Startup {{ spawn_entities }}
schedule FixedUpdate {{ update_sparse }}
"#
    )
}

fn native_vec_integrate_par(
    time: Res<FrameTime>,
    mut q: Query<(&mut Transform, &NativeVel), With<NativeTag>>,
) {
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|(mut tf, vel)| {
        let delta = tf.rotation * (vel.v * dt);
        tf.translation += delta;
    });
}

fn native_vec_integrate_serial(
    time: Res<FrameTime>,
    mut q: Query<(&mut Transform, &NativeVel), With<NativeTag>>,
) {
    let dt = time.fixed_dt;
    for (mut tf, vel) in &mut q {
        let delta = tf.rotation * (vel.v * dt);
        tf.translation += delta;
    }
}

fn native_trig_orbit_par(
    time: Res<FrameTime>,
    mut q: Query<(&mut NativeMotion, &mut Transform, &mut SurfaceParams), With<NativeTag>>,
) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let c0 = Vec4::new(0.18, 0.76, 1.0, 1.0);
    let c1 = Vec4::new(0.96, 0.34, 0.74, 1.0);
    q.par_iter_mut().for_each(|(mut m, mut tf, mut surf)| {
        if m.active {
            let phase = t + m.euler.x;
            tf.translation = Vec3::new(
                (phase * 1.4).cos() * 0.75,
                1.35 + (phase * 2.6).sin() * 0.28,
                (phase * 1.4).sin() * 0.75,
            );
            m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
            tf.rotation = Quat::from_euler(EulerRot::XYZ, m.euler.x, m.euler.y, m.euler.z);
            let p = 0.5 + 0.5 * (phase * 1.8).sin();
            surf.base_color = c0.lerp(c1, p).to_array();
        }
    });
}

fn native_sparse_filter_par(
    time: Res<FrameTime>,
    mut q: Query<(&NativeMotion, &mut Transform, &mut SurfaceParams), With<NativeTag>>,
) {
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|(m, mut tf, mut surf)| {
        if m.active {
            tf.translation.x += 0.5 * dt;
            surf.roughness = 0.25;
        }
    });
}

fn spawn_native_vec_entities(app: &mut App, count: usize) {
    let batch: Vec<_> = (0..count)
        .map(|i| {
            (
                NativeTag,
                NativeVel {
                    v: Vec3::new(0.5 + (i as f32) * 0.0001, -0.25, 0.75),
                },
                Transform::from_xyz(0.0, 1.0, 0.0),
            )
        })
        .collect();
    app.world_mut().spawn_batch(batch);
}

fn spawn_native_trig_entities(app: &mut App, count: usize) {
    let batch: Vec<_> = (0..count)
        .map(|i| {
            (
                NativeTag,
                NativeMotion {
                    euler: Vec3::new((i as f32) * 0.001, 0.0, 0.0),
                    active: true,
                },
                Transform::from_xyz(0.0, 1.35, 0.0),
                SurfaceParams::default(),
            )
        })
        .collect();
    app.world_mut().spawn_batch(batch);
}

fn bench_native_vs_jit_query_update(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_jit_query_update");
    group.sample_size(25);

    for &count in &[10_000usize, 100_000] {
        let mut nat_par = new_headless_native_app();
        nat_par.add_systems(FixedUpdate, native_vec_integrate_par);
        spawn_native_vec_entities(&mut nat_par, count);
        nat_par.update();
        group.bench_with_input(
            BenchmarkId::new("native_par_vec_integrate", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut nat_par)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut tr_par = if count == 10_000 {
            setup_transpiled_app(transpiled_benches::vec_integrate::BenchVecIntegratePlugin::<10_000, true>)
        } else {
            setup_transpiled_app(transpiled_benches::vec_integrate::BenchVecIntegratePlugin::<100_000, true>)
        };
        group.bench_with_input(
            BenchmarkId::new("transpiled_par_vec_integrate", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut tr_par)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let vec_par_src = jit_vec_integrate_script(count, true);
        let mut jit_par = setup_jit_app(&vec_par_src, "vec_par.kratu");
        group.bench_with_input(
            BenchmarkId::new("jit_par_vec_integrate", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut jit_par)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut nat_trig = new_headless_native_app();
        nat_trig.add_systems(FixedUpdate, native_trig_orbit_par);
        spawn_native_trig_entities(&mut nat_trig, count);
        nat_trig.update();
        group.bench_with_input(
            BenchmarkId::new("native_par_trig_orbit", count),
            &count,
            |b, _| {
                b.iter(|| {
                    advance_bench_elapsed(&mut nat_trig, 1.0 / 60.0);
                    black_box(&mut nat_trig)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut tr_trig = if count == 10_000 {
            setup_transpiled_app(transpiled_benches::trig_orbit::BenchTrigOrbitPlugin::<10_000>)
        } else {
            setup_transpiled_app(transpiled_benches::trig_orbit::BenchTrigOrbitPlugin::<100_000>)
        };
        group.bench_with_input(
            BenchmarkId::new("transpiled_par_trig_orbit", count),
            &count,
            |b, _| {
                b.iter(|| {
                    advance_bench_elapsed(&mut tr_trig, 1.0 / 60.0);
                    black_box(&mut tr_trig)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let trig_src = jit_trig_orbit_script(count);
        let mut jit_trig = setup_jit_app(&trig_src, "trig_orbit.kratu");
        group.bench_with_input(
            BenchmarkId::new("jit_par_trig_orbit", count),
            &count,
            |b, _| {
                b.iter(|| {
                    advance_bench_elapsed(&mut jit_trig, 1.0 / 60.0);
                    black_box(&mut jit_trig)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );
    }

    // Serial 10k integration
    {
        let count = 10_000usize;
        let mut nat_ser = new_headless_native_app();
        nat_ser.add_systems(FixedUpdate, native_vec_integrate_serial);
        spawn_native_vec_entities(&mut nat_ser, count);
        nat_ser.update();
        group.bench_with_input(
            BenchmarkId::new("native_serial_vec_integrate", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut nat_ser)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut tr_ser = setup_transpiled_app(
            transpiled_benches::vec_integrate::BenchVecIntegratePlugin::<10_000, false>,
        );
        group.bench_with_input(
            BenchmarkId::new("transpiled_serial_vec_integrate", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut tr_ser)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let vec_ser_src = jit_vec_integrate_script(count, false);
        let mut jit_ser = setup_jit_app(&vec_ser_src, "vec_serial.kratu");
        group.bench_with_input(
            BenchmarkId::new("jit_serial_vec_integrate", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut jit_ser)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );
    }

    // 10% sparse filter at 10k
    {
        let count = 10_000usize;
        let mut nat_sparse = new_headless_native_app();
        nat_sparse.add_systems(FixedUpdate, native_sparse_filter_par);
        let batch: Vec<_> = (0..count)
            .map(|i| {
                (
                    NativeTag,
                    NativeMotion {
                        euler: Vec3::ZERO,
                        active: i % 10 == 0,
                    },
                    Transform::from_xyz(0.0, 1.0, 0.0),
                    SurfaceParams::default(),
                )
            })
            .collect();
        nat_sparse.world_mut().spawn_batch(batch);
        nat_sparse.update();
        group.bench_with_input(
            BenchmarkId::new("native_sparse_filter_10pct", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut nat_sparse)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut tr_sparse = setup_transpiled_app(
            transpiled_benches::sparse_filter::BenchSparseFilterPlugin::<10_000>,
        );
        group.bench_with_input(
            BenchmarkId::new("transpiled_sparse_filter_10pct", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut tr_sparse)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let sparse_src = jit_sparse_filter_script(count);
        let mut jit_sparse = setup_jit_app(&sparse_src, "sparse_filter.kratu");
        group.bench_with_input(
            BenchmarkId::new("jit_sparse_filter_10pct", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut jit_sparse)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// 3. Group 2: Reductions & Filtered Counts (10k & 100k)
// ---------------------------------------------------------------------------

fn jit_reduce_script(count: usize) -> String {
    let (spawns, sched) = split_startup_spawns(count, |name, a, b| {
        format!(
            r#"sys {name} {{
    spawn_batch({a}..{b}, |i| {{
        BenchTag,
        Vel {{ v: vec3(1.0 + (i as f32) * 0.001, 0.5, 0.25) }},
    }});
}}"#
        )
    });
    format!(
        r#"
module bench::reduce_sum;
extern component Transform, EntityName;

tag BenchTag;
component Vel {{ v: vec3 = vec3(1.0, 0.5, 0.25) }}
resource Accum {{ sum: f32 = 0.0 }}

sys spawn_probe {{
    spawn {{
        EntityName("reduce_probe"),
        Transform {{ translation: vec3(0.0, 0.0, 0.0) }},
    }};
}}

{spawns}

sys compute_sum(acc: &mut Accum) {{
    let total = query(vel: &Vel)
        .with<BenchTag>()
        .reduce(0.0, |s, c| s + c.vel.v.x + c.vel.v.y);
    acc.sum = total;
}}

sys publish_probe(acc: &Accum) {{
    query(tf: &mut Transform).named("reduce_probe").update(|c| {{
        c.tf.translation.x = acc.sum;
    }});
}}

schedule Startup {{ spawn_probe, {sched} }}
schedule FixedUpdate {{ compute_sum }}
schedule Update {{ publish_probe }}
"#
    )
}

fn jit_count_filtered_script(count: usize) -> String {
    let (spawns, sched) = split_startup_spawns(count, |name, a, b| {
        format!(
            r#"sys {name} {{
    spawn_batch({a}..{b}, |i| {{
        CountTag,
        MotionFlag {{ active: (i % 4) == 0 }},
    }});
}}"#
        )
    });
    format!(
        r#"
module bench::count_filtered;
extern component Transform, EntityName;

tag CountTag;
component MotionFlag {{ active: bool = false }}
resource CountAccum {{ total: u32 = 0 }}

sys spawn_probe {{
    spawn {{
        EntityName("count_probe"),
        Transform {{ translation: vec3(0.0, 0.0, 0.0) }},
    }};
}}

{spawns}

sys compute_count(acc: &mut CountAccum) {{
    let n = query(m: &MotionFlag)
        .with<CountTag>()
        .filter(|c| c.m.active)
        .count();
    acc.total = n as u32;
}}

sys publish_probe(acc: &CountAccum) {{
    query(tf: &mut Transform).named("count_probe").update(|c| {{
        c.tf.translation.x = acc.total as f32;
    }});
}}

schedule Startup {{ spawn_probe, {sched} }}
schedule FixedUpdate {{ compute_count }}
schedule Update {{ publish_probe }}
"#
    )
}

fn native_reduce_sum_sys(mut acc: ResMut<NativeAccum>, q: Query<&NativeVel, With<NativeTag>>) {
    acc.sum = q.iter().fold(0.0_f32, |s, vel| s + vel.v.x + vel.v.y);
}

fn native_count_filtered_sys(
    mut acc: ResMut<NativeAccum>,
    q: Query<&NativeMotion, With<NativeTag>>,
) {
    acc.count = q.iter().filter(|m| m.active).count() as u32;
}

fn bench_native_vs_jit_reduce_and_count(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_jit_reduce_and_count");
    group.sample_size(25);

    for &count in &[10_000usize, 100_000] {
        let mut nat_red = new_headless_native_app();
        nat_red.init_resource::<NativeAccum>();
        nat_red.add_systems(FixedUpdate, native_reduce_sum_sys);
        let batch: Vec<_> = (0..count)
            .map(|i| {
                (
                    NativeTag,
                    NativeVel {
                        v: Vec3::new(1.0 + (i as f32) * 0.001, 0.5, 0.25),
                    },
                )
            })
            .collect();
        nat_red.world_mut().spawn_batch(batch);
        nat_red.update();
        nat_red.world_mut().run_schedule(FixedUpdate);
        let nat_sum = nat_red.world().resource::<NativeAccum>().sum;
        assert!(nat_sum > 0.0);
        group.bench_with_input(
            BenchmarkId::new("native_reduce_sum", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut nat_red)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut tr_red = if count == 10_000 {
            setup_transpiled_app(transpiled_benches::reduce_sum::BenchReduceSumPlugin::<10_000>)
        } else {
            setup_transpiled_app(transpiled_benches::reduce_sum::BenchReduceSumPlugin::<100_000>)
        };
        tr_red.world_mut().run_schedule(FixedUpdate);
        let tr_sum = tr_red
            .world()
            .resource::<transpiled_benches::reduce_sum::Accum>()
            .sum;
        let tol = (nat_sum.abs() * 1e-4).max(1.0);
        assert!((tr_sum - nat_sum).abs() <= tol, "tr_sum={tr_sum} nat_sum={nat_sum}");
        group.bench_with_input(
            BenchmarkId::new("transpiled_reduce_sum", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut tr_red)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let red_src = jit_reduce_script(count);
        let mut jit_red = setup_jit_app(&red_src, "reduce_sum.kratu");
        jit_red.world_mut().run_schedule(FixedUpdate);
        jit_red.world_mut().run_schedule(Update);
        let jit_sum = read_probe_translation_x(&mut jit_red, "reduce_probe");
        assert!(
            (jit_sum - nat_sum).abs() <= tol,
            "jit_sum={jit_sum} nat_sum={nat_sum}"
        );
        group.bench_with_input(BenchmarkId::new("jit_reduce_sum", count), &count, |b, _| {
            b.iter(|| {
                black_box(&mut jit_red)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });
    }

    // Filtered count (10k & 100k, 25% active)
    for &count in &[10_000usize, 100_000] {
        let expected = (count / 4) as u32;
        let mut nat_cnt = new_headless_native_app();
        nat_cnt.init_resource::<NativeAccum>();
        nat_cnt.add_systems(FixedUpdate, native_count_filtered_sys);
        let batch: Vec<_> = (0..count)
            .map(|i| {
                (
                    NativeTag,
                    NativeMotion {
                        euler: Vec3::ZERO,
                        active: i % 4 == 0,
                    },
                )
            })
            .collect();
        nat_cnt.world_mut().spawn_batch(batch);
        nat_cnt.update();
        nat_cnt.world_mut().run_schedule(FixedUpdate);
        assert_eq!(nat_cnt.world().resource::<NativeAccum>().count, expected);
        group.bench_with_input(
            BenchmarkId::new("native_count_filtered_25pct", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut nat_cnt)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let mut tr_cnt = if count == 10_000 {
            setup_transpiled_app(
                transpiled_benches::count_filtered::BenchCountFilteredPlugin::<10_000>,
            )
        } else {
            setup_transpiled_app(
                transpiled_benches::count_filtered::BenchCountFilteredPlugin::<100_000>,
            )
        };
        tr_cnt.world_mut().run_schedule(FixedUpdate);
        assert_eq!(
            tr_cnt
                .world()
                .resource::<transpiled_benches::count_filtered::CountAccum>()
                .total,
            expected
        );
        group.bench_with_input(
            BenchmarkId::new("transpiled_count_filtered_25pct", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut tr_cnt)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );

        let cnt_src = jit_count_filtered_script(count);
        let mut jit_cnt = setup_jit_app(&cnt_src, "count_filtered.kratu");
        jit_cnt.world_mut().run_schedule(FixedUpdate);
        jit_cnt.world_mut().run_schedule(Update);
        assert_eq!(
            read_probe_translation_x(&mut jit_cnt, "count_probe") as u32,
            expected
        );
        group.bench_with_input(
            BenchmarkId::new("jit_count_filtered_25pct", count),
            &count,
            |b, _| {
                b.iter(|| {
                    black_box(&mut jit_cnt)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                });
            },
        );
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// 3b. Isolated 100k Kernels (Minimax Trig, Quat Euler, 12B Vec3 Add, i32 Reduce)
// ---------------------------------------------------------------------------

fn native_par_sin_cos_sys(time: Res<FrameTime>, mut q: Query<&mut NativeTrigState>) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|mut st| {
        let p = st.phase + t;
        st.s = p.sin();
        st.c = p.cos();
        st.phase += dt;
    });
}

fn native_par_quat_euler_sys(
    time: Res<FrameTime>,
    mut q: Query<(&mut NativeEulerState, &mut Transform)>,
) {
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|(mut es, mut tf)| {
        es.euler += Vec3::new(0.5, 1.0, 0.25) * dt;
        tf.rotation = Quat::from_euler(EulerRot::XYZ, es.euler.x, es.euler.y, es.euler.z);
    });
}

fn native_par_vec3_12b_add_sys(
    time: Res<FrameTime>,
    mut q: Query<(&mut Transform, &NativeVel)>,
) {
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|(mut tf, vel)| {
        tf.translation += vel.v * dt;
    });
}

fn native_reduce_i32_sys(mut acc: ResMut<NativeAccum>, q: Query<&NativeIntVal>) {
    acc.int_sum = q.iter().fold(0_i32, |s, v| s + v.x);
}

fn bench_native_vs_jit_kernels_100k(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_jit_kernels_100k");
    group.sample_size(25);
    let count = 100_000usize;

    // 1. par_sin_cos_100k (no quat_from_euler)
    {
        let mut nat = new_headless_native_app();
        nat.add_systems(FixedUpdate, native_par_sin_cos_sys);
        let batch: Vec<_> = (0..count)
            .map(|i| NativeTrigState {
                phase: (i as f32) * 0.001,
                s: 0.0,
                c: 1.0,
            })
            .collect();
        nat.world_mut().spawn_batch(batch);
        nat.update();
        group.bench_function("native_par_sin_cos_100k", |b| {
            b.iter(|| {
                advance_bench_elapsed(&mut nat, 1.0 / 60.0);
                black_box(&mut nat).world_mut().run_schedule(FixedUpdate);
            });
        });

        let mut tr =
            setup_transpiled_app(transpiled_benches::par_sin_cos_100k::BenchParSinCos100kPlugin);
        group.bench_function("transpiled_par_sin_cos_100k", |b| {
            b.iter(|| {
                advance_bench_elapsed(&mut tr, 1.0 / 60.0);
                black_box(&mut tr).world_mut().run_schedule(FixedUpdate);
            });
        });

        let jit_src = r#"
module bench::par_sin_cos_100k;
extern resource FrameTime;
component TrigState { phase: f32 = 0.0, s: f32 = 0.0, c: f32 = 0.0 }
sys spawn_trig_0 {
    spawn_batch(0..50000, |i| {
        TrigState { phase: (i as f32) * 0.001, s: 0.0, c: 1.0 },
    });
}
sys spawn_trig_1 {
    spawn_batch(50000..100000, |i| {
        TrigState { phase: (i as f32) * 0.001, s: 0.0, c: 1.0 },
    });
}
@par
sys step_sin_cos(time: &FrameTime) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    query(st: &mut TrigState).update(|c| {
        let p = c.st.phase + t;
        c.st.s = sin(p);
        c.st.c = cos(p);
        c.st.phase += dt;
    });
}
schedule Startup { spawn_trig_0, spawn_trig_1 }
schedule FixedUpdate { step_sin_cos }
"#;
        let mut jit = setup_jit_app(jit_src, "par_sin_cos_100k.kratu");
        group.bench_function("jit_par_sin_cos_100k", |b| {
            b.iter(|| {
                advance_bench_elapsed(&mut jit, 1.0 / 60.0);
                black_box(&mut jit).world_mut().run_schedule(FixedUpdate);
            });
        });
    }

    // 2. par_quat_euler_100k
    {
        let mut nat = new_headless_native_app();
        nat.add_systems(FixedUpdate, native_par_quat_euler_sys);
        let batch: Vec<_> = (0..count)
            .map(|i| {
                (
                    NativeEulerState {
                        euler: Vec3::new((i as f32) * 0.001, 0.2, 0.4),
                    },
                    Transform::default(),
                )
            })
            .collect();
        nat.world_mut().spawn_batch(batch);
        nat.update();
        group.bench_function("native_par_quat_euler_100k", |b| {
            b.iter(|| {
                black_box(&mut nat).world_mut().run_schedule(FixedUpdate);
            });
        });

        let mut tr = setup_transpiled_app(
            transpiled_benches::par_quat_euler_100k::BenchParQuatEuler100kPlugin,
        );
        group.bench_function("transpiled_par_quat_euler_100k", |b| {
            b.iter(|| {
                black_box(&mut tr).world_mut().run_schedule(FixedUpdate);
            });
        });

        let jit_src = r#"
module bench::par_quat_euler_100k;
extern resource FrameTime;
extern component Transform;
extern fn math::quat_from_euler(v: vec3) -> quat;
component EulerState { euler: vec3 = vec3(0.0, 0.0, 0.0) }
sys spawn_quats_0 {
    spawn_batch(0..50000, |i| {
        EulerState { euler: vec3((i as f32) * 0.001, 0.2, 0.4) },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
}
sys spawn_quats_1 {
    spawn_batch(50000..100000, |i| {
        EulerState { euler: vec3((i as f32) * 0.001, 0.2, 0.4) },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
}
@par
sys step_quat(time: &FrameTime) {
    let dt = time.fixed_dt;
    query(es: &mut EulerState, tf: &mut Transform).update(|c| {
        c.es.euler += vec3(0.5, 1.0, 0.25) * dt;
        c.tf.rotation = math::quat_from_euler(c.es.euler);
    });
}
schedule Startup { spawn_quats_0, spawn_quats_1 }
schedule FixedUpdate { step_quat }
"#;
        let mut jit = setup_jit_app(jit_src, "par_quat_euler_100k.kratu");
        assert_eq!(count_with_transform(jit.world_mut()), count);
        group.bench_function("jit_par_quat_euler_100k", |b| {
            b.iter(|| {
                black_box(&mut jit).world_mut().run_schedule(FixedUpdate);
            });
        });
    }

    // 3. par_vec3_12b_add_100k
    {
        let mut nat = new_headless_native_app();
        nat.add_systems(FixedUpdate, native_par_vec3_12b_add_sys);
        let batch: Vec<_> = (0..count)
            .map(|i| {
                (
                    NativeVel {
                        v: Vec3::new(0.5 + (i as f32) * 0.0001, -0.25, 0.75),
                    },
                    Transform::default(),
                )
            })
            .collect();
        nat.world_mut().spawn_batch(batch);
        nat.update();
        group.bench_function("native_par_vec3_12b_add_100k", |b| {
            b.iter(|| {
                black_box(&mut nat).world_mut().run_schedule(FixedUpdate);
            });
        });

        let mut tr = setup_transpiled_app(
            transpiled_benches::par_vec3_12b_add_100k::BenchParVec312bAdd100kPlugin,
        );
        group.bench_function("transpiled_par_vec3_12b_add_100k", |b| {
            b.iter(|| {
                black_box(&mut tr).world_mut().run_schedule(FixedUpdate);
            });
        });

        let jit_src = r#"
module bench::par_vec3_12b_add_100k;
extern resource FrameTime;
extern component Transform;
component LinVel { v: vec3 = vec3(1.0, -0.5, 0.25) }
sys spawn_vecs_0 {
    spawn_batch(0..50000, |i| {
        LinVel { v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
}
sys spawn_vecs_1 {
    spawn_batch(50000..100000, |i| {
        LinVel { v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) },
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    });
}
@par
sys step_vec3_add(time: &FrameTime) {
    let dt = time.fixed_dt;
    query(tf: &mut Transform, vel: &LinVel).update(|c| {
        c.tf.translation += c.vel.v * dt;
    });
}
schedule Startup { spawn_vecs_0, spawn_vecs_1 }
schedule FixedUpdate { step_vec3_add }
"#;
        let mut jit = setup_jit_app(jit_src, "par_vec3_12b_add_100k.kratu");
        assert_eq!(count_with_transform(jit.world_mut()), count);
        group.bench_function("jit_par_vec3_12b_add_100k", |b| {
            b.iter(|| {
                black_box(&mut jit).world_mut().run_schedule(FixedUpdate);
            });
        });
    }

    // 4. reduce_i32_100k
    {
        let expected_sum: i32 = (0..count as i32).map(|i| (i % 7) + 1).sum();
        let mut nat = new_headless_native_app();
        nat.init_resource::<NativeAccum>();
        nat.add_systems(FixedUpdate, native_reduce_i32_sys);
        let batch: Vec<_> = (0..count)
            .map(|i| NativeIntVal {
                x: ((i % 7) as i32) + 1,
            })
            .collect();
        nat.world_mut().spawn_batch(batch);
        nat.update();
        nat.world_mut().run_schedule(FixedUpdate);
        assert_eq!(nat.world().resource::<NativeAccum>().int_sum, expected_sum);
        group.bench_function("native_reduce_i32_100k", |b| {
            b.iter(|| {
                black_box(&mut nat).world_mut().run_schedule(FixedUpdate);
            });
        });

        let mut tr =
            setup_transpiled_app(transpiled_benches::reduce_i32_100k::BenchReduceI32100kPlugin);
        tr.world_mut().run_schedule(FixedUpdate);
        assert_eq!(
            tr.world()
                .resource::<transpiled_benches::reduce_i32_100k::IntAccum>()
                .total,
            expected_sum
        );
        group.bench_function("transpiled_reduce_i32_100k", |b| {
            b.iter(|| {
                black_box(&mut tr).world_mut().run_schedule(FixedUpdate);
            });
        });

        let jit_src = r#"
module bench::reduce_i32_100k;
extern component Transform, EntityName;
component IntVal { x: i32 = 1 }
resource IntAccum { total: i32 = 0 }
sys spawn_probe {
    spawn {
        EntityName("int_probe"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}
sys spawn_ints_0 {
    spawn_batch(0..50000, |i| {
        IntVal { x: ((i % 7) as i32) + 1 },
    });
}
sys spawn_ints_1 {
    spawn_batch(50000..100000, |i| {
        IntVal { x: ((i % 7) as i32) + 1 },
    });
}
sys sum_ints(acc: &mut IntAccum) {
    acc.total = query(v: &IntVal).reduce(0, |s, c| s + c.v.x);
}
sys publish_probe(acc: &IntAccum) {
    query(tf: &mut Transform).named("int_probe").update(|c| {
        c.tf.translation.x = acc.total as f32;
    });
}
schedule Startup { spawn_probe, spawn_ints_0, spawn_ints_1 }
schedule FixedUpdate { sum_ints }
schedule Update { publish_probe }
"#;
        let mut jit = setup_jit_app(jit_src, "reduce_i32_100k.kratu");
        jit.world_mut().run_schedule(FixedUpdate);
        jit.world_mut().run_schedule(Update);
        assert_eq!(
            read_probe_translation_x(&mut jit, "int_probe") as i32,
            expected_sum
        );
        group.bench_function("jit_reduce_i32_100k", |b| {
            b.iter(|| {
                black_box(&mut jit).world_mut().run_schedule(FixedUpdate);
            });
        });
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// 4. Group 3: Structural Commands (spawn_batch, ZST insert, despawn @ 1,000)
// ---------------------------------------------------------------------------

fn native_spawn_batch_1000_sys(mut commands: Commands, ctrl: Res<NativeCmdCtrl>) {
    if !ctrl.active {
        return;
    }
    let batch: Vec<_> = (0..1000)
        .map(|i| {
            (
                NativeTag,
                Transform::from_xyz(i as f32, 0.0, 0.0),
                NativeVel { v: Vec3::X },
            )
        })
        .collect();
    commands.spawn_batch(batch);
}

fn native_insert_1000_sys(
    mut commands: Commands,
    q: Query<Entity, (With<NativeTag>, Without<NativeTagged>)>,
) {
    for e in &q {
        commands.entity(e).insert(NativeTagged);
    }
}

fn native_despawn_1000_sys(mut commands: Commands, q: Query<Entity, With<NativeTag>>) {
    for e in &q {
        commands.entity(e).despawn();
    }
}

fn despawn_all_with_transform(world: &mut World) {
    let mut q = world.query_filtered::<Entity, With<Transform>>();
    let ents: Vec<Entity> = q.iter(world).collect();
    for e in ents {
        world.despawn(e);
    }
}

fn count_with_transform(world: &mut World) -> usize {
    let mut q = world.query_filtered::<Entity, With<Transform>>();
    q.iter(world).count()
}

fn bench_native_vs_jit_commands(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_jit_commands");
    group.sample_size(20);

    // 3a. spawn_batch_1000
    {
        let mut nat_spawn = new_headless_native_app();
        nat_spawn.insert_resource(NativeCmdCtrl { active: true });
        nat_spawn.add_systems(Update, native_spawn_batch_1000_sys);
        nat_spawn.world_mut().run_schedule(Update);
        assert_eq!(count_with_transform(nat_spawn.world_mut()), 1_000);
        despawn_all_with_transform(nat_spawn.world_mut());

        group.bench_function("native_spawn_batch_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    nat_spawn.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    despawn_all_with_transform(nat_spawn.world_mut());
                }
                total
            });
        });

        let mut tr_spawn = setup_transpiled_app(transpiled_benches::cmd_spawn::BenchCmdSpawn1000Plugin);
        assert_eq!(count_with_transform(tr_spawn.world_mut()), 1_000);
        despawn_all_with_transform(tr_spawn.world_mut());

        group.bench_function("transpiled_spawn_batch_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    tr_spawn.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    despawn_all_with_transform(tr_spawn.world_mut());
                }
                total
            });
        });

        let jit_spawn_src = r#"
module bench::cmd_spawn_1000;
extern component Transform;
tag SpawnTag;
component Vel { v: vec3 = vec3(1.0, 0.0, 0.0) }

sys spawn_1000 {
    spawn_batch(0..1000, |i| {
        SpawnTag,
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
        Vel {},
    });
}

schedule Update { spawn_1000 }
"#;
        let mut jit_spawn = setup_jit_app(jit_spawn_src, "cmd_spawn_1000.kratu");
        assert_eq!(count_with_transform(jit_spawn.world_mut()), 1_000);
        despawn_all_with_transform(jit_spawn.world_mut());

        group.bench_function("jit_spawn_batch_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    jit_spawn.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    despawn_all_with_transform(jit_spawn.world_mut());
                }
                total
            });
        });
    }

    // 3b. insert_component_1000 (ZST vs ZST archetype transition per iter)
    {
        let mut nat_ins = new_headless_native_app();
        nat_ins.add_systems(Update, native_insert_1000_sys);
        let batch: Vec<_> = (0..1000)
            .map(|i| (NativeTag, Transform::from_xyz(i as f32, 0.0, 0.0)))
            .collect();
        let nat_entities: Vec<Entity> = nat_ins.world_mut().spawn_batch(batch).collect();
        nat_ins.world_mut().run_schedule(Update);
        for &e in &nat_entities {
            assert!(nat_ins.world().get::<NativeTagged>(e).is_some());
            nat_ins.world_mut().entity_mut(e).remove::<NativeTagged>();
        }

        group.bench_function("native_insert_component_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    nat_ins.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    for &e in &nat_entities {
                        nat_ins.world_mut().entity_mut(e).remove::<NativeTagged>();
                    }
                }
                total
            });
        });

        let mut tr_ins =
            setup_transpiled_app(transpiled_benches::cmd_insert::BenchCmdInsert1000Plugin);
        tr_ins.world_mut().run_schedule(FixedUpdate);
        assert_eq!(count_with_transform(tr_ins.world_mut()), 1_000);

        group.bench_function("transpiled_insert_component_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    tr_ins.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    tr_ins.world_mut().run_schedule(FixedUpdate);
                }
                total
            });
        });

        let jit_ins_src = r#"
module bench::cmd_insert_1000;
extern component Transform;
tag BaseTag, ExtraTag;

sys setup_1000 {
    spawn_batch(0..1000, |i| {
        BaseTag,
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
    });
}

sys insert_1000 {
    query(e: Entity)
        .with<BaseTag>()
        .without<ExtraTag>()
        .for_each(|c| {
            insert(c.e, { ExtraTag });
        });
}

sys remove_1000 {
    query(e: Entity)
        .with<ExtraTag>()
        .for_each(|c| {
            remove<ExtraTag>(c.e);
        });
}

schedule Startup { setup_1000 }
schedule Update { insert_1000 }
schedule FixedUpdate { remove_1000 }
"#;
        let mut jit_ins = setup_jit_app(jit_ins_src, "cmd_insert_1000.kratu");
        jit_ins.world_mut().run_schedule(FixedUpdate);
        assert_eq!(count_with_transform(jit_ins.world_mut()), 1_000);

        group.bench_function("jit_insert_component_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let t0 = Instant::now();
                    jit_ins.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    jit_ins.world_mut().run_schedule(FixedUpdate);
                }
                total
            });
        });
    }

    // 3c. despawn_1000
    {
        let mut nat_desp = new_headless_native_app();
        nat_desp.add_systems(Update, native_despawn_1000_sys);
        group.bench_function("native_despawn_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let batch: Vec<_> = (0..1000)
                        .map(|i| (NativeTag, Transform::from_xyz(i as f32, 0.0, 0.0)))
                        .collect();
                    nat_desp.world_mut().spawn_batch(batch);
                    let t0 = Instant::now();
                    nat_desp.world_mut().run_schedule(Update);
                    total += t0.elapsed();
                    debug_assert_eq!(count_with_transform(nat_desp.world_mut()), 0);
                }
                total
            });
        });

        let mut tr_desp =
            setup_transpiled_app(transpiled_benches::cmd_despawn::BenchCmdDespawnClean1000Plugin);
        tr_desp.world_mut().run_schedule(FixedUpdate);
        assert_eq!(count_with_transform(tr_desp.world_mut()), 0);

        group.bench_function("transpiled_despawn_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    tr_desp.world_mut().run_schedule(Update);
                    let t0 = Instant::now();
                    tr_desp.world_mut().run_schedule(FixedUpdate);
                    total += t0.elapsed();
                    debug_assert_eq!(count_with_transform(tr_desp.world_mut()), 0);
                }
                total
            });
        });

        let jit_desp_clean_src = r#"
module bench::cmd_despawn_clean_1000;
extern component Transform;
tag TempTag;

sys seed_1000 {
    spawn_batch(0..1000, |i| {
        TempTag,
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
    });
}

sys despawn_1000 {
    query(e: Entity)
        .with<TempTag>()
        .for_each(|c| {
            despawn(c.e);
        });
}

schedule Update { seed_1000 }
schedule FixedUpdate { despawn_1000 }
"#;
        let mut jit_desp = setup_jit_app(jit_desp_clean_src, "cmd_despawn_1000.kratu");
        jit_desp.world_mut().run_schedule(FixedUpdate);
        assert_eq!(count_with_transform(jit_desp.world_mut()), 0);

        group.bench_function("jit_despawn_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    jit_desp.world_mut().run_schedule(Update);
                    let t0 = Instant::now();
                    jit_desp.world_mut().run_schedule(FixedUpdate);
                    total += t0.elapsed();
                    debug_assert_eq!(count_with_transform(jit_desp.world_mut()), 0);
                }
                total
            });
        });
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// 5. Group 4: States (DespawnOnExit 1,000) & FSM Transitions (1,000)
// ---------------------------------------------------------------------------

fn native_spawn_scoped_1000(mut commands: Commands) {
    let batch: Vec<_> = (0..1000)
        .map(|i| {
            (
                NativeTag,
                DespawnOnExit(NativePhase::Active),
                Transform::from_xyz(i as f32, 0.0, 0.0),
            )
        })
        .collect();
    commands.spawn_batch(batch);
}

fn native_exit_state_sys(
    ctrl: Res<NativeStateCtrl>,
    state: Res<State<NativePhase>>,
    mut next: ResMut<NextState<NativePhase>>,
) {
    if ctrl.exit_now && *state.get() == NativePhase::Active {
        next.set(NativePhase::Idle);
    }
}

fn native_fsm_tick_sys(mut q: Query<(&mut NativeAi, &Transform)>) {
    for (mut ai, tf) in &mut q {
        *ai = match *ai {
            NativeAi::Idle if tf.translation.x < 10.0 => NativeAi::Chase,
            NativeAi::Chase if tf.translation.x < 5.0 => NativeAi::Attack,
            NativeAi::Attack if tf.translation.x >= 0.0 => NativeAi::Idle,
            other => other,
        };
    }
}

fn bench_native_vs_jit_states_and_fsm(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_jit_states_and_fsm");
    group.sample_size(20);

    // 4a. State transition + DespawnOnExit(1000)
    {
        let mut nat_st = new_headless_native_app();
        nat_st.init_state::<NativePhase>();
        nat_st.insert_resource(NativeStateCtrl { exit_now: true });
        nat_st.add_systems(OnEnter(NativePhase::Active), native_spawn_scoped_1000);
        nat_st.add_systems(Update, native_exit_state_sys);
        nat_st.update();

        let prepare_native_active = |app: &mut App| {
            app.world_mut()
                .resource_mut::<NextState<NativePhase>>()
                .set(NativePhase::Active);
            app.world_mut().run_schedule(StateTransition);
            debug_assert_eq!(count_with_transform(app.world_mut()), 1_000);
        };

        prepare_native_active(&mut nat_st);
        nat_st.world_mut().run_schedule(Update);
        nat_st.world_mut().run_schedule(StateTransition);
        assert_eq!(count_with_transform(nat_st.world_mut()), 0);

        group.bench_function("native_state_despawn_on_exit_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    prepare_native_active(&mut nat_st);
                    let t0 = Instant::now();
                    nat_st.world_mut().run_schedule(Update);
                    nat_st.world_mut().run_schedule(StateTransition);
                    total += t0.elapsed();
                    debug_assert_eq!(count_with_transform(nat_st.world_mut()), 0);
                }
                total
            });
        });

        let mut tr_st =
            setup_transpiled_app(transpiled_benches::state_despawn::BenchStateDespawn1000Plugin);
        tr_st.world_mut().run_schedule(Update);
        tr_st.world_mut().run_schedule(StateTransition);
        tr_st.world_mut().run_schedule(Update);
        tr_st.world_mut().run_schedule(StateTransition);
        assert_eq!(count_with_transform(tr_st.world_mut()), 0);

        group.bench_function("transpiled_state_despawn_on_exit_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    tr_st
                        .world_mut()
                        .resource_mut::<NextState<transpiled_benches::state_despawn::Phase>>()
                        .set_if_different(transpiled_benches::state_despawn::Phase::Active);
                    tr_st.world_mut().run_schedule(StateTransition);
                    debug_assert_eq!(count_with_transform(tr_st.world_mut()), 1_000);

                    let t0 = Instant::now();
                    tr_st.world_mut().run_schedule(Update);
                    tr_st.world_mut().run_schedule(StateTransition);
                    total += t0.elapsed();
                    debug_assert_eq!(count_with_transform(tr_st.world_mut()), 0);
                }
                total
            });
        });

        let jit_state_src = r#"
module bench::state_despawn_1000;
extern component Transform, DespawnOnExit;

state Phase { @default Idle, Active }
tag ScopedTag;
resource PhaseCtrl { want_active: bool = true }

sys spawn_scoped {
    spawn_batch(0..1000, |i| {
        ScopedTag,
        DespawnOnExit(Phase::Active),
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
    });
}

sys enter_active(ctrl: &mut PhaseCtrl) {
    if ctrl.want_active {
        ctrl.want_active = false;
        set_state(Phase::Active);
    }
}

sys exit_active {
    set_state(Phase::Idle);
}

schedule OnEnter(Phase::Active) { spawn_scoped }
schedule Update when in_state(Phase::Idle) { enter_active }
schedule Update when in_state(Phase::Active) { exit_active }
"#;
        let mut jit_st = setup_jit_app(jit_state_src, "state_despawn_1000.kratu");
        jit_st.world_mut().run_schedule(Update);
        jit_st.world_mut().run_schedule(StateTransition);
        assert_eq!(count_with_transform(jit_st.world_mut()), 1_000);
        let st_handle = jit_st
            .world_mut()
            .query::<&kalpa_runtime::KalpaDespawnOnExit>()
            .iter(jit_st.world())
            .next()
            .expect("KalpaDespawnOnExit")
            .state;
        jit_st.world_mut().run_schedule(Update);
        jit_st.world_mut().run_schedule(StateTransition);
        assert_eq!(count_with_transform(jit_st.world_mut()), 0);

        group.bench_function("jit_state_despawn_on_exit_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    jit_st
                        .world_mut()
                        .resource_mut::<kalpa_runtime::DynamicStates>()
                        .set_next_state(st_handle, 1, false);
                    jit_st.world_mut().run_schedule(StateTransition);
                    debug_assert_eq!(count_with_transform(jit_st.world_mut()), 1_000);

                    let t0 = Instant::now();
                    jit_st.world_mut().run_schedule(Update);
                    jit_st.world_mut().run_schedule(StateTransition);
                    total += t0.elapsed();
                    debug_assert_eq!(count_with_transform(jit_st.world_mut()), 0);
                }
                total
            });
        });
    }

    // 4b. FSM transitions across 1,000 entities every tick (verified Idle -> Chase -> Attack -> Idle)
    {
        let mut nat_fsm = new_headless_native_app();
        nat_fsm.add_systems(FixedUpdate, native_fsm_tick_sys);
        let batch: Vec<_> = (0..1000)
            .map(|_| (NativeAi::Idle, Transform::from_xyz(1.0, 0.0, 0.0)))
            .collect();
        nat_fsm.world_mut().spawn_batch(batch);
        nat_fsm.world_mut().run_schedule(FixedUpdate);
        assert_eq!(
            nat_fsm
                .world_mut()
                .query::<&NativeAi>()
                .iter(nat_fsm.world())
                .filter(|s| **s == NativeAi::Chase)
                .count(),
            1_000
        );

        group.bench_function("native_fsm_transition_1000", |b| {
            b.iter(|| {
                black_box(&mut nat_fsm)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });

        let mut tr_fsm =
            setup_transpiled_app(transpiled_benches::fsm_1000::BenchFsm1000Plugin);
        tr_fsm.world_mut().run_schedule(FixedUpdate);
        assert_eq!(
            tr_fsm
                .world_mut()
                .query::<&transpiled_benches::fsm_1000::AiState>()
                .iter(tr_fsm.world())
                .filter(|s| **s == transpiled_benches::fsm_1000::AiState::Chase)
                .count(),
            1_000
        );

        group.bench_function("transpiled_fsm_transition_1000", |b| {
            b.iter(|| {
                black_box(&mut tr_fsm)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });

        let jit_fsm_src = r#"
module bench::fsm_1000;
extern component Transform;

fsm AiState for entity require(Transform)
    query(tf: &Transform)
{
    @default Idle,
    Chase,
    Attack,

    transition Idle -> Chase
        when |c| c.tf.translation.x < 10.0;

    transition Chase -> Attack
        when |c| c.tf.translation.x < 5.0;

    transition Attack -> Idle
        when |c| c.tf.translation.x >= 0.0;
}

sys spawn_agents {
    spawn_batch(0..1000, |_i| {
        AiState::Idle,
        Transform { translation: vec3(1.0, 0.0, 0.0) },
    });
}

sys verify_fsm {
    let chase_cnt = query(s: &AiState).reduce(0, |acc, c| acc + match c.s {
        AiState::Chase => 1,
        _ => 0,
    });
    assert!(chase_cnt == 1000, "expected 1000 Chase after tick");
}

schedule Startup { spawn_agents }
schedule FixedUpdate { AiState }
schedule Update { verify_fsm }
"#;
        let mut jit_fsm = setup_jit_app(jit_fsm_src, "fsm_1000.kratu");
        // `setup_jit_app` already ran 1 FixedUpdate? Wait: `TimeUpdateStrategy::FixedTimesteps(1)` runs FixedUpdate once in `app.update()`!
        // Reset or verify 3-step cycle via `run_schedule(FixedUpdate)` and check Chase count after 3 ticks:
        jit_fsm.world_mut().run_schedule(FixedUpdate);
        jit_fsm.world_mut().run_schedule(FixedUpdate);
        jit_fsm.world_mut().run_schedule(FixedUpdate);
        jit_fsm.world_mut().run_schedule(Update);

        group.bench_function("jit_fsm_transition_1000", |b| {
            b.iter(|| {
                black_box(&mut jit_fsm)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });
    }

    group.finish();
}

// ---------------------------------------------------------------------------
// 6. Group 5: Messages (1,000) & EntityEvent Observers (256)
// ---------------------------------------------------------------------------

fn native_emit_msgs_sys(mut writer: MessageWriter<NativeScoreMsg>, q: Query<&NativeTag>) {
    for _ in &q {
        writer.write(NativeScoreMsg { points: 1 });
    }
}

fn native_read_msgs_sys(
    mut score: ResMut<NativeScoreTotal>,
    mut reader: MessageReader<NativeScoreMsg>,
) {
    let mut sum = 0i32;
    for m in reader.read() {
        sum += m.points;
    }
    score.last_batch = sum;
    score.total = score.total.wrapping_add(sum);
}

fn native_trigger_hits_sys(mut commands: Commands, q: Query<Entity, With<NativeHp>>) {
    for e in &q {
        commands.trigger(NativeHit {
            entity: e,
            dmg: 1.0,
        });
    }
}

fn native_on_hit(ev: On<NativeHit>, mut q: Query<&mut NativeHp>) {
    if let Ok(mut hp) = q.get_mut(ev.entity) {
        hp.cur -= ev.dmg;
    }
}

fn bench_native_vs_jit_messages_and_observers(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_vs_jit_messages_and_observers");
    group.sample_size(25);

    // 5a. Message send + reduce over 1,000 items per tick via `run_schedule(FixedUpdate)` (`i32` total)
    {
        let mut nat_msg = new_headless_native_app();
        nat_msg.add_message::<NativeScoreMsg>();
        nat_msg.init_resource::<NativeScoreTotal>();
        nat_msg.add_systems(
            FixedUpdate,
            (native_emit_msgs_sys, native_read_msgs_sys).chain(),
        );
        let batch: Vec<_> = (0..1000).map(|_| NativeTag).collect();
        nat_msg.world_mut().spawn_batch(batch);
        nat_msg.update();
        nat_msg.world_mut().run_schedule(FixedUpdate);
        assert_eq!(
            nat_msg.world().resource::<NativeScoreTotal>().last_batch,
            1000
        );

        group.bench_function("native_message_send_read_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    let t0 = Instant::now();
                    black_box(&mut nat_msg)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                    total += t0.elapsed();
                    if (i + 1) % 32 == 0 {
                        nat_msg
                            .world_mut()
                            .resource_mut::<Messages<NativeScoreMsg>>()
                            .update();
                    }
                }
                total
            });
        });

        let mut tr_msg =
            setup_transpiled_app(transpiled_benches::messages_1000::BenchMessages1000Plugin);
        let tr_before = tr_msg
            .world()
            .resource::<transpiled_benches::messages_1000::ScoreTotal>()
            .total;
        tr_msg.world_mut().run_schedule(FixedUpdate);
        let tr_after = tr_msg
            .world()
            .resource::<transpiled_benches::messages_1000::ScoreTotal>()
            .total;
        assert_eq!(tr_after - tr_before, 1000);

        group.bench_function("transpiled_message_send_read_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    let t0 = Instant::now();
                    black_box(&mut tr_msg)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                    total += t0.elapsed();
                    if (i + 1) % 32 == 0 {
                        tr_msg
                            .world_mut()
                            .resource_mut::<Messages<transpiled_benches::messages_1000::ScoreMsg>>()
                            .update();
                    }
                }
                total
            });
        });

        let jit_msg_src = r#"
module bench::messages_1000;
extern component Transform, EntityName;

tag MsgSource;
message ScoreMsg { points: i32 }
resource ScoreTotal { total: i32 = 0 }

sys setup_sources {
    spawn {
        EntityName("msg_probe"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
    spawn_batch(0..1000, |_i| {
        MsgSource,
    });
}

sys emit_scores {
    query(e: Entity)
        .with<MsgSource>()
        .for_each(|_c| {
            send(ScoreMsg { points: 1 });
        });
}

sys read_scores(res: &mut ScoreTotal) {
    let delta = messages<ScoreMsg>().reduce(0, |acc, m| acc + m.points);
    res.total += delta;
}

sys publish_probe(res: &ScoreTotal) {
    query(tf: &mut Transform).named("msg_probe").update(|c| {
        c.tf.translation.x = res.total as f32;
    });
}

schedule Startup { setup_sources }
schedule FixedUpdate {
    chain MsgTick {
        emit_scores,
        read_scores,
    }
}
schedule Update { publish_probe }
"#;
        let mut jit_msg = setup_jit_app(jit_msg_src, "messages_1000.kratu");
        jit_msg.world_mut().run_schedule(Update);
        let jit_before = read_probe_translation_x(&mut jit_msg, "msg_probe") as i32;
        jit_msg.world_mut().run_schedule(FixedUpdate);
        jit_msg.world_mut().run_schedule(Update);
        let jit_after = read_probe_translation_x(&mut jit_msg, "msg_probe") as i32;
        assert_eq!(jit_after - jit_before, 1000);

        group.bench_function("jit_message_send_read_1000", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for i in 0..iters {
                    let t0 = Instant::now();
                    black_box(&mut jit_msg)
                        .world_mut()
                        .run_schedule(FixedUpdate);
                    total += t0.elapsed();
                    if (i + 1) % 32 == 0 {
                        jit_msg.world_mut().run_schedule(Last);
                    }
                }
                total
            });
        });
    }

    // 5b. EntityEvent trigger + Observer across 256 targets per tick
    {
        let mut nat_obs = new_headless_native_app();
        nat_obs.add_observer(native_on_hit);
        nat_obs.add_systems(FixedUpdate, native_trigger_hits_sys);
        let batch: Vec<_> = (0..256).map(|_| NativeHp { cur: 10_000.0 }).collect();
        nat_obs.world_mut().spawn_batch(batch);
        nat_obs.world_mut().run_schedule(FixedUpdate);
        let first_hp = nat_obs
            .world_mut()
            .query::<&NativeHp>()
            .iter(nat_obs.world())
            .next()
            .expect("hp")
            .cur;
        assert!((first_hp - 9_999.0).abs() < 1e-4);

        group.bench_function("native_entity_event_trigger_256", |b| {
            b.iter(|| {
                black_box(&mut nat_obs)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });

        let mut tr_obs =
            setup_transpiled_app(transpiled_benches::entity_event_256::BenchEntityEvent256Plugin);
        let tr_hp_before = tr_obs
            .world_mut()
            .query::<&transpiled_benches::entity_event_256::TargetHp>()
            .iter(tr_obs.world())
            .next()
            .expect("tr hp")
            .cur;
        tr_obs.world_mut().run_schedule(FixedUpdate);
        let tr_hp_after = tr_obs
            .world_mut()
            .query::<&transpiled_benches::entity_event_256::TargetHp>()
            .iter(tr_obs.world())
            .next()
            .expect("tr hp after")
            .cur;
        assert!(
            ((tr_hp_before - tr_hp_after) - 1.0).abs() < 1e-4,
            "tr_hp_before={tr_hp_before} tr_hp_after={tr_hp_after}"
        );

        group.bench_function("transpiled_entity_event_trigger_256", |b| {
            b.iter(|| {
                black_box(&mut tr_obs)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });

        let jit_obs_src = r#"
module bench::entity_event_256;
extern component Transform, EntityName;

component TargetHp { cur: f32 = 10000.0 }
entity event Hit { dmg: f32 }

sys spawn_targets {
    spawn {
        EntityName("obs_probe"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
    spawn_batch(0..256, |_i| {
        TargetHp { cur: 10000.0 },
    });
}

sys fire_hits {
    query(e: Entity).with<TargetHp>().for_each(|c| {
        trigger(c.e, Hit { dmg: 1.0 });
    });
}

on Hit(ev, target: Entity) {
    query(hp: &mut TargetHp)
        .entity(target)
        .update(|c| {
            c.hp.cur -= ev.dmg;
        });
}

sys publish_probe {
    let sum_hp = query(hp: &TargetHp).reduce(0.0, |acc, c| acc + c.hp.cur);
    query(tf: &mut Transform).named("obs_probe").update(|c| {
        c.tf.translation.x = sum_hp;
    });
}

schedule Startup { spawn_targets }
schedule FixedUpdate { fire_hits }
schedule Update { publish_probe }
"#;
        let mut jit_obs = setup_jit_app(jit_obs_src, "entity_event_256.kratu");
        jit_obs.world_mut().run_schedule(Update);
        let before_sum = read_probe_translation_x(&mut jit_obs, "obs_probe");
        jit_obs.world_mut().run_schedule(FixedUpdate);
        jit_obs.world_mut().run_schedule(Update);
        let after_sum = read_probe_translation_x(&mut jit_obs, "obs_probe");
        assert!(
            ((before_sum - after_sum) - 256.0).abs() < 1e-2,
            "expected 256 HP drop per tick, got {} -> {}",
            before_sum,
            after_sum
        );

        group.bench_function("jit_entity_event_trigger_256", |b| {
            b.iter(|| {
                black_box(&mut jit_obs)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_native_vs_jit_query_update,
    bench_native_vs_jit_reduce_and_count,
    bench_native_vs_jit_kernels_100k,
    bench_native_vs_jit_commands,
    bench_native_vs_jit_states_and_fsm,
    bench_native_vs_jit_messages_and_observers
);
criterion_main!(benches);
