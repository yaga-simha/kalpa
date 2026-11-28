#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Head-to-head Criterion benchmarks comparing **Native Bevy `0.20.1` Rust** against
//! **Kalpa + Kratu Cranelift JIT** (`--features kratu-jit`) across all core runtime axes:
//! 1. `@par` & serial ECS query updates (including trig orbit & 10% sparse filter)
//! 2. ECS `reduce` aggregations and filtered `count`
//! 3. Structural commands (`spawn_batch`, `insert`, `despawn`) via 16 B `CmdBuf` vs. `Commands`
//! 4. `States` (`DespawnOnExit`) and `fsm` entity state-machine transitions
//! 5. `MessageWriter`/`MessageReader` vs. `messages<M>()` and `EntityEvent` observers

use std::hint::black_box;
use std::time::{Duration, Instant};

use bevy::MinimalPlugins;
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
struct NativeHp {
    cur: f32,
}

#[derive(Resource, Default)]
struct NativeAccum {
    sum: f32,
    count: u32,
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
    total: i64,
    last_batch: i64,
}

#[derive(EntityEvent, Copy, Clone, Debug)]
struct NativeHit {
    #[event_target]
    entity: Entity,
    dmg: f32,
}

// ---------------------------------------------------------------------------
// 2. Group 1: Query Updates (@par, serial, trig_orbit, 10% sparse filter)
// ---------------------------------------------------------------------------

fn jit_vec_integrate_script(count: usize, parallel: bool) -> String {
    let par_attr = if parallel { "@par\n" } else { "" };
    format!(
        r#"
module bench::vec_integrate;
extern resource FrameTime;
extern component Transform;

tag BenchTag;
component Vel {{ v: vec3 = vec3(0.5, -0.25, 0.75) }}

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        BenchTag,
        Vel {{ v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
    }});
}}

{par_attr}sys integrate(time: &FrameTime) {{
    let dt = time.fixed_dt;
    query(tf: &mut Transform, vel: &Vel)
        .with<BenchTag>()
        .update(|c| {{
            c.tf.translation += c.tf.rotation * (c.vel.v * dt);
        }});
}}

schedule Startup {{ spawn_entities }}
schedule FixedUpdate {{ integrate }}
"#
    )
}

fn jit_trig_orbit_script(count: usize) -> String {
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

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        OrbitTag,
        OrbitMotion {{ euler: vec3((i as f32) * 0.001, 0.0, 0.0) }},
        Transform {{ translation: vec3(0.0, 1.35, 0.0) }},
        SurfaceParams {{ base_color: COLOR_CYAN, roughness: 0.25 }},
    }});
}}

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

schedule Startup {{ spawn_entities }}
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
                    black_box(&mut nat_trig)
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
// 3. Group 2: Reductions & Filtered Counts
// ---------------------------------------------------------------------------

fn jit_reduce_script(count: usize) -> String {
    format!(
        r#"
module bench::reduce_sum;

tag BenchTag;
component Vel {{ v: vec3 = vec3(1.0, 0.5, 0.25) }}
resource Accum {{ sum: f32 = 0.0 }}

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        BenchTag,
        Vel {{ v: vec3(1.0 + (i as f32) * 0.001, 0.5, 0.25) }},
    }});
}}

sys compute_sum(acc: &mut Accum) {{
    let total = query(vel: &Vel)
        .with<BenchTag>()
        .reduce(0.0, |s, c| s + c.vel.v.x + c.vel.v.y);
    acc.sum = total;
}}

schedule Startup {{ spawn_entities }}
schedule FixedUpdate {{ compute_sum }}
"#
    )
}

fn jit_count_filtered_script(count: usize) -> String {
    format!(
        r#"
module bench::count_filtered;

tag CountTag;
component MotionFlag {{ active: bool = false }}
resource CountAccum {{ total: u32 = 0 }}

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        CountTag,
        MotionFlag {{ active: (i % 4) == 0 }},
    }});
}}

sys compute_count(acc: &mut CountAccum) {{
    let n = query(m: &MotionFlag)
        .with<CountTag>()
        .filter(|c| c.m.active)
        .count();
    acc.total = n as u32;
}}

schedule Startup {{ spawn_entities }}
schedule FixedUpdate {{ compute_count }}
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
        assert!(nat_red.world().resource::<NativeAccum>().sum > 0.0);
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

        let red_src = jit_reduce_script(count);
        let mut jit_red = setup_jit_app(&red_src, "reduce_sum.kratu");
        group.bench_with_input(BenchmarkId::new("jit_reduce_sum", count), &count, |b, _| {
            b.iter(|| {
                black_box(&mut jit_red)
                    .world_mut()
                    .run_schedule(FixedUpdate);
            });
        });
    }

    // Filtered count (10k, 25% active)
    {
        let count = 10_000usize;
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
        assert_eq!(nat_cnt.world().resource::<NativeAccum>().count, 2_500);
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

        let cnt_src = jit_count_filtered_script(count);
        let mut jit_cnt = setup_jit_app(&cnt_src, "count_filtered.kratu");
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
// 4. Group 3: Structural Commands (spawn_batch, insert, despawn @ 1,000)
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

    // 3b. insert_component_1000 (genuine archetype transition per iter)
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

        let jit_ins_src = r#"
module bench::cmd_insert_1000;
extern component Transform;
tag BaseTag;
component ExtraTag { v: f32 = 2.0 }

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
            insert(c.e, { ExtraTag { v: 2.0 } });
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

        let jit_desp_src = r#"
module bench::cmd_despawn_1000;
extern component Transform;
tag TempTag;
resource SpawnCtrl { armed: bool = true }

sys seed_batch(ctrl: &mut SpawnCtrl) {
    if ctrl.armed {
        ctrl.armed = false;
        spawn_batch(0..1000, |i| {
            TempTag,
            Transform { translation: vec3(i as f32, 0.0, 0.0) },
        });
    }
}

sys despawn_batch(ctrl: &mut SpawnCtrl) {
    let n = query(e: Entity)
        .with<TempTag>()
        .for_each(|c| {
            despawn(c.e);
        });
    if n > 0 {
        ctrl.armed = true;
    }
}

schedule Update {
    seed_batch,
    despawn_batch,
}
"#;
        // Separate FixedUpdate (despawn) from Update (seed outside timer) for clean despawn timing:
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
        let _ = jit_desp_src;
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
        // Run Update (enter_active sets Active) + StateTransition (spawns 1,000 entities on OnEnter(Active)).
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
        // Exit Active via Update (exit_active) + StateTransition -> DespawnOnExit despawns all 1,000.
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

    // 4b. FSM transitions across 1,000 entities every tick
    {
        let mut nat_fsm = new_headless_native_app();
        nat_fsm.add_systems(FixedUpdate, native_fsm_tick_sys);
        let batch: Vec<_> = (0..1000)
            .map(|_| (NativeAi::Idle, Transform::from_xyz(1.0, 0.0, 0.0)))
            .collect();
        nat_fsm.world_mut().spawn_batch(batch);
        nat_fsm.world_mut().run_schedule(FixedUpdate);

        group.bench_function("native_fsm_transition_1000", |b| {
            b.iter(|| {
                black_box(&mut nat_fsm)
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

schedule Startup { spawn_agents }
schedule FixedUpdate { AiState }
"#;
        let mut jit_fsm = setup_jit_app(jit_fsm_src, "fsm_1000.kratu");
        jit_fsm.world_mut().run_schedule(FixedUpdate);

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
    let mut sum = 0i64;
    for m in reader.read() {
        sum += i64::from(m.points);
    }
    score.last_batch = sum;
    score.total += sum;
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

    // 5a. Message send + reduce over 1,000 items per tick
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
        nat_msg.update();
        assert_eq!(
            nat_msg.world().resource::<NativeScoreTotal>().last_batch,
            1000
        );

        group.bench_function("native_message_send_read_1000", |b| {
            b.iter(|| {
                black_box(&mut nat_msg).update();
            });
        });

        let jit_msg_src = r#"
module bench::messages_1000;

tag MsgSource;
message ScoreMsg { points: i32 }
resource ScoreTotal { total: i32 = 0 }

sys setup_sources {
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

schedule Startup { setup_sources }
schedule FixedUpdate {
    chain MsgTick {
        emit_scores,
        read_scores,
    }
}
"#;
        let mut jit_msg = setup_jit_app(jit_msg_src, "messages_1000.kratu");
        jit_msg.update();

        group.bench_function("jit_message_send_read_1000", |b| {
            b.iter(|| {
                black_box(&mut jit_msg).update();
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

        let jit_obs_src = r#"
module bench::entity_event_256;

component TargetHp { cur: f32 = 10000.0 }
entity event Hit { dmg: f32 }

sys spawn_targets {
    spawn_batch(0..256, |_i| {
        TargetHp { cur: 10000.0 },
    });
}

sys fire_hits {
    query(hp: &TargetHp, e: Entity).for_each(|c| {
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

schedule Startup { spawn_targets }
schedule FixedUpdate { fire_hits }
"#;
        let mut jit_obs = setup_jit_app(jit_obs_src, "entity_event_256.kratu");
        jit_obs.world_mut().run_schedule(FixedUpdate);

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
    bench_native_vs_jit_commands,
    bench_native_vs_jit_states_and_fsm,
    bench_native_vs_jit_messages_and_observers
);
criterion_main!(benches);
