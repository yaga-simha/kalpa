#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion benchmarks for the remaining Kalpa runtime KPIs (requiring `--features kratu-jit`):
//! - KPI (a): `ChunkView` (`FOR_EACH_PAR`) JIT vs. native Bevy `par_iter_mut` (10k & 100k entities)
//! - KPI (b): 16 B `CmdBuf` `SpawnBatch` / `Insert` encode + replay
//! - KPI (d): End-to-end Kratu compile + Bevy `World` load latency (`< 15 ms` target)

use std::hint::black_box;
use std::time::{Duration, Instant};

use bevy::MinimalPlugins;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::{Fixed, TimeUpdateStrategy};
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_abi::{
    CmdBatchComp, CmdComp, CmdWriter, ENTITY_REF_ROOT, EntityBits, EntityTarget, HandleId, KalpaCmd,
};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, FrameTime, KalpaPlugin, KalpaWorldExt, SurfaceParams,
    build_host_schema, host_api_syms,
};

const CUBE_SCRIPT: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");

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
struct NativeTag;

#[derive(Component, Copy, Clone)]
struct BenchMark;

#[repr(align(16))]
struct AlignedCmdSlab<const N: usize>([u8; N]);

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

fn jit_vec_integrate_script(count: usize) -> String {
    format!(
        r#"
module bench::vec_integrate;
extern resource FrameTime;
extern component Transform;

tag BenchTarget;
component Vel {{ v: vec3 = vec3(0.5, -0.25, 0.75) }}

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        BenchTarget,
        Vel {{ v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
    }});
}}

@par
sys integrate(time: &FrameTime) {{
    let dt = time.fixed_dt;
    query(tf: &mut Transform, vel: &Vel)
        .with<BenchTarget>()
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

tag OrbitTarget;
component OrbitMotion {{
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}}

sys spawn_entities {{
    spawn_batch(0..{count}, |i| {{
        OrbitTarget,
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
        .with<OrbitTarget>()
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

fn native_vec_integrate_sys(
    time: Res<FrameTime>,
    mut q: Query<(&mut Transform, &NativeVel), With<NativeTag>>,
) {
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|(mut tf, vel)| {
        let delta = tf.rotation * (vel.v * dt);
        tf.translation += delta;
    });
}

fn native_trig_orbit_sys(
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

fn setup_native_vec_app(count: usize) -> App {
    let mut app = new_headless_native_app();
    app.add_systems(FixedUpdate, native_vec_integrate_sys);
    let batch: Vec<(NativeTag, NativeVel, Transform)> = (0..count)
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
    app.update();
    app
}

fn setup_native_trig_app(count: usize) -> App {
    let mut app = new_headless_native_app();
    app.add_systems(FixedUpdate, native_trig_orbit_sys);
    let batch: Vec<(NativeTag, NativeMotion, Transform, SurfaceParams)> = (0..count)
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
    app.update();
    app
}

fn setup_jit_app(src: &str, name: &str) -> App {
    let mut app = new_headless_kalpa_app();
    app.world_mut()
        .reload_kratu_source(src, name, DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload_kratu_source");
    app.update();
    app
}

fn bench_chunk_view_vs_native(c: &mut Criterion) {
    let mut group = c.benchmark_group("chunk_view_jit_vs_native");
    group.sample_size(20);

    for &count in &[10_000usize, 100_000usize] {
        let vec_src = jit_vec_integrate_script(count);
        let mut jit_vec = setup_jit_app(&vec_src, "vec_integrate.kratu");
        group.bench_with_input(BenchmarkId::new("vec_jit_par", count), &count, |b, _| {
            b.iter(|| {
                jit_vec.world_mut().run_schedule(FixedUpdate);
            });
        });

        let mut nat_vec = setup_native_vec_app(count);
        group.bench_with_input(BenchmarkId::new("vec_native_par", count), &count, |b, _| {
            b.iter(|| {
                nat_vec.world_mut().run_schedule(FixedUpdate);
            });
        });

        let trig_src = jit_trig_orbit_script(count);
        let mut jit_trig = setup_jit_app(&trig_src, "trig_orbit.kratu");
        group.bench_with_input(BenchmarkId::new("trig_jit_par", count), &count, |b, _| {
            b.iter(|| {
                jit_trig.world_mut().run_schedule(FixedUpdate);
            });
        });

        let mut nat_trig = setup_native_trig_app(count);
        group.bench_with_input(
            BenchmarkId::new("trig_native_par", count),
            &count,
            |b, _| {
                b.iter(|| {
                    nat_trig.world_mut().run_schedule(FixedUpdate);
                });
            },
        );
    }

    group.finish();
}

fn bench_cmd_buf_spawn_batch_and_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("cmd_buf_16b_spawn_batch_and_insert");
    group.sample_size(30);

    // 1. Raw 16 B CmdWriter encoding throughput (SpawnBatch 1000 x 48 B + 1000 x Insert).
    let tf_bytes = vec![0u8; 48 * 1000];
    let mut slab = AlignedCmdSlab([0u8; 128 * 1024]);
    group.bench_function("cmd_writer_encode_spawn_batch_1000", |b| {
        b.iter(|| {
            let mut w = CmdWriter::new(&mut slab.0).expect("CmdWriter");
            w.write(KalpaCmd::SpawnBatch {
                count: 1000,
                comps: &[CmdBatchComp {
                    comp: HandleId(1),
                    stride: 48,
                    align: 16,
                    bytes: &tf_bytes,
                }],
            })
            .expect("SpawnBatch write");
            black_box(w.cursor());
        });
    });

    let comp_48b = [0u8; 48];
    group.bench_function("cmd_writer_encode_insert_1000", |b| {
        b.iter(|| {
            let mut w = CmdWriter::new(&mut slab.0).expect("CmdWriter");
            for i in 1..=1000u64 {
                w.write(KalpaCmd::Insert {
                    target: EntityTarget::Existing(EntityBits(i)),
                    comps: &[CmdComp {
                        comp: HandleId(1),
                        align: 16,
                        bytes: &comp_48b,
                    }],
                })
                .expect("Insert write");
            }
            black_box(w.cursor());
        });
    });

    // 2. End-to-end JIT CmdBuf SpawnBatch(0..1000) encode + apply_deferred Bevy replay.
    let spawn_batch_src = r#"
module bench::cmd_spawn_batch;
extern component Transform;
component Payload { a: vec4 = vec4(1.0, 2.0, 3.0, 4.0), b: vec4 = vec4(0.0, 0.0, 0.0, 1.0) }

sys spawn_1000 {
    spawn_batch(0..1000, |i| {
        Transform { translation: vec3((i as f32), 0.0, 0.0) },
        Payload {},
    });
}

schedule Update { spawn_1000 }
"#;
    let mut spawn_app = new_headless_kalpa_app();
    spawn_app
        .world_mut()
        .reload_kratu_source(
            spawn_batch_src,
            "cmd_spawn_batch.kratu",
            DEFAULT_MOD_HEAP_LIMIT,
        )
        .expect("load spawn_batch");

    group.bench_function("jit_replay_spawn_batch_1000", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let t0 = Instant::now();
                spawn_app.world_mut().run_schedule(Update);
                total += t0.elapsed();

                // Clean up spawned Transform entities outside the timed region.
                let world = spawn_app.world_mut();
                let mut q = world.query_filtered::<Entity, With<Transform>>();
                let ents: Vec<Entity> = q.iter(world).collect();
                for e in ents {
                    world.despawn(e);
                }
            }
            total
        });
    });

    // 3. End-to-end JIT CmdBuf Insert across 1000 existing entities.
    let insert_src = r#"
module bench::cmd_insert;
extern component Transform;
component TagVal { v: f32 = 1.0 }

sys setup_1000 {
    spawn_batch(0..1000, |i| {
        Transform { translation: vec3((i as f32), 0.0, 0.0) },
    });
}

sys insert_1000 {
    query(e: Entity)
        .with<Transform>()
        .for_each(|c| {
            insert(c.e, { TagVal { v: 2.0 } });
        });
}

schedule Startup { setup_1000 }
schedule Update { insert_1000 }
"#;
    let mut insert_app = new_headless_kalpa_app();
    insert_app
        .world_mut()
        .reload_kratu_source(insert_src, "cmd_insert.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load cmd_insert");
    insert_app.update();

    group.bench_function("jit_replay_insert_1000", |b| {
        b.iter(|| {
            insert_app.world_mut().run_schedule(Update);
        });
    });

    // Keep unused marker type cleanly referenced if needed.
    let _ = (ENTITY_REF_ROOT, BenchMark);
    group.finish();
}

fn bench_e2e_compile_and_load(c: &mut Criterion) {
    let mut group = c.benchmark_group("kratu_e2e_compile_and_load");
    group.sample_size(20);
    let syms = host_api_syms();

    for &(name, src) in &[("cube", CUBE_SCRIPT), ("arena", ARENA_SCRIPT)] {
        group.bench_function(format!("{name}_fresh_compile_and_load"), |b| {
            b.iter_batched(
                new_headless_kalpa_app,
                |mut app| {
                    let schema = build_host_schema(app.world());
                    let parsed = kratu::parse(black_box(src));
                    let (mir, _) =
                        kratu::sema::analyze_with_warnings(&parsed, &schema).expect("analyze");
                    let compiled = kratu::compile_jit(&mir, &syms).expect("compile_jit");
                    let id = app
                        .world_mut()
                        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
                        .expect("load_compiled_kratu");
                    black_box(id);
                },
                BatchSize::SmallInput,
            );
        });

        let mut swap_app = new_headless_kalpa_app();
        swap_app
            .world_mut()
            .reload_kratu_source(src, name, DEFAULT_MOD_HEAP_LIMIT)
            .expect("initial load");
        let schema = build_host_schema(swap_app.world());
        group.bench_function(format!("{name}_hot_swap_compile_and_load"), |b| {
            b.iter(|| {
                let parsed = kratu::parse(black_box(src));
                let (mir, _) =
                    kratu::sema::analyze_with_warnings(&parsed, &schema).expect("analyze");
                let compiled = kratu::compile_jit(&mir, &syms).expect("compile_jit");
                let id = swap_app
                    .world_mut()
                    .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
                    .expect("hot-swap");
                black_box(id);
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_chunk_view_vs_native,
    bench_cmd_buf_spawn_batch_and_insert,
    bench_e2e_compile_and_load
);
criterion_main!(benches);
