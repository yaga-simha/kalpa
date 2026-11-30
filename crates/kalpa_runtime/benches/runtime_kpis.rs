#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion benchmarks for Kalpa runtime KPIs (`--features kratu-jit`):
//! - KPI (a): `ChunkView` (`FOR_EACH_PAR`) JIT vs. Native Bevy (`par_iter_mut` default,
//!   `contiguous_par_iter_mut` with matching chunk granularity, and matching minimax vs IEEE-754 `libm`)
//! - KPI (b): 16 B `CmdBuf` `SpawnBatch` / `Insert` encode + replay vs. Native `Commands`
//! - KPI (d): End-to-end Kratu compile + Bevy `World` load latency (`< 15 ms` target)

use std::hint::black_box;
use std::time::{Duration, Instant};

use bevy::MinimalPlugins;
use bevy::ecs::batching::BatchingStrategy;
use bevy::ecs::system::ScheduleSystem;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::tasks::ComputeTaskPool;
use bevy::time::{Fixed, TimeUpdateStrategy};
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_abi::{
    CmdBatchComp, CmdComp, CmdWriter, ENTITY_REF_ROOT, EntityBits, EntityTarget, HandleId, KalpaCmd,
};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, FrameTime, KalpaPlugin, KalpaWorldExt, SurfaceParams,
    build_host_schema, host_api_syms,
};

const ORBIT_SCRIPT: &str = r#"
module bench::orbit_sample;
extern resource FrameTime;
extern component Transform, EntityName, SurfaceParams, MeshSource, LightParams;
extern fn math::quat_from_euler(v: vec3) -> quat;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag Cube, Pillar;
component CubeMotion require(Transform) {
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}
resource OrbitConfig {
    orbit_speed: f32 = 1.4,
    pulse_amp: f32 = 0.28,
}

sys setup_scene {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },
        SurfaceParams { base_color: COLOR_CYAN, metallic: 0.35, roughness: 0.25 },
        children [
            spawn {
                EntityName("orbit_light"),
                Transform { translation: vec3(1.8, 1.5, 1.8) },
                LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
            },
        ],
    };
    spawn_batch(0..12, |i| {
        Pillar,
        Transform { translation: vec3((i as f32 - 5.5) * 1.4, 0.5, -4.0) },
        MeshSource { kind: 0, dims: vec4(0.5, 1.0, 0.5, 0.0) },
        SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
    });
}

@par
sys orbit_cubes(time: &FrameTime, cfg: &OrbitConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;
    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .filter(|c| c.m.active)
        .update(|c| {
            c.tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * amp, sin(t * speed) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
            c.surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, 0.5 + 0.5 * sin(t * 1.8));
        });
}

schedule Startup { setup_scene }
schedule FixedUpdate { orbit_cubes }
"#;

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

#[inline]
fn kalpa_matched_batch_size(total_rows: usize) -> usize {
    let threads = ComputeTaskPool::try_get()
        .map_or(1, |p| p.thread_num())
        .max(1);
    let raw = total_rows.div_ceil(threads);
    ((raw + 63) & !63).max(512)
}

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

fn reset_elapsed(app: &mut App, elapsed: f64) {
    if let Some(mut ft) = app.world_mut().get_resource_mut::<FrameTime>() {
        ft.elapsed = elapsed;
        ft.frame = 1;
    }
}

fn advance_elapsed(app: &mut App, dt: f64) {
    if let Some(mut ft) = app.world_mut().get_resource_mut::<FrameTime>() {
        ft.elapsed += dt;
        ft.frame = ft.frame.wrapping_add(1);
    }
}

fn jit_vec_integrate_script(count: usize) -> String {
    let mid = count / 2;
    let spawns = if count <= 50_000 {
        format!(
            r#"sys spawn_0 {{
    spawn_batch(0..{count}, |i| {{
        BenchTarget,
        Vel {{ v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
    }});
}}"#
        )
    } else {
        format!(
            r#"sys spawn_0 {{
    spawn_batch(0..{mid}, |i| {{
        BenchTarget,
        Vel {{ v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
    }});
}}
sys spawn_1 {{
    spawn_batch({mid}..{count}, |i| {{
        BenchTarget,
        Vel {{ v: vec3(0.5 + (i as f32) * 0.0001, -0.25, 0.75) }},
        Transform {{ translation: vec3(0.0, 1.0, 0.0) }},
    }});
}}"#
        )
    };
    let sched = if count <= 50_000 {
        "spawn_0"
    } else {
        "spawn_0, spawn_1 after(spawn_0)"
    };
    format!(
        r#"
module bench::vec_integrate;
extern resource FrameTime;
extern component Transform;

tag BenchTarget;
component Vel {{ v: vec3 = vec3(0.5, -0.25, 0.75) }}

{spawns}

@par
sys integrate(time: &FrameTime) {{
    let dt = time.fixed_dt;
    query(tf: &mut Transform, vel: &Vel)
        .with<BenchTarget>()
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
    let mid = count / 2;
    let spawns = if count <= 50_000 {
        format!(
            r#"sys spawn_0 {{
    spawn_batch(0..{count}, |i| {{
        OrbitTarget,
        OrbitMotion {{ euler: vec3((i as f32) * 0.001, 0.0, 0.0) }},
        Transform {{ translation: vec3(0.0, 1.35, 0.0) }},
        SurfaceParams {{ base_color: COLOR_CYAN, roughness: 0.25 }},
    }});
}}"#
        )
    } else {
        format!(
            r#"sys spawn_0 {{
    spawn_batch(0..{mid}, |i| {{
        OrbitTarget,
        OrbitMotion {{ euler: vec3((i as f32) * 0.001, 0.0, 0.0) }},
        Transform {{ translation: vec3(0.0, 1.35, 0.0) }},
        SurfaceParams {{ base_color: COLOR_CYAN, roughness: 0.25 }},
    }});
}}
sys spawn_1 {{
    spawn_batch({mid}..{count}, |i| {{
        OrbitTarget,
        OrbitMotion {{ euler: vec3((i as f32) * 0.001, 0.0, 0.0) }},
        Transform {{ translation: vec3(0.0, 1.35, 0.0) }},
        SurfaceParams {{ base_color: COLOR_CYAN, roughness: 0.25 }},
    }});
}}"#
        )
    };
    let sched = if count <= 50_000 {
        "spawn_0"
    } else {
        "spawn_0, spawn_1 after(spawn_0)"
    };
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

{spawns}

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

schedule Startup {{ {sched} }}
schedule FixedUpdate {{ orbit_step }}
"#
    )
}

fn native_vec_integrate_default_sys(
    time: Res<FrameTime>,
    mut q: Query<(&mut Transform, &NativeVel), With<NativeTag>>,
) {
    let dt = time.fixed_dt;
    q.par_iter_mut().for_each(|(mut tf, vel)| {
        let delta = tf.rotation * (vel.v * dt);
        tf.translation += delta;
    });
}

fn native_vec_integrate_chunked_sys(
    time: Res<FrameTime>,
    mut q: Query<(&mut Transform, &NativeVel), With<NativeTag>>,
) {
    let dt = time.fixed_dt;
    let total = q.iter().len().max(1);
    let bs = kalpa_matched_batch_size(total);
    if let Ok(iter) = q.contiguous_par_iter_mut() {
        iter.batching_strategy(BatchingStrategy::fixed(bs))
            .for_each(|(mut tfs, vels)| {
                let slice: &mut [Transform] = &mut tfs;
                for (tf, vel) in slice.iter_mut().zip(vels.iter()) {
                    let delta = tf.rotation * (vel.v * dt);
                    tf.translation += delta;
                }
            });
    }
}

fn native_trig_libm_default_sys(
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
            let (s14, c14) = (phase * 1.4).sin_cos();
            tf.translation = Vec3::new(c14 * 0.75, 1.35 + (phase * 2.6).sin() * 0.28, s14 * 0.75);
            m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
            tf.rotation = Quat::from_euler(EulerRot::XYZ, m.euler.x, m.euler.y, m.euler.z);
            let p = 0.5 + 0.5 * (phase * 1.8).sin();
            surf.base_color = c0.lerp(c1, p).to_array();
        }
    });
}

fn native_trig_minimax_default_sys(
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
            let (s14, c14) = minimax_sin_cos(phase * 1.4);
            let (s26, _) = minimax_sin_cos(phase * 2.6);
            let (s18, _) = minimax_sin_cos(phase * 1.8);
            tf.translation = Vec3::new(c14 * 0.75, 1.35 + s26 * 0.28, s14 * 0.75);
            m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
            tf.rotation = minimax_quat_from_euler(m.euler);
            surf.base_color = c0.lerp(c1, 0.5 + 0.5 * s18).to_array();
        }
    });
}

fn native_trig_minimax_chunked_sys(
    time: Res<FrameTime>,
    mut q: Query<(&mut NativeMotion, &mut Transform, &mut SurfaceParams), With<NativeTag>>,
) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let c0 = Vec4::new(0.18, 0.76, 1.0, 1.0);
    let c1 = Vec4::new(0.96, 0.34, 0.74, 1.0);
    let total = q.iter().len().max(1);
    let bs = kalpa_matched_batch_size(total);
    if let Ok(iter) = q.contiguous_par_iter_mut() {
        iter.batching_strategy(BatchingStrategy::fixed(bs))
            .for_each(|(mut ms, mut tfs, mut surfs)| {
                let ms_s: &mut [NativeMotion] = &mut ms;
                let tfs_s: &mut [Transform] = &mut tfs;
                let surfs_s: &mut [SurfaceParams] = &mut surfs;
                for ((m, tf), surf) in ms_s.iter_mut().zip(tfs_s.iter_mut()).zip(surfs_s.iter_mut())
                {
                    if m.active {
                        let phase = t + m.euler.x;
                        let (s14, c14) = minimax_sin_cos(phase * 1.4);
                        let (s26, _) = minimax_sin_cos(phase * 2.6);
                        let (s18, _) = minimax_sin_cos(phase * 1.8);
                        tf.translation = Vec3::new(c14 * 0.75, 1.35 + s26 * 0.28, s14 * 0.75);
                        m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
                        tf.rotation = minimax_quat_from_euler(m.euler);
                        surf.base_color = c0.lerp(c1, 0.5 + 0.5 * s18).to_array();
                    }
                }
            });
    }
}

fn setup_native_vec_app<M>(count: usize, sys: impl IntoScheduleConfigs<ScheduleSystem, M>) -> App {
    let mut app = new_headless_native_app();
    app.add_systems(FixedUpdate, sys);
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

fn setup_native_trig_app<M>(count: usize, sys: impl IntoScheduleConfigs<ScheduleSystem, M>) -> App {
    let mut app = new_headless_native_app();
    app.add_systems(FixedUpdate, sys);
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

fn reset_native_vec_state(app: &mut App) {
    let world = app.world_mut();
    let mut q = world.query::<&mut Transform>();
    for mut tf in q.iter_mut(world) {
        tf.translation = Vec3::new(0.0, 1.0, 0.0);
    }
}

fn reset_native_trig_state(app: &mut App) {
    reset_elapsed(app, 0.25);
    let world = app.world_mut();
    let mut q = world.query::<&mut NativeMotion>();
    for (i, mut m) in q.iter_mut(world).enumerate() {
        m.euler = Vec3::new((i as f32) * 0.001, 0.0, 0.0);
    }
}

fn bench_chunk_view_vs_native(c: &mut Criterion) {
    let mut group = c.benchmark_group("chunk_view_jit_vs_native");
    group.sample_size(20);

    for &count in &[10_000usize, 100_000usize] {
        let vec_src = jit_vec_integrate_script(count);
        let mut jit_vec = setup_jit_app(&vec_src, "vec_integrate.kratu");
        let mut nat_vec_def = setup_native_vec_app(count, native_vec_integrate_default_sys);
        let mut nat_vec_chk = setup_native_vec_app(count, native_vec_integrate_chunked_sys);

        // Pre-bench parity assertion across Native default, Native chunked, and JIT.
        reset_native_vec_state(&mut nat_vec_def);
        reset_native_vec_state(&mut nat_vec_chk);
        let mut jit_vec_check = setup_jit_app(&vec_src, "vec_check.kratu");
        nat_vec_def.world_mut().run_schedule(FixedUpdate);
        nat_vec_chk.world_mut().run_schedule(FixedUpdate);
        jit_vec_check.world_mut().run_schedule(FixedUpdate);
        let nat_def_sum: f64 = nat_vec_def
            .world_mut()
            .query::<&Transform>()
            .iter(nat_vec_def.world())
            .map(|tf| f64::from(tf.translation.x + tf.translation.y + tf.translation.z))
            .sum();
        let nat_chk_sum: f64 = nat_vec_chk
            .world_mut()
            .query::<&Transform>()
            .iter(nat_vec_chk.world())
            .map(|tf| f64::from(tf.translation.x + tf.translation.y + tf.translation.z))
            .sum();
        let jit_sum: f64 = jit_vec_check
            .world_mut()
            .query::<&Transform>()
            .iter(jit_vec_check.world())
            .map(|tf| f64::from(tf.translation.x + tf.translation.y + tf.translation.z))
            .sum();
        assert!((nat_def_sum - nat_chk_sum).abs() < 1e-2);
        assert!(
            (jit_sum - nat_def_sum).abs() < 1e-1,
            "vec parity mismatch: jit={jit_sum} nat={nat_def_sum}"
        );

        group.bench_with_input(
            BenchmarkId::new("vec_native_par_default", count),
            &count,
            |b, _| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    let mut done = 0u64;
                    while done < iters {
                        let chunk = (iters - done).min(256);
                        reset_native_vec_state(&mut nat_vec_def);
                        let t0 = Instant::now();
                        for _ in 0..chunk {
                            black_box(&mut nat_vec_def)
                                .world_mut()
                                .run_schedule(FixedUpdate);
                        }
                        total += t0.elapsed();
                        done += chunk;
                    }
                    total
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("vec_native_par_chunked", count),
            &count,
            |b, _| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    let mut done = 0u64;
                    while done < iters {
                        let chunk = (iters - done).min(256);
                        reset_native_vec_state(&mut nat_vec_chk);
                        let t0 = Instant::now();
                        for _ in 0..chunk {
                            black_box(&mut nat_vec_chk)
                                .world_mut()
                                .run_schedule(FixedUpdate);
                        }
                        total += t0.elapsed();
                        done += chunk;
                    }
                    total
                });
            },
        );

        group.bench_with_input(BenchmarkId::new("vec_jit_par", count), &count, |b, _| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                let mut done = 0u64;
                while done < iters {
                    let chunk = (iters - done).min(256);
                    reset_native_vec_state(&mut jit_vec);
                    let t0 = Instant::now();
                    for _ in 0..chunk {
                        black_box(&mut jit_vec)
                            .world_mut()
                            .run_schedule(FixedUpdate);
                    }
                    total += t0.elapsed();
                    done += chunk;
                }
                total
            });
        });

        let trig_src = jit_trig_orbit_script(count);
        let mut jit_trig = setup_jit_app(&trig_src, "trig_orbit.kratu");
        let mut nat_trig_libm = setup_native_trig_app(count, native_trig_libm_default_sys);
        let mut nat_trig_mm_def = setup_native_trig_app(count, native_trig_minimax_default_sys);
        let mut nat_trig_mm_chk = setup_native_trig_app(count, native_trig_minimax_chunked_sys);

        // Pre-bench parity: compare minimax vs libm error and JIT vs native_minimax parity.
        reset_native_trig_state(&mut nat_trig_libm);
        reset_native_trig_state(&mut nat_trig_mm_def);
        reset_native_trig_state(&mut nat_trig_mm_chk);
        reset_elapsed(&mut jit_trig, 0.25);
        nat_trig_libm.world_mut().run_schedule(FixedUpdate);
        nat_trig_mm_def.world_mut().run_schedule(FixedUpdate);
        nat_trig_mm_chk.world_mut().run_schedule(FixedUpdate);
        jit_trig.world_mut().run_schedule(FixedUpdate);

        let libm_pos: Vec<Vec3> = nat_trig_libm
            .world_mut()
            .query::<&Transform>()
            .iter(nat_trig_libm.world())
            .map(|t| t.translation)
            .collect();
        let mm_pos: Vec<Vec3> = nat_trig_mm_def
            .world_mut()
            .query::<&Transform>()
            .iter(nat_trig_mm_def.world())
            .map(|t| t.translation)
            .collect();
        let jit_pos: Vec<Vec3> = jit_trig
            .world_mut()
            .query::<&Transform>()
            .iter(jit_trig.world())
            .map(|t| t.translation)
            .collect();
        let max_libm_err = libm_pos
            .iter()
            .zip(mm_pos.iter())
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0_f32, f32::max);
        let max_jit_vs_mm = jit_pos
            .iter()
            .zip(mm_pos.iter())
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0_f32, f32::max);
        assert!(max_libm_err < 1e-5, "minimax vs libm err={max_libm_err}");
        assert!(
            max_jit_vs_mm < 1e-5,
            "jit vs native_minimax err={max_jit_vs_mm}"
        );

        group.bench_with_input(
            BenchmarkId::new("trig_native_libm_par_default", count),
            &count,
            |b, _| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    let mut done = 0u64;
                    while done < iters {
                        let chunk = (iters - done).min(256);
                        reset_native_trig_state(&mut nat_trig_libm);
                        let t0 = Instant::now();
                        for _ in 0..chunk {
                            advance_elapsed(&mut nat_trig_libm, 1.0 / 60.0);
                            black_box(&mut nat_trig_libm)
                                .world_mut()
                                .run_schedule(FixedUpdate);
                        }
                        total += t0.elapsed();
                        done += chunk;
                    }
                    total
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("trig_native_minimax_par_default", count),
            &count,
            |b, _| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    let mut done = 0u64;
                    while done < iters {
                        let chunk = (iters - done).min(256);
                        reset_native_trig_state(&mut nat_trig_mm_def);
                        let t0 = Instant::now();
                        for _ in 0..chunk {
                            advance_elapsed(&mut nat_trig_mm_def, 1.0 / 60.0);
                            black_box(&mut nat_trig_mm_def)
                                .world_mut()
                                .run_schedule(FixedUpdate);
                        }
                        total += t0.elapsed();
                        done += chunk;
                    }
                    total
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("trig_native_minimax_par_chunked", count),
            &count,
            |b, _| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    let mut done = 0u64;
                    while done < iters {
                        let chunk = (iters - done).min(256);
                        reset_native_trig_state(&mut nat_trig_mm_chk);
                        let t0 = Instant::now();
                        for _ in 0..chunk {
                            advance_elapsed(&mut nat_trig_mm_chk, 1.0 / 60.0);
                            black_box(&mut nat_trig_mm_chk)
                                .world_mut()
                                .run_schedule(FixedUpdate);
                        }
                        total += t0.elapsed();
                        done += chunk;
                    }
                    total
                });
            },
        );

        group.bench_with_input(BenchmarkId::new("trig_jit_par", count), &count, |b, _| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                let mut done = 0u64;
                while done < iters {
                    let chunk = (iters - done).min(256);
                    jit_trig = setup_jit_app(&trig_src, "trig_orbit.kratu");
                    reset_elapsed(&mut jit_trig, 0.25);
                    let t0 = Instant::now();
                    for _ in 0..chunk {
                        advance_elapsed(&mut jit_trig, 1.0 / 60.0);
                        black_box(&mut jit_trig)
                            .world_mut()
                            .run_schedule(FixedUpdate);
                    }
                    total += t0.elapsed();
                    done += chunk;
                }
                total
            });
        });
    }

    group.finish();
}

fn native_spawn_batch_1000(mut commands: Commands) {
    let batch: Vec<_> = (0..1000)
        .map(|i| {
            (
                NativeTag,
                Transform::from_xyz(i as f32, 0.0, 0.0),
                NativeVel {
                    v: Vec3::new(1.0, 2.0, 3.0),
                },
            )
        })
        .collect();
    commands.spawn_batch(batch);
}

fn native_insert_1000(mut commands: Commands, q: Query<Entity, (With<Transform>, Without<BenchMark>)>) {
    for e in &q {
        commands.entity(e).insert(BenchMark);
    }
}

fn native_remove_1000(mut commands: Commands, q: Query<Entity, With<BenchMark>>) {
    for e in &q {
        commands.entity(e).remove::<BenchMark>();
    }
}

fn bench_cmd_buf_spawn_batch_and_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("cmd_buf_16b_spawn_batch_and_insert");
    group.sample_size(30);

    // 1. Raw 16 B CmdWriter encoding throughput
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

    // 2. Native Commands vs JIT CmdBuf SpawnBatch(0..1000)
    let mut nat_spawn_app = new_headless_native_app();
    nat_spawn_app.add_systems(Update, native_spawn_batch_1000);
    group.bench_function("native_commands_spawn_batch_1000", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let t0 = Instant::now();
                nat_spawn_app.world_mut().run_schedule(Update);
                total += t0.elapsed();

                let world = nat_spawn_app.world_mut();
                let mut q = world.query_filtered::<Entity, With<Transform>>();
                let ents: Vec<Entity> = q.iter(world).collect();
                for e in ents.into_iter().rev() {
                    world.despawn(e);
                }
            }
            total
        });
    });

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

                let world = spawn_app.world_mut();
                let mut q = world.query_filtered::<Entity, With<Transform>>();
                let ents: Vec<Entity> = q.iter(world).collect();
                for e in ents.into_iter().rev() {
                    world.despawn(e);
                }
            }
            total
        });
    });

    // 3. Native Commands vs JIT CmdBuf Insert (with real remove between iterations!)
    let mut nat_ins_app = new_headless_native_app();
    nat_ins_app.add_systems(Update, native_insert_1000);
    nat_ins_app.add_systems(FixedUpdate, native_remove_1000);
    let batch: Vec<_> = (0..1000)
        .map(|i| Transform::from_xyz(i as f32, 0.0, 0.0))
        .collect();
    nat_ins_app.world_mut().spawn_batch(batch);
    nat_ins_app.world_mut().run_schedule(Update);
    assert_eq!(
        nat_ins_app
            .world_mut()
            .query_filtered::<Entity, With<BenchMark>>()
            .iter(nat_ins_app.world())
            .count(),
        1000
    );
    nat_ins_app.world_mut().run_schedule(FixedUpdate);

    group.bench_function("native_commands_insert_1000", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let t0 = Instant::now();
                nat_ins_app.world_mut().run_schedule(Update);
                total += t0.elapsed();
                nat_ins_app.world_mut().run_schedule(FixedUpdate);
            }
            total
        });
    });

    let insert_src = r#"
module bench::cmd_insert;
extern component Transform;
tag ExtraTag;

sys setup_1000 {
    spawn_batch(0..1000, |i| {
        Transform { translation: vec3((i as f32), 0.0, 0.0) },
    });
}

sys insert_1000 {
    query(e: Entity)
        .with<Transform>()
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
    let mut insert_app = new_headless_kalpa_app();
    insert_app
        .world_mut()
        .reload_kratu_source(insert_src, "cmd_insert.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load cmd_insert");
    insert_app.update();
    assert_eq!(
        insert_app
            .world_mut()
            .query_filtered::<Entity, With<Transform>>()
            .iter(insert_app.world())
            .count(),
        1000
    );
    insert_app.world_mut().run_schedule(FixedUpdate);

    group.bench_function("jit_replay_insert_1000", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let t0 = Instant::now();
                insert_app.world_mut().run_schedule(Update);
                total += t0.elapsed();
                insert_app.world_mut().run_schedule(FixedUpdate);
            }
            total
        });
    });

    let _ = ENTITY_REF_ROOT;
    group.finish();
}

fn bench_e2e_compile_and_load(c: &mut Criterion) {
    let mut group = c.benchmark_group("kratu_e2e_compile_and_load");
    group.sample_size(20);
    let syms = host_api_syms();

    for &(name, src) in &[("orbit", ORBIT_SCRIPT), ("arena", ARENA_SCRIPT)] {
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
