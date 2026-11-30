#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for `kalpa_avian3d`:
//! `BodyCollider` cold sync & steady-state noop, `ExternalForce`/`ExternalImpulse` 1k entities,
//! `RayProbe` 1k entities, and `SpatialWorld::raycast` / `shapecast` throughput.

use core::hint::black_box;
use core::time::Duration;

use avian3d::prelude::{Collider, GravityScale};
use bevy::MinimalPlugins;
use bevy::asset::AssetPlugin;
use bevy::mesh::MeshPlugin;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use bevy::world_serialization::WorldSerializationPlugin;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_avian3d::{
    BodyCollider, ExternalForce, ExternalImpulse, KalpaAvianPlugin, RayHit, RayProbe, SpatialWorld,
    avian_raycast,
};
use kalpa_runtime::KalpaPlugin;

fn build_avian_app() -> App {
    let mut app = App::new();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        1.0 / 60.0,
    )));
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin::default(),
        WorldSerializationPlugin,
        MeshPlugin,
        KalpaPlugin::default(),
        KalpaAvianPlugin,
    ));
    app.finish();
    app.cleanup();
    app.update();
    app
}

fn bench_body_collider_sync(c: &mut Criterion) {
    let mut group = c.benchmark_group("avian_body_collider_sync");
    group.sample_size(20);

    group.bench_function("cold_1000", |b| {
        b.iter_batched(
            || {
                let mut app = build_avian_app();
                let batch: Vec<_> = (0..1_000usize)
                    .map(|i| {
                        (
                            BodyCollider {
                                body_kind: 1, // Static
                                shape_kind: (i % 4) as u8,
                                dims: [1.0, 1.0, 1.0, 0.0],
                                ..Default::default()
                            },
                            Transform::from_xyz((i % 32) as f32 * 3.0, 0.0, (i / 32) as f32 * 3.0),
                        )
                    })
                    .collect();
                app.world_mut().spawn_batch(batch);
                app
            },
            |mut app| {
                app.update();
                app
            },
            BatchSize::PerIteration,
        );
    });

    let mut noop_app = build_avian_app();
    let noop_batch: Vec<_> = (0..1_000usize)
        .map(|i| {
            (
                BodyCollider {
                    body_kind: 1,
                    shape_kind: (i % 4) as u8,
                    dims: [1.0, 1.0, 1.0, 0.0],
                    ..Default::default()
                },
                Transform::from_xyz((i % 32) as f32 * 3.0, 0.0, (i / 32) as f32 * 3.0),
            )
        })
        .collect();
    noop_app.world_mut().spawn_batch(noop_batch);
    noop_app.update();
    noop_app.update();

    group.bench_function("noop_steady_state_1000", |b| {
        b.iter(|| {
            black_box(&mut noop_app).update();
        });
    });

    group.finish();
}

fn bench_external_forces_1000(c: &mut Criterion) {
    let mut group = c.benchmark_group("avian_external_forces_1000");
    group.sample_size(20);

    let mut app = build_avian_app();
    let entities: Vec<Entity> = (0..1_000usize)
        .map(|i| {
            app.world_mut()
                .spawn((
                    BodyCollider {
                        body_kind: 0, // Dynamic
                        shape_kind: 1,
                        dims: [0.4, 0.0, 0.0, 0.0],
                        ..Default::default()
                    },
                    GravityScale(0.0),
                    ExternalForce::default(),
                    ExternalImpulse::default(),
                    Transform::from_xyz((i % 32) as f32 * 3.0, 5.0, (i / 32) as f32 * 3.0),
                ))
                .id()
        })
        .collect();
    app.update();
    app.update();

    group.bench_function("apply_force_and_impulse_1000", |b| {
        b.iter(|| {
            for &e in &entities {
                if let Some(mut ef) = app.world_mut().get_mut::<ExternalForce>(e) {
                    ef.force = [1.0, 0.0, 0.0];
                    ef.persistent = 0;
                }
                if let Some(mut ei) = app.world_mut().get_mut::<ExternalImpulse>(e) {
                    ei.impulse = [0.0, 0.5, 0.0];
                }
            }
            black_box(&mut app).update();
        });
    });

    // Clear all forces/impulses for steady-state zero check.
    app.update();
    group.bench_function("noop_zero_forces_1000", |b| {
        b.iter(|| {
            black_box(&mut app).update();
        });
    });

    group.finish();
}

fn bench_ray_probes_1000(c: &mut Criterion) {
    let mut group = c.benchmark_group("avian_ray_probes_1000");
    group.sample_size(20);

    let mut app = build_avian_app();
    app.world_mut().spawn((
        BodyCollider {
            body_kind: 1,
            shape_kind: 0,
            dims: [200.0, 1.0, 200.0, 0.0],
            ..Default::default()
        },
        Transform::from_xyz(50.0, -0.5, 50.0),
    ));

    let probes: Vec<_> = (0..1_000usize)
        .map(|i| {
            (
                RayProbe {
                    origin_offset: [0.0, 0.0, 0.0],
                    dir: [0.0, -1.0, 0.0],
                    max_toi: 25.0,
                    solid: 1,
                    _pad: [0; 3],
                },
                Transform::from_xyz((i % 32) as f32 * 3.0, 8.0, (i / 32) as f32 * 3.0),
            )
        })
        .collect();
    app.world_mut().spawn_batch(probes);
    app.update();
    app.update();

    group.bench_function("sync_ray_probes_1000", |b| {
        b.iter(|| {
            black_box(&mut app).update();
        });
    });

    group.finish();
}

fn build_spatial_world(collider_count: usize) -> SpatialWorld {
    let mut sw = SpatialWorld::new();
    let grid = (collider_count as f32).sqrt().ceil() as usize;
    for i in 0..collider_count {
        let x = (i % grid) as f32 * 4.0;
        let z = (i / grid) as f32 * 4.0;
        let collider = match i % 3 {
            0 => Collider::cuboid(1.0, 1.0, 1.0),
            1 => Collider::sphere(0.6),
            _ => Collider::capsule(0.4, 1.0),
        };
        sw.push(
            Entity::from_bits((i as u64) + 1),
            Vec3::new(x, 0.0, z),
            Quat::IDENTITY,
            collider,
        );
    }
    sw
}

fn bench_spatial_world_queries(c: &mut Criterion) {
    let mut group = c.benchmark_group("avian_spatial_world_queries");

    for &count in &[100usize, 1_000] {
        let sw = build_spatial_world(count);
        let grid = (count as f32).sqrt().ceil();
        let mid = grid * 2.0;

        group.bench_with_input(BenchmarkId::new("raycast_hit", count), &count, |b, _| {
            let origin = Vec3::new(mid, 10.0, mid);
            let dir = Vec3::NEG_Y;
            b.iter(|| black_box(sw.raycast(black_box(origin), black_box(dir), 50.0, None)));
        });

        group.bench_with_input(
            BenchmarkId::new("avian_raycast_c_abi", count),
            &count,
            |b, _| {
                let mut out = RayHit::default();
                b.iter(|| {
                    avian_raycast(
                        black_box(&sw),
                        black_box(mid),
                        10.0,
                        black_box(mid),
                        0.0,
                        -1.0,
                        0.0,
                        50.0,
                        0,
                        &mut out,
                    );
                    black_box(out);
                });
            },
        );
    }

    let sw_100 = build_spatial_world(100);
    group.bench_function("shapecast_sphere_100", |b| {
        let origin = Vec3::new(20.0, 10.0, 20.0);
        let dir = Vec3::NEG_Y;
        b.iter(|| {
            black_box(sw_100.shapecast(
                1,
                Vec4::new(0.5, 0.0, 0.0, 0.0),
                black_box(origin),
                Quat::IDENTITY,
                black_box(dir),
                50.0,
                None,
            ))
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_body_collider_sync,
    bench_external_forces_1000,
    bench_ray_probes_1000,
    bench_spatial_world_queries,
);
criterion_main!(benches);
