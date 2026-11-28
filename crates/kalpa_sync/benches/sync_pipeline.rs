#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for `kalpa_sync`:
//! `SurfaceMaterialKey` hashing/construction, `sync_surface_materials` (1k/10k static dedup,
//! 10% COW fork, 100% animated owned in-place, 0% no-op), and 1k-entity mesh/light/camera sync.

use std::hint::black_box;

use bevy::prelude::*;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use kalpa_abi::InlineStr;
use kalpa_sync::{
    AbstractMaterial, CameraParams, KalpaSyncPlugin, LightParams, MeshSource, ShaderUniforms,
    SurfaceAssets, SurfaceMaterialKey, SurfaceParams,
};

fn build_sync_app() -> App {
    let mut app = App::new();
    app.insert_resource(Assets::<AbstractMaterial>::default());
    app.insert_resource(Assets::<Mesh>::default());
    app.add_plugins(KalpaSyncPlugin);
    app
}

fn bench_surface_material_key(c: &mut Criterion) {
    let mut group = c.benchmark_group("surface_material_key_from_components");

    let surface = SurfaceParams {
        base_color: [0.25, 0.5, 0.75, 1.0],
        emissive: [-0.0, 0.1, 0.2, 1.0],
        metallic: -0.0,
        roughness: 0.4,
        shader_defs: 7,
        ..Default::default()
    };
    let uniforms = ShaderUniforms {
        params: [[1.0, -0.0, 2.0, 3.0]; 8],
    };
    let assets = SurfaceAssets {
        vert_shader: InlineStr::from_str_trunc("shaders/custom.vert.wesl"),
        frag_shader: InlineStr::from_str_trunc("shaders/custom.frag.wesl"),
        tex_paths: [
            InlineStr::from_str_trunc("textures/albedo.png"),
            InlineStr::from_str_trunc("textures/normal.png"),
            InlineStr::default(),
            InlineStr::default(),
        ],
    };

    group.bench_function("surface_only", |b| {
        b.iter(|| {
            black_box(SurfaceMaterialKey::from_components(
                black_box(&surface),
                None,
                None,
            ))
        });
    });

    group.bench_function("with_uniforms_and_assets", |b| {
        b.iter(|| {
            black_box(SurfaceMaterialKey::from_components(
                black_box(&surface),
                Some(black_box(&uniforms)),
                Some(black_box(&assets)),
            ))
        });
    });

    group.finish();
}

fn bench_sync_surface_materials(c: &mut Criterion) {
    let mut group = c.benchmark_group("sync_surface_materials");
    group.sample_size(20);

    for &count in &[1_000usize, 10_000] {
        group.bench_with_input(
            BenchmarkId::new("cold_static_dedup", count),
            &count,
            |b, &n| {
                b.iter_batched(
                    || {
                        let mut app = build_sync_app();
                        let batch: Vec<_> = (0..n)
                            .map(|i| SurfaceParams {
                                metallic: (i % 8) as f32 * 0.125,
                                ..Default::default()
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
            },
        );

        group.bench_with_input(
            BenchmarkId::new("cow_fork_10_percent", count),
            &count,
            |b, &n| {
                b.iter_batched(
                    || {
                        let mut app = build_sync_app();
                        let entities: Vec<Entity> = (0..n)
                            .map(|i| {
                                app.world_mut()
                                    .spawn(SurfaceParams {
                                        metallic: (i % 8) as f32 * 0.125,
                                        ..Default::default()
                                    })
                                    .id()
                            })
                            .collect();
                        app.update();
                        for (idx, &e) in entities.iter().enumerate() {
                            if idx % 10 == 0
                                && let Some(mut s) = app.world_mut().get_mut::<SurfaceParams>(e)
                            {
                                s.roughness = 0.25;
                            }
                        }
                        app
                    },
                    |mut app| {
                        app.update();
                        app
                    },
                    BatchSize::PerIteration,
                );
            },
        );

        // Pre-fork all entities into OwnedMaterialHandle once, then animate 100% in-place.
        let mut owned_app = build_sync_app();
        let owned_entities: Vec<Entity> = (0..count)
            .map(|_| owned_app.world_mut().spawn(SurfaceParams::default()).id())
            .collect();
        owned_app.update();
        for &e in &owned_entities {
            if let Some(mut s) = owned_app.world_mut().get_mut::<SurfaceParams>(e) {
                s.metallic = 0.5;
            }
        }
        owned_app.update();

        let mut phase = 0.0_f32;
        group.bench_with_input(
            BenchmarkId::new("animated_owned_in_place_100_percent", count),
            &count,
            |b, _| {
                b.iter(|| {
                    phase = if phase < 0.5 { 0.75 } else { 0.25 };
                    for &e in &owned_entities {
                        if let Some(mut s) = owned_app.world_mut().get_mut::<SurfaceParams>(e) {
                            s.roughness = phase;
                        }
                    }
                    owned_app.update();
                });
            },
        );

        // Pre-warmed world with zero changed components.
        let mut noop_app = build_sync_app();
        let noop_batch: Vec<_> = (0..count).map(|_| SurfaceParams::default()).collect();
        noop_app.world_mut().spawn_batch(noop_batch);
        noop_app.update();

        group.bench_with_input(
            BenchmarkId::new("noop_0_percent_changed", count),
            &count,
            |b, _| {
                b.iter(|| {
                    noop_app.update();
                });
            },
        );
    }

    group.finish();
}

fn bench_scene_sync_1000(c: &mut Criterion) {
    let mut group = c.benchmark_group("scene_sync_1000");

    group.bench_function("sync_meshes_1000", |b| {
        b.iter_batched(
            || {
                let mut app = build_sync_app();
                let batch: Vec<_> = (0..1_000usize)
                    .map(|i| MeshSource {
                        kind: (i % 4) as u8,
                        dims: [1.0, 1.5, 2.0, 0.0],
                        ..Default::default()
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

    let mut lights_app = build_sync_app();
    let light_entities: Vec<Entity> = (0..1_000usize)
        .map(|i| {
            lights_app
                .world_mut()
                .spawn(LightParams {
                    kind: (i % 3) as u8,
                    ..Default::default()
                })
                .id()
        })
        .collect();
    lights_app.update();

    let mut light_intensity = 1000.0_f32;
    group.bench_function("sync_lights_1000", |b| {
        b.iter(|| {
            light_intensity = if light_intensity < 1500.0 {
                2000.0
            } else {
                1000.0
            };
            for &e in &light_entities {
                if let Some(mut lp) = lights_app.world_mut().get_mut::<LightParams>(e) {
                    lp.intensity = light_intensity;
                }
            }
            lights_app.update();
        });
    });

    let mut cameras_app = build_sync_app();
    let camera_entities: Vec<Entity> = (0..1_000usize)
        .map(|_| cameras_app.world_mut().spawn(CameraParams::default()).id())
        .collect();
    cameras_app.update();

    let mut fov = 45.0_f32;
    group.bench_function("sync_cameras_1000", |b| {
        b.iter(|| {
            fov = if fov < 60.0 { 75.0 } else { 45.0 };
            for &e in &camera_entities {
                if let Some(mut cp) = cameras_app.world_mut().get_mut::<CameraParams>(e) {
                    cp.fov_deg = fov;
                }
            }
            cameras_app.update();
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_surface_material_key,
    bench_sync_surface_materials,
    bench_scene_sync_1000
);
criterion_main!(benches);
