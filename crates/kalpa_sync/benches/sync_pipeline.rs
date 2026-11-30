#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for `kalpa_sync`:
//! `SurfaceMaterialKey` hashing/construction, `sync_surface_materials` (1k/10k static dedup,
//! 10% COW fork, 100% animated owned in-place, 0% no-op), and 1k-entity mesh/light/camera sync.

#[cfg(feature = "bevy_pbr")]
mod bench_impl {
    use std::hint::black_box;

    use bevy_app::prelude::*;
    use bevy_asset::Assets;
    use bevy_color::Color;
    use bevy_ecs::prelude::*;
    use bevy_mesh::Mesh;
    use bevy_pbr::{MeshMaterial3d, StandardMaterial};
    use criterion::{BatchSize, BenchmarkId, Criterion};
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
                                    && let Some(mut s) =
                                        app.world_mut().get_mut::<SurfaceParams>(e)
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

    #[derive(Resource, Default)]
    struct BenchPhase {
        val: f32,
    }

    fn native_animate_std_materials_sys(
        mut phase: ResMut<BenchPhase>,
        mut mats: ResMut<Assets<StandardMaterial>>,
        q: Query<&MeshMaterial3d<StandardMaterial>>,
    ) {
        phase.val = if phase.val < 0.5 { 0.75 } else { 0.25 };
        let r = phase.val;
        let c = Color::linear_rgba(r, 0.5, 1.0 - r, 1.0);
        for handle in &q {
            if let Some(mut mat) = mats.get_mut(&handle.0) {
                mat.perceptual_roughness = r;
                mat.base_color = c;
            }
        }
    }

    fn kalpa_animate_surface_params_sys(
        mut phase: ResMut<BenchPhase>,
        mut q: Query<&mut SurfaceParams>,
    ) {
        phase.val = if phase.val < 0.5 { 0.75 } else { 0.25 };
        let r = phase.val;
        let c = [r, 0.5, 1.0 - r, 1.0];
        for mut s in &mut q {
            s.roughness = r;
            s.base_color = c;
        }
    }

    fn bench_native_vs_kalpa_sync_materials(c: &mut Criterion) {
        let mut group = c.benchmark_group("native_vs_kalpa_sync_materials");
        group.sample_size(20);

        for &count in &[1_000usize, 10_000] {
            let mut nat_anim = App::new();
            nat_anim.insert_resource(Assets::<StandardMaterial>::default());
            nat_anim.init_resource::<BenchPhase>();
            nat_anim.add_systems(Update, native_animate_std_materials_sys);
            let handles: Vec<MeshMaterial3d<StandardMaterial>> = {
                let mut assets = nat_anim
                    .world_mut()
                    .resource_mut::<Assets<StandardMaterial>>();
                (0..count)
                    .map(|_| MeshMaterial3d(assets.add(StandardMaterial::default())))
                    .collect()
            };
            nat_anim.world_mut().spawn_batch(handles);
            nat_anim.update();

            group.bench_with_input(
                BenchmarkId::new("native_animated_standard_material", count),
                &count,
                |b, _| {
                    b.iter(|| {
                        black_box(&mut nat_anim).update();
                    });
                },
            );

            let mut kalpa_anim = build_sync_app();
            kalpa_anim.init_resource::<BenchPhase>();
            let entities: Vec<Entity> = (0..count)
                .map(|_| kalpa_anim.world_mut().spawn(SurfaceParams::default()).id())
                .collect();
            kalpa_anim.update();
            for &e in &entities {
                if let Some(mut s) = kalpa_anim.world_mut().get_mut::<SurfaceParams>(e) {
                    s.metallic = 0.5;
                }
            }
            kalpa_anim.update();
            kalpa_anim.add_systems(Update, kalpa_animate_surface_params_sys);

            group.bench_with_input(
                BenchmarkId::new("kalpa_sync_animated_surface_params", count),
                &count,
                |b, _| {
                    b.iter(|| {
                        black_box(&mut kalpa_anim).update();
                    });
                },
            );

            let mut nat_noop = App::new();
            nat_noop.insert_resource(Assets::<StandardMaterial>::default());
            let noop_handles: Vec<MeshMaterial3d<StandardMaterial>> = {
                let mut assets = nat_noop
                    .world_mut()
                    .resource_mut::<Assets<StandardMaterial>>();
                let shared = assets.add(StandardMaterial::default());
                (0..count).map(|_| MeshMaterial3d(shared.clone())).collect()
            };
            nat_noop.world_mut().spawn_batch(noop_handles);
            nat_noop.update();
            group.bench_with_input(
                BenchmarkId::new("native_static_noop_0pct", count),
                &count,
                |b, _| {
                    b.iter(|| {
                        black_box(&mut nat_noop).update();
                    });
                },
            );

            let mut kalpa_noop = build_sync_app();
            let batch: Vec<_> = (0..count).map(|_| SurfaceParams::default()).collect();
            kalpa_noop.world_mut().spawn_batch(batch);
            kalpa_noop.update();
            group.bench_with_input(
                BenchmarkId::new("kalpa_sync_static_noop_0pct", count),
                &count,
                |b, _| {
                    b.iter(|| {
                        black_box(&mut kalpa_noop).update();
                    });
                },
            );
        }

        group.finish();
    }

    pub fn run_all(c: &mut Criterion) {
        bench_surface_material_key(c);
        bench_sync_surface_materials(c);
        bench_scene_sync_1000(c);
        bench_native_vs_kalpa_sync_materials(c);
    }
}

#[cfg(feature = "bevy_pbr")]
criterion::criterion_group!(benches, bench_impl::run_all);

#[cfg(feature = "bevy_pbr")]
criterion::criterion_main!(benches);

#[cfg(not(feature = "bevy_pbr"))]
fn main() {}
