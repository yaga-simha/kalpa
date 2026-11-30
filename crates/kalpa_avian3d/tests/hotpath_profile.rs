//! Opt-in `hotpath` CPU & allocation profiling harness driving `kalpa_avian3d` sync systems,
//! collision observers, `RayProbe`s, and `SpatialWorld` queries.
#![forbid(unsafe_code)]

#[cfg(feature = "profiling")]
mod harness {
    use core::hint::black_box;
    use core::time::Duration;

    use avian3d::prelude::{Collider, GravityScale};
    use bevy::MinimalPlugins;
    use bevy::asset::AssetPlugin;
    use bevy::mesh::MeshPlugin;
    use bevy::prelude::*;
    use bevy::time::TimeUpdateStrategy;
    use bevy::world_serialization::WorldSerializationPlugin;
    use kalpa_avian3d::{
        BodyCollider, ExternalForce, ExternalImpulse, KalpaAvianPlugin, RayProbe, SpatialWorld,
    };
    use kalpa_runtime::KalpaPlugin;

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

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

    #[test]
    fn profile_avian3d_hotpaths() {
        let _guard = hotpath::HotpathGuardBuilder::new("kalpa_avian3d_profile")
            .functions_limit(0)
            .build();

        // 1. Cold BodyCollider sync (1,000 static bodies)
        {
            let mut app = build_avian_app();
            let batch: Vec<_> = (0..1_000usize)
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
            app.world_mut().spawn_batch(batch);
            hotpath::measure_block!("avian_cold_body_collider_1000", {
                app.update();
            });

            // Steady-state noop (20 frames)
            app.update();
            for _ in 0..20 {
                hotpath::measure_block!("avian_noop_steady_state_1000", {
                    app.update();
                });
            }
        }

        // 2. ExternalForce + ExternalImpulse (1,000 dynamic bodies x 10 ticks)
        {
            let mut app = build_avian_app();
            let entities: Vec<Entity> = (0..1_000usize)
                .map(|i| {
                    app.world_mut()
                        .spawn((
                            BodyCollider {
                                body_kind: 0,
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

            for _ in 0..10 {
                for &e in &entities {
                    if let Some(mut ef) = app.world_mut().get_mut::<ExternalForce>(e) {
                        ef.force = [1.0, 0.0, 0.0];
                        ef.persistent = 0;
                    }
                    if let Some(mut ei) = app.world_mut().get_mut::<ExternalImpulse>(e) {
                        ei.impulse = [0.0, 0.5, 0.0];
                    }
                }
                hotpath::measure_block!("avian_external_forces_1000_frame", {
                    app.update();
                });
            }
        }

        // 3. RayProbe sync (1,000 probes x 10 ticks)
        {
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

            for _ in 0..10 {
                hotpath::measure_block!("avian_ray_probes_1000_frame", {
                    app.update();
                });
            }
        }

        // 4. SpatialWorld::raycast (1,000 rays) & shapecast (200 casts) against 256 colliders
        {
            let mut sw = SpatialWorld::new();
            for i in 0..256usize {
                let x = (i % 16) as f32 * 4.0;
                let z = (i / 16) as f32 * 4.0;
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

            hotpath::measure_block!("avian_spatial_raycast_1000x256", {
                for i in 0..1_000usize {
                    let x = (i % 16) as f32 * 4.0;
                    let z = ((i / 16) % 16) as f32 * 4.0;
                    black_box(sw.raycast(Vec3::new(x, 10.0, z), Vec3::NEG_Y, 50.0, None));
                }
            });

            hotpath::measure_block!("avian_spatial_shapecast_200x256", {
                for i in 0..200usize {
                    let x = (i % 16) as f32 * 4.0;
                    let z = ((i / 16) % 16) as f32 * 4.0;
                    black_box(sw.shapecast(
                        1,
                        Vec4::new(0.5, 0.0, 0.0, 0.0),
                        Vec3::new(x, 10.0, z),
                        Quat::IDENTITY,
                        Vec3::NEG_Y,
                        50.0,
                        None,
                    ));
                }
            });
        }
    }
}
