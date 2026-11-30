use core::mem::{align_of, offset_of, size_of};
use core::time::Duration;

use avian3d::prelude::{
    AngularVelocity, Collider, ColliderConstructorHierarchy, CollisionEventsEnabled, ConstantForce,
    Dominance, Friction, GravityScale, LinearVelocity, PhysicsPlugins, Position, Restitution,
    RigidBody, Sensor,
};
use bevy::MinimalPlugins;
use bevy::asset::AssetPlugin;
use bevy::mesh::MeshPlugin;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use bevy::world_serialization::WorldSerializationPlugin;
use kalpa_runtime::{ExternalSetRegistry, KalpaPlugin};

use crate::sync::TestCollisionSink;
use crate::{
    AVIAN_ENTITY_EVENT_SPECS, AVIAN_LEAF_FN_SPECS, AVIAN_OPAQUE_RESOURCE_SPECS,
    AVIAN_POD_COMPONENT_SPECS, BodyCollider, CollisionEnded, CollisionHit, ExternalForce,
    ExternalImpulse, KalpaAvianPlugin, RayHit, RayProbe, RayProbeHit, SpatialWorld, avian_raycast,
    avian_shapecast, raycast, shapecast,
};

fn headless_avian_app() -> App {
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
    // Initial tick to finalize startup/manual time delta.
    app.update();
    app
}

#[test]
fn pod_layouts_and_schema_specs_match_abi() {
    assert_eq!(size_of::<LinearVelocity>(), 12);
    assert_eq!(align_of::<LinearVelocity>(), 4);
    assert_eq!(offset_of!(LinearVelocity, 0), 0);

    assert_eq!(size_of::<AngularVelocity>(), 12);
    assert_eq!(align_of::<AngularVelocity>(), 4);
    assert_eq!(offset_of!(AngularVelocity, 0), 0);

    assert_eq!(size_of::<ConstantForce>(), 12);
    assert_eq!(align_of::<ConstantForce>(), 4);
    assert_eq!(offset_of!(ConstantForce, 0), 0);

    assert_eq!(size_of::<GravityScale>(), 4);
    assert_eq!(align_of::<GravityScale>(), 4);
    assert_eq!(offset_of!(GravityScale, 0), 0);

    assert_eq!(size_of::<Dominance>(), 1);
    assert_eq!(align_of::<Dominance>(), 1);
    assert_eq!(offset_of!(Dominance, 0), 0);

    assert_eq!(size_of::<ExternalForce>(), 16);
    assert_eq!(align_of::<ExternalForce>(), 4);
    assert_eq!(size_of::<ExternalImpulse>(), 12);
    assert_eq!(align_of::<ExternalImpulse>(), 4);
    assert_eq!(size_of::<BodyCollider>(), 32);
    assert_eq!(align_of::<BodyCollider>(), 4);
    assert_eq!(size_of::<RayProbe>(), 32);
    assert_eq!(align_of::<RayProbe>(), 4);
    assert_eq!(size_of::<RayProbeHit>(), 24);
    assert_eq!(align_of::<RayProbeHit>(), 8);
    assert_eq!(size_of::<CollisionHit>(), 24);
    assert_eq!(align_of::<CollisionHit>(), 8);
    assert_eq!(size_of::<CollisionEnded>(), 24);
    assert_eq!(align_of::<CollisionEnded>(), 8);

    assert_eq!(AVIAN_POD_COMPONENT_SPECS.len(), 10);
    assert_eq!(AVIAN_OPAQUE_RESOURCE_SPECS.len(), 1);
    assert_eq!(AVIAN_ENTITY_EVENT_SPECS.len(), 2);
    assert_eq!(AVIAN_LEAF_FN_SPECS.len(), 2);
    assert!(!(AVIAN_LEAF_FN_SPECS[0].ptr)().is_null());
    assert!(!(AVIAN_LEAF_FN_SPECS[1].ptr)().is_null());
}

#[test]
fn plugin_installation_is_idempotent_and_registers_external_sets() {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin::default(),
        WorldSerializationPlugin,
        MeshPlugin,
        PhysicsPlugins::default(),
        KalpaPlugin::default(),
        KalpaAvianPlugin,
        KalpaAvianPlugin,
    ));
    app.update();

    let registry = app.world().resource::<ExternalSetRegistry>();
    assert!(
        registry
            .get("FixedPostUpdate", "avian::PhysicsSystems")
            .is_some()
    );
    assert!(registry.get("FixedPostUpdate", "PhysicsUpdate").is_some());
    assert!(app.world().contains_resource::<SpatialWorld>());
}

#[test]
fn body_collider_syncs_all_body_and_shape_kinds_and_toggles_sensor() {
    let mut app = headless_avian_app();

    let e_cuboid = app
        .world_mut()
        .spawn(BodyCollider {
            body_kind: 0,
            shape_kind: 0,
            sensor: 1,
            friction: 0.8,
            restitution: 0.4,
            dims: [2.0, 3.0, 4.0, 0.0],
            ..Default::default()
        })
        .id();
    let e_sphere = app
        .world_mut()
        .spawn(BodyCollider {
            body_kind: 1,
            shape_kind: 1,
            sensor: 0,
            dims: [0.75, 0.0, 0.0, 0.0],
            ..Default::default()
        })
        .id();
    let e_capsule = app
        .world_mut()
        .spawn(BodyCollider {
            body_kind: 2,
            shape_kind: 2,
            dims: [0.4, 1.2, 0.0, 0.0],
            ..Default::default()
        })
        .id();
    let e_cyl = app
        .world_mut()
        .spawn(BodyCollider {
            body_kind: 0,
            shape_kind: 3,
            dims: [0.5, 2.0, 0.0, 0.0],
            ..Default::default()
        })
        .id();
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::from(Cuboid::default()));
    let scene_child = app.world_mut().spawn(Mesh3d(mesh)).id();
    let e_scene = app
        .world_mut()
        .spawn(BodyCollider {
            body_kind: 1,
            shape_kind: 4,
            ..Default::default()
        })
        .add_child(scene_child)
        .id();

    app.update();

    let w = app.world();
    assert_eq!(w.get::<RigidBody>(e_cuboid), Some(&RigidBody::Dynamic));
    assert!(w.get::<Collider>(e_cuboid).is_some());
    assert!(w.get::<Sensor>(e_cuboid).is_some());
    assert!(w.get::<CollisionEventsEnabled>(e_cuboid).is_some());
    assert_eq!(
        w.get::<Friction>(e_cuboid).map(|f| f.dynamic_coefficient),
        Some(0.8)
    );
    assert_eq!(
        w.get::<Restitution>(e_cuboid).map(|r| r.coefficient),
        Some(0.4)
    );

    assert_eq!(w.get::<RigidBody>(e_sphere), Some(&RigidBody::Static));
    assert!(w.get::<Collider>(e_sphere).is_some());
    assert!(w.get::<Sensor>(e_sphere).is_none());

    assert_eq!(w.get::<RigidBody>(e_capsule), Some(&RigidBody::Kinematic));
    assert!(w.get::<Collider>(e_capsule).is_some());

    assert_eq!(w.get::<RigidBody>(e_cyl), Some(&RigidBody::Dynamic));
    assert!(w.get::<Collider>(e_cyl).is_some());

    assert_eq!(w.get::<RigidBody>(e_scene), Some(&RigidBody::Static));
    // Note: Avian's `ColliderConstructorHierarchy` system processes descendants with `Mesh3d`
    // and removes the constructor component; verify child got a `Collider` and self did not.
    assert!(w.get::<Collider>(e_scene).is_none());
    assert!(w.get::<Collider>(scene_child).is_some());

    // Mutate sensor off on `e_cuboid` and verify `Sensor` is removed in `PreUpdate`.
    if let Some(mut bc) = app.world_mut().get_mut::<BodyCollider>(e_cuboid) {
        bc.sensor = 0;
        bc.body_kind = 1;
    }
    // Mutate `e_scene` to convex hull (5) then back to cuboid (0).
    if let Some(mut bc) = app.world_mut().get_mut::<BodyCollider>(e_scene) {
        bc.shape_kind = 5;
    }
    app.update();

    assert!(app.world().get::<Sensor>(e_cuboid).is_none());
    assert_eq!(
        app.world().get::<RigidBody>(e_cuboid),
        Some(&RigidBody::Static)
    );
    assert!(
        app.world()
            .get::<ColliderConstructorHierarchy>(e_scene)
            .is_none()
    );

    if let Some(mut bc) = app.world_mut().get_mut::<BodyCollider>(e_scene) {
        bc.shape_kind = 0;
    }
    app.update();
    assert!(app.world().get::<Collider>(e_scene).is_some());
}

#[test]
fn gravity_integration_moves_dynamic_body_and_respects_gravity_scale() {
    let mut app = headless_avian_app();

    let falling = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            Transform::from_xyz(0.0, 10.0, 0.0),
        ))
        .id();

    let floating = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            GravityScale(0.0),
            Transform::from_xyz(3.0, 10.0, 0.0),
        ))
        .id();

    for _ in 0..15 {
        app.update();
    }

    let falling_tf = app.world().get::<Transform>(falling).expect("Transform");
    let falling_vel = app
        .world()
        .get::<LinearVelocity>(falling)
        .expect("LinearVelocity");
    assert!(
        falling_tf.translation.y < 9.9,
        "expected falling body to drop, got y={}",
        falling_tf.translation.y
    );
    assert!(falling_vel.y < -0.5);

    let floating_tf = app.world().get::<Transform>(floating).expect("Transform");
    assert!((floating_tf.translation.y - 10.0).abs() < 1e-4);
}

#[test]
fn external_force_and_impulse_apply_and_clear_non_persistent() {
    let mut app = headless_avian_app();

    let impulse_body = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            GravityScale(0.0),
            ExternalImpulse {
                impulse: [5.0, 0.0, 0.0],
            },
            Transform::default(),
        ))
        .id();

    let oneshot_force_body = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            GravityScale(0.0),
            ExternalForce {
                force: [0.0, 20.0, 0.0],
                persistent: 0,
                _pad: [0; 3],
            },
            Transform::from_xyz(5.0, 0.0, 0.0),
        ))
        .id();

    let persistent_force_body = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            GravityScale(0.0),
            ExternalForce {
                force: [0.0, 20.0, 0.0],
                persistent: 1,
                _pad: [0; 3],
            },
            Transform::from_xyz(10.0, 0.0, 0.0),
        ))
        .id();

    app.update();
    app.update();

    let imp = app
        .world()
        .get::<ExternalImpulse>(impulse_body)
        .expect("ExternalImpulse");
    assert_eq!(imp.impulse, [0.0; 3]);
    let imp_vx = app
        .world()
        .get::<LinearVelocity>(impulse_body)
        .expect("LinearVelocity")
        .x;
    assert!(imp_vx > 0.1, "expected positive vx from impulse, got {imp_vx}");

    let oneshot_ef = app
        .world()
        .get::<ExternalForce>(oneshot_force_body)
        .expect("ExternalForce");
    assert_eq!(oneshot_ef.force, [0.0; 3]);
    let oneshot_vy_1 = app
        .world()
        .get::<LinearVelocity>(oneshot_force_body)
        .expect("LinearVelocity")
        .y;
    assert!(oneshot_vy_1 > 0.0);

    let persist_vy_1 = app
        .world()
        .get::<LinearVelocity>(persistent_force_body)
        .expect("LinearVelocity")
        .y;

    for _ in 0..5 {
        app.update();
    }

    let oneshot_vy_2 = app
        .world()
        .get::<LinearVelocity>(oneshot_force_body)
        .expect("LinearVelocity")
        .y;
    assert!(
        (oneshot_vy_2 - oneshot_vy_1).abs() < 1e-4,
        "non-persistent force should not keep accelerating"
    );

    let persist_ef = app
        .world()
        .get::<ExternalForce>(persistent_force_body)
        .expect("ExternalForce");
    assert_eq!(persist_ef.force, [0.0, 20.0, 0.0]);
    let persist_vy_2 = app
        .world()
        .get::<LinearVelocity>(persistent_force_body)
        .expect("LinearVelocity")
        .y;
    assert!(persist_vy_2 > persist_vy_1 * 2.0);
}

#[test]
fn ray_probe_hits_floor_and_ignores_self() {
    let mut app = headless_avian_app();

    let floor = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 1,
                shape_kind: 0,
                dims: [20.0, 1.0, 20.0, 0.0],
                ..Default::default()
            },
            Transform::from_xyz(0.0, -0.5, 0.0),
        ))
        .id();

    let probe_entity = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            GravityScale(0.0),
            RayProbe {
                origin_offset: [0.0, 0.0, 0.0],
                dir: [0.0, -1.0, 0.0],
                max_toi: 20.0,
                solid: 1,
                _pad: [0; 3],
            },
            Transform::from_xyz(0.0, 5.0, 0.0),
        ))
        .id();

    app.update();
    app.update();

    let hit = app
        .world()
        .get::<RayProbeHit>(probe_entity)
        .expect("RayProbeHit");
    assert_eq!(hit.entity, floor.to_bits());
    assert!((hit.toi - 5.0).abs() < 0.05, "expected toi ~5.0, got {}", hit.toi);
    assert!((hit.normal[1] - 1.0).abs() < 1e-3);

    // Pointing upward should miss (`entity == 0`).
    if let Some(mut probe) = app.world_mut().get_mut::<RayProbe>(probe_entity) {
        probe.dir = [0.0, 1.0, 0.0];
    }
    app.update();

    let miss = app
        .world()
        .get::<RayProbeHit>(probe_entity)
        .expect("RayProbeHit");
    assert_eq!(miss.entity, 0);
}

#[test]
fn spatial_world_raycast_and_shapecast_and_c_abi_leaves() {
    let mut app = headless_avian_app();

    let wall = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 1,
                shape_kind: 0,
                dims: [2.0, 4.0, 4.0, 0.0],
                ..Default::default()
            },
            Transform::from_xyz(6.0, 0.0, 0.0),
        ))
        .id();

    let self_body = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            GravityScale(0.0),
            Transform::from_xyz(0.0, 0.0, 0.0),
        ))
        .id();

    app.update();
    app.update();

    let sw = app.world().resource::<SpatialWorld>();
    assert_eq!(sw.len(), 2);

    // Safe Rust helper `raycast` excluding `self_body` hits `wall` at x = 5.0 (center 6.0, half-width 1.0).
    let hit = raycast(sw, Vec3::ZERO, Vec3::X, 20.0, Some(self_body));
    assert_ne!(hit.entity, 0, "expected wall hit");
    assert_eq!(hit.entity, wall.to_bits());
    assert!((hit.toi - 5.0).abs() < 1e-3, "got toi {}", hit.toi);
    assert!((hit.normal[0] + 1.0).abs() < 1e-3);

    // Direct C-ABI leaf `avian_raycast` writes the identical hit into `out: &mut RayHit`.
    let mut c_hit = RayHit::default();
    avian_raycast(
        sw,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        20.0,
        self_body.to_bits(),
        &mut c_hit,
    );
    assert_eq!(c_hit, hit);

    // Miss resets `out.entity == 0`.
    avian_raycast(
        sw,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        20.0,
        self_body.to_bits(),
        &mut c_hit,
    );
    assert_eq!(c_hit.entity, 0);

    // Sphere shapecast (radius 0.5) from x=0 along +X should impact wall (x=5.0) at toi=4.5.
    let shape_hit = shapecast(
        sw,
        1,
        Vec4::new(0.5, 0.0, 0.0, 0.0),
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::X,
        20.0,
        Some(self_body),
    );
    assert_ne!(shape_hit.entity, 0, "expected shapecast hit");
    assert_eq!(shape_hit.entity, wall.to_bits());
    assert!((shape_hit.toi - 4.5).abs() < 1e-2, "got toi {}", shape_hit.toi);

    // Direct C-ABI leaf `avian_shapecast` matches safe `shapecast`.
    let mut c_shape_hit = RayHit::default();
    avian_shapecast(
        sw,
        1,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        20.0,
        self_body.to_bits(),
        &mut c_shape_hit,
    );
    assert_eq!(c_shape_hit, shape_hit);
}

#[test]
fn collision_start_and_end_forward_to_collision_hit_and_ended() {
    let mut app = headless_avian_app();
    app.init_resource::<TestCollisionSink>();

    let floor = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 1,
                shape_kind: 0,
                dims: [10.0, 1.0, 10.0, 0.0],
                ..Default::default()
            },
            Transform::from_xyz(0.0, -0.5, 0.0),
        ))
        .id();

    let ball = app
        .world_mut()
        .spawn((
            BodyCollider {
                body_kind: 0,
                shape_kind: 1,
                dims: [0.5, 0.0, 0.0, 0.0],
                ..Default::default()
            },
            Transform::from_xyz(0.0, 1.0, 0.0),
        ))
        .id();

    for _ in 0..45 {
        app.update();
        if !app.world().resource::<TestCollisionSink>().started.is_empty() {
            break;
        }
    }

    let sink = app.world().resource::<TestCollisionSink>();
    let ball_hit = sink
        .started
        .iter()
        .find(|(target, payload)| *target == ball && payload.other == floor.to_bits())
        .map(|(_, p)| *p);
    let hit = ball_hit.expect("expected CollisionHit event for ball hitting floor");
    assert!(hit.normal[1].abs() > 0.9, "expected vertical normal, got {:?}", hit.normal);
    assert!(hit.impulse >= 0.0);

    // Move the ball far above the floor and stop velocity so `CollisionEnd` fires.
    if let Some(mut pos) = app.world_mut().get_mut::<Position>(ball) {
        pos.0 = Vec3::new(0.0, 20.0, 0.0);
    }
    if let Some(mut tf) = app.world_mut().get_mut::<Transform>(ball) {
        tf.translation = Vec3::new(0.0, 20.0, 0.0);
    }
    if let Some(mut vel) = app.world_mut().get_mut::<LinearVelocity>(ball) {
        vel.0 = Vec3::ZERO;
    }

    for _ in 0..10 {
        app.update();
        if !app.world().resource::<TestCollisionSink>().ended.is_empty() {
            break;
        }
    }

    let sink = app.world().resource::<TestCollisionSink>();
    let ended = sink
        .ended
        .iter()
        .find(|(target, payload)| *target == ball && payload.other == floor.to_bits())
        .map(|(_, p)| *p);
    assert_eq!(
        ended,
        Some(CollisionEnded {
            other: floor.to_bits(),
            normal: [0.0; 3],
            impulse: 0.0,
        })
    );
}

#[test]
fn non_finite_inputs_are_safely_ignored() {
    let mut sw = SpatialWorld::new();
    sw.push(
        Entity::from_bits(42),
        Vec3::ZERO,
        Quat::IDENTITY,
        Collider::sphere(1.0),
    );

    let mut out = RayHit {
        entity: 999,
        toi: 1.0,
        normal: [1.0, 0.0, 0.0],
    };
    avian_raycast(&sw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0, &mut out);
    assert_eq!(out.entity, 0);

    avian_raycast(&sw, f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0, &mut out);
    assert_eq!(out.entity, 0);

    avian_shapecast(
        &sw,
        1,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        10.0,
        0,
        &mut out,
    );
    assert_eq!(out.entity, 0);
}
