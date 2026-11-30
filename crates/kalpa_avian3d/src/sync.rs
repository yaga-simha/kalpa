//! ECS synchronization systems and collision observers bridging POD components to Avian `0.8.0`.

use avian3d::prelude::{
    Collider, ColliderConstructor, ColliderConstructorHierarchy, CollisionEnd,
    CollisionEventsEnabled, CollisionStart, Collisions, Forces, Friction, Restitution, RigidBody,
    Sensor, WriteRigidBodyForces,
};
use bevy_ecs::prelude::{
    Changed, Commands, Entity, Has, On, Or, Query, With, World,
};
use bevy_math::Vec3;

use crate::{BodyCollider, CollisionEnded, CollisionHit, ExternalForce, ExternalImpulse};

/// Test-only sink capturing forwarded `(target, payload)` pairs from `on_collision_start` /
/// `on_collision_end` before `KalpaWorldExt::trigger_kalpa_entity_event` is wired in Phase 2.
#[cfg(test)]
#[derive(bevy_ecs::prelude::Resource, Default, Debug)]
pub(crate) struct TestCollisionSink {
    pub started: Vec<(Entity, CollisionHit)>,
    pub ended: Vec<(Entity, CollisionEnded)>,
}

/// Returns `val` if finite and strictly positive; otherwise falls back to `default`.
#[inline]
pub(crate) fn pos_dim(val: f32, default: f32) -> f32 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        default
    }
}

/// Builds a primitive Avian [`Collider`] from `shape_kind` (`0..=3`) and `dims`.
pub(crate) fn build_primitive_collider(shape_kind: u8, dims: [f32; 4]) -> Collider {
    match shape_kind {
        1 => Collider::sphere(pos_dim(dims[0], 0.5)),
        2 => Collider::capsule(pos_dim(dims[0], 0.5), pos_dim(dims[1], 1.0)),
        3 => Collider::cylinder(pos_dim(dims[0], 0.5), pos_dim(dims[1], 1.0)),
        _ => Collider::cuboid(
            pos_dim(dims[0], 1.0),
            pos_dim(dims[1], 1.0),
            pos_dim(dims[2], 1.0),
        ),
    }
}

/// Synchronizes `Changed<BodyCollider>` in `PreUpdate` into Avian's `RigidBody`, `Collider` (or
/// `ColliderConstructorHierarchy` for scene meshes), `Sensor`, `Friction`, `Restitution`, and
/// `CollisionEventsEnabled`.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_body_colliders(
    mut commands: Commands,
    query: Query<
        (
            Entity,
            &BodyCollider,
            Has<Sensor>,
            Has<Collider>,
            Has<ColliderConstructorHierarchy>,
            Has<CollisionEventsEnabled>,
        ),
        Changed<BodyCollider>,
    >,
) {
    for (entity, bc, has_sensor, has_collider, has_hierarchy, has_events_enabled) in &query {
        let rb = match bc.body_kind {
            1 => RigidBody::Static,
            2 => RigidBody::Kinematic,
            _ => RigidBody::Dynamic,
        };
        let friction = Friction::new(if bc.friction.is_finite() {
            bc.friction.max(0.0)
        } else {
            0.5
        });
        let restitution = Restitution::new(if bc.restitution.is_finite() {
            bc.restitution.max(0.0)
        } else {
            0.0
        });

        let mut ecmd = commands.entity(entity);
        if !has_events_enabled {
            ecmd.insert(CollisionEventsEnabled);
        }
        match bc.shape_kind {
            4 => {
                ecmd.insert((
                    rb,
                    ColliderConstructorHierarchy::new(ColliderConstructor::TrimeshFromMesh),
                    friction,
                    restitution,
                ));
                if has_collider {
                    ecmd.remove::<Collider>();
                }
            }
            5 => {
                ecmd.insert((
                    rb,
                    ColliderConstructorHierarchy::new(ColliderConstructor::ConvexHullFromMesh),
                    friction,
                    restitution,
                ));
                if has_collider {
                    ecmd.remove::<Collider>();
                }
            }
            _ => {
                ecmd.insert((
                    rb,
                    build_primitive_collider(bc.shape_kind, bc.dims),
                    friction,
                    restitution,
                ));
                if has_hierarchy {
                    ecmd.remove::<ColliderConstructorHierarchy>();
                }
            }
        }

        if bc.sensor != 0 {
            if !has_sensor {
                ecmd.insert(Sensor);
            }
        } else if has_sensor {
            ecmd.remove::<Sensor>();
        }
    }
}

/// Applies [`ExternalForce`] and [`ExternalImpulse`] into Avian's [`Forces`] query item before
/// `PhysicsSystems::StepSimulation`, clearing non-persistent forces and impulses afterwards.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_external_forces(
    mut query: Query<
        (
            Forces,
            Option<&mut ExternalForce>,
            Option<&mut ExternalImpulse>,
        ),
        Or<(With<ExternalForce>, With<ExternalImpulse>)>,
    >,
) {
    for (mut forces, ext_force, ext_impulse) in &mut query {
        if let Some(mut ef) = ext_force {
            let f = Vec3::from_array(ef.force);
            if f.is_finite() && f != Vec3::ZERO {
                forces.apply_force(f);
            }
            if ef.persistent == 0 && ef.force != [0.0; 3] {
                ef.force = [0.0; 3];
            }
        }

        if let Some(mut ei) = ext_impulse {
            let imp = Vec3::from_array(ei.impulse);
            if imp.is_finite() && imp != Vec3::ZERO {
                forces.apply_linear_impulse(imp);
            }
            if ei.impulse != [0.0; 3] {
                ei.impulse = [0.0; 3];
            }
        }
    }
}

/// Computes the `(target, CollisionHit)` pair for an Avian `CollisionStart` trigger.
#[inline]
pub(crate) fn build_collision_hit(
    event: &CollisionStart,
    collisions: &Collisions,
) -> (Entity, CollisionHit) {
    let target = event.collider1;
    let other = event.collider2;

    let (normal, impulse) = if let Some(pair) = collisions.get(target, other) {
        let raw_normal = pair
            .manifolds
            .first()
            .map(|m| m.normal)
            .unwrap_or(Vec3::ZERO);
        let oriented_normal = if pair.collider1 == target {
            raw_normal
        } else {
            -raw_normal
        };
        (
            oriented_normal.to_array(),
            pair.total_normal_impulse_magnitude(),
        )
    } else {
        ([0.0; 3], 0.0)
    };

    (
        target,
        CollisionHit {
            other: other.to_bits(),
            normal,
            impulse,
        },
    )
}

/// Computes the `(target, CollisionEnded)` pair for an Avian `CollisionEnd` trigger.
#[inline]
pub(crate) fn build_collision_ended(event: &CollisionEnd) -> (Entity, CollisionEnded) {
    (
        event.collider1,
        CollisionEnded {
            other: event.collider2.to_bits(),
            normal: [0.0; 3],
            impulse: 0.0,
        },
    )
}

/// Global observer forwarding Avian `CollisionStart` into Kratu `"CollisionHit"` entity events.
pub(crate) fn on_collision_start(
    event: On<CollisionStart>,
    collisions: Collisions,
    mut commands: Commands,
) {
    let (target, payload) = build_collision_hit(&event, &collisions);
    commands.queue(move |world: &mut World| {
        #[cfg(test)]
        if let Some(mut sink) = world.get_resource_mut::<TestCollisionSink>() {
            sink.started.push((target, payload));
        }
        kalpa_runtime::KalpaWorldExt::trigger_kalpa_entity_event(
            world,
            "CollisionHit",
            target,
            &payload,
        );
    });
}

/// Global observer forwarding Avian `CollisionEnd` into Kratu `"CollisionEnded"` entity events.
pub(crate) fn on_collision_end(event: On<CollisionEnd>, mut commands: Commands) {
    let (target, payload) = build_collision_ended(&event);
    commands.queue(move |world: &mut World| {
        #[cfg(test)]
        if let Some(mut sink) = world.get_resource_mut::<TestCollisionSink>() {
            sink.ended.push((target, payload));
        }
        kalpa_runtime::KalpaWorldExt::trigger_kalpa_entity_event(
            world,
            "CollisionEnded",
            target,
            &payload,
        );
    });
}
