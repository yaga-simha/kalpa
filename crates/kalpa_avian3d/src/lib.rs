#![forbid(unsafe_code)]
//! UI-free Avian 3D `0.8.0` physics bridge for Kalpa + Kratu.
//!
//! # Intent
//!
//! Expose Avian `0.8.0` rigid-body dynamics, colliders, forces/impulses, spatial queries, and
//! collision events to Kratu JIT scripts, native `.cdylib` guest modules, and standalone Bevy Rust
//! apps through zero-copy POD components, an opaque [`SpatialWorld`] snapshot resource, and pure
//! safe C-ABI leaf functions—while keeping `#![forbid(unsafe_code)]` and zero UI crate deps.
//!
//! # How It Delivers
//!
//! - **Zero-copy native Avian POD components:** Verifies exact `offset_of!`, size, and alignment
//!   of [`LinearVelocity`] (`12 B`), [`AngularVelocity`] (`12 B`), [`ConstantForce`] (`12 B`),
//!   [`GravityScale`] (`4 B`), and [`Dominance`] (`1 B`).
//! - **One-shot & persistent force wrappers:** [`ExternalForce`] (`16 B`) and [`ExternalImpulse`]
//!   (`12 B`) sync into Avian's `Forces` query item before `PhysicsSystems::StepSimulation`,
//!   automatically clearing non-persistent forces and impulses after application.
//! - **Declarative [`BodyCollider`] (`32 B`):** `Changed<BodyCollider>` in `PreUpdate` synchronizes
//!   `RigidBody`, `Collider` (or `ColliderConstructorHierarchy` for scenes), `Sensor`, `Friction`,
//!   `Restitution`, and `CollisionEventsEnabled`.
//! - **Dual-mode spatial queries:**
//!   1. Declarative [`RayProbe`] (`32 B`) -> [`RayProbeHit`] (`24 B`, `entity == 0` is `None`).
//!   2. Imperative [`SpatialWorld`] opaque resource + [`avian_raycast`] / [`avian_shapecast`]
//!      direct-linked `extern "C"` leaf functions (plus safe [`raycast`] / [`shapecast`] helpers).
//! - **Collision observers:** Global Bevy observers on `CollisionStart` / `CollisionEnd` construct
//!   [`CollisionHit`] / [`CollisionEnded`] (`32 B`) [`EntityEvent`] payloads for Kratu and native Bevy dispatch.

mod plugin;
mod spatial;
mod sync;

#[cfg(test)]
mod tests;

use core::mem::{align_of, offset_of, size_of};

pub use avian3d::prelude::{
    AngularVelocity, ConstantForce, Dominance, GravityScale, LinearVelocity,
};
use bevy_ecs::prelude::{Component, Entity, EntityEvent};

pub use plugin::{
    AVIAN_ENTITY_EVENT_SPECS, AVIAN_LEAF_FN_SPECS, AVIAN_OPAQUE_RESOURCE_SPECS,
    AVIAN_POD_COMPONENT_SPECS, AvianEntityEventSpec, AvianFieldSpec, AvianLeafFnSpec,
    AvianLeafParamSpec, AvianOpaqueResourceSpec, AvianPodComponentSpec, KalpaAvianPlugin,
};
pub use spatial::{
    SpatialColliderEntry, SpatialWorld, avian_raycast, avian_shapecast, raycast, shapecast,
};

/// Compile-time POD layout guard ensuring C-ABI parity with Kratu JIT and native `.cdylib` guests.
macro_rules! assert_pod_layout {
    ($($ty:ty => ($size:expr, $align:expr) $([ $($field:tt = $off:expr),* $(,)? ])?),* $(,)?) => {
        const _: () = {
            $(
                assert!(size_of::<$ty>() == $size);
                assert!(align_of::<$ty>() == $align);
                $($(assert!(offset_of!($ty, $field) == $off);)*)?
            )*
        };
    };
}

/// POD external force component (`16 B`, align `4`) synced into Avian's `Forces` query item.
///
/// When `persistent == 0`, `force` is cleared to `[0.0; 3]` immediately after being applied to
/// the dynamic rigid body before `PhysicsSystems::StepSimulation`. When `persistent != 0`, the
/// force continues applying every fixed physics step until modified or removed.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct ExternalForce {
    /// World-space force vector in Newtons (`[fx, fy, fz]`).
    pub force: [f32; 3],
    /// Non-zero keeps applying `force` every fixed step; `0` clears `force` after one application.
    pub persistent: u8,
    /// Explicit zero padding keeping total size `16 B` and alignment `4`.
    pub _pad: [u8; 3],
}

/// POD one-shot linear impulse component (`12 B`, align `4`) synced into Avian's `Forces` query item.
///
/// Applied once before `PhysicsSystems::StepSimulation` via `apply_linear_impulse` and
/// automatically cleared to `[0.0; 3]` immediately afterwards.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct ExternalImpulse {
    /// World-space linear impulse vector in `N*s` (`[ix, iy, iz]`).
    pub impulse: [f32; 3],
}

/// Declarative POD rigid-body + collider + physics-material descriptor (`32 B`, align `4`).
///
/// Any entity spawned with or mutating `BodyCollider` is synchronized on `Changed<BodyCollider>`
/// in `PreUpdate` to Avian's `RigidBody`, `Collider` (or `ColliderConstructorHierarchy` for
/// scene shapes), `Sensor`, `Friction`, `Restitution`, and `CollisionEventsEnabled`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct BodyCollider {
    /// Body dynamics mode: `0 = Dynamic`, `1 = Static`, `2 = Kinematic`.
    pub body_kind: u8,
    /// Collider shape kind:
    /// `0 = Cuboid` (`dims = [x_len, y_len, z_len, _]`),
    /// `1 = Sphere` (`dims = [radius, _, _, _]`),
    /// `2 = Capsule` (`dims = [radius, length, _, _]`),
    /// `3 = Cylinder` (`dims = [radius, height, _, _]`),
    /// `4 = SceneTrimesh`,
    /// `5 = SceneConvexHull`.
    pub shape_kind: u8,
    /// Sensor flag: `0 = solid collider`, non-zero (`1`) = `Sensor`.
    pub sensor: u8,
    /// Explicit zero padding keeping `friction` 4-byte aligned.
    pub _pad: u8,
    /// Dynamic & static friction coefficient (default `0.5`).
    pub friction: f32,
    /// Restitution (bounciness) coefficient in `0.0..=1.0` (default `0.0`).
    pub restitution: f32,
    /// Shape dimension parameters interpreted according to `shape_kind`.
    pub dims: [f32; 4],
    /// Explicit zero trailing padding keeping total size `32 B`.
    pub _pad2: u32,
}

impl Default for BodyCollider {
    fn default() -> Self {
        Self {
            body_kind: 0,
            shape_kind: 0,
            sensor: 0,
            _pad: 0,
            friction: 0.5,
            restitution: 0.0,
            dims: [1.0, 1.0, 1.0, 0.0],
            _pad2: 0,
        }
    }
}

/// Declarative POD raycast probe component (`32 B`, align `4`).
///
/// Evaluated every fixed physics step after `PhysicsSystems::Last` using Avian's `SpatialQuery`
/// (excluding the probe's own entity) and written into the companion [`RayProbeHit`] component.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[require(RayProbeHit)]
pub struct RayProbe {
    /// Local ray origin offset relative to the entity's position & orientation.
    pub origin_offset: [f32; 3],
    /// Local ray direction vector (rotated by the entity's orientation and normalized).
    pub dir: [f32; 3],
    /// Maximum ray travel distance (`<= 0.0` produces a miss).
    pub max_toi: f32,
    /// Non-zero treats colliders as solid (`toi = 0.0` if origin starts inside); `0` treats hollow.
    pub solid: u8,
    /// Explicit zero padding keeping total size `32 B`.
    pub _pad: [u8; 3],
}

impl Default for RayProbe {
    fn default() -> Self {
        Self {
            origin_offset: [0.0, 0.0, 0.0],
            dir: [0.0, -1.0, 0.0],
            max_toi: 100.0,
            solid: 1,
            _pad: [0; 3],
        }
    }
}

/// POD raycast / shapecast hit result (`24 B`, align `8`).
///
/// Used both as the companion result component updated by [`RayProbe`] and as the return payload
/// written by [`avian_raycast`] / [`avian_shapecast`]. `entity == 0` is the `None` niche.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct RayProbeHit {
    /// Raw Bevy `Entity::to_bits()` of the hit collider entity (`0` indicates no hit / `None`).
    pub entity: u64,
    /// Distance (time of impact) from ray/shape origin to the hit point.
    pub toi: f32,
    /// World-space surface normal at the impact point.
    pub normal: [f32; 3],
}

/// Canonical alias for [`RayProbeHit`] (`24 B`, align `8`; `entity == 0` is `None`).
pub type RayHit = RayProbeHit;

/// POD entity-targeted collision start event payload (`32 B`, align `8`).
///
/// Forwarded from Avian `0.8.0`'s `CollisionStart` observer both into Kratu's `"CollisionHit"`
/// entity event and as a native Bevy [`EntityEvent`].
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq)]
#[entity_event(propagate, auto_propagate)]
pub struct CollisionHit {
    /// Target entity whose [`BodyCollider`] received the collision start.
    #[event_target]
    pub entity: Entity,
    /// Raw Bevy `Entity::to_bits()` of the other colliding entity.
    pub other: u64,
    /// World-space contact normal pointing from the target collider toward `other` (or zero if
    /// no contact manifold was present, e.g. sensors without manifolds).
    pub normal: [f32; 3],
    /// Sum of normal impulse magnitudes applied across contact manifolds (`0.0` for sensors).
    pub impulse: f32,
}

impl Default for CollisionHit {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            other: 0,
            normal: [0.0; 3],
            impulse: 0.0,
        }
    }
}

/// POD entity-targeted collision end event payload (`32 B`, align `8`).
///
/// Forwarded from Avian `0.8.0`'s `CollisionEnd` observer both into Kratu's `"CollisionEnded"`
/// entity event and as a distinct native Bevy [`EntityEvent`] with zeroed `normal` and `impulse`.
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq)]
#[entity_event(propagate, auto_propagate)]
pub struct CollisionEnded {
    /// Target entity whose [`BodyCollider`] ended contact.
    #[event_target]
    pub entity: Entity,
    /// Raw Bevy `Entity::to_bits()` of the other colliding entity.
    pub other: u64,
    /// Zeroed contact normal (`[0.0; 3]`) matching [`CollisionHit`]'s POD layout.
    pub normal: [f32; 3],
    /// Zeroed impulse (`0.0`) matching [`CollisionHit`]'s POD layout.
    pub impulse: f32,
}

impl Default for CollisionEnded {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            other: 0,
            normal: [0.0; 3],
            impulse: 0.0,
        }
    }
}

// Compile-time verification of native Avian 0.8.0 POD layouts and kalpa_avian3d wire layouts.
assert_pod_layout!(
    LinearVelocity  => (12, 4) [0 = 0],
    AngularVelocity => (12, 4) [0 = 0],
    ConstantForce   => (12, 4) [0 = 0],
    GravityScale    => (4,  4) [0 = 0],
    Dominance       => (1,  1) [0 = 0],
    ExternalForce   => (16, 4) [force = 0, persistent = 12, _pad = 13],
    ExternalImpulse => (12, 4) [impulse = 0],
    BodyCollider    => (32, 4) [
        body_kind = 0,
        shape_kind = 1,
        sensor = 2,
        _pad = 3,
        friction = 4,
        restitution = 8,
        dims = 12,
        _pad2 = 28,
    ],
    RayProbe        => (32, 4) [origin_offset = 0, dir = 12, max_toi = 24, solid = 28, _pad = 29],
    RayProbeHit     => (24, 8) [entity = 0, toi = 8, normal = 12],
    CollisionHit    => (32, 8) [entity = 0, other = 8, normal = 16, impulse = 28],
    CollisionEnded  => (32, 8) [entity = 0, other = 8, normal = 16, impulse = 28],
);
