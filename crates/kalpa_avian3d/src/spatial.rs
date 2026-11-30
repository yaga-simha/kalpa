//! Dual-mode spatial queries: declarative [`RayProbe`] -> [`RayProbeHit`] and imperative
//! [`SpatialWorld`] opaque resource with direct-linked `extern "C"` leaf functions.

use avian3d::parry::math::Pose3;
use avian3d::parry::query::{ShapeCastOptions, cast_shapes};
use avian3d::prelude::{
    Collider, ColliderDisabled, Position, Rotation, SpatialQuery, SpatialQueryFilter,
};
use bevy_ecs::prelude::{Entity, Query, ResMut, Resource, Without};
use bevy_math::{Dir3, Quat, Vec3, Vec4};
use bevy_transform::prelude::{GlobalTransform, Transform};

use crate::sync::build_primitive_collider;
use crate::{RayHit, RayProbe, RayProbeHit};

/// Snapshot entry for one active collider stored inside [`SpatialWorld`].
#[derive(Clone, Debug)]
pub struct SpatialColliderEntry {
    /// Owning collider entity.
    pub entity: Entity,
    /// World-space collider position at snapshot time.
    pub pos: Vec3,
    /// World-space collider orientation at snapshot time.
    pub rot: Quat,
    /// Shared Avian/Parry collider shape handle (`Arc`-backed cheap clone).
    pub collider: Collider,
}

/// Opaque host resource storing a snapshot of active colliders updated after
/// `PhysicsSystems::StepSimulation` (and `TransformSystems::Propagate`).
///
/// Exposed to Kratu scripts as an `extern opaque resource` (`COMP_FLAG_OPAQUE_RES`) passed into
/// [`avian_raycast`] and [`avian_shapecast`] with zero `unsafe` in `kalpa_avian3d`.
#[derive(Resource, Default, Clone, Debug)]
pub struct SpatialWorld {
    colliders: Vec<SpatialColliderEntry>,
}

impl SpatialWorld {
    /// Creates an empty [`SpatialWorld`] snapshot.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all collider entries while preserving allocated backing storage.
    pub fn clear(&mut self) {
        self.colliders.clear();
    }

    /// Appends a collider entry to the snapshot.
    pub fn push(&mut self, entity: Entity, pos: Vec3, rot: Quat, collider: Collider) {
        self.colliders.push(SpatialColliderEntry {
            entity,
            pos,
            rot,
            collider,
        });
    }

    /// Returns a slice of all snapshotted collider entries.
    pub fn entries(&self) -> &[SpatialColliderEntry] {
        &self.colliders
    }

    /// Number of active colliders currently in the snapshot.
    pub fn len(&self) -> usize {
        self.colliders.len()
    }

    /// Returns `true` when no colliders are stored in the snapshot.
    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty()
    }

    /// Casts a ray against all snapshotted colliders, returning the closest hit within `max_toi`.
    pub fn raycast(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_toi: f32,
        exclude: Option<Entity>,
    ) -> Option<RayHit> {
        self.raycast_bits(origin, dir, max_toi, exclude.map(Entity::to_bits))
    }

    /// Casts a primitive shape against all snapshotted colliders, returning the closest hit within
    /// `max_toi`.
    ///
    /// `shape_kind` and `dims` follow [`crate::BodyCollider`] conventions (`0 = Cuboid`,
    /// `1 = Sphere`, `2 = Capsule`, `3 = Cylinder`).
    #[allow(clippy::too_many_arguments)]
    pub fn shapecast(
        &self,
        shape_kind: u8,
        dims: Vec4,
        origin: Vec3,
        rot: Quat,
        dir: Vec3,
        max_toi: f32,
        exclude: Option<Entity>,
    ) -> Option<RayHit> {
        self.shapecast_bits(
            shape_kind,
            dims,
            origin,
            rot,
            dir,
            max_toi,
            exclude.map(Entity::to_bits),
        )
    }

    fn raycast_bits(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_toi: f32,
        exclude_bits: Option<u64>,
    ) -> Option<RayHit> {
        if !origin.is_finite() || !dir.is_finite() || !max_toi.is_finite() || max_toi <= 0.0 {
            return None;
        }
        let unit_dir = dir.try_normalize()?;

        let mut closest_toi = max_toi;
        let mut best: Option<RayHit> = None;

        for entry in &self.colliders {
            let bits = entry.entity.to_bits();
            if exclude_bits == Some(bits) {
                continue;
            }
            let Some((toi, normal)) =
                entry
                    .collider
                    .cast_ray(entry.pos, entry.rot, origin, unit_dir, closest_toi, true)
            else {
                continue;
            };
            if best.is_none() || toi < closest_toi {
                closest_toi = toi;
                best = Some(RayHit {
                    entity: bits,
                    toi,
                    normal: normal.normalize_or_zero().to_array(),
                });
            }
        }

        best
    }

    #[allow(clippy::too_many_arguments)]
    fn shapecast_bits(
        &self,
        shape_kind: u8,
        dims: Vec4,
        origin: Vec3,
        rot: Quat,
        dir: Vec3,
        max_toi: f32,
        exclude_bits: Option<u64>,
    ) -> Option<RayHit> {
        if !origin.is_finite()
            || !dir.is_finite()
            || !rot.is_finite()
            || !max_toi.is_finite()
            || max_toi < 0.0
        {
            return None;
        }
        let unit_dir = dir.try_normalize()?;
        let cast_rot = if rot.length_squared() > 0.0 {
            rot.normalize()
        } else {
            Quat::IDENTITY
        };
        let cast_collider = build_primitive_collider(shape_kind, dims.to_array());
        let pose2 = Pose3::from_parts(origin, cast_rot);

        let mut closest_toi = max_toi;
        let mut best: Option<RayHit> = None;

        for entry in &self.colliders {
            let bits = entry.entity.to_bits();
            if exclude_bits == Some(bits) {
                continue;
            }
            let pose1 = Pose3::from_parts(entry.pos, entry.rot);
            let Ok(Some(hit)) = cast_shapes(
                &pose1,
                Vec3::ZERO,
                entry.collider.shape_scaled().as_ref(),
                &pose2,
                unit_dir,
                cast_collider.shape_scaled().as_ref(),
                ShapeCastOptions {
                    max_time_of_impact: closest_toi,
                    target_distance: 0.0,
                    stop_at_penetration: true,
                    compute_impact_geometry_on_penetration: true,
                },
            ) else {
                continue;
            };
            let toi = hit.time_of_impact;
            if best.is_none() || toi < closest_toi {
                closest_toi = toi;
                let world_normal = (pose1.rotation * hit.normal1).normalize_or_zero();
                best = Some(RayHit {
                    entity: bits,
                    toi,
                    normal: world_normal.to_array(),
                });
            }
        }

        best
    }
}

/// Safe Rust raycast helper for graduated standalone Bevy plugins (`kalpa_avian3d::raycast`).
///
/// Returns [`RayHit`] (`entity == 0` on miss) matching Kratu JIT's `avian::raycast` contract.
#[inline]
pub fn raycast(
    world: &SpatialWorld,
    origin: Vec3,
    dir: Vec3,
    max_toi: f32,
    exclude: Option<Entity>,
) -> RayHit {
    world
        .raycast(origin, dir, max_toi, exclude)
        .unwrap_or_default()
}

/// Safe Rust shapecast helper for graduated standalone Bevy plugins (`kalpa_avian3d::shapecast`).
///
/// Returns [`RayHit`] (`entity == 0` on miss) matching Kratu JIT's `avian::shapecast` contract.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn shapecast(
    world: &SpatialWorld,
    shape_kind: u8,
    dims: Vec4,
    origin: Vec3,
    rot: Quat,
    dir: Vec3,
    max_toi: f32,
    exclude: Option<Entity>,
) -> RayHit {
    world
        .shapecast(shape_kind, dims, origin, rot, dir, max_toi, exclude)
        .unwrap_or_default()
}

/// Direct-linked C-ABI pure leaf function backing Kratu's `avian::raycast`.
///
/// Writes [`RayHit`] (`24 B`, `entity == 0` on miss) into the Cranelift-allocated `OutPtr`
/// reference `out` in 100% safe Rust (`#![forbid(unsafe_code)]`).
// `SpatialWorld` is an opaque host resource borrowed via Slot 4 `res_ptr` pointer rather than a
// `#[repr(C)]` struct, so `improper_ctypes_definitions` is expected on this leaf parameter.
#[allow(improper_ctypes_definitions, clippy::too_many_arguments)]
pub extern "C" fn avian_raycast(
    world: &SpatialWorld,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    max_toi: f32,
    exclude: u64,
    out: &mut RayHit,
) {
    let exclude_bits = (exclude != 0).then_some(exclude);
    *out = world
        .raycast_bits(
            Vec3::new(origin_x, origin_y, origin_z),
            Vec3::new(dir_x, dir_y, dir_z),
            max_toi,
            exclude_bits,
        )
        .unwrap_or_default();
}

/// Direct-linked C-ABI pure leaf function backing Kratu's `avian::shapecast`.
///
/// Writes [`RayHit`] (`24 B`, `entity == 0` on miss) into the Cranelift-allocated `OutPtr`
/// reference `out` in 100% safe Rust (`#![forbid(unsafe_code)]`).
// `SpatialWorld` is an opaque host resource borrowed via Slot 4 `res_ptr` pointer rather than a
// `#[repr(C)]` struct, so `improper_ctypes_definitions` is expected on this leaf parameter.
#[allow(improper_ctypes_definitions, clippy::too_many_arguments)]
pub extern "C" fn avian_shapecast(
    world: &SpatialWorld,
    shape_kind: u8,
    dim_x: f32,
    dim_y: f32,
    dim_z: f32,
    dim_w: f32,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    rot_x: f32,
    rot_y: f32,
    rot_z: f32,
    rot_w: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    max_toi: f32,
    exclude: u64,
    out: &mut RayHit,
) {
    let exclude_bits = (exclude != 0).then_some(exclude);
    *out = world
        .shapecast_bits(
            shape_kind,
            Vec4::new(dim_x, dim_y, dim_z, dim_w),
            Vec3::new(origin_x, origin_y, origin_z),
            Quat::from_xyzw(rot_x, rot_y, rot_z, rot_w),
            Vec3::new(dir_x, dir_y, dir_z),
            max_toi,
            exclude_bits,
        )
        .unwrap_or_default();
}

/// Extracts world-space `(position, rotation)` from a [`GlobalTransform`], guarding against
/// zero-scale, singular, or non-finite linear matrices.
#[inline]
fn safe_global_pose(gt: &GlobalTransform) -> (Vec3, Quat) {
    let m = gt.affine().matrix3;
    let det = m.determinant();
    let axes_ok = m.x_axis.is_finite()
        && m.y_axis.is_finite()
        && m.z_axis.is_finite()
        && m.x_axis.length_squared() > 1e-12
        && m.y_axis.length_squared() > 1e-12
        && m.z_axis.length_squared() > 1e-12;
    if det.is_finite() && det.abs() > 1e-12 && axes_ok {
        let (_, rot, pos) = gt.to_scale_rotation_translation();
        if pos.is_finite() && rot.is_finite() {
            return (pos, rot);
        }
    }
    let pos = gt.translation();
    (
        if pos.is_finite() { pos } else { Vec3::ZERO },
        Quat::IDENTITY,
    )
}

/// Extracts world-space `(position, rotation)` preferring Avian physics `Position`/`Rotation` over
/// `GlobalTransform` and `Transform`.
#[inline]
pub(crate) fn resolve_world_pose(
    position: Option<&Position>,
    rotation: Option<&Rotation>,
    global_transform: Option<&GlobalTransform>,
    transform: Option<&Transform>,
) -> (Vec3, Quat) {
    if let (Some(p), Some(r)) = (position, rotation) {
        let pos = if p.0.is_finite() { p.0 } else { Vec3::ZERO };
        let rot = if r.0.is_finite() && r.0.length_squared() > 0.0 {
            r.0
        } else {
            Quat::IDENTITY
        };
        (pos, rot)
    } else if let Some(gt) = global_transform {
        safe_global_pose(gt)
    } else if let Some(t) = transform {
        let pos = if t.translation.is_finite() {
            t.translation
        } else {
            Vec3::ZERO
        };
        let rot = if t.rotation.is_finite() && t.rotation.length_squared() > 0.0 {
            t.rotation
        } else {
            Quat::IDENTITY
        };
        (pos, rot)
    } else {
        (Vec3::ZERO, Quat::IDENTITY)
    }
}

/// Rebuilds the [`SpatialWorld`] collider snapshot after `PhysicsSystems::StepSimulation` (and
/// after `TransformSystems::Propagate` in `PostUpdate`).
#[allow(clippy::type_complexity)]
pub(crate) fn refresh_spatial_world(
    mut spatial_world: ResMut<SpatialWorld>,
    colliders: Query<
        (
            Entity,
            Option<&Position>,
            Option<&Rotation>,
            Option<&GlobalTransform>,
            Option<&Transform>,
            &Collider,
        ),
        Without<ColliderDisabled>,
    >,
) {
    spatial_world.clear();
    for (entity, pos, rot, gt, tf, collider) in &colliders {
        let (p, r) = resolve_world_pose(pos, rot, gt, tf);
        spatial_world.push(entity, p, r, collider.clone());
    }
}

/// Evaluates declarative [`RayProbe`] components against Avian's [`SpatialQuery`] after
/// `PhysicsSystems::StepSimulation` and writes results into [`RayProbeHit`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ray_probes(
    spatial_query: SpatialQuery,
    mut probes: Query<(
        Entity,
        &RayProbe,
        &mut RayProbeHit,
        Option<&Position>,
        Option<&Rotation>,
        Option<&GlobalTransform>,
        Option<&Transform>,
    )>,
) {
    for (entity, probe, mut hit_out, pos, rot, gt, tf) in &mut probes {
        if !probe.max_toi.is_finite() || probe.max_toi <= 0.0 {
            *hit_out = RayProbeHit::default();
            continue;
        }
        let origin_offset = Vec3::from_array(probe.origin_offset);
        let local_dir = Vec3::from_array(probe.dir);
        if !origin_offset.is_finite() || !local_dir.is_finite() {
            *hit_out = RayProbeHit::default();
            continue;
        }

        let (base_pos, base_rot) = resolve_world_pose(pos, rot, gt, tf);
        let origin = base_pos + base_rot * origin_offset;
        let Ok(dir) = Dir3::new(base_rot * local_dir) else {
            *hit_out = RayProbeHit::default();
            continue;
        };

        let filter = SpatialQueryFilter::from_excluded_entities([entity]);
        let next = match spatial_query.cast_ray(origin, dir, probe.max_toi, probe.solid != 0, &filter)
        {
            Some(hit) => RayProbeHit {
                entity: hit.entity.to_bits(),
                toi: hit.distance,
                normal: hit.normal.normalize_or_zero().to_array(),
            },
            None => RayProbeHit::default(),
        };
        if *hit_out != next {
            *hit_out = next;
        }
    }
}
