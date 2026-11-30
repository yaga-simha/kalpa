//! Dual-mode spatial queries: declarative [`RayProbe`] -> [`RayProbeHit`] and imperative
//! [`SpatialWorld`] opaque resource with direct-linked `extern "C"` leaf functions.

use avian3d::parry::math::Pose3;
use avian3d::parry::query::{ShapeCastOptions, cast_shapes};
use avian3d::parry::shape::{Ball, Capsule, Cuboid, Cylinder, Shape};
use avian3d::prelude::{
    Collider, ColliderAabb, ColliderDisabled, Position, Rotation, SimpleCollider, SpatialQuery,
    SpatialQueryFilter,
};
use bevy_ecs::prelude::{
    Added, Changed, Entity, Or, Query, RemovedComponents, ResMut, Resource, With, Without,
};
use bevy_math::{Dir3, Quat, Vec3, Vec4};
use bevy_transform::prelude::{GlobalTransform, Transform};

use crate::sync::pos_dim;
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

/// Compact 24-byte world-space AABB stored in a parallel SoA slice inside [`SpatialWorld`] for
/// cache-dense broadphase pruning during [`SpatialWorld::raycast`] and [`SpatialWorld::shapecast`].
#[derive(Copy, Clone, Debug)]
struct SpatialAabb {
    min: Vec3,
    max: Vec3,
}

impl SpatialAabb {
    #[inline]
    fn from_collider(collider: &Collider, pos: Vec3, rot: Quat) -> Self {
        let aabb = collider.aabb(pos, rot, 0.0);
        Self {
            min: aabb.min,
            max: aabb.max,
        }
    }

    #[inline]
    fn from_avian_aabb(aabb: &ColliderAabb) -> Option<Self> {
        if aabb.min.is_finite()
            && aabb.max.is_finite()
            && aabb.min.x <= aabb.max.x
            && aabb.min.y <= aabb.max.y
            && aabb.min.z <= aabb.max.z
        {
            Some(Self {
                min: aabb.min,
                max: aabb.max,
            })
        } else {
            None
        }
    }

    #[inline(always)]
    fn overlaps(&self, min: Vec3, max: Vec3) -> bool {
        self.min.x <= max.x
            && self.max.x >= min.x
            && self.min.y <= max.y
            && self.max.y >= min.y
            && self.min.z <= max.z
            && self.max.z >= min.z
    }
}

/// NaN-free slab ray-AABB intersection test (`t in [0.0, max_toi]`).
/// Handles exact axis-aligned zero direction components without `0.0 * inf = NaN` false negatives.
#[inline(always)]
fn ray_intersects_aabb(
    origin: Vec3,
    dir: Vec3,
    inv_dir: Vec3,
    max_toi: f32,
    aabb: &SpatialAabb,
) -> bool {
    let mut tmin = 0.0_f32;
    let mut tmax = max_toi;

    if dir.x == 0.0 {
        if origin.x < aabb.min.x || origin.x > aabb.max.x {
            return false;
        }
    } else {
        let t1 = (aabb.min.x - origin.x) * inv_dir.x;
        let t2 = (aabb.max.x - origin.x) * inv_dir.x;
        tmin = tmin.max(t1.min(t2));
        tmax = tmax.min(t1.max(t2));
        if tmin > tmax {
            return false;
        }
    }

    if dir.y == 0.0 {
        if origin.y < aabb.min.y || origin.y > aabb.max.y {
            return false;
        }
    } else {
        let t1 = (aabb.min.y - origin.y) * inv_dir.y;
        let t2 = (aabb.max.y - origin.y) * inv_dir.y;
        tmin = tmin.max(t1.min(t2));
        tmax = tmax.min(t1.max(t2));
        if tmin > tmax {
            return false;
        }
    }

    if dir.z == 0.0 {
        if origin.z < aabb.min.z || origin.z > aabb.max.z {
            return false;
        }
    } else {
        let t1 = (aabb.min.z - origin.z) * inv_dir.z;
        let t2 = (aabb.max.z - origin.z) * inv_dir.z;
        tmin = tmin.max(t1.min(t2));
        tmax = tmax.min(t1.max(t2));
        if tmin > tmax {
            return false;
        }
    }

    true
}

/// Stack-allocated primitive Parry shape avoiding heap-allocated `SharedShape` (`Arc<dyn Shape>`)
/// on every [`SpatialWorld::shapecast`] call.
enum StackCastShape {
    Ball(Ball),
    Capsule(Capsule),
    Cylinder(Cylinder),
    Cuboid(Cuboid),
}

impl StackCastShape {
    #[inline]
    fn from_kind_dims(shape_kind: u8, dims: [f32; 4]) -> Self {
        match shape_kind {
            1 => Self::Ball(Ball::new(pos_dim(dims[0], 0.5))),
            2 => Self::Capsule(Capsule::new_y(
                pos_dim(dims[1], 1.0) * 0.5,
                pos_dim(dims[0], 0.5),
            )),
            3 => Self::Cylinder(Cylinder::new(
                pos_dim(dims[1], 1.0) * 0.5,
                pos_dim(dims[0], 0.5),
            )),
            _ => Self::Cuboid(Cuboid::new(Vec3::new(
                pos_dim(dims[0], 1.0) * 0.5,
                pos_dim(dims[1], 1.0) * 0.5,
                pos_dim(dims[2], 1.0) * 0.5,
            ))),
        }
    }

    #[inline]
    fn as_shape(&self) -> &dyn Shape {
        match self {
            Self::Ball(s) => s,
            Self::Capsule(s) => s,
            Self::Cylinder(s) => s,
            Self::Cuboid(s) => s,
        }
    }
}

/// Opaque host resource storing a snapshot of active colliders updated after
/// `PhysicsSystems::StepSimulation` (and `TransformSystems::Propagate`).
///
/// Exposed to Kratu scripts as an `extern opaque resource` (`COMP_FLAG_OPAQUE_RES`) passed into
/// [`avian_raycast`] and [`avian_shapecast`] with zero `unsafe` in `kalpa_avian3d`.
#[derive(Resource, Default, Clone, Debug)]
pub struct SpatialWorld {
    colliders: Vec<SpatialColliderEntry>,
    aabbs: Vec<SpatialAabb>,
}

impl SpatialWorld {
    /// Creates an empty [`SpatialWorld`] snapshot.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all collider entries while preserving allocated backing storage.
    pub fn clear(&mut self) {
        self.colliders.clear();
        self.aabbs.clear();
    }

    /// Reserves backing storage for at least `additional` collider entries.
    #[inline]
    fn reserve_exact_len(&mut self, len: usize) {
        if self.colliders.capacity() < len {
            self.colliders.reserve(len - self.colliders.len());
        }
        if self.aabbs.capacity() < len {
            self.aabbs.reserve(len - self.aabbs.len());
        }
    }

    /// Appends a collider entry to the snapshot.
    pub fn push(&mut self, entity: Entity, pos: Vec3, rot: Quat, collider: Collider) {
        let aabb = SpatialAabb::from_collider(&collider, pos, rot);
        self.push_with_aabb(entity, pos, rot, collider, aabb);
    }

    #[inline]
    fn push_with_aabb(
        &mut self,
        entity: Entity,
        pos: Vec3,
        rot: Quat,
        collider: Collider,
        aabb: SpatialAabb,
    ) {
        self.colliders.push(SpatialColliderEntry {
            entity,
            pos,
            rot,
            collider,
        });
        self.aabbs.push(aabb);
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
    #[cfg_attr(feature = "profiling", hotpath::measure)]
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
    #[cfg_attr(feature = "profiling", hotpath::measure)]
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
        if self.colliders.is_empty()
            || !origin.is_finite()
            || !dir.is_finite()
            || !max_toi.is_finite()
            || max_toi <= 0.0
        {
            return None;
        }
        let unit_dir = dir.try_normalize()?;
        let inv_dir = Vec3::new(
            if unit_dir.x == 0.0 {
                0.0
            } else {
                1.0 / unit_dir.x
            },
            if unit_dir.y == 0.0 {
                0.0
            } else {
                1.0 / unit_dir.y
            },
            if unit_dir.z == 0.0 {
                0.0
            } else {
                1.0 / unit_dir.z
            },
        );

        let mut closest_toi = max_toi;
        let mut best: Option<RayHit> = None;

        for (aabb, entry) in self.aabbs.iter().zip(&self.colliders) {
            if !ray_intersects_aabb(origin, unit_dir, inv_dir, closest_toi, aabb) {
                continue;
            }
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
        if self.colliders.is_empty()
            || !origin.is_finite()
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
        let stack_shape = StackCastShape::from_kind_dims(shape_kind, dims.to_array());
        let cast_shape = stack_shape.as_shape();
        let pose2 = Pose3::from_parts(origin, cast_rot);
        let start_aabb = cast_shape.compute_aabb(&pose2);
        let start_min: Vec3 = start_aabb.mins;
        let start_max: Vec3 = start_aabb.maxs;

        let mut closest_toi = max_toi;
        let mut sweep_delta = unit_dir * closest_toi;
        let mut swept_min = start_min.min(start_min + sweep_delta);
        let mut swept_max = start_max.max(start_max + sweep_delta);
        let mut best: Option<RayHit> = None;

        for (aabb, entry) in self.aabbs.iter().zip(&self.colliders) {
            if !aabb.overlaps(swept_min, swept_max) {
                continue;
            }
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
                cast_shape,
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
                sweep_delta = unit_dir * closest_toi;
                swept_min = start_min.min(start_min + sweep_delta);
                swept_max = start_max.max(start_max + sweep_delta);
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
/// after `TransformSystems::Propagate` in `PostUpdate`), skipping rebuilds on steady-state frames
/// when no colliders changed, moved, or were added/removed.
#[allow(clippy::type_complexity)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn refresh_spatial_world(
    mut spatial_world: ResMut<SpatialWorld>,
    colliders: Query<
        (
            Entity,
            Option<&Position>,
            Option<&Rotation>,
            Option<&GlobalTransform>,
            Option<&Transform>,
            Option<&ColliderAabb>,
            &Collider,
        ),
        Without<ColliderDisabled>,
    >,
    dirty_colliders: Query<
        (),
        (
            With<Collider>,
            Without<ColliderDisabled>,
            Or<(
                Changed<Position>,
                Changed<Rotation>,
                Changed<GlobalTransform>,
                Changed<Transform>,
                Changed<Collider>,
                Changed<ColliderAabb>,
            )>,
        ),
    >,
    added_disabled: Query<(), Added<ColliderDisabled>>,
    mut removed_colliders: RemovedComponents<Collider>,
    mut removed_disabled: RemovedComponents<ColliderDisabled>,
) {
    let total = colliders.iter().len();
    let has_removals = !removed_colliders.is_empty() || !removed_disabled.is_empty();
    if has_removals {
        removed_colliders.clear();
        removed_disabled.clear();
    }
    if spatial_world.len() == total
        && !has_removals
        && added_disabled.is_empty()
        && dirty_colliders.is_empty()
    {
        return;
    }

    spatial_world.clear();
    spatial_world.reserve_exact_len(total);
    for (entity, pos, rot, gt, tf, avian_aabb, collider) in &colliders {
        let (p, r) = resolve_world_pose(pos, rot, gt, tf);
        let aabb = avian_aabb
            .and_then(SpatialAabb::from_avian_aabb)
            .unwrap_or_else(|| SpatialAabb::from_collider(collider, p, r));
        spatial_world.push_with_aabb(entity, p, r, collider.clone(), aabb);
    }
}

/// Evaluates declarative [`RayProbe`] components against Avian's [`SpatialQuery`] after
/// `PhysicsSystems::StepSimulation` and writes results into [`RayProbeHit`].
///
/// Uses `cast_ray_predicate` with `&SpatialQueryFilter::DEFAULT` to exclude the probe's own
/// entity with **zero** per-probe `EntityHashSet` heap allocations.
#[allow(clippy::type_complexity)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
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
    if probes.is_empty() {
        return;
    }
    let default_hit = RayProbeHit::default();
    for (entity, probe, mut hit_out, pos, rot, gt, tf) in &mut probes {
        if !probe.max_toi.is_finite() || probe.max_toi <= 0.0 {
            if *hit_out != default_hit {
                *hit_out = default_hit;
            }
            continue;
        }
        let origin_offset = Vec3::from_array(probe.origin_offset);
        let local_dir = Vec3::from_array(probe.dir);
        if !origin_offset.is_finite() || !local_dir.is_finite() {
            if *hit_out != default_hit {
                *hit_out = default_hit;
            }
            continue;
        }

        let (base_pos, base_rot) = resolve_world_pose(pos, rot, gt, tf);
        let origin = base_pos + base_rot * origin_offset;
        let Ok(dir) = Dir3::new(base_rot * local_dir) else {
            if *hit_out != default_hit {
                *hit_out = default_hit;
            }
            continue;
        };

        let next = match spatial_query.cast_ray_predicate(
            origin,
            dir,
            probe.max_toi,
            probe.solid != 0,
            &SpatialQueryFilter::DEFAULT,
            &|e| e != entity,
        ) {
            Some(hit) => RayProbeHit {
                entity: hit.entity.to_bits(),
                toi: hit.distance,
                normal: hit.normal.normalize_or_zero().to_array(),
            },
            None => default_hit,
        };
        if *hit_out != next {
            *hit_out = next;
        }
    }
}
