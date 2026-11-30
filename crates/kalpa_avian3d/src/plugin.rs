//! [`KalpaAvianPlugin`] installation and canonical Kalpa/Kratu schema metadata tables.

use core::mem::{align_of, offset_of, size_of};

use avian3d::prelude::{
    AngularVelocity, ConstantForce, Dominance, GravityScale, LinearVelocity, PhysicsPlugins,
    PhysicsSchedulePlugin, PhysicsSystems, SpatialQuerySystems,
};
use bevy_app::{App, FixedPostUpdate, Plugin, PostUpdate, PreUpdate};
use bevy_ecs::prelude::{IntoScheduleConfigs, Resource};
use bevy_transform::TransformSystems;
use kalpa_abi::{
    FIELD_TYPE_ENTITY, FIELD_TYPE_F32, FIELD_TYPE_I8, FIELD_TYPE_U8, FIELD_TYPE_U64,
    FIELD_TYPE_VEC3, FIELD_TYPE_VEC4,
};
use kalpa_runtime::{KalpaAppExt, KalpaLeafParam, KalpaSchemaFieldInput};

use crate::spatial::{
    SpatialWorld, avian_raycast, avian_shapecast, refresh_spatial_world, sync_ray_probes,
};
use crate::sync::{
    on_collider_added, on_collision_end, on_collision_start, sync_body_colliders,
    sync_external_forces,
};
use crate::{
    BodyCollider, CollisionEnded, CollisionHit, ExternalForce, ExternalImpulse, RayProbe,
    RayProbeHit,
};

/// Internal marker resource making [`KalpaAvianPlugin`] idempotent when added multiple times.
#[derive(Resource, Default)]
struct KalpaAvianPluginInstalled;

/// Field descriptor metadata matching [`kalpa_abi::FieldDesc`] for Kalpa schema registration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AvianFieldSpec {
    /// Field identifier exposed to Kratu and host inspectors.
    pub name: &'static str,
    /// ABI field type tag (`kalpa_abi::FIELD_TYPE_*`).
    pub type_tag: u32,
    /// Byte offset inside the owning struct (`core::mem::offset_of!`).
    pub offset: u32,
    /// Field byte size.
    pub size: u32,
    /// Field byte alignment.
    pub align: u32,
}

/// POD component registration descriptor for Kalpa + Kratu schema tables.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AvianPodComponentSpec {
    /// Canonical Kratu component name.
    pub name: &'static str,
    /// Struct size in bytes.
    pub size: usize,
    /// Struct alignment in bytes.
    pub align: usize,
    /// Flat POD field descriptors.
    pub fields: &'static [AvianFieldSpec],
    /// Canonical Rust import path for graduated transpilation.
    pub rust_import_path: &'static str,
    /// Optional Bevy plugin path required by graduated apps.
    pub rust_plugin_path: Option<&'static str>,
}

/// Opaque resource registration descriptor for Kalpa + Kratu schema tables.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AvianOpaqueResourceSpec {
    /// Canonical Kratu resource name.
    pub name: &'static str,
    /// Canonical Rust import path for graduated transpilation.
    pub rust_import_path: &'static str,
    /// Optional Bevy plugin path required by graduated apps.
    pub rust_plugin_path: Option<&'static str>,
}

/// Entity-event registration descriptor for Kalpa + Kratu schema tables.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AvianEntityEventSpec {
    /// Canonical Kratu entity event name.
    pub name: &'static str,
    /// Payload size in bytes.
    pub size: usize,
    /// Payload alignment in bytes.
    pub align: usize,
    /// Flat POD payload fields.
    pub fields: &'static [AvianFieldSpec],
    /// Canonical Rust import path for graduated transpilation.
    pub rust_import_path: &'static str,
    /// Optional Bevy plugin path required by graduated apps.
    pub rust_plugin_path: Option<&'static str>,
}

/// Parameter descriptor for a direct-linked C-ABI leaf function.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AvianLeafParamSpec {
    /// Canonical Kratu parameter type name.
    pub type_name: &'static str,
    /// `true` when passed as a shared reference (`&T` / `&OpaqueResource`).
    pub is_ref: bool,
}

/// Direct-linked pure leaf function descriptor for Kalpa + Kratu registration.
#[derive(Copy, Clone)]
pub struct AvianLeafFnSpec {
    /// Canonical Kratu path (`"avian::raycast"`, `"avian::shapecast"`).
    pub path: &'static str,
    /// Exported linker symbol name (`"avian_raycast"`, `"avian_shapecast"`).
    pub symbol: &'static str,
    /// Accessor returning the raw `extern "C"` function pointer.
    pub ptr: fn() -> *const u8,
    /// Parameter descriptors in declaration order.
    pub params: &'static [AvianLeafParamSpec],
    /// Canonical Kratu return type name.
    pub ret_type_name: &'static str,
    /// Optional safe Rust helper path for graduated transpilation.
    pub rust_import_path: Option<&'static str>,
}

const AVIAN_PLUGIN_PATH: Option<&'static str> = Some("kalpa_avian3d::KalpaAvianPlugin");
const AVIAN_REQUIRED_FEATURE: &str = "kalpa/avian3d";

const LINEAR_VELOCITY_FIELDS: &[AvianFieldSpec] = &[AvianFieldSpec {
    name: "value",
    type_tag: FIELD_TYPE_VEC3,
    offset: offset_of!(LinearVelocity, 0) as u32,
    size: 12,
    align: 4,
}];

const ANGULAR_VELOCITY_FIELDS: &[AvianFieldSpec] = &[AvianFieldSpec {
    name: "value",
    type_tag: FIELD_TYPE_VEC3,
    offset: offset_of!(AngularVelocity, 0) as u32,
    size: 12,
    align: 4,
}];

const CONSTANT_FORCE_FIELDS: &[AvianFieldSpec] = &[AvianFieldSpec {
    name: "value",
    type_tag: FIELD_TYPE_VEC3,
    offset: offset_of!(ConstantForce, 0) as u32,
    size: 12,
    align: 4,
}];

const GRAVITY_SCALE_FIELDS: &[AvianFieldSpec] = &[AvianFieldSpec {
    name: "value",
    type_tag: FIELD_TYPE_F32,
    offset: offset_of!(GravityScale, 0) as u32,
    size: 4,
    align: 4,
}];

const DOMINANCE_FIELDS: &[AvianFieldSpec] = &[AvianFieldSpec {
    name: "value",
    type_tag: FIELD_TYPE_I8,
    offset: offset_of!(Dominance, 0) as u32,
    size: 1,
    align: 1,
}];

const EXTERNAL_FORCE_FIELDS: &[AvianFieldSpec] = &[
    AvianFieldSpec {
        name: "force",
        type_tag: FIELD_TYPE_VEC3,
        offset: offset_of!(ExternalForce, force) as u32,
        size: 12,
        align: 4,
    },
    AvianFieldSpec {
        name: "persistent",
        type_tag: FIELD_TYPE_U8,
        offset: offset_of!(ExternalForce, persistent) as u32,
        size: 1,
        align: 1,
    },
];

const EXTERNAL_IMPULSE_FIELDS: &[AvianFieldSpec] = &[AvianFieldSpec {
    name: "impulse",
    type_tag: FIELD_TYPE_VEC3,
    offset: offset_of!(ExternalImpulse, impulse) as u32,
    size: 12,
    align: 4,
}];

const BODY_COLLIDER_FIELDS: &[AvianFieldSpec] = &[
    AvianFieldSpec {
        name: "body_kind",
        type_tag: FIELD_TYPE_U8,
        offset: offset_of!(BodyCollider, body_kind) as u32,
        size: 1,
        align: 1,
    },
    AvianFieldSpec {
        name: "shape_kind",
        type_tag: FIELD_TYPE_U8,
        offset: offset_of!(BodyCollider, shape_kind) as u32,
        size: 1,
        align: 1,
    },
    AvianFieldSpec {
        name: "sensor",
        type_tag: FIELD_TYPE_U8,
        offset: offset_of!(BodyCollider, sensor) as u32,
        size: 1,
        align: 1,
    },
    AvianFieldSpec {
        name: "friction",
        type_tag: FIELD_TYPE_F32,
        offset: offset_of!(BodyCollider, friction) as u32,
        size: 4,
        align: 4,
    },
    AvianFieldSpec {
        name: "restitution",
        type_tag: FIELD_TYPE_F32,
        offset: offset_of!(BodyCollider, restitution) as u32,
        size: 4,
        align: 4,
    },
    AvianFieldSpec {
        name: "dims",
        type_tag: FIELD_TYPE_VEC4,
        offset: offset_of!(BodyCollider, dims) as u32,
        size: 16,
        align: 4,
    },
];

const RAY_PROBE_FIELDS: &[AvianFieldSpec] = &[
    AvianFieldSpec {
        name: "origin_offset",
        type_tag: FIELD_TYPE_VEC3,
        offset: offset_of!(RayProbe, origin_offset) as u32,
        size: 12,
        align: 4,
    },
    AvianFieldSpec {
        name: "dir",
        type_tag: FIELD_TYPE_VEC3,
        offset: offset_of!(RayProbe, dir) as u32,
        size: 12,
        align: 4,
    },
    AvianFieldSpec {
        name: "max_toi",
        type_tag: FIELD_TYPE_F32,
        offset: offset_of!(RayProbe, max_toi) as u32,
        size: 4,
        align: 4,
    },
    AvianFieldSpec {
        name: "solid",
        type_tag: FIELD_TYPE_U8,
        offset: offset_of!(RayProbe, solid) as u32,
        size: 1,
        align: 1,
    },
];

const RAY_PROBE_HIT_FIELDS: &[AvianFieldSpec] = &[
    AvianFieldSpec {
        name: "entity",
        type_tag: FIELD_TYPE_U64,
        offset: offset_of!(RayProbeHit, entity) as u32,
        size: 8,
        align: 8,
    },
    AvianFieldSpec {
        name: "toi",
        type_tag: FIELD_TYPE_F32,
        offset: offset_of!(RayProbeHit, toi) as u32,
        size: 4,
        align: 4,
    },
    AvianFieldSpec {
        name: "normal",
        type_tag: FIELD_TYPE_VEC3,
        offset: offset_of!(RayProbeHit, normal) as u32,
        size: 12,
        align: 4,
    },
];

const COLLISION_HIT_FIELDS: &[AvianFieldSpec] = &[
    AvianFieldSpec {
        name: "entity",
        type_tag: FIELD_TYPE_ENTITY,
        offset: offset_of!(CollisionHit, entity) as u32,
        size: 8,
        align: 8,
    },
    AvianFieldSpec {
        name: "other",
        type_tag: FIELD_TYPE_U64,
        offset: offset_of!(CollisionHit, other) as u32,
        size: 8,
        align: 8,
    },
    AvianFieldSpec {
        name: "normal",
        type_tag: FIELD_TYPE_VEC3,
        offset: offset_of!(CollisionHit, normal) as u32,
        size: 12,
        align: 4,
    },
    AvianFieldSpec {
        name: "impulse",
        type_tag: FIELD_TYPE_F32,
        offset: offset_of!(CollisionHit, impulse) as u32,
        size: 4,
        align: 4,
    },
];

const COLLISION_ENDED_FIELDS: &[AvianFieldSpec] = &[
    AvianFieldSpec {
        name: "entity",
        type_tag: FIELD_TYPE_ENTITY,
        offset: offset_of!(CollisionEnded, entity) as u32,
        size: 8,
        align: 8,
    },
    AvianFieldSpec {
        name: "other",
        type_tag: FIELD_TYPE_U64,
        offset: offset_of!(CollisionEnded, other) as u32,
        size: 8,
        align: 8,
    },
    AvianFieldSpec {
        name: "normal",
        type_tag: FIELD_TYPE_VEC3,
        offset: offset_of!(CollisionEnded, normal) as u32,
        size: 12,
        align: 4,
    },
    AvianFieldSpec {
        name: "impulse",
        type_tag: FIELD_TYPE_F32,
        offset: offset_of!(CollisionEnded, impulse) as u32,
        size: 4,
        align: 4,
    },
];

/// Canonical POD component schemas exposed by [`KalpaAvianPlugin`].
pub const AVIAN_POD_COMPONENT_SPECS: &[AvianPodComponentSpec] = &[
    AvianPodComponentSpec {
        name: "LinearVelocity",
        size: size_of::<LinearVelocity>(),
        align: align_of::<LinearVelocity>(),
        fields: LINEAR_VELOCITY_FIELDS,
        rust_import_path: "avian3d::prelude::LinearVelocity",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "AngularVelocity",
        size: size_of::<AngularVelocity>(),
        align: align_of::<AngularVelocity>(),
        fields: ANGULAR_VELOCITY_FIELDS,
        rust_import_path: "avian3d::prelude::AngularVelocity",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "ConstantForce",
        size: size_of::<ConstantForce>(),
        align: align_of::<ConstantForce>(),
        fields: CONSTANT_FORCE_FIELDS,
        rust_import_path: "avian3d::prelude::ConstantForce",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "GravityScale",
        size: size_of::<GravityScale>(),
        align: align_of::<GravityScale>(),
        fields: GRAVITY_SCALE_FIELDS,
        rust_import_path: "avian3d::prelude::GravityScale",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "Dominance",
        size: size_of::<Dominance>(),
        align: align_of::<Dominance>(),
        fields: DOMINANCE_FIELDS,
        rust_import_path: "avian3d::prelude::Dominance",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "ExternalForce",
        size: size_of::<ExternalForce>(),
        align: align_of::<ExternalForce>(),
        fields: EXTERNAL_FORCE_FIELDS,
        rust_import_path: "kalpa_avian3d::ExternalForce",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "ExternalImpulse",
        size: size_of::<ExternalImpulse>(),
        align: align_of::<ExternalImpulse>(),
        fields: EXTERNAL_IMPULSE_FIELDS,
        rust_import_path: "kalpa_avian3d::ExternalImpulse",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "BodyCollider",
        size: size_of::<BodyCollider>(),
        align: align_of::<BodyCollider>(),
        fields: BODY_COLLIDER_FIELDS,
        rust_import_path: "kalpa_avian3d::BodyCollider",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "RayProbe",
        size: size_of::<RayProbe>(),
        align: align_of::<RayProbe>(),
        fields: RAY_PROBE_FIELDS,
        rust_import_path: "kalpa_avian3d::RayProbe",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianPodComponentSpec {
        name: "RayProbeHit",
        size: size_of::<RayProbeHit>(),
        align: align_of::<RayProbeHit>(),
        fields: RAY_PROBE_HIT_FIELDS,
        rust_import_path: "kalpa_avian3d::RayProbeHit",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
];

/// Canonical opaque resource schemas exposed by [`KalpaAvianPlugin`].
pub const AVIAN_OPAQUE_RESOURCE_SPECS: &[AvianOpaqueResourceSpec] = &[AvianOpaqueResourceSpec {
    name: "SpatialWorld",
    rust_import_path: "kalpa_avian3d::SpatialWorld",
    rust_plugin_path: AVIAN_PLUGIN_PATH,
}];

/// Canonical entity-event schemas exposed by [`KalpaAvianPlugin`].
pub const AVIAN_ENTITY_EVENT_SPECS: &[AvianEntityEventSpec] = &[
    AvianEntityEventSpec {
        name: "CollisionHit",
        size: size_of::<CollisionHit>(),
        align: align_of::<CollisionHit>(),
        fields: COLLISION_HIT_FIELDS,
        rust_import_path: "kalpa_avian3d::CollisionHit",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
    AvianEntityEventSpec {
        name: "CollisionEnded",
        size: size_of::<CollisionEnded>(),
        align: align_of::<CollisionEnded>(),
        fields: COLLISION_ENDED_FIELDS,
        rust_import_path: "kalpa_avian3d::CollisionEnded",
        rust_plugin_path: AVIAN_PLUGIN_PATH,
    },
];

const RAYCAST_PARAMS: &[AvianLeafParamSpec] = &[
    AvianLeafParamSpec {
        type_name: "SpatialWorld",
        is_ref: true,
    },
    AvianLeafParamSpec {
        type_name: "vec3",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "vec3",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "f32",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "Option<Entity>",
        is_ref: false,
    },
];

const SHAPECAST_PARAMS: &[AvianLeafParamSpec] = &[
    AvianLeafParamSpec {
        type_name: "SpatialWorld",
        is_ref: true,
    },
    AvianLeafParamSpec {
        type_name: "u8",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "vec4",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "vec3",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "quat",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "vec3",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "f32",
        is_ref: false,
    },
    AvianLeafParamSpec {
        type_name: "Option<Entity>",
        is_ref: false,
    },
];

fn avian_raycast_ptr() -> *const u8 {
    avian_raycast as *const u8
}

fn avian_shapecast_ptr() -> *const u8 {
    avian_shapecast as *const u8
}

/// Canonical direct-linked leaf function descriptors exposed by [`KalpaAvianPlugin`].
pub const AVIAN_LEAF_FN_SPECS: &[AvianLeafFnSpec] = &[
    AvianLeafFnSpec {
        path: "avian::raycast",
        symbol: "avian_raycast",
        ptr: avian_raycast_ptr,
        params: RAYCAST_PARAMS,
        ret_type_name: "RayProbeHit",
        rust_import_path: Some("kalpa_avian3d::raycast"),
    },
    AvianLeafFnSpec {
        path: "avian::shapecast",
        symbol: "avian_shapecast",
        ptr: avian_shapecast_ptr,
        params: SHAPECAST_PARAMS,
        ret_type_name: "RayProbeHit",
        rust_import_path: Some("kalpa_avian3d::shapecast"),
    },
];

fn field_type_name(tag: u32) -> &'static str {
    match tag {
        FIELD_TYPE_ENTITY => "Entity",
        FIELD_TYPE_F32 => "f32",
        FIELD_TYPE_I8 => "i8",
        FIELD_TYPE_U8 => "u8",
        FIELD_TYPE_U64 => "u64",
        FIELD_TYPE_VEC3 => "vec3",
        FIELD_TYPE_VEC4 => "vec4",
        _ => "u32",
    }
}

fn to_schema_fields(fields: &[AvianFieldSpec]) -> Vec<KalpaSchemaFieldInput> {
    fields
        .iter()
        .map(|f| KalpaSchemaFieldInput {
            name: f.name,
            type_name: field_type_name(f.type_tag),
            type_tag: f.type_tag,
            offset: f.offset,
            size: f.size,
            align: f.align,
            readonly: false,
        })
        .collect()
}

fn register_pod_spec<T: bevy_ecs::prelude::Component + Clone + Default + 'static>(
    app: &mut App,
    spec: &AvianPodComponentSpec,
) {
    let fields = to_schema_fields(spec.fields);
    app.register_kalpa_pod_component::<T>(
        spec.name,
        &fields,
        spec.rust_import_path,
        spec.rust_plugin_path,
    )
    .set_kalpa_symbol_required_feature(spec.name, AVIAN_REQUIRED_FEATURE);
}

/// Bevy [`Plugin`] installing Avian `0.8.0` physics and Kalpa/Kratu zero-copy POD bridges.
///
/// # Order of Operations
///
/// 1. Installs `avian3d::PhysicsPlugins::default()` if [`PhysicsSchedulePlugin`] is not yet added.
/// 2. Initializes [`SpatialWorld`] and registers `"avian::PhysicsSystems"` / `"PhysicsUpdate"`
///    in `"FixedPostUpdate"` via [`KalpaAppExt::register_kalpa_external_set`].
/// 3. Schedules:
///    - `PreUpdate`: [`sync_body_colliders`] (`Changed<BodyCollider>`)
///    - `FixedPostUpdate`: [`sync_external_forces`] (`.after(PhysicsSystems::Prepare).before(PhysicsSystems::StepSimulation)`)
///    - `FixedPostUpdate`: [`refresh_spatial_world`] + [`sync_ray_probes`] (`.in_set(SpatialQuerySystems)`)
///    - `PostUpdate`: [`refresh_spatial_world`] (`.after(TransformSystems::Propagate)`)
/// 4. Installs global observers forwarding `CollisionStart` / `CollisionEnd` into Kratu
///    `"CollisionHit"` / `"CollisionEnded"` entity events.
#[derive(Copy, Clone, Debug, Default)]
pub struct KalpaAvianPlugin;

impl Plugin for KalpaAvianPlugin {
    fn is_unique(&self) -> bool {
        false
    }

    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<PhysicsSchedulePlugin>() {
            app.add_plugins(PhysicsPlugins::default());
        }

        if app.world().contains_resource::<KalpaAvianPluginInstalled>() {
            return;
        }
        app.insert_resource(KalpaAvianPluginInstalled);

        app.init_resource::<SpatialWorld>()
            .add_systems(PreUpdate, sync_body_colliders)
            .add_systems(
                FixedPostUpdate,
                sync_external_forces
                    .after(PhysicsSystems::Prepare)
                    .before(PhysicsSystems::StepSimulation),
            )
            .add_systems(
                FixedPostUpdate,
                (refresh_spatial_world, sync_ray_probes).in_set(SpatialQuerySystems),
            )
            .add_systems(
                PostUpdate,
                refresh_spatial_world.after(TransformSystems::Propagate),
            )
            .add_observer(on_collider_added)
            .add_observer(on_collision_start)
            .add_observer(on_collision_end);

        app.register_kalpa_external_set(
            "FixedPostUpdate",
            "avian::PhysicsSystems",
            PhysicsSystems::StepSimulation,
        )
        .register_kalpa_external_set(
            "FixedPostUpdate",
            "PhysicsUpdate",
            PhysicsSystems::StepSimulation,
        );

        for spec in AVIAN_POD_COMPONENT_SPECS {
            match spec.name {
                "LinearVelocity" => register_pod_spec::<LinearVelocity>(app, spec),
                "AngularVelocity" => register_pod_spec::<AngularVelocity>(app, spec),
                "ConstantForce" => register_pod_spec::<ConstantForce>(app, spec),
                "GravityScale" => register_pod_spec::<GravityScale>(app, spec),
                "Dominance" => register_pod_spec::<Dominance>(app, spec),
                "ExternalForce" => register_pod_spec::<ExternalForce>(app, spec),
                "ExternalImpulse" => register_pod_spec::<ExternalImpulse>(app, spec),
                "BodyCollider" => register_pod_spec::<BodyCollider>(app, spec),
                "RayProbe" => register_pod_spec::<RayProbe>(app, spec),
                "RayProbeHit" => register_pod_spec::<RayProbeHit>(app, spec),
                _ => {}
            }
        }
        for spec in AVIAN_OPAQUE_RESOURCE_SPECS {
            if spec.name == "SpatialWorld" {
                app.register_kalpa_opaque_resource::<SpatialWorld>(
                    spec.name,
                    spec.rust_import_path,
                    spec.rust_plugin_path,
                )
                .set_kalpa_symbol_required_feature(spec.name, AVIAN_REQUIRED_FEATURE);
            }
        }
        for spec in AVIAN_ENTITY_EVENT_SPECS {
            let fields = to_schema_fields(spec.fields);
            match spec.name {
                "CollisionHit" => {
                    app.register_kalpa_entity_event::<CollisionHit>(
                        spec.name,
                        &fields,
                        spec.rust_import_path,
                        spec.rust_plugin_path,
                    )
                    .set_kalpa_symbol_required_feature(spec.name, AVIAN_REQUIRED_FEATURE);
                }
                "CollisionEnded" => {
                    app.register_kalpa_entity_event::<CollisionEnded>(
                        spec.name,
                        &fields,
                        spec.rust_import_path,
                        spec.rust_plugin_path,
                    )
                    .set_kalpa_symbol_required_feature(spec.name, AVIAN_REQUIRED_FEATURE);
                }
                _ => {}
            }
        }
        for spec in AVIAN_LEAF_FN_SPECS {
            let params: Vec<KalpaLeafParam> = spec
                .params
                .iter()
                .map(|p| KalpaLeafParam {
                    type_name: p.type_name,
                    mode: u8::from(p.is_ref),
                })
                .collect();
            app.register_kalpa_leaf_fn(
                spec.path,
                spec.symbol,
                (spec.ptr)(),
                &params,
                spec.ret_type_name,
                spec.rust_import_path,
            )
            .set_kalpa_symbol_required_feature(spec.path, AVIAN_REQUIRED_FEATURE);
        }
    }
}
