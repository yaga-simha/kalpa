//! `PostUpdate` `Changed<T>` sync systems bridging POD components to Bevy `0.20.1` render,
//! light, and camera types.
#![forbid(unsafe_code)]

#[cfg(feature = "bevy_pbr")]
use bevy_asset::{AssetServer, Assets};
#[cfg(feature = "bevy_camera")]
use bevy_camera::{Camera, Camera2d, Camera3d, Hdr, Projection, visibility::Visibility};
use bevy_ecs::prelude::*;
#[cfg(feature = "bevy_pbr")]
use bevy_image::Image;
#[cfg(feature = "bevy_light")]
use bevy_light::{DirectionalLight, GlobalAmbientLight, NotShadowCaster, PointLight, SpotLight};
#[cfg(feature = "bevy_pbr")]
use bevy_math::{Affine2, Vec2, Vec4};
#[cfg(feature = "bevy_pbr")]
use bevy_mesh::{
    Mesh, Mesh3d, MeshBuilder, VertexAttributeValues,
    primitives::{
        Capsule3dMeshBuilder, CuboidMeshBuilder, CylinderMeshBuilder, PlaneMeshBuilder,
        RectangleMeshBuilder, SphereKind, SphereMeshBuilder,
    },
};
#[cfg(feature = "bevy_pbr")]
use bevy_pbr::{MeshMaterial3d, StandardMaterial};
#[cfg(feature = "bevy_pbr")]
use bevy_shader::Shader;

#[cfg(feature = "bevy_pbr")]
use crate::material::{
    AbstractMaterial, KalpaShaderExt, MeshCache, MeshKey, OwnedMaterialHandle, SurfaceMaterialCache,
};
#[cfg(feature = "bevy_pbr")]
use crate::sync_util::{DeferredInserts, load_opt_asset};
#[cfg(any(feature = "bevy_light", feature = "bevy_camera"))]
use crate::sync_util::apply_or_insert;
#[cfg(feature = "bevy_light")]
use crate::sync_util::sync_tag_component;
#[cfg(feature = "bevy_light")]
use crate::{AmbientParams, KalpaNotShadowCaster, LightKind, LightParams, linear_rgba_color};
#[cfg(feature = "bevy_camera")]
use crate::{CameraParams, KalpaHidden};
#[cfg(feature = "bevy_pbr")]
use crate::{
    MeshKind, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceMaterialKey, SurfaceParams,
};

#[cfg(feature = "bevy_pbr")]
const DEFAULT_SURFACE: SurfaceParams = SurfaceParams {
    base_color: [1.0, 1.0, 1.0, 1.0],
    emissive: [0.0, 0.0, 0.0, 0.0],
    metallic: 0.0,
    roughness: 0.5,
    unlit: 0,
    alpha_mode: 0,
    cull_mode: 0,
    _pad: 0,
    shader_defs: 0,
    uv_scale: [1.0, 1.0],
    uv_offset: [0.0, 0.0],
};

// ============================================================================
// 1. PBR Surface Material & Mesh Sync (`bevy_pbr`)
// ============================================================================

/// Applies hot [`SurfaceParams`], optional [`ShaderUniforms`], and (when `reload_assets` is true)
/// cold [`SurfaceAssets`] handles onto an [`AbstractMaterial`].
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn apply_surface_to_material(
    mat: &mut AbstractMaterial,
    surface: &SurfaceParams,
    uniforms: Option<&ShaderUniforms>,
    assets_comp: Option<&SurfaceAssets>,
    reload_assets: bool,
    server: Option<&AssetServer>,
) {
    let base = &mut mat.base;
    base.base_color = surface.base_color_bevy();
    base.emissive = surface.emissive_bevy();
    base.metallic = surface.metallic;
    base.perceptual_roughness = surface.roughness;
    base.unlit = surface.unlit != 0;
    base.alpha_mode = surface.alpha_mode_bevy();
    base.cull_mode = surface.cull_mode_bevy();
    base.double_sided = surface.cull_mode == 2;
    base.uv_transform = Affine2::from_scale_angle_translation(
        Vec2::from_array(surface.uv_scale),
        0.0,
        Vec2::from_array(surface.uv_offset),
    );

    let ext = &mut mat.extension;
    ext.cull_mode = surface.cull_mode;
    ext.shader_defs = surface.shader_defs;
    ext.params = uniforms
        .map(|u| u.params.map(Vec4::from_array))
        .unwrap_or_default();

    // Cold path: re-resolve shader/texture handles only on creation, COW fork, or Changed<SurfaceAssets>.
    if reload_assets {
        ext.vert_shader =
            assets_comp.and_then(|a| load_opt_asset::<Shader>(server, &a.vert_shader));
        ext.frag_shader =
            assets_comp.and_then(|a| load_opt_asset::<Shader>(server, &a.frag_shader));
        let [tex0, tex1, tex2, tex3] = assets_comp
            .map(|a| {
                a.tex_paths
                    .each_ref()
                    .map(|p| load_opt_asset::<Image>(server, p))
            })
            .unwrap_or([None, None, None, None]);
        (ext.tex0, ext.tex1, ext.tex2, ext.tex3) =
            (tex0.clone(), tex1.clone(), tex2.clone(), tex3.clone());

        if assets_comp.is_some_and(|a| a.frag_shader.as_str().is_empty()) {
            base.base_color_texture = tex0;
            base.normal_map_texture = tex1;
            base.metallic_roughness_texture = tex2;
            base.emissive_texture = tex3;
        } else {
            base.base_color_texture = None;
            base.normal_map_texture = None;
            base.metallic_roughness_texture = None;
            base.emissive_texture = None;
        }
    }
}

/// Allocates a fresh [`AbstractMaterial`] populated from all present surface/uniform/asset components.
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn build_abstract_material(
    surface: &SurfaceParams,
    uniforms: Option<&ShaderUniforms>,
    assets_comp: Option<&SurfaceAssets>,
    server: Option<&AssetServer>,
) -> AbstractMaterial {
    let mut mat = AbstractMaterial {
        base: StandardMaterial::default(),
        extension: KalpaShaderExt::default(),
    };
    apply_surface_to_material(&mut mat, surface, uniforms, assets_comp, true, server);
    mat
}

/// Builds a cuboid mesh scaled by `[sx, sy, sz]` without panicking on zero dimensions.
#[cfg(feature = "bevy_pbr")]
#[inline]
fn build_cuboid_mesh(sx: f32, sy: f32, sz: f32) -> Mesh {
    let mut mesh = CuboidMeshBuilder::default().build();
    if let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for p in positions.iter_mut() {
            p[0] *= sx;
            p[1] *= sy;
            p[2] *= sz;
        }
    }
    mesh
}

/// Builds a procedural [`Mesh`] from a [`MeshSource`] primitive (`0..=3`, `5`, `6`).
#[cfg(feature = "bevy_pbr")]
#[inline]
fn build_primitive_mesh(src: &MeshSource) -> Option<Mesh> {
    match MeshKind::from_u8(src.kind)? {
        MeshKind::Cuboid => Some(build_cuboid_mesh(src.dims[0], src.dims[1], src.dims[2])),
        MeshKind::Sphere => Some(SphereMeshBuilder::new(src.dims[0], SphereKind::default()).build()),
        MeshKind::Plane3d => {
            Some(PlaneMeshBuilder::from_size(Vec2::new(src.dims[0], src.dims[2])).build())
        }
        MeshKind::Cylinder => Some(CylinderMeshBuilder::new(src.dims[0], src.dims[1], 32).build()),
        MeshKind::Capsule3d => {
            Some(Capsule3dMeshBuilder::new(src.dims[0], src.dims[1], 32, 16).build())
        }
        MeshKind::Rectangle => Some(RectangleMeshBuilder::new(src.dims[0], src.dims[1]).build()),
        MeshKind::Asset => None,
    }
}

/// Resolves or caches a [`Mesh`] handle from a [`MeshSource`] descriptor.
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
#[cfg_attr(not(feature = "profiling"), inline)]
fn build_mesh_handle(
    src: &MeshSource,
    mesh_cache: &mut MeshCache,
    meshes: &mut Assets<Mesh>,
    server: Option<&AssetServer>,
) -> Option<bevy_asset::Handle<Mesh>> {
    if src.kind == MeshKind::Asset as u8 {
        return load_opt_asset::<Mesh>(server, &src.path);
    }
    let key = MeshKey::from_mesh_source(src)?;
    let handle = mesh_cache.get_or_insert(key, meshes, || {
        build_primitive_mesh(src).unwrap_or_else(|| CuboidMeshBuilder::default().build())
    });
    Some(handle)
}

#[cfg(feature = "bevy_pbr")]
type SurfaceSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Option<&'static SurfaceParams>,
        Option<&'static ShaderUniforms>,
        Option<Ref<'static, SurfaceAssets>>,
        Option<&'static mut MeshMaterial3d<AbstractMaterial>>,
        Option<&'static OwnedMaterialHandle>,
    ),
    Or<(
        Changed<SurfaceParams>,
        Changed<ShaderUniforms>,
        Changed<SurfaceAssets>,
    )>,
>;

/// Synchronizes [`SurfaceParams`], [`ShaderUniforms`], and [`SurfaceAssets`] into [`AbstractMaterial`].
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_surface_materials(
    mut commands: Commands,
    mut cache: ResMut<SurfaceMaterialCache>,
    mut materials: Option<ResMut<Assets<AbstractMaterial>>>,
    asset_server: Option<Res<AssetServer>>,
    mut query: SurfaceSyncQuery,
) {
    if query.is_empty() {
        return;
    }
    let Some(ref mut materials) = materials else {
        return;
    };
    let server = asset_server.as_deref();
    let mut new_attachments = DeferredInserts::<MeshMaterial3d<AbstractMaterial>>::default();
    let mut new_owned = DeferredInserts::<OwnedMaterialHandle>::default();

    for (entity, surface, uniforms, assets_ref, mat_handle, owned) in &mut query {
        let surface_val = surface.unwrap_or(&DEFAULT_SURFACE);
        let assets_val = assets_ref.as_deref();
        let assets_changed = assets_ref.as_ref().is_some_and(Ref::is_changed);

        match (mat_handle, owned) {
            // State 3 (Owned): update dedicated material in-place; recreate only if removed externally.
            (Some(mut handle_comp), Some(_)) => {
                if let Some(mut mat) = materials.get_mut(&handle_comp.0) {
                    apply_surface_to_material(
                        &mut mat,
                        surface_val,
                        uniforms,
                        assets_val,
                        assets_changed,
                        server,
                    );
                } else {
                    handle_comp.0 = materials.add(build_abstract_material(
                        surface_val,
                        uniforms,
                        assets_val,
                        server,
                    ));
                }
            }
            // State 2 (Shared -> Owned): skip fork if key still matches shared handle; else COW-fork once.
            (Some(mut handle_comp), None) => {
                let key = SurfaceMaterialKey::from_components(surface_val, uniforms, assets_val);
                if cache.matches_handle(&key, &handle_comp.0) {
                    continue;
                }
                handle_comp.0 = materials.add(build_abstract_material(
                    surface_val,
                    uniforms,
                    assets_val,
                    server,
                ));
                new_owned.push(entity, OwnedMaterialHandle);
            }
            // State 1 (Unattached -> Shared): look up or allocate in the weak deduplication cache.
            (None, _) => {
                let key = SurfaceMaterialKey::from_components(surface_val, uniforms, assets_val);
                let handle = cache.get_or_insert_ref(&key, materials, || {
                    build_abstract_material(surface_val, uniforms, assets_val, server)
                });
                new_attachments.push(entity, MeshMaterial3d(handle));
            }
        }
    }

    new_attachments.flush(&mut commands);
    new_owned.flush(&mut commands);
}

/// Synchronizes changed [`MeshSource`] components into native Bevy [`Mesh3d`] handles.
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_meshes(
    mut commands: Commands,
    mut mesh_cache: ResMut<MeshCache>,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    asset_server: Option<Res<AssetServer>>,
    mut query: Query<(Entity, &MeshSource, Option<&mut Mesh3d>), Changed<MeshSource>>,
) {
    if query.is_empty() {
        return;
    }
    let Some(ref mut meshes) = meshes else {
        return;
    };
    let server = asset_server.as_deref();
    let mut new_meshes = DeferredInserts::<Mesh3d>::default();

    for (entity, src, existing) in &mut query {
        let Some(handle) = build_mesh_handle(src, &mut mesh_cache, meshes, server) else {
            continue;
        };
        if let Some(mut mesh3d) = existing {
            mesh3d.0 = handle;
        } else {
            new_meshes.push(entity, Mesh3d(handle));
        }
    }

    new_meshes.flush(&mut commands);
}

// ============================================================================
// 2. Lighting Sync (`bevy_light`)
// ============================================================================

#[cfg(feature = "bevy_light")]
type LightSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static LightParams,
        Option<&'static mut PointLight>,
        Option<&'static mut DirectionalLight>,
        Option<&'static mut SpotLight>,
    ),
    Changed<LightParams>,
>;

/// Synchronizes changed [`LightParams`] into Bevy [`PointLight`], [`DirectionalLight`], or [`SpotLight`].
#[cfg(feature = "bevy_light")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_lights(mut commands: Commands, mut query: LightSyncQuery) {
    if query.is_empty() {
        return;
    }
    for (entity, lp, point, dir, spot) in &mut query {
        let Some(kind) = LightKind::from_u8(lp.kind) else {
            continue;
        };
        let color = lp.color_bevy();
        let shadows = lp.shadows_enabled != 0;
        match kind {
            LightKind::Point => {
                if dir.is_some() {
                    commands.entity(entity).try_remove::<DirectionalLight>();
                }
                if spot.is_some() {
                    commands.entity(entity).try_remove::<SpotLight>();
                }
                apply_or_insert(&mut commands, entity, point, |pl| {
                    pl.color = color;
                    pl.intensity = lp.intensity;
                    pl.range = lp.range;
                    pl.shadow_maps_enabled = shadows;
                });
            }
            LightKind::Directional => {
                if point.is_some() {
                    commands.entity(entity).try_remove::<PointLight>();
                }
                if spot.is_some() {
                    commands.entity(entity).try_remove::<SpotLight>();
                }
                apply_or_insert(&mut commands, entity, dir, |dl| {
                    dl.color = color;
                    dl.illuminance = lp.intensity;
                    dl.shadow_maps_enabled = shadows;
                });
            }
            LightKind::Spot => {
                if point.is_some() {
                    commands.entity(entity).try_remove::<PointLight>();
                }
                if dir.is_some() {
                    commands.entity(entity).try_remove::<DirectionalLight>();
                }
                apply_or_insert(&mut commands, entity, spot, |sl| {
                    sl.color = color;
                    sl.intensity = lp.intensity;
                    sl.range = lp.range;
                    sl.inner_angle = lp.inner_angle;
                    sl.outer_angle = lp.outer_angle;
                    sl.shadow_maps_enabled = shadows;
                });
            }
        }
    }
}

/// Synchronizes [`KalpaNotShadowCaster`] with Bevy's [`NotShadowCaster`] marker.
#[cfg(feature = "bevy_light")]
pub(crate) fn sync_not_shadow_caster(
    commands: Commands,
    added: Query<Entity, (With<KalpaNotShadowCaster>, Without<NotShadowCaster>)>,
    removed: RemovedComponents<KalpaNotShadowCaster>,
) {
    sync_tag_component::<KalpaNotShadowCaster, NotShadowCaster>(commands, added, removed);
}

/// Synchronizes [`AmbientParams`] resource changes into Bevy's [`GlobalAmbientLight`].
#[cfg(feature = "bevy_light")]
pub(crate) fn sync_ambient_light(
    ambient: Option<Res<AmbientParams>>,
    mut global: Option<ResMut<GlobalAmbientLight>>,
) {
    let Some(ambient) = ambient else {
        return;
    };
    if !ambient.is_changed() {
        return;
    }
    if let Some(ref mut global) = global {
        global.color = linear_rgba_color(ambient.color);
        global.brightness = ambient.brightness;
    }
}

// ============================================================================
// 3. Camera & Visibility Sync (`bevy_camera`)
// ============================================================================

#[cfg(feature = "bevy_camera")]
type CameraSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static CameraParams,
        Option<&'static mut Camera>,
        Option<&'static mut Projection>,
        Option<&'static Camera3d>,
        Option<&'static Camera2d>,
        Option<&'static Hdr>,
    ),
    Changed<CameraParams>,
>;

/// Synchronizes changed [`CameraParams`] into Bevy [`Camera3d`]/[`Camera2d`], [`Camera`], [`Hdr`],
/// and [`Projection`].
#[cfg(feature = "bevy_camera")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_cameras(mut commands: Commands, mut query: CameraSyncQuery) {
    if query.is_empty() {
        return;
    }
    for (entity, cp, cam, proj, cam3d, cam2d, hdr) in &mut query {
        let clear_color = cp.clear_color_config();
        let is_active = cp.active != 0;
        let order = cp.order as isize;
        let want_hdr = cp.hdr != 0;

        if want_hdr && hdr.is_none() {
            commands.entity(entity).insert(Hdr);
        } else if !want_hdr && hdr.is_some() {
            commands.entity(entity).try_remove::<Hdr>();
        }

        let is_2d = cp.projection_mode == 2;
        let projection = match cp.projection_mode {
            1 => Projection::Orthographic(cp.orthographic_3d_projection()),
            2 => Projection::Orthographic(cp.orthographic_2d_projection()),
            _ => Projection::Perspective(cp.perspective_projection()),
        };

        if is_2d {
            if cam3d.is_some() {
                commands.entity(entity).try_remove::<Camera3d>();
            }
            if cam2d.is_none() {
                if let Some(mut existing_cam) = cam {
                    existing_cam.clear_color = clear_color;
                    existing_cam.is_active = is_active;
                    existing_cam.order = order;
                    commands.entity(entity).insert((Camera2d, projection));
                } else {
                    commands.entity(entity).insert((
                        Camera2d,
                        Camera {
                            clear_color,
                            is_active,
                            order,
                            ..Default::default()
                        },
                        projection,
                    ));
                }
                continue;
            }
        } else {
            if cam2d.is_some() {
                commands.entity(entity).try_remove::<Camera2d>();
            }
            if cam3d.is_none() {
                // Insert `Camera3d::default()` atomically alongside `Camera` so `Camera3d`'s required
                // `CameraRenderGraph` attaches before `Camera`'s `on_add` hook fires.
                if let Some(mut existing_cam) = cam {
                    existing_cam.clear_color = clear_color;
                    existing_cam.is_active = is_active;
                    existing_cam.order = order;
                    commands
                        .entity(entity)
                        .insert((Camera3d::default(), projection));
                } else {
                    commands.entity(entity).insert((
                        Camera3d::default(),
                        Camera {
                            clear_color,
                            is_active,
                            order,
                            ..Default::default()
                        },
                        projection,
                    ));
                }
                continue;
            }
        }

        apply_or_insert(&mut commands, entity, cam, |c| {
            c.clear_color = clear_color;
            c.is_active = is_active;
            c.order = order;
        });

        if let Some(mut existing_proj) = proj {
            *existing_proj = projection;
        } else {
            commands.entity(entity).insert(projection);
        }
    }
}

/// Synchronizes [`KalpaHidden`] tag additions/removals into [`Visibility::Hidden`] / [`Visibility::Inherited`].
#[cfg(feature = "bevy_camera")]
pub(crate) fn sync_visibility(
    mut commands: Commands,
    added: Query<(Entity, Option<&mut Visibility>), Added<KalpaHidden>>,
    mut removed: RemovedComponents<KalpaHidden>,
    mut vis_query: Query<&mut Visibility, Without<KalpaHidden>>,
) {
    for (entity, vis) in added {
        if let Some(mut v) = vis {
            *v = Visibility::Hidden;
        } else {
            commands.entity(entity).insert(Visibility::Hidden);
        }
    }
    for entity in removed.read() {
        if let Ok(mut v) = vis_query.get_mut(entity) {
            *v = Visibility::Inherited;
        }
    }
}
