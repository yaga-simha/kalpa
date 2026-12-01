//! `PostUpdate` `Changed<T>` sync systems bridging POD components to Bevy `0.20.1` render,
//! light, and camera types.
#![forbid(unsafe_code)]

#[cfg(feature = "bevy_pbr")]
use bevy_asset::{AssetServer, Assets, Handle};
#[cfg(feature = "bevy_camera")]
use bevy_camera::{Camera, Camera2d, Camera3d, Hdr, Projection, visibility::Visibility};
#[cfg(any(feature = "bevy_pbr", feature = "bevy_light", feature = "bevy_camera"))]
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
#[cfg(feature = "bevy_pbr")]
use bevy_image::Image;
#[cfg(feature = "bevy_light")]
use bevy_light::{
    DirectionalLight, GlobalAmbientLight, NotShadowCaster, PointLight, SpotLight, SunDisk,
};
#[cfg(feature = "bevy_pbr")]
use bevy_math::{Affine2, Mat2, Vec2, Vec4};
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
    AbstractMaterial, KalpaShaderExt, MeshCache, MeshKey, OwnedMaterialHandle,
    SurfaceMaterialCache, SurfaceOnlyKey,
};
#[cfg(feature = "bevy_pbr")]
use crate::sync_util::load_opt_asset;
#[cfg(feature = "bevy_light")]
use crate::sync_util::sync_tag_component;
#[cfg(any(feature = "bevy_pbr", feature = "bevy_light", feature = "bevy_camera"))]
use crate::sync_util::{DeferredInserts, mutate_contiguous_at, table_has_changes};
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

/// Constructs a scale+translation `Affine2` without computing `sin_cos(0.0)`.
#[cfg(feature = "bevy_pbr")]
#[inline]
fn uv_affine(uv_scale: [f32; 2], uv_offset: [f32; 2]) -> Affine2 {
    Affine2 {
        matrix2: Mat2::from_diagonal(Vec2::from_array(uv_scale)),
        translation: Vec2::from_array(uv_offset),
    }
}

/// Fast-path hot update for [`OwnedMaterialHandle`] entities that have only [`SurfaceParams`]
/// (no [`ShaderUniforms`] and no [`SurfaceAssets`]), avoiding `sin_cos(0.0)` and 128-byte
/// `ext.params` writes.
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
#[cfg_attr(not(feature = "profiling"), inline)]
fn apply_hot_surface_only(mat: &mut AbstractMaterial, surface: &SurfaceParams) {
    let base = &mut mat.base;
    base.base_color = surface.base_color_bevy();
    base.emissive = surface.emissive_bevy();
    base.metallic = surface.metallic;
    base.perceptual_roughness = surface.roughness;
    base.unlit = surface.unlit != 0;
    base.alpha_mode = surface.alpha_mode_bevy();
    base.cull_mode = surface.cull_mode_bevy();
    base.double_sided = surface.cull_mode == 2;
    base.uv_transform = uv_affine(surface.uv_scale, surface.uv_offset);

    let ext = &mut mat.extension;
    if ext.cull_mode != surface.cull_mode {
        ext.cull_mode = surface.cull_mode;
    }
    if ext.shader_defs != surface.shader_defs {
        ext.shader_defs = surface.shader_defs;
    }
}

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
    base.uv_transform = uv_affine(surface.uv_scale, surface.uv_offset);

    let ext = &mut mat.extension;
    if ext.cull_mode != surface.cull_mode {
        ext.cull_mode = surface.cull_mode;
    }
    if ext.shader_defs != surface.shader_defs {
        ext.shader_defs = surface.shader_defs;
    }
    if let Some(u) = uniforms {
        ext.params = u.params.map(Vec4::from_array);
    } else if reload_assets && ext.params != [Vec4::ZERO; 8] {
        ext.params = [Vec4::ZERO; 8];
    }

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
    if uniforms.is_none() && assets_comp.is_none() {
        apply_hot_surface_only(&mut mat, surface);
    } else {
        apply_surface_to_material(&mut mat, surface, uniforms, assets_comp, true, server);
    }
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
        MeshKind::Sphere => {
            Some(SphereMeshBuilder::new(src.dims[0], SphereKind::default()).build())
        }
        MeshKind::Plane3d => {
            let subdivs = if src.dims[1].is_finite() && src.dims[1] > 0.0 {
                (src.dims[1].floor() as u32).min(256)
            } else {
                0
            };
            Some(
                PlaneMeshBuilder::from_size(Vec2::new(src.dims[0], src.dims[2]))
                    .subdivisions(subdivs)
                    .build(),
            )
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
) -> Option<Handle<Mesh>> {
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
        Option<Ref<'static, SurfaceParams>>,
        Option<Ref<'static, ShaderUniforms>>,
        Option<Ref<'static, SurfaceAssets>>,
        Option<&'static mut MeshMaterial3d<AbstractMaterial>>,
        Has<OwnedMaterialHandle>,
    ),
    Or<(
        With<SurfaceParams>,
        With<ShaderUniforms>,
        With<SurfaceAssets>,
    )>,
>;

/// Bundled `SystemParam` for PBR material and mesh synchronization.
#[cfg(feature = "bevy_pbr")]
#[derive(SystemParam)]
pub(crate) struct PbrSyncParams<'w, 's> {
    cache: ResMut<'w, SurfaceMaterialCache>,
    materials: Option<ResMut<'w, Assets<AbstractMaterial>>>,
    surface_query: SurfaceSyncQuery<'w, 's>,
    removed_uniforms: RemovedComponents<'w, 's, ShaderUniforms>,
    removed_assets: RemovedComponents<'w, 's, SurfaceAssets>,
    mesh_cache: ResMut<'w, MeshCache>,
    meshes: Option<ResMut<'w, Assets<Mesh>>>,
    mesh_query: Query<
        'w,
        's,
        (
            Entity,
            Ref<'static, MeshSource>,
            Option<&'static mut Mesh3d>,
        ),
    >,
}

/// Synchronizes [`SurfaceParams`], [`ShaderUniforms`], and [`SurfaceAssets`] into [`AbstractMaterial`].
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_surface_materials(
    commands: &mut Commands,
    cache: &mut SurfaceMaterialCache,
    materials: Option<&mut Assets<AbstractMaterial>>,
    server: Option<&AssetServer>,
    query: &mut SurfaceSyncQuery,
    removed_uniforms: &mut RemovedComponents<ShaderUniforms>,
    removed_assets: &mut RemovedComponents<SurfaceAssets>,
) {
    let Some(materials) = materials else {
        return;
    };

    // Rare path: reset uniforms/assets if those optional components were removed from owned entities.
    if !removed_uniforms.is_empty() {
        for entity in removed_uniforms.read() {
            if let Ok((_, _, _, _, Some(handle), true)) = query.get(entity)
                && let Some(mut mat) = materials.get_mut(&handle.0)
            {
                mat.extension.params = [Vec4::ZERO; 8];
            }
        }
    }
    if !removed_assets.is_empty() {
        for entity in removed_assets.read() {
            if let Ok((_, s_opt, u_opt, a_opt, Some(handle), true)) = query.get(entity)
                && let Some(mut mat) = materials.get_mut(&handle.0)
            {
                let surface_val = s_opt.as_deref().unwrap_or(&DEFAULT_SURFACE);
                apply_surface_to_material(
                    &mut mat,
                    surface_val,
                    u_opt.as_deref(),
                    a_opt.as_deref(),
                    true,
                    server,
                );
            }
        }
    }

    let Ok(iter) = query.contiguous_iter_mut() else {
        return;
    };

    let mut new_attachments = DeferredInserts::<MeshMaterial3d<AbstractMaterial>>::default();
    let mut new_owned = DeferredInserts::<OwnedMaterialHandle>::default();
    let mut last_surface_only: Option<(SurfaceOnlyKey, Handle<AbstractMaterial>)> = None;

    for (entities, surface_opt, uniforms_opt, assets_opt, mat_handle_opt, is_owned) in iter {
        let len = entities.len();
        if len == 0 {
            continue;
        }

        // O(1) table-level summary tick gate: skips untouched 10k-entity tables in ~2 ns.
        let s_parts = surface_opt.map(ContiguousRef::split);
        let u_parts = uniforms_opt.map(ContiguousRef::split);
        let a_parts = assets_opt.map(ContiguousRef::split);
        let s_table_changed = s_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
        let u_table_changed = u_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
        let a_table_changed = a_parts.as_ref().is_some_and(|(_, t)| table_has_changes(t));
        if !s_table_changed && !u_table_changed && !a_table_changed {
            continue;
        }

        // Fast paths hoisted per-table for the 99% `SurfaceParams`-only case (no uniforms/assets).
        if u_parts.is_none()
            && a_parts.is_none()
            && let Some((surfaces, s_ticks)) = s_parts
        {
            let s_changed = s_ticks.changed();
            let s_last = s_ticks.last_run();
            let s_this = s_ticks.this_run();

            match (mat_handle_opt, is_owned) {
                // State 3 Fast Path (Owned, SurfaceParams-only): tight slice update in-place.
                (Some(mut handles), true) => {
                    for i in 0..len {
                        if !s_changed[i].is_newer_than(s_last, s_this) {
                            continue;
                        }
                        let surface = &surfaces[i];
                        if let Some(mut mat) = materials.get_mut(&handles[i].0) {
                            apply_hot_surface_only(&mut mat, surface);
                        } else {
                            let new_h =
                                materials.add(build_abstract_material(surface, None, None, server));
                            mutate_contiguous_at(&mut handles, i, |h| h.0 = new_h);
                        }
                    }
                }
                // State 2 Fast Path (Shared -> Owned COW, SurfaceParams-only): 56 B key lookup.
                (Some(mut handles), false) => {
                    new_owned.set_capacity_hint(len);
                    for i in 0..len {
                        if !s_changed[i].is_newer_than(s_last, s_this) {
                            continue;
                        }
                        let surface = &surfaces[i];
                        let key = SurfaceOnlyKey::from_surface(surface);
                        if cache.matches_surface_only(&key, &handles[i].0) {
                            continue;
                        }
                        let new_h =
                            materials.add(build_abstract_material(surface, None, None, server));
                        mutate_contiguous_at(&mut handles, i, |h| h.0 = new_h);
                        new_owned.push(entities[i], OwnedMaterialHandle);
                    }
                }
                // State 1 Fast Path (Unattached -> Shared, SurfaceParams-only): 56 B key + MRU + zero-alloc Weak upgrade.
                (None, _) => {
                    new_attachments.set_capacity_hint(len);
                    for i in 0..len {
                        if !s_changed[i].is_newer_than(s_last, s_this) {
                            continue;
                        }
                        let surface = &surfaces[i];
                        let key = SurfaceOnlyKey::from_surface(surface);
                        let handle = if let Some((ref prev_key, ref prev_handle)) =
                            last_surface_only
                            && *prev_key == key
                            && materials.contains(prev_handle.id())
                        {
                            prev_handle.clone()
                        } else {
                            let h = cache.get_or_insert_surface_only(&key, materials, || {
                                build_abstract_material(surface, None, None, server)
                            });
                            last_surface_only = Some((key, h.clone()));
                            h
                        };
                        new_attachments.push(entities[i], MeshMaterial3d(handle));
                    }
                }
            }
            continue;
        }

        // General path (tables that include `ShaderUniforms` and/or `SurfaceAssets`).
        match (mat_handle_opt, is_owned) {
            (Some(mut handles), true) => {
                for i in 0..len {
                    let sc = s_table_changed
                        && s_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let uc = u_table_changed
                        && u_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let ac = a_table_changed
                        && a_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    if !sc && !uc && !ac {
                        continue;
                    }
                    let surface_val = s_parts.as_ref().map_or(&DEFAULT_SURFACE, |(s, _)| &s[i]);
                    let uniforms = u_parts.as_ref().map(|(u, _)| &u[i]);
                    let assets_val = a_parts.as_ref().map(|(a, _)| &a[i]);

                    if let Some(mut mat) = materials.get_mut(&handles[i].0) {
                        apply_surface_to_material(
                            &mut mat,
                            surface_val,
                            uniforms,
                            assets_val,
                            ac,
                            server,
                        );
                    } else {
                        let new_h = materials.add(build_abstract_material(
                            surface_val,
                            uniforms,
                            assets_val,
                            server,
                        ));
                        mutate_contiguous_at(&mut handles, i, |h| h.0 = new_h);
                    }
                }
            }
            (Some(mut handles), false) => {
                new_owned.set_capacity_hint(len);
                for i in 0..len {
                    let sc = s_table_changed
                        && s_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let uc = u_table_changed
                        && u_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let ac = a_table_changed
                        && a_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    if !sc && !uc && !ac {
                        continue;
                    }
                    let surface_val = s_parts.as_ref().map_or(&DEFAULT_SURFACE, |(s, _)| &s[i]);
                    let uniforms = u_parts.as_ref().map(|(u, _)| &u[i]);
                    let assets_val = a_parts.as_ref().map(|(a, _)| &a[i]);

                    let key =
                        SurfaceMaterialKey::from_components(surface_val, uniforms, assets_val);
                    if cache.matches_handle(&key, &handles[i].0) {
                        continue;
                    }
                    let new_h = materials.add(build_abstract_material(
                        surface_val,
                        uniforms,
                        assets_val,
                        server,
                    ));
                    mutate_contiguous_at(&mut handles, i, |h| h.0 = new_h);
                    new_owned.push(entities[i], OwnedMaterialHandle);
                }
            }
            (None, _) => {
                new_attachments.set_capacity_hint(len);
                for i in 0..len {
                    let sc = s_table_changed
                        && s_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let uc = u_table_changed
                        && u_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    let ac = a_table_changed
                        && a_parts.as_ref().is_some_and(|(_, t)| {
                            t.changed()[i].is_newer_than(t.last_run(), t.this_run())
                        });
                    if !sc && !uc && !ac {
                        continue;
                    }
                    let surface_val = s_parts.as_ref().map_or(&DEFAULT_SURFACE, |(s, _)| &s[i]);
                    let uniforms = u_parts.as_ref().map(|(u, _)| &u[i]);
                    let assets_val = a_parts.as_ref().map(|(a, _)| &a[i]);

                    let key =
                        SurfaceMaterialKey::from_components(surface_val, uniforms, assets_val);
                    let handle = cache.get_or_insert_ref(&key, materials, || {
                        build_abstract_material(surface_val, uniforms, assets_val, server)
                    });
                    new_attachments.push(entities[i], MeshMaterial3d(handle));
                }
            }
        }
    }

    new_attachments.flush(commands);
    new_owned.flush(commands);
}

/// Synchronizes changed [`MeshSource`] components into native Bevy [`Mesh3d`] handles.
#[cfg(feature = "bevy_pbr")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_meshes(
    commands: &mut Commands,
    mesh_cache: &mut MeshCache,
    meshes: Option<&mut Assets<Mesh>>,
    server: Option<&AssetServer>,
    query: &mut Query<(
        Entity,
        Ref<'static, MeshSource>,
        Option<&'static mut Mesh3d>,
    )>,
) {
    let Some(meshes) = meshes else {
        return;
    };
    let Ok(iter) = query.contiguous_iter_mut() else {
        return;
    };
    let mut new_meshes = DeferredInserts::<Mesh3d>::default();

    for (entities, src_ref, existing_opt) in iter {
        let (srcs, ticks) = ContiguousRef::split(src_ref);
        if !table_has_changes(&ticks) {
            continue;
        }
        let changed = ticks.changed();
        let last_run = ticks.last_run();
        let this_run = ticks.this_run();

        if let Some(mut existing) = existing_opt {
            for i in 0..srcs.len() {
                if !changed[i].is_newer_than(last_run, this_run) {
                    continue;
                }
                let Some(handle) = build_mesh_handle(&srcs[i], mesh_cache, meshes, server) else {
                    continue;
                };
                mutate_contiguous_at(&mut existing, i, |m| m.0 = handle);
            }
        } else {
            new_meshes.set_capacity_hint(srcs.len());
            for i in 0..srcs.len() {
                if !changed[i].is_newer_than(last_run, this_run) {
                    continue;
                }
                let Some(handle) = build_mesh_handle(&srcs[i], mesh_cache, meshes, server) else {
                    continue;
                };
                new_meshes.push(entities[i], Mesh3d(handle));
            }
        }
    }

    new_meshes.flush(commands);
}

#[cfg(feature = "bevy_pbr")]
impl PbrSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands, server: Option<&AssetServer>) {
        sync_surface_materials(
            commands,
            &mut self.cache,
            self.materials.as_deref_mut(),
            server,
            &mut self.surface_query,
            &mut self.removed_uniforms,
            &mut self.removed_assets,
        );
        sync_meshes(
            commands,
            &mut self.mesh_cache,
            self.meshes.as_deref_mut(),
            server,
            &mut self.mesh_query,
        );
    }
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
        Ref<'static, LightParams>,
        Option<&'static mut PointLight>,
        Option<&'static mut DirectionalLight>,
        Option<&'static mut SpotLight>,
    ),
>;

/// Bundled `SystemParam` for lighting, shadow-caster tag, and global ambient light sync.
#[cfg(feature = "bevy_light")]
#[derive(SystemParam)]
pub(crate) struct LightSyncParams<'w, 's> {
    lights: LightSyncQuery<'w, 's>,
    added_not_shadow: Query<'w, 's, Entity, (With<KalpaNotShadowCaster>, Without<NotShadowCaster>)>,
    removed_not_shadow: RemovedComponents<'w, 's, KalpaNotShadowCaster>,
    ambient: Option<Res<'w, AmbientParams>>,
    global_ambient: Option<ResMut<'w, GlobalAmbientLight>>,
}

/// Synchronizes changed [`LightParams`] into Bevy [`PointLight`], [`DirectionalLight`], or [`SpotLight`].
#[cfg(feature = "bevy_light")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_lights(commands: &mut Commands, query: &mut LightSyncQuery) {
    let Ok(iter) = query.contiguous_iter_mut() else {
        return;
    };

    let mut new_points = DeferredInserts::<PointLight>::default();
    let mut new_dirs = DeferredInserts::<(DirectionalLight, SunDisk)>::default();
    let mut new_spots = DeferredInserts::<SpotLight>::default();

    for (entities, lp_ref, mut point_opt, mut dir_opt, mut spot_opt) in iter {
        let (lps, ticks) = ContiguousRef::split(lp_ref);
        if !table_has_changes(&ticks) {
            continue;
        }
        let changed = ticks.changed();
        let last_run = ticks.last_run();
        let this_run = ticks.this_run();
        let has_point = point_opt.is_some();
        let has_dir = dir_opt.is_some();
        let has_spot = spot_opt.is_some();

        if !has_point && !has_dir && !has_spot {
            let hint = lps.len();
            new_points.set_capacity_hint(hint);
            new_dirs.set_capacity_hint(hint);
            new_spots.set_capacity_hint(hint);
        }

        for i in 0..lps.len() {
            if !changed[i].is_newer_than(last_run, this_run) {
                continue;
            }
            let lp = &lps[i];
            let Some(kind) = LightKind::from_u8(lp.kind) else {
                continue;
            };
            let entity = entities[i];
            let color = lp.color_bevy();
            let shadows = lp.shadows_enabled != 0;

            match kind {
                LightKind::Point => {
                    if has_dir {
                        commands.entity(entity).try_remove::<DirectionalLight>();
                    }
                    if has_spot {
                        commands.entity(entity).try_remove::<SpotLight>();
                    }
                    if let Some(ref mut pts) = point_opt {
                        mutate_contiguous_at(pts, i, |pl| {
                            pl.color = color;
                            pl.intensity = lp.intensity;
                            pl.range = lp.range;
                            pl.shadow_maps_enabled = shadows;
                        });
                    } else {
                        new_points.push(
                            entity,
                            PointLight {
                                color,
                                intensity: lp.intensity,
                                range: lp.range,
                                shadow_maps_enabled: shadows,
                                ..Default::default()
                            },
                        );
                    }
                }
                LightKind::Directional => {
                    if has_point {
                        commands.entity(entity).try_remove::<PointLight>();
                    }
                    if has_spot {
                        commands.entity(entity).try_remove::<SpotLight>();
                    }
                    if let Some(ref mut dirs) = dir_opt {
                        mutate_contiguous_at(dirs, i, |dl| {
                            dl.color = color;
                            dl.illuminance = lp.intensity;
                            dl.shadow_maps_enabled = shadows;
                        });
                    } else {
                        new_dirs.push(
                            entity,
                            (
                                DirectionalLight {
                                    color,
                                    illuminance: lp.intensity,
                                    shadow_maps_enabled: shadows,
                                    ..Default::default()
                                },
                                SunDisk::EARTH,
                            ),
                        );
                    }
                }
                LightKind::Spot => {
                    if has_point {
                        commands.entity(entity).try_remove::<PointLight>();
                    }
                    if has_dir {
                        commands.entity(entity).try_remove::<DirectionalLight>();
                    }
                    if let Some(ref mut spots) = spot_opt {
                        mutate_contiguous_at(spots, i, |sl| {
                            sl.color = color;
                            sl.intensity = lp.intensity;
                            sl.range = lp.range;
                            sl.inner_angle = lp.inner_angle;
                            sl.outer_angle = lp.outer_angle;
                            sl.shadow_maps_enabled = shadows;
                        });
                    } else {
                        new_spots.push(
                            entity,
                            SpotLight {
                                color,
                                intensity: lp.intensity,
                                range: lp.range,
                                inner_angle: lp.inner_angle,
                                outer_angle: lp.outer_angle,
                                shadow_maps_enabled: shadows,
                                ..Default::default()
                            },
                        );
                    }
                }
            }
        }
    }

    new_points.flush(commands);
    new_dirs.flush(commands);
    new_spots.flush(commands);
}

#[cfg(feature = "bevy_light")]
impl LightSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands) {
        sync_lights(commands, &mut self.lights);
        sync_tag_component::<KalpaNotShadowCaster, NotShadowCaster>(
            commands,
            &self.added_not_shadow,
            &mut self.removed_not_shadow,
        );
        if let Some(ref ambient) = self.ambient
            && ambient.is_changed()
            && let Some(ref mut global) = self.global_ambient
        {
            global.color = linear_rgba_color(ambient.color);
            global.brightness = ambient.brightness;
        }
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
        Ref<'static, CameraParams>,
        Option<&'static mut Camera>,
        Option<&'static mut Projection>,
        Has<Camera3d>,
        Has<Camera2d>,
        Has<Hdr>,
    ),
>;

/// Bundled `SystemParam` for camera and visibility synchronization.
#[cfg(feature = "bevy_camera")]
#[derive(SystemParam)]
pub(crate) struct CameraSyncParams<'w, 's> {
    cameras: CameraSyncQuery<'w, 's>,
    added_hidden: Query<'w, 's, (Entity, Option<&'static mut Visibility>), Added<KalpaHidden>>,
    removed_hidden: RemovedComponents<'w, 's, KalpaHidden>,
    vis_query: Query<'w, 's, &'static mut Visibility, Without<KalpaHidden>>,
}

#[cfg(feature = "bevy_camera")]
#[inline]
fn update_projection_in_place(proj: &mut Projection, cp: &CameraParams) {
    match cp.projection_mode {
        1 => match proj {
            Projection::Orthographic(o) => {
                o.scale = cp.ortho_scale;
                o.near = cp.near;
                o.far = cp.far;
            }
            _ => *proj = Projection::Orthographic(cp.orthographic_3d_projection()),
        },
        2 => match proj {
            Projection::Orthographic(o) => {
                o.scale = cp.ortho_scale;
                o.near = -cp.far.abs();
                o.far = cp.far;
            }
            _ => *proj = Projection::Orthographic(cp.orthographic_2d_projection()),
        },
        _ => match proj {
            Projection::Perspective(p) => {
                p.fov = cp.fov_deg.to_radians();
                p.near = cp.near;
                p.far = cp.far;
            }
            _ => *proj = Projection::Perspective(cp.perspective_projection()),
        },
    }
}

/// Synchronizes changed [`CameraParams`] into Bevy [`Camera3d`]/[`Camera2d`], [`Camera`], [`Hdr`],
/// and [`Projection`].
#[cfg(feature = "bevy_camera")]
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn sync_cameras(commands: &mut Commands, query: &mut CameraSyncQuery) {
    let Ok(iter) = query.contiguous_iter_mut() else {
        return;
    };

    let mut new_3d_full = DeferredInserts::<(Camera3d, Camera, Projection)>::default();
    let mut new_2d_full = DeferredInserts::<(Camera2d, Camera, Projection)>::default();
    let mut new_hdr = DeferredInserts::<Hdr>::default();

    for (entities, cp_ref, mut cam_opt, mut proj_opt, has_cam3d, has_cam2d, has_hdr) in iter {
        let (cps, ticks) = ContiguousRef::split(cp_ref);
        if !table_has_changes(&ticks) {
            continue;
        }
        let changed = ticks.changed();
        let last_run = ticks.last_run();
        let this_run = ticks.this_run();

        if !has_cam3d && !has_cam2d && cam_opt.is_none() {
            new_3d_full.set_capacity_hint(cps.len());
            new_2d_full.set_capacity_hint(cps.len());
        }
        if !has_hdr {
            new_hdr.set_capacity_hint(cps.len());
        }

        for i in 0..cps.len() {
            if !changed[i].is_newer_than(last_run, this_run) {
                continue;
            }
            let entity = entities[i];
            let cp = &cps[i];
            let clear_color = cp.clear_color_config();
            let is_active = cp.active != 0;
            let order = cp.order as isize;
            let want_hdr = cp.hdr != 0;

            if want_hdr && !has_hdr {
                new_hdr.push(entity, Hdr);
            } else if !want_hdr && has_hdr {
                commands.entity(entity).try_remove::<Hdr>();
            }

            let is_2d = cp.projection_mode == 2;

            if is_2d {
                if has_cam3d {
                    commands.entity(entity).try_remove::<Camera3d>();
                }
                if !has_cam2d {
                    let projection = Projection::Orthographic(cp.orthographic_2d_projection());
                    if let Some(ref mut cams) = cam_opt {
                        mutate_contiguous_at(cams, i, |c| {
                            c.clear_color = clear_color;
                            c.is_active = is_active;
                            c.order = order;
                        });
                        commands.entity(entity).insert((Camera2d, projection));
                    } else {
                        new_2d_full.push(
                            entity,
                            (
                                Camera2d,
                                Camera {
                                    clear_color,
                                    is_active,
                                    order,
                                    ..Default::default()
                                },
                                projection,
                            ),
                        );
                    }
                    continue;
                }
            } else {
                if has_cam2d {
                    commands.entity(entity).try_remove::<Camera2d>();
                }
                if !has_cam3d {
                    let projection = if cp.projection_mode == 1 {
                        Projection::Orthographic(cp.orthographic_3d_projection())
                    } else {
                        Projection::Perspective(cp.perspective_projection())
                    };
                    if let Some(ref mut cams) = cam_opt {
                        mutate_contiguous_at(cams, i, |c| {
                            c.clear_color = clear_color;
                            c.is_active = is_active;
                            c.order = order;
                        });
                        commands
                            .entity(entity)
                            .insert((Camera3d::default(), projection));
                    } else {
                        new_3d_full.push(
                            entity,
                            (
                                Camera3d::default(),
                                Camera {
                                    clear_color,
                                    is_active,
                                    order,
                                    ..Default::default()
                                },
                                projection,
                            ),
                        );
                    }
                    continue;
                }
            }

            if let Some(ref mut cams) = cam_opt {
                mutate_contiguous_at(cams, i, |c| {
                    c.clear_color = clear_color;
                    c.is_active = is_active;
                    c.order = order;
                });
            } else {
                commands.entity(entity).insert(Camera {
                    clear_color,
                    is_active,
                    order,
                    ..Default::default()
                });
            }

            if let Some(ref mut projs) = proj_opt {
                mutate_contiguous_at(projs, i, |p| update_projection_in_place(p, cp));
            } else {
                let projection = match cp.projection_mode {
                    1 => Projection::Orthographic(cp.orthographic_3d_projection()),
                    2 => Projection::Orthographic(cp.orthographic_2d_projection()),
                    _ => Projection::Perspective(cp.perspective_projection()),
                };
                commands.entity(entity).insert(projection);
            }
        }
    }

    new_3d_full.flush(commands);
    new_2d_full.flush(commands);
    new_hdr.flush(commands);
}

#[cfg(feature = "bevy_camera")]
impl CameraSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands) {
        sync_cameras(commands, &mut self.cameras);
        if !self.added_hidden.is_empty() {
            let mut new_hidden = DeferredInserts::<Visibility>::default();
            for (entity, vis) in &mut self.added_hidden {
                if let Some(mut v) = vis {
                    *v = Visibility::Hidden;
                } else {
                    new_hidden.push(entity, Visibility::Hidden);
                }
            }
            new_hidden.flush(commands);
        }
        if !self.removed_hidden.is_empty() {
            for entity in self.removed_hidden.read() {
                if let Ok(mut v) = self.vis_query.get_mut(entity) {
                    *v = Visibility::Inherited;
                }
            }
        }
    }
}
