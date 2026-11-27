//! `PostUpdate` `Changed<T>` sync systems for `AbstractMaterial`, `MeshSource`,
//! `LightParams`, and `CameraParams`.
#![forbid(unsafe_code)]

use bevy::camera::{ClearColorConfig, PerspectiveProjection, Projection};
use bevy::material::AlphaMode;
use bevy::prelude::*;
use bevy::shader::Shader;

use crate::material::{
    AbstractMaterial, KalpaShaderExt, OwnedMaterialHandle, SurfaceMaterialCache, cull_mode_from_u8,
};
use crate::{
    CameraParams, LightParams, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceMaterialKey,
    SurfaceParams,
};

fn load_opt_asset<A: Asset>(
    server: Option<&AssetServer>,
    path: &kalpa_abi::InlineStr<128>,
) -> Option<Handle<A>> {
    let s = path.as_str();
    if s.is_empty() {
        return None;
    }
    server.map(|srv| srv.load::<A>(s.to_owned()))
}

fn apply_surface_to_material(
    mat: &mut AbstractMaterial,
    surface: &SurfaceParams,
    uniforms: Option<&ShaderUniforms>,
    assets_comp: Option<&SurfaceAssets>,
    reload_assets: bool,
    server: Option<&AssetServer>,
) {
    let base = &mut mat.base;
    base.base_color = Color::linear_rgba(
        surface.base_color[0],
        surface.base_color[1],
        surface.base_color[2],
        surface.base_color[3],
    );
    base.emissive = LinearRgba::new(
        surface.emissive[0],
        surface.emissive[1],
        surface.emissive[2],
        surface.emissive[3],
    );
    base.metallic = surface.metallic;
    base.perceptual_roughness = surface.roughness;
    base.unlit = surface.unlit != 0;
    base.alpha_mode = match surface.alpha_mode {
        1 => AlphaMode::Mask(0.5),
        2 => AlphaMode::Blend,
        3 => AlphaMode::Add,
        _ => AlphaMode::Opaque,
    };
    base.cull_mode = cull_mode_from_u8(surface.cull_mode);
    base.double_sided = surface.cull_mode == 2;

    let ext = &mut mat.extension;
    ext.cull_mode = surface.cull_mode;
    ext.shader_defs = surface.shader_defs;
    ext.params = uniforms
        .map(|u| u.params.map(Vec4::from_array))
        .unwrap_or_default();

    if reload_assets {
        if let Some(a) = assets_comp {
            ext.vert_shader = load_opt_asset::<Shader>(server, &a.vert_shader);
            ext.frag_shader = load_opt_asset::<Shader>(server, &a.frag_shader);
            ext.tex0 = load_opt_asset::<Image>(server, &a.tex_paths[0]);
            ext.tex1 = load_opt_asset::<Image>(server, &a.tex_paths[1]);
            ext.tex2 = load_opt_asset::<Image>(server, &a.tex_paths[2]);
            ext.tex3 = load_opt_asset::<Image>(server, &a.tex_paths[3]);
        } else {
            ext.vert_shader = None;
            ext.frag_shader = None;
            ext.tex0 = None;
            ext.tex1 = None;
            ext.tex2 = None;
            ext.tex3 = None;
        }
    }
}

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

#[allow(clippy::type_complexity)]
pub(crate) fn sync_surface_materials(
    mut commands: Commands,
    mut cache: ResMut<SurfaceMaterialCache>,
    mut materials: Option<ResMut<Assets<AbstractMaterial>>>,
    asset_server: Option<Res<AssetServer>>,
    mut query: Query<
        (
            Entity,
            Option<&SurfaceParams>,
            Option<&ShaderUniforms>,
            Option<Ref<SurfaceAssets>>,
            Option<&mut MeshMaterial3d<AbstractMaterial>>,
            Option<&OwnedMaterialHandle>,
        ),
        Or<(
            Changed<SurfaceParams>,
            Changed<ShaderUniforms>,
            Changed<SurfaceAssets>,
        )>,
    >,
) {
    let Some(ref mut materials) = materials else {
        return;
    };
    let server = asset_server.as_deref();

    for (entity, surface, uniforms, assets_ref, mat_handle, owned) in &mut query {
        let surface_val = surface.copied().unwrap_or_default();
        let assets_val = assets_ref.as_deref();
        let assets_changed = assets_ref.as_ref().is_some_and(|r| r.is_changed());

        match (mat_handle, owned) {
            (Some(mut handle_comp), Some(_)) => {
                if let Some(mut mat) = materials.get_mut(&handle_comp.0) {
                    apply_surface_to_material(
                        &mut mat,
                        &surface_val,
                        uniforms,
                        assets_val,
                        assets_changed,
                        server,
                    );
                } else {
                    let mat = build_abstract_material(&surface_val, uniforms, assets_val, server);
                    handle_comp.0 = materials.add(mat);
                }
            }
            (Some(mut handle_comp), None) => {
                let mat = build_abstract_material(&surface_val, uniforms, assets_val, server);
                handle_comp.0 = materials.add(mat);
                commands.entity(entity).insert(OwnedMaterialHandle);
            }
            (None, _) => {
                let key = SurfaceMaterialKey::from_components(&surface_val, uniforms, assets_val);
                let handle = cache.get_or_insert(key, materials, || {
                    build_abstract_material(&surface_val, uniforms, assets_val, server)
                });
                commands.entity(entity).insert(MeshMaterial3d(handle));
            }
        }
    }
}

pub(crate) fn sync_meshes(
    mut commands: Commands,
    mut meshes: Option<ResMut<Assets<Mesh>>>,
    asset_server: Option<Res<AssetServer>>,
    mut query: Query<(Entity, &MeshSource, Option<&mut Mesh3d>), Changed<MeshSource>>,
) {
    let Some(ref mut meshes) = meshes else {
        return;
    };
    let server = asset_server.as_deref();

    for (entity, src, existing) in &mut query {
        let handle = match src.kind {
            0 => Some(meshes.add(Cuboid::new(src.dims[0], src.dims[1], src.dims[2]))),
            1 => Some(meshes.add(Sphere::new(src.dims[0]))),
            2 => Some(
                meshes.add(
                    Plane3d::default()
                        .mesh()
                        .size(src.dims[0], src.dims[2])
                        .build(),
                ),
            ),
            3 => Some(meshes.add(Cylinder::new(src.dims[0], src.dims[1]))),
            4 => load_opt_asset::<Mesh>(server, &src.path),
            _ => None,
        };
        if let Some(handle) = handle {
            if let Some(mut mesh3d) = existing {
                mesh3d.0 = handle;
            } else {
                commands.entity(entity).insert(Mesh3d(handle));
            }
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_lights(
    mut commands: Commands,
    mut query: Query<
        (
            Entity,
            &LightParams,
            Option<&mut PointLight>,
            Option<&mut DirectionalLight>,
            Option<&mut SpotLight>,
        ),
        Changed<LightParams>,
    >,
) {
    for (entity, lp, point, dir, spot) in &mut query {
        let color = Color::linear_rgba(lp.color[0], lp.color[1], lp.color[2], lp.color[3]);
        let shadows = lp.shadows_enabled != 0;
        match lp.kind {
            0 => {
                if let Some(mut pl) = point {
                    pl.color = color;
                    pl.intensity = lp.intensity;
                    pl.range = lp.range;
                    pl.shadow_maps_enabled = shadows;
                } else {
                    commands.entity(entity).insert(PointLight {
                        color,
                        intensity: lp.intensity,
                        range: lp.range,
                        shadow_maps_enabled: shadows,
                        ..Default::default()
                    });
                }
            }
            1 => {
                if let Some(mut dl) = dir {
                    dl.color = color;
                    dl.illuminance = lp.intensity;
                    dl.shadow_maps_enabled = shadows;
                } else {
                    commands.entity(entity).insert(DirectionalLight {
                        color,
                        illuminance: lp.intensity,
                        shadow_maps_enabled: shadows,
                        ..Default::default()
                    });
                }
            }
            2 => {
                if let Some(mut sl) = spot {
                    sl.color = color;
                    sl.intensity = lp.intensity;
                    sl.range = lp.range;
                    sl.shadow_maps_enabled = shadows;
                } else {
                    commands.entity(entity).insert(SpotLight {
                        color,
                        intensity: lp.intensity,
                        range: lp.range,
                        shadow_maps_enabled: shadows,
                        ..Default::default()
                    });
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_cameras(
    mut commands: Commands,
    mut query: Query<
        (
            Entity,
            &CameraParams,
            Option<&mut Camera>,
            Option<&mut Projection>,
            Option<&Camera3d>,
        ),
        Changed<CameraParams>,
    >,
) {
    for (entity, cp, cam, proj, cam3d) in &mut query {
        let clear_color = ClearColorConfig::Custom(Color::linear_rgba(
            cp.clear_color[0],
            cp.clear_color[1],
            cp.clear_color[2],
            cp.clear_color[3],
        ));
        let is_active = cp.active != 0;
        let persp = PerspectiveProjection {
            fov: cp.fov_deg.to_radians(),
            near: cp.near,
            far: cp.far,
            ..Default::default()
        };

        if let Some(mut c) = cam {
            c.clear_color = clear_color;
            c.is_active = is_active;
        } else {
            commands.entity(entity).insert(Camera {
                clear_color,
                is_active,
                ..Default::default()
            });
        }

        if let Some(mut p) = proj {
            *p = Projection::Perspective(persp);
        } else {
            commands
                .entity(entity)
                .insert(Projection::Perspective(persp));
        }

        if cam3d.is_none() {
            commands.entity(entity).insert(Camera3d::default());
        }
    }
}
