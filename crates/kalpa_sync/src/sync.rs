//! `PostUpdate` `Changed<T>` sync systems bridging POD components to Bevy `0.20.1` render types.
//!
//! # Intent
//!
//! Keep `Update` and `FixedUpdate` script execution 100% free of `&mut Assets<T>` locks and
//! asset-loading overhead by deferring all Bevy render-component updates to `PostUpdate`.
//!
//! # How It Delivers
//!
//! Four change-filtered systems inspect only entities whose POD components changed:
//! - [`sync_surface_materials`]: [`SurfaceParams`] + [`ShaderUniforms`] + [`SurfaceAssets`]
//!   `->` `MeshMaterial3d<AbstractMaterial>` (3-state COW machine: Unattached -> Shared -> Owned).
//! - [`sync_meshes`]: [`MeshSource`] `->` `Mesh3d` (procedural primitives or asset-backed mesh).
//! - [`sync_lights`]: [`LightParams`] `->` `PointLight` / `DirectionalLight` / `SpotLight`.
//! - [`sync_cameras`]: [`CameraParams`] `->` `Camera3d` + `Camera` + `Projection::Perspective`.
//!
//! # Constraints & Order of Operations
//!
//! - Asset resources (`Assets<AbstractMaterial>`, `Assets<Mesh>`, `AssetServer`) are injected as
//!   `Option<...>` so headless ECS tests run cleanly without `RenderPlugin` or `AssetPlugin`.
//! - When `AssetServer` is absent, asset-backed paths (`MeshSource::kind == 4`, `SurfaceAssets`
//!   shaders/textures) resolve cleanly to `None`.
//!
//! # Outcomes
//!
//! - Zero work is performed for unchanged entities.
//! - Static materials share handles; animated materials mutate in-place after one COW fork.
#![forbid(unsafe_code)]

use bevy::camera::Projection;
use bevy::prelude::*;
use bevy::shader::Shader;

use crate::material::{
    AbstractMaterial, KalpaShaderExt, OwnedMaterialHandle, SurfaceMaterialCache,
};
use crate::{
    CameraParams, LightParams, MeshSource, ShaderUniforms, SurfaceAssets, SurfaceMaterialKey,
    SurfaceParams,
};

// ============================================================================
// 1. Shared Sync Helpers & Query Aliases
// ============================================================================

/// Loads an optional asset path via `AssetServer`, returning `None` for empty strings or headless apps.
fn load_opt_asset<A: Asset>(
    server: Option<&AssetServer>,
    path: &kalpa_abi::InlineStr<128>,
) -> Option<Handle<A>> {
    let path_str = Some(path.as_str()).filter(|s| !s.is_empty())?;
    server.map(|srv| srv.load::<A>(path_str.to_owned()))
}

/// Mutates an existing component in-place, or constructs a default instance, applies `configure`,
/// and inserts it via `commands` when absent.
fn apply_or_insert<C: Component + Default>(
    commands: &mut Commands,
    entity: Entity,
    existing: Option<Mut<'_, C>>,
    configure: impl FnOnce(&mut C),
) {
    if let Some(mut comp) = existing {
        configure(&mut comp);
    } else {
        let mut comp = C::default();
        configure(&mut comp);
        commands.entity(entity).insert(comp);
    }
}

/// Applies hot [`SurfaceParams`], optional [`ShaderUniforms`], and (when `reload_assets` is true)
/// cold [`SurfaceAssets`] handles onto an [`AbstractMaterial`].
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
        (ext.tex0, ext.tex1, ext.tex2, ext.tex3) = (tex0, tex1, tex2, tex3);
    }
}

/// Allocates a fresh [`AbstractMaterial`] populated from all present surface/uniform/asset components.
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

/// Builds or loads a [`Mesh`] handle from a [`MeshSource`] descriptor.
///
/// Discriminants `0..=3` synthesize procedural meshes; `4` loads an external asset when
/// `AssetServer` is present; unknown discriminants return `None`.
fn build_mesh_handle(
    src: &MeshSource,
    meshes: &mut Assets<Mesh>,
    server: Option<&AssetServer>,
) -> Option<Handle<Mesh>> {
    match src.kind {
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
    }
}

/// Change-filtered ECS query matching entities with modified surface, uniform, or asset components.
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

/// Change-filtered ECS query matching entities with modified [`LightParams`].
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

/// Change-filtered ECS query matching entities with modified [`CameraParams`].
type CameraSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static CameraParams,
        Option<&'static mut Camera>,
        Option<&'static mut Projection>,
        Option<&'static Camera3d>,
    ),
    Changed<CameraParams>,
>;

// ============================================================================
// 2. PostUpdate Sync Systems
// ============================================================================

/// Synchronizes [`SurfaceParams`], [`ShaderUniforms`], and [`SurfaceAssets`] into [`AbstractMaterial`].
///
/// # How It Delivers
/// Implements a 3-state copy-on-write lifecycle per entity:
/// 1. **Unattached (`MeshMaterial3d` absent):** Deduplicates via [`SurfaceMaterialCache`] so static
///    entities share one GPU material handle.
/// 2. **Shared (`MeshMaterial3d` present, [`OwnedMaterialHandle`] absent):** Forks **once** into a
///    unique owned handle (preserving all cold shader/texture bindings) and tags
///    [`OwnedMaterialHandle`] so sibling static entities stay untouched.
/// 3. **Owned (`MeshMaterial3d` + [`OwnedMaterialHandle`] present):** Mutates the owned material
///    **in-place** inside `Assets<AbstractMaterial>` (zero allocations on animated frames).
pub(crate) fn sync_surface_materials(
    mut commands: Commands,
    mut cache: ResMut<SurfaceMaterialCache>,
    mut materials: Option<ResMut<Assets<AbstractMaterial>>>,
    asset_server: Option<Res<AssetServer>>,
    mut query: SurfaceSyncQuery,
) {
    let Some(ref mut materials) = materials else {
        return;
    };
    let server = asset_server.as_deref();

    for (entity, surface, uniforms, assets_ref, mat_handle, owned) in &mut query {
        let surface_val = surface.copied().unwrap_or_default();
        let assets_val = assets_ref.as_deref();
        let assets_changed = assets_ref.as_ref().is_some_and(Ref::is_changed);

        match (mat_handle, owned) {
            // State 3 (Owned): update the entity's dedicated material in-place; recreate only if removed externally.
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
                    handle_comp.0 = materials.add(build_abstract_material(
                        &surface_val,
                        uniforms,
                        assets_val,
                        server,
                    ));
                }
            }
            // State 2 (Shared -> Owned): COW-fork once on first mutation to preserve static siblings.
            (Some(mut handle_comp), None) => {
                handle_comp.0 = materials.add(build_abstract_material(
                    &surface_val,
                    uniforms,
                    assets_val,
                    server,
                ));
                commands.entity(entity).insert(OwnedMaterialHandle);
            }
            // State 1 (Unattached -> Shared): look up or allocate in the weak deduplication cache.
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

/// Synchronizes changed [`MeshSource`] components into native Bevy [`Mesh3d`] handles.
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
        let Some(handle) = build_mesh_handle(src, meshes, server) else {
            continue;
        };
        if let Some(mut mesh3d) = existing {
            mesh3d.0 = handle;
        } else {
            commands.entity(entity).insert(Mesh3d(handle));
        }
    }
}

/// Synchronizes changed [`LightParams`] into Bevy [`PointLight`], [`DirectionalLight`], or [`SpotLight`].
pub(crate) fn sync_lights(mut commands: Commands, mut query: LightSyncQuery) {
    for (entity, lp, point, dir, spot) in &mut query {
        let color = lp.color_bevy();
        let shadows = lp.shadows_enabled != 0;
        match lp.kind {
            0 => apply_or_insert(&mut commands, entity, point, |pl| {
                pl.color = color;
                pl.intensity = lp.intensity;
                pl.range = lp.range;
                pl.shadow_maps_enabled = shadows;
            }),
            1 => apply_or_insert(&mut commands, entity, dir, |dl| {
                dl.color = color;
                dl.illuminance = lp.intensity;
                dl.shadow_maps_enabled = shadows;
            }),
            2 => apply_or_insert(&mut commands, entity, spot, |sl| {
                sl.color = color;
                sl.intensity = lp.intensity;
                sl.range = lp.range;
                sl.shadow_maps_enabled = shadows;
            }),
            _ => {}
        }
    }
}

/// Synchronizes changed [`CameraParams`] into Bevy [`Camera3d`], [`Camera`], and [`Projection`].
pub(crate) fn sync_cameras(mut commands: Commands, mut query: CameraSyncQuery) {
    for (entity, cp, cam, proj, cam3d) in &mut query {
        let clear_color = cp.clear_color_config();
        let is_active = cp.active != 0;
        let projection = Projection::Perspective(cp.perspective_projection());

        if cam3d.is_none() {
            // Insert `Camera3d::default()` atomically alongside `Camera` so `Camera3d`'s required
            // `CameraRenderGraph` attaches before `Camera`'s `on_add` hook fires.
            if let Some(mut existing_cam) = cam {
                existing_cam.clear_color = clear_color;
                existing_cam.is_active = is_active;
                commands
                    .entity(entity)
                    .insert((Camera3d::default(), projection));
            } else {
                commands.entity(entity).insert((
                    Camera3d::default(),
                    Camera {
                        clear_color,
                        is_active,
                        ..Default::default()
                    },
                    projection,
                ));
            }
            continue;
        }

        apply_or_insert(&mut commands, entity, cam, |c| {
            c.clear_color = clear_color;
            c.is_active = is_active;
        });

        if let Some(mut existing_proj) = proj {
            *existing_proj = projection;
        } else {
            commands.entity(entity).insert(projection);
        }
    }
}
