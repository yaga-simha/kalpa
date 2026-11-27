//! Shared UI-free Bevy `0.20.1` hot/cold rendering sync components (`SurfaceParams`,
//! `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`),
//! `SurfaceMaterialKey`, and `KalpaSyncPlugin` shared between `kalpa_runtime` and
//! graduated standalone Kratu Rust plugins.
#![forbid(unsafe_code)]

pub mod material;
mod sync;

pub use material::{
    AbstractMaterial, KalpaShaderExt, KalpaShaderKey, OwnedMaterialHandle, SurfaceMaterialCache,
};

use core::mem::{align_of, size_of};

use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use kalpa_abi::InlineStr;

/// HOT per-frame PBR surface state (`48 B`, align `4`, zero implicit padding).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct SurfaceParams {
    /// Linear RGBA base color (default `[1.0, 1.0, 1.0, 1.0]`).
    pub base_color: [f32; 4],
    /// Linear RGBA emissive color (default `[0.0, 0.0, 0.0, 0.0]`).
    pub emissive: [f32; 4],
    /// Metallic factor in `0.0..=1.0` (default `0.0`).
    pub metallic: f32,
    /// Perceptual roughness in `0.0..=1.0` (default `0.5`).
    pub roughness: f32,
    /// Non-zero disables lighting (`0` = lit).
    pub unlit: u8,
    /// Alpha blend mode (`0=Opaque, 1=Mask(0.5), 2=Blend, 3=Add`).
    pub alpha_mode: u8,
    /// Face culling mode (`0=Back, 1=Front, 2=None`).
    pub cull_mode: u8,
    /// Explicit zero padding (`48 B`).
    pub _pad: u8,
    /// Bitmask for shader specialization defs.
    pub shader_defs: u32,
}

impl Default for SurfaceParams {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.5,
            unlit: 0,
            alpha_mode: 0,
            cull_mode: 0,
            _pad: 0,
            shader_defs: 0,
        }
    }
}

/// Optional HOT custom shader uniforms (`128 B`, align `4`, zero implicit padding).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct ShaderUniforms {
    /// Uniform `vec4<f32>[8]` array bound to `kalpa_params`.
    pub params: [[f32; 4]; 8],
}

/// COLD shader & texture asset paths (`792 B`, align `4`, zero implicit padding).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SurfaceAssets {
    /// Optional custom vertex `.wesl` / `.wgsl` asset path.
    pub vert_shader: InlineStr<128>,
    /// Optional custom fragment `.wesl` / `.wgsl` asset path.
    pub frag_shader: InlineStr<128>,
    /// Optional texture asset paths (`tex0..tex3`).
    pub tex_paths: [InlineStr<128>; 4],
}

#[inline]
fn norm_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Canonical hashable deduplication key for static/shared `SurfaceMaterialCache` entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceMaterialKey {
    /// Canonical bit representation of `SurfaceParams::base_color`.
    pub base_color: [u32; 4],
    /// Canonical bit representation of `SurfaceParams::emissive`.
    pub emissive: [u32; 4],
    /// Canonical bit representation of `SurfaceParams::metallic`.
    pub metallic: u32,
    /// Canonical bit representation of `SurfaceParams::roughness`.
    pub roughness: u32,
    /// `[unlit, alpha_mode, cull_mode, 0]`.
    pub flags: [u8; 4],
    /// Shader specialization bitmask.
    pub shader_defs: u32,
    /// Optional canonical bit representation of `ShaderUniforms::params`.
    pub params: Option<[[u32; 4]; 8]>,
    /// Optional cold shader/texture asset paths.
    pub assets: Option<SurfaceAssets>,
}

impl SurfaceMaterialKey {
    /// Constructs a canonical key, normalizing `-0.0 -> 0.0` before calling `f32::to_bits()`.
    pub fn from_components(
        surface: &SurfaceParams,
        uniforms: Option<&ShaderUniforms>,
        assets: Option<&SurfaceAssets>,
    ) -> Self {
        Self {
            base_color: surface.base_color.map(norm_f32_bits),
            emissive: surface.emissive.map(norm_f32_bits),
            metallic: norm_f32_bits(surface.metallic),
            roughness: norm_f32_bits(surface.roughness),
            flags: [surface.unlit, surface.alpha_mode, surface.cull_mode, 0],
            shader_defs: surface.shader_defs,
            params: uniforms.map(|u| u.params.map(|row| row.map(norm_f32_bits))),
            assets: assets.copied(),
        }
    }
}

/// Procedural or asset-backed mesh source descriptor (`152 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct MeshSource {
    /// Primitive or asset kind discriminant.
    pub kind: u8,
    /// Explicit zero padding.
    pub _pad: [u8; 3],
    /// Shape dimensions (`[size_x, size_y, size_z, radius/subdiv]`).
    pub dims: [f32; 4],
    /// Asset path when `kind` refers to an external mesh asset.
    pub path: InlineStr<128>,
}

/// Dynamic light source parameters (`28 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct LightParams {
    /// Linear RGBA light color.
    pub color: [f32; 4],
    /// Luminous intensity / illuminance.
    pub intensity: f32,
    /// Attenuation range in world units.
    pub range: f32,
    /// Non-zero enables shadow casting.
    pub shadows_enabled: u8,
    /// Light kind (`0=Point, 1=Directional, 2=Spot`).
    pub kind: u8,
    /// Explicit zero padding.
    pub _pad: [u8; 2],
}

impl Default for LightParams {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            intensity: 1000.0,
            range: 20.0,
            shadows_enabled: 1,
            kind: 0,
            _pad: [0; 2],
        }
    }
}

/// Dynamic camera parameters (`32 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct CameraParams {
    /// Linear RGBA clear color.
    pub clear_color: [f32; 4],
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
    /// Near clipping plane distance.
    pub near: f32,
    /// Far clipping plane distance.
    pub far: f32,
    /// Non-zero marks the camera active.
    pub active: u8,
    /// Explicit zero padding.
    pub _pad: [u8; 3],
}

impl Default for CameraParams {
    fn default() -> Self {
        Self {
            clear_color: [0.05, 0.05, 0.07, 1.0],
            fov_deg: 45.0,
            near: 0.1,
            far: 1000.0,
            active: 1,
            _pad: [0; 3],
        }
    }
}

/// Bevy plugin registering hot/cold `AbstractMaterial` and scene-component sync systems.
#[derive(Default, Debug, Clone, Copy)]
pub struct KalpaSyncPlugin;

impl Plugin for KalpaSyncPlugin {
    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<AssetServer>() {
            app.add_plugins(MaterialPlugin::<AbstractMaterial>::default());
        }
        app.init_resource::<SurfaceMaterialCache>().add_systems(
            PostUpdate,
            (
                sync::sync_surface_materials,
                sync::sync_meshes,
                sync::sync_lights,
                sync::sync_cameras,
            ),
        );
    }
}

const _: () = {
    assert!(size_of::<SurfaceParams>() == 48 && align_of::<SurfaceParams>() == 4);
    assert!(size_of::<ShaderUniforms>() == 128 && align_of::<ShaderUniforms>() == 4);
    assert!(size_of::<SurfaceAssets>() == 792 && align_of::<SurfaceAssets>() == 4);
    assert!(size_of::<MeshSource>() == 152 && align_of::<MeshSource>() == 4);
    assert!(size_of::<LightParams>() == 28 && align_of::<LightParams>() == 4);
    assert!(size_of::<CameraParams>() == 32 && align_of::<CameraParams>() == 4);
};

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera::{ClearColorConfig, Projection};

    #[test]
    fn surface_material_key_normalizes_neg_zero() {
        let a = SurfaceParams {
            emissive: [-0.0, 0.0, -0.0, 1.0],
            metallic: -0.0,
            ..Default::default()
        };
        let b = SurfaceParams {
            emissive: [0.0, 0.0, 0.0, 1.0],
            metallic: 0.0,
            ..Default::default()
        };

        let u_a = ShaderUniforms {
            params: [[-0.0; 4]; 8],
        };
        let u_b = ShaderUniforms::default();

        assert_eq!(
            SurfaceMaterialKey::from_components(&a, Some(&u_a), None),
            SurfaceMaterialKey::from_components(&b, Some(&u_b), None)
        );
    }

    #[test]
    fn static_dedup_cow_fork_and_stale_pruning() {
        let mut app = App::new();
        app.insert_resource(Assets::<AbstractMaterial>::default());
        app.add_plugins(KalpaSyncPlugin);

        let e1 = app.world_mut().spawn(SurfaceParams::default()).id();
        let e2 = app.world_mut().spawn(SurfaceParams::default()).id();
        app.update();

        let h1 = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e1)
            .expect("e1 material")
            .0
            .clone();
        let h2 = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e2)
            .expect("e2 material")
            .0
            .clone();
        assert_eq!(
            h1.id(),
            h2.id(),
            "static entities should share cached handle"
        );
        assert!(app.world().get::<OwnedMaterialHandle>(e1).is_none());
        assert_eq!(app.world().resource::<SurfaceMaterialCache>().len(), 1);

        // Mutate e1 -> should COW-fork once and leave e2 untouched.
        app.world_mut()
            .get_mut::<SurfaceParams>(e1)
            .expect("e1 surface")
            .metallic = 0.75;
        app.update();

        let h1_forked = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e1)
            .expect("e1 forked")
            .0
            .clone();
        assert_ne!(h1_forked.id(), h2.id());
        assert!(app.world().get::<OwnedMaterialHandle>(e1).is_some());
        {
            let mats = app.world().resource::<Assets<AbstractMaterial>>();
            assert!((mats.get(&h1_forked).expect("mat1").base.metallic - 0.75).abs() < 1e-6);
            assert!((mats.get(&h2).expect("mat2").base.metallic - 0.0).abs() < 1e-6);
        }

        // Subsequent frame mutation on e1 updates in-place without allocating a new AssetId.
        app.world_mut()
            .get_mut::<SurfaceParams>(e1)
            .expect("e1 surface")
            .roughness = 0.2;
        app.update();
        let h1_after = app
            .world()
            .get::<MeshMaterial3d<AbstractMaterial>>(e1)
            .expect("e1 after")
            .0
            .clone();
        assert_eq!(h1_after.id(), h1_forked.id());
        let mats = app.world().resource::<Assets<AbstractMaterial>>();
        assert!((mats.get(&h1_after).expect("mat1").base.perceptual_roughness - 0.2).abs() < 1e-6);

        // Drop shared handle h2 and flush asset storage -> cache lookup/prune removes stale entry.
        drop(h1);
        drop(h2);
        app.world_mut().despawn(e2);
        app.world_mut()
            .resource_mut::<Assets<AbstractMaterial>>()
            .remove(h1_forked.id());
        let shared_id = app.world().resource::<SurfaceMaterialCache>().len();
        assert_eq!(shared_id, 1);

        // Removing the shared asset directly simulates GC drop -> get_or_insert prunes stale entry.
        let e3 = app.world_mut().spawn(SurfaceParams::default()).id();
        app.world_mut()
            .resource_scope::<Assets<AbstractMaterial>, _>(|world, mut mats| {
                let ids: Vec<_> = mats.ids().collect();
                for id in ids {
                    mats.remove(id);
                }
                let mut cache = world.resource_mut::<SurfaceMaterialCache>();
                assert_eq!(cache.prune_stale(&mats), 1);
                assert!(cache.is_empty());
            });
        app.update();
        assert!(
            app.world()
                .get::<MeshMaterial3d<AbstractMaterial>>(e3)
                .is_some()
        );
        assert_eq!(app.world().resource::<SurfaceMaterialCache>().len(), 1);
    }

    #[test]
    fn syncs_meshes_lights_and_cameras_headlessly() {
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.add_plugins(KalpaSyncPlugin);

        let mesh_e = app
            .world_mut()
            .spawn(MeshSource {
                kind: 0,
                dims: [2.0, 3.0, 4.0, 0.0],
                ..Default::default()
            })
            .id();
        let light_e = app
            .world_mut()
            .spawn(LightParams {
                kind: 1,
                intensity: 5000.0,
                shadows_enabled: 0,
                ..Default::default()
            })
            .id();
        let cam_e = app
            .world_mut()
            .spawn(CameraParams {
                fov_deg: 60.0,
                active: 0,
                ..Default::default()
            })
            .id();

        app.update();

        assert!(app.world().get::<Mesh3d>(mesh_e).is_some());
        let dl = app
            .world()
            .get::<DirectionalLight>(light_e)
            .expect("dir light");
        assert!((dl.illuminance - 5000.0).abs() < 1e-6);
        assert!(!dl.shadow_maps_enabled);

        let cam = app.world().get::<Camera>(cam_e).expect("camera");
        assert!(!cam.is_active);
        assert!(matches!(cam.clear_color, ClearColorConfig::Custom(_)));
        let proj = app.world().get::<Projection>(cam_e).expect("proj");
        match proj {
            Projection::Perspective(p) => assert!((p.fov - 60.0_f32.to_radians()).abs() < 1e-5),
            _ => panic!("expected perspective projection"),
        }
    }
}
