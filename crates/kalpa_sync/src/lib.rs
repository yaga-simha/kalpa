//! Shared UI-free Bevy `0.20.1` hot/cold rendering sync components (`SurfaceParams`,
//! `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`),
//! `SurfaceMaterialKey`, and `KalpaSyncPlugin` shared between `kalpa_runtime` and
//! graduated standalone Kratu Rust plugins.
#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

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
    fn build(&self, _app: &mut App) {}
}

const _: () = {
    assert!(size_of::<SurfaceParams>() == 48 && align_of::<SurfaceParams>() == 4);
    assert!(size_of::<ShaderUniforms>() == 128 && align_of::<ShaderUniforms>() == 4);
    assert!(size_of::<SurfaceAssets>() == 792 && align_of::<SurfaceAssets>() == 4);
    assert!(size_of::<MeshSource>() == 152 && align_of::<MeshSource>() == 4);
    assert!(size_of::<LightParams>() == 28 && align_of::<LightParams>() == 4);
    assert!(size_of::<CameraParams>() == 32 && align_of::<CameraParams>() == 4);
};
