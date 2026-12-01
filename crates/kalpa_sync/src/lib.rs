//! Shared UI-free Bevy `0.20.1` hot/cold rendering & scene sync crate (`#![forbid(unsafe_code)]`).
//!
//! # Intent
//!
//! `kalpa_sync` is the single compiled, granularly feature-gated source of truth for Kalpa's POD
//! rendering, lighting, camera, post-processing, glTF, animation, 2D sprite, world text, audio,
//! picking, and camera-controller sync components.
//!
//! # Constraints & Order of Operations
//!
//! - **Granular feature lockstep:** Core depends only on `kalpa_abi` and minimal `bevy_{app,ecs,math,transform,color,asset}`;
//!   all rendering/audio/animation/picking/controller domains are strictly opt-in features with
//!   **zero** UI crate dependencies (`bevy_ui`, `bevy_feathers`, `bevy_egui`).
//! - **Hot/cold column split:** Animated scalar/color state lives in cache-compact POD structs
//!   separate from cold `InlineStr<128>` asset path components.
//! - **`PostUpdate` sync:** All `Changed<T>` synchronization runs in `PostUpdate`, after `Update`
//!   and `FixedUpdate` complete.
#![forbid(unsafe_code)]

#[cfg(any(feature = "bevy_pbr", feature = "bevy_sprite", feature = "bevy_ui"))]
mod cache;
#[cfg(feature = "bevy_pbr")]
pub mod material;
pub mod schema;
mod schema_ui;
#[cfg(any(feature = "bevy_pbr", feature = "bevy_light", feature = "bevy_camera"))]
mod sync;
mod sync_util;

#[cfg(feature = "bevy_animation")]
pub mod animation;
#[cfg(feature = "bevy_audio")]
pub mod audio;
#[cfg(feature = "bevy_camera_controller")]
pub mod camera_controller;
#[cfg(feature = "bevy_feathers")]
pub mod feathers;
#[cfg(feature = "bevy_gltf")]
pub mod gltf;
#[cfg(feature = "bevy_picking")]
pub mod picking;
#[cfg(feature = "bevy_post_process")]
pub mod post_process;
#[cfg(feature = "bevy_sprite")]
pub mod sprite;
#[cfg(feature = "bevy_text")]
pub mod text;
#[cfg(feature = "bevy_ui")]
pub mod ui;

#[cfg(feature = "bevy_animation")]
pub use animation::AnimPlayback;
#[cfg(feature = "bevy_audio")]
pub use audio::{AudioAsset, AudioEmitter, PlaySound};
#[cfg(feature = "bevy_camera_controller")]
pub use camera_controller::{FlyCamParams, PanOrbitParams};
#[cfg(feature = "bevy_gltf")]
pub use gltf::SceneSource;
#[cfg(feature = "bevy_pbr")]
pub use material::{
    AbstractMaterial, KalpaShaderExt, KalpaShaderKey, MeshCache, MeshKey, OwnedMaterialHandle,
    SurfaceMaterialCache,
};
#[cfg(feature = "bevy_picking")]
pub use picking::{KalpaPickable, KalpaPointerEvent, PendingPointerEvents, PointerEventPayload};
#[cfg(feature = "bevy_post_process")]
pub use post_process::PostProcessParams;
#[cfg(feature = "bevy_sprite")]
pub use sprite::{AtlasLayoutCache, AtlasLayoutKey, SpriteAssets, SpriteParams};
#[cfg(feature = "bevy_text")]
pub use text::{FontAsset, WorldText};
#[cfg(feature = "bevy_ui")]
pub use ui::*;
#[cfg(feature = "bevy_feathers")]
pub use feathers::*;

#[allow(unused_imports)]
use bevy_app::{App, Last, Plugin, PostUpdate};
#[cfg(any(
    feature = "bevy_pbr",
    feature = "bevy_gltf",
    feature = "bevy_sprite",
    feature = "bevy_text",
    feature = "bevy_audio"
))]
use bevy_asset::AssetServer;
#[cfg(feature = "bevy_camera")]
use bevy_camera::{ClearColorConfig, OrthographicProjection, PerspectiveProjection};
use bevy_color::Color;
#[cfg(feature = "bevy_pbr")]
use bevy_color::LinearRgba;
#[allow(unused_imports)]
use bevy_ecs::prelude::*;
#[allow(unused_imports)]
use bevy_ecs::system::SystemParam;
#[cfg(feature = "bevy_pbr")]
use bevy_material::AlphaMode;
#[cfg(feature = "bevy_pbr")]
use bevy_pbr::MaterialPlugin;
#[cfg(feature = "bevy_pbr")]
use bevy_render::render_resource::Face;
#[cfg(feature = "bevy_pbr")]
use kalpa_abi::InlineStr;

/// Compile-time POD layout guard matching `CONTRACTS.md §2.2`.
#[allow(unused_macros)]
macro_rules! assert_pod_layout {
    ($($ty:ty => ($size:expr, $align:expr)),* $(,)?) => {
        const _: () = {
            $(
                assert!(core::mem::size_of::<$ty>() == $size);
                assert!(core::mem::align_of::<$ty>() == $align);
            )*
        };
    };
}

/// Converts a linear `[r, g, b, a]` array into a Bevy [`Color`].
#[allow(dead_code)]
#[inline]
pub(crate) fn linear_rgba_color([r, g, b, a]: [f32; 4]) -> Color {
    Color::linear_rgba(r, g, b, a)
}

/// Canonicalizes IEEE-754 floats before bit-casting using branchless integer ops:
/// all NaN bit patterns collapse to `f32::NAN.to_bits()`, and `-0.0` normalizes to `+0.0`.
#[allow(dead_code)]
#[inline]
pub(crate) fn norm_f32_bits(v: f32) -> u32 {
    let bits = v.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits == 0 {
        0
    } else if abs_bits > 0x7F80_0000 {
        f32::NAN.to_bits()
    } else {
        bits
    }
}

// ============================================================================
// 1. Hot / Cold Surface Material & Mesh POD Components (`bevy_pbr`)
// ============================================================================

/// Typed discriminant for [`MeshSource::kind`].
#[cfg(feature = "bevy_pbr")]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MeshKind {
    /// Box primitive (`dims = [x, y, z, _]`).
    #[default]
    Cuboid = 0,
    /// Sphere primitive (`dims = [radius, _, _, _]`).
    Sphere = 1,
    /// Horizontal XZ plane primitive (`dims = [width_x, _, depth_z, _]`).
    Plane3d = 2,
    /// Cylinder primitive (`dims = [radius, height, _, _]`).
    Cylinder = 3,
    /// External mesh asset loaded from [`MeshSource::path`].
    Asset = 4,
    /// 3D capsule primitive (`dims = [radius, length, _, _]`).
    Capsule3d = 5,
    /// 2D rectangle primitive (`dims = [width, height, _, _]`).
    Rectangle = 6,
}

#[cfg(feature = "bevy_pbr")]
impl MeshKind {
    /// Decodes a wire `u8` discriminant into [`MeshKind`], returning `None` for unknown codes.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Cuboid),
            1 => Some(Self::Sphere),
            2 => Some(Self::Plane3d),
            3 => Some(Self::Cylinder),
            4 => Some(Self::Asset),
            5 => Some(Self::Capsule3d),
            6 => Some(Self::Rectangle),
            _ => None,
        }
    }
}

/// Typed discriminant for [`SurfaceParams::alpha_mode`].
#[cfg(feature = "bevy_pbr")]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlphaModeKind {
    /// Fully opaque (`AlphaMode::Opaque`).
    #[default]
    Opaque = 0,
    /// Alpha cutoff mask (`AlphaMode::Mask(0.5)`).
    Mask = 1,
    /// Standard alpha blending (`AlphaMode::Blend`).
    Blend = 2,
    /// Additive blending (`AlphaMode::Add`).
    Add = 3,
}

/// Typed discriminant for [`SurfaceParams::cull_mode`].
#[cfg(feature = "bevy_pbr")]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CullModeKind {
    /// Back-face culling (`Some(Face::Back)`).
    #[default]
    Back = 0,
    /// Front-face culling (`Some(Face::Front)`).
    Front = 1,
    /// Double-sided / no culling (`None`).
    None = 2,
}

/// HOT per-frame PBR surface state (`64 B` = 1 cache line, align `4`, zero implicit padding).
#[cfg(feature = "bevy_pbr")]
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct SurfaceParams {
    /// Linear RGBA base color (default `[1.0, 1.0, 1.0, 1.0]`).
    pub base_color: [f32; 4],
    /// Linear RGBA emissive color (default `[0.0, 0.0, 0.0, 0.0]`).
    pub emissive: [f32; 4],
    /// Metallic factor in `0.0..=1.0` (default `0.0`).
    pub metallic: f32,
    /// Perceptual roughness in `0.0..=1.0` (default `0.5`).
    pub roughness: f32,
    /// Non-zero disables PBR lighting (`0` = lit).
    pub unlit: u8,
    /// Alpha blend mode (`0 = Opaque`, `1 = Mask(0.5)`, `2 = Blend`, `3 = Add`).
    pub alpha_mode: u8,
    /// Face culling mode (`0 = Back`, `1 = Front`, `2 = None / double-sided`).
    pub cull_mode: u8,
    /// Explicit zero padding.
    pub _pad: u8,
    /// User-defined bitmask forwarded into [`KalpaShaderKey`] for pipeline specialization.
    pub shader_defs: u32,
    /// Texture UV tiling scale `[u, v]` (default `[1.0, 1.0]`).
    pub uv_scale: [f32; 2],
    /// Texture UV translation offset `[u, v]` (default `[0.0, 0.0]`).
    pub uv_offset: [f32; 2],
}

#[cfg(feature = "bevy_pbr")]
impl Default for SurfaceParams {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.5,
            unlit: 0,
            alpha_mode: AlphaModeKind::Opaque as u8,
            cull_mode: CullModeKind::Back as u8,
            _pad: 0,
            shader_defs: 0,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
        }
    }
}

#[cfg(feature = "bevy_pbr")]
impl SurfaceParams {
    /// Converts linear RGBA `base_color` into a Bevy [`Color`].
    #[inline]
    pub(crate) fn base_color_bevy(&self) -> Color {
        linear_rgba_color(self.base_color)
    }

    /// Converts linear RGBA `emissive` into a Bevy [`LinearRgba`].
    #[inline]
    pub(crate) fn emissive_bevy(&self) -> LinearRgba {
        let [r, g, b, a] = self.emissive;
        LinearRgba::new(r, g, b, a)
    }

    /// Maps the wire `alpha_mode` byte (`0..=3`) into a Bevy [`AlphaMode`].
    #[inline]
    pub(crate) fn alpha_mode_bevy(&self) -> AlphaMode {
        match self.alpha_mode {
            1 => AlphaMode::Mask(0.5),
            2 => AlphaMode::Blend,
            3 => AlphaMode::Add,
            _ => AlphaMode::Opaque,
        }
    }

    /// Maps the wire `cull_mode` byte (`0..=2`) into a `wgpu` [`Face`] culling option.
    #[inline]
    pub(crate) fn cull_mode_bevy(&self) -> Option<Face> {
        material::cull_mode_from_u8(self.cull_mode)
    }
}

/// Optional HOT custom shader uniforms (`128 B` = 2 cache lines, align `4`, zero implicit padding).
#[cfg(feature = "bevy_pbr")]
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct ShaderUniforms {
    /// Eight `vec4<f32>` uniform slots bound directly to `kalpa_params`.
    pub params: [[f32; 4]; 8],
}

/// COLD shader and texture asset paths (`792 B`, align `4`, zero implicit padding).
#[cfg(feature = "bevy_pbr")]
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(summary_tick)]
pub struct SurfaceAssets {
    /// Optional custom vertex `.wesl` / `.wgsl` asset path (empty = default `StandardMaterial` vertex shader).
    pub vert_shader: InlineStr<128>,
    /// Optional custom fragment `.wesl` / `.wgsl` asset path (empty = default `StandardMaterial` fragment shader).
    pub frag_shader: InlineStr<128>,
    /// Optional texture asset paths (`tex0..tex3`; also mapped to `StandardMaterial` PBR slots when `frag_shader` is empty).
    pub tex_paths: [InlineStr<128>; 4],
}

/// Canonical hashable deduplication key for static/shared [`SurfaceMaterialCache`] entries.
#[cfg(feature = "bevy_pbr")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceMaterialKey {
    /// Canonical bit representation of [`SurfaceParams::base_color`].
    pub base_color: [u32; 4],
    /// Canonical bit representation of [`SurfaceParams::emissive`].
    pub emissive: [u32; 4],
    /// Canonical bit representation of [`SurfaceParams::metallic`].
    pub metallic: u32,
    /// Canonical bit representation of [`SurfaceParams::roughness`].
    pub roughness: u32,
    /// Packed surface flags: `[unlit, alpha_mode, cull_mode, 0]`.
    pub flags: [u8; 4],
    /// Shader specialization bitmask ([`SurfaceParams::shader_defs`]).
    pub shader_defs: u32,
    /// Canonical bit representation of [`SurfaceParams::uv_scale`].
    pub uv_scale: [u32; 2],
    /// Canonical bit representation of [`SurfaceParams::uv_offset`].
    pub uv_offset: [u32; 2],
    /// Optional canonical bit representation of [`ShaderUniforms::params`].
    pub params: Option<[[u32; 4]; 8]>,
    /// Optional cold shader and texture asset paths.
    pub assets: Option<SurfaceAssets>,
}

#[cfg(feature = "bevy_pbr")]
impl SurfaceMaterialKey {
    /// Constructs a canonical key from optional surface, uniform, and asset components,
    /// normalizing `-0.0 -> 0.0` and canonicalizing NaNs before calling `f32::to_bits()`.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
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
            uv_scale: surface.uv_scale.map(norm_f32_bits),
            uv_offset: surface.uv_offset.map(norm_f32_bits),
            params: uniforms.map(|u| u.params.map(|row| row.map(norm_f32_bits))),
            assets: assets.copied(),
        }
    }
}

/// Procedural primitive or asset-backed mesh source descriptor (`152 B`, align `4`, zero padding).
#[cfg(feature = "bevy_pbr")]
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct MeshSource {
    /// Primitive or asset kind discriminant (`0..=6`, see [`MeshKind`]).
    pub kind: u8,
    /// Explicit zero padding.
    pub _pad: [u8; 3],
    /// Primitive dimensions (`[size_x, size_y, size_z, extra]`).
    pub dims: [f32; 4],
    /// Asset path used when `kind == 4`.
    pub path: InlineStr<128>,
}

// ============================================================================
// 2. Lighting POD Components & Resources (`bevy_light`)
// ============================================================================

/// Typed discriminant for [`LightParams::kind`].
#[cfg(feature = "bevy_light")]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LightKind {
    /// Omnidirectional point light (`PointLight`).
    #[default]
    Point = 0,
    /// Infinite directional light (`DirectionalLight`).
    Directional = 1,
    /// Cone-attenuated spotlight (`SpotLight`).
    Spot = 2,
}

#[cfg(feature = "bevy_light")]
impl LightKind {
    /// Decodes a wire `u8` discriminant into [`LightKind`], returning `None` for unknown codes.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Point),
            1 => Some(Self::Directional),
            2 => Some(Self::Spot),
            _ => None,
        }
    }
}

/// Dynamic light source parameters (`36 B`, align `4`, zero implicit padding).
#[cfg(feature = "bevy_light")]
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct LightParams {
    /// Linear RGBA light color (default white `[1.0, 1.0, 1.0, 1.0]`).
    pub color: [f32; 4],
    /// Luminous intensity (lumens for point/spot) or illuminance (lux for directional).
    pub intensity: f32,
    /// Attenuation range in world units (used by point and spot lights).
    pub range: f32,
    /// Non-zero enables shadow map casting (`1` = enabled).
    pub shadows_enabled: u8,
    /// Light kind (`0 = Point`, `1 = Directional`, `2 = Spot`).
    pub kind: u8,
    /// Explicit zero padding.
    pub _pad: [u8; 2],
    /// Spotlight inner cone half-angle in radians (default `0.0`).
    pub inner_angle: f32,
    /// Spotlight outer cone half-angle in radians (default `FRAC_PI_4`).
    pub outer_angle: f32,
}

#[cfg(feature = "bevy_light")]
impl Default for LightParams {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            intensity: 1000.0,
            range: 20.0,
            shadows_enabled: 1,
            kind: LightKind::Point as u8,
            _pad: [0; 2],
            inner_angle: 0.0,
            outer_angle: core::f32::consts::FRAC_PI_4,
        }
    }
}

#[cfg(feature = "bevy_light")]
impl LightParams {
    /// Converts linear RGBA `color` into a Bevy [`Color`].
    #[inline]
    pub(crate) fn color_bevy(&self) -> Color {
        linear_rgba_color(self.color)
    }
}

/// Zero-sized POD tag disabling shadow casting on an entity (`bevy_light::NotShadowCaster`).
#[cfg(feature = "bevy_light")]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KalpaNotShadowCaster;

/// Global ambient light parameters (`20 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to Bevy's [`GlobalAmbientLight`](bevy_light::GlobalAmbientLight) resource.
#[cfg(feature = "bevy_light")]
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, PartialEq)]
pub struct AmbientParams {
    /// Linear RGBA ambient color (default `[1.0, 1.0, 1.0, 1.0]`).
    pub color: [f32; 4],
    /// Ambient light brightness multiplier (default `80.0`).
    pub brightness: f32,
}

#[cfg(feature = "bevy_light")]
impl Default for AmbientParams {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            brightness: 80.0,
        }
    }
}

// ============================================================================
// 3. Camera & Visibility POD Components (`bevy_camera`)
// ============================================================================

/// Dynamic camera parameters (`48 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`Camera3d`](bevy_camera::Camera3d) / [`Camera2d`](bevy_camera::Camera2d),
/// [`Camera`](bevy_camera::Camera), [`Hdr`](bevy_camera::Hdr), and [`Projection`](bevy_camera::Projection).
#[cfg(feature = "bevy_camera")]
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct CameraParams {
    /// Linear RGBA clear color (default dark slate `[0.05, 0.05, 0.07, 1.0]`).
    pub clear_color: [f32; 4],
    /// Vertical field of view in degrees for perspective mode (default `45.0`).
    pub fov_deg: f32,
    /// Near clipping plane distance (default `0.1`).
    pub near: f32,
    /// Far clipping plane distance (default `1000.0`).
    pub far: f32,
    /// Non-zero marks the camera active (`1` = active).
    pub active: u8,
    /// Camera projection mode (`0 = Perspective3d`, `1 = Ortho3d`, `2 = Camera2d`).
    pub projection_mode: u8,
    /// Non-zero attaches [`Hdr`](bevy_camera::Hdr) (`0` = disabled).
    pub hdr: u8,
    /// Camera render order (`Camera::order`, default `0`).
    pub order: i8,
    /// Orthographic scale factor for `Ortho3d` / `Camera2d` modes (default `1.0`).
    pub ortho_scale: f32,
    /// Explicit zero padding (`48 B`).
    pub _pad: [u32; 3],
}

#[cfg(feature = "bevy_camera")]
impl Default for CameraParams {
    fn default() -> Self {
        Self {
            clear_color: [0.05, 0.05, 0.07, 1.0],
            fov_deg: 45.0,
            near: 0.1,
            far: 1000.0,
            active: 1,
            projection_mode: 0,
            hdr: 0,
            order: 0,
            ortho_scale: 1.0,
            _pad: [0; 3],
        }
    }
}

#[cfg(feature = "bevy_camera")]
impl CameraParams {
    /// Builds a Bevy [`ClearColorConfig::Custom`] from `clear_color`.
    #[inline]
    pub(crate) fn clear_color_config(&self) -> ClearColorConfig {
        ClearColorConfig::Custom(linear_rgba_color(self.clear_color))
    }

    /// Builds a Bevy [`PerspectiveProjection`] converting `fov_deg` to radians.
    #[inline]
    pub(crate) fn perspective_projection(&self) -> PerspectiveProjection {
        PerspectiveProjection {
            fov: self.fov_deg.to_radians(),
            near: self.near,
            far: self.far,
            ..Default::default()
        }
    }

    /// Builds a 3D [`OrthographicProjection`] using `ortho_scale`, `near`, and `far`.
    #[inline]
    pub(crate) fn orthographic_3d_projection(&self) -> OrthographicProjection {
        OrthographicProjection {
            scale: self.ortho_scale,
            near: self.near,
            far: self.far,
            ..OrthographicProjection::default_3d()
        }
    }

    /// Builds a 2D [`OrthographicProjection`] using `ortho_scale` and `far` (`near = -far`).
    #[inline]
    pub(crate) fn orthographic_2d_projection(&self) -> OrthographicProjection {
        OrthographicProjection {
            scale: self.ortho_scale,
            near: -self.far.abs(),
            far: self.far,
            ..OrthographicProjection::default_2d()
        }
    }
}

/// Zero-sized POD tag hiding an entity (`Visibility::Hidden` while present, `Visibility::Inherited` on removal).
#[cfg(feature = "bevy_camera")]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KalpaHidden;

// ============================================================================
// 4. Consolidated PostUpdate Scene Sync & Bevy Plugin Registration
// ============================================================================

#[cfg(any(
    feature = "bevy_pbr",
    feature = "bevy_light",
    feature = "bevy_camera",
    feature = "bevy_gltf",
    feature = "bevy_animation",
    feature = "bevy_sprite",
    feature = "bevy_text",
    feature = "bevy_audio",
    feature = "bevy_picking",
    feature = "bevy_camera_controller"
))]
#[derive(SystemParam)]
struct KalpaSceneSyncParams<'w, 's> {
    commands: Commands<'w, 's>,
    #[cfg(any(
        feature = "bevy_pbr",
        feature = "bevy_gltf",
        feature = "bevy_sprite",
        feature = "bevy_text",
        feature = "bevy_audio"
    ))]
    asset_server: Option<Res<'w, AssetServer>>,
    #[cfg(feature = "bevy_pbr")]
    pbr: sync::PbrSyncParams<'w, 's>,
    #[cfg(feature = "bevy_light")]
    light: sync::LightSyncParams<'w, 's>,
    #[cfg(feature = "bevy_camera")]
    camera: sync::CameraSyncParams<'w, 's>,
    #[cfg(feature = "bevy_gltf")]
    gltf: gltf::GltfSyncParams<'w, 's>,
    #[cfg(feature = "bevy_animation")]
    animation: animation::AnimSyncParams<'w, 's>,
    #[cfg(feature = "bevy_sprite")]
    sprite: sprite::SpriteSyncParams<'w, 's>,
    #[cfg(feature = "bevy_text")]
    text: text::TextSyncParams<'w, 's>,
    #[cfg(feature = "bevy_audio")]
    audio: audio::AudioSyncParams<'w, 's>,
    #[cfg(feature = "bevy_picking")]
    picking: picking::PickingSyncParams<'w, 's>,
    #[cfg(feature = "bevy_camera_controller")]
    camera_controller: camera_controller::CameraControllerSyncParams<'w, 's>,
}

/// Unified `PostUpdate` sync system combining all non-transform domain sync passes into one
/// scheduled system to eliminate per-system `MultiThreadedExecutor` task allocations and dispatch
/// overhead on steady-state no-op frames.
#[cfg(any(
    feature = "bevy_pbr",
    feature = "bevy_light",
    feature = "bevy_camera",
    feature = "bevy_gltf",
    feature = "bevy_animation",
    feature = "bevy_sprite",
    feature = "bevy_text",
    feature = "bevy_audio",
    feature = "bevy_picking",
    feature = "bevy_camera_controller"
))]
fn sync_kalpa_scene(mut params: KalpaSceneSyncParams) {
    #[cfg(any(
        feature = "bevy_pbr",
        feature = "bevy_gltf",
        feature = "bevy_sprite",
        feature = "bevy_text",
        feature = "bevy_audio"
    ))]
    let server = params.asset_server.as_deref();

    #[cfg(feature = "bevy_pbr")]
    params.pbr.sync(&mut params.commands, server);

    #[cfg(feature = "bevy_light")]
    params.light.sync(&mut params.commands);

    #[cfg(feature = "bevy_camera")]
    params.camera.sync(&mut params.commands);

    #[cfg(feature = "bevy_gltf")]
    params.gltf.sync(&mut params.commands, server);

    #[cfg(feature = "bevy_animation")]
    params.animation.sync(&mut params.commands);

    #[cfg(feature = "bevy_sprite")]
    params.sprite.sync(&mut params.commands, server);

    #[cfg(feature = "bevy_text")]
    params.text.sync(&mut params.commands, server);

    #[cfg(feature = "bevy_audio")]
    params.audio.sync(&mut params.commands, server);

    #[cfg(feature = "bevy_picking")]
    params.picking.sync(&mut params.commands);

    #[cfg(feature = "bevy_camera_controller")]
    params.camera_controller.sync(&mut params.commands);
}

#[cfg(feature = "bevy_post_process")]
fn sync_kalpa_post_process(
    mut commands: Commands,
    mut post_process: post_process::PostProcessSyncParams,
) {
    post_process.sync(&mut commands);
}

/// Unconditional UI-agnostic entity event queued by host sync plugins (`bevy_ui`/`bevy_feathers`
/// or custom host modules) for `kalpa_runtime` to dispatch to Kratu entity-scoped observers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueuedHostEntityEvent {
    /// Canonical Kratu `entity event` name (e.g. `"UiActivate"`, `"UiValueChange"`).
    pub event_name: &'static str,
    /// Target entity on which the event originated.
    pub target: Entity,
    /// Exact `#[repr(C)]` POD event payload bytes.
    pub payload: Vec<u8>,
    /// Whether dispatch should bubble up `ChildOf` ancestors unless `stop_propagation()` halts it.
    pub bubble: bool,
}

/// UI-agnostic resource buffering [`QueuedHostEntityEvent`] records across `kalpa_sync` and
/// `kalpa_runtime` so `kalpa_runtime` needs zero `bevy_ui`/`bevy_feathers` dependencies.
#[derive(Resource, Default, Debug)]
pub struct KalpaPendingHostEvents {
    /// Queued host entity events awaiting forwarding.
    pub events: Vec<QueuedHostEntityEvent>,
}

impl KalpaPendingHostEvents {
    /// Appends an entity event payload for host observer forwarding.
    #[inline]
    pub fn push_bytes(
        &mut self,
        event_name: &'static str,
        target: Entity,
        payload: Vec<u8>,
        bubble: bool,
    ) {
        self.events.push(QueuedHostEntityEvent {
            event_name,
            target,
            payload,
            bubble,
        });
    }

    /// Drains all queued host entity events in FIFO order.
    #[inline]
    pub fn drain(&mut self) -> std::vec::Drain<'_, QueuedHostEntityEvent> {
        self.events.drain(..)
    }
}

fn clear_pending_host_events(mut pending: ResMut<KalpaPendingHostEvents>) {
    pending.events.clear();
}

/// Bevy plugin registering enabled `kalpa_sync` resources, messages, observers, and `PostUpdate`
/// `Changed<T>` sync systems.
#[derive(Default, Debug, Clone, Copy)]
pub struct KalpaSyncPlugin;

impl Plugin for KalpaSyncPlugin {
    #[allow(unused_variables)]
    fn build(&self, app: &mut App) {
        #[cfg(feature = "bevy_pbr")]
        {
            if app.world().contains_resource::<AssetServer>() {
                app.add_plugins(MaterialPlugin::<AbstractMaterial>::default());
            }
            app.init_resource::<SurfaceMaterialCache>()
                .init_resource::<MeshCache>();
        }

        #[cfg(feature = "bevy_sprite")]
        app.init_resource::<AtlasLayoutCache>();

        #[cfg(feature = "bevy_audio")]
        app.add_message::<PlaySound>();

        #[cfg(feature = "bevy_picking")]
        app.init_resource::<PendingPointerEvents>()
            .add_message::<KalpaPointerEvent>()
            .add_observer(picking::on_pointer_press)
            .add_observer(picking::on_pointer_release)
            .add_observer(picking::on_pointer_click)
            .add_observer(picking::on_pointer_over)
            .add_observer(picking::on_pointer_out)
            .add_systems(
                Last,
                picking::clear_pending_pointer_events.run_if(picking::has_pending_pointer_events),
            );

        #[cfg(feature = "bevy_ui")]
        app.add_plugins(ui::KalpaUiSyncPlugin);

        #[cfg(feature = "bevy_feathers")]
        app.add_plugins(feathers::KalpaFeathersSyncPlugin);

        app.init_resource::<KalpaPendingHostEvents>()
            .add_systems(Last, clear_pending_host_events);

        #[cfg(any(
            feature = "bevy_pbr",
            feature = "bevy_light",
            feature = "bevy_camera",
            feature = "bevy_gltf",
            feature = "bevy_animation",
            feature = "bevy_sprite",
            feature = "bevy_text",
            feature = "bevy_audio",
            feature = "bevy_picking",
            feature = "bevy_camera_controller"
        ))]
        app.add_systems(PostUpdate, sync_kalpa_scene);

        #[cfg(feature = "bevy_post_process")]
        app.add_systems(PostUpdate, sync_kalpa_post_process.after(sync_kalpa_scene));

        #[cfg(all(feature = "bevy_gltf", feature = "bevy_animation"))]
        app.add_systems(
            PostUpdate,
            animation::sync_gltf_scene_animations.after(sync_kalpa_scene),
        );

        #[cfg(feature = "bevy_text")]
        app.add_systems(
            PostUpdate,
            text::sync_text_billboards
                .before(bevy_transform::TransformSystems::Propagate)
                .run_if(text::has_world_texts),
        );
    }
}

#[cfg(feature = "bevy_pbr")]
assert_pod_layout!(
    SurfaceParams  => (64,  4),
    ShaderUniforms => (128, 4),
    SurfaceAssets  => (792, 4),
    MeshSource     => (152, 4),
);

#[cfg(feature = "bevy_light")]
assert_pod_layout!(
    LightParams   => (36, 4),
    AmbientParams => (20, 4),
);

#[cfg(feature = "bevy_camera")]
assert_pod_layout!(
    CameraParams => (48, 4),
);

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_f32_bits_canonicalizes_neg_zero_and_all_nans() {
        assert_eq!(norm_f32_bits(-0.0), 0.0_f32.to_bits());
        let nan_a = f32::from_bits(0x7FC0_0001);
        let nan_b = f32::from_bits(0xFFC0_1234);
        assert!(nan_a.is_nan() && nan_b.is_nan());
        assert_eq!(norm_f32_bits(nan_a), f32::NAN.to_bits());
        assert_eq!(norm_f32_bits(nan_b), f32::NAN.to_bits());
        assert_eq!(norm_f32_bits(nan_a), norm_f32_bits(nan_b));
    }

    #[test]
    fn schema_table_matches_enabled_features() {
        let enabled = schema::sync_type_schemas();
        let disabled = schema::disabled_sync_feature_catalog();
        for meta in &enabled {
            assert_eq!(
                meta.default_bytes.len(),
                meta.size as usize,
                "default_bytes mismatch for {}",
                meta.name
            );
            assert!(meta.rust_import_path.starts_with("kalpa_sync::"));
            assert_eq!(meta.rust_plugin_path, "kalpa_sync::KalpaSyncPlugin");
            assert!(
                !disabled.iter().any(|(n, _)| *n == meta.name),
                "{} appeared in both enabled and disabled catalogs",
                meta.name
            );
        }
    }

    #[cfg(feature = "bevy_pbr")]
    mod pbr_tests {
        use super::*;
        use bevy_asset::Assets;
        use bevy_camera::{Camera, Camera3d, ClearColorConfig, Projection, visibility::Visibility};
        use bevy_light::{
            DirectionalLight, GlobalAmbientLight, NotShadowCaster, PointLight, SpotLight,
        };
        use bevy_mesh::{Mesh, Mesh3d};
        use bevy_pbr::MeshMaterial3d;
        use bevy_render::render_resource::{FragmentState, RenderPipelineDescriptor, VertexState};
        use bevy_shader::ShaderDefVal;

        fn headless_sync_app() -> App {
            let mut app = App::new();
            app.insert_resource(Assets::<AbstractMaterial>::default());
            app.insert_resource(Assets::<Mesh>::default());
            app.insert_resource(GlobalAmbientLight::default());
            app.add_plugins(KalpaSyncPlugin);
            app
        }

        fn material_handle(app: &App, entity: Entity) -> bevy_asset::Handle<AbstractMaterial> {
            app.world()
                .get::<MeshMaterial3d<AbstractMaterial>>(entity)
                .expect("entity should have MeshMaterial3d<AbstractMaterial>")
                .0
                .clone()
        }

        #[test]
        fn surface_material_key_normalizes_neg_zero_and_nan() {
            let nan_payload = f32::from_bits(0x7FC0_9999);
            let a = SurfaceParams {
                emissive: [-0.0, 0.0, -0.0, 1.0],
                metallic: -0.0,
                roughness: nan_payload,
                uv_offset: [-0.0, 0.0],
                ..Default::default()
            };
            let b = SurfaceParams {
                emissive: [0.0, 0.0, 0.0, 1.0],
                metallic: 0.0,
                roughness: f32::NAN,
                uv_offset: [0.0, 0.0],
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
        fn static_dedup_skip_identical_cow_fork_and_stale_pruning() {
            let mut app = headless_sync_app();

            let e1 = app.world_mut().spawn(SurfaceParams::default()).id();
            let e2 = app.world_mut().spawn(SurfaceParams::default()).id();
            app.update();

            let h1 = material_handle(&app, e1);
            let h2 = material_handle(&app, e2);
            assert_eq!(h1.id(), h2.id());
            assert!(app.world().get::<OwnedMaterialHandle>(e1).is_none());
            assert_eq!(app.world().resource::<SurfaceMaterialCache>().len(), 1);

            // Touch SurfaceParams on e1 without changing its canonical key -> must NOT COW-fork!
            {
                let mut s = app.world_mut().get_mut::<SurfaceParams>(e1).expect("e1");
                s.metallic = -0.0;
            }
            app.update();
            assert_eq!(material_handle(&app, e1).id(), h2.id());
            assert!(app.world().get::<OwnedMaterialHandle>(e1).is_none());

            // Now actually mutate metallic -> COW-fork ONCE and leave e2 untouched.
            app.world_mut()
                .get_mut::<SurfaceParams>(e1)
                .expect("e1 surface")
                .metallic = 0.75;
            app.update();

            let h1_forked = material_handle(&app, e1);
            assert_ne!(h1_forked.id(), h2.id());
            assert!(app.world().get::<OwnedMaterialHandle>(e1).is_some());
            {
                let mats = app.world().resource::<Assets<AbstractMaterial>>();
                assert!((mats.get(&h1_forked).expect("mat1").base.metallic - 0.75).abs() < 1e-6);
                assert!((mats.get(&h2).expect("mat2").base.metallic - 0.0).abs() < 1e-6);
            }

            // Subsequent frame mutation updates IN-PLACE.
            app.world_mut()
                .get_mut::<SurfaceParams>(e1)
                .expect("e1 surface")
                .roughness = 0.2;
            app.update();
            let h1_after = material_handle(&app, e1);
            assert_eq!(h1_after.id(), h1_forked.id());
            let mats = app.world().resource::<Assets<AbstractMaterial>>();
            assert!(
                (mats.get(&h1_after).expect("mat1").base.perceptual_roughness - 0.2).abs() < 1e-6
            );

            // Stale pruning
            drop(h1);
            drop(h2);
            app.world_mut().despawn(e2);
            app.world_mut()
                .resource_mut::<Assets<AbstractMaterial>>()
                .remove(h1_forked.id());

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
        fn syncs_meshes_lights_ambient_visibility_and_cameras_headlessly() {
            let mut app = headless_sync_app();

            let mesh_cuboid = app
                .world_mut()
                .spawn(MeshSource {
                    kind: 0,
                    dims: [2.0, 3.0, 4.0, 0.0],
                    ..Default::default()
                })
                .id();
            let mesh_sphere = app
                .world_mut()
                .spawn(MeshSource {
                    kind: 1,
                    dims: [1.5, 0.0, 0.0, 0.0],
                    ..Default::default()
                })
                .id();
            let mesh_plane = app
                .world_mut()
                .spawn(MeshSource {
                    kind: 2,
                    dims: [10.0, 0.0, 10.0, 0.0],
                    ..Default::default()
                })
                .id();
            let mesh_cyl = app
                .world_mut()
                .spawn(MeshSource {
                    kind: 3,
                    dims: [0.5, 2.0, 0.0, 0.0],
                    ..Default::default()
                })
                .id();
            let mesh_cap = app
                .world_mut()
                .spawn(MeshSource {
                    kind: 5,
                    dims: [0.4, 1.2, 0.0, 0.0],
                    ..Default::default()
                })
                .id();
            let mesh_rect = app
                .world_mut()
                .spawn(MeshSource {
                    kind: 6,
                    dims: [3.0, 2.0, 0.0, 0.0],
                    ..Default::default()
                })
                .id();

            let point_e = app.world_mut().spawn(LightParams::default()).id();
            let dir_e = app
                .world_mut()
                .spawn((
                    LightParams {
                        kind: 1,
                        intensity: 5000.0,
                        shadows_enabled: 0,
                        ..Default::default()
                    },
                    KalpaNotShadowCaster,
                ))
                .id();
            let spot_e = app
                .world_mut()
                .spawn(LightParams {
                    kind: 2,
                    intensity: 2500.0,
                    range: 15.0,
                    shadows_enabled: 1,
                    inner_angle: 0.2,
                    outer_angle: 0.6,
                    ..Default::default()
                })
                .id();
            let cam_e = app
                .world_mut()
                .spawn((
                    CameraParams {
                        fov_deg: 60.0,
                        active: 0,
                        order: 3,
                        hdr: 1,
                        ..Default::default()
                    },
                    KalpaHidden,
                ))
                .id();

            app.insert_resource(AmbientParams {
                color: [0.2, 0.4, 0.6, 1.0],
                brightness: 250.0,
            });

            app.update();

            for mesh_e in [
                mesh_cuboid,
                mesh_sphere,
                mesh_plane,
                mesh_cyl,
                mesh_cap,
                mesh_rect,
            ] {
                assert!(app.world().get::<Mesh3d>(mesh_e).is_some());
            }

            let pl = app.world().get::<PointLight>(point_e).expect("point light");
            assert!((pl.intensity - 1000.0).abs() < 1e-6);
            assert!(pl.shadow_maps_enabled);

            let dl = app
                .world()
                .get::<DirectionalLight>(dir_e)
                .expect("dir light");
            assert!((dl.illuminance - 5000.0).abs() < 1e-6);
            assert!(!dl.shadow_maps_enabled);
            assert!(app.world().get::<NotShadowCaster>(dir_e).is_some());

            let sl = app.world().get::<SpotLight>(spot_e).expect("spot light");
            assert!((sl.intensity - 2500.0).abs() < 1e-6);
            assert!((sl.range - 15.0).abs() < 1e-6);
            assert!((sl.inner_angle - 0.2).abs() < 1e-6);
            assert!((sl.outer_angle - 0.6).abs() < 1e-6);

            let amb = app.world().resource::<GlobalAmbientLight>();
            assert!((amb.brightness - 250.0).abs() < 1e-6);
            assert_eq!(amb.color, Color::linear_rgba(0.2, 0.4, 0.6, 1.0));

            let cam = app.world().get::<Camera>(cam_e).expect("camera");
            assert!(!cam.is_active);
            assert_eq!(cam.order, 3);
            assert!(matches!(cam.clear_color, ClearColorConfig::Custom(_)));
            assert!(app.world().get::<Camera3d>(cam_e).is_some());
            assert!(app.world().get::<bevy_camera::Hdr>(cam_e).is_some());
            assert_eq!(
                app.world().get::<Visibility>(cam_e),
                Some(&Visibility::Hidden)
            );
            let proj = app.world().get::<Projection>(cam_e).expect("proj");
            assert!(matches!(
                proj,
                Projection::Perspective(p) if (p.fov - 60.0_f32.to_radians()).abs() < 1e-5
            ));

            // Switch camera to Camera2d + remove KalpaHidden + KalpaNotShadowCaster
            app.world_mut().entity_mut(cam_e).remove::<KalpaHidden>();
            app.world_mut()
                .entity_mut(dir_e)
                .remove::<KalpaNotShadowCaster>();
            {
                let mut cp = app.world_mut().get_mut::<CameraParams>(cam_e).expect("cp");
                cp.active = 1;
                cp.projection_mode = 2;
                cp.ortho_scale = 2.5;
                cp.hdr = 0;
            }
            app.update();

            assert!(app.world().get::<NotShadowCaster>(dir_e).is_none());
            assert_eq!(
                app.world().get::<Visibility>(cam_e),
                Some(&Visibility::Inherited)
            );
            assert!(app.world().get::<bevy_camera::Camera2d>(cam_e).is_some());
            assert!(app.world().get::<Camera3d>(cam_e).is_none());
            assert!(app.world().get::<bevy_camera::Hdr>(cam_e).is_none());
            assert!(app.world().get::<Camera>(cam_e).expect("cam").is_active);
            assert!(matches!(
                app.world().get::<Projection>(cam_e),
                Some(Projection::Orthographic(o)) if (o.scale - 2.5).abs() < 1e-6
            ));
        }

        #[test]
        fn prepass_pipeline_detection_guards_shadow_shaders() {
            let forward_desc = RenderPipelineDescriptor {
                label: Some("pbr_opaque_mesh_pipeline".into()),
                vertex: VertexState::default(),
                fragment: Some(FragmentState::default()),
                ..Default::default()
            };
            assert!(!material::is_prepass_pipeline(&forward_desc));

            let prepass_labeled = RenderPipelineDescriptor {
                label: Some("prepass_pipeline".into()),
                ..Default::default()
            };
            assert!(material::is_prepass_pipeline(&prepass_labeled));

            let prepass_def = RenderPipelineDescriptor {
                label: Some("custom_shadow".into()),
                vertex: VertexState {
                    shader_defs: vec![ShaderDefVal::Bool("PREPASS_PIPELINE".into(), true)],
                    ..Default::default()
                },
                ..Default::default()
            };
            assert!(material::is_prepass_pipeline(&prepass_def));
        }
    }
}
