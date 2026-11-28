//! Shared UI-free Bevy `0.20.1` hot/cold rendering sync crate (`#![forbid(unsafe_code)]`).
//!
//! # Intent
//!
//! `kalpa_sync` is the single compiled source of truth for Kalpa's POD rendering and scene
//! components (`SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`,
//! `CameraParams`) and the [`AbstractMaterial`] copy-on-write synchronization pipeline.
//!
//! # How It Delivers
//!
//! This crate depends **only** on `kalpa_abi` and headless `bevy` — carrying **zero** UI crates
//! (`bevy_feathers`, `bevy_ui`, `bevy_scene`, `bevy_egui`) and **zero** runtime/JIT crates
//! (`kalpa_runtime`, `kratu`, `cranelift-*`, `talc`, `libloading`). Two consumers share it:
//!
//! 1. **`kalpa_runtime`** re-exports `kalpa_sync::*` so live Kratu scripts and helper DLLs drive
//!    PBR materials, `.wesl`/`.wgsl` shaders, meshes, lights, and cameras through plain POD
//!    components with zero `&mut Assets<T>` locks in `Update` or `FixedUpdate`.
//! 2. **Graduated standalone Kratu Rust plugins** (`kratu::transpile_rust`) import `kalpa_sync`
//!    directly when rendering components are used, eliminating duplicated string-templated
//!    `MaterialExtension` boilerplate.
//!
//! ```text
//!  ECS Archetype Table Columns                    PostUpdate (`Changed<T>` Sync)
//!  ┌───────────────────────────────┐
//!  │ SurfaceParams          (48 B) │──┐ (fits inside ONE 64 B cache line!)
//!  ├───────────────────────────────┤  │
//!  │ ShaderUniforms        (128 B) │──┼──► sync_surface_materials
//!  ├───────────────────────────────┤  │       │
//!  │ SurfaceAssets         (792 B) │──┘       ├─ 1. Unattached (no MeshMaterial3d yet):
//!  └───────────────────────────────┘          │      Look up SurfaceMaterialKey in
//!                                             │      SurfaceMaterialCache (stores AssetId,
//!                                             │      upgraded via Assets::get_strong_handle).
//!                                             │      ──► Static entities share 1 Handle (GPU instancing!)
//!                                             ├─ 2. First mutation on a shared handle:
//!                                             │      Copy-on-write fork ONCE -> new Handle +
//!                                             │      attach OwnedMaterialHandle marker.
//!                                             └─ 3. Subsequent animated frames (has OwnedMaterialHandle):
//!                                                    Mutate Assets<AbstractMaterial> IN-PLACE!
//!                                                    (0 new allocations, 0 VRAM leak)
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Hot/cold column split:** Animated scalar/color state (`48 B` [`SurfaceParams`], `128 B`
//!   [`ShaderUniforms`]) lives in separate ECS columns from cold asset path strings (`792 B`
//!   [`SurfaceAssets`]) so hot loops never pollute L1 cache.
//! - **No `#[derive(Reflect)]`:** Components embed `kalpa_abi::InlineStr` (from `#![no_std]`
//!   `kalpa_abi`) and Kalpa prohibits runtime reflection ops on hot ECS paths.
//! - **`PostUpdate` sync:** All `Changed<T>` material/mesh/light/camera synchronization runs in
//!   `PostUpdate`, after `Update` and `FixedUpdate` complete.
//!
//! # Outcomes
//!
//! - Static entities with identical material fields share one GPU material handle automatically.
//! - Animated entities fork once and mutate in-place with zero per-frame handle allocations.
//! - Headless ECS tests run without `RenderPlugin` or `AssetServer` because asset resources are
//!   injected as `Option<...>`.
//!
//! # Examples
//!
//! Computing a canonical material deduplication key directly from POD components:
//!
//! ```rust
//! use kalpa_sync::{ShaderUniforms, SurfaceMaterialKey, SurfaceParams};
//!
//! let surface = SurfaceParams {
//!     metallic: -0.0,
//!     ..Default::default()
//! };
//! let uniforms = ShaderUniforms::default();
//! let key = SurfaceMaterialKey::from_components(&surface, Some(&uniforms), None);
//! assert_eq!(key.metallic, 0.0_f32.to_bits());
//! ```
//!
//! Registering [`KalpaSyncPlugin`] in a standalone or graduated Bevy app:
//!
//! ```rust,ignore
//! use bevy::prelude::*;
//! use kalpa_sync::{KalpaSyncPlugin, SurfaceParams};
//!
//! App::new()
//!     .add_plugins((DefaultPlugins, KalpaSyncPlugin))
//!     .add_systems(Startup, |mut commands: Commands| {
//!         commands.spawn(SurfaceParams {
//!             base_color: [0.2, 0.7, 1.0, 1.0],
//!             ..Default::default()
//!         });
//!     })
//!     .run();
//! ```
#![forbid(unsafe_code)]

pub mod material;
mod sync;

pub use material::{
    AbstractMaterial, KalpaShaderExt, KalpaShaderKey, MeshCache, MeshKey, OwnedMaterialHandle,
    SurfaceMaterialCache,
};

use bevy::camera::{ClearColorConfig, PerspectiveProjection};
use bevy::material::AlphaMode;
use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use bevy::render::render_resource::Face;
use kalpa_abi::InlineStr;

/// Compile-time POD layout guard matching `CONTRACTS.md §2.2`.
///
/// Fails compilation immediately if any rendering POD component changes size or alignment.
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

// ============================================================================
// 1. Hot / Cold Surface Material POD Components
// ============================================================================

/// HOT per-frame PBR surface state (`48 B`, align `4`, zero implicit padding).
///
/// # Intent
/// Gives scripts and native systems a single-cache-line POD component for animating PBR color,
/// emissive glow, metallic/roughness, and render flags at full frame rate.
///
/// # Constraints
/// Fits within one 64-byte CPU cache line; keep asset paths in [`SurfaceAssets`] (`792 B`) so
/// hot `SurfaceParams` queries never touch cold strings. Synced to [`AbstractMaterial`] in `PostUpdate`.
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
    /// Non-zero disables PBR lighting (`0` = lit).
    pub unlit: u8,
    /// Alpha blend mode (`0 = Opaque`, `1 = Mask(0.5)`, `2 = Blend`, `3 = Add`).
    pub alpha_mode: u8,
    /// Face culling mode (`0 = Back`, `1 = Front`, `2 = None / double-sided`).
    pub cull_mode: u8,
    /// Explicit zero padding so total size is `48 B`.
    pub _pad: u8,
    /// User-defined bitmask forwarded into [`KalpaShaderKey`] for pipeline specialization.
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

/// Converts a linear `[r, g, b, a]` array into a Bevy [`Color`].
#[inline]
pub(crate) fn linear_rgba_color([r, g, b, a]: [f32; 4]) -> Color {
    Color::linear_rgba(r, g, b, a)
}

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
///
/// # Intent
/// Exposes eight `vec4<f32>` registers (`params`) to custom `.wesl` / `.wgsl` shaders without
/// allocating per-material uniform structs.
///
/// # Constraints
/// Attach only to entities whose custom shader binds `kalpa_params` at
/// `@group(constants::MATERIAL_BIND_GROUP) @binding(100)`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct ShaderUniforms {
    /// Eight `vec4<f32>` uniform slots bound directly to `kalpa_params`.
    pub params: [[f32; 4]; 8],
}

/// COLD shader and texture asset paths (`792 B`, align `4`, zero implicit padding).
///
/// # Intent
/// Separates infrequent `AssetServer` path strings from hot [`SurfaceParams`] and
/// [`ShaderUniforms`] so animated material queries stay cache-compact.
///
/// # Order of Operations
/// `AssetServer::load` runs only when `Changed<SurfaceAssets>` fires, on initial material creation,
/// or on copy-on-write fork from a shared material handle.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SurfaceAssets {
    /// Optional custom vertex `.wesl` / `.wgsl` asset path (empty = default `StandardMaterial` vertex shader).
    pub vert_shader: InlineStr<128>,
    /// Optional custom fragment `.wesl` / `.wgsl` asset path (empty = default `StandardMaterial` fragment shader).
    pub frag_shader: InlineStr<128>,
    /// Optional texture asset paths bound to `tex0..tex3` (`@binding(101..=108)`).
    pub tex_paths: [InlineStr<128>; 4],
}

/// Normalizes IEEE-754 `-0.0` to `+0.0` before bit-casting so visually identical floats hash equally.
#[inline]
pub(crate) fn norm_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Canonical hashable deduplication key for static/shared [`SurfaceMaterialCache`] entries.
///
/// # Intent
/// Allows static entities with identical surface parameters, uniforms, and asset paths to share
/// one `AbstractMaterial` handle for GPU instancing.
///
/// # How It Delivers
/// Normalizes `-0.0` to `+0.0` and hashes exact IEEE-754 `u32` bit patterns (`f32::to_bits`),
/// avoiding `Eq`/`Hash` issues on raw `f32` while preventing cache splits between `-0.0` and `+0.0`.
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
    /// Optional canonical bit representation of [`ShaderUniforms::params`].
    pub params: Option<[[u32; 4]; 8]>,
    /// Optional cold shader and texture asset paths.
    pub assets: Option<SurfaceAssets>,
}

impl SurfaceMaterialKey {
    /// Constructs a canonical key from optional surface, uniform, and asset components,
    /// normalizing `-0.0 -> 0.0` before calling `f32::to_bits()`.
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
            params: uniforms.map(|u| u.params.map(|row| row.map(norm_f32_bits))),
            assets: assets.copied(),
        }
    }
}

// ============================================================================
// 2. Scene Geometry, Light & Camera POD Components
// ============================================================================

/// Procedural primitive or asset-backed mesh source descriptor (`152 B`, align `4`, zero padding).
///
/// # Intent
/// Lets scripts spawn or swap procedural 3D shapes or external mesh assets via plain POD bytes.
///
/// # How It Delivers
/// Synced in `PostUpdate` into Bevy's `Mesh3d` component based on `kind`:
/// - `0`: `Cuboid` (`dims = [x, y, z, _]`)
/// - `1`: `Sphere` (`dims = [radius, _, _, _]`)
/// - `2`: `Plane3d` (`dims = [width_x, _, depth_z, _]`)
/// - `3`: `Cylinder` (`dims = [radius, height, _, _]`)
/// - `4`: External mesh asset loaded from `path` via `AssetServer` (ignored if headless)
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct MeshSource {
    /// Primitive or asset kind discriminant (`0..=4`).
    pub kind: u8,
    /// Explicit zero padding.
    pub _pad: [u8; 3],
    /// Primitive dimensions (`[size_x, size_y, size_z, extra]`).
    pub dims: [f32; 4],
    /// Asset path used when `kind == 4`.
    pub path: InlineStr<128>,
}

/// Dynamic light source parameters (`28 B`, align `4`, zero implicit padding).
///
/// # Outcomes
/// Synced in `PostUpdate` to Bevy's [`PointLight`] (`kind == 0`), [`DirectionalLight`] (`kind == 1`),
/// or [`SpotLight`] (`kind == 2`); unknown `kind` values are ignored cleanly.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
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
    /// Explicit zero padding (`28 B`).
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

impl LightParams {
    /// Converts linear RGBA `color` into a Bevy [`Color`].
    #[inline]
    pub(crate) fn color_bevy(&self) -> Color {
        linear_rgba_color(self.color)
    }
}

/// Dynamic perspective camera parameters (`32 B`, align `4`, zero implicit padding).
///
/// # Outcomes
/// Synced in `PostUpdate` to [`Camera3d`], [`Camera`], and [`Projection::Perspective`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct CameraParams {
    /// Linear RGBA clear color (default dark slate `[0.05, 0.05, 0.07, 1.0]`).
    pub clear_color: [f32; 4],
    /// Vertical field of view in degrees (default `45.0`).
    pub fov_deg: f32,
    /// Near clipping plane distance (default `0.1`).
    pub near: f32,
    /// Far clipping plane distance (default `1000.0`).
    pub far: f32,
    /// Non-zero marks the camera active (`1` = active).
    pub active: u8,
    /// Explicit zero padding (`32 B`).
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
}

// ============================================================================
// 3. Bevy Plugin Registration
// ============================================================================

/// Bevy plugin registering [`AbstractMaterial`] and `PostUpdate` `Changed<T>` sync systems.
///
/// # Intent
/// Installs the shared rendering sync pipeline once per Bevy [`App`] — whether via `KalpaPlugin`
/// at runtime or directly inside a graduated Kratu Rust plugin.
///
/// # How It Delivers
/// - Registers `MaterialPlugin::<AbstractMaterial>` when `AssetServer` is present (skipped cleanly
///   in minimal headless ECS test worlds).
/// - Initializes [`SurfaceMaterialCache`] and schedules `sync_surface_materials`, `sync_meshes`,
///   `sync_lights`, and `sync_cameras` in `PostUpdate`.
#[derive(Default, Debug, Clone, Copy)]
pub struct KalpaSyncPlugin;

impl Plugin for KalpaSyncPlugin {
    fn build(&self, app: &mut App) {
        // Only register Bevy's GPU MaterialPlugin when AssetPlugin / AssetServer is present so
        // headless ECS tests can exercise sync logic without a renderer or asset server.
        if app.world().contains_resource::<AssetServer>() {
            app.add_plugins(MaterialPlugin::<AbstractMaterial>::default());
        }
        app.init_resource::<SurfaceMaterialCache>()
            .init_resource::<MeshCache>()
            .add_systems(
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

assert_pod_layout!(
    SurfaceParams  => (48,  4),
    ShaderUniforms => (128, 4),
    SurfaceAssets  => (792, 4),
    MeshSource     => (152, 4),
    LightParams    => (28,  4),
    CameraParams   => (32,  4),
);

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera::Projection;

    /// Builds a minimal headless Bevy `App` with `KalpaSyncPlugin` and empty `Mesh`/`AbstractMaterial`
    /// asset stores — no renderer, window, or `AssetServer` needed.
    fn headless_sync_app() -> App {
        let mut app = App::new();
        app.insert_resource(Assets::<AbstractMaterial>::default());
        app.insert_resource(Assets::<Mesh>::default());
        app.add_plugins(KalpaSyncPlugin);
        app
    }

    fn material_handle(app: &App, entity: Entity) -> Handle<AbstractMaterial> {
        app.world()
            .get::<MeshMaterial3d<AbstractMaterial>>(entity)
            .expect("entity should have MeshMaterial3d<AbstractMaterial>")
            .0
            .clone()
    }

    /// Proves [`SurfaceMaterialKey::from_components`] normalizes IEEE-754 `-0.0` to `+0.0` across
    /// both [`SurfaceParams`] and [`ShaderUniforms`].
    ///
    /// Catches cache fragmentation regressions where `-0.0_f32.to_bits() != 0.0_f32.to_bits()`
    /// would allocate duplicate materials for visually identical entities.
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

    /// Proves the full 3-state [`SurfaceMaterialCache`] lifecycle:
    /// 1. Static entities with identical [`SurfaceParams`] deduplicate onto one shared `Handle`.
    /// 2. Mutating one entity triggers a single copy-on-write (COW) fork + [`OwnedMaterialHandle`]
    ///    tag while leaving sibling entities completely untouched.
    /// 3. Subsequent frame mutations on the forked entity update `Assets<AbstractMaterial>`
    ///    in-place (same `AssetId`, zero new VRAM allocations).
    /// 4. Dropped shared assets are detected and pruned cleanly via [`SurfaceMaterialCache::prune_stale`].
    ///
    /// Catches animated VRAM leaks, accidental cross-entity mutation through shared handles, and
    /// stale `AssetId` retention.
    #[test]
    fn static_dedup_cow_fork_and_stale_pruning() {
        let mut app = headless_sync_app();

        // 1. Two static entities with identical defaults share one cached Handle<AbstractMaterial>.
        let e1 = app.world_mut().spawn(SurfaceParams::default()).id();
        let e2 = app.world_mut().spawn(SurfaceParams::default()).id();
        app.update();

        let h1 = material_handle(&app, e1);
        let h2 = material_handle(&app, e2);
        assert_eq!(
            h1.id(),
            h2.id(),
            "static entities should share cached handle"
        );
        assert!(app.world().get::<OwnedMaterialHandle>(e1).is_none());
        assert_eq!(app.world().resource::<SurfaceMaterialCache>().len(), 1);

        // 2. Mutate e1 -> COW-fork ONCE and leave e2's shared material untouched.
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

        // 3. Subsequent frame mutation on e1 updates IN-PLACE (identical AssetId, zero churn).
        app.world_mut()
            .get_mut::<SurfaceParams>(e1)
            .expect("e1 surface")
            .roughness = 0.2;
        app.update();
        let h1_after = material_handle(&app, e1);
        assert_eq!(h1_after.id(), h1_forked.id());
        let mats = app.world().resource::<Assets<AbstractMaterial>>();
        assert!((mats.get(&h1_after).expect("mat1").base.perceptual_roughness - 0.2).abs() < 1e-6);

        // 4. Removing underlying assets simulates GC drop -> prune_stale clears the weak cache,
        //    and a freshly spawned entity cleanly re-populates it.
        drop(h1);
        drop(h2);
        app.world_mut().despawn(e2);
        app.world_mut()
            .resource_mut::<Assets<AbstractMaterial>>()
            .remove(h1_forked.id());
        assert_eq!(app.world().resource::<SurfaceMaterialCache>().len(), 1);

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

    /// Proves [`KalpaSyncPlugin`] translates [`MeshSource`], [`LightParams`], and [`CameraParams`]
    /// into native Bevy `Mesh3d`, `PointLight`/`DirectionalLight`/`SpotLight`, and `Camera3d`/
    /// `Camera`/`Projection` components in a headless world, including in-place updates on changes.
    ///
    /// Catches regressions in procedural primitive dispatch, degree-to-radian FOV conversion,
    /// shadow flag decoding, and headless compatibility when `AssetServer` is absent.
    #[test]
    fn syncs_meshes_lights_and_cameras_headlessly() {
        let mut app = headless_sync_app();

        // Spawn all 4 procedural mesh primitives (Cuboid, Sphere, Plane3d, Cylinder).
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

        let point_e = app.world_mut().spawn(LightParams::default()).id();
        let dir_e = app
            .world_mut()
            .spawn(LightParams {
                kind: 1,
                intensity: 5000.0,
                shadows_enabled: 0,
                ..Default::default()
            })
            .id();
        let spot_e = app
            .world_mut()
            .spawn(LightParams {
                kind: 2,
                intensity: 2500.0,
                range: 15.0,
                shadows_enabled: 1,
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

        for mesh_e in [mesh_cuboid, mesh_sphere, mesh_plane, mesh_cyl] {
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

        let sl = app.world().get::<SpotLight>(spot_e).expect("spot light");
        assert!((sl.intensity - 2500.0).abs() < 1e-6);
        assert!((sl.range - 15.0).abs() < 1e-6);

        let cam = app.world().get::<Camera>(cam_e).expect("camera");
        assert!(!cam.is_active);
        assert!(matches!(cam.clear_color, ClearColorConfig::Custom(_)));
        assert!(app.world().get::<Camera3d>(cam_e).is_some());
        let proj = app.world().get::<Projection>(cam_e).expect("proj");
        match proj {
            Projection::Perspective(p) => assert!((p.fov - 60.0_f32.to_radians()).abs() < 1e-5),
            _ => panic!("expected perspective projection"),
        }

        // Mutating LightParams & CameraParams on a later frame must update components in-place.
        app.world_mut()
            .get_mut::<LightParams>(dir_e)
            .expect("dir params")
            .intensity = 9000.0;
        app.world_mut()
            .get_mut::<CameraParams>(cam_e)
            .expect("cam params")
            .active = 1;
        app.update();

        assert!(
            (app.world()
                .get::<DirectionalLight>(dir_e)
                .expect("dir light")
                .illuminance
                - 9000.0)
                .abs()
                < 1e-6
        );
        assert!(app.world().get::<Camera>(cam_e).expect("camera").is_active);
    }

    #[test]
    fn active_camera_attaches_camera3d_and_updates_in_place() {
        let mut app = headless_sync_app();
        let cam_e = app.world_mut().spawn(CameraParams::default()).id();
        app.update();

        assert!(app.world().get::<Camera3d>(cam_e).is_some());
        let cam = app.world().get::<Camera>(cam_e).expect("camera");
        assert!(cam.is_active);
        let proj = app.world().get::<Projection>(cam_e).expect("projection");
        assert!(matches!(
            proj,
            Projection::Perspective(p) if (p.fov - 45.0_f32.to_radians()).abs() < 1e-5
        ));

        app.world_mut()
            .get_mut::<CameraParams>(cam_e)
            .expect("cam params")
            .fov_deg = 72.0;
        app.update();

        let updated_proj = app.world().get::<Projection>(cam_e).expect("projection");
        assert!(matches!(
            updated_proj,
            Projection::Perspective(p) if (p.fov - 72.0_f32.to_radians()).abs() < 1e-5
        ));
    }

    #[test]
    fn prepass_pipeline_detection_guards_shadow_shaders() {
        use bevy::render::render_resource::{FragmentState, RenderPipelineDescriptor, VertexState};
        use bevy::shader::ShaderDefVal;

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
