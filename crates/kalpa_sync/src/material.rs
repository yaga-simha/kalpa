//! Single-struct [`AbstractMaterial`] (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>`)
//! and `AssetId`-backed copy-on-write [`SurfaceMaterialCache`].
//!
//! # Intent
//!
//! Provide one concrete Bevy PBR extension material capable of running default `StandardMaterial`
//! entities alongside custom `.wesl`/`.wgsl` vertex + fragment shaders, while deduplicating
//! static materials and eliminating per-frame GPU allocation leaks on animated entities.
//!
//! # Constraints (Verified Bevy `0.20.1` `.wesl` Binding Layout)
//!
//! Custom `.wesl` shaders must bind uniforms and textures using `@group(constants::MATERIAL_BIND_GROUP)`:
//! - `@binding(100)`: `kalpa_params: array<vec4<f32>, 8>`
//! - `@binding(101)` / `@binding(102)`: `tex0` / `sampler0`
//! - `@binding(103)` / `@binding(104)`: `tex1` / `sampler1`
//! - `@binding(105)` / `@binding(106)`: `tex2` / `sampler2`
//! - `@binding(107)` / `@binding(108)`: `tex3` / `sampler3`
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use bevy_asset::{Asset, AssetId, Assets, Handle, StrongHandle};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_math::Vec4;
use bevy_mesh::{Mesh, MeshVertexBufferLayoutRef};
use bevy_pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
    StandardMaterial,
};
use bevy_reflect::TypePath;
use bevy_render::render_resource::{
    AsBindGroup, Face, RenderPipelineDescriptor, SpecializedMeshPipelineError,
};
use bevy_shader::{Shader, ShaderDefVal};

use crate::cache::WeakAssetCache;
use crate::{MeshKind, MeshSource, SurfaceMaterialKey, SurfaceParams, norm_f32_bits};

/// Single-struct extended PBR material combining [`StandardMaterial`] with [`KalpaShaderExt`].
pub type AbstractMaterial = ExtendedMaterial<StandardMaterial, KalpaShaderExt>;

/// Pipeline specialization key extracted from [`KalpaShaderExt`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KalpaShaderKey {
    /// Optional custom vertex `.wesl` / `.wgsl` shader asset ID.
    pub vert_shader: Option<AssetId<Shader>>,
    /// Optional custom fragment `.wesl` / `.wgsl` shader asset ID.
    pub frag_shader: Option<AssetId<Shader>>,
    /// Face culling mode (`0 = Back`, `1 = Front`, `2 = None`).
    pub cull_mode: u8,
    /// Shader specialization bitmask forwarded from [`SurfaceParams::shader_defs`](crate::SurfaceParams::shader_defs).
    pub shader_defs: u32,
}

/// Global weak handle table mapping indexed shader [`AssetId`]s to `Weak<StrongHandle>`.
type ShaderHandleMap = HashMap<AssetId<Shader>, Weak<StrongHandle>>;

/// Locks the weak `AssetId<Shader> -> Weak<StrongHandle>` table, recovering cleanly from poison.
fn lock_shader_cache() -> MutexGuard<'static, ShaderHandleMap> {
    static CACHE: OnceLock<Mutex<ShaderHandleMap>> = OnceLock::new();
    CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Records a weak reference to `handle`'s `StrongHandle` (if indexed) and returns its [`AssetId`].
fn register_shader_handle(handle: Option<&Handle<Shader>>) -> Option<AssetId<Shader>> {
    let handle = handle?;
    let id = handle.id();
    if let Handle::Strong(arc) = handle {
        let mut guard = lock_shader_cache();
        if guard.len() >= 64 {
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
        guard.insert(id, Arc::downgrade(arc));
    }
    Some(id)
}

/// Upgrades a cached [`AssetId`] back into a live [`Handle`] for pipeline specialization.
fn resolve_shader_handle(id: AssetId<Shader>) -> Option<Handle<Shader>> {
    match id {
        AssetId::Uuid { uuid } => Some(Handle::Uuid(uuid, core::marker::PhantomData)),
        AssetId::Index { .. } => {
            let mut guard = lock_shader_cache();
            guard
                .get(&id)
                .and_then(Weak::upgrade)
                .map(Handle::Strong)
                .or_else(|| {
                    guard.remove(&id);
                    None
                })
        }
    }
}

/// Custom shader extension bindings (`@group(constants::MATERIAL_BIND_GROUP)` bindings `100..=108`).
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, Default)]
#[bind_group_data(KalpaShaderKey)]
pub struct KalpaShaderExt {
    /// Uniform array `kalpa_params: array<vec4<f32>, 8>` at `@binding(100)`.
    #[uniform(100)]
    pub params: [Vec4; 8],
    /// Optional texture `tex0` at `@binding(101)` with sampler at `@binding(102)`.
    #[texture(101)]
    #[sampler(102)]
    pub tex0: Option<Handle<Image>>,
    /// Optional texture `tex1` at `@binding(103)` with sampler at `@binding(104)`.
    #[texture(103)]
    #[sampler(104)]
    pub tex1: Option<Handle<Image>>,
    /// Optional texture `tex2` at `@binding(105)` with sampler at `@binding(106)`.
    #[texture(105)]
    #[sampler(106)]
    pub tex2: Option<Handle<Image>>,
    /// Optional texture `tex3` at `@binding(107)` with sampler at `@binding(108)`.
    #[texture(107)]
    #[sampler(108)]
    pub tex3: Option<Handle<Image>>,
    /// Optional custom vertex shader handle applied during pipeline specialization.
    pub vert_shader: Option<Handle<Shader>>,
    /// Optional custom fragment shader handle applied during pipeline specialization.
    pub frag_shader: Option<Handle<Shader>>,
    /// Face culling mode (`0 = Back`, `1 = Front`, `2 = None`).
    pub cull_mode: u8,
    /// Shader specialization bitmask.
    pub shader_defs: u32,
}

impl From<&KalpaShaderExt> for KalpaShaderKey {
    fn from(ext: &KalpaShaderExt) -> Self {
        Self {
            vert_shader: register_shader_handle(ext.vert_shader.as_ref()),
            frag_shader: register_shader_handle(ext.frag_shader.as_ref()),
            cull_mode: ext.cull_mode,
            shader_defs: ext.shader_defs,
        }
    }
}

/// Returns `true` when `descriptor` belongs to a shadow/depth prepass (`PREPASS_PIPELINE`),
/// whose shader signatures differ from forward PBR and must not be overwritten.
pub(crate) fn is_prepass_pipeline(descriptor: &RenderPipelineDescriptor) -> bool {
    let has_prepass_def = |defs: &[ShaderDefVal]| {
        defs.iter()
            .any(|d| matches!(d, ShaderDefVal::Bool(k, true) if k == "PREPASS_PIPELINE"))
    };
    descriptor.label.as_deref() == Some("prepass_pipeline")
        || has_prepass_def(&descriptor.vertex.shader_defs)
        || descriptor
            .fragment
            .as_ref()
            .is_some_and(|f| has_prepass_def(&f.shader_defs))
}

impl MaterialExtension for KalpaShaderExt {
    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let data = key.bind_group_data;
        if !is_prepass_pipeline(descriptor) {
            if let Some(vert) = data.vert_shader.and_then(resolve_shader_handle) {
                descriptor.vertex.shader = vert;
            }
            if let (Some(frag), Some(frag_state)) = (
                data.frag_shader.and_then(resolve_shader_handle),
                descriptor.fragment.as_mut(),
            ) {
                frag_state.shader = frag;
            }
        }
        descriptor.primitive.cull_mode = cull_mode_from_u8(data.cull_mode);
        Ok(())
    }
}

/// Decodes Kalpa's wire face-culling byte (`0 = Back`, `1 = Front`, `2 = None`).
#[inline]
pub(crate) fn cull_mode_from_u8(cull_mode: u8) -> Option<Face> {
    match cull_mode {
        1 => Some(Face::Front),
        2 => None,
        _ => Some(Face::Back),
    }
}

/// Marker component indicating an entity owns a unique COW-forked [`AbstractMaterial`] handle.
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedMaterialHandle;

/// Compact 56-byte deduplication key for [`SurfaceParams`]-only entities (no `ShaderUniforms`
/// and no `SurfaceAssets`), avoiding the 984-byte [`SurfaceMaterialKey`] stack footprint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SurfaceOnlyKey {
    base_color: [u32; 4],
    emissive: [u32; 4],
    metallic: u32,
    roughness: u32,
    flags: [u8; 4],
    shader_defs: u32,
    uv_scale: [u32; 2],
    uv_offset: [u32; 2],
}

impl SurfaceOnlyKey {
    #[inline]
    pub(crate) fn from_surface(surface: &SurfaceParams) -> Self {
        Self {
            base_color: surface.base_color.map(norm_f32_bits),
            emissive: surface.emissive.map(norm_f32_bits),
            metallic: norm_f32_bits(surface.metallic),
            roughness: norm_f32_bits(surface.roughness),
            flags: [surface.unlit, surface.alpha_mode, surface.cull_mode, 0],
            shader_defs: surface.shader_defs,
            uv_scale: surface.uv_scale.map(norm_f32_bits),
            uv_offset: surface.uv_offset.map(norm_f32_bits),
        }
    }

    #[inline]
    fn from_full_key(key: &SurfaceMaterialKey) -> Self {
        Self {
            base_color: key.base_color,
            emissive: key.emissive,
            metallic: key.metallic,
            roughness: key.roughness,
            flags: key.flags,
            shader_defs: key.shader_defs,
            uv_scale: key.uv_scale,
            uv_offset: key.uv_offset,
        }
    }
}

/// Weak-reference deduplication cache for static/shared [`AbstractMaterial`] handles.
///
/// Splits compact `SurfaceParams`-only keys (`56 B`) from full shader/asset keys (`Box`-indirected)
/// and upgrades live handles via `Weak<StrongHandle>` with zero heap allocations on cache hits.
#[derive(Resource, Default, Debug)]
pub struct SurfaceMaterialCache {
    surface_only: WeakAssetCache<SurfaceOnlyKey, AbstractMaterial>,
    full: WeakAssetCache<Box<SurfaceMaterialKey>, AbstractMaterial>,
}

impl SurfaceMaterialCache {
    /// Returns a live shared handle matching `key`, or calls `build` to allocate and cache one.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn get_or_insert(
        &mut self,
        key: SurfaceMaterialKey,
        assets: &mut Assets<AbstractMaterial>,
        build: impl FnOnce() -> AbstractMaterial,
    ) -> Handle<AbstractMaterial> {
        if key.params.is_none() && key.assets.is_none() {
            let short = SurfaceOnlyKey::from_full_key(&key);
            return self
                .surface_only
                .get_or_insert_by_ref(&short, assets, || short, build);
        }
        if let Some(handle) = self.full.get_handle(&key, assets) {
            return handle;
        }
        let handle = assets.add(build());
        self.full.insert_handle(Box::new(key), &handle, assets);
        handle
    }

    /// Borrow-keyed lookup/insert that avoids moving `SurfaceMaterialKey` on cache hits.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    #[cfg_attr(not(feature = "profiling"), inline)]
    pub(crate) fn get_or_insert_ref(
        &mut self,
        key: &SurfaceMaterialKey,
        assets: &mut Assets<AbstractMaterial>,
        build: impl FnOnce() -> AbstractMaterial,
    ) -> Handle<AbstractMaterial> {
        if key.params.is_none() && key.assets.is_none() {
            let short = SurfaceOnlyKey::from_full_key(key);
            return self
                .surface_only
                .get_or_insert_by_ref(&short, assets, || short, build);
        }
        self.full
            .get_or_insert_by_ref(key, assets, || Box::new(key.clone()), build)
    }

    /// Fast-path lookup/insert for `SurfaceParams`-only entities without building a 984-byte
    /// [`SurfaceMaterialKey`].
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    #[cfg_attr(not(feature = "profiling"), inline)]
    pub(crate) fn get_or_insert_surface_only(
        &mut self,
        key: &SurfaceOnlyKey,
        assets: &mut Assets<AbstractMaterial>,
        build: impl FnOnce() -> AbstractMaterial,
    ) -> Handle<AbstractMaterial> {
        self.surface_only
            .get_or_insert_by_ref(key, assets, || *key, build)
    }

    /// Returns `true` if `key` maps to the exact same `AssetId` as `handle`.
    #[inline]
    pub fn matches_handle(
        &self,
        key: &SurfaceMaterialKey,
        handle: &Handle<AbstractMaterial>,
    ) -> bool {
        if key.params.is_none() && key.assets.is_none() {
            let short = SurfaceOnlyKey::from_full_key(key);
            self.surface_only.matches_id(&short, handle.id())
        } else {
            self.full.matches_id(key, handle.id())
        }
    }

    /// Fast-path match check for `SurfaceParams`-only entities.
    #[inline]
    pub(crate) fn matches_surface_only(
        &self,
        key: &SurfaceOnlyKey,
        handle: &Handle<AbstractMaterial>,
    ) -> bool {
        self.surface_only.matches_id(key, handle.id())
    }

    /// Removes all cached entries whose underlying asset has already been dropped; returns how many were pruned.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn prune_stale(&mut self, assets: &Assets<AbstractMaterial>) -> usize {
        self.surface_only.prune_stale(assets) + self.full.prune_stale(assets)
    }

    /// Number of keys currently tracked by the cache.
    pub fn len(&self) -> usize {
        self.surface_only.len() + self.full.len()
    }

    /// Returns `true` when the cache holds no keys.
    pub fn is_empty(&self) -> bool {
        self.surface_only.is_empty() && self.full.is_empty()
    }
}

/// Canonical hashable deduplication key for procedural [`MeshSource`] primitives.
///
/// Normalizes IEEE-754 `-0.0 -> +0.0` and canonicalizes NaN bit patterns, zeroing unused dimension
/// slots per primitive `kind` (`0..=3`, `5`, `6`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshKey {
    /// Procedural primitive kind (`0 = Cuboid`, `1 = Sphere`, `2 = Plane3d`, `3 = Cylinder`, `5 = Capsule3d`, `6 = Rectangle`).
    pub kind: u8,
    /// Canonical `u32` IEEE-754 dimension bits (`-0.0 -> +0.0`, NaN canonicalized, unused zeroed).
    pub dims: [u32; 4],
}

impl MeshKey {
    /// Builds a normalized [`MeshKey`] for procedural primitives, returning `None` for
    /// asset-backed (`4`) or unknown kinds.
    #[inline]
    pub fn from_mesh_source(src: &MeshSource) -> Option<Self> {
        let z = norm_f32_bits(0.0);
        let kind = MeshKind::from_u8(src.kind)?;
        let dims = match kind {
            MeshKind::Cuboid => [
                norm_f32_bits(src.dims[0]),
                norm_f32_bits(src.dims[1]),
                norm_f32_bits(src.dims[2]),
                z,
            ],
            MeshKind::Sphere => [norm_f32_bits(src.dims[0]), z, z, z],
            MeshKind::Plane3d => [
                norm_f32_bits(src.dims[0]),
                norm_f32_bits(if src.dims[1].is_finite() && src.dims[1] > 0.0 {
                    src.dims[1].floor().min(256.0)
                } else {
                    0.0
                }),
                norm_f32_bits(src.dims[2]),
                z,
            ],
            MeshKind::Cylinder | MeshKind::Capsule3d | MeshKind::Rectangle => {
                [norm_f32_bits(src.dims[0]), norm_f32_bits(src.dims[1]), z, z]
            }
            MeshKind::Asset => return None,
        };
        Some(Self {
            kind: src.kind,
            dims,
        })
    }
}

/// Weak-reference deduplication cache for procedural [`Mesh`] handles keyed by normalized `(kind, dims)`.
#[derive(Resource, Default, Debug)]
pub struct MeshCache {
    inner: WeakAssetCache<MeshKey, Mesh>,
}

impl MeshCache {
    /// Returns a live cached procedural mesh matching `key`, or calls `build` once and caches its `AssetId`.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    #[cfg_attr(not(feature = "profiling"), inline)]
    pub fn get_or_insert(
        &mut self,
        key: MeshKey,
        assets: &mut Assets<Mesh>,
        build: impl FnOnce() -> Mesh,
    ) -> Handle<Mesh> {
        self.inner.get_or_insert_by_ref(&key, assets, || key, build)
    }

    /// Removes all cached entries whose underlying [`Mesh`] asset has been dropped; returns how many were pruned.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn prune_stale(&mut self, assets: &Assets<Mesh>) -> usize {
        self.inner.prune_stale(assets)
    }

    /// Number of procedural mesh keys currently tracked by the cache.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when the cache holds no keys.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_mesh::MeshBuilder;
    use bevy_mesh::primitives::CuboidMeshBuilder;
    use bevy_render::render_resource::{FragmentState, VertexState};

    static SHADER_CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn kalpa_shader_key_from_ext_captures_uuid_strong_and_flags() {
        let _lock = SHADER_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut shaders = Assets::<Shader>::default();
        let uuid_handle = Handle::<Shader>::default();
        let strong_handle = shaders.add(Shader::from_wgsl("", "test_vert.wgsl"));

        let ext = KalpaShaderExt {
            vert_shader: Some(strong_handle.clone()),
            frag_shader: Some(uuid_handle.clone()),
            cull_mode: 2,
            shader_defs: 0xA5A5_5A5A,
            ..Default::default()
        };

        let key = KalpaShaderKey::from(&ext);
        assert_eq!(key.vert_shader, Some(strong_handle.id()));
        assert_eq!(key.frag_shader, Some(uuid_handle.id()));
        assert_eq!(key.cull_mode, 2);
        assert_eq!(key.shader_defs, 0xA5A5_5A5A);

        let empty_key = KalpaShaderKey::from(&KalpaShaderExt::default());
        assert_eq!(empty_key.vert_shader, None);
        assert_eq!(empty_key.frag_shader, None);
        assert_eq!(empty_key.cull_mode, 0);
        assert_eq!(empty_key.shader_defs, 0);
    }

    #[test]
    fn resolve_shader_handle_distinguishes_uuid_and_indexed_lifetime() {
        let _lock = SHADER_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let uuid_id = Handle::<Shader>::default().id();
        assert!(matches!(uuid_id, AssetId::Uuid { .. }));
        let resolved_uuid = resolve_shader_handle(uuid_id).expect("uuid handle resolves");
        assert_eq!(resolved_uuid.id(), uuid_id);

        let shaders = Assets::<Shader>::default();
        let strong = shaders.reserve_handle();
        let index_id = strong.id();
        assert!(matches!(index_id, AssetId::Index { .. }));

        assert_eq!(register_shader_handle(Some(&strong)), Some(index_id));
        let upgraded = resolve_shader_handle(index_id).expect("live indexed handle upgrades");
        assert_eq!(upgraded.id(), index_id);

        drop(upgraded);
        drop(strong);

        assert!(resolve_shader_handle(index_id).is_none());
        assert!(!lock_shader_cache().contains_key(&index_id));
    }

    #[test]
    fn weak_shader_cache_prunes_dead_entries_at_64_plus() {
        let _lock = SHADER_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let shaders = Assets::<Shader>::default();
        let mut live_handles = Vec::with_capacity(65);
        let mut dead_ids = Vec::with_capacity(65);
        for _ in 0..65 {
            let h = shaders.reserve_handle();
            let id = register_shader_handle(Some(&h)).expect("registered");
            dead_ids.push(id);
            live_handles.push(h);
        }

        live_handles.clear();

        let live = shaders.reserve_handle();
        let live_id = register_shader_handle(Some(&live)).expect("live registered");

        let trigger = shaders.reserve_handle();
        let trigger_id = register_shader_handle(Some(&trigger)).expect("trigger registered");

        {
            let guard = lock_shader_cache();
            for id in &dead_ids {
                assert!(
                    !guard.contains_key(id),
                    "dropped weak shader handle should have been pruned"
                );
            }
            assert!(guard.contains_key(&live_id));
            assert!(guard.contains_key(&trigger_id));
        }

        assert!(resolve_shader_handle(live_id).is_some());
        assert!(resolve_shader_handle(trigger_id).is_some());
    }

    #[test]
    fn is_prepass_pipeline_handles_fragment_only_and_false_flags() {
        let frag_only_prepass = RenderPipelineDescriptor {
            label: Some("custom_forward_label".into()),
            vertex: VertexState::default(),
            fragment: Some(FragmentState {
                shader_defs: vec![ShaderDefVal::Bool("PREPASS_PIPELINE".into(), true)],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(is_prepass_pipeline(&frag_only_prepass));

        let false_flag_desc = RenderPipelineDescriptor {
            label: Some("custom_forward_label".into()),
            vertex: VertexState {
                shader_defs: vec![ShaderDefVal::Bool("PREPASS_PIPELINE".into(), false)],
                ..Default::default()
            },
            fragment: Some(FragmentState {
                shader_defs: vec![ShaderDefVal::Bool("PREPASS_PIPELINE".into(), false)],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(!is_prepass_pipeline(&false_flag_desc));

        let minimal_no_frag = RenderPipelineDescriptor {
            label: None,
            vertex: VertexState::default(),
            fragment: None,
            ..Default::default()
        };
        assert!(!is_prepass_pipeline(&minimal_no_frag));
    }

    #[test]
    fn cull_mode_from_u8_maps_all_variants() {
        assert_eq!(cull_mode_from_u8(0), Some(Face::Back));
        assert_eq!(cull_mode_from_u8(1), Some(Face::Front));
        assert_eq!(cull_mode_from_u8(2), None);
        assert_eq!(cull_mode_from_u8(255), Some(Face::Back));
    }

    #[test]
    fn surface_material_cache_stale_overwrite_and_partial_prune() {
        let mut assets = Assets::<AbstractMaterial>::default();
        let mut cache = SurfaceMaterialCache::default();

        let key1 =
            SurfaceMaterialKey::from_components(&crate::SurfaceParams::default(), None, None);
        let key2 = SurfaceMaterialKey::from_components(
            &crate::SurfaceParams {
                metallic: 1.0,
                ..Default::default()
            },
            None,
            None,
        );

        let h1 = cache.get_or_insert(key1.clone(), &mut assets, AbstractMaterial::default);
        let h2 = cache.get_or_insert(key2, &mut assets, AbstractMaterial::default);
        assert_eq!(cache.len(), 2);
        assert!(cache.matches_handle(&key1, &h1));
        assert!(!cache.matches_handle(&key1, &h2));

        let h2_id = h2.id();
        drop(h2);
        assets.remove(h2_id);

        assert_eq!(cache.prune_stale(&assets), 1);
        assert_eq!(cache.len(), 1);

        let mut rebuilt = false;
        let h1_cached = cache.get_or_insert(key1.clone(), &mut assets, || {
            rebuilt = true;
            AbstractMaterial::default()
        });
        assert!(!rebuilt);
        assert_eq!(h1_cached.id(), h1.id());

        let h1_id = h1.id();
        drop(h1);
        drop(h1_cached);
        assets.remove(h1_id);

        let h1_rebuilt = cache.get_or_insert(key1, &mut assets, AbstractMaterial::default);
        assert_ne!(h1_rebuilt.id(), h1_id);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn surface_material_cache_opportunistically_prunes_at_threshold() {
        let mut assets = Assets::<AbstractMaterial>::default();
        let mut cache = SurfaceMaterialCache::default();

        for i in 0..64 {
            let key = SurfaceMaterialKey::from_components(
                &crate::SurfaceParams {
                    metallic: i as f32,
                    ..Default::default()
                },
                None,
                None,
            );
            let handle = cache.get_or_insert(key, &mut assets, AbstractMaterial::default);
            let id = handle.id();
            drop(handle);
            assets.remove(id);
        }
        assert_eq!(cache.len(), 64);

        let fresh_key = SurfaceMaterialKey::from_components(
            &crate::SurfaceParams {
                metallic: 999.0,
                ..Default::default()
            },
            None,
            None,
        );
        let _live = cache.get_or_insert(fresh_key, &mut assets, AbstractMaterial::default);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn mesh_key_normalizes_neg_zero_and_unused_dims_and_mesh_cache_dedups() {
        let s1 = MeshSource {
            kind: 1,
            dims: [-0.0, 99.0, -5.0, 42.0],
            ..Default::default()
        };
        let s2 = MeshSource {
            kind: 1,
            dims: [0.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        assert_eq!(
            MeshKey::from_mesh_source(&s1),
            MeshKey::from_mesh_source(&s2)
        );
        assert!(
            MeshKey::from_mesh_source(&MeshSource {
                kind: 4,
                ..Default::default()
            })
            .is_none()
        );

        let cap1 = MeshKey::from_mesh_source(&MeshSource {
            kind: 5,
            dims: [0.5, 2.0, 99.0, -0.0],
            ..Default::default()
        });
        let cap2 = MeshKey::from_mesh_source(&MeshSource {
            kind: 5,
            dims: [0.5, 2.0, 0.0, 0.0],
            ..Default::default()
        });
        assert_eq!(cap1, cap2);

        let rect = MeshKey::from_mesh_source(&MeshSource {
            kind: 6,
            dims: [3.0, 4.0, 10.0, 20.0],
            ..Default::default()
        });
        assert!(rect.is_some());

        let mut meshes = Assets::<Mesh>::default();
        let mut cache = MeshCache::default();
        let k_cube = MeshKey::from_mesh_source(&MeshSource {
            kind: 0,
            dims: [1.0, 2.0, 3.0, 999.0],
            ..Default::default()
        })
        .expect("cuboid key");

        let h1 = cache.get_or_insert(k_cube, &mut meshes, || CuboidMeshBuilder::default().build());
        let h2 = cache.get_or_insert(k_cube, &mut meshes, || {
            panic!("should hit cached cuboid handle")
        });
        assert_eq!(h1.id(), h2.id());
        assert_eq!(cache.len(), 1);

        let id = h1.id();
        drop(h1);
        drop(h2);
        meshes.remove(id);
        assert_eq!(cache.prune_stale(&meshes), 1);
        assert!(cache.is_empty());
    }
}
