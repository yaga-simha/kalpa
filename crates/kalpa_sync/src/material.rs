//! Single-struct [`AbstractMaterial`] (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>`)
//! and `AssetId`-backed copy-on-write [`SurfaceMaterialCache`].
//!
//! # Intent
//!
//! Provide one concrete Bevy PBR extension material capable of running default `StandardMaterial`
//! entities alongside custom `.wesl`/`.wgsl` vertex + fragment shaders, while deduplicating
//! static materials and eliminating per-frame GPU allocation leaks on animated entities.
//!
//! # How It Delivers
//!
//! 1. **One Material Type for Everything (No Enum):**
//!    [`AbstractMaterial`] extends Bevy's built-in [`StandardMaterial`] with [`KalpaShaderExt`].
//!    Entities without custom shaders inherit Bevy's default PBR pipeline untouched; entities that
//!    set [`SurfaceAssets::vert_shader`](crate::SurfaceAssets::vert_shader) or
//!    [`SurfaceAssets::frag_shader`](crate::SurfaceAssets::frag_shader) override only those
//!    programmable shaders inside `MaterialExtension::specialize`.
//! 2. **Weak `AssetId` Shader Cache (`lock_shader_cache`):**
//!    Bevy's `#[bind_group_data(KalpaShaderKey)]` requires `KalpaShaderKey: Copy + Eq + Hash`,
//!    whereas `Handle<Shader>` wraps an `Arc<StrongHandle>` and is **not** `Copy`. Storing
//!    `Option<AssetId<Shader>>` in [`KalpaShaderKey`] and keeping a weak (`Weak<StrongHandle>`)
//!    side-table lets `MaterialExtension::specialize` recover the live `Handle<Shader>` without
//!    leaking strong reference counts or blocking hot-reloads.
//! 3. **Zero-Leak Weak Material Caching Without `WeakHandle`:**
//!    Bevy `0.20.1` removed `WeakHandle`. [`SurfaceMaterialCache`] stores bare
//!    `AssetId<AbstractMaterial>` keys and upgrades them on demand via `Assets::get_strong_handle`.
//!    Once the last entity drops a shared handle, Bevy frees the material automatically and the
//!    cache overwrites or prunes the stale `AssetId`.
//!
//! # Constraints (Verified Bevy `0.20.1` `.wesl` Binding Layout)
//!
//! Custom `.wesl` shaders must bind uniforms and textures using `@group(constants::MATERIAL_BIND_GROUP)`
//! (never `@group(2)` or `#{MATERIAL_BIND_GROUP}`):
//!
//! - `@binding(100)`: `kalpa_params: array<vec4<f32>, 8>`
//! - `@binding(101)` / `@binding(102)`: `tex0` / `sampler0`
//! - `@binding(103)` / `@binding(104)`: `tex1` / `sampler1`
//! - `@binding(105)` / `@binding(106)`: `tex2` / `sampler2`
//! - `@binding(107)` / `@binding(108)`: `tex3` / `sampler3`
//!
//! # Outcomes
//!
//! - Live `.wesl` shader edits hot-reload cleanly through Bevy's `file_watcher` without leaking
//!   strong shader handles.
//! - Static entities share GPU material instances; animated entities fork once and update in-place.
//!
//! # Examples
//!
//! Minimal Bevy `0.20.1` `.wesl` fragment shader reading `kalpa_params`:
//!
//! ```wgsl
//! import bevy_pbr::render::forward_io::VertexOutput;
//!
//! @group(constants::MATERIAL_BIND_GROUP) @binding(100)
//! var<uniform> kalpa_params: array<vec4<f32>, 8>;
//! @group(constants::MATERIAL_BIND_GROUP) @binding(101)
//! var tex0: texture_2d<f32>;
//! @group(constants::MATERIAL_BIND_GROUP) @binding(102)
//! var sampler0: sampler;
//! ```
#![forbid(unsafe_code)]

use core::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use bevy::asset::{AssetId, StrongHandle};
use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Face, RenderPipelineDescriptor, SpecializedMeshPipelineError,
};
use bevy::shader::{Shader, ShaderDefVal};

use crate::{MeshSource, SurfaceMaterialKey, norm_f32_bits};

/// Single-struct extended PBR material combining [`StandardMaterial`] with [`KalpaShaderExt`].
pub type AbstractMaterial = ExtendedMaterial<StandardMaterial, KalpaShaderExt>;

/// Pipeline specialization key extracted from [`KalpaShaderExt`].
///
/// # Constraints
/// Must remain `Copy + Eq + Hash` for Bevy's `AsBindGroup` pipeline cache, so shader handles are
/// keyed by [`AssetId`] and resolved back to strong handles via `resolve_shader_handle` during
/// `MaterialExtension::specialize`.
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
        .get_or_init(|| Mutex::new(HashMap::default()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Records a weak reference to `handle`'s `StrongHandle` (if indexed) and returns its [`AssetId`].
///
/// Opportunistically sweeps dropped weak entries when the table grows to 64+ slots so
/// long-running live-coding sessions stay bounded.
fn register_shader_handle(handle: Option<&Handle<Shader>>) -> Option<AssetId<Shader>> {
    let handle = handle?;
    let id = handle.id();
    if let Handle::Strong(arc) = handle {
        let mut guard = lock_shader_cache();
        // Opportunistically sweep dead weak pointers so long-running sessions stay bounded.
        if guard.len() >= 64 {
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
        guard.insert(id, Arc::downgrade(arc));
    }
    Some(id)
}

/// Upgrades a cached [`AssetId`] back into a live [`Handle`] for pipeline specialization.
///
/// UUID handles reconstruct directly; indexed handles upgrade from the weak cache and prune
/// dead entries if the underlying shader asset was already freed.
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
///
/// # Intent
/// Pairs uniform registers (`kalpa_params`), four optional texture/sampler slots (`tex0..tex3`),
/// and optional vertex/fragment `.wesl`/`.wgsl` overrides inside one `AsBindGroup` asset.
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
        _layout: &bevy::mesh::MeshVertexBufferLayoutRef,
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
///
/// # Outcomes
/// Once attached, subsequent `PostUpdate` syncs mutate the entity's material asset **in-place**
/// rather than allocating new materials or mutating any shared cache entry.
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnedMaterialHandle;

/// Shared weak-reference `AssetId` cache with geometric-backoff opportunistic stale pruning.
#[derive(Debug)]
struct WeakAssetCache<K, A: Asset> {
    entries: HashMap<K, AssetId<A>>,
    prune_threshold: usize,
}

impl<K, A: Asset> Default for WeakAssetCache<K, A> {
    fn default() -> Self {
        Self {
            entries: HashMap::default(),
            prune_threshold: 64,
        }
    }
}

impl<K: Eq + Hash, A: Asset> WeakAssetCache<K, A> {
    #[inline]
    fn get_or_insert_by_ref(
        &mut self,
        key: &K,
        assets: &mut Assets<A>,
        to_owned: impl FnOnce() -> K,
        build: impl FnOnce() -> A,
    ) -> Handle<A> {
        if let Some(handle) = self
            .entries
            .get(key)
            .copied()
            .and_then(|id| assets.get_strong_handle(id))
        {
            return handle;
        }
        if self.entries.len() >= self.prune_threshold {
            self.prune_stale(assets);
        }
        let handle = assets.add(build());
        // Overwrites any stale AssetId left behind after Bevy freed an unreferenced asset.
        self.entries.insert(to_owned(), handle.id());
        handle
    }

    fn prune_stale(&mut self, assets: &Assets<A>) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, id| assets.contains(*id));
        self.prune_threshold = self.entries.len().saturating_mul(2).max(64);
        before.saturating_sub(self.entries.len())
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Weak-reference deduplication cache for static/shared [`AbstractMaterial`] handles.
///
/// # Intent
/// Lets static entities share a single GPU material handle for instancing without holding
/// permanent strong refcounts that would leak unused materials.
///
/// # How It Delivers
/// Stores `AssetId<AbstractMaterial>` and upgrades live entries on demand via
/// `Assets::get_strong_handle`, automatically replacing or opportunistically pruning stale IDs
/// once all entities referencing an asset have dropped or forked it.
#[derive(Resource, Default, Debug)]
pub struct SurfaceMaterialCache {
    inner: WeakAssetCache<SurfaceMaterialKey, AbstractMaterial>,
}

impl SurfaceMaterialCache {
    /// Returns a live shared handle matching `key`, or calls `build` to allocate and cache one.
    ///
    /// If `key` previously pointed to an `AssetId` whose asset was already freed, the stale ID
    /// is overwritten cleanly with the newly allocated handle.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn get_or_insert(
        &mut self,
        key: SurfaceMaterialKey,
        assets: &mut Assets<AbstractMaterial>,
        build: impl FnOnce() -> AbstractMaterial,
    ) -> Handle<AbstractMaterial> {
        // Look up by ref first, then move `key` only on miss.
        let mut key_opt = Some(key);
        let key_ref = key_opt.as_ref();
        if let Some(handle) = key_ref.and_then(|k| {
            self.inner
                .entries
                .get(k)
                .copied()
                .and_then(|id| assets.get_strong_handle(id))
        }) {
            return handle;
        }
        if self.inner.entries.len() >= self.inner.prune_threshold {
            self.inner.prune_stale(assets);
        }
        let handle = assets.add(build());
        if let Some(owned_key) = key_opt.take() {
            self.inner.entries.insert(owned_key, handle.id());
        }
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
        self.inner
            .get_or_insert_by_ref(key, assets, || key.clone(), build)
    }

    /// Removes all cached entries whose underlying asset has already been dropped; returns how many were pruned.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn prune_stale(&mut self, assets: &Assets<AbstractMaterial>) -> usize {
        self.inner.prune_stale(assets)
    }

    /// Number of keys currently tracked by the cache.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` when the cache holds no keys.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

/// Canonical hashable deduplication key for procedural [`MeshSource`] primitives.
///
/// Normalizes IEEE-754 `-0.0 -> +0.0` and zeroes unused dimension slots per `kind` (`0..=3`) so
/// identical primitive shapes share one GPU [`Mesh`] handle.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshKey {
    /// Procedural primitive kind (`0 = Cuboid`, `1 = Sphere`, `2 = Plane3d`, `3 = Cylinder`).
    pub kind: u8,
    /// Canonical `u32` IEEE-754 dimension bits (`-0.0 -> +0.0`, unused dimensions zeroed).
    pub dims: [u32; 4],
}

impl MeshKey {
    /// Builds a normalized [`MeshKey`] for procedural primitives (`0..=3`), returning `None` for
    /// asset-backed (`4`) or unknown kinds.
    #[inline]
    pub fn from_mesh_source(src: &MeshSource) -> Option<Self> {
        let z = norm_f32_bits(0.0);
        let dims = match src.kind {
            0 => [
                norm_f32_bits(src.dims[0]),
                norm_f32_bits(src.dims[1]),
                norm_f32_bits(src.dims[2]),
                z,
            ],
            1 => [norm_f32_bits(src.dims[0]), z, z, z],
            2 => [norm_f32_bits(src.dims[0]), z, norm_f32_bits(src.dims[2]), z],
            3 => [norm_f32_bits(src.dims[0]), norm_f32_bits(src.dims[1]), z, z],
            _ => return None,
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
    use bevy::render::render_resource::{FragmentState, VertexState};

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

        // Drop all 65 handles at once so the cache still holds >= 64 dead weak entries.
        live_handles.clear();

        let live = shaders.reserve_handle();
        let live_id = register_shader_handle(Some(&live)).expect("live registered");

        // Register a second handle; if `live` didn't already hit `>= 64`, this guarantees cleanup.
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

        // Drop only h2's underlying asset; h1 remains live.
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

        // Drop h1 without calling prune_stale; get_or_insert must overwrite the stale AssetId cleanly.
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

        // Next cache miss crosses threshold (64) and opportunistically sweeps all 64 dead keys.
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

        let mut meshes = Assets::<Mesh>::default();
        let mut cache = MeshCache::default();
        let k_cube = MeshKey::from_mesh_source(&MeshSource {
            kind: 0,
            dims: [1.0, 2.0, 3.0, 999.0],
            ..Default::default()
        })
        .expect("cuboid key");

        let h1 = cache.get_or_insert(k_cube, &mut meshes, || Cuboid::new(1.0, 2.0, 3.0).into());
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
