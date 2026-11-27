//! Single-struct `AbstractMaterial` (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>`)
//! and `AssetId`-backed copy-on-write `SurfaceMaterialCache`.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use bevy::asset::{AssetId, StrongHandle};
use bevy::pbr::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, Face, RenderPipelineDescriptor, SpecializedMeshPipelineError,
};
use bevy::shader::Shader;

use crate::SurfaceMaterialKey;

/// Single-struct extended PBR material combining [`StandardMaterial`] with [`KalpaShaderExt`].
pub type AbstractMaterial = ExtendedMaterial<StandardMaterial, KalpaShaderExt>;

/// Pipeline specialization key extracted from [`KalpaShaderExt`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KalpaShaderKey {
    /// Optional custom vertex `.wesl` / `.wgsl` shader asset id.
    pub vert_shader: Option<AssetId<Shader>>,
    /// Optional custom fragment `.wesl` / `.wgsl` shader asset id.
    pub frag_shader: Option<AssetId<Shader>>,
    /// Face culling mode (`0=Back, 1=Front, 2=None`).
    pub cull_mode: u8,
    /// Shader specialization bitmask.
    pub shader_defs: u32,
}

fn shader_handle_cache() -> &'static Mutex<HashMap<AssetId<Shader>, Weak<StrongHandle>>> {
    static CACHE: OnceLock<Mutex<HashMap<AssetId<Shader>, Weak<StrongHandle>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_shader_handle(handle: Option<&Handle<Shader>>) -> Option<AssetId<Shader>> {
    let handle = handle?;
    let id = handle.id();
    if let Handle::Strong(arc) = handle {
        let mut guard = shader_handle_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 64 {
            guard.retain(|_, w| w.strong_count() > 0);
        }
        guard.insert(id, Arc::downgrade(arc));
    }
    Some(id)
}

fn resolve_shader_handle(id: AssetId<Shader>) -> Option<Handle<Shader>> {
    match id {
        AssetId::Uuid { uuid } => Some(Handle::Uuid(uuid, core::marker::PhantomData)),
        AssetId::Index { .. } => {
            let mut guard = shader_handle_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(arc) = guard.get(&id).and_then(Weak::upgrade) {
                Some(Handle::Strong(arc))
            } else {
                guard.remove(&id);
                None
            }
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
    /// Face culling mode (`0=Back, 1=Front, 2=None`).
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

impl MaterialExtension for KalpaShaderExt {
    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if let Some(vert) = key
            .bind_group_data
            .vert_shader
            .and_then(resolve_shader_handle)
        {
            descriptor.vertex.shader = vert;
        }
        if let (Some(frag), Some(frag_state)) = (
            key.bind_group_data
                .frag_shader
                .and_then(resolve_shader_handle),
            descriptor.fragment.as_mut(),
        ) {
            frag_state.shader = frag;
        }
        descriptor.primitive.cull_mode = cull_mode_from_u8(key.bind_group_data.cull_mode);
        Ok(())
    }
}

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

/// Weak-reference deduplication cache for static/shared [`AbstractMaterial`] handles.
///
/// Stores [`AssetId<AbstractMaterial>`] without holding strong refcounts and upgrades via
/// [`Assets::get_strong_handle`], pruning stale entries on cache lookup.
#[derive(Resource, Default, Debug)]
pub struct SurfaceMaterialCache {
    entries: HashMap<SurfaceMaterialKey, AssetId<AbstractMaterial>>,
}

impl SurfaceMaterialCache {
    /// Looks up a live shared material handle by `key` or inserts a newly built material.
    pub fn get_or_insert(
        &mut self,
        key: SurfaceMaterialKey,
        assets: &mut Assets<AbstractMaterial>,
        build: impl FnOnce() -> AbstractMaterial,
    ) -> Handle<AbstractMaterial> {
        if let Some(&id) = self.entries.get(&key) {
            if let Some(handle) = assets.get_strong_handle(id) {
                return handle;
            }
            self.entries.remove(&key);
        }
        let handle = assets.add(build());
        self.entries.insert(key, handle.id());
        handle
    }

    /// Prunes any cached entries whose underlying asset has already been dropped.
    pub fn prune_stale(&mut self, assets: &Assets<AbstractMaterial>) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, id| assets.contains(*id));
        before.saturating_sub(self.entries.len())
    }

    /// Number of entries currently tracked by the cache.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache holds no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
