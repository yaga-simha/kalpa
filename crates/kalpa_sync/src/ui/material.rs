//! Custom UI `.wesl`/`.wgsl` shader material synchronization (`AbstractUiMaterial` + COW [`UiMaterialCache`]).
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use bevy_asset::{Asset, AssetId, AssetServer, Assets, Handle, StrongHandle};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_math::Vec4;
use bevy_reflect::TypePath;
use bevy_render::render_resource::{AsBindGroup, RenderPipelineDescriptor};
use bevy_shader::Shader;
use bevy_ui_render::prelude::{MaterialNode, UiMaterial, UiMaterialKey};
use kalpa_abi::InlineStr;

use crate::cache::WeakAssetCache;
use crate::norm_f32_bits;
use crate::sync_util::load_opt_asset;

/// Hot uniform block for custom UI shaders (`144 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiShaderParams {
    /// Primary linear RGBA tint uniform at `@binding(0)`.
    pub color: [f32; 4],
    /// Eight custom `vec4<f32>` shader parameters at `@binding(1)`.
    pub params: [[f32; 4]; 8],
}

impl Default for UiShaderParams {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            params: [[0.0; 4]; 8],
        }
    }
}

/// Cold shader/texture asset paths paired with [`UiShaderParams`] (`264 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(summary_tick)]
pub struct UiShaderAsset {
    /// Path to fragment `.wesl` / `.wgsl` shader (must import `bevy_ui_render::ui_vertex_output::UiVertexOutput`).
    pub frag_shader: InlineStr<128>,
    /// Optional 2D texture bound at `@binding(2)` with sampler `@binding(3)`.
    pub tex_path: InlineStr<128>,
}

const _: () = {
    assert!(core::mem::size_of::<UiShaderParams>() == 144);
    assert!(core::mem::align_of::<UiShaderParams>() == 4);
    assert!(core::mem::size_of::<UiShaderAsset>() == 264);
    assert!(core::mem::align_of::<UiShaderAsset>() == 4);
};

/// Weak `AssetId<Shader>` table so UI pipeline specialization keys stay `Copy + Eq + Hash` without leaking.
type UiShaderHandleMap = HashMap<AssetId<Shader>, Weak<StrongHandle>>;

fn lock_ui_shader_cache() -> MutexGuard<'static, UiShaderHandleMap> {
    static CACHE: OnceLock<Mutex<UiShaderHandleMap>> = OnceLock::new();
    CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

fn register_ui_shader_handle(handle: Option<&Handle<Shader>>) -> Option<AssetId<Shader>> {
    let handle = handle?;
    let id = handle.id();
    if let Handle::Strong(arc) = handle {
        let mut guard = lock_ui_shader_cache();
        if guard.len() >= 64 {
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
        guard.insert(id, Arc::downgrade(arc));
    }
    Some(id)
}

fn resolve_ui_shader_handle(id: AssetId<Shader>) -> Option<Handle<Shader>> {
    match id {
        AssetId::Uuid { uuid } => Some(Handle::Uuid(uuid, core::marker::PhantomData)),
        AssetId::Index { .. } => {
            let mut guard = lock_ui_shader_cache();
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

/// Pipeline specialization key extracted from [`AbstractUiMaterial`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KalpaUiShaderKey {
    /// Optional custom fragment shader asset ID.
    pub frag_shader: Option<AssetId<Shader>>,
}

/// Bevy [`UiMaterial`] powering hot-reloaded UI `.wesl` fragment shaders.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, Default)]
#[bind_group_data(KalpaUiShaderKey)]
pub struct AbstractUiMaterial {
    /// Primary linear RGBA color uniform at `@binding(0)`.
    #[uniform(0)]
    pub color: Vec4,
    /// Custom shader parameter vectors at `@binding(1)`.
    #[uniform(1)]
    pub params: [Vec4; 8],
    /// Optional 2D texture at `@binding(2)` with sampler `@binding(3)`.
    #[texture(2)]
    #[sampler(3)]
    pub tex: Option<Handle<Image>>,
    /// Custom fragment shader handle applied during specialization.
    pub frag_shader: Option<Handle<Shader>>,
}

impl From<&AbstractUiMaterial> for KalpaUiShaderKey {
    fn from(mat: &AbstractUiMaterial) -> Self {
        Self {
            frag_shader: register_ui_shader_handle(mat.frag_shader.as_ref()),
        }
    }
}

impl UiMaterial for AbstractUiMaterial {
    fn specialize(descriptor: &mut RenderPipelineDescriptor, key: UiMaterialKey<Self>) {
        if let (Some(frag), Some(frag_state)) = (
            key.bind_group_data
                .frag_shader
                .and_then(resolve_ui_shader_handle),
            descriptor.fragment.as_mut(),
        ) {
            frag_state.shader = frag;
        }
    }
}

/// Marks an entity as owning a unique COW-forked `Handle<AbstractUiMaterial>`.
#[derive(Component, Clone, Debug)]
pub struct OwnedUiMaterialHandle(pub Handle<AbstractUiMaterial>);

/// Canonical hash key for deduplicating static [`AbstractUiMaterial`] handles.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct UiMaterialKeyPod {
    /// Canonicalized `f32` bits of `color`.
    pub color_bits: [u32; 4],
    /// Canonicalized `f32` bits of `params`.
    pub param_bits: [[u32; 4]; 8],
    /// Fragment shader asset ID.
    pub frag_shader_id: Option<AssetId<Shader>>,
    /// Texture asset ID.
    pub tex_id: Option<AssetId<Image>>,
}

impl UiMaterialKeyPod {
    fn from_components(
        p: &UiShaderParams,
        frag_shader: Option<&Handle<Shader>>,
        tex: Option<&Handle<Image>>,
    ) -> Self {
        let mut param_bits = [[0u32; 4]; 8];
        for (dst, src) in param_bits.iter_mut().zip(p.params.iter()) {
            *dst = [
                norm_f32_bits(src[0]),
                norm_f32_bits(src[1]),
                norm_f32_bits(src[2]),
                norm_f32_bits(src[3]),
            ];
        }
        Self {
            color_bits: [
                norm_f32_bits(p.color[0]),
                norm_f32_bits(p.color[1]),
                norm_f32_bits(p.color[2]),
                norm_f32_bits(p.color[3]),
            ],
            param_bits,
            frag_shader_id: frag_shader.map(Handle::id),
            tex_id: tex.map(Handle::id),
        }
    }
}

/// Weak handle cache for [`AbstractUiMaterial`].
#[derive(Resource, Default, Debug)]
pub struct UiMaterialCache {
    cache: WeakAssetCache<UiMaterialKeyPod, AbstractUiMaterial>,
}

/// Synchronizes [`UiShaderParams`] + [`UiShaderAsset`] into [`MaterialNode<AbstractUiMaterial>`]
/// using weak deduplication and COW cloning on dynamic entities.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_shader_material(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    materials: Option<ResMut<Assets<AbstractUiMaterial>>>,
    mut cache: ResMut<UiMaterialCache>,
    mut query: Query<
        (
            Entity,
            Option<Ref<UiShaderParams>>,
            Option<Ref<UiShaderAsset>>,
            Option<&mut MaterialNode<AbstractUiMaterial>>,
            Option<&OwnedUiMaterialHandle>,
        ),
        Or<(Changed<UiShaderParams>, Changed<UiShaderAsset>)>,
    >,
) {
    let Some(mut mats) = materials else {
        return;
    };
    let srv = server.as_deref();
    for (e, params_opt, asset_opt, node_opt, owned_opt) in &mut query {
        let sp = params_opt.map(|r| *r).unwrap_or_default();
        let asset = asset_opt.map(|r| *r).unwrap_or_default();
        let frag_shader = load_opt_asset::<Shader>(srv, &asset.frag_shader);
        let tex = load_opt_asset::<Image>(srv, &asset.tex_path);

        if let Some(owned) = owned_opt
            && let Some(mut mat) = mats.get_mut(&owned.0)
        {
            mat.color = Vec4::from_array(sp.color);
            mat.params = sp.params.map(Vec4::from_array);
            mat.frag_shader = frag_shader;
            mat.tex = tex;
            continue;
        }

        if node_opt.is_some() {
            // Static -> Owned COW fork on first mutation.
            let forked = mats.add(AbstractUiMaterial {
                color: Vec4::from_array(sp.color),
                params: sp.params.map(Vec4::from_array),
                tex,
                frag_shader,
            });
            commands
                .entity(e)
                .insert((MaterialNode(forked.clone()), OwnedUiMaterialHandle(forked)));
            continue;
        }

        let key = UiMaterialKeyPod::from_components(&sp, frag_shader.as_ref(), tex.as_ref());
        let handle = cache.cache.get_or_insert_by_ref(
            &key,
            &mut mats,
            || key,
            || AbstractUiMaterial {
                color: Vec4::from_array(sp.color),
                params: sp.params.map(Vec4::from_array),
                tex,
                frag_shader,
            },
        );
        commands.entity(e).insert(MaterialNode(handle));
    }
}
