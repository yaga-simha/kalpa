//! Lightweight, UI-free, `kratu`-free per-domain metadata table for all `kalpa_sync` POD types.
#![forbid(unsafe_code)]

#[allow(unused_imports)]
use core::mem::{align_of, offset_of, size_of};

/// Category of ECS item described by [`SyncTypeMeta`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SyncItemKind {
    /// Entity component.
    Component,
    /// Plain POD value struct (not an ECS component).
    Struct,
    /// Singleton world resource.
    Resource,
    /// Non-POD opaque host resource borrowed via Slot 4 `res_ptr`.
    OpaqueResource,
    /// Buffered ECS message (`Messages<M>`).
    Message,
    /// Payload struct carried by forwarded ECS events.
    EventPayload,
}

/// Scalar, vector, fixed-string, or fixed-array field type descriptor.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SyncFieldType {
    /// Boolean (`bool`, `1 B`).
    Bool,
    /// Unsigned 8-bit integer (`u8`).
    U8,
    /// Signed 8-bit integer (`i8`).
    I8,
    /// Unsigned 16-bit integer (`u16`).
    U16,
    /// Signed 16-bit integer (`i16`).
    I16,
    /// Unsigned 32-bit integer (`u32`).
    U32,
    /// Signed 32-bit integer (`i32`).
    I32,
    /// Unsigned 64-bit integer (`u64`).
    U64,
    /// 32-bit IEEE-754 float (`f32`).
    F32,
    /// 64-bit IEEE-754 float (`f64`).
    F64,
    /// 2-element `f32` vector (`[f32; 2]`).
    Vec2,
    /// 3-element `f32` vector (`[f32; 3]`).
    Vec3,
    /// 4-element `f32` vector (`[f32; 4]`).
    Vec4,
    /// Bevy `Entity` (`8 B`, align `8`).
    Entity,
    /// Fixed-capacity UTF-8 `kalpa_abi::InlineStr<N>`.
    InlineStr(usize),
    /// Fixed-length `[u32; N]` array.
    U32Array(usize),
    /// Fixed-length `[[f32; 4]; N]` array.
    Vec4Array(usize),
    /// Fixed-length `[InlineStr<str_cap>; count]` array.
    InlineStrArray {
        /// Byte capacity `N` of each `InlineStr<N>` element.
        str_cap: usize,
        /// Number of array elements.
        count: usize,
    },
    /// Nested POD host struct referenced by canonical name.
    Struct(&'static str),
}

/// Metadata describing one field of a `kalpa_sync` `#[repr(C)]` struct.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SyncFieldMeta {
    /// Rust field identifier.
    pub name: &'static str,
    /// Field value type tag.
    pub ty: SyncFieldType,
    /// Byte offset from start of enclosing struct (`core::mem::offset_of!`).
    pub offset: u32,
    /// Byte size of the field.
    pub size: u32,
    /// Byte alignment of the field.
    pub align: u32,
}

/// Metadata describing one `kalpa_sync` POD component, resource, message, or event payload.
#[derive(Clone, Debug)]
pub struct SyncTypeMeta {
    /// Unqualified Rust/Kratu type name (e.g. `"SurfaceParams"`).
    pub name: &'static str,
    /// ECS item category.
    pub kind: SyncItemKind,
    /// Exact `size_of::<T>()` in bytes.
    pub size: u32,
    /// Exact `align_of::<T>()` in bytes.
    pub align: u32,
    /// Ordered field descriptors (excluding `_pad` bytes, or explicit padding omitted).
    pub fields: Vec<SyncFieldMeta>,
    /// Exact `T::default()` little-endian byte image (`default_bytes.len() == size`).
    pub default_bytes: Vec<u8>,
    /// Canonical Rust import path (e.g. `"kalpa_sync::SurfaceParams"`).
    pub rust_import_path: &'static str,
    /// Canonical Bevy plugin path (`"kalpa_sync::KalpaSyncPlugin"`).
    pub rust_plugin_path: &'static str,
    /// Cargo feature on `kalpa_sync` / `kalpa` that enables this type.
    pub required_feature: &'static str,
    /// True if read-only from Kratu scripts.
    pub readonly: bool,
    /// True if stored as `@sparse`.
    pub is_sparse: bool,
    /// Optional Bevy world registration callback (`register_component::<T>` / `init_resource::<T>`).
    pub register_in_world: Option<fn(&mut bevy_ecs::world::World) -> bevy_ecs::component::ComponentId>,
}

/// Parameter descriptor for a direct-linked `kalpa_sync` C-ABI leaf function.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SyncLeafParamMeta {
    /// Canonical Kratu parameter type name.
    pub type_name: &'static str,
    /// Parameter passing mode (`0 = Value`, `1 = Ref`, `2 = RefMut`).
    pub mode: u8,
}

/// Direct-linked pure leaf function metadata exposed by `kalpa_sync`.
#[derive(Copy, Clone)]
pub struct SyncLeafFnMeta {
    /// Canonical Kratu function path (e.g. `"ui::px"`, `"ui_pool::alloc_text"`).
    pub path: &'static str,
    /// Exported linker / Cranelift JIT symbol name.
    pub symbol: &'static str,
    /// Accessor returning the raw `extern "C"` function pointer.
    pub ptr: fn() -> *const u8,
    /// Parameter list in declaration order.
    pub params: &'static [SyncLeafParamMeta],
    /// Canonical Kratu return type name.
    pub ret_type_name: &'static str,
    /// Safe Rust helper path used by `kratu::transpile_rust`.
    pub rust_import_path: &'static str,
    /// Cargo feature on `kalpa` required to enable this leaf function.
    pub required_feature: &'static str,
}

/// Returns direct-linked pure leaf functions enabled by `kalpa_sync` Cargo features.
pub fn sync_leaf_fns() -> Vec<SyncLeafFnMeta> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(feature = "bevy_ui")]
    crate::schema_ui::push_ui_leaf_fns(&mut out);
    #[cfg(feature = "bevy_feathers")]
    crate::schema_ui::push_feathers_leaf_fns(&mut out);
    out
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_u8(buf: &mut [u8], off: usize, v: u8) {
    if let Some(slot) = buf.get_mut(off) {
        *slot = v;
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_i8(buf: &mut [u8], off: usize, v: i8) {
    put_u8(buf, off, v as u8);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_u16(buf: &mut [u8], off: usize, v: u16) {
    if let Some(dst) = buf.get_mut(off..off + 2) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    if let Some(dst) = buf.get_mut(off..off + 4) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_i32(buf: &mut [u8], off: usize, v: i32) {
    put_u32(buf, off, v as u32);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_f32(buf: &mut [u8], off: usize, v: f32) {
    if let Some(dst) = buf.get_mut(off..off + 4) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_f32_slice(buf: &mut [u8], off: usize, vals: &[f32]) {
    for (idx, &v) in vals.iter().enumerate() {
        put_f32(buf, off + idx * 4, v);
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_u32_slice(buf: &mut [u8], off: usize, vals: &[u32]) {
    for (idx, &v) in vals.iter().enumerate() {
        put_u32(buf, off + idx * 4, v);
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn put_inline_str<const N: usize>(buf: &mut [u8], off: usize, s: &kalpa_abi::InlineStr<N>) {
    put_u32(buf, off, s.len);
    if let Some(dst) = buf.get_mut(off + 4..off + 4 + N) {
        dst.copy_from_slice(&s.bytes);
    }
}

#[allow(unused_macros)]
macro_rules! field_meta {
    ($ty:ty, $field:ident : $fty:expr, $f_rust:ty) => {
        SyncFieldMeta {
            name: stringify!($field),
            ty: $fty,
            offset: offset_of!($ty, $field) as u32,
            size: size_of::<$f_rust>() as u32,
            align: align_of::<$f_rust>() as u32,
        }
    };
}

/// Returns [`SyncTypeMeta`] entries for all `kalpa_sync` types enabled by the current Cargo features.
pub fn sync_type_schemas() -> Vec<SyncTypeMeta> {
    #[allow(unused_mut)]
    let mut out = Vec::new();

    #[cfg(feature = "bevy_pbr")]
    {
        use crate::{MeshSource, ShaderUniforms, SurfaceAssets, SurfaceParams};

        let sp = SurfaceParams::default();
        let mut sp_bytes = vec![0u8; size_of::<SurfaceParams>()];
        put_f32_slice(
            &mut sp_bytes,
            offset_of!(SurfaceParams, base_color),
            &sp.base_color,
        );
        put_f32_slice(
            &mut sp_bytes,
            offset_of!(SurfaceParams, emissive),
            &sp.emissive,
        );
        put_f32(
            &mut sp_bytes,
            offset_of!(SurfaceParams, metallic),
            sp.metallic,
        );
        put_f32(
            &mut sp_bytes,
            offset_of!(SurfaceParams, roughness),
            sp.roughness,
        );
        put_u8(&mut sp_bytes, offset_of!(SurfaceParams, unlit), sp.unlit);
        put_u8(
            &mut sp_bytes,
            offset_of!(SurfaceParams, alpha_mode),
            sp.alpha_mode,
        );
        put_u8(
            &mut sp_bytes,
            offset_of!(SurfaceParams, cull_mode),
            sp.cull_mode,
        );
        put_u32(
            &mut sp_bytes,
            offset_of!(SurfaceParams, shader_defs),
            sp.shader_defs,
        );
        put_f32_slice(
            &mut sp_bytes,
            offset_of!(SurfaceParams, uv_scale),
            &sp.uv_scale,
        );
        put_f32_slice(
            &mut sp_bytes,
            offset_of!(SurfaceParams, uv_offset),
            &sp.uv_offset,
        );

        out.push(SyncTypeMeta {
            name: "SurfaceParams",
            kind: SyncItemKind::Component,
            size: size_of::<SurfaceParams>() as u32,
            align: align_of::<SurfaceParams>() as u32,
            fields: vec![
                field_meta!(SurfaceParams, base_color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(SurfaceParams, emissive: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(SurfaceParams, metallic: SyncFieldType::F32, f32),
                field_meta!(SurfaceParams, roughness: SyncFieldType::F32, f32),
                field_meta!(SurfaceParams, unlit: SyncFieldType::U8, u8),
                field_meta!(SurfaceParams, alpha_mode: SyncFieldType::U8, u8),
                field_meta!(SurfaceParams, cull_mode: SyncFieldType::U8, u8),
                field_meta!(SurfaceParams, shader_defs: SyncFieldType::U32, u32),
                field_meta!(SurfaceParams, uv_scale: SyncFieldType::Vec2, [f32; 2]),
                field_meta!(SurfaceParams, uv_offset: SyncFieldType::Vec2, [f32; 2]),
            ],
            default_bytes: sp_bytes,
            rust_import_path: "kalpa_sync::SurfaceParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_pbr",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "ShaderUniforms",
            kind: SyncItemKind::Component,
            size: size_of::<ShaderUniforms>() as u32,
            align: align_of::<ShaderUniforms>() as u32,
            fields: vec![field_meta!(
                ShaderUniforms,
                params: SyncFieldType::Vec4Array(8),
                [[f32; 4]; 8]
            )],
            default_bytes: vec![0u8; size_of::<ShaderUniforms>()],
            rust_import_path: "kalpa_sync::ShaderUniforms",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_pbr",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "SurfaceAssets",
            kind: SyncItemKind::Component,
            size: size_of::<SurfaceAssets>() as u32,
            align: align_of::<SurfaceAssets>() as u32,
            fields: vec![
                field_meta!(
                    SurfaceAssets,
                    vert_shader: SyncFieldType::InlineStr(128),
                    kalpa_abi::InlineStr<128>
                ),
                field_meta!(
                    SurfaceAssets,
                    frag_shader: SyncFieldType::InlineStr(128),
                    kalpa_abi::InlineStr<128>
                ),
                field_meta!(
                    SurfaceAssets,
                    tex_paths: SyncFieldType::InlineStrArray { str_cap: 128, count: 4 },
                    [kalpa_abi::InlineStr<128>; 4]
                ),
            ],
            default_bytes: vec![0u8; size_of::<SurfaceAssets>()],
            rust_import_path: "kalpa_sync::SurfaceAssets",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_pbr",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "MeshSource",
            kind: SyncItemKind::Component,
            size: size_of::<MeshSource>() as u32,
            align: align_of::<MeshSource>() as u32,
            fields: vec![
                field_meta!(MeshSource, kind: SyncFieldType::U8, u8),
                field_meta!(MeshSource, dims: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(
                    MeshSource,
                    path: SyncFieldType::InlineStr(128),
                    kalpa_abi::InlineStr<128>
                ),
            ],
            default_bytes: vec![0u8; size_of::<MeshSource>()],
            rust_import_path: "kalpa_sync::MeshSource",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_pbr",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_light")]
    {
        use crate::{AmbientParams, KalpaNotShadowCaster, LightParams};

        let lp = LightParams::default();
        let mut lp_bytes = vec![0u8; size_of::<LightParams>()];
        put_f32_slice(&mut lp_bytes, offset_of!(LightParams, color), &lp.color);
        put_f32(
            &mut lp_bytes,
            offset_of!(LightParams, intensity),
            lp.intensity,
        );
        put_f32(&mut lp_bytes, offset_of!(LightParams, range), lp.range);
        put_u8(
            &mut lp_bytes,
            offset_of!(LightParams, shadows_enabled),
            lp.shadows_enabled,
        );
        put_u8(&mut lp_bytes, offset_of!(LightParams, kind), lp.kind);
        put_f32(
            &mut lp_bytes,
            offset_of!(LightParams, inner_angle),
            lp.inner_angle,
        );
        put_f32(
            &mut lp_bytes,
            offset_of!(LightParams, outer_angle),
            lp.outer_angle,
        );

        out.push(SyncTypeMeta {
            name: "LightParams",
            kind: SyncItemKind::Component,
            size: size_of::<LightParams>() as u32,
            align: align_of::<LightParams>() as u32,
            fields: vec![
                field_meta!(LightParams, color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(LightParams, intensity: SyncFieldType::F32, f32),
                field_meta!(LightParams, range: SyncFieldType::F32, f32),
                field_meta!(LightParams, shadows_enabled: SyncFieldType::U8, u8),
                field_meta!(LightParams, kind: SyncFieldType::U8, u8),
                field_meta!(LightParams, inner_angle: SyncFieldType::F32, f32),
                field_meta!(LightParams, outer_angle: SyncFieldType::F32, f32),
            ],
            default_bytes: lp_bytes,
            rust_import_path: "kalpa_sync::LightParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_light",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "KalpaNotShadowCaster",
            kind: SyncItemKind::Component,
            size: size_of::<KalpaNotShadowCaster>() as u32,
            align: align_of::<KalpaNotShadowCaster>() as u32,
            fields: Vec::new(),
            default_bytes: Vec::new(),
            rust_import_path: "kalpa_sync::KalpaNotShadowCaster",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_light",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        let amb = AmbientParams::default();
        let mut amb_bytes = vec![0u8; size_of::<AmbientParams>()];
        put_f32_slice(&mut amb_bytes, offset_of!(AmbientParams, color), &amb.color);
        put_f32(
            &mut amb_bytes,
            offset_of!(AmbientParams, brightness),
            amb.brightness,
        );

        out.push(SyncTypeMeta {
            name: "AmbientParams",
            kind: SyncItemKind::Resource,
            size: size_of::<AmbientParams>() as u32,
            align: align_of::<AmbientParams>() as u32,
            fields: vec![
                field_meta!(AmbientParams, color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(AmbientParams, brightness: SyncFieldType::F32, f32),
            ],
            default_bytes: amb_bytes,
            rust_import_path: "kalpa_sync::AmbientParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_light",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_camera")]
    {
        use crate::{CameraParams, KalpaHidden};

        let cp = CameraParams::default();
        let mut cp_bytes = vec![0u8; size_of::<CameraParams>()];
        put_f32_slice(
            &mut cp_bytes,
            offset_of!(CameraParams, clear_color),
            &cp.clear_color,
        );
        put_f32(&mut cp_bytes, offset_of!(CameraParams, fov_deg), cp.fov_deg);
        put_f32(&mut cp_bytes, offset_of!(CameraParams, near), cp.near);
        put_f32(&mut cp_bytes, offset_of!(CameraParams, far), cp.far);
        put_u8(&mut cp_bytes, offset_of!(CameraParams, active), cp.active);
        put_u8(
            &mut cp_bytes,
            offset_of!(CameraParams, projection_mode),
            cp.projection_mode,
        );
        put_u8(&mut cp_bytes, offset_of!(CameraParams, hdr), cp.hdr);
        put_i8(&mut cp_bytes, offset_of!(CameraParams, order), cp.order);
        put_f32(
            &mut cp_bytes,
            offset_of!(CameraParams, ortho_scale),
            cp.ortho_scale,
        );

        out.push(SyncTypeMeta {
            name: "CameraParams",
            kind: SyncItemKind::Component,
            size: size_of::<CameraParams>() as u32,
            align: align_of::<CameraParams>() as u32,
            fields: vec![
                field_meta!(CameraParams, clear_color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(CameraParams, fov_deg: SyncFieldType::F32, f32),
                field_meta!(CameraParams, near: SyncFieldType::F32, f32),
                field_meta!(CameraParams, far: SyncFieldType::F32, f32),
                field_meta!(CameraParams, active: SyncFieldType::U8, u8),
                field_meta!(CameraParams, projection_mode: SyncFieldType::U8, u8),
                field_meta!(CameraParams, hdr: SyncFieldType::U8, u8),
                field_meta!(CameraParams, order: SyncFieldType::I8, i8),
                field_meta!(CameraParams, ortho_scale: SyncFieldType::F32, f32),
            ],
            default_bytes: cp_bytes,
            rust_import_path: "kalpa_sync::CameraParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_camera",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "KalpaHidden",
            kind: SyncItemKind::Component,
            size: size_of::<KalpaHidden>() as u32,
            align: align_of::<KalpaHidden>() as u32,
            fields: Vec::new(),
            default_bytes: Vec::new(),
            rust_import_path: "kalpa_sync::KalpaHidden",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_camera",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_post_process")]
    {
        use crate::PostProcessParams;

        let pp = PostProcessParams::default();
        let mut pp_bytes = vec![0u8; size_of::<PostProcessParams>()];
        put_f32(
            &mut pp_bytes,
            offset_of!(PostProcessParams, bloom_intensity),
            pp.bloom_intensity,
        );
        put_f32(
            &mut pp_bytes,
            offset_of!(PostProcessParams, bloom_threshold),
            pp.bloom_threshold,
        );
        put_f32_slice(
            &mut pp_bytes,
            offset_of!(PostProcessParams, fog_color),
            &pp.fog_color,
        );
        put_f32(
            &mut pp_bytes,
            offset_of!(PostProcessParams, fog_start),
            pp.fog_start,
        );
        put_f32(
            &mut pp_bytes,
            offset_of!(PostProcessParams, fog_end),
            pp.fog_end,
        );
        put_f32(
            &mut pp_bytes,
            offset_of!(PostProcessParams, fog_density),
            pp.fog_density,
        );
        put_u8(
            &mut pp_bytes,
            offset_of!(PostProcessParams, tonemapping),
            pp.tonemapping,
        );
        put_u8(
            &mut pp_bytes,
            offset_of!(PostProcessParams, bloom_enabled),
            pp.bloom_enabled,
        );
        put_u8(
            &mut pp_bytes,
            offset_of!(PostProcessParams, fog_mode),
            pp.fog_mode,
        );
        put_u8(
            &mut pp_bytes,
            offset_of!(PostProcessParams, sky_mode),
            pp.sky_mode,
        );

        out.push(SyncTypeMeta {
            name: "PostProcessParams",
            kind: SyncItemKind::Component,
            size: size_of::<PostProcessParams>() as u32,
            align: align_of::<PostProcessParams>() as u32,
            fields: vec![
                field_meta!(PostProcessParams, bloom_intensity: SyncFieldType::F32, f32),
                field_meta!(PostProcessParams, bloom_threshold: SyncFieldType::F32, f32),
                field_meta!(PostProcessParams, fog_color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(PostProcessParams, fog_start: SyncFieldType::F32, f32),
                field_meta!(PostProcessParams, fog_end: SyncFieldType::F32, f32),
                field_meta!(PostProcessParams, fog_density: SyncFieldType::F32, f32),
                field_meta!(PostProcessParams, tonemapping: SyncFieldType::U8, u8),
                field_meta!(PostProcessParams, bloom_enabled: SyncFieldType::U8, u8),
                field_meta!(PostProcessParams, fog_mode: SyncFieldType::U8, u8),
                field_meta!(PostProcessParams, sky_mode: SyncFieldType::U8, u8),
            ],
            default_bytes: pp_bytes,
            rust_import_path: "kalpa_sync::PostProcessParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_post_process",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_gltf")]
    {
        use crate::SceneSource;

        out.push(SyncTypeMeta {
            name: "SceneSource",
            kind: SyncItemKind::Component,
            size: size_of::<SceneSource>() as u32,
            align: align_of::<SceneSource>() as u32,
            fields: vec![
                field_meta!(SceneSource, scene_index: SyncFieldType::U32, u32),
                field_meta!(
                    SceneSource,
                    path: SyncFieldType::InlineStr(128),
                    kalpa_abi::InlineStr<128>
                ),
            ],
            default_bytes: vec![0u8; size_of::<SceneSource>()],
            rust_import_path: "kalpa_sync::SceneSource",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_gltf",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_animation")]
    {
        use crate::AnimPlayback;

        let ap = AnimPlayback::default();
        let mut ap_bytes = vec![0u8; size_of::<AnimPlayback>()];
        put_u32(
            &mut ap_bytes,
            offset_of!(AnimPlayback, clip_index),
            ap.clip_index,
        );
        put_f32(&mut ap_bytes, offset_of!(AnimPlayback, speed), ap.speed);
        put_f32(
            &mut ap_bytes,
            offset_of!(AnimPlayback, transition_secs),
            ap.transition_secs,
        );
        put_u8(&mut ap_bytes, offset_of!(AnimPlayback, playing), ap.playing);
        put_u8(&mut ap_bytes, offset_of!(AnimPlayback, repeat), ap.repeat);

        out.push(SyncTypeMeta {
            name: "AnimPlayback",
            kind: SyncItemKind::Component,
            size: size_of::<AnimPlayback>() as u32,
            align: align_of::<AnimPlayback>() as u32,
            fields: vec![
                field_meta!(AnimPlayback, clip_index: SyncFieldType::U32, u32),
                field_meta!(AnimPlayback, speed: SyncFieldType::F32, f32),
                field_meta!(AnimPlayback, transition_secs: SyncFieldType::F32, f32),
                field_meta!(AnimPlayback, playing: SyncFieldType::U8, u8),
                field_meta!(AnimPlayback, repeat: SyncFieldType::U8, u8),
            ],
            default_bytes: ap_bytes,
            rust_import_path: "kalpa_sync::AnimPlayback",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_animation",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_sprite")]
    {
        use crate::{SpriteAssets, SpriteParams};

        let sp = SpriteParams::default();
        let mut sp_bytes = vec![0u8; size_of::<SpriteParams>()];
        put_f32_slice(&mut sp_bytes, offset_of!(SpriteParams, color), &sp.color);
        put_f32_slice(
            &mut sp_bytes,
            offset_of!(SpriteParams, custom_size),
            &sp.custom_size,
        );
        put_f32_slice(&mut sp_bytes, offset_of!(SpriteParams, rect), &sp.rect);
        put_u32(
            &mut sp_bytes,
            offset_of!(SpriteParams, atlas_index),
            sp.atlas_index,
        );
        put_u8(&mut sp_bytes, offset_of!(SpriteParams, flip_x), sp.flip_x);
        put_u8(&mut sp_bytes, offset_of!(SpriteParams, flip_y), sp.flip_y);
        put_u8(
            &mut sp_bytes,
            offset_of!(SpriteParams, alpha_mode),
            sp.alpha_mode,
        );

        out.push(SyncTypeMeta {
            name: "SpriteParams",
            kind: SyncItemKind::Component,
            size: size_of::<SpriteParams>() as u32,
            align: align_of::<SpriteParams>() as u32,
            fields: vec![
                field_meta!(SpriteParams, color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(SpriteParams, custom_size: SyncFieldType::Vec2, [f32; 2]),
                field_meta!(SpriteParams, rect: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(SpriteParams, atlas_index: SyncFieldType::U32, u32),
                field_meta!(SpriteParams, flip_x: SyncFieldType::U8, u8),
                field_meta!(SpriteParams, flip_y: SyncFieldType::U8, u8),
                field_meta!(SpriteParams, alpha_mode: SyncFieldType::U8, u8),
            ],
            default_bytes: sp_bytes,
            rust_import_path: "kalpa_sync::SpriteParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_sprite",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "SpriteAssets",
            kind: SyncItemKind::Component,
            size: size_of::<SpriteAssets>() as u32,
            align: align_of::<SpriteAssets>() as u32,
            fields: vec![
                field_meta!(
                    SpriteAssets,
                    path: SyncFieldType::InlineStr(128),
                    kalpa_abi::InlineStr<128>
                ),
                field_meta!(SpriteAssets, atlas_cols: SyncFieldType::U16, u16),
                field_meta!(SpriteAssets, atlas_rows: SyncFieldType::U16, u16),
                field_meta!(SpriteAssets, tile_size: SyncFieldType::U32Array(2), [u32; 2]),
            ],
            default_bytes: vec![0u8; size_of::<SpriteAssets>()],
            rust_import_path: "kalpa_sync::SpriteAssets",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_sprite",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_text")]
    {
        use crate::{FontAsset, WorldText};

        let wt = WorldText::default();
        let mut wt_bytes = vec![0u8; size_of::<WorldText>()];
        put_inline_str(&mut wt_bytes, offset_of!(WorldText, text), &wt.text);
        put_f32_slice(&mut wt_bytes, offset_of!(WorldText, color), &wt.color);
        put_f32(
            &mut wt_bytes,
            offset_of!(WorldText, font_size),
            wt.font_size,
        );
        put_u8(
            &mut wt_bytes,
            offset_of!(WorldText, billboard),
            wt.billboard,
        );

        out.push(SyncTypeMeta {
            name: "WorldText",
            kind: SyncItemKind::Component,
            size: size_of::<WorldText>() as u32,
            align: align_of::<WorldText>() as u32,
            fields: vec![
                field_meta!(
                    WorldText,
                    text: SyncFieldType::InlineStr(60),
                    kalpa_abi::InlineStr<60>
                ),
                field_meta!(WorldText, color: SyncFieldType::Vec4, [f32; 4]),
                field_meta!(WorldText, font_size: SyncFieldType::F32, f32),
                field_meta!(WorldText, billboard: SyncFieldType::U8, u8),
            ],
            default_bytes: wt_bytes,
            rust_import_path: "kalpa_sync::WorldText",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_text",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "FontAsset",
            kind: SyncItemKind::Component,
            size: size_of::<FontAsset>() as u32,
            align: align_of::<FontAsset>() as u32,
            fields: vec![field_meta!(
                FontAsset,
                path: SyncFieldType::InlineStr(128),
                kalpa_abi::InlineStr<128>
            )],
            default_bytes: vec![0u8; size_of::<FontAsset>()],
            rust_import_path: "kalpa_sync::FontAsset",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_text",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_audio")]
    {
        use crate::{AudioAsset, AudioEmitter, PlaySound};

        let ae = AudioEmitter::default();
        let mut ae_bytes = vec![0u8; size_of::<AudioEmitter>()];
        put_f32(&mut ae_bytes, offset_of!(AudioEmitter, volume), ae.volume);
        put_f32(&mut ae_bytes, offset_of!(AudioEmitter, speed), ae.speed);
        put_u8(&mut ae_bytes, offset_of!(AudioEmitter, playing), ae.playing);
        put_u8(&mut ae_bytes, offset_of!(AudioEmitter, looping), ae.looping);
        put_u8(&mut ae_bytes, offset_of!(AudioEmitter, spatial), ae.spatial);
        put_u8(&mut ae_bytes, offset_of!(AudioEmitter, muted), ae.muted);

        out.push(SyncTypeMeta {
            name: "AudioEmitter",
            kind: SyncItemKind::Component,
            size: size_of::<AudioEmitter>() as u32,
            align: align_of::<AudioEmitter>() as u32,
            fields: vec![
                field_meta!(AudioEmitter, volume: SyncFieldType::F32, f32),
                field_meta!(AudioEmitter, speed: SyncFieldType::F32, f32),
                field_meta!(AudioEmitter, playing: SyncFieldType::U8, u8),
                field_meta!(AudioEmitter, looping: SyncFieldType::U8, u8),
                field_meta!(AudioEmitter, spatial: SyncFieldType::U8, u8),
                field_meta!(AudioEmitter, muted: SyncFieldType::U8, u8),
            ],
            default_bytes: ae_bytes,
            rust_import_path: "kalpa_sync::AudioEmitter",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_audio",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "AudioAsset",
            kind: SyncItemKind::Component,
            size: size_of::<AudioAsset>() as u32,
            align: align_of::<AudioAsset>() as u32,
            fields: vec![field_meta!(
                AudioAsset,
                path: SyncFieldType::InlineStr(128),
                kalpa_abi::InlineStr<128>
            )],
            default_bytes: vec![0u8; size_of::<AudioAsset>()],
            rust_import_path: "kalpa_sync::AudioAsset",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_audio",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        let ps = PlaySound::default();
        let mut ps_bytes = vec![0u8; size_of::<PlaySound>()];
        put_inline_str(&mut ps_bytes, offset_of!(PlaySound, path), &ps.path);
        put_f32(&mut ps_bytes, offset_of!(PlaySound, volume), ps.volume);
        put_f32(&mut ps_bytes, offset_of!(PlaySound, speed), ps.speed);
        put_u8(&mut ps_bytes, offset_of!(PlaySound, spatial), ps.spatial);

        out.push(SyncTypeMeta {
            name: "PlaySound",
            kind: SyncItemKind::Message,
            size: size_of::<PlaySound>() as u32,
            align: align_of::<PlaySound>() as u32,
            fields: vec![
                field_meta!(
                    PlaySound,
                    path: SyncFieldType::InlineStr(128),
                    kalpa_abi::InlineStr<128>
                ),
                field_meta!(PlaySound, volume: SyncFieldType::F32, f32),
                field_meta!(PlaySound, speed: SyncFieldType::F32, f32),
                field_meta!(PlaySound, spatial: SyncFieldType::U8, u8),
            ],
            default_bytes: ps_bytes,
            rust_import_path: "kalpa_sync::PlaySound",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_audio",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_picking")]
    {
        use crate::{KalpaPickable, PointerEventPayload};

        out.push(SyncTypeMeta {
            name: "KalpaPickable",
            kind: SyncItemKind::Component,
            size: size_of::<KalpaPickable>() as u32,
            align: align_of::<KalpaPickable>() as u32,
            fields: Vec::new(),
            default_bytes: Vec::new(),
            rust_import_path: "kalpa_sync::KalpaPickable",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_picking",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        out.push(SyncTypeMeta {
            name: "PointerEventPayload",
            kind: SyncItemKind::EventPayload,
            size: size_of::<PointerEventPayload>() as u32,
            align: align_of::<PointerEventPayload>() as u32,
            fields: vec![
                field_meta!(PointerEventPayload, position: SyncFieldType::Vec2, [f32; 2]),
                field_meta!(PointerEventPayload, world_pos: SyncFieldType::Vec3, [f32; 3]),
                field_meta!(PointerEventPayload, button: SyncFieldType::U8, u8),
                field_meta!(PointerEventPayload, count: SyncFieldType::U8, u8),
            ],
            default_bytes: vec![0u8; size_of::<PointerEventPayload>()],
            rust_import_path: "kalpa_sync::PointerEventPayload",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_picking",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_camera_controller")]
    {
        use crate::{FlyCamParams, PanOrbitParams};

        let fc = FlyCamParams::default();
        let mut fc_bytes = vec![0u8; size_of::<FlyCamParams>()];
        put_f32(
            &mut fc_bytes,
            offset_of!(FlyCamParams, sensitivity),
            fc.sensitivity,
        );
        put_f32(
            &mut fc_bytes,
            offset_of!(FlyCamParams, walk_speed),
            fc.walk_speed,
        );
        put_f32(
            &mut fc_bytes,
            offset_of!(FlyCamParams, run_speed),
            fc.run_speed,
        );
        put_f32(
            &mut fc_bytes,
            offset_of!(FlyCamParams, scroll_factor),
            fc.scroll_factor,
        );
        put_f32(
            &mut fc_bytes,
            offset_of!(FlyCamParams, friction),
            fc.friction,
        );
        put_u8(&mut fc_bytes, offset_of!(FlyCamParams, enabled), fc.enabled);

        out.push(SyncTypeMeta {
            name: "FlyCamParams",
            kind: SyncItemKind::Component,
            size: size_of::<FlyCamParams>() as u32,
            align: align_of::<FlyCamParams>() as u32,
            fields: vec![
                field_meta!(FlyCamParams, sensitivity: SyncFieldType::F32, f32),
                field_meta!(FlyCamParams, walk_speed: SyncFieldType::F32, f32),
                field_meta!(FlyCamParams, run_speed: SyncFieldType::F32, f32),
                field_meta!(FlyCamParams, scroll_factor: SyncFieldType::F32, f32),
                field_meta!(FlyCamParams, friction: SyncFieldType::F32, f32),
                field_meta!(FlyCamParams, enabled: SyncFieldType::U8, u8),
            ],
            default_bytes: fc_bytes,
            rust_import_path: "kalpa_sync::FlyCamParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_camera_controller",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });

        let po = PanOrbitParams::default();
        let mut po_bytes = vec![0u8; size_of::<PanOrbitParams>()];
        put_f32_slice(
            &mut po_bytes,
            offset_of!(PanOrbitParams, orbit_sensitivity),
            &po.orbit_sensitivity,
        );
        put_f32(
            &mut po_bytes,
            offset_of!(PanOrbitParams, zoom_sensitivity),
            po.zoom_sensitivity,
        );
        put_f32(
            &mut po_bytes,
            offset_of!(PanOrbitParams, min_zoom),
            po.min_zoom,
        );
        put_f32(
            &mut po_bytes,
            offset_of!(PanOrbitParams, max_zoom),
            po.max_zoom,
        );
        put_f32(
            &mut po_bytes,
            offset_of!(PanOrbitParams, smoothing_ms),
            po.smoothing_ms,
        );
        put_u8(
            &mut po_bytes,
            offset_of!(PanOrbitParams, enabled),
            po.enabled,
        );
        put_u8(
            &mut po_bytes,
            offset_of!(PanOrbitParams, allow_pan),
            po.allow_pan,
        );
        put_u8(
            &mut po_bytes,
            offset_of!(PanOrbitParams, allow_orbit),
            po.allow_orbit,
        );
        put_u8(
            &mut po_bytes,
            offset_of!(PanOrbitParams, allow_zoom),
            po.allow_zoom,
        );

        out.push(SyncTypeMeta {
            name: "PanOrbitParams",
            kind: SyncItemKind::Component,
            size: size_of::<PanOrbitParams>() as u32,
            align: align_of::<PanOrbitParams>() as u32,
            fields: vec![
                field_meta!(PanOrbitParams, orbit_sensitivity: SyncFieldType::Vec2, [f32; 2]),
                field_meta!(PanOrbitParams, zoom_sensitivity: SyncFieldType::F32, f32),
                field_meta!(PanOrbitParams, min_zoom: SyncFieldType::F32, f32),
                field_meta!(PanOrbitParams, max_zoom: SyncFieldType::F32, f32),
                field_meta!(PanOrbitParams, smoothing_ms: SyncFieldType::F32, f32),
                field_meta!(PanOrbitParams, enabled: SyncFieldType::U8, u8),
                field_meta!(PanOrbitParams, allow_pan: SyncFieldType::U8, u8),
                field_meta!(PanOrbitParams, allow_orbit: SyncFieldType::U8, u8),
                field_meta!(PanOrbitParams, allow_zoom: SyncFieldType::U8, u8),
            ],
            default_bytes: po_bytes,
            rust_import_path: "kalpa_sync::PanOrbitParams",
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: "bevy_camera_controller",
            readonly: false,
            is_sparse: false,
            register_in_world: None,
        });
    }

    #[cfg(feature = "bevy_ui")]
    crate::schema_ui::push_ui_schemas(&mut out);

    #[cfg(feature = "bevy_feathers")]
    crate::schema_ui::push_feathers_schemas(&mut out);

    out
}

/// Returns `(type_name, required_feature)` pairs for all `kalpa_sync` types whose Cargo feature is
/// currently disabled, enabling helpful feature-gate diagnostics in Kratu / LSP.
pub fn disabled_sync_feature_catalog() -> Vec<(&'static str, &'static str)> {
    #[allow(unused_mut)]
    let mut disabled = Vec::new();

    #[cfg(not(feature = "bevy_pbr"))]
    disabled.extend_from_slice(&[
        ("SurfaceParams", "bevy_pbr"),
        ("ShaderUniforms", "bevy_pbr"),
        ("SurfaceAssets", "bevy_pbr"),
        ("MeshSource", "bevy_pbr"),
    ]);

    #[cfg(not(feature = "bevy_light"))]
    disabled.extend_from_slice(&[
        ("LightParams", "bevy_light"),
        ("KalpaNotShadowCaster", "bevy_light"),
        ("AmbientParams", "bevy_light"),
    ]);

    #[cfg(not(feature = "bevy_camera"))]
    disabled.extend_from_slice(&[
        ("CameraParams", "bevy_camera"),
        ("KalpaHidden", "bevy_camera"),
    ]);

    #[cfg(not(feature = "bevy_post_process"))]
    disabled.push(("PostProcessParams", "bevy_post_process"));

    #[cfg(not(feature = "bevy_gltf"))]
    disabled.push(("SceneSource", "bevy_gltf"));

    #[cfg(not(feature = "bevy_animation"))]
    disabled.push(("AnimPlayback", "bevy_animation"));

    #[cfg(not(feature = "bevy_sprite"))]
    disabled.extend_from_slice(&[
        ("SpriteParams", "bevy_sprite"),
        ("SpriteAssets", "bevy_sprite"),
    ]);

    #[cfg(not(feature = "bevy_text"))]
    disabled.extend_from_slice(&[("WorldText", "bevy_text"), ("FontAsset", "bevy_text")]);

    #[cfg(not(feature = "bevy_audio"))]
    disabled.extend_from_slice(&[
        ("AudioEmitter", "bevy_audio"),
        ("AudioAsset", "bevy_audio"),
        ("PlaySound", "bevy_audio"),
    ]);

    #[cfg(not(feature = "bevy_picking"))]
    disabled.extend_from_slice(&[
        ("KalpaPickable", "bevy_picking"),
        ("PointerEventPayload", "bevy_picking"),
    ]);

    #[cfg(not(feature = "bevy_camera_controller"))]
    disabled.extend_from_slice(&[
        ("FlyCamParams", "bevy_camera_controller"),
        ("PanOrbitParams", "bevy_camera_controller"),
    ]);

    crate::schema_ui::push_disabled_ui_feathers_catalog(&mut disabled);

    disabled
}
