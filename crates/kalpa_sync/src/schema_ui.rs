//! Schema metadata, default byte images, direct-linked leaf descriptors, and Bevy world
//! registration callbacks for opt-in `bevy_ui` and `bevy_feathers` features.
#![forbid(unsafe_code)]

#[cfg(feature = "bevy_ui")]
use core::mem::{align_of, offset_of, size_of};

#[cfg(feature = "bevy_ui")]
use bevy_ecs::component::ComponentId;
#[cfg(feature = "bevy_ui")]
use bevy_ecs::prelude::*;

#[cfg(feature = "bevy_ui")]
use crate::schema::{
    SyncFieldMeta, SyncFieldType, SyncItemKind, SyncLeafFnMeta, SyncLeafParamMeta, SyncTypeMeta,
    put_f32, put_f32_slice, put_i8, put_i32, put_inline_str, put_u8, put_u16, put_u32,
};

#[cfg(feature = "bevy_ui")]
#[inline]
fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    if let Some(dst) = buf.get_mut(off..off + 8) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

#[cfg(any(feature = "bevy_ui", feature = "bevy_feathers"))]
#[inline]
fn put_f64(buf: &mut [u8], off: usize, v: f64) {
    if let Some(dst) = buf.get_mut(off..off + 8) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

#[cfg(feature = "bevy_ui")]
#[inline]
fn put_uival(buf: &mut [u8], off: usize, v: crate::ui::layout::UiVal) {
    put_u8(buf, off, v.unit);
    put_f32(buf, off + 4, v.value);
}

#[cfg(feature = "bevy_ui")]
#[inline]
fn put_uirect(buf: &mut [u8], off: usize, r: crate::ui::layout::UiRectVal) {
    put_uival(buf, off, r.left);
    put_uival(buf, off + 8, r.right);
    put_uival(buf, off + 16, r.top);
    put_uival(buf, off + 24, r.bottom);
}

#[cfg(feature = "bevy_ui")]
fn reg_comp<T: Component>(w: &mut World) -> ComponentId {
    w.register_component::<T>()
}

#[cfg(feature = "bevy_ui")]
fn reg_res<T: Resource + Default>(w: &mut World) -> ComponentId {
    w.init_resource::<T>()
}

#[cfg(feature = "bevy_ui")]
macro_rules! fmeta {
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

#[cfg(feature = "bevy_ui")]
macro_rules! smeta {
    (
        name: $name:expr,
        ty: $ty:ty,
        kind: $kind:expr,
        feat: $feat:expr,
        import: $import:expr,
        reg: $reg:expr,
        ro: $ro:expr,
        sparse: $sparse:expr,
        def: $def:expr,
        fields: [$($field:expr),* $(,)?]
    ) => {
        SyncTypeMeta {
            name: $name,
            kind: $kind,
            size: size_of::<$ty>() as u32,
            align: align_of::<$ty>() as u32,
            fields: vec![$($field),*],
            default_bytes: $def,
            rust_import_path: $import,
            rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
            required_feature: $feat,
            readonly: $ro,
            is_sparse: $sparse,
            register_in_world: $reg,
        }
    };
}

/// Appends all `bevy_ui` POD struct, component, and resource metadata into `out`.
#[cfg(feature = "bevy_ui")]
pub(crate) fn push_ui_schemas(out: &mut Vec<SyncTypeMeta>) {
    use crate::ui::*;
    use kalpa_abi::InlineStr;

    // 1. Plain POD value structs FIRST in dependency order.
    out.push(smeta! {
        name: "UiVal", ty: UiVal, kind: SyncItemKind::Struct, feat: "bevy_ui",
        import: "kalpa_sync::UiVal", reg: None, ro: false, sparse: false,
        def: vec![0u8; size_of::<UiVal>()],
        fields: [
            fmeta!(UiVal, unit: SyncFieldType::U8, u8),
            fmeta!(UiVal, value: SyncFieldType::F32, f32),
        ]
    });
    out.push(smeta! {
        name: "UiTextHandle", ty: UiTextHandle, kind: SyncItemKind::Struct, feat: "bevy_ui",
        import: "kalpa_sync::UiTextHandle", reg: None, ro: false, sparse: false,
        def: vec![0u8; size_of::<UiTextHandle>()],
        fields: [fmeta!(UiTextHandle, id: SyncFieldType::U32, u32)]
    });
    out.push(smeta! {
        name: "UiSliceHandle", ty: UiSliceHandle, kind: SyncItemKind::Struct, feat: "bevy_ui",
        import: "kalpa_sync::UiSliceHandle", reg: None, ro: false, sparse: false,
        def: vec![0u8; size_of::<UiSliceHandle>()],
        fields: [fmeta!(UiSliceHandle, id: SyncFieldType::U32, u32)]
    });
    out.push(smeta! {
        name: "UiGradientStop", ty: UiGradientStop, kind: SyncItemKind::Struct, feat: "bevy_ui",
        import: "kalpa_sync::UiGradientStop", reg: None, ro: false, sparse: false,
        def: vec![0u8; size_of::<UiGradientStop>()],
        fields: [
            fmeta!(UiGradientStop, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiGradientStop, point: SyncFieldType::F32, f32),
            fmeta!(UiGradientStop, hint: SyncFieldType::F32, f32),
        ]
    });
    out.push(smeta! {
        name: "UiShadowSpec", ty: UiShadowSpec, kind: SyncItemKind::Struct, feat: "bevy_ui",
        import: "kalpa_sync::UiShadowSpec", reg: None, ro: false, sparse: false,
        def: vec![0u8; size_of::<UiShadowSpec>()],
        fields: [
            fmeta!(UiShadowSpec, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiShadowSpec, x_offset: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadowSpec, y_offset: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadowSpec, spread_radius: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadowSpec, blur_radius: SyncFieldType::Struct("UiVal"), UiVal),
        ]
    });
    out.push(smeta! {
        name: "UiRectVal", ty: UiRectVal, kind: SyncItemKind::Struct, feat: "bevy_ui",
        import: "kalpa_sync::UiRectVal", reg: None, ro: false, sparse: false,
        def: vec![0u8; size_of::<UiRectVal>()],
        fields: [
            fmeta!(UiRectVal, left: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiRectVal, right: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiRectVal, top: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiRectVal, bottom: SyncFieldType::Struct("UiVal"), UiVal),
        ]
    });

    // 2. UI Opaque & POD resources.
    out.push(SyncTypeMeta {
        name: "UiPool",
        kind: SyncItemKind::OpaqueResource,
        size: 0,
        align: 1,
        fields: Vec::new(),
        default_bytes: Vec::new(),
        rust_import_path: "kalpa_sync::UiPool",
        rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
        required_feature: "bevy_ui",
        readonly: false,
        is_sparse: false,
        register_in_world: Some(reg_res::<UiPool>),
    });

    let mut focus_bytes = vec![0u8; size_of::<UiFocusState>()];
    let focus_def = UiFocusState::default();
    put_u64(&mut focus_bytes, offset_of!(UiFocusState, focused), focus_def.focused.to_bits());
    out.push(smeta! {
        name: "UiFocusState", ty: UiFocusState, kind: SyncItemKind::Resource, feat: "bevy_ui",
        import: "kalpa_sync::UiFocusState", reg: Some(reg_res::<UiFocusState>), ro: false, sparse: false,
        def: focus_bytes,
        fields: [
            fmeta!(UiFocusState, focused: SyncFieldType::Entity, Entity),
            fmeta!(UiFocusState, visible_ring: SyncFieldType::U8, u8),
        ]
    });

    let mut scale_bytes = vec![0u8; size_of::<UiScaleConfig>()];
    put_f32(&mut scale_bytes, offset_of!(UiScaleConfig, scale), 1.0);
    out.push(smeta! {
        name: "UiScaleConfig", ty: UiScaleConfig, kind: SyncItemKind::Resource, feat: "bevy_ui",
        import: "kalpa_sync::UiScaleConfig", reg: Some(reg_res::<UiScaleConfig>), ro: false, sparse: false,
        def: scale_bytes,
        fields: [fmeta!(UiScaleConfig, scale: SyncFieldType::F32, f32)]
    });

    // 3. UI Layout, Visual, Material & Interaction Components.
    let mut layout_bytes = vec![0u8; size_of::<UiLayout>()];
    put_f32(&mut layout_bytes, offset_of!(UiLayout, flex_shrink), 1.0);
    out.push(smeta! {
        name: "UiLayout", ty: UiLayout, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiLayout", reg: Some(reg_comp::<UiLayout>), ro: false, sparse: false,
        def: layout_bytes,
        fields: [
            fmeta!(UiLayout, width: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, height: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, min_width: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, min_height: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, max_width: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, max_height: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, flex_basis: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, row_gap: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, column_gap: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiLayout, aspect_ratio: SyncFieldType::F32, f32),
            fmeta!(UiLayout, flex_grow: SyncFieldType::F32, f32),
            fmeta!(UiLayout, flex_shrink: SyncFieldType::F32, f32),
            fmeta!(UiLayout, overflow_clip_margin: SyncFieldType::F32, f32),
            fmeta!(UiLayout, scrollbar_width: SyncFieldType::F32, f32),
            fmeta!(UiLayout, display: SyncFieldType::U8, u8),
            fmeta!(UiLayout, position_type: SyncFieldType::U8, u8),
            fmeta!(UiLayout, flex_direction: SyncFieldType::U8, u8),
            fmeta!(UiLayout, flex_wrap: SyncFieldType::U8, u8),
            fmeta!(UiLayout, align_items: SyncFieldType::U8, u8),
            fmeta!(UiLayout, align_self: SyncFieldType::U8, u8),
            fmeta!(UiLayout, align_content: SyncFieldType::U8, u8),
            fmeta!(UiLayout, justify_items: SyncFieldType::U8, u8),
            fmeta!(UiLayout, justify_self: SyncFieldType::U8, u8),
            fmeta!(UiLayout, justify_content: SyncFieldType::U8, u8),
            fmeta!(UiLayout, overflow_x: SyncFieldType::U8, u8),
            fmeta!(UiLayout, overflow_y: SyncFieldType::U8, u8),
            fmeta!(UiLayout, overflow_clip_box: SyncFieldType::U8, u8),
            fmeta!(UiLayout, box_sizing: SyncFieldType::U8, u8),
            fmeta!(UiLayout, direction: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiBoxSpacing", ty: UiBoxSpacing, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiBoxSpacing", reg: Some(reg_comp::<UiBoxSpacing>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiBoxSpacing>()],
        fields: [
            fmeta!(UiBoxSpacing, margin: SyncFieldType::Struct("UiRectVal"), UiRectVal),
            fmeta!(UiBoxSpacing, padding: SyncFieldType::Struct("UiRectVal"), UiRectVal),
            fmeta!(UiBoxSpacing, border: SyncFieldType::Struct("UiRectVal"), UiRectVal),
            fmeta!(UiBoxSpacing, inset: SyncFieldType::Struct("UiRectVal"), UiRectVal),
        ]
    });

    let mut gp_bytes = vec![0u8; size_of::<UiGridPlacement>()];
    put_u16(&mut gp_bytes, offset_of!(UiGridPlacement, row_span), 1);
    put_u16(&mut gp_bytes, offset_of!(UiGridPlacement, col_span), 1);
    out.push(smeta! {
        name: "UiGridPlacement", ty: UiGridPlacement, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiGridPlacement", reg: Some(reg_comp::<UiGridPlacement>), ro: false, sparse: false,
        def: gp_bytes,
        fields: [
            fmeta!(UiGridPlacement, row_start: SyncFieldType::I16, i16),
            fmeta!(UiGridPlacement, row_span: SyncFieldType::U16, u16),
            fmeta!(UiGridPlacement, row_end: SyncFieldType::I16, i16),
            fmeta!(UiGridPlacement, col_start: SyncFieldType::I16, i16),
            fmeta!(UiGridPlacement, col_span: SyncFieldType::U16, u16),
            fmeta!(UiGridPlacement, col_end: SyncFieldType::I16, i16),
            fmeta!(UiGridPlacement, auto_flow: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiGridTemplate", ty: UiGridTemplate, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiGridTemplate", reg: Some(reg_comp::<UiGridTemplate>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiGridTemplate>()],
        fields: [
            fmeta!(UiGridTemplate, cols: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiGridTemplate, rows: SyncFieldType::InlineStr(128), InlineStr<128>),
        ]
    });

    out.push(smeta! {
        name: "UiScroll", ty: UiScroll, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiScroll", reg: Some(reg_comp::<UiScroll>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiScroll>()],
        fields: [
            fmeta!(UiScroll, x: SyncFieldType::F32, f32),
            fmeta!(UiScroll, y: SyncFieldType::F32, f32),
        ]
    });

    out.push(smeta! {
        name: "UiZIndex", ty: UiZIndex, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiZIndex", reg: Some(reg_comp::<UiZIndex>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiZIndex>()],
        fields: [
            fmeta!(UiZIndex, value: SyncFieldType::I32, i32),
            fmeta!(UiZIndex, global: SyncFieldType::U8, u8),
        ]
    });

    let mut tc_bytes = vec![0u8; size_of::<UiTargetCam>()];
    put_u64(&mut tc_bytes, offset_of!(UiTargetCam, camera), UiTargetCam::default().camera.to_bits());
    out.push(smeta! {
        name: "UiTargetCam", ty: UiTargetCam, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiTargetCam", reg: Some(reg_comp::<UiTargetCam>), ro: false, sparse: false,
        def: tc_bytes,
        fields: [fmeta!(UiTargetCam, camera: SyncFieldType::Entity, Entity)]
    });

    out.push(smeta! {
        name: "UiStyle", ty: UiStyle, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiStyle", reg: Some(reg_comp::<UiStyle>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiStyle>()],
        fields: [
            fmeta!(UiStyle, bg_color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiStyle, border_color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiStyle, border_radius: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiStyle, outline_color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiStyle, outline_width: SyncFieldType::F32, f32),
            fmeta!(UiStyle, outline_offset: SyncFieldType::F32, f32),
        ]
    });

    out.push(smeta! {
        name: "UiBorderPerSide", ty: UiBorderPerSide, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiBorderPerSide", reg: Some(reg_comp::<UiBorderPerSide>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiBorderPerSide>()],
        fields: [
            fmeta!(UiBorderPerSide, top: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiBorderPerSide, right: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiBorderPerSide, bottom: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiBorderPerSide, left: SyncFieldType::Vec4, [f32; 4]),
        ]
    });

    let sh_def = UiShadow::default();
    let mut sh_bytes = vec![0u8; size_of::<UiShadow>()];
    put_f32_slice(&mut sh_bytes, offset_of!(UiShadow, color), &sh_def.color);
    put_uival(&mut sh_bytes, offset_of!(UiShadow, x_offset), sh_def.x_offset);
    put_uival(&mut sh_bytes, offset_of!(UiShadow, y_offset), sh_def.y_offset);
    put_uival(&mut sh_bytes, offset_of!(UiShadow, spread), sh_def.spread);
    put_uival(&mut sh_bytes, offset_of!(UiShadow, blur), sh_def.blur);
    out.push(smeta! {
        name: "UiShadow", ty: UiShadow, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiShadow", reg: Some(reg_comp::<UiShadow>), ro: false, sparse: false,
        def: sh_bytes,
        fields: [
            fmeta!(UiShadow, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiShadow, x_offset: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadow, y_offset: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadow, spread: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadow, blur: SyncFieldType::Struct("UiVal"), UiVal),
            fmeta!(UiShadow, extra_layers: SyncFieldType::Struct("UiSliceHandle"), UiSliceHandle),
        ]
    });

    let gr_def = UiGradient::default();
    let mut gr_bytes = vec![0u8; size_of::<UiGradient>()];
    put_f32_slice(&mut gr_bytes, offset_of!(UiGradient, end_color), &gr_def.end_color);
    put_u8(&mut gr_bytes, offset_of!(UiGradient, stop_count), gr_def.stop_count);
    out.push(smeta! {
        name: "UiGradient", ty: UiGradient, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiGradient", reg: Some(reg_comp::<UiGradient>), ro: false, sparse: false,
        def: gr_bytes,
        fields: [
            fmeta!(UiGradient, kind: SyncFieldType::U8, u8),
            fmeta!(UiGradient, color_space: SyncFieldType::U8, u8),
            fmeta!(UiGradient, target: SyncFieldType::U8, u8),
            fmeta!(UiGradient, radial_shape: SyncFieldType::U8, u8),
            fmeta!(UiGradient, angle_rad: SyncFieldType::F32, f32),
            fmeta!(UiGradient, center: SyncFieldType::Vec2, [f32; 2]),
            fmeta!(UiGradient, start_color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiGradient, end_color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiGradient, stops_handle: SyncFieldType::Struct("UiSliceHandle"), UiSliceHandle),
            fmeta!(UiGradient, stop_count: SyncFieldType::U8, u8),
        ]
    });

    let img_def = UiImageParams::default();
    let mut img_bytes = vec![0u8; size_of::<UiImageParams>()];
    put_f32_slice(&mut img_bytes, offset_of!(UiImageParams, tint), &img_def.tint);
    put_f32_slice(&mut img_bytes, offset_of!(UiImageParams, slice_border), &img_def.slice_border);
    put_f32(&mut img_bytes, offset_of!(UiImageParams, stretch_value), img_def.stretch_value);
    out.push(smeta! {
        name: "UiImageParams", ty: UiImageParams, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiImageParams", reg: Some(reg_comp::<UiImageParams>), ro: false, sparse: false,
        def: img_bytes,
        fields: [
            fmeta!(UiImageParams, tint: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiImageParams, slice_border: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiImageParams, stretch_value: SyncFieldType::F32, f32),
            fmeta!(UiImageParams, flip_x: SyncFieldType::U8, u8),
            fmeta!(UiImageParams, flip_y: SyncFieldType::U8, u8),
            fmeta!(UiImageParams, mode: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiImageAsset", ty: UiImageAsset, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiImageAsset", reg: Some(reg_comp::<UiImageAsset>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiImageAsset>()],
        fields: [
            fmeta!(UiImageAsset, path: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiImageAsset, atlas_index: SyncFieldType::U32, u32),
        ]
    });

    let mut vp_bytes = vec![0u8; size_of::<UiViewport>()];
    put_u64(&mut vp_bytes, offset_of!(UiViewport, camera), UiViewport::default().camera.to_bits());
    out.push(smeta! {
        name: "UiViewport", ty: UiViewport, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiViewport", reg: Some(reg_comp::<UiViewport>), ro: false, sparse: false,
        def: vp_bytes,
        fields: [fmeta!(UiViewport, camera: SyncFieldType::Entity, Entity)]
    });

    let tp_def = UiTextParams::default();
    let mut tp_bytes = vec![0u8; size_of::<UiTextParams>()];
    put_f32_slice(&mut tp_bytes, offset_of!(UiTextParams, color), &tp_def.color);
    put_f32(&mut tp_bytes, offset_of!(UiTextParams, font_size), tp_def.font_size);
    out.push(smeta! {
        name: "UiTextParams", ty: UiTextParams, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiTextParams", reg: Some(reg_comp::<UiTextParams>), ro: false, sparse: false,
        def: tp_bytes,
        fields: [
            fmeta!(UiTextParams, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiTextParams, font_size: SyncFieldType::F32, f32),
            fmeta!(UiTextParams, is_px: SyncFieldType::U8, u8),
            fmeta!(UiTextParams, justify: SyncFieldType::U8, u8),
            fmeta!(UiTextParams, linebreak: SyncFieldType::U8, u8),
            fmeta!(UiTextParams, line_height: SyncFieldType::F32, f32),
        ]
    });

    out.push(smeta! {
        name: "UiTextContent", ty: UiTextContent, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiTextContent", reg: Some(reg_comp::<UiTextContent>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiTextContent>()],
        fields: [
            fmeta!(UiTextContent, text: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiTextContent, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
        ]
    });

    out.push(smeta! {
        name: "UiTextSpan", ty: UiTextSpan, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiTextSpan", reg: Some(reg_comp::<UiTextSpan>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiTextSpan>()],
        fields: [
            fmeta!(UiTextSpan, text: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiTextSpan, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
        ]
    });

    let usp_def = UiShaderParams::default();
    let mut usp_bytes = vec![0u8; size_of::<UiShaderParams>()];
    put_f32_slice(&mut usp_bytes, offset_of!(UiShaderParams, color), &usp_def.color);
    out.push(smeta! {
        name: "UiShaderParams", ty: UiShaderParams, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiShaderParams", reg: Some(reg_comp::<UiShaderParams>), ro: false, sparse: false,
        def: usp_bytes,
        fields: [
            fmeta!(UiShaderParams, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiShaderParams, params: SyncFieldType::Vec4Array(8), [[f32; 4]; 8]),
        ]
    });

    out.push(smeta! {
        name: "UiShaderAsset", ty: UiShaderAsset, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiShaderAsset", reg: Some(reg_comp::<UiShaderAsset>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiShaderAsset>()],
        fields: [
            fmeta!(UiShaderAsset, frag_shader: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiShaderAsset, tex_path: SyncFieldType::InlineStr(128), InlineStr<128>),
        ]
    });

    out.push(smeta! {
        name: "UiComputed", ty: UiComputed, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiComputed", reg: Some(reg_comp::<UiComputed>), ro: true, sparse: false,
        def: vec![0u8; size_of::<UiComputed>()],
        fields: [
            fmeta!(UiComputed, size: SyncFieldType::Vec2, [f32; 2]),
            fmeta!(UiComputed, content_size: SyncFieldType::Vec2, [f32; 2]),
            fmeta!(UiComputed, inverse_scale_factor: SyncFieldType::F32, f32),
        ]
    });

    out.push(smeta! {
        name: "UiCursorRel", ty: UiCursorRel, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiCursorRel", reg: Some(reg_comp::<UiCursorRel>), ro: true, sparse: false,
        def: vec![0u8; size_of::<UiCursorRel>()],
        fields: [
            fmeta!(UiCursorRel, normalized: SyncFieldType::Vec2, [f32; 2]),
            fmeta!(UiCursorRel, has_normalized: SyncFieldType::U8, u8),
            fmeta!(UiCursorRel, cursor_over: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiHovered", ty: UiHovered, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiHovered", reg: Some(reg_comp::<UiHovered>), ro: true, sparse: true,
        def: Vec::new(), fields: []
    });
    out.push(smeta! {
        name: "UiPressed", ty: UiPressed, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiPressed", reg: Some(reg_comp::<UiPressed>), ro: true, sparse: true,
        def: Vec::new(), fields: []
    });
    out.push(smeta! {
        name: "UiInteractionDisabled", ty: UiInteractionDisabled, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiInteractionDisabled", reg: Some(reg_comp::<UiInteractionDisabled>), ro: false, sparse: true,
        def: Vec::new(), fields: []
    });
    out.push(smeta! {
        name: "UiTabStop", ty: UiTabStop, kind: SyncItemKind::Component, feat: "bevy_ui",
        import: "kalpa_sync::UiTabStop", reg: Some(reg_comp::<UiTabStop>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiTabStop>()],
        fields: [
            fmeta!(UiTabStop, index: SyncFieldType::I32, i32),
            fmeta!(UiTabStop, group: SyncFieldType::U8, u8),
            fmeta!(UiTabStop, modal: SyncFieldType::U8, u8),
        ]
    });
    let _ = (put_i8, put_inline_str::<1>, put_uirect, put_u32);
}

/// Appends all `bevy_feathers` components, theme resources, and entity events into `out`.
#[cfg(feature = "bevy_feathers")]
pub(crate) fn push_feathers_schemas(out: &mut Vec<SyncTypeMeta>) {
    use crate::feathers::*;
    use crate::ui::pool::{UiSliceHandle, UiTextHandle};
    use kalpa_abi::InlineStr;

    // 1. Theme resources & override component.
    out.push(smeta! {
        name: "FeathersTheme", ty: FeathersTheme, kind: SyncItemKind::Resource, feat: "bevy_feathers",
        import: "kalpa_sync::FeathersTheme", reg: Some(reg_res::<FeathersTheme>), ro: false, sparse: false,
        def: vec![0u8; size_of::<FeathersTheme>()],
        fields: [fmeta!(FeathersTheme, preset: SyncFieldType::U8, u8)]
    });
    out.push(SyncTypeMeta {
        name: "UiTheme",
        kind: SyncItemKind::OpaqueResource,
        size: 0,
        align: 1,
        fields: Vec::new(),
        default_bytes: Vec::new(),
        rust_import_path: "kalpa_sync::UiTheme",
        rust_plugin_path: "kalpa_sync::KalpaSyncPlugin",
        required_feature: "bevy_feathers",
        readonly: false,
        is_sparse: false,
        register_in_world: Some(reg_res::<UiTheme>),
    });
    let mut tok_bytes = vec![0u8; size_of::<UiThemeToken>()];
    put_u8(&mut tok_bytes, offset_of!(UiThemeToken, override_active), 1);
    out.push(smeta! {
        name: "UiThemeToken", ty: UiThemeToken, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiThemeToken", reg: Some(reg_comp::<UiThemeToken>), ro: false, sparse: true,
        def: tok_bytes,
        fields: [
            fmeta!(UiThemeToken, token_name: SyncFieldType::InlineStr(48), InlineStr<48>),
            fmeta!(UiThemeToken, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiThemeToken, override_active: SyncFieldType::U8, u8),
        ]
    });

    // 2. Slot & containers.
    out.push(smeta! {
        name: "UiSlot", ty: UiSlot, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiSlot", reg: Some(reg_comp::<UiSlot>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiSlot>()],
        fields: [fmeta!(UiSlot, slot: SyncFieldType::U8, u8)]
    });

    let pane_def = UiPane::default();
    let mut pane_bytes = vec![0u8; size_of::<UiPane>()];
    put_u8(&mut pane_bytes, offset_of!(UiPane, bordered), pane_def.bordered);
    put_f32(&mut pane_bytes, offset_of!(UiPane, padding), pane_def.padding);
    put_f32(&mut pane_bytes, offset_of!(UiPane, gap), pane_def.gap);
    put_u8(&mut pane_bytes, offset_of!(UiPane, surface_level), pane_def.surface_level);
    out.push(smeta! {
        name: "UiPane", ty: UiPane, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiPane", reg: Some(reg_comp::<UiPane>), ro: false, sparse: false,
        def: pane_bytes,
        fields: [
            fmeta!(UiPane, subpane: SyncFieldType::U8, u8),
            fmeta!(UiPane, collapsible: SyncFieldType::U8, u8),
            fmeta!(UiPane, collapsed: SyncFieldType::U8, u8),
            fmeta!(UiPane, bordered: SyncFieldType::U8, u8),
            fmeta!(UiPane, padding: SyncFieldType::F32, f32),
            fmeta!(UiPane, gap: SyncFieldType::F32, f32),
            fmeta!(UiPane, surface_level: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiPaneHeader", ty: UiPaneHeader, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiPaneHeader", reg: Some(reg_comp::<UiPaneHeader>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiPaneHeader>()],
        fields: [
            fmeta!(UiPaneHeader, compact: SyncFieldType::U8, u8),
            fmeta!(UiPaneHeader, surface_level: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiPaneHeaderDivider", ty: UiPaneHeaderDivider, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiPaneHeaderDivider", reg: Some(reg_comp::<UiPaneHeaderDivider>), ro: false, sparse: false,
        def: Vec::new(), fields: []
    });
    let mut pb_bytes = vec![0u8; size_of::<UiPaneBody>()];
    put_u8(&mut pb_bytes, offset_of!(UiPaneBody, surface_level), 1);
    out.push(smeta! {
        name: "UiPaneBody", ty: UiPaneBody, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiPaneBody", reg: Some(reg_comp::<UiPaneBody>), ro: false, sparse: false,
        def: pb_bytes, fields: [fmeta!(UiPaneBody, surface_level: SyncFieldType::U8, u8)]
    });

    let sa_def = UiScrollArea::default();
    let mut sa_bytes = vec![0u8; size_of::<UiScrollArea>()];
    put_u8(&mut sa_bytes, offset_of!(UiScrollArea, vertical), sa_def.vertical);
    put_u8(&mut sa_bytes, offset_of!(UiScrollArea, auto_hide_scrollbars), sa_def.auto_hide_scrollbars);
    put_f32(&mut sa_bytes, offset_of!(UiScrollArea, scrollbar_gutter), sa_def.scrollbar_gutter);
    out.push(smeta! {
        name: "UiScrollArea", ty: UiScrollArea, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiScrollArea", reg: Some(reg_comp::<UiScrollArea>), ro: false, sparse: false,
        def: sa_bytes,
        fields: [
            fmeta!(UiScrollArea, vertical: SyncFieldType::U8, u8),
            fmeta!(UiScrollArea, horizontal: SyncFieldType::U8, u8),
            fmeta!(UiScrollArea, auto_hide_scrollbars: SyncFieldType::U8, u8),
            fmeta!(UiScrollArea, scrollbar_gutter: SyncFieldType::F32, f32),
        ]
    });

    out.push(smeta! {
        name: "UiDockGroup", ty: UiDockGroup, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiDockGroup", reg: Some(reg_comp::<UiDockGroup>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiDockGroup>()],
        fields: [
            fmeta!(UiDockGroup, active_tab: SyncFieldType::I32, i32),
            fmeta!(UiDockGroup, closable: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiDockTab", ty: UiDockTab, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiDockTab", reg: Some(reg_comp::<UiDockTab>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiDockTab>()],
        fields: [
            fmeta!(UiDockTab, title: SyncFieldType::InlineStr(64), InlineStr<64>),
            fmeta!(UiDockTab, active: SyncFieldType::U8, u8),
            fmeta!(UiDockTab, closable: SyncFieldType::U8, u8),
        ]
    });

    let sp_def = UiSplitter::default();
    let mut sp_bytes = vec![0u8; size_of::<UiSplitter>()];
    put_f32(&mut sp_bytes, offset_of!(UiSplitter, ratio), sp_def.ratio);
    put_f32(&mut sp_bytes, offset_of!(UiSplitter, min_ratio), sp_def.min_ratio);
    put_f32(&mut sp_bytes, offset_of!(UiSplitter, max_ratio), sp_def.max_ratio);
    out.push(smeta! {
        name: "UiSplitter", ty: UiSplitter, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiSplitter", reg: Some(reg_comp::<UiSplitter>), ro: false, sparse: false,
        def: sp_bytes,
        fields: [
            fmeta!(UiSplitter, orientation: SyncFieldType::U8, u8),
            fmeta!(UiSplitter, ratio: SyncFieldType::F32, f32),
            fmeta!(UiSplitter, min_ratio: SyncFieldType::F32, f32),
            fmeta!(UiSplitter, max_ratio: SyncFieldType::F32, f32),
        ]
    });

    let dlg_def = UiDialog::default();
    let mut dlg_bytes = vec![0u8; size_of::<UiDialog>()];
    put_u8(&mut dlg_bytes, offset_of!(UiDialog, modal), dlg_def.modal);
    put_f32(&mut dlg_bytes, offset_of!(UiDialog, width), dlg_def.width);
    out.push(smeta! {
        name: "UiDialog", ty: UiDialog, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiDialog", reg: Some(reg_comp::<UiDialog>), ro: false, sparse: false,
        def: dlg_bytes,
        fields: [
            fmeta!(UiDialog, title: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiDialog, title_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiDialog, open: SyncFieldType::U8, u8),
            fmeta!(UiDialog, modal: SyncFieldType::U8, u8),
            fmeta!(UiDialog, draggable: SyncFieldType::U8, u8),
            fmeta!(UiDialog, width: SyncFieldType::F32, f32),
        ]
    });

    let pop_def = UiPopover::default();
    let mut pop_bytes = vec![0u8; size_of::<UiPopover>()];
    put_u64(&mut pop_bytes, offset_of!(UiPopover, anchor), pop_def.anchor.to_bits());
    put_f32(&mut pop_bytes, offset_of!(UiPopover, gap), pop_def.gap);
    put_f32(&mut pop_bytes, offset_of!(UiPopover, window_margin), pop_def.window_margin);
    out.push(smeta! {
        name: "UiPopover", ty: UiPopover, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiPopover", reg: Some(reg_comp::<UiPopover>), ro: false, sparse: false,
        def: pop_bytes,
        fields: [
            fmeta!(UiPopover, anchor: SyncFieldType::Entity, Entity),
            fmeta!(UiPopover, gap: SyncFieldType::F32, f32),
            fmeta!(UiPopover, window_margin: SyncFieldType::F32, f32),
            fmeta!(UiPopover, open: SyncFieldType::U8, u8),
            fmeta!(UiPopover, side: SyncFieldType::U8, u8),
            fmeta!(UiPopover, align: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiFlexRow", ty: UiFlexRow, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiFlexRow", reg: Some(reg_comp::<UiFlexRow>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiFlexRow>()],
        fields: [
            fmeta!(UiFlexRow, gap: SyncFieldType::F32, f32),
            fmeta!(UiFlexRow, padding: SyncFieldType::F32, f32),
            fmeta!(UiFlexRow, align_items: SyncFieldType::U8, u8),
            fmeta!(UiFlexRow, justify_content: SyncFieldType::U8, u8),
            fmeta!(UiFlexRow, wrap: SyncFieldType::U8, u8),
            fmeta!(UiFlexRow, flex_grow: SyncFieldType::F32, f32),
        ]
    });
    out.push(smeta! {
        name: "UiFlexColumn", ty: UiFlexColumn, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiFlexColumn", reg: Some(reg_comp::<UiFlexColumn>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiFlexColumn>()],
        fields: [
            fmeta!(UiFlexColumn, gap: SyncFieldType::F32, f32),
            fmeta!(UiFlexColumn, padding: SyncFieldType::F32, f32),
            fmeta!(UiFlexColumn, align_items: SyncFieldType::U8, u8),
            fmeta!(UiFlexColumn, justify_content: SyncFieldType::U8, u8),
            fmeta!(UiFlexColumn, wrap: SyncFieldType::U8, u8),
            fmeta!(UiFlexColumn, flex_grow: SyncFieldType::F32, f32),
        ]
    });

    // 3. Display widgets.
    let mut lbl_bytes = vec![0u8; size_of::<UiLabel>()];
    put_u8(&mut lbl_bytes, offset_of!(UiLabel, themed), 1);
    out.push(smeta! {
        name: "UiLabel", ty: UiLabel, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiLabel", reg: Some(reg_comp::<UiLabel>), ro: false, sparse: false,
        def: lbl_bytes,
        fields: [
            fmeta!(UiLabel, text: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiLabel, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiLabel, variant: SyncFieldType::U8, u8),
            fmeta!(UiLabel, themed: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiBadge", ty: UiBadge, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiBadge", reg: Some(reg_comp::<UiBadge>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiBadge>()],
        fields: [
            fmeta!(UiBadge, text: SyncFieldType::InlineStr(64), InlineStr<64>),
            fmeta!(UiBadge, variant: SyncFieldType::U8, u8),
        ]
    });
    let mut div_bytes = vec![0u8; size_of::<UiDivider>()];
    put_f32(&mut div_bytes, offset_of!(UiDivider, thickness), 1.0);
    out.push(smeta! {
        name: "UiDivider", ty: UiDivider, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiDivider", reg: Some(reg_comp::<UiDivider>), ro: false, sparse: false,
        def: div_bytes,
        fields: [
            fmeta!(UiDivider, orientation: SyncFieldType::U8, u8),
            fmeta!(UiDivider, thickness: SyncFieldType::F32, f32),
        ]
    });
    let mut pb_def_bytes = vec![0u8; size_of::<UiProgressBar>()];
    put_f32(&mut pb_def_bytes, offset_of!(UiProgressBar, max), 1.0);
    out.push(smeta! {
        name: "UiProgressBar", ty: UiProgressBar, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiProgressBar", reg: Some(reg_comp::<UiProgressBar>), ro: false, sparse: false,
        def: pb_def_bytes,
        fields: [
            fmeta!(UiProgressBar, value: SyncFieldType::F32, f32),
            fmeta!(UiProgressBar, min: SyncFieldType::F32, f32),
            fmeta!(UiProgressBar, max: SyncFieldType::F32, f32),
            fmeta!(UiProgressBar, indeterminate: SyncFieldType::U8, u8),
        ]
    });
    let mut spn_bytes = vec![0u8; size_of::<UiSpinner>()];
    put_f32(&mut spn_bytes, offset_of!(UiSpinner, size), 16.0);
    put_f32(&mut spn_bytes, offset_of!(UiSpinner, speed), 1.0);
    put_u8(&mut spn_bytes, offset_of!(UiSpinner, active), 1);
    out.push(smeta! {
        name: "UiSpinner", ty: UiSpinner, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiSpinner", reg: Some(reg_comp::<UiSpinner>), ro: false, sparse: false,
        def: spn_bytes,
        fields: [
            fmeta!(UiSpinner, size: SyncFieldType::F32, f32),
            fmeta!(UiSpinner, speed: SyncFieldType::F32, f32),
            fmeta!(UiSpinner, active: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiTooltip", ty: UiTooltip, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiTooltip", reg: Some(reg_comp::<UiTooltip>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiTooltip>()],
        fields: [
            fmeta!(UiTooltip, text: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiTooltip, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
        ]
    });
    let mut icon_bytes = vec![0u8; size_of::<UiIcon>()];
    put_f32(&mut icon_bytes, offset_of!(UiIcon, size), 14.0);
    put_u8(&mut icon_bytes, offset_of!(UiIcon, tinted), 1);
    out.push(smeta! {
        name: "UiIcon", ty: UiIcon, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiIcon", reg: Some(reg_comp::<UiIcon>), ro: false, sparse: false,
        def: icon_bytes,
        fields: [
            fmeta!(UiIcon, path: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiIcon, size: SyncFieldType::F32, f32),
            fmeta!(UiIcon, tinted: SyncFieldType::U8, u8),
        ]
    });

    // 4. Interactive Controls.
    out.push(smeta! {
        name: "UiButton", ty: UiButton, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiButton", reg: Some(reg_comp::<UiButton>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiButton>()],
        fields: [
            fmeta!(UiButton, label: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiButton, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiButton, variant: SyncFieldType::U8, u8),
            fmeta!(UiButton, corners: SyncFieldType::U8, u8),
            fmeta!(UiButton, disabled: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiCheckbox", ty: UiCheckbox, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiCheckbox", reg: Some(reg_comp::<UiCheckbox>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiCheckbox>()],
        fields: [
            fmeta!(UiCheckbox, label: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiCheckbox, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiCheckbox, checked: SyncFieldType::U8, u8),
            fmeta!(UiCheckbox, disabled: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiToggleSwitch", ty: UiToggleSwitch, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiToggleSwitch", reg: Some(reg_comp::<UiToggleSwitch>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiToggleSwitch>()],
        fields: [
            fmeta!(UiToggleSwitch, checked: SyncFieldType::U8, u8),
            fmeta!(UiToggleSwitch, disabled: SyncFieldType::U8, u8),
        ]
    });
    let mut rg_bytes = vec![0u8; size_of::<UiRadioGroup>()];
    put_i32(&mut rg_bytes, offset_of!(UiRadioGroup, selected_index), -1);
    out.push(smeta! {
        name: "UiRadioGroup", ty: UiRadioGroup, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiRadioGroup", reg: Some(reg_comp::<UiRadioGroup>), ro: false, sparse: false,
        def: rg_bytes,
        fields: [
            fmeta!(UiRadioGroup, selected_index: SyncFieldType::I32, i32),
            fmeta!(UiRadioGroup, disabled: SyncFieldType::U8, u8),
        ]
    });
    out.push(smeta! {
        name: "UiRadioButton", ty: UiRadioButton, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiRadioButton", reg: Some(reg_comp::<UiRadioButton>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiRadioButton>()],
        fields: [
            fmeta!(UiRadioButton, label: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiRadioButton, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiRadioButton, value_index: SyncFieldType::I32, i32),
            fmeta!(UiRadioButton, checked: SyncFieldType::U8, u8),
            fmeta!(UiRadioButton, disabled: SyncFieldType::U8, u8),
        ]
    });

    let sl_def = UiSlider::default();
    let mut sl_bytes = vec![0u8; size_of::<UiSlider>()];
    put_f32(&mut sl_bytes, offset_of!(UiSlider, max), sl_def.max);
    put_f32(&mut sl_bytes, offset_of!(UiSlider, step), sl_def.step);
    put_i32(&mut sl_bytes, offset_of!(UiSlider, precision), sl_def.precision);
    out.push(smeta! {
        name: "UiSlider", ty: UiSlider, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiSlider", reg: Some(reg_comp::<UiSlider>), ro: false, sparse: false,
        def: sl_bytes,
        fields: [
            fmeta!(UiSlider, value: SyncFieldType::F32, f32),
            fmeta!(UiSlider, min: SyncFieldType::F32, f32),
            fmeta!(UiSlider, max: SyncFieldType::F32, f32),
            fmeta!(UiSlider, step: SyncFieldType::F32, f32),
            fmeta!(UiSlider, precision: SyncFieldType::I32, i32),
            fmeta!(UiSlider, disabled: SyncFieldType::U8, u8),
        ]
    });

    let csl_def = UiColorSlider::default();
    let mut csl_bytes = vec![0u8; size_of::<UiColorSlider>()];
    put_f32_slice(&mut csl_bytes, offset_of!(UiColorSlider, base_color), &csl_def.base_color);
    put_f32(&mut csl_bytes, offset_of!(UiColorSlider, value), csl_def.value);
    put_u8(&mut csl_bytes, offset_of!(UiColorSlider, channel), csl_def.channel);
    out.push(smeta! {
        name: "UiColorSlider", ty: UiColorSlider, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiColorSlider", reg: Some(reg_comp::<UiColorSlider>), ro: false, sparse: false,
        def: csl_bytes,
        fields: [
            fmeta!(UiColorSlider, base_color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiColorSlider, value: SyncFieldType::F32, f32),
            fmeta!(UiColorSlider, channel: SyncFieldType::U8, u8),
            fmeta!(UiColorSlider, color_space: SyncFieldType::U8, u8),
            fmeta!(UiColorSlider, disabled: SyncFieldType::U8, u8),
        ]
    });

    let cp_def = UiColorPlane::default();
    let mut cp_bytes = vec![0u8; size_of::<UiColorPlane>()];
    put_f32(&mut cp_bytes, offset_of!(UiColorPlane, x), cp_def.x);
    put_f32(&mut cp_bytes, offset_of!(UiColorPlane, y), cp_def.y);
    put_f32(&mut cp_bytes, offset_of!(UiColorPlane, z), cp_def.z);
    put_f32(&mut cp_bytes, offset_of!(UiColorPlane, alpha), cp_def.alpha);
    put_u8(&mut cp_bytes, offset_of!(UiColorPlane, plane_kind), cp_def.plane_kind);
    out.push(smeta! {
        name: "UiColorPlane", ty: UiColorPlane, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiColorPlane", reg: Some(reg_comp::<UiColorPlane>), ro: false, sparse: false,
        def: cp_bytes,
        fields: [
            fmeta!(UiColorPlane, x: SyncFieldType::F32, f32),
            fmeta!(UiColorPlane, y: SyncFieldType::F32, f32),
            fmeta!(UiColorPlane, z: SyncFieldType::F32, f32),
            fmeta!(UiColorPlane, alpha: SyncFieldType::F32, f32),
            fmeta!(UiColorPlane, plane_kind: SyncFieldType::U8, u8),
            fmeta!(UiColorPlane, disabled: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiColorSwatch", ty: UiColorSwatch, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiColorSwatch", reg: Some(reg_comp::<UiColorSwatch>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiColorSwatch>()],
        fields: [
            fmeta!(UiColorSwatch, color: SyncFieldType::Vec4, [f32; 4]),
            fmeta!(UiColorSwatch, selected: SyncFieldType::U8, u8),
        ]
    });

    let mut csg_bytes = vec![0u8; size_of::<UiColorSwatchGrid>()];
    put_i32(&mut csg_bytes, offset_of!(UiColorSwatchGrid, selected_index), -1);
    put_u32(&mut csg_bytes, offset_of!(UiColorSwatchGrid, columns), 6);
    out.push(smeta! {
        name: "UiColorSwatchGrid", ty: UiColorSwatchGrid, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiColorSwatchGrid", reg: Some(reg_comp::<UiColorSwatchGrid>), ro: false, sparse: false,
        def: csg_bytes,
        fields: [
            fmeta!(UiColorSwatchGrid, colors_handle: SyncFieldType::Struct("UiSliceHandle"), UiSliceHandle),
            fmeta!(UiColorSwatchGrid, selected_index: SyncFieldType::I32, i32),
            fmeta!(UiColorSwatchGrid, columns: SyncFieldType::U32, u32),
            fmeta!(UiColorSwatchGrid, disabled: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiTextInput", ty: UiTextInput, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiTextInput", reg: Some(reg_comp::<UiTextInput>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiTextInput>()],
        fields: [
            fmeta!(UiTextInput, text: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiTextInput, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiTextInput, placeholder: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiTextInput, max_len: SyncFieldType::U32, u32),
            fmeta!(UiTextInput, multiline: SyncFieldType::U8, u8),
            fmeta!(UiTextInput, read_only: SyncFieldType::U8, u8),
            fmeta!(UiTextInput, disabled: SyncFieldType::U8, u8),
        ]
    });

    let ni_def = UiNumberInput::default();
    let mut ni_bytes = vec![0u8; size_of::<UiNumberInput>()];
    put_f64(&mut ni_bytes, offset_of!(UiNumberInput, min), ni_def.min);
    put_f64(&mut ni_bytes, offset_of!(UiNumberInput, max), ni_def.max);
    put_f32(&mut ni_bytes, offset_of!(UiNumberInput, step), ni_def.step);
    put_i8(&mut ni_bytes, offset_of!(UiNumberInput, precision), ni_def.precision);
    out.push(smeta! {
        name: "UiNumberInput", ty: UiNumberInput, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiNumberInput", reg: Some(reg_comp::<UiNumberInput>), ro: false, sparse: false,
        def: ni_bytes,
        fields: [
            fmeta!(UiNumberInput, value: SyncFieldType::F64, f64),
            fmeta!(UiNumberInput, min: SyncFieldType::F64, f64),
            fmeta!(UiNumberInput, max: SyncFieldType::F64, f64),
            fmeta!(UiNumberInput, step: SyncFieldType::F32, f32),
            fmeta!(UiNumberInput, unit: SyncFieldType::U8, u8),
            fmeta!(UiNumberInput, precision: SyncFieldType::I8, i8),
            fmeta!(UiNumberInput, disabled: SyncFieldType::U8, u8),
        ]
    });

    let mut sel_bytes = vec![0u8; size_of::<UiSelect>()];
    put_i32(&mut sel_bytes, offset_of!(UiSelect, selected_index), -1);
    out.push(smeta! {
        name: "UiSelect", ty: UiSelect, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiSelect", reg: Some(reg_comp::<UiSelect>), ro: false, sparse: false,
        def: sel_bytes,
        fields: [
            fmeta!(UiSelect, options_handle: SyncFieldType::Struct("UiSliceHandle"), UiSliceHandle),
            fmeta!(UiSelect, selected_index: SyncFieldType::I32, i32),
            fmeta!(UiSelect, open: SyncFieldType::U8, u8),
            fmeta!(UiSelect, disabled: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiMenuButton", ty: UiMenuButton, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiMenuButton", reg: Some(reg_comp::<UiMenuButton>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiMenuButton>()],
        fields: [
            fmeta!(UiMenuButton, label: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiMenuButton, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiMenuButton, open: SyncFieldType::U8, u8),
            fmeta!(UiMenuButton, disabled: SyncFieldType::U8, u8),
        ]
    });

    let mut mp_bytes = vec![0u8; size_of::<UiMenuPopup>()];
    put_u32(&mut mp_bytes, offset_of!(UiMenuPopup, max_visible), 8);
    out.push(smeta! {
        name: "UiMenuPopup", ty: UiMenuPopup, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiMenuPopup", reg: Some(reg_comp::<UiMenuPopup>), ro: false, sparse: false,
        def: mp_bytes,
        fields: [
            fmeta!(UiMenuPopup, open: SyncFieldType::U8, u8),
            fmeta!(UiMenuPopup, max_visible: SyncFieldType::U32, u32),
        ]
    });

    out.push(smeta! {
        name: "UiMenuItem", ty: UiMenuItem, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiMenuItem", reg: Some(reg_comp::<UiMenuItem>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiMenuItem>()],
        fields: [
            fmeta!(UiMenuItem, label: SyncFieldType::InlineStr(128), InlineStr<128>),
            fmeta!(UiMenuItem, pool_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiMenuItem, item_id: SyncFieldType::U32, u32),
            fmeta!(UiMenuItem, checked: SyncFieldType::U8, u8),
            fmeta!(UiMenuItem, disabled: SyncFieldType::U8, u8),
            fmeta!(UiMenuItem, kind: SyncFieldType::U8, u8),
        ]
    });

    out.push(smeta! {
        name: "UiLazyMenu", ty: UiLazyMenu, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiLazyMenu", reg: Some(reg_comp::<UiLazyMenu>), ro: false, sparse: false,
        def: vec![0u8; size_of::<UiLazyMenu>()],
        fields: [
            fmeta!(UiLazyMenu, menu_id: SyncFieldType::U32, u32),
            fmeta!(UiLazyMenu, options_handle: SyncFieldType::Struct("UiSliceHandle"), UiSliceHandle),
            fmeta!(UiLazyMenu, open: SyncFieldType::U8, u8),
            fmeta!(UiLazyMenu, disabled: SyncFieldType::U8, u8),
        ]
    });

    let mut lv_bytes = vec![0u8; size_of::<UiListView>()];
    put_i32(&mut lv_bytes, offset_of!(UiListView, selected_index), -1);
    out.push(smeta! {
        name: "UiListView", ty: UiListView, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiListView", reg: Some(reg_comp::<UiListView>), ro: false, sparse: false,
        def: lv_bytes,
        fields: [
            fmeta!(UiListView, items_handle: SyncFieldType::Struct("UiSliceHandle"), UiSliceHandle),
            fmeta!(UiListView, selected_index: SyncFieldType::I32, i32),
            fmeta!(UiListView, multi_select: SyncFieldType::U8, u8),
            fmeta!(UiListView, disabled: SyncFieldType::U8, u8),
        ]
    });

    let sb_def = UiScrollbar::default();
    let mut sb_bytes = vec![0u8; size_of::<UiScrollbar>()];
    put_u64(&mut sb_bytes, offset_of!(UiScrollbar, target), sb_def.target.to_bits());
    put_u8(&mut sb_bytes, offset_of!(UiScrollbar, auto_hide), sb_def.auto_hide);
    out.push(smeta! {
        name: "UiScrollbar", ty: UiScrollbar, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiScrollbar", reg: Some(reg_comp::<UiScrollbar>), ro: false, sparse: false,
        def: sb_bytes,
        fields: [
            fmeta!(UiScrollbar, target: SyncFieldType::Entity, Entity),
            fmeta!(UiScrollbar, orientation: SyncFieldType::U8, u8),
            fmeta!(UiScrollbar, auto_hide: SyncFieldType::U8, u8),
            fmeta!(UiScrollbar, disabled: SyncFieldType::U8, u8),
        ]
    });

    let vk_def = UiVirtualKeyboard::default();
    let mut vk_bytes = vec![0u8; size_of::<UiVirtualKeyboard>()];
    put_u64(&mut vk_bytes, offset_of!(UiVirtualKeyboard, target), vk_def.target.to_bits());
    out.push(smeta! {
        name: "UiVirtualKeyboard", ty: UiVirtualKeyboard, kind: SyncItemKind::Component, feat: "bevy_feathers",
        import: "kalpa_sync::UiVirtualKeyboard", reg: Some(reg_comp::<UiVirtualKeyboard>), ro: false, sparse: false,
        def: vk_bytes,
        fields: [fmeta!(UiVirtualKeyboard, target: SyncFieldType::Entity, Entity)]
    });

    // 5. Entity-targeted UI / Feathers events (payload fields only so `ev_target_field` -> `"entity"`).
    out.push(smeta! {
        name: "UiActivate", ty: UiActivate, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiActivate", reg: None, ro: false, sparse: false,
        def: UiActivate::default().to_pod_bytes(),
        fields: [fmeta!(UiActivate, source: SyncFieldType::U32, u32)]
    });
    let vc_bytes = UiValueChange::default().to_pod_bytes();
    out.push(smeta! {
        name: "UiValueChange", ty: UiValueChange, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiValueChange", reg: None, ro: false, sparse: false,
        def: vc_bytes.clone(),
        fields: [
            fmeta!(UiValueChange, value_f64: SyncFieldType::F64, f64),
            fmeta!(UiValueChange, value: SyncFieldType::F32, f32),
            fmeta!(UiValueChange, index: SyncFieldType::I32, i32),
        ]
    });
    out.push(smeta! {
        name: "UiValueCommit", ty: UiValueCommit, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiValueCommit", reg: None, ro: false, sparse: false,
        def: vc_bytes,
        fields: [
            fmeta!(UiValueCommit, value_f64: SyncFieldType::F64, f64),
            fmeta!(UiValueCommit, value: SyncFieldType::F32, f32),
            fmeta!(UiValueCommit, index: SyncFieldType::I32, i32),
        ]
    });
    out.push(smeta! {
        name: "UiCheckedChange", ty: UiCheckedChange, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiCheckedChange", reg: None, ro: false, sparse: false,
        def: UiCheckedChange::default().to_pod_bytes(),
        fields: [fmeta!(UiCheckedChange, checked: SyncFieldType::U8, u8)]
    });
    out.push(smeta! {
        name: "UiTextChange", ty: UiTextChange, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiTextChange", reg: None, ro: false, sparse: false,
        def: UiTextChange::default().to_pod_bytes(),
        fields: [
            fmeta!(UiTextChange, text_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiTextChange, len: SyncFieldType::U32, u32),
        ]
    });
    out.push(smeta! {
        name: "UiTextSubmit", ty: UiTextSubmit, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiTextSubmit", reg: None, ro: false, sparse: false,
        def: UiTextSubmit::default().to_pod_bytes(),
        fields: [
            fmeta!(UiTextSubmit, text_handle: SyncFieldType::Struct("UiTextHandle"), UiTextHandle),
            fmeta!(UiTextSubmit, len: SyncFieldType::U32, u32),
        ]
    });
    out.push(smeta! {
        name: "UiMenuSelect", ty: UiMenuSelect, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiMenuSelect", reg: None, ro: false, sparse: false,
        def: UiMenuSelect::default().to_pod_bytes(),
        fields: [
            fmeta!(UiMenuSelect, item_index: SyncFieldType::I32, i32),
            fmeta!(UiMenuSelect, item_id: SyncFieldType::U32, u32),
        ]
    });
    out.push(smeta! {
        name: "UiDialogClose", ty: UiDialogClose, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiDialogClose", reg: None, ro: false, sparse: false,
        def: UiDialogClose::default().to_pod_bytes(),
        fields: [fmeta!(UiDialogClose, reason: SyncFieldType::U8, u8)]
    });
    out.push(smeta! {
        name: "UiLazyMenuOpen", ty: UiLazyMenuOpen, kind: SyncItemKind::EventPayload, feat: "bevy_feathers",
        import: "kalpa_sync::UiLazyMenuOpen", reg: None, ro: false, sparse: false,
        def: UiLazyMenuOpen::default().to_pod_bytes(),
        fields: [fmeta!(UiLazyMenuOpen, menu_id: SyncFieldType::U32, u32)]
    });
}

/// Appends direct-linked `ui::*` and `ui_pool::*` leaf descriptors when `bevy_ui` is enabled.
#[cfg(feature = "bevy_ui")]
pub(crate) fn push_ui_leaf_fns(out: &mut Vec<SyncLeafFnMeta>) {
    use crate::ui::*;
    const P_F32: &[SyncLeafParamMeta] = &[SyncLeafParamMeta { type_name: "f32", mode: 0 }];
    const P_POOL_MUT: &[SyncLeafParamMeta] = &[SyncLeafParamMeta { type_name: "UiPool", mode: 2 }];
    const P_POOL_TEXT: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiTextHandle", mode: 0 },
    ];
    const P_POOL_TEXT_STR: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiTextHandle", mode: 0 },
        SyncLeafParamMeta { type_name: "InlineStr<128>", mode: 0 },
    ];
    const P_POOL_SLICE: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiSliceHandle", mode: 0 },
    ];
    const P_POOL_SLICE_OPT: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiSliceHandle", mode: 0 },
        SyncLeafParamMeta { type_name: "InlineStr<64>", mode: 0 },
    ];
    const P_POOL_SLICE_SWATCH: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiSliceHandle", mode: 0 },
        SyncLeafParamMeta { type_name: "vec4", mode: 0 },
    ];
    const P_POOL_SLICE_STOP: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiSliceHandle", mode: 0 },
        SyncLeafParamMeta { type_name: "UiGradientStop", mode: 0 },
    ];
    const P_POOL_SLICE_SHADOW: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiPool", mode: 2 },
        SyncLeafParamMeta { type_name: "UiSliceHandle", mode: 0 },
        SyncLeafParamMeta { type_name: "UiShadowSpec", mode: 0 },
    ];

    macro_rules! leaf {
        ($path:expr, $sym:expr, $fn:path, $params:expr, $ret:expr, $rust:expr) => {
            SyncLeafFnMeta {
                path: $path,
                symbol: $sym,
                ptr: || $fn as *const u8,
                params: $params,
                ret_type_name: $ret,
                rust_import_path: $rust,
                required_feature: "bevy_ui",
            }
        };
    }

    out.extend([
        leaf!("ui::auto", "kalpa_ui_auto", kalpa_ui_auto, &[], "UiVal", "kalpa_sync::ui::ui::auto"),
        leaf!("ui::px", "kalpa_ui_px", kalpa_ui_px, P_F32, "UiVal", "kalpa_sync::ui::ui::px"),
        leaf!("ui::pct", "kalpa_ui_pct", kalpa_ui_pct, P_F32, "UiVal", "kalpa_sync::ui::ui::pct"),
        leaf!("ui::vw", "kalpa_ui_vw", kalpa_ui_vw, P_F32, "UiVal", "kalpa_sync::ui::ui::vw"),
        leaf!("ui::vh", "kalpa_ui_vh", kalpa_ui_vh, P_F32, "UiVal", "kalpa_sync::ui::ui::vh"),
        leaf!("ui::vmin", "kalpa_ui_vmin", kalpa_ui_vmin, P_F32, "UiVal", "kalpa_sync::ui::ui::vmin"),
        leaf!("ui::vmax", "kalpa_ui_vmax", kalpa_ui_vmax, P_F32, "UiVal", "kalpa_sync::ui::ui::vmax"),
        leaf!("ui::em", "kalpa_ui_em", kalpa_ui_em, P_F32, "UiVal", "kalpa_sync::ui::ui::em"),
        leaf!("ui::rem", "kalpa_ui_rem", kalpa_ui_rem, P_F32, "UiVal", "kalpa_sync::ui::ui::rem"),
        leaf!("ui_pool::alloc_text", "kalpa_ui_pool_alloc_text", kalpa_ui_pool_alloc_text, P_POOL_MUT, "UiTextHandle", "kalpa_sync::ui::ui_pool::alloc_text"),
        leaf!("ui_pool::set_text", "kalpa_ui_pool_set_text", kalpa_ui_pool_set_text, P_POOL_TEXT_STR, "()", "kalpa_sync::ui::ui_pool::set_text"),
        leaf!("ui_pool::push_str", "kalpa_ui_pool_push_str", kalpa_ui_pool_push_str, P_POOL_TEXT_STR, "()", "kalpa_sync::ui::ui_pool::push_str"),
        leaf!("ui_pool::clear_text", "kalpa_ui_pool_clear_text", kalpa_ui_pool_clear_text, P_POOL_TEXT, "()", "kalpa_sync::ui::ui_pool::clear_text"),
        leaf!("ui_pool::free_text", "kalpa_ui_pool_free_text", kalpa_ui_pool_free_text, P_POOL_TEXT, "()", "kalpa_sync::ui::ui_pool::free_text"),
        leaf!("ui_pool::alloc_options", "kalpa_ui_pool_alloc_options", kalpa_ui_pool_alloc_options, P_POOL_MUT, "UiSliceHandle", "kalpa_sync::ui::ui_pool::alloc_options"),
        leaf!("ui_pool::push_option", "kalpa_ui_pool_push_option", kalpa_ui_pool_push_option, P_POOL_SLICE_OPT, "()", "kalpa_sync::ui::ui_pool::push_option"),
        leaf!("ui_pool::alloc_swatches", "kalpa_ui_pool_alloc_swatches", kalpa_ui_pool_alloc_swatches, P_POOL_MUT, "UiSliceHandle", "kalpa_sync::ui::ui_pool::alloc_swatches"),
        leaf!("ui_pool::push_swatch", "kalpa_ui_pool_push_swatch", kalpa_ui_pool_push_swatch, P_POOL_SLICE_SWATCH, "()", "kalpa_sync::ui::ui_pool::push_swatch"),
        leaf!("ui_pool::alloc_gradient_stops", "kalpa_ui_pool_alloc_gradient_stops", kalpa_ui_pool_alloc_gradient_stops, P_POOL_MUT, "UiSliceHandle", "kalpa_sync::ui::ui_pool::alloc_gradient_stops"),
        leaf!("ui_pool::push_gradient_stop", "kalpa_ui_pool_push_gradient_stop", kalpa_ui_pool_push_gradient_stop, P_POOL_SLICE_STOP, "()", "kalpa_sync::ui::ui_pool::push_gradient_stop"),
        leaf!("ui_pool::alloc_shadows", "kalpa_ui_pool_alloc_shadows", kalpa_ui_pool_alloc_shadows, P_POOL_MUT, "UiSliceHandle", "kalpa_sync::ui::ui_pool::alloc_shadows"),
        leaf!("ui_pool::push_shadow", "kalpa_ui_pool_push_shadow", kalpa_ui_pool_push_shadow, P_POOL_SLICE_SHADOW, "()", "kalpa_sync::ui::ui_pool::push_shadow"),
        leaf!("ui_pool::free_slice", "kalpa_ui_pool_free_slice", kalpa_ui_pool_free_slice, P_POOL_SLICE, "()", "kalpa_sync::ui::ui_pool::free_slice"),
    ]);
}

/// Appends direct-linked `feathers_theme::*` leaf descriptors when `bevy_feathers` is enabled.
#[cfg(feature = "bevy_feathers")]
pub(crate) fn push_feathers_leaf_fns(out: &mut Vec<SyncLeafFnMeta>) {
    use crate::feathers::{kalpa_feathers_theme_reset_token, kalpa_feathers_theme_set_token};
    const P_SET_TOKEN: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiTheme", mode: 2 },
        SyncLeafParamMeta { type_name: "InlineStr<48>", mode: 0 },
        SyncLeafParamMeta { type_name: "vec4", mode: 0 },
    ];
    const P_RESET_TOKEN: &[SyncLeafParamMeta] = &[
        SyncLeafParamMeta { type_name: "UiTheme", mode: 2 },
        SyncLeafParamMeta { type_name: "InlineStr<48>", mode: 0 },
    ];
    out.extend([
        SyncLeafFnMeta {
            path: "feathers_theme::set_token",
            symbol: "kalpa_feathers_theme_set_token",
            ptr: || kalpa_feathers_theme_set_token as *const u8,
            params: P_SET_TOKEN,
            ret_type_name: "()",
            rust_import_path: "kalpa_sync::feathers::theme::feathers_theme::set_token",
            required_feature: "bevy_feathers",
        },
        SyncLeafFnMeta {
            path: "feathers_theme::reset_token",
            symbol: "kalpa_feathers_theme_reset_token",
            ptr: || kalpa_feathers_theme_reset_token as *const u8,
            params: P_RESET_TOKEN,
            ret_type_name: "()",
            rust_import_path: "kalpa_sync::feathers::theme::feathers_theme::reset_token",
            required_feature: "bevy_feathers",
        },
    ]);
}

/// Appends disabled-feature hints when `bevy_ui` or `bevy_feathers` features are disabled.
#[allow(unused_variables, clippy::ptr_arg)]
pub(crate) fn push_disabled_ui_feathers_catalog(disabled: &mut Vec<(&'static str, &'static str)>) {
    #[cfg(not(feature = "bevy_ui"))]
    disabled.extend_from_slice(&[
        ("UiVal", "bevy_ui"),
        ("UiRectVal", "bevy_ui"),
        ("UiTextHandle", "bevy_ui"),
        ("UiSliceHandle", "bevy_ui"),
        ("UiGradientStop", "bevy_ui"),
        ("UiShadowSpec", "bevy_ui"),
        ("UiPool", "bevy_ui"),
        ("UiFocusState", "bevy_ui"),
        ("UiScaleConfig", "bevy_ui"),
        ("UiLayout", "bevy_ui"),
        ("UiBoxSpacing", "bevy_ui"),
        ("UiGridPlacement", "bevy_ui"),
        ("UiGridTemplate", "bevy_ui"),
        ("UiScroll", "bevy_ui"),
        ("UiZIndex", "bevy_ui"),
        ("UiTargetCam", "bevy_ui"),
        ("UiStyle", "bevy_ui"),
        ("UiBorderPerSide", "bevy_ui"),
        ("UiShadow", "bevy_ui"),
        ("UiGradient", "bevy_ui"),
        ("UiImageParams", "bevy_ui"),
        ("UiImageAsset", "bevy_ui"),
        ("UiViewport", "bevy_ui"),
        ("UiTextParams", "bevy_ui"),
        ("UiTextContent", "bevy_ui"),
        ("UiTextSpan", "bevy_ui"),
        ("UiShaderParams", "bevy_ui"),
        ("UiShaderAsset", "bevy_ui"),
        ("UiComputed", "bevy_ui"),
        ("UiCursorRel", "bevy_ui"),
        ("UiHovered", "bevy_ui"),
        ("UiPressed", "bevy_ui"),
        ("UiInteractionDisabled", "bevy_ui"),
        ("UiTabStop", "bevy_ui"),
        ("ui::auto", "bevy_ui"),
        ("ui::px", "bevy_ui"),
        ("ui::pct", "bevy_ui"),
        ("ui_pool::alloc_text", "bevy_ui"),
        ("ui_pool::set_text", "bevy_ui"),
    ]);

    #[cfg(not(feature = "bevy_feathers"))]
    disabled.extend_from_slice(&[
        ("FeathersTheme", "bevy_feathers"),
        ("UiTheme", "bevy_feathers"),
        ("UiThemeToken", "bevy_feathers"),
        ("UiSlot", "bevy_feathers"),
        ("UiPane", "bevy_feathers"),
        ("UiPaneHeader", "bevy_feathers"),
        ("UiPaneHeaderDivider", "bevy_feathers"),
        ("UiPaneBody", "bevy_feathers"),
        ("UiScrollArea", "bevy_feathers"),
        ("UiDockGroup", "bevy_feathers"),
        ("UiDockTab", "bevy_feathers"),
        ("UiSplitter", "bevy_feathers"),
        ("UiDialog", "bevy_feathers"),
        ("UiPopover", "bevy_feathers"),
        ("UiFlexRow", "bevy_feathers"),
        ("UiFlexColumn", "bevy_feathers"),
        ("UiLabel", "bevy_feathers"),
        ("UiBadge", "bevy_feathers"),
        ("UiDivider", "bevy_feathers"),
        ("UiProgressBar", "bevy_feathers"),
        ("UiSpinner", "bevy_feathers"),
        ("UiTooltip", "bevy_feathers"),
        ("UiIcon", "bevy_feathers"),
        ("UiButton", "bevy_feathers"),
        ("UiCheckbox", "bevy_feathers"),
        ("UiToggleSwitch", "bevy_feathers"),
        ("UiRadioGroup", "bevy_feathers"),
        ("UiRadioButton", "bevy_feathers"),
        ("UiSlider", "bevy_feathers"),
        ("UiColorSlider", "bevy_feathers"),
        ("UiColorPlane", "bevy_feathers"),
        ("UiColorSwatch", "bevy_feathers"),
        ("UiColorSwatchGrid", "bevy_feathers"),
        ("UiTextInput", "bevy_feathers"),
        ("UiNumberInput", "bevy_feathers"),
        ("UiSelect", "bevy_feathers"),
        ("UiMenuButton", "bevy_feathers"),
        ("UiMenuPopup", "bevy_feathers"),
        ("UiMenuItem", "bevy_feathers"),
        ("UiLazyMenu", "bevy_feathers"),
        ("UiListView", "bevy_feathers"),
        ("UiScrollbar", "bevy_feathers"),
        ("UiVirtualKeyboard", "bevy_feathers"),
        ("UiActivate", "bevy_feathers"),
        ("UiValueChange", "bevy_feathers"),
        ("UiValueCommit", "bevy_feathers"),
        ("UiCheckedChange", "bevy_feathers"),
        ("UiTextChange", "bevy_feathers"),
        ("UiTextSubmit", "bevy_feathers"),
        ("UiMenuSelect", "bevy_feathers"),
        ("UiDialogClose", "bevy_feathers"),
        ("UiLazyMenuOpen", "bevy_feathers"),
        ("feathers_theme::set_token", "bevy_feathers"),
        ("feathers_theme::reset_token", "bevy_feathers"),
    ]);
}
