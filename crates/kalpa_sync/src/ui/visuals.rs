//! Visual, image, gradient, shadow, viewport, and rich text POD components for `bevy_ui` (`0.20.1`).
#![forbid(unsafe_code)]

use bevy_asset::{AssetServer, Handle};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_math::Vec2;
use bevy_sprite::{BorderRect, TextureSlicer};
use bevy_text::{
    FontSize, Justify, LineBreak, LineHeight, TextColor, TextFont, TextLayout, TextSpan,
};
use bevy_ui::widget::{ImageNode, NodeImageMode, Text, ViewportNode};
use bevy_ui::{
    AngularColorStop, BackgroundColor, BackgroundGradient, BorderColor, BorderGradient, BoxShadow,
    ColorStop, ConicGradient, Gradient, InterpolationColorSpace, LinearGradient, Outline,
    RadialGradient, RadialGradientShape, ShadowStyle, UiPosition, Val,
};
use kalpa_abi::InlineStr;

use crate::linear_rgba_color;
use crate::sync_util::load_opt_asset;
use crate::ui::layout::UiVal;
use crate::ui::pool::{UiPool, UiSliceHandle, UiTextHandle};

/// Background, uniform border color, corner radii, and outline styling (`72 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiStyle {
    /// Linear RGBA background color (default transparent `[0.0; 4]`).
    pub bg_color: [f32; 4],
    /// Linear RGBA uniform border color (overridden per-side if [`UiBorderPerSide`] is present).
    pub border_color: [f32; 4],
    /// Corner radii in logical pixels `[top_left, top_right, bottom_right, bottom_left]`.
    pub border_radius: [f32; 4],
    /// Linear RGBA outline color (default transparent `[0.0; 4]`).
    pub outline_color: [f32; 4],
    /// Outline stroke width in logical pixels.
    pub outline_width: f32,
    /// Outline offset from node border edge in logical pixels.
    pub outline_offset: f32,
}

impl Default for UiStyle {
    fn default() -> Self {
        Self {
            bg_color: [0.0; 4],
            border_color: [0.0; 4],
            border_radius: [0.0; 4],
            outline_color: [0.0; 4],
            outline_width: 0.0,
            outline_offset: 0.0,
        }
    }
}

/// Optional per-side border colors overriding [`UiStyle::border_color`] (`64 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct UiBorderPerSide {
    /// Linear RGBA top border color.
    pub top: [f32; 4],
    /// Linear RGBA right border color.
    pub right: [f32; 4],
    /// Linear RGBA bottom border color.
    pub bottom: [f32; 4],
    /// Linear RGBA left border color.
    pub left: [f32; 4],
}

/// Drop shadow styling with optional [`UiPool`] multi-layer shadow slice (`56 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiShadow {
    /// Linear RGBA shadow color.
    pub color: [f32; 4],
    /// Horizontal shadow offset.
    pub x_offset: UiVal,
    /// Vertical shadow offset.
    pub y_offset: UiVal,
    /// Spread radius.
    pub spread: UiVal,
    /// Blur radius.
    pub blur: UiVal,
    /// Optional [`UiPool`] handle referencing additional [`crate::ui::pool::UiShadowSpec`] layers.
    pub extra_layers: UiSliceHandle,
    /// Explicit trailing alignment padding.
    pub _pad: u32,
}

impl Default for UiShadow {
    fn default() -> Self {
        Self {
            color: [0.0, 0.0, 0.0, 0.35],
            x_offset: UiVal::px(0.0),
            y_offset: UiVal::px(4.0),
            spread: UiVal::px(0.0),
            blur: UiVal::px(12.0),
            extra_layers: UiSliceHandle::NONE,
            _pad: 0,
        }
    }
}

/// Gradient fill or border styling (`56 B`, align `4`) synced to [`BackgroundGradient`] / [`BorderGradient`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiGradient {
    /// `0 = Linear`, `1 = Radial`, `2 = Conic`.
    pub kind: u8,
    /// Bevy [`InterpolationColorSpace`] discriminant (`0 = Oklaba .. 10 = OkhslaLong`).
    pub color_space: u8,
    /// `0 = BackgroundGradient`, `1 = BorderGradient`.
    pub target: u8,
    /// Radial end-shape (`0 = ClosestCorner, 1 = ClosestSide, 2 = FarthestSide, 3 = FarthestCorner`).
    pub radial_shape: u8,
    /// Gradient direction/start angle in radians.
    pub angle_rad: f32,
    /// Normalized anchor center (`[-0.5, 0.5]`) for radial and conic gradients.
    pub center: [f32; 2],
    /// Inline start stop RGBA (used when `stops_handle.id == 0`).
    pub start_color: [f32; 4],
    /// Inline end stop RGBA (used when `stops_handle.id == 0`).
    pub end_color: [f32; 4],
    /// Optional [`UiPool`] handle containing [`crate::ui::pool::UiGradientStop`] slices.
    pub stops_handle: UiSliceHandle,
    /// Optional inline stop cap when `stops_handle.id == 0` (`0` uses 2-stop `start_color -> end_color`).
    pub stop_count: u8,
    /// Explicit alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiGradient {
    fn default() -> Self {
        Self {
            kind: 0,
            color_space: 0,
            target: 0,
            radial_shape: 0,
            angle_rad: 0.0,
            center: [0.0, 0.0],
            start_color: [0.0; 4],
            end_color: [1.0; 4],
            stops_handle: UiSliceHandle::NONE,
            stop_count: 2,
            _pad: [0; 3],
        }
    }
}

/// Hot UI image parameters (`40 B`, align `4`) synced to [`ImageNode`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiImageParams {
    /// Linear RGBA image tint multiplier.
    pub tint: [f32; 4],
    /// Inset `[min_x, max_x, min_y, max_y]` in pixels for `mode == 2` (`Sliced`).
    pub slice_border: [f32; 4],
    /// Stretch threshold ratio for `mode == 3` (`Tiled`).
    pub stretch_value: f32,
    /// Non-zero mirrors the image horizontally.
    pub flip_x: u8,
    /// Non-zero mirrors the image vertically.
    pub flip_y: u8,
    /// `0 = Auto`, `1 = Stretch`, `2 = Sliced`, `3 = Tiled`.
    pub mode: u8,
    /// Explicit trailing alignment byte.
    pub _pad: u8,
}

impl Default for UiImageParams {
    fn default() -> Self {
        Self {
            tint: [1.0, 1.0, 1.0, 1.0],
            slice_border: [8.0, 8.0, 8.0, 8.0],
            stretch_value: 1.0,
            flip_x: 0,
            flip_y: 0,
            mode: 0,
            _pad: 0,
        }
    }
}

/// Cold UI image asset path (`136 B`, align `4`) paired with [`UiImageParams`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(summary_tick)]
pub struct UiImageAsset {
    /// Asset path to image texture.
    pub path: InlineStr<128>,
    /// Optional texture-atlas sprite index.
    pub atlas_index: u32,
}

/// Render-target camera viewport node (`8 B`, align `8`) synced to [`ViewportNode`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiViewport {
    /// Camera entity whose render target displays inside this UI node (`Entity::PLACEHOLDER` = none).
    pub camera: Entity,
}

impl Default for UiViewport {
    fn default() -> Self {
        Self {
            camera: Entity::PLACEHOLDER,
        }
    }
}

/// UI text typography parameters (`28 B`, align `4`) synced to [`TextColor`], [`TextFont`], and
/// [`TextLayout`]. Defaults to `FontSize::Rem(1.0)` when `is_px == 0`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiTextParams {
    /// Linear RGBA text color.
    pub color: [f32; 4],
    /// Font size magnitude (`rem` when `is_px == 0`, `px` when `is_px != 0`).
    pub font_size: f32,
    /// `0 = FontSize::Rem(font_size)`, non-zero = `FontSize::Px(font_size)`.
    pub is_px: u8,
    /// `0 = Left`, `1 = Center`, `2 = Right`, `3 = Justified`, `4 = Start`, `5 = End`.
    pub justify: u8,
    /// `0 = WordBoundary`, `1 = AnyCharacter`, `2 = WordOrCharacter`, `3 = NoWrap`.
    pub linebreak: u8,
    /// Explicit alignment padding.
    pub _pad: u8,
    /// Relative line-height multiplier when `> 0.0` (`0.0` keeps default).
    pub line_height: f32,
}

impl Default for UiTextParams {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 1.0],
            font_size: 1.0,
            is_px: 0,
            justify: 0,
            linebreak: 0,
            _pad: 0,
            line_height: 0.0,
        }
    }
}

/// Primary UI text node content (`140 B`, align `4`), reading either inline `text` or [`UiPool`] when
/// `pool_handle.id != 0`. Synced to [`Text`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiTextContent {
    /// Inline UTF-8 text (used when `pool_handle.id == 0`).
    pub text: InlineStr<128>,
    /// Optional [`UiPool`] text handle overriding inline `text` when non-null.
    pub pool_handle: UiTextHandle,
    /// Explicit trailing padding.
    pub _pad: u32,
}

/// Child UI text span content (`140 B`, align `4`), reading either inline `text` or [`UiPool`] when
/// `pool_handle.id != 0`. Synced to [`TextSpan`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiTextSpan {
    /// Inline UTF-8 span text (used when `pool_handle.id == 0`).
    pub text: InlineStr<128>,
    /// Optional [`UiPool`] text handle overriding inline `text` when non-null.
    pub pool_handle: UiTextHandle,
    /// Explicit trailing padding.
    pub _pad: u32,
}

const _: () = {
    assert!(core::mem::size_of::<UiStyle>() == 72);
    assert!(core::mem::align_of::<UiStyle>() == 4);
    assert!(core::mem::size_of::<UiBorderPerSide>() == 64);
    assert!(core::mem::align_of::<UiBorderPerSide>() == 4);
    assert!(core::mem::size_of::<UiShadow>() == 56);
    assert!(core::mem::align_of::<UiShadow>() == 4);
    assert!(core::mem::size_of::<UiGradient>() == 56);
    assert!(core::mem::align_of::<UiGradient>() == 4);
    assert!(core::mem::size_of::<UiImageParams>() == 40);
    assert!(core::mem::align_of::<UiImageParams>() == 4);
    assert!(core::mem::size_of::<UiImageAsset>() == 136);
    assert!(core::mem::align_of::<UiImageAsset>() == 4);
    assert!(core::mem::size_of::<UiViewport>() == 8);
    assert!(core::mem::align_of::<UiViewport>() == 8);
    assert!(core::mem::size_of::<UiTextParams>() == 28);
    assert!(core::mem::align_of::<UiTextParams>() == 4);
    assert!(core::mem::size_of::<UiTextContent>() == 140);
    assert!(core::mem::align_of::<UiTextContent>() == 4);
    assert!(core::mem::size_of::<UiTextSpan>() == 140);
    assert!(core::mem::align_of::<UiTextSpan>() == 4);
};

#[inline]
fn decode_color_space(v: u8) -> InterpolationColorSpace {
    match v {
        1 => InterpolationColorSpace::Oklcha,
        2 => InterpolationColorSpace::OklchaLong,
        3 => InterpolationColorSpace::Srgba,
        4 => InterpolationColorSpace::LinearRgba,
        5 => InterpolationColorSpace::Hsla,
        6 => InterpolationColorSpace::HslaLong,
        7 => InterpolationColorSpace::Hsva,
        8 => InterpolationColorSpace::HsvaLong,
        9 => InterpolationColorSpace::Okhsla,
        10 => InterpolationColorSpace::OkhslaLong,
        _ => InterpolationColorSpace::Oklaba,
    }
}

#[inline]
fn decode_justify(v: u8) -> Justify {
    match v {
        1 => Justify::Center,
        2 => Justify::Right,
        3 => Justify::Justified,
        4 => Justify::Start,
        5 => Justify::End,
        _ => Justify::Left,
    }
}

#[inline]
fn decode_linebreak(v: u8) -> LineBreak {
    match v {
        1 => LineBreak::AnyCharacter,
        2 => LineBreak::WordOrCharacter,
        3 => LineBreak::NoWrap,
        _ => LineBreak::WordBoundary,
    }
}

/// Synchronizes [`UiStyle`] and [`UiBorderPerSide`] into Bevy [`BackgroundColor`], [`BorderColor`],
/// and [`Outline`] (`Node::border_radius` is synced atomically by `layout::sync_ui_node`).
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_style(
    mut commands: Commands,
    mut query: Query<
        (
            Entity,
            Ref<UiStyle>,
            Option<Ref<UiBorderPerSide>>,
            Option<&mut BackgroundColor>,
            Option<&mut BorderColor>,
            Option<&mut Outline>,
        ),
        Or<(Changed<UiStyle>, Changed<UiBorderPerSide>)>,
    >,
) {
    for (e, style, per_side, bg_opt, bc_opt, out_opt) in &mut query {
        let bg = BackgroundColor(linear_rgba_color(style.bg_color));
        let border = if let Some(ps) = &per_side {
            BorderColor {
                top: linear_rgba_color(ps.top),
                right: linear_rgba_color(ps.right),
                bottom: linear_rgba_color(ps.bottom),
                left: linear_rgba_color(ps.left),
            }
        } else {
            BorderColor::all(linear_rgba_color(style.border_color))
        };
        let outline = Outline::new(
            Val::Px(style.outline_width.max(0.0)),
            Val::Px(style.outline_offset),
            linear_rgba_color(style.outline_color),
        );

        if bg_opt.is_some() && bc_opt.is_some() && out_opt.is_some() {
            if let Some(mut c) = bg_opt {
                c.set_if_neq(bg);
            }
            if let Some(mut c) = bc_opt {
                c.set_if_neq(border);
            }
            if let Some(mut c) = out_opt {
                c.set_if_neq(outline);
            }
        } else {
            commands.entity(e).insert((bg, border, outline));
        }
    }
}

/// Synchronizes [`UiBorderPerSide`] on entities without [`UiStyle`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_border_only(
    mut commands: Commands,
    mut query: Query<
        (Entity, Ref<UiBorderPerSide>, Option<&mut BorderColor>),
        (Without<UiStyle>, Changed<UiBorderPerSide>),
    >,
) {
    for (e, ps, bc_opt) in &mut query {
        let border = BorderColor {
            top: linear_rgba_color(ps.top),
            right: linear_rgba_color(ps.right),
            bottom: linear_rgba_color(ps.bottom),
            left: linear_rgba_color(ps.left),
        };
        if let Some(mut c) = bc_opt {
            c.set_if_neq(border);
        } else {
            commands.entity(e).insert(border);
        }
    }
}

/// Synchronizes [`UiShadow`] (including any [`UiPool`] extra shadow layers) into [`BoxShadow`].
pub(crate) fn sync_ui_shadow(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut query: Query<(Entity, Ref<UiShadow>, Option<&mut BoxShadow>)>,
) {
    let pool_changed = pool.is_changed();
    for (e, sh, bs_opt) in &mut query {
        if !sh.is_changed() && !(pool_changed && sh.extra_layers.id != 0) && bs_opt.is_some() {
            continue;
        }
        let mut layers = Vec::with_capacity(4);
        layers.push(ShadowStyle {
            color: linear_rgba_color(sh.color),
            x_offset: sh.x_offset.to_bevy(),
            y_offset: sh.y_offset.to_bevy(),
            spread_radius: sh.spread.to_bevy(),
            blur_radius: sh.blur.to_bevy(),
        });
        for extra in pool.get_shadows(sh.extra_layers) {
            layers.push(ShadowStyle {
                color: linear_rgba_color(extra.color),
                x_offset: extra.x_offset.to_bevy(),
                y_offset: extra.y_offset.to_bevy(),
                spread_radius: extra.spread_radius.to_bevy(),
                blur_radius: extra.blur_radius.to_bevy(),
            });
        }
        let box_shadow = BoxShadow(layers);
        if let Some(mut c) = bs_opt {
            c.set_if_neq(box_shadow);
        } else {
            commands.entity(e).insert(box_shadow);
        }
    }
}

/// Synchronizes [`UiGradient`] into [`BackgroundGradient`] or [`BorderGradient`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_gradient(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut query: Query<(
        Entity,
        Ref<UiGradient>,
        Option<&mut BackgroundGradient>,
        Option<&mut BorderGradient>,
    )>,
) {
    let pool_changed = pool.is_changed();
    for (e, g, bg_grad_opt, bd_grad_opt) in &mut query {
        let missing = if g.target == 1 {
            bd_grad_opt.is_none()
        } else {
            bg_grad_opt.is_none()
        };
        if !g.is_changed() && !(pool_changed && g.stops_handle.id != 0) && !missing {
            continue;
        }
        let space = decode_color_space(g.color_space);
        let pool_stops = pool.get_gradient_stops(g.stops_handle);

        let build_linear_stops = || -> Vec<ColorStop> {
            if !pool_stops.is_empty() {
                pool_stops
                    .iter()
                    .map(|s| {
                        let point = if s.point >= 0.0 && s.point.is_finite() {
                            Val::Percent(s.point * 100.0)
                        } else {
                            Val::Auto
                        };
                        ColorStop::new(linear_rgba_color(s.color), point)
                            .with_hint(if s.hint.is_finite() { s.hint } else { 0.5 })
                    })
                    .collect()
            } else {
                vec![
                    ColorStop::auto(linear_rgba_color(g.start_color)),
                    ColorStop::auto(linear_rgba_color(g.end_color)),
                ]
            }
        };

        let gradient: Gradient = match g.kind {
            1 => {
                let shape = match g.radial_shape {
                    1 => RadialGradientShape::ClosestSide,
                    2 => RadialGradientShape::FarthestSide,
                    3 => RadialGradientShape::FarthestCorner,
                    _ => RadialGradientShape::ClosestCorner,
                };
                RadialGradient::new(
                    UiPosition::anchor(Vec2::new(g.center[0], g.center[1])),
                    shape,
                    build_linear_stops(),
                )
                .in_color_space(space)
                .into()
            }
            2 => {
                let stops: Vec<AngularColorStop> = if !pool_stops.is_empty() {
                    pool_stops
                        .iter()
                        .map(|s| {
                            if s.point >= 0.0 && s.point.is_finite() {
                                AngularColorStop::new(
                                    linear_rgba_color(s.color),
                                    s.point * core::f32::consts::TAU,
                                )
                                .with_hint(s.hint)
                            } else {
                                AngularColorStop::auto(linear_rgba_color(s.color)).with_hint(s.hint)
                            }
                        })
                        .collect()
                } else {
                    vec![
                        AngularColorStop::auto(linear_rgba_color(g.start_color)),
                        AngularColorStop::auto(linear_rgba_color(g.end_color)),
                    ]
                };
                ConicGradient::new(
                    UiPosition::anchor(Vec2::new(g.center[0], g.center[1])),
                    stops,
                )
                .with_start(g.angle_rad)
                .in_color_space(space)
                .into()
            }
            _ => LinearGradient::new(g.angle_rad, build_linear_stops())
                .in_color_space(space)
                .into(),
        };

        if g.target == 1 {
            let next = BorderGradient(vec![gradient]);
            if let Some(mut c) = bd_grad_opt {
                c.set_if_neq(next);
            } else {
                commands.entity(e).insert(next);
            }
        } else {
            let next = BackgroundGradient(vec![gradient]);
            if let Some(mut c) = bg_grad_opt {
                c.set_if_neq(next);
            } else {
                commands.entity(e).insert(next);
            }
        }
    }
}

/// Synchronizes [`UiImageParams`] and [`UiImageAsset`] into Bevy [`ImageNode`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_image(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    mut query: Query<
        (
            Entity,
            Option<Ref<UiImageParams>>,
            Option<Ref<UiImageAsset>>,
            Option<&mut ImageNode>,
        ),
        Or<(Changed<UiImageParams>, Changed<UiImageAsset>)>,
    >,
) {
    let srv = server.as_deref();
    for (e, params_opt, asset_opt, img_opt) in &mut query {
        let p = params_opt.map(|r| *r).unwrap_or_default();
        let asset_changed = asset_opt.as_ref().is_some_and(|a| a.is_changed());
        let mut node = if let Some(existing) = img_opt.as_ref() {
            (**existing).clone()
        } else {
            ImageNode::default()
        };
        node.color = linear_rgba_color(p.tint);
        node.flip_x = p.flip_x != 0;
        node.flip_y = p.flip_y != 0;
        node.image_mode = match p.mode {
            1 => NodeImageMode::Stretch,
            2 => NodeImageMode::Sliced(TextureSlicer {
                border: BorderRect::from(p.slice_border),
                ..Default::default()
            }),
            3 => NodeImageMode::Tiled {
                tile_x: true,
                tile_y: true,
                stretch_value: if p.stretch_value > 0.001 && p.stretch_value.is_finite() {
                    p.stretch_value
                } else {
                    1.0
                },
            },
            _ => NodeImageMode::Auto,
        };
        if asset_changed || img_opt.is_none() {
            if let Some(asset) = asset_opt.as_deref()
                && !asset.path.as_str().is_empty()
            {
                if let Some(handle) = load_opt_asset::<Image>(srv, &asset.path) {
                    node.image = handle;
                }
            } else if img_opt.is_none() && p.tint != [1.0, 1.0, 1.0, 1.0] {
                node.image = Handle::<Image>::default();
            }
        }
        if let Some(mut c) = img_opt {
            *c = node;
        } else {
            commands.entity(e).insert(node);
        }
    }
}

/// Synchronizes [`UiViewport`] into Bevy [`ViewportNode`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_viewport(
    mut commands: Commands,
    mut query: Query<(Entity, Ref<UiViewport>, Option<&mut ViewportNode>), Changed<UiViewport>>,
) {
    for (e, vp, node_opt) in &mut query {
        let cam = (vp.camera != Entity::PLACEHOLDER && vp.camera.to_bits() != 0).then_some(vp.camera);
        if let Some(mut node) = node_opt {
            if node.camera != cam {
                node.camera = cam;
            }
        } else {
            commands.entity(e).insert(ViewportNode { camera: cam });
        }
    }
}

/// Synchronizes [`UiTextParams`] into Bevy [`TextColor`], [`TextFont`], [`TextLayout`], and
/// [`LineHeight`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_text_params(
    mut commands: Commands,
    mut query: Query<
        (
            Entity,
            Ref<UiTextParams>,
            Option<&mut TextColor>,
            Option<&mut TextFont>,
            Option<&mut TextLayout>,
            Option<&mut LineHeight>,
        ),
        Changed<UiTextParams>,
    >,
) {
    for (e, tp, tc_opt, tf_opt, tl_opt, lh_opt) in &mut query {
        let color = TextColor(linear_rgba_color(tp.color));
        let font_size = if tp.font_size.is_finite() && tp.font_size > 0.0 {
            tp.font_size
        } else {
            1.0
        };
        let bevy_size = if tp.is_px != 0 {
            FontSize::Px(font_size)
        } else {
            FontSize::Rem(font_size)
        };
        let layout = TextLayout::new(decode_justify(tp.justify), decode_linebreak(tp.linebreak));
        let line_height = if tp.line_height.is_finite() && tp.line_height > 0.0 {
            Some(LineHeight::RelativeToFont(tp.line_height))
        } else {
            None
        };

        if let Some(mut tc) = tc_opt {
            tc.set_if_neq(color);
        } else {
            commands.entity(e).insert(color);
        }
        if let Some(mut tf) = tf_opt {
            if tf.font_size != bevy_size {
                tf.font_size = bevy_size;
            }
        } else {
            commands
                .entity(e)
                .insert(TextFont::from_font_size(bevy_size));
        }
        if let Some(mut tl) = tl_opt {
            if tl.justify != layout.justify || tl.linebreak != layout.linebreak {
                *tl = layout;
            }
        } else {
            commands.entity(e).insert(layout);
        }
        if let Some(lh) = line_height {
            if let Some(mut existing) = lh_opt {
                if *existing != lh {
                    *existing = lh;
                }
            } else {
                commands.entity(e).insert(lh);
            }
        }
    }
}

/// Synchronizes [`UiTextContent`] (preferring [`UiPool`] string when `pool_handle.id != 0`) into [`Text`].
pub(crate) fn sync_ui_text_content(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut query: Query<(Entity, Ref<UiTextContent>, Option<&mut Text>)>,
) {
    let pool_changed = pool.is_changed();
    for (e, content, text_opt) in &mut query {
        if !content.is_changed()
            && !(pool_changed && content.pool_handle.id != 0)
            && text_opt.is_some()
        {
            continue;
        }
        let resolved = if content.pool_handle.id != 0 {
            pool.get_text(content.pool_handle)
                .unwrap_or_else(|| content.text.as_str())
        } else {
            content.text.as_str()
        };
        if let Some(mut txt) = text_opt {
            if txt.0 != resolved {
                txt.0.clear();
                txt.0.push_str(resolved);
            }
        } else {
            commands.entity(e).insert(Text::new(resolved));
        }
    }
}

/// Synchronizes [`UiTextSpan`] (preferring [`UiPool`] string when `pool_handle.id != 0`) into [`TextSpan`].
pub(crate) fn sync_ui_text_span(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut query: Query<(Entity, Ref<UiTextSpan>, Option<&mut TextSpan>)>,
) {
    let pool_changed = pool.is_changed();
    for (e, span, text_opt) in &mut query {
        if !span.is_changed()
            && !(pool_changed && span.pool_handle.id != 0)
            && text_opt.is_some()
        {
            continue;
        }
        let resolved = if span.pool_handle.id != 0 {
            pool.get_text(span.pool_handle)
                .unwrap_or_else(|| span.text.as_str())
        } else {
            span.text.as_str()
        };
        if let Some(mut txt) = text_opt {
            if txt.0 != resolved {
                txt.0.clear();
                txt.0.push_str(resolved);
            }
        } else {
            commands.entity(e).insert(TextSpan::new(resolved));
        }
    }
}
