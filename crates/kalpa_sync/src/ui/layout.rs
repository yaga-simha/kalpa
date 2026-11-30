//! Taffy Flexbox & CSS Grid layout POD components (`UiVal`, `UiRectVal`, hot `UiLayout`,
//! optional `UiBoxSpacing`, `UiGridPlacement`, cold `UiGridTemplate`, `UiScroll`, `UiZIndex`,
//! `UiTargetCam`, `UiScaleConfig`).
#![forbid(unsafe_code)]

use bevy_ecs::prelude::*;
use bevy_math::Vec2;
use bevy_ui::{
    AlignContent, AlignItems, AlignSelf, BoxSizing, Display, FlexDirection, FlexWrap,
    GlobalZIndex, GridAutoFlow, GridPlacement, GridTrack, GridTrackRepetition, InlineDirection,
    JustifyContent, JustifyItems, JustifySelf, MaxTrackSizingFunction, MinTrackSizingFunction,
    Node, Overflow, OverflowAxis, OverflowClipMargin, PositionType, RepeatedGridTrack,
    ScrollPosition, UiRect, UiScale, UiTargetCamera, Val, VisualBox, ZIndex,
};
use kalpa_abi::InlineStr;

/// CSS length/percentage/viewport unit value (`8 B`, align `4`) covering all 9 Bevy [`Val`] variants.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct UiVal {
    /// Unit discriminant: `0=Auto, 1=Px, 2=Percent, 3=Vw, 4=Vh, 5=VMin, 6=VMax, 7=Em, 8=Rem`.
    pub unit: u8,
    /// Explicit alignment padding.
    pub _pad: [u8; 3],
    /// Scalar magnitude (ignored when `unit == 0`).
    pub value: f32,
}

impl UiVal {
    /// Automatic CSS sizing (`Val::Auto`).
    pub const AUTO: Self = Self {
        unit: 0,
        _pad: [0; 3],
        value: 0.0,
    };

    /// Logical pixels (`Val::Px`).
    #[inline]
    pub const fn px(value: f32) -> Self {
        Self {
            unit: 1,
            _pad: [0; 3],
            value,
        }
    }

    /// Percentage (`Val::Percent`).
    #[inline]
    pub const fn pct(value: f32) -> Self {
        Self {
            unit: 2,
            _pad: [0; 3],
            value,
        }
    }

    /// Viewport width percentage (`Val::Vw`).
    #[inline]
    pub const fn vw(value: f32) -> Self {
        Self {
            unit: 3,
            _pad: [0; 3],
            value,
        }
    }

    /// Viewport height percentage (`Val::Vh`).
    #[inline]
    pub const fn vh(value: f32) -> Self {
        Self {
            unit: 4,
            _pad: [0; 3],
            value,
        }
    }

    /// Viewport minimum dimension percentage (`Val::VMin`).
    #[inline]
    pub const fn vmin(value: f32) -> Self {
        Self {
            unit: 5,
            _pad: [0; 3],
            value,
        }
    }

    /// Viewport maximum dimension percentage (`Val::VMax`).
    #[inline]
    pub const fn vmax(value: f32) -> Self {
        Self {
            unit: 6,
            _pad: [0; 3],
            value,
        }
    }

    /// Font-relative `em` (`Val::Em`).
    #[inline]
    pub const fn em(value: f32) -> Self {
        Self {
            unit: 7,
            _pad: [0; 3],
            value,
        }
    }

    /// Root-font-relative `rem` (`Val::Rem`).
    #[inline]
    pub const fn rem(value: f32) -> Self {
        Self {
            unit: 8,
            _pad: [0; 3],
            value,
        }
    }

    /// Converts into Bevy's [`Val`].
    #[inline]
    pub fn to_bevy(self) -> Val {
        let v = if self.value.is_finite() {
            self.value
        } else {
            0.0
        };
        match self.unit {
            1 => Val::Px(v),
            2 => Val::Percent(v),
            3 => Val::Vw(v),
            4 => Val::Vh(v),
            5 => Val::VMin(v),
            6 => Val::VMax(v),
            7 => Val::Em(v),
            8 => Val::Rem(v),
            _ => Val::Auto,
        }
    }
}

/// 4-edge [`UiVal`] rectangle (`32 B`, align `4`) corresponding to Bevy [`UiRect`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct UiRectVal {
    /// Left edge value.
    pub left: UiVal,
    /// Right edge value.
    pub right: UiVal,
    /// Top edge value.
    pub top: UiVal,
    /// Bottom edge value.
    pub bottom: UiVal,
}

impl UiRectVal {
    /// Converts into Bevy's [`UiRect`].
    #[inline]
    pub fn to_bevy(self) -> UiRect {
        UiRect {
            left: self.left.to_bevy(),
            right: self.right.to_bevy(),
            top: self.top.to_bevy(),
            bottom: self.bottom.to_bevy(),
        }
    }
}

/// Hot flexbox/grid/sizing layout component (`128 B`, 2 cache lines, align `4`) synchronized with
/// Bevy [`Node`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub struct UiLayout {
    /// Node width.
    pub width: UiVal,
    /// Node height.
    pub height: UiVal,
    /// Minimum width constraint.
    pub min_width: UiVal,
    /// Minimum height constraint.
    pub min_height: UiVal,
    /// Maximum width constraint.
    pub max_width: UiVal,
    /// Maximum height constraint.
    pub max_height: UiVal,
    /// Flex basis size.
    pub flex_basis: UiVal,
    /// Gap between grid/flex rows.
    pub row_gap: UiVal,
    /// Gap between grid/flex columns.
    pub column_gap: UiVal,
    /// Optional aspect ratio (`width / height`); values `<= 0.0` disable constraint.
    pub aspect_ratio: f32,
    /// Flex grow factor.
    pub flex_grow: f32,
    /// Flex shrink factor (default `1.0`).
    pub flex_shrink: f32,
    /// Clip-margin inset outside the border box.
    pub overflow_clip_margin: f32,
    /// Scrollbar gutter width in pixels.
    pub scrollbar_width: f32,
    /// `0=Flex, 1=Grid, 2=None, 3=Block`.
    pub display: u8,
    /// `0=Relative, 1=Absolute`.
    pub position_type: u8,
    /// `0=Row, 1=Column, 2=RowReverse, 3=ColumnReverse`.
    pub flex_direction: u8,
    /// `0=NoWrap, 1=Wrap, 2=WrapReverse`.
    pub flex_wrap: u8,
    /// `0=Default, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Baseline, 7=Stretch`.
    pub align_items: u8,
    /// `0=Auto, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Baseline, 7=Stretch`.
    pub align_self: u8,
    /// `0=Default, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Stretch, 7=SpaceBetween, 8=SpaceEvenly, 9=SpaceAround`.
    pub align_content: u8,
    /// `0=Default, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Baseline, 7=Stretch`.
    pub justify_items: u8,
    /// `0=Auto, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Baseline, 7=Stretch`.
    pub justify_self: u8,
    /// `0=Default, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Stretch, 7=SpaceBetween, 8=SpaceEvenly, 9=SpaceAround`.
    pub justify_content: u8,
    /// `0=Visible, 1=Clip, 2=Hidden, 3=Scroll`.
    pub overflow_x: u8,
    /// `0=Visible, 1=Clip, 2=Hidden, 3=Scroll`.
    pub overflow_y: u8,
    /// `0=PaddingBox, 1=ContentBox, 2=BorderBox`.
    pub overflow_clip_box: u8,
    /// `0=BorderBox, 1=ContentBox`.
    pub box_sizing: u8,
    /// `0=Ltr, 1=Rtl`.
    pub direction: u8,
    /// Explicit trailing alignment byte.
    pub _pad0: u8,
    /// Reserved zero-initialized slots keeping exact `128 B` layout.
    pub _reserved: [f32; 5],
}

impl Default for UiLayout {
    fn default() -> Self {
        Self {
            width: UiVal::AUTO,
            height: UiVal::AUTO,
            min_width: UiVal::AUTO,
            min_height: UiVal::AUTO,
            max_width: UiVal::AUTO,
            max_height: UiVal::AUTO,
            flex_basis: UiVal::AUTO,
            row_gap: UiVal::AUTO,
            column_gap: UiVal::AUTO,
            aspect_ratio: 0.0,
            flex_grow: 0.0,
            flex_shrink: 1.0,
            overflow_clip_margin: 0.0,
            scrollbar_width: 0.0,
            display: 0,
            position_type: 0,
            flex_direction: 0,
            flex_wrap: 0,
            align_items: 0,
            align_self: 0,
            align_content: 0,
            justify_items: 0,
            justify_self: 0,
            justify_content: 0,
            overflow_x: 0,
            overflow_y: 0,
            overflow_clip_box: 0,
            box_sizing: 0,
            direction: 0,
            _pad0: 0,
            _reserved: [0.0; 5],
        }
    }
}

/// Optional box-model spacing component (`128 B`, 2 cache lines, align `4`) synchronized with
/// [`Node::margin`], [`Node::padding`], [`Node::border`], and [`Node::left`]/`right`/`top`/`bottom`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct UiBoxSpacing {
    /// Outer node margin rect.
    pub margin: UiRectVal,
    /// Inner node padding rect.
    pub padding: UiRectVal,
    /// Border thickness rect.
    pub border: UiRectVal,
    /// Position offset rect (`left`/`right`/`top`/`bottom`).
    pub inset: UiRectVal,
}

/// Grid item placement component (`32 B`, align `4`) synchronized with [`Node::grid_row`],
/// [`Node::grid_column`], and [`Node::grid_auto_flow`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
pub struct UiGridPlacement {
    /// 1-based grid row start (`0` = automatic).
    pub row_start: i16,
    /// Row span (`>= 1`, default `1`).
    pub row_span: u16,
    /// 1-based grid row end (`0` = unset).
    pub row_end: i16,
    /// 1-based grid column start (`0` = automatic).
    pub col_start: i16,
    /// Column span (`>= 1`, default `1`).
    pub col_span: u16,
    /// 1-based grid column end (`0` = unset).
    pub col_end: i16,
    /// `0=Row, 1=Column, 2=RowDense, 3=ColumnDense`.
    pub auto_flow: u8,
    /// Explicit alignment padding.
    pub _pad0: [u8; 3],
    /// Reserved zero-initialized slots keeping `32 B` layout.
    pub _reserved: [u32; 4],
}

impl Default for UiGridPlacement {
    fn default() -> Self {
        Self {
            row_start: 0,
            row_span: 1,
            row_end: 0,
            col_start: 0,
            col_span: 1,
            col_end: 0,
            auto_flow: 0,
            _pad0: [0; 3],
            _reserved: [0; 4],
        }
    }
}

/// Cold CSS Grid track definition (`264 B`, align `4`) parsed into Bevy `grid_template_columns` /
/// `grid_template_rows` (`"220px 1fr auto repeat(3, minmax(48px, 1fr))"`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UiGridTemplate {
    /// CSS grid column track list string.
    pub cols: InlineStr<128>,
    /// CSS grid row track list string.
    pub rows: InlineStr<128>,
}

/// Bidirectional scroll-offset POD component (`8 B`, align `4`) synced with Bevy [`ScrollPosition`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct UiScroll {
    /// Horizontal scroll offset in pixels.
    pub x: f32,
    /// Vertical scroll offset in pixels.
    pub y: f32,
}

/// POD stacking order component (`8 B`, align `4`) synced with Bevy [`ZIndex`] / [`GlobalZIndex`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UiZIndex {
    /// Integer stacking index.
    pub value: i32,
    /// `0 = ZIndex(local)`, non-zero = `GlobalZIndex`.
    pub global: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 3],
}

/// POD camera target component (`8 B`, align `8`) synced with Bevy [`UiTargetCamera`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
pub struct UiTargetCam {
    /// Target camera entity (`Entity::PLACEHOLDER` clears override).
    pub camera: Entity,
}

impl Default for UiTargetCam {
    fn default() -> Self {
        Self {
            camera: Entity::PLACEHOLDER,
        }
    }
}

/// Global UI scale resource (`4 B`, align `4`) synced with Bevy [`UiScale`].
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, PartialEq)]
pub struct UiScaleConfig {
    /// Global UI scale factor (default `1.0`).
    pub scale: f32,
}

impl Default for UiScaleConfig {
    fn default() -> Self {
        Self { scale: 1.0 }
    }
}

const _: () = {
    assert!(core::mem::size_of::<UiVal>() == 8);
    assert!(core::mem::align_of::<UiVal>() == 4);
    assert!(core::mem::size_of::<UiRectVal>() == 32);
    assert!(core::mem::align_of::<UiRectVal>() == 4);
    assert!(core::mem::size_of::<UiLayout>() == 128);
    assert!(core::mem::align_of::<UiLayout>() == 4);
    assert!(core::mem::size_of::<UiBoxSpacing>() == 128);
    assert!(core::mem::align_of::<UiBoxSpacing>() == 4);
    assert!(core::mem::size_of::<UiGridPlacement>() == 32);
    assert!(core::mem::align_of::<UiGridPlacement>() == 4);
    assert!(core::mem::size_of::<UiGridTemplate>() == 264);
    assert!(core::mem::align_of::<UiGridTemplate>() == 4);
    assert!(core::mem::size_of::<UiScroll>() == 8);
    assert!(core::mem::align_of::<UiScroll>() == 4);
    assert!(core::mem::size_of::<UiZIndex>() == 8);
    assert!(core::mem::align_of::<UiZIndex>() == 4);
    assert!(core::mem::size_of::<UiTargetCam>() == 8);
    assert!(core::mem::align_of::<UiTargetCam>() == 8);
    assert!(core::mem::size_of::<UiScaleConfig>() == 4);
    assert!(core::mem::align_of::<UiScaleConfig>() == 4);
};

/// Safe Rust [`UiVal`] constructors for graduated `transpile_rust` modules (`kalpa_sync::ui::ui::*`).
#[allow(missing_docs)]
pub mod ui {
    use super::UiVal;

    #[inline]
    pub const fn auto() -> UiVal {
        UiVal::AUTO
    }
    #[inline]
    pub const fn px(v: f32) -> UiVal {
        UiVal::px(v)
    }
    #[inline]
    pub const fn pct(v: f32) -> UiVal {
        UiVal::pct(v)
    }
    #[inline]
    pub const fn vw(v: f32) -> UiVal {
        UiVal::vw(v)
    }
    #[inline]
    pub const fn vh(v: f32) -> UiVal {
        UiVal::vh(v)
    }
    #[inline]
    pub const fn vmin(v: f32) -> UiVal {
        UiVal::vmin(v)
    }
    #[inline]
    pub const fn vmax(v: f32) -> UiVal {
        UiVal::vmax(v)
    }
    #[inline]
    pub const fn em(v: f32) -> UiVal {
        UiVal::em(v)
    }
    #[inline]
    pub const fn rem(v: f32) -> UiVal {
        UiVal::rem(v)
    }
}

/// C-ABI direct-linked leaf: `ui::auto() -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_auto(out: &mut UiVal) {
    *out = UiVal::AUTO;
}
/// C-ABI direct-linked leaf: `ui::px(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_px(v: f32, out: &mut UiVal) {
    *out = UiVal::px(v);
}
/// C-ABI direct-linked leaf: `ui::pct(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pct(v: f32, out: &mut UiVal) {
    *out = UiVal::pct(v);
}
/// C-ABI direct-linked leaf: `ui::vw(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_vw(v: f32, out: &mut UiVal) {
    *out = UiVal::vw(v);
}
/// C-ABI direct-linked leaf: `ui::vh(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_vh(v: f32, out: &mut UiVal) {
    *out = UiVal::vh(v);
}
/// C-ABI direct-linked leaf: `ui::vmin(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_vmin(v: f32, out: &mut UiVal) {
    *out = UiVal::vmin(v);
}
/// C-ABI direct-linked leaf: `ui::vmax(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_vmax(v: f32, out: &mut UiVal) {
    *out = UiVal::vmax(v);
}
/// C-ABI direct-linked leaf: `ui::em(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_em(v: f32, out: &mut UiVal) {
    *out = UiVal::em(v);
}
/// C-ABI direct-linked leaf: `ui::rem(f32) -> UiVal`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_rem(v: f32, out: &mut UiVal) {
    *out = UiVal::rem(v);
}

#[inline]
fn decode_align_items(v: u8) -> AlignItems {
    match v {
        1 => AlignItems::Start,
        2 => AlignItems::End,
        3 => AlignItems::FlexStart,
        4 => AlignItems::FlexEnd,
        5 => AlignItems::Center,
        6 => AlignItems::Baseline,
        7 => AlignItems::Stretch,
        _ => AlignItems::Default,
    }
}

#[inline]
fn decode_align_self(v: u8) -> AlignSelf {
    match v {
        1 => AlignSelf::Start,
        2 => AlignSelf::End,
        3 => AlignSelf::FlexStart,
        4 => AlignSelf::FlexEnd,
        5 => AlignSelf::Center,
        6 => AlignSelf::Baseline,
        7 => AlignSelf::Stretch,
        _ => AlignSelf::Auto,
    }
}

#[inline]
fn decode_align_content(v: u8) -> AlignContent {
    match v {
        1 => AlignContent::Start,
        2 => AlignContent::End,
        3 => AlignContent::FlexStart,
        4 => AlignContent::FlexEnd,
        5 => AlignContent::Center,
        6 => AlignContent::Stretch,
        7 => AlignContent::SpaceBetween,
        8 => AlignContent::SpaceEvenly,
        9 => AlignContent::SpaceAround,
        _ => AlignContent::Default,
    }
}

#[inline]
fn decode_justify_items(v: u8) -> JustifyItems {
    match v {
        1 => JustifyItems::Start,
        2 => JustifyItems::End,
        3 => JustifyItems::Center,
        4 => JustifyItems::Baseline,
        5 => JustifyItems::Stretch,
        _ => JustifyItems::Default,
    }
}

#[inline]
fn decode_justify_self(v: u8) -> JustifySelf {
    match v {
        1 => JustifySelf::Start,
        2 => JustifySelf::End,
        3 => JustifySelf::Center,
        4 => JustifySelf::Baseline,
        5 => JustifySelf::Stretch,
        _ => JustifySelf::Auto,
    }
}

#[inline]
fn decode_justify_content(v: u8) -> JustifyContent {
    match v {
        1 => JustifyContent::Start,
        2 => JustifyContent::End,
        3 => JustifyContent::FlexStart,
        4 => JustifyContent::FlexEnd,
        5 => JustifyContent::Center,
        6 => JustifyContent::Stretch,
        7 => JustifyContent::SpaceBetween,
        8 => JustifyContent::SpaceEvenly,
        9 => JustifyContent::SpaceAround,
        _ => JustifyContent::Default,
    }
}

#[inline]
fn decode_overflow_axis(v: u8) -> OverflowAxis {
    match v {
        1 => OverflowAxis::Clip,
        2 => OverflowAxis::Hidden,
        3 => OverflowAxis::Scroll,
        _ => OverflowAxis::Visible,
    }
}

fn apply_layout_to_node(layout: &UiLayout, node: &mut Node) {
    node.display = match layout.display {
        1 => Display::Grid,
        2 => Display::None,
        3 => Display::Block,
        _ => Display::Flex,
    };
    node.position_type = match layout.position_type {
        1 => PositionType::Absolute,
        _ => PositionType::Relative,
    };
    node.flex_direction = match layout.flex_direction {
        1 => FlexDirection::Column,
        2 => FlexDirection::RowReverse,
        3 => FlexDirection::ColumnReverse,
        _ => FlexDirection::Row,
    };
    node.flex_wrap = match layout.flex_wrap {
        1 => FlexWrap::Wrap,
        2 => FlexWrap::WrapReverse,
        _ => FlexWrap::NoWrap,
    };
    node.align_items = decode_align_items(layout.align_items);
    node.align_self = decode_align_self(layout.align_self);
    node.align_content = decode_align_content(layout.align_content);
    node.justify_items = decode_justify_items(layout.justify_items);
    node.justify_self = decode_justify_self(layout.justify_self);
    node.justify_content = decode_justify_content(layout.justify_content);
    node.width = layout.width.to_bevy();
    node.height = layout.height.to_bevy();
    node.min_width = layout.min_width.to_bevy();
    node.min_height = layout.min_height.to_bevy();
    node.max_width = layout.max_width.to_bevy();
    node.max_height = layout.max_height.to_bevy();
    node.aspect_ratio = (layout.aspect_ratio.is_finite() && layout.aspect_ratio > 0.0)
        .then_some(layout.aspect_ratio);
    node.flex_grow = if layout.flex_grow.is_finite() {
        layout.flex_grow
    } else {
        0.0
    };
    node.flex_shrink = if layout.flex_shrink.is_finite() {
        layout.flex_shrink
    } else {
        1.0
    };
    node.flex_basis = layout.flex_basis.to_bevy();
    node.row_gap = layout.row_gap.to_bevy();
    node.column_gap = layout.column_gap.to_bevy();
    node.overflow = Overflow {
        x: decode_overflow_axis(layout.overflow_x),
        y: decode_overflow_axis(layout.overflow_y),
    };
    node.overflow_clip_margin = OverflowClipMargin {
        visual_box: match layout.overflow_clip_box {
            1 => VisualBox::ContentBox,
            2 => VisualBox::BorderBox,
            _ => VisualBox::PaddingBox,
        },
        margin: if layout.overflow_clip_margin.is_finite() && layout.overflow_clip_margin >= 0.0 {
            layout.overflow_clip_margin
        } else {
            0.0
        },
    };
    node.scrollbar_width = if layout.scrollbar_width.is_finite() && layout.scrollbar_width >= 0.0 {
        layout.scrollbar_width
    } else {
        0.0
    };
    node.box_sizing = match layout.box_sizing {
        1 => BoxSizing::ContentBox,
        _ => BoxSizing::BorderBox,
    };
    node.direction = match layout.direction {
        1 => InlineDirection::Rtl,
        _ => InlineDirection::Ltr,
    };
}

/// Unified `Node` synchronization merging [`UiLayout`], [`UiBoxSpacing`], [`UiGridPlacement`],
/// [`UiGridTemplate`], and [`crate::ui::visuals::UiStyle`]'s `border_radius` without command
/// overwrite races.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_node(
    mut commands: Commands,
    mut q: Query<
        (
            Entity,
            Option<Ref<UiLayout>>,
            Option<Ref<UiBoxSpacing>>,
            Option<Ref<UiGridPlacement>>,
            Option<Ref<UiGridTemplate>>,
            Option<Ref<crate::ui::visuals::UiStyle>>,
            Option<&mut Node>,
        ),
        Or<(
            Changed<UiLayout>,
            Changed<UiBoxSpacing>,
            Changed<UiGridPlacement>,
            Changed<UiGridTemplate>,
            Changed<crate::ui::visuals::UiStyle>,
        )>,
    >,
) {
    use bevy_ui::{BorderRadius, CornerRadius};

    for (ent, layout, spacing, gp, tpl, style, existing) in &mut q {
        let missing = existing.is_none();
        let mut node = match existing {
            Some(ref n) => (**n).clone(),
            None => Node::default(),
        };
        if let Some(l) = &layout
            && (missing || l.is_changed())
        {
            apply_layout_to_node(l, &mut node);
        }
        if let Some(s) = &spacing
            && (missing || s.is_changed())
        {
            apply_spacing_to_node(s, &mut node);
        }
        if let Some(g) = &gp
            && (missing || g.is_changed())
        {
            apply_grid_placement_to_node(g, &mut node);
        }
        if let Some(t) = &tpl
            && (missing || t.is_changed())
        {
            node.grid_template_columns = if t.cols.as_str().is_empty() {
                Vec::new()
            } else {
                parse_css_grid_tracks(t.cols.as_str())
            };
            node.grid_template_rows = if t.rows.as_str().is_empty() {
                Vec::new()
            } else {
                parse_css_grid_tracks(t.rows.as_str())
            };
        }
        if let Some(st) = &style
            && (missing || st.is_changed())
        {
            node.border_radius = BorderRadius::new(
                CornerRadius::circular(Val::Px(st.border_radius[0].max(0.0))),
                CornerRadius::circular(Val::Px(st.border_radius[1].max(0.0))),
                CornerRadius::circular(Val::Px(st.border_radius[2].max(0.0))),
                CornerRadius::circular(Val::Px(st.border_radius[3].max(0.0))),
            );
        }
        if let Some(mut dst) = existing {
            *dst = node;
        } else {
            commands.entity(ent).insert(node);
        }
    }
}

fn apply_spacing_to_node(spacing: &UiBoxSpacing, node: &mut Node) {
    node.margin = spacing.margin.to_bevy();
    node.padding = spacing.padding.to_bevy();
    node.border = spacing.border.to_bevy();
    node.left = spacing.inset.left.to_bevy();
    node.right = spacing.inset.right.to_bevy();
    node.top = spacing.inset.top.to_bevy();
    node.bottom = spacing.inset.bottom.to_bevy();
}

#[inline]
fn to_grid_placement(start: i16, span: u16, end: i16) -> GridPlacement {
    match (start != 0, end != 0, span != 0) {
        (true, true, _) => GridPlacement::start_end(start, end),
        (true, false, true) => GridPlacement::start_span(start, span),
        (true, false, false) => GridPlacement::start(start),
        (false, true, true) => GridPlacement::end_span(end, span),
        (false, true, false) => GridPlacement::end(end),
        (false, false, true) => GridPlacement::span(span),
        (false, false, false) => GridPlacement::DEFAULT,
    }
}

fn apply_grid_placement_to_node(gp: &UiGridPlacement, node: &mut Node) {
    node.grid_row = to_grid_placement(gp.row_start, gp.row_span, gp.row_end);
    node.grid_column = to_grid_placement(gp.col_start, gp.col_span, gp.col_end);
    node.grid_auto_flow = match gp.auto_flow {
        1 => GridAutoFlow::Column,
        2 => GridAutoFlow::RowDense,
        3 => GridAutoFlow::ColumnDense,
        _ => GridAutoFlow::Row,
    };
}

/// Splits top-level CSS grid track expressions respecting nested `minmax(...)` / `repeat(...)` parentheses.
fn split_top_level_tracks(src: &str, sep: impl Fn(char) -> bool) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0u32;
    let mut start: Option<usize> = None;
    for (idx, ch) in src.char_indices() {
        match ch {
            '(' => {
                if start.is_none() {
                    start = Some(idx);
                }
                depth += 1;
            }
            ')' => {
                depth = depth.saturating_sub(1);
            }
            c if depth == 0 && sep(c) => {
                if let Some(s) = start.take() {
                    let slice = src[s..idx].trim();
                    if !slice.is_empty() {
                        out.push(slice);
                    }
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(idx);
                }
            }
        }
    }
    if let Some(s) = start {
        let slice = src[s..].trim();
        if !slice.is_empty() {
            out.push(slice);
        }
    }
    out
}

fn parse_min_sizing(tok: &str) -> MinTrackSizingFunction {
    let t = tok.trim();
    if t.eq_ignore_ascii_case("auto") {
        return MinTrackSizingFunction::Auto;
    }
    if t.eq_ignore_ascii_case("min-content") {
        return MinTrackSizingFunction::MinContent;
    }
    if t.eq_ignore_ascii_case("max-content") {
        return MinTrackSizingFunction::MaxContent;
    }
    if let Some(v) = t.strip_suffix("px").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MinTrackSizingFunction::Px(v);
    }
    if let Some(v) = t.strip_suffix('%').and_then(|s| s.trim().parse::<f32>().ok()) {
        return MinTrackSizingFunction::Percent(v / 100.0);
    }
    if let Some(v) = t.strip_suffix("vw").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MinTrackSizingFunction::Vw(v);
    }
    if let Some(v) = t.strip_suffix("vh").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MinTrackSizingFunction::Vh(v);
    }
    if let Some(v) = t.strip_suffix("vmin").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MinTrackSizingFunction::VMin(v);
    }
    if let Some(v) = t.strip_suffix("vmax").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MinTrackSizingFunction::VMax(v);
    }
    MinTrackSizingFunction::Auto
}

fn parse_max_sizing(tok: &str) -> MaxTrackSizingFunction {
    let t = tok.trim();
    if t.eq_ignore_ascii_case("auto") {
        return MaxTrackSizingFunction::Auto;
    }
    if t.eq_ignore_ascii_case("min-content") {
        return MaxTrackSizingFunction::MinContent;
    }
    if t.eq_ignore_ascii_case("max-content") {
        return MaxTrackSizingFunction::MaxContent;
    }
    if let Some(v) = t.strip_suffix("fr").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MaxTrackSizingFunction::Fraction(v);
    }
    if let Some(v) = t.strip_suffix("px").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MaxTrackSizingFunction::Px(v);
    }
    if let Some(v) = t.strip_suffix('%').and_then(|s| s.trim().parse::<f32>().ok()) {
        return MaxTrackSizingFunction::Percent(v / 100.0);
    }
    if let Some(v) = t.strip_suffix("vw").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MaxTrackSizingFunction::Vw(v);
    }
    if let Some(v) = t.strip_suffix("vh").and_then(|s| s.trim().parse::<f32>().ok()) {
        return MaxTrackSizingFunction::Vh(v);
    }
    MaxTrackSizingFunction::Auto
}

fn parse_single_grid_track(tok: &str) -> GridTrack {
    let t = tok.trim();
    if let Some(inner) = t
        .strip_prefix("minmax(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let parts = split_top_level_tracks(inner, |c| c == ',');
        if parts.len() == 2 {
            return GridTrack::minmax(parse_min_sizing(parts[0]), parse_max_sizing(parts[1]));
        }
    }
    if let Some(inner) = t
        .strip_prefix("fit-content(")
        .and_then(|s| s.strip_suffix(')'))
    {
        if let Some(v) = inner
            .trim()
            .strip_suffix("px")
            .and_then(|s| s.trim().parse::<f32>().ok())
        {
            return GridTrack::fit_content_px(v);
        }
        if let Some(v) = inner
            .trim()
            .strip_suffix('%')
            .and_then(|s| s.trim().parse::<f32>().ok())
        {
            return GridTrack::fit_content_percent(v);
        }
    }
    if t.eq_ignore_ascii_case("auto") {
        return GridTrack::auto();
    }
    if t.eq_ignore_ascii_case("min-content") {
        return GridTrack::min_content();
    }
    if t.eq_ignore_ascii_case("max-content") {
        return GridTrack::max_content();
    }
    if let Some(v) = t.strip_suffix("fr").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::fr(v);
    }
    if let Some(v) = t.strip_suffix("px").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::px(v);
    }
    if let Some(v) = t.strip_suffix('%').and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::percent(v);
    }
    if let Some(v) = t.strip_suffix("rem").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::rem(v);
    }
    if let Some(v) = t.strip_suffix("em").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::em(v);
    }
    if let Some(v) = t.strip_suffix("vw").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::vw(v);
    }
    if let Some(v) = t.strip_suffix("vh").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::vh(v);
    }
    if let Some(v) = t.strip_suffix("vmin").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::vmin(v);
    }
    if let Some(v) = t.strip_suffix("vmax").and_then(|s| s.trim().parse::<f32>().ok()) {
        return GridTrack::vmax(v);
    }
    GridTrack::auto()
}

/// Parses a CSS `grid-template-{columns,rows}` string into Bevy [`RepeatedGridTrack`]s cleanly.
pub fn parse_css_grid_tracks(spec: &str) -> Vec<RepeatedGridTrack> {
    let mut out = Vec::new();
    for tok in split_top_level_tracks(spec, char::is_whitespace) {
        if let Some(inner) = tok
            .strip_prefix("repeat(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let parts = split_top_level_tracks(inner, |c| c == ',');
            if parts.len() == 2 {
                let rep = match parts[0].trim() {
                    "auto-fill" => Some(GridTrackRepetition::AutoFill),
                    "auto-fit" => Some(GridTrackRepetition::AutoFit),
                    n => n
                        .parse::<u16>()
                        .ok()
                        .filter(|&k| k > 0)
                        .map(GridTrackRepetition::Count),
                };
                if let Some(repetition) = rep {
                    let track_list: Vec<GridTrack> =
                        split_top_level_tracks(parts[1], char::is_whitespace)
                            .into_iter()
                            .map(parse_single_grid_track)
                            .collect();
                    if !track_list.is_empty() {
                        out.push(RepeatedGridTrack::repeat_many(repetition, track_list));
                        continue;
                    }
                }
            }
        }
        out.push(RepeatedGridTrack::from(parse_single_grid_track(tok)));
    }
    out
}

/// Bidirectionally syncs [`UiScroll`] <-> Bevy [`ScrollPosition`] using `set_if_neq`.
pub(crate) fn sync_ui_scroll(
    mut commands: Commands,
    mut q: Query<(Entity, &mut UiScroll, Option<&mut ScrollPosition>)>,
) {
    for (ent, mut pod, existing) in &mut q {
        if let Some(mut scroll) = existing {
            if scroll.is_changed() {
                pod.set_if_neq(UiScroll {
                    x: scroll.x,
                    y: scroll.y,
                });
            } else if pod.is_changed() && (scroll.x != pod.x || scroll.y != pod.y) {
                scroll.x = pod.x;
                scroll.y = pod.y;
            }
        } else {
            commands
                .entity(ent)
                .insert(ScrollPosition(Vec2::new(pod.x, pod.y)));
        }
    }
}

/// Syncs [`UiZIndex`] -> Bevy [`ZIndex`] or [`GlobalZIndex`].
pub(crate) fn sync_ui_zindex(
    mut commands: Commands,
    q: Query<(Entity, &UiZIndex), Changed<UiZIndex>>,
) {
    for (ent, z) in q {
        if z.global != 0 {
            commands
                .entity(ent)
                .remove::<ZIndex>()
                .insert(GlobalZIndex(z.value));
        } else {
            commands
                .entity(ent)
                .remove::<GlobalZIndex>()
                .insert(ZIndex(z.value));
        }
    }
}

/// Syncs [`UiTargetCam`] -> Bevy [`UiTargetCamera`].
pub(crate) fn sync_ui_target_cam(
    mut commands: Commands,
    q: Query<(Entity, &UiTargetCam), Changed<UiTargetCam>>,
) {
    for (ent, tc) in q {
        if tc.camera != Entity::PLACEHOLDER {
            commands.entity(ent).insert(UiTargetCamera(tc.camera));
        } else {
            commands.entity(ent).remove::<UiTargetCamera>();
        }
    }
}

/// Syncs [`UiScaleConfig`] -> Bevy [`UiScale`].
pub(crate) fn sync_ui_scale(
    cfg: Option<Res<UiScaleConfig>>,
    scale: Option<ResMut<UiScale>>,
) {
    let (Some(cfg), Some(mut scale)) = (cfg, scale) else {
        return;
    };
    if cfg.is_changed() && cfg.scale.is_finite() && cfg.scale > 0.0 && scale.0 != cfg.scale {
        scale.0 = cfg.scale;
    }
}
