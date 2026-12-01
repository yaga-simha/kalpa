//! Bevy `0.20.1` `bevy_feathers` structural containers & layout helpers
//! (`UiPane`, `UiPaneHeader`, `UiPaneHeaderDivider`, `UiPaneBody`, `UiScrollArea`, `UiDockGroup`,
//! `UiDockTab`, `UiSplitter`, `UiDialog`, `UiPopover`, `UiFlexRow`, `UiFlexColumn`).
#![forbid(unsafe_code)]

use bevy_app::Propagate;
use bevy_camera::visibility::Visibility;
use bevy_ecs::hierarchy::{ChildOf, Children};
use bevy_ecs::prelude::*;
use bevy_feathers::font_styles::InheritableFont;
use bevy_feathers::rounded_corners::RoundedCorners;
use bevy_feathers::theme::{
    InheritableThemeTextColor, SurfaceLevel, ThemeBackgroundColor, ThemeBorderColor, ThemeContext,
};
use bevy_feathers::tokens;
use bevy_ui::widget::Text;
use bevy_ui::{
    AlignItems, AlignSelf, BorderRadius, Display, FixedNode, FlexDirection, FlexWrap, GlobalZIndex,
    JustifyContent, Node, Overflow, OverrideClip, PositionType, ScrollPosition, UiRect, Val, px,
};
use bevy_ui_widgets::popover::{Popover, PopoverAlign, PopoverPlacement, PopoverSide};
use bevy_ui_widgets::{Dialog, ModalDialog, ModalDialogBarrier};
use kalpa_abi::InlineStr;

use crate::feathers::slots::{
    UiInternalChild, UiSlot, UiSlotTargets, attach_slotted_children,
    snapshot_and_detach_user_children,
};
use crate::ui::pool::{UiPool, UiTextHandle};

/// Collapsible or standard Feathers editor pane (`16 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiPane {
    /// `0 = Pane` (`SurfaceLevel::Higher` body), non-zero = `Subpane`.
    pub subpane: u8,
    /// Non-zero marks the pane collapsible.
    pub collapsible: u8,
    /// Non-zero collapses the pane body (`Visibility::Hidden`).
    pub collapsed: u8,
    /// Non-zero applies a 1px pane border.
    pub bordered: u8,
    /// Inner body padding in pixels (default `6.0`).
    pub padding: f32,
    /// Row gap between body children in pixels (default `4.0`).
    pub gap: f32,
    /// Surface elevation level (`0=Base, 1=Higher, 2=Highest, 3=Floating`).
    pub surface_level: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiPane {
    fn default() -> Self {
        Self {
            subpane: 0,
            collapsible: 0,
            collapsed: 0,
            bordered: 1,
            padding: 6.0,
            gap: 4.0,
            surface_level: 1,
            _pad: [0; 3],
        }
    }
}

/// Feathers pane header container (`4 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiPaneHeader {
    /// Non-zero uses compact row height.
    pub compact: u8,
    /// Surface level override (`0=Base, 1=Higher, 2=Highest`).
    pub surface_level: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 2],
}

/// Zero-sized marker spawning a vertical divider inside a [`UiPaneHeader`].
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct UiPaneHeaderDivider;

/// Feathers pane body container (`4 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiPaneBody {
    /// Surface elevation level (`1=Higher` default).
    pub surface_level: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiPaneBody {
    fn default() -> Self {
        Self {
            surface_level: 1,
            _pad: [0; 3],
        }
    }
}

/// Scrollable Feathers viewport region (`8 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiScrollArea {
    /// Non-zero enables vertical scrolling (`1` default).
    pub vertical: u8,
    /// Non-zero enables horizontal scrolling.
    pub horizontal: u8,
    /// Non-zero auto-hides scrollbars when content fits.
    pub auto_hide_scrollbars: u8,
    /// Explicit alignment padding.
    pub _pad: u8,
    /// Right/bottom scrollbar gutter reserve in pixels (`14.0` default).
    pub scrollbar_gutter: f32,
}

impl Default for UiScrollArea {
    fn default() -> Self {
        Self {
            vertical: 1,
            horizontal: 0,
            auto_hide_scrollbars: 1,
            _pad: 0,
            scrollbar_gutter: 14.0,
        }
    }
}

/// Tabbed dock container (`8 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiDockGroup {
    /// 0-based active tab index (`0` default).
    pub active_tab: i32,
    /// Non-zero shows tab close affordances.
    pub closable: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 3],
}

/// Dock tab item inside a [`UiDockGroup`] (`72 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiDockTab {
    /// Tab title text.
    pub title: InlineStr<64>,
    /// Non-zero when this tab is currently active.
    pub active: u8,
    /// Non-zero when this tab can be closed.
    pub closable: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

/// Two-region resizable splitter (`16 B`, align `4`), routing [`UiSlot::LEFT`] and [`UiSlot::RIGHT`]
/// children into split flex containers.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiSplitter {
    /// `0 = Horizontal (left | right)`, `1 = Vertical (top | bottom)`.
    pub orientation: u8,
    /// Explicit alignment padding.
    pub _pad: [u8; 3],
    /// Split ratio in `[min_ratio, max_ratio]` (default `0.5`).
    pub ratio: f32,
    /// Minimum split ratio (default `0.1`).
    pub min_ratio: f32,
    /// Maximum split ratio (default `0.9`).
    pub max_ratio: f32,
}

impl Default for UiSplitter {
    fn default() -> Self {
        Self {
            orientation: 0,
            _pad: [0; 3],
            ratio: 0.5,
            min_ratio: 0.1,
            max_ratio: 0.9,
        }
    }
}

/// Modal or non-modal Feathers dialog overlay (`144 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiDialog {
    /// Inline dialog title text (used when `title_handle.id == 0`).
    pub title: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `title`.
    pub title_handle: UiTextHandle,
    /// Non-zero makes the dialog visible.
    pub open: u8,
    /// Non-zero spawns modal backdrop barrier & focus trap.
    pub modal: u8,
    /// Non-zero marks header draggable.
    pub draggable: u8,
    /// Explicit alignment padding.
    pub _pad: u8,
    /// Dialog panel width in pixels (`0.0` = `Val::Auto`).
    pub width: f32,
}

impl Default for UiDialog {
    fn default() -> Self {
        Self {
            title: InlineStr::default(),
            title_handle: UiTextHandle::NONE,
            open: 0,
            modal: 1,
            draggable: 0,
            _pad: 0,
            width: 360.0,
        }
    }
}

/// Floating positioned popover container (`24 B`, align `8`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiPopover {
    /// Optional anchor entity (`Entity::PLACEHOLDER` uses parent).
    pub anchor: Entity,
    /// Offset gap from anchor edge in pixels.
    pub gap: f32,
    /// Minimum margin from window edges in pixels.
    pub window_margin: f32,
    /// Non-zero displays the popover (`Visibility::Visible` vs `Hidden`).
    pub open: u8,
    /// Preferred side (`0=Bottom, 1=Top, 2=Left, 3=Right`).
    pub side: u8,
    /// Preferred edge alignment (`0=Start, 1=Center, 2=End`).
    pub align: u8,
    /// Explicit padding.
    pub _pad: u8,
    /// Explicit trailing alignment padding (`24 B`).
    pub _pad2: u32,
}

impl Default for UiPopover {
    fn default() -> Self {
        Self {
            anchor: Entity::PLACEHOLDER,
            gap: 4.0,
            window_margin: 8.0,
            open: 0,
            side: 0,
            align: 0,
            _pad: 0,
            _pad2: 0,
        }
    }
}

/// Shorthand horizontal flexbox container (`16 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct UiFlexRow {
    /// Column gap between items in pixels.
    pub gap: f32,
    /// Uniform padding in pixels.
    pub padding: f32,
    /// Cross-axis alignment (`0=Default, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Baseline, 7=Stretch`).
    pub align_items: u8,
    /// Main-axis justification (`0=Default, 1=Start, 2=End, 3=FlexStart, 4=FlexEnd, 5=Center, 6=Stretch, 7=SpaceBetween, 8=SpaceEvenly, 9=SpaceAround`).
    pub justify_content: u8,
    /// `0 = NoWrap`, `1 = Wrap`, `2 = WrapReverse`.
    pub wrap: u8,
    /// Explicit padding.
    pub _pad: u8,
    /// Flex grow factor.
    pub flex_grow: f32,
}

/// Shorthand vertical flexbox container (`16 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct UiFlexColumn {
    /// Row gap between items in pixels.
    pub gap: f32,
    /// Uniform padding in pixels.
    pub padding: f32,
    /// Cross-axis alignment (`0=Default .. 7=Stretch`).
    pub align_items: u8,
    /// Main-axis justification (`0=Default .. 9=SpaceAround`).
    pub justify_content: u8,
    /// `0 = NoWrap`, `1 = Wrap`, `2 = WrapReverse`.
    pub wrap: u8,
    /// Explicit padding.
    pub _pad: u8,
    /// Flex grow factor.
    pub flex_grow: f32,
}

const _: () = {
    assert!(core::mem::size_of::<UiPane>() == 16);
    assert!(core::mem::align_of::<UiPane>() == 4);
    assert!(core::mem::size_of::<UiPaneHeader>() == 4);
    assert!(core::mem::align_of::<UiPaneHeader>() == 1);
    assert!(core::mem::size_of::<UiPaneHeaderDivider>() == 0);
    assert!(core::mem::size_of::<UiPaneBody>() == 4);
    assert!(core::mem::align_of::<UiPaneBody>() == 1);
    assert!(core::mem::size_of::<UiScrollArea>() == 8);
    assert!(core::mem::align_of::<UiScrollArea>() == 4);
    assert!(core::mem::size_of::<UiDockGroup>() == 8);
    assert!(core::mem::align_of::<UiDockGroup>() == 4);
    assert!(core::mem::size_of::<UiDockTab>() == 72);
    assert!(core::mem::align_of::<UiDockTab>() == 4);
    assert!(core::mem::size_of::<UiSplitter>() == 16);
    assert!(core::mem::align_of::<UiSplitter>() == 4);
    assert!(core::mem::size_of::<UiDialog>() == 144);
    assert!(core::mem::align_of::<UiDialog>() == 4);
    assert!(core::mem::size_of::<UiPopover>() == 24);
    assert!(core::mem::align_of::<UiPopover>() == 8);
    assert!(core::mem::size_of::<UiFlexRow>() == 16);
    assert!(core::mem::align_of::<UiFlexRow>() == 4);
    assert!(core::mem::size_of::<UiFlexColumn>() == 16);
    assert!(core::mem::align_of::<UiFlexColumn>() == 4);
};

#[inline]
pub(crate) fn decode_surface_level(v: u8) -> SurfaceLevel {
    match v {
        0 => SurfaceLevel::Base,
        2 => SurfaceLevel::Highest,
        3 => SurfaceLevel::Floating,
        _ => SurfaceLevel::Higher,
    }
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

#[derive(Component, Copy, Clone, Debug)]
pub(crate) struct UiPaneBodyMarker;

#[derive(Component, Copy, Clone, Debug)]
pub(crate) struct UiDialogTitleMarker;

#[derive(Component, Copy, Clone, Debug)]
pub(crate) struct UiSplitterPane;

/// Synchronizes [`UiPane`] into Feathers pane structure while preserving [`UiSlot`] children.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_pane(
    mut commands: Commands,
    q: Query<
        (
            Entity,
            Ref<UiPane>,
            Option<&UiSlotTargets>,
            Has<Node>,
            Has<crate::ui::UiLayout>,
            Has<crate::ui::UiBoxSpacing>,
        ),
        Changed<UiPane>,
    >,
    children_q: Query<&Children>,
    slot_q: Query<&UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut body_vis: Query<&mut Visibility, With<UiPaneBodyMarker>>,
) {
    for (ent, pane, targets_opt, has_node, has_layout, has_spacing) in &q {
        if let Some(targets) = targets_opt {
            if let Some(body) = targets.body
                && let Ok(mut vis) = body_vis.get_mut(body)
            {
                let want = if pane.collapsed != 0 {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
                if *vis != want {
                    *vis = want;
                }
            }
            continue;
        }

        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);

        let pad = if pane.padding.is_finite() && pane.padding >= 0.0 {
            pane.padding
        } else {
            6.0
        };
        let gap = if pane.gap.is_finite() && pane.gap >= 0.0 {
            pane.gap
        } else {
            4.0
        };

        let header = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    padding: UiRect::all(px(pad)),
                    column_gap: px(gap),
                    border: if pane.bordered != 0 {
                        UiRect {
                            left: px(1),
                            top: px(1),
                            right: px(1),
                            bottom: px(0),
                        }
                    } else {
                        UiRect::ZERO
                    },
                    border_radius: RoundedCorners::Top.to_border_radius(4.0),
                    ..Default::default()
                },
                ThemeBackgroundColor(if pane.subpane != 0 {
                    tokens::SUBPANE_HEADER_BG
                } else {
                    tokens::PANE_HEADER_BG
                }),
                ThemeBorderColor(if pane.subpane != 0 {
                    tokens::SUBPANE_HEADER_BORDER
                } else {
                    tokens::PANE_HEADER_BORDER
                }),
                InheritableThemeTextColor(if pane.subpane != 0 {
                    tokens::SUBPANE_HEADER_TEXT
                } else {
                    tokens::PANE_HEADER_TEXT
                }),
                Propagate(ThemeContext(if pane.subpane != 0 {
                    SurfaceLevel::Highest
                } else {
                    SurfaceLevel::Base
                })),
            ))
            .id();

        let body = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                UiPaneBodyMarker,
                if pane.collapsed != 0 {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                },
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    flex_grow: 1.0,
                    min_height: px(0),
                    row_gap: px(gap),
                    padding: UiRect::all(px(pad)),
                    border_radius: RoundedCorners::Bottom.to_border_radius(4.0),
                    ..Default::default()
                },
                ThemeBackgroundColor(if pane.subpane != 0 {
                    tokens::SUBPANE_BODY_BG
                } else {
                    tokens::PANE_BODY_BG
                }),
                Propagate(ThemeContext(decode_surface_level(pane.surface_level))),
            ))
            .id();

        let targets = UiSlotTargets {
            header: Some(header),
            body: Some(body),
            ..Default::default()
        };
        if has_node || has_layout || has_spacing {
            commands.entity(ent).insert(targets.clone());
        } else {
            commands.entity(ent).insert((
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    ..Default::default()
                },
                targets.clone(),
            ));
        }
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }
}

/// Synchronizes standalone [`UiPaneHeader`], [`UiPaneHeaderDivider`], and [`UiPaneBody`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_pane_parts(
    mut commands: Commands,
    headers: Query<(Entity, Ref<UiPaneHeader>, Has<Node>), Changed<UiPaneHeader>>,
    dividers: Query<Entity, (With<UiPaneHeaderDivider>, Without<Node>)>,
    bodies: Query<(Entity, Ref<UiPaneBody>, Has<Node>), Changed<UiPaneBody>>,
) {
    for (ent, hdr, has_node) in &headers {
        let mut ec = commands.entity(ent);
        if !has_node {
            ec.insert(Node {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::all(px(if hdr.compact != 0 { 4.0 } else { 6.0 })),
                column_gap: px(6),
                border_radius: RoundedCorners::Top.to_border_radius(4.0),
                ..Default::default()
            });
        }
        ec.insert((
            ThemeBackgroundColor(tokens::PANE_HEADER_BG),
            ThemeBorderColor(tokens::PANE_HEADER_BORDER),
            InheritableThemeTextColor(tokens::PANE_HEADER_TEXT),
            Propagate(ThemeContext(decode_surface_level(hdr.surface_level))),
            InheritableFont::default(),
        ));
    }

    for ent in &dividers {
        commands.entity(ent).insert((
            Node {
                width: px(1),
                align_self: AlignSelf::Stretch,
                ..Default::default()
            },
            ThemeBackgroundColor(tokens::PANE_HEADER_DIVIDER),
        ));
    }

    for (ent, body, has_node) in &bodies {
        let mut ec = commands.entity(ent);
        if !has_node {
            ec.insert(Node {
                display: Display::Flex,
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                padding: UiRect::all(px(6)),
                border_radius: RoundedCorners::Bottom.to_border_radius(4.0),
                ..Default::default()
            });
        }
        ec.insert((
            ThemeBackgroundColor(tokens::PANE_BODY_BG),
            Propagate(ThemeContext(decode_surface_level(body.surface_level))),
        ));
    }
}

/// Synchronizes [`UiScrollArea`] -> Bevy `Node::overflow` + `ScrollPosition`.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_scroll_area(
    mut commands: Commands,
    mut q: Query<(Entity, Ref<UiScrollArea>, Option<&mut Node>), Changed<UiScrollArea>>,
) {
    for (ent, area, node_opt) in &mut q {
        let overflow = Overflow {
            x: if area.horizontal != 0 {
                bevy_ui::OverflowAxis::Scroll
            } else {
                bevy_ui::OverflowAxis::Clip
            },
            y: if area.vertical != 0 {
                bevy_ui::OverflowAxis::Scroll
            } else {
                bevy_ui::OverflowAxis::Clip
            },
        };
        let gutter = if area.scrollbar_gutter.is_finite() && area.scrollbar_gutter >= 0.0 {
            area.scrollbar_gutter
        } else {
            14.0
        };
        if let Some(mut node) = node_opt {
            node.overflow = overflow;
            node.padding.right = px(gutter);
        } else {
            commands.entity(ent).insert((
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    overflow,
                    padding: UiRect {
                        right: px(gutter),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ScrollPosition::default(),
            ));
        }
    }
}

/// Synchronizes [`UiDockGroup`] & [`UiDockTab`] styling and active visibility.
pub(crate) fn sync_ui_dock(
    mut commands: Commands,
    groups: Query<(Entity, Ref<UiDockGroup>, Has<Node>), Changed<UiDockGroup>>,
    tabs: Query<(Entity, Ref<UiDockTab>, Has<Node>), Changed<UiDockTab>>,
) {
    for (ent, _grp, has_node) in &groups {
        let mut ec = commands.entity(ent);
        if !has_node {
            ec.insert(Node {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(2),
                ..Default::default()
            });
        }
        ec.insert((
            ThemeBackgroundColor(tokens::PANE_HEADER_BG),
            InheritableThemeTextColor(tokens::PANE_HEADER_TEXT),
        ));
    }
    for (ent, tab, has_node) in &tabs {
        let mut ec = commands.entity(ent);
        if !has_node {
            ec.insert(Node {
                padding: UiRect::axes(px(10), px(4)),
                border_radius: RoundedCorners::Top.to_border_radius(4.0),
                ..Default::default()
            });
        }
        ec.insert((
            ThemeBackgroundColor(if tab.active != 0 {
                tokens::PANE_BODY_BG
            } else {
                tokens::PANE_HEADER_BG
            }),
            InheritableThemeTextColor(if tab.active != 0 {
                tokens::TEXT_MAIN
            } else {
                tokens::TEXT_DIM
            }),
        ));
    }
}

/// Synchronizes [`UiSplitter`] ratio & orientation, preserving [`UiSlot::LEFT`] / [`UiSlot::RIGHT`]
/// children.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_splitter(
    mut commands: Commands,
    mut q: Query<(Entity, Ref<UiSplitter>, Option<&UiSlotTargets>), Changed<UiSplitter>>,
    children_q: Query<&Children>,
    slot_q: Query<&UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut pane_nodes: Query<(&UiSplitterPane, &mut Node)>,
) {
    for (ent, splitter, targets_opt) in &mut q {
        let min_r = splitter.min_ratio.clamp(0.05, 0.9);
        let max_r = splitter.max_ratio.clamp(min_r, 0.95);
        let ratio = if splitter.ratio.is_finite() {
            splitter.ratio.clamp(min_r, max_r)
        } else {
            0.5
        };
        let vertical = splitter.orientation != 0;

        if let Some(targets) = targets_opt {
            if let Some(left) = targets.left
                && let Ok((_, mut node)) = pane_nodes.get_mut(left)
            {
                node.flex_grow = ratio;
            }
            if let Some(right) = targets.right
                && let Ok((_, mut node)) = pane_nodes.get_mut(right)
            {
                node.flex_grow = (1.0 - ratio).max(0.05);
            }
            continue;
        }

        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);
        let left = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                UiSplitterPane,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    flex_grow: ratio,
                    flex_basis: px(0),
                    overflow: Overflow::clip(),
                    ..Default::default()
                },
            ))
            .id();
        commands.spawn((
            ChildOf(ent),
            UiInternalChild,
            Node {
                width: if vertical {
                    Val::Percent(100.0)
                } else {
                    px(2)
                },
                height: if vertical {
                    px(2)
                } else {
                    Val::Percent(100.0)
                },
                ..Default::default()
            },
            ThemeBackgroundColor(tokens::PANE_HEADER_DIVIDER),
        ));
        let right = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                UiSplitterPane,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    flex_grow: (1.0 - ratio).max(0.05),
                    flex_basis: px(0),
                    overflow: Overflow::clip(),
                    ..Default::default()
                },
            ))
            .id();

        let targets = UiSlotTargets {
            left: Some(left),
            right: Some(right),
            body: Some(left),
            ..Default::default()
        };
        commands.entity(ent).insert((
            Node {
                display: Display::Flex,
                flex_direction: if vertical {
                    FlexDirection::Column
                } else {
                    FlexDirection::Row
                },
                align_items: AlignItems::Stretch,
                flex_grow: 1.0,
                ..Default::default()
            },
            targets.clone(),
        ));
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }
}

/// Synchronizes [`UiDialog`] visibility, modal barrier, title, and body/footer slots.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_dialog(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut q: Query<(
        Entity,
        Ref<UiDialog>,
        Option<&UiSlotTargets>,
        Option<&mut Visibility>,
    )>,
    children_q: Query<&Children>,
    slot_q: Query<&UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut titles: Query<&mut Text, With<UiDialogTitleMarker>>,
) {
    let pool_changed = pool.is_changed();
    for (ent, dialog, targets_opt, vis_opt) in &mut q {
        let want_vis = if dialog.open != 0 {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if let Some(targets) = targets_opt {
            if !dialog.is_changed() && !(pool_changed && dialog.title_handle.id != 0) {
                continue;
            }
            if let Some(mut vis) = vis_opt
                && *vis != want_vis
            {
                *vis = want_vis;
            }
            if let Some(title_ent) = targets.title
                && let Ok(mut txt) = titles.get_mut(title_ent)
            {
                let next_title = if dialog.title_handle.id != 0 {
                    pool.get_text(dialog.title_handle)
                        .unwrap_or_else(|| dialog.title.as_str())
                } else {
                    dialog.title.as_str()
                };
                if txt.0 != next_title {
                    txt.0.clear();
                    txt.0.push_str(next_title);
                }
            }
            continue;
        }

        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);
        let initial_title = if dialog.title_handle.id != 0 {
            pool.get_text(dialog.title_handle)
                .unwrap_or_else(|| dialog.title.as_str())
        } else {
            dialog.title.as_str()
        };

        let panel_w = if dialog.width > 0.0 && dialog.width.is_finite() {
            px(dialog.width)
        } else {
            Val::Auto
        };
        let panel = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                Dialog,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    border_radius: BorderRadius::all(px(4)),
                    padding: UiRect::all(px(6)),
                    border: UiRect::all(px(1)),
                    row_gap: px(6),
                    width: panel_w,
                    ..Default::default()
                },
                ThemeBackgroundColor(tokens::DIALOG_BG),
                ThemeBorderColor(tokens::DIALOG_BORDER),
                Propagate(ThemeContext(SurfaceLevel::Floating)),
            ))
            .id();

        let title_ent = commands
            .spawn((
                ChildOf(panel),
                UiInternalChild,
                UiDialogTitleMarker,
                Text::new(initial_title),
                InheritableThemeTextColor(tokens::DIALOG_HEADER_TEXT),
            ))
            .id();

        let body = commands
            .spawn((
                ChildOf(panel),
                UiInternalChild,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    row_gap: px(6),
                    padding: UiRect::all(px(6)),
                    ..Default::default()
                },
                InheritableThemeTextColor(tokens::DIALOG_TEXT),
            ))
            .id();

        let footer = commands
            .spawn((
                ChildOf(panel),
                UiInternalChild,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::FlexEnd,
                    column_gap: px(6),
                    ..Default::default()
                },
            ))
            .id();

        let targets = UiSlotTargets {
            title: Some(title_ent),
            header: Some(title_ent),
            body: Some(body),
            footer: Some(footer),
            ..Default::default()
        };
        let mut ec = commands.entity(ent);
        ec.insert((
            Node {
                display: Display::Flex,
                position_type: PositionType::Absolute,
                left: px(0),
                right: px(0),
                top: px(0),
                bottom: px(0),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..Default::default()
            },
            want_vis,
            FixedNode,
            OverrideClip,
            GlobalZIndex(99),
            targets.clone(),
        ));
        if dialog.modal != 0 {
            ec.insert((ModalDialog, ModalDialogBarrier));
        }
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }
}

/// Synchronizes [`UiPopover`] placement & open visibility.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_popover(
    mut commands: Commands,
    mut q: Query<(Entity, Ref<UiPopover>, Option<&mut Popover>, Option<&mut Visibility>), Changed<UiPopover>>,
) {
    for (ent, pop, pop_opt, vis_opt) in &mut q {
        let want_vis = if pop.open != 0 {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        let side = match pop.side {
            1 => PopoverSide::Top,
            2 => PopoverSide::Left,
            3 => PopoverSide::Right,
            _ => PopoverSide::Bottom,
        };
        let align = match pop.align {
            1 => PopoverAlign::Center,
            2 => PopoverAlign::End,
            _ => PopoverAlign::Start,
        };
        let next_popover = Popover {
            positions: vec![PopoverPlacement {
                side,
                align,
                gap: if pop.gap.is_finite() { pop.gap } else { 4.0 },
            }],
            window_margin: if pop.window_margin.is_finite() && pop.window_margin >= 0.0 {
                pop.window_margin
            } else {
                8.0
            },
        };
        if let Some(mut p) = pop_opt {
            p.set_if_neq(next_popover);
            if let Some(mut v) = vis_opt
                && *v != want_vis
            {
                *v = want_vis;
            }
        } else {
            commands.entity(ent).insert((
                next_popover,
                want_vis,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    position_type: PositionType::Absolute,
                    padding: UiRect::all(px(4)),
                    border: UiRect::all(px(1)),
                    border_radius: BorderRadius::all(px(4)),
                    ..Default::default()
                },
                OverrideClip,
                GlobalZIndex(100),
                ThemeBackgroundColor(tokens::MENU_BG),
                ThemeBorderColor(tokens::MENU_BORDER),
            ));
        }
    }
}

/// Synchronizes [`UiFlexRow`] and [`UiFlexColumn`] shorthand containers into [`Node`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_flex_helpers(
    mut commands: Commands,
    mut rows: Query<(Entity, Ref<UiFlexRow>, Option<&mut Node>), Changed<UiFlexRow>>,
    mut cols: Query<
        (Entity, Ref<UiFlexColumn>, Option<&mut Node>),
        (Without<UiFlexRow>, Changed<UiFlexColumn>),
    >,
) {
    let apply_common = |node: &mut Node, gap: f32, pad: f32, align: u8, justify: u8, wrap: u8, grow: f32, row: bool| {
        node.display = Display::Flex;
        node.flex_direction = if row {
            FlexDirection::Row
        } else {
            FlexDirection::Column
        };
        let g = if gap.is_finite() && gap >= 0.0 { gap } else { 0.0 };
        if row {
            node.column_gap = px(g);
        } else {
            node.row_gap = px(g);
        }
        let p = if pad.is_finite() && pad >= 0.0 { pad } else { 0.0 };
        node.padding = UiRect::all(px(p));
        node.align_items = decode_align_items(align);
        node.justify_content = decode_justify_content(justify);
        node.flex_wrap = match wrap {
            1 => FlexWrap::Wrap,
            2 => FlexWrap::WrapReverse,
            _ => FlexWrap::NoWrap,
        };
        node.flex_grow = if grow.is_finite() && grow >= 0.0 {
            grow
        } else {
            0.0
        };
    };

    for (ent, r, node_opt) in &mut rows {
        if let Some(mut node) = node_opt {
            apply_common(
                &mut node,
                r.gap,
                r.padding,
                r.align_items,
                r.justify_content,
                r.wrap,
                r.flex_grow,
                true,
            );
        } else {
            let mut node = Node::default();
            apply_common(
                &mut node,
                r.gap,
                r.padding,
                r.align_items,
                r.justify_content,
                r.wrap,
                r.flex_grow,
                true,
            );
            commands.entity(ent).insert(node);
        }
    }

    for (ent, c, node_opt) in &mut cols {
        if let Some(mut node) = node_opt {
            apply_common(
                &mut node,
                c.gap,
                c.padding,
                c.align_items,
                c.justify_content,
                c.wrap,
                c.flex_grow,
                false,
            );
        } else {
            let mut node = Node::default();
            apply_common(
                &mut node,
                c.gap,
                c.padding,
                c.align_items,
                c.justify_content,
                c.wrap,
                c.flex_grow,
                false,
            );
            commands.entity(ent).insert(node);
        }
    }
}
