//! Bevy `0.20.1` `bevy_feathers` display widgets (`UiLabel`, `UiBadge`, `UiDivider`,
//! `UiProgressBar`, `UiSpinner`, `UiTooltip`, `UiIcon`).
#![forbid(unsafe_code)]

use bevy_asset::AssetServer;
use bevy_ecs::hierarchy::{ChildOf, Children};
use bevy_ecs::prelude::*;
use bevy_feathers::constants::size;
use bevy_feathers::display::ThemedIcon;
use bevy_feathers::palette;
use bevy_feathers::theme::{ThemeBackgroundColor, ThemeBorderColor, ThemeTextColor, ThemedText};
use bevy_feathers::tokens;
use bevy_image::Image;
use bevy_text::{FontSize, TextFont};
use bevy_ui::widget::{ImageNode, Text};
use bevy_ui::{AlignItems, BackgroundColor, BorderRadius, Display, JustifyContent, Node, UiRect, percent, px};
use kalpa_abi::InlineStr;

use crate::feathers::slots::{
    UiInternalChild, UiSlotTargets, attach_slotted_children, snapshot_and_detach_user_children,
};
use crate::sync_util::load_opt_asset;
use crate::ui::pool::{UiPool, UiTextHandle};

/// Themed Feathers text label (`140 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiLabel {
    /// Inline UTF-8 label text (used when `pool_handle.id == 0`).
    pub text: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `text`.
    pub pool_handle: UiTextHandle,
    /// `0 = Normal`, `1 = Dim`, `2 = Small`, `3 = Caption`.
    pub variant: u8,
    /// Non-zero applies Feathers `ThemeTextColor` styling (`1` default).
    pub themed: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 2],
}

impl Default for UiLabel {
    fn default() -> Self {
        Self {
            text: InlineStr::default(),
            pool_handle: UiTextHandle::NONE,
            variant: 0,
            themed: 1,
            _pad: [0; 2],
        }
    }
}

/// Compact pill status badge (`72 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiBadge {
    /// Badge text label.
    pub text: InlineStr<64>,
    /// `0 = Neutral, 1 = Accent, 2 = Success, 3 = Warning, 4 = Error`.
    pub variant: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

/// Horizontal or vertical Feathers rule separator (`8 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiDivider {
    /// `0 = Horizontal, 1 = Vertical`.
    pub orientation: u8,
    /// Explicit alignment padding.
    pub _pad: [u8; 3],
    /// Rule thickness in logical pixels (default `1.0`).
    pub thickness: f32,
}

impl Default for UiDivider {
    fn default() -> Self {
        Self {
            orientation: 0,
            _pad: [0; 3],
            thickness: 1.0,
        }
    }
}

/// Determinate or indeterminate horizontal progress bar (`16 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiProgressBar {
    /// Current progress value (`[min, max]`).
    pub value: f32,
    /// Minimum progress bound (default `0.0`).
    pub min: f32,
    /// Maximum progress bound (default `1.0`).
    pub max: f32,
    /// Non-zero marks indeterminate activity mode.
    pub indeterminate: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiProgressBar {
    fn default() -> Self {
        Self {
            value: 0.0,
            min: 0.0,
            max: 1.0,
            indeterminate: 0,
            _pad: [0; 3],
        }
    }
}

/// Busy indicator spinner (`12 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiSpinner {
    /// Diameter in logical pixels (`16.0` default).
    pub size: f32,
    /// Rotation speed multiplier (`1.0` default).
    pub speed: f32,
    /// Non-zero when active/animating.
    pub active: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiSpinner {
    fn default() -> Self {
        Self {
            size: 16.0,
            speed: 1.0,
            active: 1,
            _pad: [0; 3],
        }
    }
}

/// Hover tooltip text metadata attached to any UI node (`136 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiTooltip {
    /// Inline tooltip UTF-8 string (used when `pool_handle.id == 0`).
    pub text: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline tooltip text.
    pub pool_handle: UiTextHandle,
}

/// Themed or untinted Feathers icon image (`136 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiIcon {
    /// Asset path to icon texture.
    pub path: InlineStr<128>,
    /// Target icon height in logical pixels (`14.0` default).
    pub size: f32,
    /// Non-zero inserts [`ThemedIcon`] so icon tint matches surrounding [`ThemeTextColor`].
    pub tinted: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 3],
}

impl Default for UiIcon {
    fn default() -> Self {
        Self {
            path: InlineStr::default(),
            size: 14.0,
            tinted: 1,
            _pad: [0; 3],
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<UiLabel>() == 140);
    assert!(core::mem::align_of::<UiLabel>() == 4);
    assert!(core::mem::size_of::<UiBadge>() == 72);
    assert!(core::mem::align_of::<UiBadge>() == 4);
    assert!(core::mem::size_of::<UiDivider>() == 8);
    assert!(core::mem::align_of::<UiDivider>() == 4);
    assert!(core::mem::size_of::<UiProgressBar>() == 16);
    assert!(core::mem::align_of::<UiProgressBar>() == 4);
    assert!(core::mem::size_of::<UiSpinner>() == 12);
    assert!(core::mem::align_of::<UiSpinner>() == 4);
    assert!(core::mem::size_of::<UiTooltip>() == 136);
    assert!(core::mem::align_of::<UiTooltip>() == 4);
    assert!(core::mem::size_of::<UiIcon>() == 140);
    assert!(core::mem::align_of::<UiIcon>() == 4);
};

#[derive(Component, Copy, Clone, Debug)]
pub(crate) struct UiProgressBarFill;

/// Synchronizes [`UiLabel`] into Bevy [`Text`], [`TextFont`], and [`ThemeTextColor`]/[`ThemedText`].
pub(crate) fn sync_ui_label(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut q: Query<(Entity, Ref<UiLabel>, Option<&mut Text>)>,
) {
    let pool_changed = pool.is_changed();
    for (ent, label, text_opt) in &mut q {
        if !label.is_changed()
            && !(pool_changed && label.pool_handle.id != 0)
            && text_opt.is_some()
        {
            continue;
        }
        let resolved = if label.pool_handle.id != 0 {
            pool.get_text(label.pool_handle)
                .unwrap_or_else(|| label.text.as_str())
        } else {
            label.text.as_str()
        };
        if let Some(mut txt) = text_opt {
            if txt.0 != resolved {
                txt.0.clear();
                txt.0.push_str(resolved);
            }
        } else {
            let mut ec = commands.entity(ent);
            ec.insert(Text::new(resolved));
            match label.variant {
                1 => {
                    ec.insert((
                        TextFont::from_font_size(size::MEDIUM_FONT),
                        ThemeTextColor(tokens::TEXT_DIM),
                    ));
                }
                2 => {
                    ec.insert((
                        TextFont::from_font_size(size::EXTRA_SMALL_FONT),
                        ThemeTextColor(tokens::TEXT_MAIN),
                    ));
                }
                3 => {
                    ec.insert(ThemedText);
                }
                _ => {
                    ec.insert(TextFont::from_font_size(size::MEDIUM_FONT));
                    if label.themed != 0 {
                        ec.insert(ThemeTextColor(tokens::TEXT_MAIN));
                    }
                }
            }
        }
    }
}

/// Synchronizes [`UiBadge`] pill styling and label text.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_badge(
    mut commands: Commands,
    mut q: Query<(Entity, Ref<UiBadge>, Option<&UiSlotTargets>), Changed<UiBadge>>,
    children_q: Query<&Children>,
    slot_q: Query<&crate::feathers::slots::UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut texts: Query<&mut Text>,
) {
    for (ent, badge, targets_opt) in &mut q {
        let bg = match badge.variant {
            1 => palette::ACCENT,
            2 => bevy_color::Color::srgb(0.16, 0.56, 0.34),
            3 => bevy_color::Color::srgb(0.75, 0.52, 0.12),
            4 => bevy_color::Color::srgb(0.72, 0.22, 0.22),
            _ => palette::GRAY_2,
        };
        if let Some(targets) = targets_opt {
            if let Some(lbl) = targets.title
                && let Ok(mut txt) = texts.get_mut(lbl)
            {
                let s = badge.text.as_str();
                if txt.0 != s {
                    txt.0.clear();
                    txt.0.push_str(s);
                }
            }
            commands.entity(ent).insert(BackgroundColor(bg));
            continue;
        }
        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);
        let lbl = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                Text::new(badge.text.as_str()),
                TextFont::from_font_size(FontSize::Px(11.0)),
                ThemeTextColor(tokens::TEXT_MAIN),
            ))
            .id();
        let targets = UiSlotTargets {
            title: Some(lbl),
            ..Default::default()
        };
        commands.entity(ent).insert((
            Node {
                display: Display::Flex,
                flex_direction: bevy_ui::FlexDirection::Row,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                padding: UiRect::axes(px(8), px(2)),
                border_radius: BorderRadius::all(px(999)),
                ..Default::default()
            },
            BackgroundColor(bg),
            targets.clone(),
        ));
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }
}

/// Synchronizes [`UiDivider`], [`UiProgressBar`], and [`UiSpinner`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_indicators(
    mut commands: Commands,
    dividers: Query<(Entity, Ref<UiDivider>, Has<Node>), Changed<UiDivider>>,
    mut bars: Query<(Entity, Ref<UiProgressBar>, Option<&UiSlotTargets>), Changed<UiProgressBar>>,
    mut fills: Query<&mut Node, With<UiProgressBarFill>>,
    spinners: Query<(Entity, Ref<UiSpinner>, Has<Node>), Changed<UiSpinner>>,
) {
    for (ent, div, has_node) in &dividers {
        let thick = if div.thickness > 0.0 && div.thickness.is_finite() {
            div.thickness
        } else {
            1.0
        };
        let mut node = Node::default();
        if div.orientation != 0 {
            node.width = px(thick);
            node.height = percent(100.0);
        } else {
            node.width = percent(100.0);
            node.height = px(thick);
        }
        let mut ec = commands.entity(ent);
        if !has_node {
            ec.insert(node);
        }
        ec.insert(ThemeBackgroundColor(tokens::PANE_HEADER_DIVIDER));
    }

    for (ent, bar, targets_opt) in &mut bars {
        let span = (bar.max - bar.min).max(f32::EPSILON);
        let pct = if bar.indeterminate != 0 {
            35.0
        } else {
            ((bar.value - bar.min) / span).clamp(0.0, 1.0) * 100.0
        };
        if let Some(targets) = targets_opt {
            if let Some(fill) = targets.body
                && let Ok(mut node) = fills.get_mut(fill)
            {
                node.width = percent(pct);
            }
            continue;
        }
        let fill = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                UiProgressBarFill,
                Node {
                    width: percent(pct),
                    height: percent(100.0),
                    border_radius: BorderRadius::all(px(3)),
                    ..Default::default()
                },
                BackgroundColor(palette::ACCENT),
            ))
            .id();
        commands.entity(ent).insert((
            Node {
                width: percent(100.0),
                height: px(6),
                border_radius: BorderRadius::all(px(3)),
                overflow: bevy_ui::Overflow::clip(),
                ..Default::default()
            },
            ThemeBackgroundColor(tokens::SLIDER_BG),
            UiSlotTargets {
                body: Some(fill),
                ..Default::default()
            },
        ));
    }

    for (ent, sp, has_node) in &spinners {
        let sz = if sp.size > 0.0 && sp.size.is_finite() {
            sp.size
        } else {
            16.0
        };
        let mut ec = commands.entity(ent);
        if !has_node {
            ec.insert(Node {
                width: px(sz),
                height: px(sz),
                border: UiRect::all(px(2)),
                border_radius: BorderRadius::all(px(sz * 0.5)),
                ..Default::default()
            });
        }
        ec.insert(ThemeBorderColor(if sp.active != 0 {
            tokens::FOCUS_RING
        } else {
            tokens::TEXT_DIM
        }));
    }
}

/// Synchronizes [`UiIcon`] -> [`ImageNode`], [`Node`], and optional [`ThemedIcon`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_icon(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    mut q: Query<(Entity, Ref<UiIcon>, Option<&mut Node>, Option<&mut ImageNode>), Changed<UiIcon>>,
) {
    let srv = server.as_deref();
    for (ent, icon, node_opt, img_opt) in &mut q {
        let sz = if icon.size > 0.0 && icon.size.is_finite() {
            icon.size
        } else {
            14.0
        };
        if let Some(mut node) = node_opt {
            node.height = px(sz);
        } else {
            commands.entity(ent).insert(Node {
                height: px(sz),
                ..Default::default()
            });
        }
        if !icon.path.as_str().is_empty()
            && let Some(handle) = load_opt_asset::<Image>(srv, &icon.path)
        {
            if let Some(mut img) = img_opt {
                img.image = handle;
            } else {
                commands.entity(ent).insert(ImageNode::new(handle));
            }
        } else if img_opt.is_none() {
            commands.entity(ent).insert(ImageNode::default());
        }
        if icon.tinted != 0 {
            commands.entity(ent).insert(ThemedIcon);
        } else {
            commands.entity(ent).remove::<ThemedIcon>();
        }
    }
}
