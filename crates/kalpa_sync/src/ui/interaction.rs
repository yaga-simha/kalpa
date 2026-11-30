//! Read-only UI layout geometry, pointer states, focus resource, and tab navigation sync
//! (`ComputedNode`, `RelativeCursorPosition`, `Hovered`, `Pressed`, `InteractionDisabled`,
//! `InputFocus`, `InputFocusVisible`, `TabIndex`, `TabGroup`).
#![forbid(unsafe_code)]

use bevy_ecs::prelude::*;
use bevy_input_focus::tab_navigation::{TabGroup, TabIndex};
use bevy_input_focus::{FocusCause, InputFocus, InputFocusVisible};
use bevy_picking::hover::Hovered;
use bevy_ui::{ComputedNode, InteractionDisabled, Pressed, RelativeCursorPosition};

/// Read-only computed layout geometry (`20 B`, align `4`) mirrored from Bevy [`ComputedNode`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct UiComputed {
    /// Physical node width/height `[w, h]`.
    pub size: [f32; 2],
    /// Physical content width/height `[w, h]`.
    pub content_size: [f32; 2],
    /// Inverse display scale factor (`1.0 / scale`).
    pub inverse_scale_factor: f32,
}

/// Read-only normalized cursor coordinates (`12 B`, align `4`) mirrored from [`RelativeCursorPosition`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
pub struct UiCursorRel {
    /// Cursor position normalized to `[-0.5, 0.5]` when known (`[0.0, 0.0]` otherwise).
    pub normalized: [f32; 2],
    /// `1` when [`RelativeCursorPosition::normalized`] is `Some(_)`, else `0`.
    pub has_normalized: u8,
    /// `1` when the pointer hovers an unclipped region of this node.
    pub cursor_over: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 2],
}

/// `@sparse` ZST tag mirrored from Bevy [`Hovered`]`(true)`.
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(storage = "SparseSet")]
pub struct UiHovered;

/// `@sparse` ZST tag mirrored from Bevy [`Pressed`].
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(storage = "SparseSet")]
pub struct UiPressed;

/// `@sparse` ZST tag synced with Bevy [`InteractionDisabled`].
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(storage = "SparseSet")]
pub struct UiInteractionDisabled;

/// Singleton POD focus resource (`16 B`, align `8`) synchronized with Bevy [`InputFocus`] and
/// [`InputFocusVisible`].
#[repr(C)]
#[derive(Resource, Copy, Clone, Debug, PartialEq, Eq)]
pub struct UiFocusState {
    /// Currently focused entity (`Entity::PLACEHOLDER` / `0` bits when none).
    pub focused: Entity,
    /// Non-zero when keyboard focus ring indicators should be displayed.
    pub visible_ring: u8,
    /// Explicit alignment padding.
    pub _pad: [u8; 7],
}

impl Default for UiFocusState {
    fn default() -> Self {
        Self {
            focused: Entity::PLACEHOLDER,
            visible_ring: 0,
            _pad: [0; 7],
        }
    }
}

/// POD keyboard tab-order component (`8 B`, align `4`) synced with Bevy [`TabIndex`] and [`TabGroup`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UiTabStop {
    /// Tab index within the containing group (default `0`).
    pub index: i32,
    /// Tab group order (`0` = primary window/default).
    pub group: u8,
    /// Non-zero if this entity acts as a modal tab-trap group.
    pub modal: u8,
    /// Explicit trailing alignment padding.
    pub _pad: [u8; 2],
}

const _: () = {
    assert!(core::mem::size_of::<UiComputed>() == 20);
    assert!(core::mem::align_of::<UiComputed>() == 4);
    assert!(core::mem::size_of::<UiCursorRel>() == 12);
    assert!(core::mem::align_of::<UiCursorRel>() == 4);
    assert!(core::mem::size_of::<UiFocusState>() == 16);
    assert!(core::mem::align_of::<UiFocusState>() == 8);
    assert!(core::mem::size_of::<UiTabStop>() == 8);
    assert!(core::mem::align_of::<UiTabStop>() == 4);
};

/// Mirrors Bevy [`ComputedNode`] -> read-only [`UiComputed`] in `PostUpdate`.
pub(crate) fn sync_ui_computed(
    mut commands: Commands,
    q: Query<(Entity, &ComputedNode, Option<&mut UiComputed>), Changed<ComputedNode>>,
) {
    for (ent, computed, existing) in q {
        let next = UiComputed {
            size: computed.size().to_array(),
            content_size: computed.content_size().to_array(),
            inverse_scale_factor: computed.inverse_scale_factor(),
        };
        if let Some(mut dst) = existing {
            if *dst != next {
                *dst = next;
            }
        } else {
            commands.entity(ent).insert(next);
        }
    }
}

/// Mirrors Bevy [`RelativeCursorPosition`] -> [`UiCursorRel`] (ensuring [`RelativeCursorPosition`]
/// exists when scripts spawn entities with [`UiCursorRel`]).
pub(crate) fn sync_ui_cursor_rel(
    mut commands: Commands,
    added: Query<Entity, (With<UiCursorRel>, Without<RelativeCursorPosition>)>,
    mut q: Query<(&RelativeCursorPosition, &mut UiCursorRel), Changed<RelativeCursorPosition>>,
) {
    for ent in added {
        commands.entity(ent).insert(RelativeCursorPosition::default());
    }
    for (rel, mut dst) in &mut q {
        let (norm, has) = match rel.normalized {
            Some(v) => (v.to_array(), 1u8),
            None => ([0.0, 0.0], 0u8),
        };
        let next = UiCursorRel {
            normalized: norm,
            has_normalized: has,
            cursor_over: u8::from(rel.cursor_over),
            _pad: [0; 2],
        };
        if *dst != next {
            *dst = next;
        }
    }
}

/// Mirrors picking [`Hovered`] and [`Pressed`] into sparse [`UiHovered`] / [`UiPressed`] tags.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_pointer_tags(
    mut commands: Commands,
    hovered_changed: Query<(Entity, &Hovered, Has<UiHovered>), Changed<Hovered>>,
    pressed_added: Query<Entity, (With<Pressed>, Without<UiPressed>)>,
    mut pressed_removed: RemovedComponents<Pressed>,
    has_pressed_tag: Query<(), With<UiPressed>>,
    mut disabled_removed: RemovedComponents<UiInteractionDisabled>,
    added_disabled: Query<Entity, (Added<UiInteractionDisabled>, Without<InteractionDisabled>)>,
) {
    for (ent, hov, has_tag) in hovered_changed {
        if hov.get() && !has_tag {
            commands.entity(ent).insert(UiHovered);
        } else if !hov.get() && has_tag {
            commands.entity(ent).remove::<UiHovered>();
        }
    }
    for ent in pressed_added {
        commands.entity(ent).insert(UiPressed);
    }
    for ent in pressed_removed.read() {
        if has_pressed_tag.contains(ent) {
            commands.entity(ent).remove::<UiPressed>();
        }
    }
    for ent in added_disabled {
        commands.entity(ent).insert(InteractionDisabled);
    }
    for ent in disabled_removed.read() {
        if let Ok(mut ec) = commands.get_entity(ent) {
            ec.remove::<InteractionDisabled>();
        }
    }
}

/// Bidirectionally syncs [`UiFocusState`] <-> Bevy [`InputFocus`] & [`InputFocusVisible`].
pub(crate) fn sync_ui_focus_state(
    mut pod: ResMut<UiFocusState>,
    focus: Option<ResMut<InputFocus>>,
    visible: Option<ResMut<InputFocusVisible>>,
    mut last: Local<(Option<Entity>, bool)>,
) {
    let (Some(mut focus), Some(mut visible)) = (focus, visible) else {
        return;
    };
    let pod_focused = (pod.focused != Entity::PLACEHOLDER && pod.focused.to_bits() != 0)
        .then_some(pod.focused);
    let pod_val = (pod_focused, pod.visible_ring != 0);
    let bevy_val = (focus.get(), visible.0);
    if pod.is_changed() && pod_val != *last {
        if bevy_val.0 != pod_val.0 {
            if let Some(target) = pod_val.0 {
                focus.set(target, FocusCause::Navigated);
            } else {
                focus.clear();
            }
        }
        if bevy_val.1 != pod_val.1 {
            visible.0 = pod_val.1;
        }
        *last = pod_val;
    } else if bevy_val != *last {
        let next = UiFocusState {
            focused: bevy_val.0.unwrap_or(Entity::PLACEHOLDER),
            visible_ring: u8::from(bevy_val.1),
            _pad: [0; 7],
        };
        if *pod != next {
            *pod = next;
        }
        *last = bevy_val;
    }
}

/// Syncs [`UiTabStop`] -> Bevy [`TabIndex`] and [`TabGroup`].
pub(crate) fn sync_ui_tab_stops(
    mut commands: Commands,
    q: Query<(Entity, &UiTabStop), Changed<UiTabStop>>,
    mut removed: RemovedComponents<UiTabStop>,
) {
    for (ent, tab) in q {
        if tab.modal != 0 || tab.group != 0 {
            commands.entity(ent).insert((
                TabIndex(tab.index),
                TabGroup {
                    order: i32::from(tab.group),
                    modal: tab.modal != 0,
                },
            ));
        } else {
            commands.entity(ent).insert(TabIndex(tab.index));
        }
    }
    for ent in removed.read() {
        if let Ok(mut ec) = commands.get_entity(ent) {
            ec.remove::<(TabIndex, TabGroup)>();
        }
    }
}
