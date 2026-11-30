//! Pointer picking synchronization & event forwarding (`bevy_picking`).
#![forbid(unsafe_code)]

use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_math::Vec3;
use bevy_picking::Pickable;
use bevy_picking::events::{PointerClick, PointerOut, PointerOver, PointerPress, PointerRelease};
use bevy_picking::pointer::PointerButton;

use crate::sync_util::sync_tag_component;

/// Zero-sized POD tag marking an entity as pointer-pickable (`bevy_picking::Pickable`).
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KalpaPickable;

/// Compact POD payload (`24 B`, align `4`) forwarded from Bevy pointer events into Kratu / host queues.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PointerEventPayload {
    /// Screen-space pointer position `[x, y]`.
    pub position: [f32; 2],
    /// World-space hit position `[x, y, z]` (`[0.0; 3]` when unavailable).
    pub world_pos: [f32; 3],
    /// Pointer button (`0 = Primary`, `1 = Secondary`, `2 = Middle`, `255 = None`).
    pub button: u8,
    /// Consecutive press/click count (`0` for release/over/out).
    pub count: u8,
    /// Explicit zero padding (`24 B`).
    pub _pad: [u8; 2],
}

/// Forwarded picking event buffered into `Messages<KalpaPointerEvent>` and [`PendingPointerEvents`].
#[derive(Message, Copy, Clone, Debug, PartialEq)]
pub struct KalpaPointerEvent {
    /// Canonical event name (`"pointer_press"`, `"pointer_release"`, `"pointer_click"`, `"pointer_over"`, `"pointer_out"`).
    pub event_name: &'static str,
    /// Target entity that received the pointer event.
    pub target: Entity,
    /// Exact `24 B` POD payload.
    pub payload: PointerEventPayload,
}

/// Host-side buffer collecting [`KalpaPointerEvent`]s triggered on [`KalpaPickable`] entities so
/// `kalpa_runtime` can forward them to Kratu `entity event`s.
#[derive(Resource, Default, Debug)]
pub struct PendingPointerEvents {
    /// Queued pointer events awaiting dispatch or consumption.
    pub events: Vec<KalpaPointerEvent>,
}

impl PendingPointerEvents {
    /// Drains all queued pointer events into an iterator.
    pub fn drain(&mut self) -> std::vec::Drain<'_, KalpaPointerEvent> {
        self.events.drain(..)
    }
}

#[inline]
fn encode_button(btn: PointerButton) -> u8 {
    match btn {
        PointerButton::Primary => 0,
        PointerButton::Secondary => 1,
        PointerButton::Middle => 2,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn record_pointer_event(
    event_name: &'static str,
    target: Entity,
    position: [f32; 2],
    world_pos: Option<Vec3>,
    button: u8,
    count: u8,
    pickables: &Query<(), With<KalpaPickable>>,
    pending: &mut PendingPointerEvents,
    writer: &mut MessageWriter<KalpaPointerEvent>,
) {
    if !pickables.contains(target) {
        return;
    }
    let ev = KalpaPointerEvent {
        event_name,
        target,
        payload: PointerEventPayload {
            position,
            world_pos: world_pos.unwrap_or(Vec3::ZERO).to_array(),
            button,
            count,
            _pad: [0; 2],
        },
    };
    pending.events.push(ev);
    writer.write(ev);
}

pub(crate) fn on_pointer_press(
    ev: On<PointerPress>,
    pickables: Query<(), With<KalpaPickable>>,
    mut pending: ResMut<PendingPointerEvents>,
    mut writer: MessageWriter<KalpaPointerEvent>,
) {
    record_pointer_event(
        "pointer_press",
        ev.entity,
        ev.pointer.position.to_array(),
        ev.hit.position,
        encode_button(ev.button),
        ev.count,
        &pickables,
        &mut pending,
        &mut writer,
    );
}

pub(crate) fn on_pointer_release(
    ev: On<PointerRelease>,
    pickables: Query<(), With<KalpaPickable>>,
    mut pending: ResMut<PendingPointerEvents>,
    mut writer: MessageWriter<KalpaPointerEvent>,
) {
    record_pointer_event(
        "pointer_release",
        ev.entity,
        ev.pointer.position.to_array(),
        ev.hit.position,
        encode_button(ev.button),
        0,
        &pickables,
        &mut pending,
        &mut writer,
    );
}

pub(crate) fn on_pointer_click(
    ev: On<PointerClick>,
    pickables: Query<(), With<KalpaPickable>>,
    mut pending: ResMut<PendingPointerEvents>,
    mut writer: MessageWriter<KalpaPointerEvent>,
) {
    record_pointer_event(
        "pointer_click",
        ev.entity,
        ev.pointer.position.to_array(),
        ev.hit.position,
        encode_button(ev.button),
        ev.count,
        &pickables,
        &mut pending,
        &mut writer,
    );
}

pub(crate) fn on_pointer_over(
    ev: On<PointerOver>,
    pickables: Query<(), With<KalpaPickable>>,
    mut pending: ResMut<PendingPointerEvents>,
    mut writer: MessageWriter<KalpaPointerEvent>,
) {
    record_pointer_event(
        "pointer_over",
        ev.entity,
        ev.pointer.position.to_array(),
        ev.hit.position,
        u8::MAX,
        0,
        &pickables,
        &mut pending,
        &mut writer,
    );
}

pub(crate) fn on_pointer_out(
    ev: On<PointerOut>,
    pickables: Query<(), With<KalpaPickable>>,
    mut pending: ResMut<PendingPointerEvents>,
    mut writer: MessageWriter<KalpaPointerEvent>,
) {
    record_pointer_event(
        "pointer_out",
        ev.entity,
        ev.pointer.position.to_array(),
        ev.hit.position,
        u8::MAX,
        0,
        &pickables,
        &mut pending,
        &mut writer,
    );
}

/// Bundled `SystemParam` for [`KalpaPickable`] tag synchronization.
#[derive(SystemParam)]
pub(crate) struct PickingSyncParams<'w, 's> {
    added: Query<'w, 's, Entity, (With<KalpaPickable>, Without<Pickable>)>,
    removed: RemovedComponents<'w, 's, KalpaPickable>,
}

impl PickingSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands) {
        sync_tag_component::<KalpaPickable, Pickable>(commands, &self.added, &mut self.removed);
    }
}

/// Clears any unconsumed [`PendingPointerEvents`] in `Last` so standalone `KalpaSyncPlugin` apps
/// without `kalpa_runtime` never accumulate pointer events unboundedly.
pub(crate) fn clear_pending_pointer_events(mut pending: ResMut<PendingPointerEvents>) {
    if !pending.events.is_empty() {
        pending.events.clear();
    }
}

/// Run condition returning `true` only when [`PendingPointerEvents`] has queued events to clear.
#[inline]
pub(crate) fn has_pending_pointer_events(pending: Res<PendingPointerEvents>) -> bool {
    !pending.events.is_empty()
}

const _: () = {
    assert!(core::mem::size_of::<PointerEventPayload>() == 24);
    assert!(core::mem::align_of::<PointerEventPayload>() == 4);
};
