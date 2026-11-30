//! Typed `#[repr(C)]` `EntityEvent` payloads with Bevy `0.20.1` auto-propagation,
//! `bevy_ui_widgets` observer bridges, and `KalpaPendingHostEvents` JIT forwarding.
#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};

use bevy_ecs::prelude::*;
use bevy_feathers::controls::{ColorPlaneValue, OptionIndex};
use bevy_text::EditableText;
use bevy_ui::Checked;
use bevy_ui_widgets::{Activate, Checkbox, ListBox, RadioButton, RadioGroup, RequestClose, Slider, ValueChange};

use crate::KalpaPendingHostEvents;
use crate::feathers::containers::UiDialog;
use crate::feathers::controls::{
    UiButton, UiCheckbox, UiColorPlane, UiColorSlider, UiColorSwatchGrid, UiLastSyncedBool,
    UiLastSyncedF32, UiLastSyncedF64, UiLastSyncedI32, UiLastSyncedText, UiLazyMenu, UiListView,
    UiMenuItem, UiNumberInput, UiRadioButton, UiRadioGroup, UiSelect, UiSlider, UiTextInput,
    UiToggleSwitch,
};
use crate::ui::pool::{UiPool, UiTextHandle};

/// Safely encodes a field slice into `buf` at `offset`.
#[inline]
fn put_bytes<const N: usize>(buf: &mut [u8], offset: usize, bytes: [u8; N]) {
    if let Some(dst) = buf.get_mut(offset..offset + N) {
        dst.copy_from_slice(&bytes);
    }
}

/// Entity-targeted activation event (`16 B`, align `8`) emitted by buttons and menu triggers.
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiActivate {
    /// Target entity that activated or triggered the action.
    #[event_target]
    pub entity: Entity,
    /// Activation source discriminant (`0 = Pointer/Key, 1 = Primary/Default`).
    pub source: u32,
}

impl Default for UiActivate {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            source: 0,
        }
    }
}

impl UiActivate {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, source), self.source.to_ne_bytes());
        buf
    }
}

/// Entity-targeted continuous/step value change event (`24 B`, align `8`) emitted by sliders,
/// number inputs, radio groups, lists, and color pickers.
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiValueChange {
    /// Source widget entity.
    #[event_target]
    pub entity: Entity,
    /// Double-precision numeric value (`NumberInput`).
    pub value_f64: f64,
    /// Single-precision scalar value (`Slider` / `ColorSlider` / `ColorPlane::x`).
    pub value: f32,
    /// Integer selection index (`RadioGroup` / `ListView` / `ColorSwatchGrid`).
    pub index: i32,
}

impl Default for UiValueChange {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            value_f64: 0.0,
            value: 0.0,
            index: -1,
        }
    }
}

impl UiValueChange {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, value_f64), self.value_f64.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, value), self.value.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, index), self.index.to_ne_bytes());
        buf
    }
}

/// Entity-targeted final-commit numeric event (`24 B`, align `8`) emitted on drag end / blur.
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiValueCommit {
    /// Source widget entity.
    #[event_target]
    pub entity: Entity,
    /// Final double-precision value.
    pub value_f64: f64,
    /// Final single-precision scalar value.
    pub value: f32,
    /// Final integer selection index.
    pub index: i32,
}

impl Default for UiValueCommit {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            value_f64: 0.0,
            value: 0.0,
            index: -1,
        }
    }
}

impl UiValueCommit {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, value_f64), self.value_f64.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, value), self.value.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, index), self.index.to_ne_bytes());
        buf
    }
}

/// Entity-targeted boolean state change event (`16 B`, align `8`) emitted by checkboxes and toggles.
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiCheckedChange {
    /// Target checkbox / toggle switch entity.
    #[event_target]
    pub entity: Entity,
    /// New boolean state (`0 = unchecked`, non-zero = checked).
    pub checked: u8,
}

impl Default for UiCheckedChange {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            checked: 0,
        }
    }
}

impl UiCheckedChange {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, checked), [self.checked]);
        buf
    }
}

/// Entity-targeted live text-edit change event (`16 B`, align `8`) emitted by [`UiTextInput`].
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiTextChange {
    /// Target text input entity.
    #[event_target]
    pub entity: Entity,
    /// Updated [`UiPool`] text handle when pooled (or `UiTextHandle::NONE`).
    pub text_handle: UiTextHandle,
    /// Current UTF-8 byte length.
    pub len: u32,
}

impl Default for UiTextChange {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            text_handle: UiTextHandle::NONE,
            len: 0,
        }
    }
}

impl UiTextChange {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, text_handle), self.text_handle.id.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, len), self.len.to_ne_bytes());
        buf
    }
}

/// Entity-targeted text submission event (`16 B`, align `8`) emitted on Enter/commit.
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiTextSubmit {
    /// Target text input entity.
    #[event_target]
    pub entity: Entity,
    /// Submitted [`UiPool`] text handle when pooled.
    pub text_handle: UiTextHandle,
    /// Submitted UTF-8 byte length.
    pub len: u32,
}

impl Default for UiTextSubmit {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            text_handle: UiTextHandle::NONE,
            len: 0,
        }
    }
}

impl UiTextSubmit {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, text_handle), self.text_handle.id.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, len), self.len.to_ne_bytes());
        buf
    }
}

/// Entity-targeted menu/select item activation event (`16 B`, align `8`).
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiMenuSelect {
    /// Target select/menu entity.
    #[event_target]
    pub entity: Entity,
    /// Zero-based item index (`-1` when unset).
    pub item_index: i32,
    /// Optional caller-assigned item ID.
    pub item_id: u32,
}

impl Default for UiMenuSelect {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            item_index: -1,
            item_id: 0,
        }
    }
}

impl UiMenuSelect {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, item_index), self.item_index.to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, item_id), self.item_id.to_ne_bytes());
        buf
    }
}

/// Entity-targeted dialog close request event (`16 B`, align `8`).
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiDialogClose {
    /// Target [`UiDialog`] entity requesting closure.
    #[event_target]
    pub entity: Entity,
    /// Close reason (`0 = Action/Esc, 1 = Backdrop/Dismiss`).
    pub reason: u8,
}

impl Default for UiDialogClose {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            reason: 0,
        }
    }
}

impl UiDialogClose {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, reason), [self.reason]);
        buf
    }
}

/// Entity-targeted lazy menu opening event (`16 B`, align `8`).
#[repr(C)]
#[derive(EntityEvent, Copy, Clone, Debug, PartialEq, Eq)]
#[entity_event(propagate, auto_propagate)]
pub struct UiLazyMenuOpen {
    /// Target [`UiLazyMenu`] entity opening its popup.
    #[event_target]
    pub entity: Entity,
    /// Caller-assigned menu ID.
    pub menu_id: u32,
}

impl Default for UiLazyMenuOpen {
    fn default() -> Self {
        Self {
            entity: Entity::PLACEHOLDER,
            menu_id: 0,
        }
    }
}

impl UiLazyMenuOpen {
    /// Serializes this event's exact `#[repr(C)]` layout with zero uninitialized padding.
    pub fn to_pod_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; size_of::<Self>()];
        put_bytes(&mut buf, offset_of!(Self, entity), self.entity.to_bits().to_ne_bytes());
        put_bytes(&mut buf, offset_of!(Self, menu_id), self.menu_id.to_ne_bytes());
        buf
    }
}

const _: () = {
    assert!(size_of::<UiActivate>() == 16 && align_of::<UiActivate>() == 8);
    assert!(size_of::<UiValueChange>() == 24 && align_of::<UiValueChange>() == 8);
    assert!(size_of::<UiValueCommit>() == 24 && align_of::<UiValueCommit>() == 8);
    assert!(size_of::<UiCheckedChange>() == 16 && align_of::<UiCheckedChange>() == 8);
    assert!(size_of::<UiTextChange>() == 16 && align_of::<UiTextChange>() == 8);
    assert!(size_of::<UiTextSubmit>() == 16 && align_of::<UiTextSubmit>() == 8);
    assert!(size_of::<UiMenuSelect>() == 16 && align_of::<UiMenuSelect>() == 8);
    assert!(size_of::<UiDialogClose>() == 16 && align_of::<UiDialogClose>() == 8);
    assert!(size_of::<UiLazyMenuOpen>() == 16 && align_of::<UiLazyMenuOpen>() == 8);
};

#[inline]
fn emit_ui_event<E: EntityEvent + Copy>(
    commands: &mut Commands,
    pending: &mut KalpaPendingHostEvents,
    event_name: &'static str,
    target: Entity,
    ev: E,
    pod_bytes: Vec<u8>,
) where
    for<'a> E::Trigger<'a>: Default,
{
    commands.trigger(ev);
    pending.push_bytes(event_name, target, pod_bytes, true);
}

#[allow(clippy::too_many_arguments)]
fn on_widget_activate(
    ev: On<Activate>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    q_btn: Query<Option<&UiButton>>,
    q_mi: Query<&UiMenuItem>,
    mut q_lm: Query<&mut UiLazyMenu>,
) {
    let target = ev.entity;
    if let Ok(mut lm) = q_lm.get_mut(target) {
        lm.open = 1;
        let out = UiLazyMenuOpen {
            entity: target,
            menu_id: lm.menu_id,
        };
        emit_ui_event(
            &mut commands,
            &mut pending,
            "UiLazyMenuOpen",
            target,
            out,
            out.to_pod_bytes(),
        );
        return;
    }
    if let Ok(mi) = q_mi.get(target) {
        let out = UiMenuSelect {
            entity: target,
            item_index: -1,
            item_id: mi.item_id,
        };
        emit_ui_event(
            &mut commands,
            &mut pending,
            "UiMenuSelect",
            target,
            out,
            out.to_pod_bytes(),
        );
        return;
    }
    let source = q_btn
        .get(target)
        .ok()
        .flatten()
        .map_or(0, |b| u32::from(b.variant));
    let out = UiActivate {
        entity: target,
        source,
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiActivate",
        target,
        out,
        out.to_pod_bytes(),
    );
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn on_widget_value_change_f32(
    ev: On<ValueChange<f32>>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    mut sliders: Query<(Option<&mut UiSlider>, Option<&mut UiColorSlider>), With<Slider>>,
    mut last_q: Query<&mut UiLastSyncedF32>,
) {
    let target = ev.source;
    let val = ev.value;
    if let Ok((sl_opt, csl_opt)) = sliders.get_mut(target) {
        if let Some(mut sl) = sl_opt
            && (sl.value - val).abs() > f32::EPSILON
        {
            sl.value = val;
        }
        if let Some(mut csl) = csl_opt
            && (csl.value - val).abs() > f32::EPSILON
        {
            csl.value = val;
        }
        if let Ok(mut last) = last_q.get_mut(target) {
            last.0 = val;
        } else {
            commands.entity(target).insert(UiLastSyncedF32(val));
        }
        commands
            .entity(target)
            .insert(bevy_ui_widgets::SliderValue(val));
    }
    let change = UiValueChange {
        entity: target,
        value_f64: f64::from(val),
        value: val,
        index: -1,
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiValueChange",
        target,
        change,
        change.to_pod_bytes(),
    );
    if ev.is_final {
        let commit = UiValueCommit {
            entity: target,
            value_f64: f64::from(val),
            value: val,
            index: -1,
        };
        emit_ui_event(
            &mut commands,
            &mut pending,
            "UiValueCommit",
            target,
            commit,
            commit.to_pod_bytes(),
        );
    }
}

#[allow(clippy::type_complexity)]
fn on_widget_value_change_f64(
    ev: On<ValueChange<f64>>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    mut numbers: Query<&mut UiNumberInput>,
    mut last_q: Query<&mut UiLastSyncedF64>,
) {
    let target = ev.source;
    let val = ev.value;
    if let Ok(mut ni) = numbers.get_mut(target) {
        if (ni.value - val).abs() > 1e-12 {
            ni.value = val;
        }
        if let Ok(mut last) = last_q.get_mut(target) {
            last.0 = val;
        } else {
            commands.entity(target).insert(UiLastSyncedF64(val));
        }
        commands
            .entity(target)
            .insert(bevy_feathers::controls::NumberInputValue::F64(val));
    }
    let change = UiValueChange {
        entity: target,
        value_f64: val,
        value: val as f32,
        index: -1,
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiValueChange",
        target,
        change,
        change.to_pod_bytes(),
    );
    if ev.is_final {
        let commit = UiValueCommit {
            entity: target,
            value_f64: val,
            value: val as f32,
            index: -1,
        };
        emit_ui_event(
            &mut commands,
            &mut pending,
            "UiValueCommit",
            target,
            commit,
            commit.to_pod_bytes(),
        );
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn on_widget_value_change_bool(
    ev: On<ValueChange<bool>>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    mut cbs: Query<(Option<&mut UiCheckbox>, Option<&mut UiToggleSwitch>, Option<&mut UiLastSyncedBool>), With<Checkbox>>,
) {
    let target = ev.source;
    let checked = ev.value;
    if let Ok((cb_opt, sw_opt, last_opt)) = cbs.get_mut(target) {
        let byte = u8::from(checked);
        if let Some(mut cb) = cb_opt
            && cb.checked != byte
        {
            cb.checked = byte;
        }
        if let Some(mut sw) = sw_opt
            && sw.checked != byte
        {
            sw.checked = byte;
        }
        if let Some(mut last) = last_opt {
            *last = UiLastSyncedBool(checked);
        } else {
            commands.entity(target).insert(UiLastSyncedBool(checked));
        }
        if checked {
            commands.entity(target).insert(Checked);
        } else {
            commands.entity(target).remove::<Checked>();
        }
    }
    let out = UiCheckedChange {
        entity: target,
        checked: u8::from(checked),
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiCheckedChange",
        target,
        out,
        out.to_pod_bytes(),
    );
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn on_widget_value_change_entity(
    ev: On<ValueChange<Entity>>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    q_opt: Query<(Option<&OptionIndex>, Option<&UiRadioButton>)>,
    mut q_rg: Query<(&mut UiRadioGroup, Option<&mut UiLastSyncedI32>), With<RadioGroup>>,
    mut q_sel: Query<(&mut UiSelect, Option<&mut UiLastSyncedI32>), Without<RadioGroup>>,
    mut q_lv: Query<(&mut UiListView, Option<&mut UiLastSyncedI32>), (With<ListBox>, Without<UiSelect>, Without<RadioGroup>)>,
    mut q_grid: Query<&mut UiColorSwatchGrid>,
) {
    let target = ev.source;
    let chosen = ev.value;
    let index = q_opt
        .get(chosen)
        .ok()
        .and_then(|(oi, rb)| {
            oi.and_then(|o| i32::try_from(o.0).ok())
                .or_else(|| rb.map(|r| r.value_index))
        })
        .unwrap_or(-1);

    if let Ok((mut rg, last_opt)) = q_rg.get_mut(target) {
        rg.selected_index = index;
        if let Some(mut l) = last_opt {
            l.0 = index;
        }
    }
    if let Ok(mut grid) = q_grid.get_mut(target) {
        grid.selected_index = index;
    }
    if let Ok((mut sel, last_opt)) = q_sel.get_mut(target) {
        sel.selected_index = index;
        sel.open = 0;
        if let Some(mut l) = last_opt {
            l.0 = index;
        }
        let m = UiMenuSelect {
            entity: target,
            item_index: index,
            item_id: u32::try_from(index.max(0)).unwrap_or(0),
        };
        emit_ui_event(
            &mut commands,
            &mut pending,
            "UiMenuSelect",
            target,
            m,
            m.to_pod_bytes(),
        );
        return;
    }
    if let Ok((mut lv, last_opt)) = q_lv.get_mut(target) {
        lv.selected_index = index;
        if let Some(mut l) = last_opt {
            l.0 = index;
        }
    }

    let change = UiValueChange {
        entity: target,
        value_f64: f64::from(index),
        value: index as f32,
        index,
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiValueChange",
        target,
        change,
        change.to_pod_bytes(),
    );
}

#[allow(clippy::type_complexity)]
fn on_widget_color_plane_change(
    ev: On<ValueChange<bevy_math::Vec2>>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    mut planes: Query<(&mut UiColorPlane, Option<&mut ColorPlaneValue>)>,
) {
    let target = ev.source;
    if let Ok((mut cp, val_opt)) = planes.get_mut(target) {
        cp.x = ev.value.x;
        cp.y = ev.value.y;
        if let Some(mut val) = val_opt {
            val.0.x = ev.value.x;
            val.0.y = ev.value.y;
        }
    }
    let change = UiValueChange {
        entity: target,
        value_f64: f64::from(ev.value.x),
        value: ev.value.x,
        index: -1,
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiValueChange",
        target,
        change,
        change.to_pod_bytes(),
    );
}

fn on_widget_dialog_request_close(
    ev: On<RequestClose>,
    mut commands: Commands,
    mut pending: ResMut<KalpaPendingHostEvents>,
    mut dialogs: Query<&mut UiDialog>,
) {
    let target = ev.source;
    if let Ok(mut d) = dialogs.get_mut(target) {
        d.open = 0;
    }
    let out = UiDialogClose {
        entity: target,
        reason: 0,
    };
    emit_ui_event(
        &mut commands,
        &mut pending,
        "UiDialogClose",
        target,
        out,
        out.to_pod_bytes(),
    );
}

/// Syncs user keyboard edits inside Bevy [`EditableText`] back into [`UiTextInput`] and [`UiPool`],
/// emitting [`UiTextChange`] without feedback loops.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_editable_text_back(
    mut commands: Commands,
    mut pool: ResMut<UiPool>,
    mut pending: ResMut<KalpaPendingHostEvents>,
    mut q: Query<
        (
            Entity,
            &EditableText,
            &mut UiTextInput,
            Option<&mut UiLastSyncedText>,
        ),
        Changed<EditableText>,
    >,
) {
    for (ent, ed, mut ti, last_opt) in &mut q {
        let current = ed.value().to_string();
        if last_opt.as_ref().is_some_and(|l| l.0 == current) {
            continue;
        }
        if let Some(mut last) = last_opt {
            last.0.clear();
            last.0.push_str(&current);
        } else {
            commands.entity(ent).insert(UiLastSyncedText(current.clone()));
        }
        if ti.pool_handle.id != 0 {
            let _ = pool.set_text(ti.pool_handle, &current);
        }
        if ti.text.as_str() != current {
            ti.text = kalpa_abi::InlineStr::from_str_trunc(&current);
        }
        let change = UiTextChange {
            entity: ent,
            text_handle: ti.pool_handle,
            len: u32::try_from(current.len()).unwrap_or(u32::MAX),
        };
        emit_ui_event(
            &mut commands,
            &mut pending,
            "UiTextChange",
            ent,
            change,
            change.to_pod_bytes(),
        );
    }
}

/// Suppresses dead-code on internal radio marker import in headless checks while registering
/// Bevy `bevy_ui_widgets` observers bridging widget events -> Kalpa POD & `KalpaPendingHostEvents`.
pub(crate) fn register_ui_event_observers(app: &mut bevy_app::App) {
    let _ = size_of::<RadioButton>();
    app.add_observer(on_widget_activate)
        .add_observer(on_widget_value_change_f32)
        .add_observer(on_widget_value_change_f64)
        .add_observer(on_widget_value_change_bool)
        .add_observer(on_widget_value_change_entity)
        .add_observer(on_widget_color_plane_change)
        .add_observer(on_widget_dialog_request_close);
}
