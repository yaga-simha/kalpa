//! Complete Bevy `0.20.1` `bevy_feathers` & `bevy_ui_widgets` interactive controls with
//! anti-ping-pong two-way state binding and custom `NumberInput` unit formats.
#![forbid(unsafe_code)]

use bevy_asset::Handle;
use bevy_camera::visibility::Visibility;
use bevy_ecs::hierarchy::{ChildOf, Children};
use bevy_ecs::prelude::*;
use bevy_feathers::constants::size;
use bevy_feathers::controls::{
    ButtonVariant, ColorChannel, ColorPlaneValue, ColorSwatchValue, HardLimit, NumberInputPrecision,
    NumberInputRange, NumberInputStep, NumberInputUnits, NumberInputValue, OptionIndex,
    SliderBaseColor, StandardUnitItem, StandardUnitKind, UnitsRegistry,
};
use bevy_feathers::focus::FocusIndicator;
use bevy_feathers::font_styles::InheritableFont;
use bevy_feathers::rounded_corners::RoundedCorners;
use bevy_feathers::theme::{InheritableThemeTextColor, ThemeBackgroundColor, ThemeBorderColor};
use bevy_feathers::tokens;
use bevy_input_focus::tab_navigation::{TabGroup, TabIndex};
use bevy_picking::hover::Hovered;
use bevy_text::{EditableText, FontWeight, TextLayout, TextReadWriteMode};
use bevy_ui::widget::Text;
use bevy_ui::{
    AlignItems, Checked, Display, FlexDirection, InteractionDisabled, JustifyContent, Node,
    Overflow, PositionType, RepeatedGridTrack, Selected, UiRect, percent, px,
};
use bevy_ui_widgets::{
    Button, Checkbox, ControlOrientation, ListBox, ListBoxMultiSelect, ListItem, MenuButton,
    MenuItem, MenuPopup, RadioButton, RadioGroup, Scrollbar, Slider, SliderOrientation,
    SliderPrecision, SliderRange, SliderStep, SliderValue, TextInput, TrackClick,
};
use kalpa_abi::InlineStr;

use crate::feathers::slots::{
    UiInternalChild, UiSlot, UiSlotTargets, attach_slotted_children,
    snapshot_and_detach_user_children,
};
use crate::linear_rgba_color;
use crate::ui::pool::{UiPool, UiSliceHandle, UiTextHandle};

/// Feathers push button (`140 B`, align `4`). Emits `UiActivate` when clicked or activated via Enter/Space.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiButton {
    /// Inline button label (used when `pool_handle.id == 0`).
    pub label: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `label`.
    pub pool_handle: UiTextHandle,
    /// `0 = Normal`, `1 = Primary`, `2 = Plain`.
    pub variant: u8,
    /// `0 = All`, `1 = None`, `2 = Left`, `3 = Right`, `4 = Top`, `5 = Bottom`.
    pub corners: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: u8,
}

/// Feathers checkbox with caption (`140 B`, align `4`). Emits `UiCheckedChange` and binds `checked`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiCheckbox {
    /// Inline checkbox caption (used when `pool_handle.id == 0`).
    pub label: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `label`.
    pub pool_handle: UiTextHandle,
    /// Non-zero checks the box (`Checked`).
    pub checked: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

/// Feathers pill toggle switch (`4 B`, align `4`). Emits `UiCheckedChange` and binds `checked`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiToggleSwitch {
    /// Non-zero switches toggle ON (`Checked`).
    pub checked: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

/// Mutually exclusive radio group container (`8 B`, align `4`). Emits `UiValueChange`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiRadioGroup {
    /// 0-based selected [`UiRadioButton::value_index`] (`-1` = none).
    pub selected_index: i32,
    /// Non-zero disables radio selection changes.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 3],
}

impl Default for UiRadioGroup {
    fn default() -> Self {
        Self {
            selected_index: -1,
            disabled: 0,
            _pad: [0; 3],
        }
    }
}

/// Individual radio button within a [`UiRadioGroup`] (`144 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiRadioButton {
    /// Inline radio caption (used when `pool_handle.id == 0`).
    pub label: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `label`.
    pub pool_handle: UiTextHandle,
    /// Integer index assigned to this option.
    pub value_index: i32,
    /// Non-zero marks this option selected.
    pub checked: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

/// Continuous or stepped Feathers slider (`24 B`, align `4`). Emits `UiValueChange`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiSlider {
    /// Current slider value.
    pub value: f32,
    /// Minimum range value.
    pub min: f32,
    /// Maximum range value.
    pub max: f32,
    /// Step increment for keyboard/step clicks.
    pub step: f32,
    /// Decimal rounding precision (`-1` = unrounded).
    pub precision: i32,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 3],
}

impl Default for UiSlider {
    fn default() -> Self {
        Self {
            value: 0.0,
            min: 0.0,
            max: 1.0,
            step: 0.01,
            precision: 2,
            disabled: 0,
            _pad: [0; 3],
        }
    }
}

/// Single-channel color gradient slider (`28 B`, align `4`). Emits `UiValueChange`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiColorSlider {
    /// Base RGBA color used for rendering the gradient track.
    pub base_color: [f32; 4],
    /// Current channel scalar (`0..=1` or `0..=360` for hue).
    pub value: f32,
    /// `0=Red, 1=Green, 2=Blue, 3=HslHue, 4=HslSat, 5=HslLight, 6=Alpha, 7=OkhslHue, 8=OkhslSat, 9=OkhslLight`.
    pub channel: u8,
    /// Target color-interpolation space (`0 = Oklaba ..`).
    pub color_space: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: u8,
}

impl Default for UiColorSlider {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            value: 0.5,
            channel: 3,
            color_space: 0,
            disabled: 0,
            _pad: 0,
        }
    }
}

/// 2D color plane selector (`24 B`, align `4`). Emits `UiValueChange`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiColorPlane {
    /// Normalized horizontal coordinate `[0.0, 1.0]`.
    pub x: f32,
    /// Normalized vertical coordinate `[0.0, 1.0]`.
    pub y: f32,
    /// Fixed 3rd channel value (`[0.0, 1.0]`).
    pub z: f32,
    /// Alpha preview value.
    pub alpha: f32,
    /// `0=RedGreen, 1=RedBlue, 2=GreenBlue, 3=HueSat, 4=HueLight, 5=OkhslHueSat, 6=OkhslHueLight`.
    pub plane_kind: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

impl Default for UiColorPlane {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 0.5,
            z: 0.5,
            alpha: 1.0,
            plane_kind: 4,
            disabled: 0,
            _pad: [0; 2],
        }
    }
}

/// Single color swatch square (`20 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq)]
#[component(summary_tick)]
pub struct UiColorSwatch {
    /// Linear RGBA swatch color.
    pub color: [f32; 4],
    /// Non-zero draws active selection highlight.
    pub selected: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 3],
}

/// Grid of color swatches backed by a [`UiPool`] swatch slice (`16 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiColorSwatchGrid {
    /// [`UiPool`] handle created with `ui_pool::alloc_swatches`.
    pub colors_handle: UiSliceHandle,
    /// Currently selected swatch index (`-1` = none).
    pub selected_index: i32,
    /// Number of grid columns (`6` default).
    pub columns: u32,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 3],
}

impl Default for UiColorSwatchGrid {
    fn default() -> Self {
        Self {
            colors_handle: UiSliceHandle::NONE,
            selected_index: -1,
            columns: 6,
            disabled: 0,
            _pad: [0; 3],
        }
    }
}

/// Single or multi-line editable text input (`152 B`, align `4`). Emits `UiTextChange` / `UiTextSubmit`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiTextInput {
    /// Inline buffer text (synced when `pool_handle.id == 0`).
    pub text: InlineStr<128>,
    /// Optional [`UiPool`] handle for arbitrarily long editable text.
    pub pool_handle: UiTextHandle,
    /// Optional [`UiPool`] handle for empty-state placeholder string.
    pub placeholder: UiTextHandle,
    /// Maximum UTF-8 character limit (`0` = unlimited).
    pub max_len: u32,
    /// Non-zero allows newlines (`allow_newlines = true`).
    pub multiline: u8,
    /// Non-zero sets `TextReadWriteMode::ReadOnly`.
    pub read_only: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: u8,
}

/// Scrubber + editable numeric field (`32 B`, align `8`) supporting all 9 `NumberUnit` variants.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct UiNumberInput {
    /// Current `f64` value in canonical units.
    pub value: f64,
    /// Minimum range bound.
    pub min: f64,
    /// Maximum range bound.
    pub max: f64,
    /// Scrub step size.
    pub step: f32,
    /// `0=Dimensionless, 1=Meters, 2=Centimeters, 3=Millimeters, 4=Seconds, 5=Milliseconds, 6=Degrees, 7=Hertz, 8=Percent`.
    pub unit: u8,
    /// Display decimal precision.
    pub precision: i8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: u8,
}

impl Default for UiNumberInput {
    fn default() -> Self {
        Self {
            value: 0.0,
            min: -1_000_000.0,
            max: 1_000_000.0,
            step: 0.1,
            unit: 0,
            precision: 2,
            disabled: 0,
            _pad: 0,
        }
    }
}

/// Dropdown select control (`16 B`, align `4`) backed by a [`UiPool`] options slice. Emits `UiMenuSelect`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiSelect {
    /// [`UiPool`] handle created via `ui_pool::alloc_options`.
    pub options_handle: UiSliceHandle,
    /// Currently selected option index (`-1` = none).
    pub selected_index: i32,
    /// Non-zero opens the option popup.
    pub open: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

impl Default for UiSelect {
    fn default() -> Self {
        Self {
            options_handle: UiSliceHandle::NONE,
            selected_index: -1,
            open: 0,
            disabled: 0,
            _pad: [0; 2],
        }
    }
}

/// Top-level menu trigger button (`140 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiMenuButton {
    /// Inline trigger label (used when `pool_handle.id == 0`).
    pub label: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `label`.
    pub pool_handle: UiTextHandle,
    /// Non-zero shows child [`UiMenuPopup`].
    pub open: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

/// Floating menu popup container (`8 B`, align `4`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiMenuPopup {
    /// Non-zero displays this popup (`Visibility::Visible`).
    pub open: u8,
    /// Explicit alignment padding.
    pub _pad: [u8; 3],
    /// Maximum visible items before scrolling (`8` default).
    pub max_visible: u32,
}

impl Default for UiMenuPopup {
    fn default() -> Self {
        Self {
            open: 0,
            _pad: [0; 3],
            max_visible: 8,
        }
    }
}

/// Menu row entry (`144 B`, align `4`). Emits `UiMenuSelect`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiMenuItem {
    /// Inline menu label (used when `pool_handle.id == 0`).
    pub label: InlineStr<128>,
    /// Optional [`UiPool`] handle overriding inline `label`.
    pub pool_handle: UiTextHandle,
    /// Caller-assigned item identifier echoed in [`crate::feathers::events::UiMenuSelect::item_id`].
    pub item_id: u32,
    /// Non-zero marks checkbox/radio menu item active.
    pub checked: u8,
    /// Non-zero inserts `InteractionDisabled`.
    pub disabled: u8,
    /// `0 = Action, 1 = Checkbox, 2 = Submenu`.
    pub kind: u8,
    /// Explicit trailing padding.
    pub _pad: u8,
}

/// Deferred/lazy-populated context menu (`12 B`, align `4`). Emits `UiLazyMenuOpen`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiLazyMenu {
    /// Menu ID passed in [`crate::feathers::events::UiLazyMenuOpen::menu_id`].
    pub menu_id: u32,
    /// [`UiPool`] option-slice handle populated lazily when opened.
    pub options_handle: UiSliceHandle,
    /// Non-zero marks the menu open.
    pub open: u8,
    /// Non-zero disables the trigger.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

/// Scrollable list view backed by a [`UiPool`] options slice (`16 B`, align `4`). Emits `UiValueChange`.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiListView {
    /// [`UiPool`] options handle.
    pub items_handle: UiSliceHandle,
    /// Selected row index (`-1` = none).
    pub selected_index: i32,
    /// Non-zero enables [`ListBoxMultiSelect`].
    pub multi_select: u8,
    /// Non-zero disables selection interactions.
    pub disabled: u8,
    /// Explicit trailing padding.
    pub _pad: [u8; 2],
}

impl Default for UiListView {
    fn default() -> Self {
        Self {
            items_handle: UiSliceHandle::NONE,
            selected_index: -1,
            multi_select: 0,
            disabled: 0,
            _pad: [0; 2],
        }
    }
}

/// Standalone Feathers scrollbar bound to a target scrollable entity (`16 B`, align `8`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiScrollbar {
    /// Scrollable target entity carrying [`bevy_ui::ScrollPosition`] (`Entity::PLACEHOLDER` = self).
    pub target: Entity,
    /// `0 = Vertical`, `1 = Horizontal`.
    pub orientation: u8,
    /// Non-zero auto-hides scrollbar thumb when content fits.
    pub auto_hide: u8,
    /// Non-zero disables dragging.
    pub disabled: u8,
    /// Explicit trailing alignment padding (`16 B`).
    pub _pad: [u8; 5],
}

impl Default for UiScrollbar {
    fn default() -> Self {
        Self {
            target: Entity::PLACEHOLDER,
            orientation: 0,
            auto_hide: 1,
            disabled: 0,
            _pad: [0; 5],
        }
    }
}

/// On-screen virtual keyboard linked to an optional target text input (`8 B`, align `8`).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
#[component(summary_tick)]
pub struct UiVirtualKeyboard {
    /// Target text-input entity receiving synthetic key presses (`Entity::PLACEHOLDER` = none).
    pub target: Entity,
}

impl Default for UiVirtualKeyboard {
    fn default() -> Self {
        Self {
            target: Entity::PLACEHOLDER,
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<UiButton>() == 140);
    assert!(core::mem::align_of::<UiButton>() == 4);
    assert!(core::mem::size_of::<UiCheckbox>() == 140);
    assert!(core::mem::align_of::<UiCheckbox>() == 4);
    assert!(core::mem::size_of::<UiToggleSwitch>() == 4);
    assert!(core::mem::align_of::<UiToggleSwitch>() == 1);
    assert!(core::mem::size_of::<UiRadioGroup>() == 8);
    assert!(core::mem::align_of::<UiRadioGroup>() == 4);
    assert!(core::mem::size_of::<UiRadioButton>() == 144);
    assert!(core::mem::align_of::<UiRadioButton>() == 4);
    assert!(core::mem::size_of::<UiSlider>() == 24);
    assert!(core::mem::align_of::<UiSlider>() == 4);
    assert!(core::mem::size_of::<UiColorSlider>() == 24);
    assert!(core::mem::align_of::<UiColorSlider>() == 4);
    assert!(core::mem::size_of::<UiColorPlane>() == 20);
    assert!(core::mem::align_of::<UiColorPlane>() == 4);
    assert!(core::mem::size_of::<UiColorSwatch>() == 20);
    assert!(core::mem::align_of::<UiColorSwatch>() == 4);
    assert!(core::mem::size_of::<UiColorSwatchGrid>() == 16);
    assert!(core::mem::align_of::<UiColorSwatchGrid>() == 4);
    assert!(core::mem::size_of::<UiTextInput>() == 148);
    assert!(core::mem::align_of::<UiTextInput>() == 4);
    assert!(core::mem::size_of::<UiNumberInput>() == 32);
    assert!(core::mem::align_of::<UiNumberInput>() == 8);
    assert!(core::mem::size_of::<UiSelect>() == 12);
    assert!(core::mem::align_of::<UiSelect>() == 4);
    assert!(core::mem::size_of::<UiMenuButton>() == 140);
    assert!(core::mem::align_of::<UiMenuButton>() == 4);
    assert!(core::mem::size_of::<UiMenuPopup>() == 8);
    assert!(core::mem::align_of::<UiMenuPopup>() == 4);
    assert!(core::mem::size_of::<UiMenuItem>() == 144);
    assert!(core::mem::align_of::<UiMenuItem>() == 4);
    assert!(core::mem::size_of::<UiLazyMenu>() == 12);
    assert!(core::mem::align_of::<UiLazyMenu>() == 4);
    assert!(core::mem::size_of::<UiListView>() == 12);
    assert!(core::mem::align_of::<UiListView>() == 4);
    assert!(core::mem::size_of::<UiScrollbar>() == 16);
    assert!(core::mem::align_of::<UiScrollbar>() == 8);
    assert!(core::mem::size_of::<UiVirtualKeyboard>() == 8);
    assert!(core::mem::align_of::<UiVirtualKeyboard>() == 8);
};

/// Custom unit: Centimeters (canonical `cm`).
pub struct LengthCentimeters;
impl StandardUnitKind for LengthCentimeters {
    const ID: &'static str = "length_centimeters";
    fn units(&self) -> &'static [StandardUnitItem] {
        &[
            StandardUnitItem {
                suffixes: &["cm"],
                scale: 1.0,
            },
            StandardUnitItem {
                suffixes: &["mm"],
                scale: 0.1,
            },
            StandardUnitItem {
                suffixes: &["m"],
                scale: 100.0,
            },
        ]
    }
}

/// Custom unit: Millimeters (canonical `mm`).
pub struct LengthMillimeters;
impl StandardUnitKind for LengthMillimeters {
    const ID: &'static str = "length_millimeters";
    fn units(&self) -> &'static [StandardUnitItem] {
        &[
            StandardUnitItem {
                suffixes: &["mm"],
                scale: 1.0,
            },
            StandardUnitItem {
                suffixes: &["cm"],
                scale: 10.0,
            },
            StandardUnitItem {
                suffixes: &["m"],
                scale: 1000.0,
            },
        ]
    }
}

/// Custom unit: Milliseconds (canonical `ms`).
pub struct TimeMilliseconds;
impl StandardUnitKind for TimeMilliseconds {
    const ID: &'static str = "time_milliseconds";
    fn units(&self) -> &'static [StandardUnitItem] {
        &[
            StandardUnitItem {
                suffixes: &["ms"],
                scale: 1.0,
            },
            StandardUnitItem {
                suffixes: &["s"],
                scale: 1000.0,
            },
        ]
    }
}

/// Custom unit: Hertz (canonical `Hz`, also accepts `kHz`).
pub struct FrequencyHertz;
impl StandardUnitKind for FrequencyHertz {
    const ID: &'static str = "frequency_hertz";
    fn units(&self) -> &'static [StandardUnitItem] {
        &[
            StandardUnitItem {
                suffixes: &["Hz", "hz"],
                scale: 1.0,
            },
            StandardUnitItem {
                suffixes: &["kHz", "khz"],
                scale: 1000.0,
            },
        ]
    }
}

/// Custom unit: Percentage (canonical `%`).
pub struct RatioPercent;
impl StandardUnitKind for RatioPercent {
    const ID: &'static str = "ratio_percent";
    fn units(&self) -> &'static [StandardUnitItem] {
        &[StandardUnitItem {
            suffixes: &["%"],
            scale: 1.0,
        }]
    }
}

/// Registers the 5 extended Kalpa units alongside Bevy's 4 built-in [`UnitsRegistry`] formats.
pub(crate) fn register_extra_number_units(registry: &mut UnitsRegistry) {
    registry.insert(&bevy_feathers::controls::Dimensionless);
    registry.insert(&bevy_feathers::controls::LengthMeters);
    registry.insert(&bevy_feathers::controls::TimeSeconds);
    registry.insert(&bevy_feathers::controls::AngleDegrees);
    registry.insert(&LengthCentimeters);
    registry.insert(&LengthMillimeters);
    registry.insert(&TimeMilliseconds);
    registry.insert(&FrequencyHertz);
    registry.insert(&RatioPercent);
}

#[inline]
pub(crate) fn number_unit_id(unit: u8) -> &'static str {
    match unit {
        1 => "length_meters",
        2 => LengthCentimeters::ID,
        3 => LengthMillimeters::ID,
        4 => "time_seconds",
        5 => TimeMilliseconds::ID,
        6 => "angle_degrees",
        7 => FrequencyHertz::ID,
        8 => RatioPercent::ID,
        _ => "none",
    }
}

/// Anti-ping-pong last-synced state markers updated by [`super::events`] when host events write
/// back into POD controls, preventing [`Changed<T>`] sync loops.
#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub(crate) struct UiLastSyncedF32(pub f32);

#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct UiLastSyncedBool(pub bool);

#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct UiLastSyncedI32(pub i32);

#[derive(Component, Copy, Clone, Debug, PartialEq)]
pub(crate) struct UiLastSyncedF64(pub f64);

#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub(crate) struct UiLastSyncedText(pub String);

#[inline]
fn resolve_pool_or_inline<'a>(pool: &'a UiPool, handle: UiTextHandle, inline: &'a str) -> &'a str {
    if handle.id != 0 {
        pool.get_text(handle).unwrap_or(inline)
    } else {
        inline
    }
}

#[inline]
fn apply_disabled(commands: &mut Commands, ent: Entity, disabled: bool) {
    if disabled {
        commands.entity(ent).insert(InteractionDisabled);
    } else {
        commands.entity(ent).remove::<InteractionDisabled>();
    }
}

#[inline]
fn decode_corners(v: u8) -> RoundedCorners {
    match v {
        1 => RoundedCorners::None,
        2 => RoundedCorners::Left,
        3 => RoundedCorners::Right,
        4 => RoundedCorners::Top,
        5 => RoundedCorners::Bottom,
        _ => RoundedCorners::All,
    }
}

/// Synchronizes [`UiButton`] -> Bevy `Button`, `ButtonVariant`, caption [`Text`], and disabled tag.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_button(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut q: Query<(Entity, Ref<UiButton>, Option<&UiSlotTargets>)>,
    children_q: Query<&Children>,
    slot_q: Query<&UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut texts: Query<&mut Text>,
) {
    let pool_changed = pool.is_changed();
    for (ent, btn, targets_opt) in &mut q {
        if !btn.is_changed()
            && !(pool_changed && btn.pool_handle.id != 0)
            && targets_opt.is_some()
        {
            continue;
        }
        let variant = match btn.variant {
            1 => ButtonVariant::Primary,
            2 => ButtonVariant::Plain,
            _ => ButtonVariant::Normal,
        };
        let label = resolve_pool_or_inline(&pool, btn.pool_handle, btn.label.as_str());
        if let Some(targets) = targets_opt {
            if let Some(lbl) = targets.title
                && let Ok(mut txt) = texts.get_mut(lbl)
                && txt.0 != label
            {
                txt.0.clear();
                txt.0.push_str(label);
            }
            commands.entity(ent).insert(variant);
            apply_disabled(&mut commands, ent, btn.disabled != 0);
            continue;
        }
        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);
        let lbl = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                Text::new(label),
                TextLayout::no_wrap(),
                bevy_feathers::theme::ThemedText,
            ))
            .id();
        let targets = UiSlotTargets {
            title: Some(lbl),
            body: Some(ent),
            ..Default::default()
        };
        commands.entity(ent).insert((
            Node {
                height: size::ROW_HEIGHT,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                padding: UiRect::horizontal(px(8)),
                border_radius: decode_corners(btn.corners).to_border_radius(4.0),
                ..Default::default()
            },
            Button,
            variant,
            Hovered::default(),
            TabIndex(0),
            FocusIndicator,
            ThemeBackgroundColor(tokens::BUTTON_BG),
            InheritableThemeTextColor(tokens::BUTTON_TEXT),
            InheritableFont {
                font: Handle::default(),
                font_size: size::MEDIUM_FONT,
                weight: FontWeight::NORMAL,
            },
            targets.clone(),
        ));
        apply_disabled(&mut commands, ent, btn.disabled != 0);
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }
}

/// Synchronizes [`UiCheckbox`] and [`UiToggleSwitch`] -> Bevy `Checkbox` + `Checked` (without ping-pong).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn sync_ui_checkboxes_and_toggles(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut checkboxes: Query<(
        Entity,
        Ref<UiCheckbox>,
        Option<&UiSlotTargets>,
        Option<&mut UiLastSyncedBool>,
    )>,
    mut toggles: Query<(
        Entity,
        Ref<UiToggleSwitch>,
        Option<&mut UiLastSyncedBool>,
        Has<Checkbox>,
    ), Without<UiCheckbox>>,
    children_q: Query<&Children>,
    slot_q: Query<&UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut texts: Query<&mut Text>,
) {
    let pool_changed = pool.is_changed();
    for (ent, cb, targets_opt, last_opt) in &mut checkboxes {
        if !cb.is_changed()
            && !(pool_changed && cb.pool_handle.id != 0)
            && targets_opt.is_some()
        {
            continue;
        }
        let want_checked = cb.checked != 0;
        let label = resolve_pool_or_inline(&pool, cb.pool_handle, cb.label.as_str());
        if let Some(targets) = targets_opt {
            if let Some(lbl) = targets.title
                && let Ok(mut txt) = texts.get_mut(lbl)
                && txt.0 != label
            {
                txt.0.clear();
                txt.0.push_str(label);
            }
            let skip_checked = last_opt.as_ref().is_some_and(|l| l.0 == want_checked);
            if !skip_checked {
                if want_checked {
                    commands.entity(ent).insert(Checked);
                } else {
                    commands.entity(ent).remove::<Checked>();
                }
                if let Some(mut last) = last_opt {
                    last.0 = want_checked;
                } else {
                    commands.entity(ent).insert(UiLastSyncedBool(want_checked));
                }
            }
            apply_disabled(&mut commands, ent, cb.disabled != 0);
            continue;
        }
        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);
        commands.spawn((
            ChildOf(ent),
            UiInternalChild,
            Node {
                width: size::CHECKBOX_SIZE,
                height: size::CHECKBOX_SIZE,
                border: UiRect::all(px(1)),
                ..Default::default()
            },
            ThemeBackgroundColor(tokens::CHECKBOX_BG),
            ThemeBorderColor(tokens::CHECKBOX_BORDER),
        ));
        let lbl = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                Text::new(label),
                bevy_feathers::theme::ThemedText,
            ))
            .id();
        let targets = UiSlotTargets {
            title: Some(lbl),
            ..Default::default()
        };
        let mut ec = commands.entity(ent);
        ec.insert((
            Node {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::Start,
                align_items: AlignItems::Center,
                column_gap: px(4),
                ..Default::default()
            },
            Checkbox,
            Hovered::default(),
            TabIndex(0),
            InheritableThemeTextColor(tokens::CHECKBOX_TEXT),
            InheritableFont {
                font: Handle::default(),
                font_size: size::MEDIUM_FONT,
                weight: FontWeight::NORMAL,
            },
            UiLastSyncedBool(want_checked),
            targets.clone(),
        ));
        if want_checked {
            ec.insert(Checked);
        }
        apply_disabled(&mut commands, ent, cb.disabled != 0);
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }

    for (ent, sw, last_opt, has_cb) in &mut toggles {
        if !sw.is_changed() && has_cb {
            continue;
        }
        let want_checked = sw.checked != 0;
        if !has_cb {
            commands.spawn((
                ChildOf(ent),
                UiInternalChild,
                Node {
                    position_type: PositionType::Absolute,
                    left: percent(if want_checked { 50.0 } else { 0.0 }),
                    top: px(0),
                    bottom: px(0),
                    width: percent(50),
                    ..Default::default()
                },
                ThemeBackgroundColor(tokens::SWITCH_SLIDE_BG),
                ThemeBorderColor(tokens::SWITCH_SLIDE_BORDER),
            ));
            let mut ec = commands.entity(ent);
            ec.insert((
                Node {
                    width: size::TOGGLE_WIDTH,
                    height: size::TOGGLE_HEIGHT,
                    border: UiRect::all(px(2)),
                    ..Default::default()
                },
                Checkbox,
                Hovered::default(),
                TabIndex(0),
                FocusIndicator,
                ThemeBackgroundColor(tokens::SWITCH_BG),
                ThemeBorderColor(tokens::SWITCH_BORDER),
                UiLastSyncedBool(want_checked),
            ));
            if want_checked {
                ec.insert(Checked);
            }
        } else if last_opt.as_ref().is_none_or(|l| l.0 != want_checked) {
            if want_checked {
                commands.entity(ent).insert(Checked);
            } else {
                commands.entity(ent).remove::<Checked>();
            }
            if let Some(mut last) = last_opt {
                last.0 = want_checked;
            } else {
                commands.entity(ent).insert(UiLastSyncedBool(want_checked));
            }
        }
        apply_disabled(&mut commands, ent, sw.disabled != 0);
    }
}

/// Synchronizes [`UiRadioGroup`] & [`UiRadioButton`] with mutual exclusivity.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn sync_ui_radios(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut groups: Query<
        (Entity, Ref<UiRadioGroup>, Has<RadioGroup>, Option<&mut UiLastSyncedI32>, Option<&Children>),
        Changed<UiRadioGroup>,
    >,
    mut radios: Query<(Entity, Ref<UiRadioButton>, Option<&UiSlotTargets>), Without<UiRadioGroup>>,
    children_q: Query<&Children>,
    slot_q: Query<&UiSlot>,
    internal_q: Query<(), With<UiInternalChild>>,
    mut texts: Query<&mut Text>,
) {
    let pool_changed = pool.is_changed();
    for (ent, rb, targets_opt) in &mut radios {
        if !rb.is_changed() && !(pool_changed && rb.pool_handle.id != 0) && targets_opt.is_some() {
            continue;
        }
        let label = resolve_pool_or_inline(&pool, rb.pool_handle, rb.label.as_str());
        if let Some(targets) = targets_opt {
            if let Some(lbl) = targets.title
                && let Ok(mut txt) = texts.get_mut(lbl)
                && txt.0 != label
            {
                txt.0.clear();
                txt.0.push_str(label);
            }
            if rb.checked != 0 {
                commands.entity(ent).insert(Checked);
            } else {
                commands.entity(ent).remove::<Checked>();
            }
            apply_disabled(&mut commands, ent, rb.disabled != 0);
            continue;
        }
        let user_children =
            snapshot_and_detach_user_children(ent, &children_q, &slot_q, &internal_q, &mut commands);
        let lbl = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                Text::new(label),
                bevy_feathers::theme::ThemedText,
            ))
            .id();
        let targets = UiSlotTargets {
            title: Some(lbl),
            ..Default::default()
        };
        let mut ec = commands.entity(ent);
        ec.insert((
            Node {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(4),
                ..Default::default()
            },
            RadioButton,
            Hovered::default(),
            TabIndex(0),
            InheritableThemeTextColor(tokens::RADIO_TEXT),
            InheritableFont {
                font: Handle::default(),
                font_size: size::MEDIUM_FONT,
                weight: FontWeight::NORMAL,
            },
            targets.clone(),
        ));
        if rb.checked != 0 {
            ec.insert(Checked);
        }
        apply_disabled(&mut commands, ent, rb.disabled != 0);
        attach_slotted_children(ent, &targets, &user_children, &mut commands);
    }

    for (ent, grp, has_rg, last_opt, children_opt) in &mut groups {
        if !has_rg {
            commands.entity(ent).insert((
                RadioGroup,
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    row_gap: px(4),
                    ..Default::default()
                },
                UiLastSyncedI32(grp.selected_index),
            ));
        } else if last_opt.as_ref().is_none_or(|l| l.0 != grp.selected_index) {
            if let Some(mut last) = last_opt {
                last.0 = grp.selected_index;
            }
            if let Some(children) = children_opt {
                for child in children.iter() {
                    if let Ok((_, rb, _)) = radios.get(child) {
                        if rb.value_index == grp.selected_index {
                            commands.entity(child).insert(Checked);
                        } else {
                            commands.entity(child).remove::<Checked>();
                        }
                    }
                }
            }
        }
        apply_disabled(&mut commands, ent, grp.disabled != 0);
    }
}

fn format_slider_readout(value: f32, precision: i32) -> String {
    if precision < 0 {
        format!("{value:.2}")
    } else {
        let p = (precision as usize).min(4);
        format!("{value:.p$}")
    }
}

/// Synchronizes [`UiSlider`], [`UiColorSlider`], and [`UiColorPlane`] (with anti-ping-pong guards).
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_sliders_and_color_pickers(
    mut commands: Commands,
    mut sliders: Query<
        (
            Entity,
            Ref<UiSlider>,
            Has<Slider>,
            Option<&mut UiLastSyncedF32>,
            Option<&UiSlotTargets>,
        ),
        Changed<UiSlider>,
    >,
    mut color_sliders: Query<
        (Entity, Ref<UiColorSlider>, Has<Slider>, Option<&mut UiLastSyncedF32>),
        (Without<UiSlider>, Changed<UiColorSlider>),
    >,
    mut color_planes: Query<
        (Entity, Ref<UiColorPlane>, Option<&mut ColorPlaneValue>),
        Changed<UiColorPlane>,
    >,
    mut texts: Query<&mut Text>,
    mut nodes: Query<&mut Node>,
) {
    for (ent, sl, has_slider, last_opt, targets_opt) in &mut sliders {
        let lo = sl.min.min(sl.max);
        let hi = sl.max.max(sl.min);
        let clamped = if sl.value.is_finite() {
            sl.value.clamp(lo, hi)
        } else {
            lo
        };
        let fill_pct = if (hi - lo).abs() > f32::EPSILON {
            ((clamped - lo) / (hi - lo)).clamp(0.0, 1.0) * 100.0
        } else {
            0.0
        };
        let readout = format_slider_readout(clamped, sl.precision);
        if !has_slider {
            let fill = commands
                .spawn((
                    ChildOf(ent),
                    UiInternalChild,
                    Node {
                        position_type: PositionType::Absolute,
                        left: px(0),
                        top: px(0),
                        bottom: px(0),
                        width: percent(fill_pct),
                        border_radius: RoundedCorners::All.to_border_radius(5.0),
                        ..Default::default()
                    },
                    ThemeBackgroundColor(tokens::SLIDER_BAR),
                ))
                .id();
            let lbl = commands
                .spawn((
                    ChildOf(ent),
                    UiInternalChild,
                    Text::new(readout),
                    TextLayout::no_wrap(),
                    bevy_feathers::theme::ThemedText,
                ))
                .id();
            let targets = UiSlotTargets {
                title: Some(lbl),
                body: Some(fill),
                ..Default::default()
            };
            commands.entity(ent).insert((
                Node {
                    height: size::ROW_HEIGHT,
                    min_height: size::ROW_HEIGHT,
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    padding: UiRect::horizontal(px(8)),
                    border: UiRect::all(px(1)),
                    flex_grow: 1.0,
                    overflow: Overflow::clip(),
                    border_radius: RoundedCorners::All.to_border_radius(6.0),
                    ..Default::default()
                },
                Hovered::default(),
                Slider {
                    orientation: SliderOrientation::Horizontal,
                    track_click: TrackClick::Drag,
                },
                SliderValue(clamped),
                SliderRange::new(lo, hi),
                SliderStep(sl.step.max(f32::EPSILON)),
                SliderPrecision(sl.precision),
                TabIndex(0),
                FocusIndicator,
                ThemeBackgroundColor(tokens::SLIDER_BG),
                ThemeBorderColor(tokens::CHECKBOX_BORDER),
                InheritableThemeTextColor(tokens::SLIDER_TEXT),
                InheritableFont {
                    font: Handle::default(),
                    font_size: size::SMALL_FONT,
                    weight: FontWeight::NORMAL,
                },
                UiLastSyncedF32(clamped),
                targets,
            ));
        } else {
            if let Some(targets) = targets_opt {
                if let Some(lbl) = targets.title
                    && let Ok(mut txt) = texts.get_mut(lbl)
                    && txt.0 != readout
                {
                    txt.0 = readout;
                }
                if let Some(fill) = targets.body
                    && let Ok(mut fill_node) = nodes.get_mut(fill)
                {
                    let target_w = percent(fill_pct);
                    if fill_node.width != target_w {
                        fill_node.width = target_w;
                    }
                }
            }
            if last_opt.as_ref().is_none_or(|l| (l.0 - clamped).abs() > f32::EPSILON) {
                commands.entity(ent).insert((
                    SliderValue(clamped),
                    SliderRange::new(lo, hi),
                    SliderStep(sl.step.max(f32::EPSILON)),
                    SliderPrecision(sl.precision),
                ));
                if let Some(mut last) = last_opt {
                    last.0 = clamped;
                } else {
                    commands.entity(ent).insert(UiLastSyncedF32(clamped));
                }
            }
        }
        apply_disabled(&mut commands, ent, sl.disabled != 0);
    }

    for (ent, csl, has_slider, last_opt) in &mut color_sliders {
        let ch = match csl.channel {
            1 => ColorChannel::Green,
            2 => ColorChannel::Blue,
            3 => ColorChannel::HslHue,
            4 => ColorChannel::HslSaturation,
            5 => ColorChannel::HslLightness,
            6 => ColorChannel::Alpha,
            7 => ColorChannel::OkhslHue,
            8 => ColorChannel::OkhslSaturation,
            9 => ColorChannel::OkhslLightness,
            _ => ColorChannel::Red,
        };
        let range = ch.range();
        let clamped = csl.value.clamp(range.start(), range.end());
        if !has_slider {
            commands.entity(ent).insert((
                Node {
                    height: px(16),
                    flex_grow: 1.0,
                    ..Default::default()
                },
                Slider {
                    orientation: SliderOrientation::Horizontal,
                    track_click: TrackClick::Drag,
                },
                ch,
                range,
                SliderValue(clamped),
                SliderBaseColor(linear_rgba_color(csl.base_color)),
                TabIndex(0),
                FocusIndicator,
                UiLastSyncedF32(clamped),
            ));
        } else if last_opt.as_ref().is_none_or(|l| (l.0 - clamped).abs() > f32::EPSILON) {
            commands.entity(ent).insert((
                ch,
                range,
                SliderValue(clamped),
                SliderBaseColor(linear_rgba_color(csl.base_color)),
            ));
            if let Some(mut last) = last_opt {
                last.0 = clamped;
            }
        }
        apply_disabled(&mut commands, ent, csl.disabled != 0);
    }

    for (ent, cp, val_opt) in &mut color_planes {
        let v = bevy_math::Vec3::new(
            cp.x.clamp(0.0, 1.0),
            cp.y.clamp(0.0, 1.0),
            cp.z.clamp(0.0, 1.0),
        );
        if let Some(mut dst) = val_opt {
            if dst.0 != v {
                dst.0 = v;
            }
        } else {
            commands.entity(ent).insert((
                Node {
                    min_height: px(96),
                    min_width: px(96),
                    flex_grow: 1.0,
                    ..Default::default()
                },
                ColorPlaneValue(v),
            ));
        }
        apply_disabled(&mut commands, ent, cp.disabled != 0);
    }
}

/// Synchronizes [`UiColorSwatch`] and [`UiColorSwatchGrid`].
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_swatches(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut swatches: Query<(Entity, Ref<UiColorSwatch>, Option<&mut ColorSwatchValue>), Changed<UiColorSwatch>>,
    mut grids: Query<(Entity, Ref<UiColorSwatchGrid>, Has<RadioGroup>)>,
    children_q: Query<&Children>,
    internal_q: Query<(), With<UiInternalChild>>,
) {
    let pool_changed = pool.is_changed();
    for (ent, sw, val_opt) in &mut swatches {
        let color = linear_rgba_color(sw.color);
        if let Some(mut dst) = val_opt {
            dst.0 = color;
        } else {
            commands.entity(ent).insert((
                Node {
                    height: size::ROW_HEIGHT,
                    min_width: size::ROW_HEIGHT,
                    ..Default::default()
                },
                ColorSwatchValue(color),
            ));
        }
        if sw.selected != 0 {
            commands.entity(ent).insert(Checked);
        } else {
            commands.entity(ent).remove::<Checked>();
        }
    }

    for (ent, grid, has_rg) in &mut grids {
        if !grid.is_changed() && !(pool_changed && grid.colors_handle.id != 0) && has_rg {
            continue;
        }
        let cols = grid.columns.clamp(1, 32) as u16;
        let colors = pool.get_swatches(grid.colors_handle);
        if !has_rg {
            commands.entity(ent).insert((
                Node {
                    display: Display::Grid,
                    column_gap: px(2),
                    row_gap: px(2),
                    grid_template_columns: vec![RepeatedGridTrack::flex(cols, 1.0)],
                    ..Default::default()
                },
                RadioGroup,
                TabIndex(0),
                FocusIndicator,
            ));
        }
        if let Ok(existing_children) = children_q.get(ent) {
            for c in existing_children.iter() {
                if internal_q.contains(c) {
                    commands.entity(c).despawn();
                }
            }
        }
        for (idx, &rgba) in colors.iter().enumerate() {
            let mut ec = commands.spawn((
                ChildOf(ent),
                UiInternalChild,
                Node {
                    height: px(20),
                    ..Default::default()
                },
                RadioButton,
                OptionIndex(idx),
                ColorSwatchValue(linear_rgba_color(rgba)),
            ));
            if rgba[3] < 0.0 {
                ec.insert(InteractionDisabled);
            } else if i32::try_from(idx).ok() == Some(grid.selected_index) {
                ec.insert(Checked);
            }
        }
        apply_disabled(&mut commands, ent, grid.disabled != 0);
    }
}

/// Synchronizes [`UiTextInput`] and [`UiNumberInput`] with Bevy [`EditableText`] / `NumberInput*`.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_ui_inputs(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut text_inputs: Query<(
        Entity,
        Ref<UiTextInput>,
        Option<&mut EditableText>,
        Option<&mut UiLastSyncedText>,
    )>,
    mut num_inputs: Query<
        (Entity, Ref<UiNumberInput>, Has<NumberInputValue>, Option<&mut UiLastSyncedF64>),
        Changed<UiNumberInput>,
    >,
) {
    let pool_changed = pool.is_changed();
    for (ent, ti, ed_opt, last_opt) in &mut text_inputs {
        if !ti.is_changed() && !(pool_changed && ti.pool_handle.id != 0) && ed_opt.is_some() {
            continue;
        }
        let resolved = resolve_pool_or_inline(&pool, ti.pool_handle, ti.text.as_str());
        if let Some(mut ed) = ed_opt {
            ed.allow_newlines = ti.multiline != 0;
            ed.max_characters = (ti.max_len > 0).then_some(ti.max_len as usize);
            if last_opt.as_ref().is_none_or(|l| l.0 != resolved) {
                if ed.value() != resolved {
                    ed.editor_mut().set_text(resolved);
                }
                if let Some(mut last) = last_opt {
                    last.0.clear();
                    last.0.push_str(resolved);
                } else {
                    commands.entity(ent).insert(UiLastSyncedText(resolved.to_owned()));
                }
            }
            commands.entity(ent).insert(if ti.read_only != 0 {
                TextReadWriteMode::ReadOnly
            } else {
                TextReadWriteMode::Editable
            });
        } else {
            let mut ed = EditableText::new(resolved);
            ed.allow_newlines = ti.multiline != 0;
            ed.max_characters = (ti.max_len > 0).then_some(ti.max_len as usize);
            commands.entity(ent).insert((
                Node {
                    height: size::ROW_HEIGHT,
                    flex_grow: 1.0,
                    padding: UiRect::horizontal(px(4)),
                    ..Default::default()
                },
                TextInput,
                ed,
                if ti.read_only != 0 {
                    TextReadWriteMode::ReadOnly
                } else {
                    TextReadWriteMode::Editable
                },
                ThemeBackgroundColor(tokens::TEXT_INPUT_BG),
                InheritableThemeTextColor(tokens::TEXT_INPUT_TEXT),
                UiLastSyncedText(resolved.to_owned()),
            ));
        }
        apply_disabled(&mut commands, ent, ti.disabled != 0);
    }

    for (ent, ni, has_val, last_opt) in &mut num_inputs {
        let clamped = if ni.value.is_finite() {
            ni.value.clamp(ni.min.min(ni.max), ni.max.max(ni.min))
        } else {
            ni.min
        };
        let unit_id = number_unit_id(ni.unit);
        if !has_val {
            commands.entity(ent).insert((
                Node {
                    height: size::ROW_HEIGHT,
                    flex_grow: 1.0,
                    ..Default::default()
                },
                NumberInputValue::F64(clamped),
                HardLimit(NumberInputRange::F64(ni.min..=ni.max)),
                NumberInputStep(f64::from(ni.step.max(0.0001))),
                NumberInputPrecision(i32::from(ni.precision)),
                NumberInputUnits::new_static(unit_id),
                UiLastSyncedF64(clamped),
            ));
        } else if last_opt.as_ref().is_none_or(|l| (l.0 - clamped).abs() > 1e-9) {
            commands.entity(ent).insert((
                NumberInputValue::F64(clamped),
                HardLimit(NumberInputRange::F64(ni.min..=ni.max)),
                NumberInputStep(f64::from(ni.step.max(0.0001))),
                NumberInputPrecision(i32::from(ni.precision)),
                NumberInputUnits::new_static(unit_id),
            ));
            if let Some(mut last) = last_opt {
                last.0 = clamped;
            } else {
                commands.entity(ent).insert(UiLastSyncedF64(clamped));
            }
        }
        apply_disabled(&mut commands, ent, ni.disabled != 0);
    }
}

/// Synchronizes [`UiSelect`], [`UiMenuButton`], [`UiMenuPopup`], [`UiMenuItem`], [`UiLazyMenu`],
/// [`UiListView`], [`UiScrollbar`], and [`UiVirtualKeyboard`].
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn sync_ui_menus_lists_and_scroll(
    mut commands: Commands,
    pool: Res<UiPool>,
    mut selects: Query<(Entity, Ref<UiSelect>, Option<&UiSlotTargets>, Option<&mut UiLastSyncedI32>)>,
    mut lists: Query<
        (Entity, Ref<UiListView>, Has<ListBox>, Option<&mut UiLastSyncedI32>),
        Without<UiSelect>,
    >,
    mut menu_buttons: Query<(Entity, Ref<UiMenuButton>, Has<MenuButton>)>,
    mut menu_popups: Query<(Entity, Ref<UiMenuPopup>, Has<MenuPopup>, Option<&mut Visibility>)>,
    mut menu_items: Query<(Entity, Ref<UiMenuItem>, Has<MenuItem>)>,
    mut lazy_menus: Query<(Entity, Ref<UiLazyMenu>, Has<MenuButton>), Without<UiMenuButton>>,
    mut scrollbars: Query<(Entity, Ref<UiScrollbar>, Option<&mut Scrollbar>)>,
    keyboards: Query<(Entity, Ref<UiVirtualKeyboard>, Has<Node>), Changed<UiVirtualKeyboard>>,
    children_q: Query<&Children>,
    internal_q: Query<(), With<UiInternalChild>>,
) {
    let pool_changed = pool.is_changed();

    for (ent, sel, targets_opt, last_opt) in &mut selects {
        if !sel.is_changed() && !(pool_changed && sel.options_handle.id != 0) && targets_opt.is_some()
        {
            continue;
        }
        let opts = pool.get_options(sel.options_handle);
        let selected_label = opts
            .get(usize::try_from(sel.selected_index).unwrap_or(usize::MAX))
            .map(|s| s.as_str())
            .unwrap_or("");
        if let Some(targets) = targets_opt {
            if let Some(lbl) = targets.title {
                commands.entity(lbl).insert(Text::new(selected_label));
            }
            if let Some(popup) = targets.popup {
                commands.entity(popup).insert(if sel.open != 0 {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                });
            }
            if let Some(mut last) = last_opt {
                last.0 = sel.selected_index;
            }
            apply_disabled(&mut commands, ent, sel.disabled != 0);
            continue;
        }
        let lbl = commands
            .spawn((ChildOf(ent), UiInternalChild, Text::new(selected_label)))
            .id();
        let popup = commands
            .spawn((
                ChildOf(ent),
                UiInternalChild,
                MenuPopup::default(),
                ListBox,
                if sel.open != 0 {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                },
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    ..Default::default()
                },
                ThemeBackgroundColor(tokens::MENU_BG),
                ThemeBorderColor(tokens::MENU_BORDER),
            ))
            .id();
        for (i, opt) in opts.iter().enumerate() {
            let mut row = commands.spawn((
                ChildOf(popup),
                UiInternalChild,
                ListItem,
                OptionIndex(i),
                Text::new(opt.as_str()),
            ));
            if i32::try_from(i).ok() == Some(sel.selected_index) {
                row.insert(Selected);
            }
        }
        commands.entity(ent).insert((
            Node {
                height: size::ROW_HEIGHT,
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                padding: UiRect::horizontal(px(8)),
                ..Default::default()
            },
            MenuButton,
            TabIndex(0),
            FocusIndicator,
            ThemeBackgroundColor(tokens::BUTTON_BG),
            UiLastSyncedI32(sel.selected_index),
            UiSlotTargets {
                title: Some(lbl),
                popup: Some(popup),
                ..Default::default()
            },
        ));
        apply_disabled(&mut commands, ent, sel.disabled != 0);
    }

    for (ent, lv, has_lb, last_opt) in &mut lists {
        if !lv.is_changed() && !(pool_changed && lv.items_handle.id != 0) && has_lb {
            continue;
        }
        let items = pool.get_options(lv.items_handle);
        if !has_lb {
            let mut ec = commands.entity(ent);
            ec.insert((
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    overflow: Overflow::scroll_y(),
                    ..Default::default()
                },
                ListBox,
                TabIndex(0),
                UiLastSyncedI32(lv.selected_index),
            ));
            if lv.multi_select != 0 {
                ec.insert(ListBoxMultiSelect);
            }
        } else if let Some(mut last) = last_opt {
            last.0 = lv.selected_index;
        }
        if !items.is_empty() {
            if let Ok(existing_children) = children_q.get(ent) {
                for c in existing_children.iter() {
                    if internal_q.contains(c) {
                        commands.entity(c).despawn();
                    }
                }
            }
            for (i, item) in items.iter().enumerate() {
                let mut row = commands.spawn((
                    ChildOf(ent),
                    UiInternalChild,
                    ListItem,
                    OptionIndex(i),
                    Text::new(item.as_str()),
                ));
                if i32::try_from(i).ok() == Some(lv.selected_index) {
                    row.insert(Selected);
                }
            }
        }
        apply_disabled(&mut commands, ent, lv.disabled != 0);
    }

    for (ent, mb, has_mb) in &mut menu_buttons {
        if !mb.is_changed() && !(pool_changed && mb.pool_handle.id != 0) && has_mb {
            continue;
        }
        let label = resolve_pool_or_inline(&pool, mb.pool_handle, mb.label.as_str());
        if !has_mb {
            commands.entity(ent).insert((
                Node {
                    height: size::ROW_HEIGHT,
                    display: Display::Flex,
                    align_items: AlignItems::Center,
                    padding: UiRect::horizontal(px(8)),
                    ..Default::default()
                },
                MenuButton,
                Button,
                TabIndex(0),
                Text::new(label),
                ThemeBackgroundColor(tokens::BUTTON_BG),
            ));
        } else {
            commands.entity(ent).insert(Text::new(label));
        }
        apply_disabled(&mut commands, ent, mb.disabled != 0);
    }

    for (ent, mp, has_mp, vis_opt) in &mut menu_popups {
        if !mp.is_changed() && has_mp {
            continue;
        }
        let vis = if mp.open != 0 {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if !has_mp {
            commands.entity(ent).insert((
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(px(4)),
                    border: UiRect::all(px(1)),
                    ..Default::default()
                },
                MenuPopup::default(),
                vis,
                ThemeBackgroundColor(tokens::MENU_BG),
                ThemeBorderColor(tokens::MENU_BORDER),
            ));
        } else if let Some(mut v) = vis_opt
            && *v != vis
        {
            *v = vis;
        }
    }

    for (ent, mi, has_mi) in &mut menu_items {
        if !mi.is_changed() && !(pool_changed && mi.pool_handle.id != 0) && has_mi {
            continue;
        }
        let label = resolve_pool_or_inline(&pool, mi.pool_handle, mi.label.as_str());
        let mut ec = commands.entity(ent);
        if !has_mi {
            ec.insert((
                Node {
                    height: size::ROW_HEIGHT,
                    display: Display::Flex,
                    align_items: AlignItems::Center,
                    padding: UiRect::horizontal(px(8)),
                    ..Default::default()
                },
                MenuItem,
                Button,
                TabIndex(0),
                ThemeBackgroundColor(tokens::MENUITEM_BG),
                InheritableThemeTextColor(tokens::MENUITEM_TEXT),
            ));
        }
        ec.insert(Text::new(label));
        if mi.checked != 0 {
            ec.insert(Checked);
        } else {
            ec.remove::<Checked>();
        }
        apply_disabled(&mut commands, ent, mi.disabled != 0);
    }

    for (ent, lm, has_mb) in &mut lazy_menus {
        if !lm.is_changed() && has_mb {
            continue;
        }
        if !has_mb {
            commands.entity(ent).insert((MenuButton, Button, TabIndex(0)));
        }
        apply_disabled(&mut commands, ent, lm.disabled != 0);
    }

    for (ent, sb, sb_opt) in &mut scrollbars {
        if !sb.is_changed() && sb_opt.is_some() {
            continue;
        }
        let orient = if sb.orientation != 0 {
            ControlOrientation::Horizontal
        } else {
            ControlOrientation::Vertical
        };
        let target = if sb.target != Entity::PLACEHOLDER && sb.target.to_bits() != 0 {
            sb.target
        } else {
            ent
        };
        if let Some(mut existing) = sb_opt {
            existing.target = target;
            existing.orientation = orient;
        } else {
            commands.entity(ent).insert((
                Node {
                    width: if sb.orientation != 0 {
                        percent(100)
                    } else {
                        px(8)
                    },
                    height: if sb.orientation != 0 {
                        px(8)
                    } else {
                        percent(100)
                    },
                    ..Default::default()
                },
                Scrollbar {
                    target,
                    orientation: orient,
                    min_thumb_length: 8.0,
                },
                ThemeBackgroundColor(tokens::SCROLLBAR_BG),
            ));
        }
        apply_disabled(&mut commands, ent, sb.disabled != 0);
    }

    for (ent, _vk, has_node) in &keyboards {
        if !has_node {
            commands.entity(ent).insert((
                Node {
                    display: Display::Flex,
                    flex_direction: FlexDirection::Column,
                    row_gap: px(4),
                    ..Default::default()
                },
                TabGroup::new(0),
            ));
        }
    }
}
