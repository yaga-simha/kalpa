//! Complete Bevy `0.20.1` `bevy_feathers` & `bevy_ui_widgets` POD sync plugin.
#![forbid(unsafe_code)]

pub mod containers;
pub mod controls;
pub mod display;
pub mod events;
pub mod slots;
pub mod theme;

use bevy_app::prelude::*;
use bevy_asset::AssetServer;
use bevy_ecs::prelude::*;
use bevy_feathers::controls::UnitsRegistry;
use bevy_feathers::dark_theme::create_dark_theme;
use bevy_input_focus::{InputFocus, InputFocusVisible};

pub use containers::{
    UiDialog, UiDockGroup, UiDockTab, UiFlexColumn, UiFlexRow, UiPane, UiPaneBody, UiPaneHeader,
    UiPaneHeaderDivider, UiPopover, UiScrollArea, UiSplitter,
};
pub use controls::{
    FrequencyHertz, LengthCentimeters, LengthMillimeters, RatioPercent, TimeMilliseconds, UiButton,
    UiCheckbox, UiColorPlane, UiColorSlider, UiColorSwatch, UiColorSwatchGrid, UiLazyMenu,
    UiListView, UiMenuButton, UiMenuItem, UiMenuPopup, UiNumberInput, UiRadioButton, UiRadioGroup,
    UiScrollbar, UiSelect, UiSlider, UiTextInput, UiToggleSwitch, UiVirtualKeyboard,
};
pub use display::{UiBadge, UiDivider, UiIcon, UiLabel, UiProgressBar, UiSpinner, UiTooltip};
pub use events::{
    UiActivate, UiCheckedChange, UiDialogClose, UiLazyMenuOpen, UiMenuSelect, UiTextChange,
    UiTextSubmit, UiValueChange, UiValueCommit,
};
pub use slots::UiSlot;
pub use theme::{
    FeathersTheme, UiTheme, UiThemeToken, feathers_theme, kalpa_feathers_theme_reset_token,
    kalpa_feathers_theme_set_token,
};

/// Registers `bevy_feathers` plugins (guarded by [`AssetServer`]), [`UiTheme`] with Bevy's dark
/// preset, all 9 `NumberUnit` formats, widget observers, and `PostUpdate` synchronization systems.
#[derive(Default, Debug, Clone, Copy)]
pub struct KalpaFeathersSyncPlugin;

impl Plugin for KalpaFeathersSyncPlugin {
    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<AssetServer>()
            && app.is_plugin_added::<bevy_ui_render::UiRenderPlugin>()
        {
            if !app.world().contains_resource::<UiTheme>() {
                app.add_plugins(bevy_feathers::FeathersPlugins);
            }
        } else {
            app.init_resource::<UiTheme>()
                .init_resource::<UnitsRegistry>()
                .init_resource::<InputFocus>()
                .init_resource::<InputFocusVisible>();
        }

        // Seed dark theme defaults when UiTheme hasn't been populated yet (headless minimal apps).
        {
            let mut ui_theme = app.world_mut().get_resource_or_init::<UiTheme>();
            if ui_theme.0.token_assignments.is_empty() {
                ui_theme.0 = create_dark_theme();
            }
        }
        {
            let mut units = app.world_mut().get_resource_or_init::<UnitsRegistry>();
            controls::register_extra_number_units(&mut units);
        }

        app.init_resource::<FeathersTheme>();
        events::register_ui_event_observers(app);

        app.add_systems(
            PostUpdate,
            (
                slots::route_late_slotted_children,
                (
                    containers::sync_ui_pane,
                    containers::sync_ui_pane_parts,
                    containers::sync_ui_scroll_area,
                    containers::sync_ui_dock,
                    containers::sync_ui_splitter,
                    containers::sync_ui_dialog,
                    containers::sync_ui_popover,
                    containers::sync_ui_flex_helpers,
                ),
                (
                    display::sync_ui_label,
                    display::sync_ui_badge,
                    display::sync_ui_indicators,
                    display::sync_ui_icon,
                ),
                (
                    controls::sync_ui_button,
                    controls::sync_ui_checkboxes_and_toggles,
                    controls::sync_ui_radios,
                    controls::sync_ui_sliders_and_color_pickers,
                    controls::sync_ui_swatches,
                    controls::sync_ui_inputs,
                    controls::sync_ui_menus_lists_and_scroll,
                ),
                events::sync_editable_text_back,
                theme::sync_feathers_theme,
                theme::propagate_inherited_theme_text_colors,
            )
                .chain(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KalpaPendingHostEvents, UiPool};
    use bevy_feathers::controls::NumberInputUnits;
    use bevy_feathers::font_styles::InheritableFont;
    use bevy_feathers::theme::{InheritableThemeTextColor, ThemedText};
    use bevy_text::TextColor;
    use bevy_ui::Checked;
    use bevy_ui::prelude::*;
    use bevy_ui_widgets::{Activate, SliderStep, SliderValue, ValueChange};
    use kalpa_abi::InlineStr;

    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins((crate::ui::KalpaUiSyncPlugin, KalpaFeathersSyncPlugin));
        app.init_resource::<KalpaPendingHostEvents>();
        app
    }

    #[test]
    fn slot_reparenting_preserves_user_children_on_pane_resync() {
        let mut app = test_app();
        let pane = app.world_mut().spawn(UiPane::default()).id();
        let hdr_child = app
            .world_mut()
            .spawn((
                ChildOf(pane),
                UiSlot {
                    slot: UiSlot::HEADER,
                    ..Default::default()
                },
            ))
            .id();
        let body_child = app
            .world_mut()
            .spawn((
                ChildOf(pane),
                UiSlot {
                    slot: UiSlot::BODY,
                    ..Default::default()
                },
            ))
            .id();

        app.update();

        let targets = app
            .world()
            .get::<slots::UiSlotTargets>(pane)
            .expect("UiSlotTargets created");
        assert!(targets.header.is_some());
        assert!(targets.body.is_some());
        assert_eq!(app.world().get::<ChildOf>(hdr_child).map(|c| c.parent()), targets.header);
        assert_eq!(app.world().get::<ChildOf>(body_child).map(|c| c.parent()), targets.body);

        // Mutate UiPane style props -> structural rebuild must preserve both slotted children.
        app.world_mut()
            .get_mut::<UiPane>(pane)
            .expect("UiPane")
            .padding = 20.0;
        app.update();

        let targets2 = app
            .world()
            .get::<slots::UiSlotTargets>(pane)
            .expect("UiSlotTargets preserved");
        assert_eq!(app.world().get::<ChildOf>(hdr_child).map(|c| c.parent()), targets2.header);
        assert_eq!(app.world().get::<ChildOf>(body_child).map(|c| c.parent()), targets2.body);
        assert!(app.world().entities().contains(hdr_child));
        assert!(app.world().entities().contains(body_child));
    }

    #[test]
    fn widgets_custom_units_and_two_way_anti_ping_pong() {
        let mut app = test_app();
        {
            let units = app.world().resource::<UnitsRegistry>();
            assert_eq!(
                units.resolve(Some(&NumberInputUnits::new(&LengthCentimeters))).id(),
                "length_centimeters"
            );
            assert_eq!(
                units.resolve(Some(&NumberInputUnits::new(&LengthMillimeters))).id(),
                "length_millimeters"
            );
            assert_eq!(
                units.resolve(Some(&NumberInputUnits::new(&TimeMilliseconds))).id(),
                "time_milliseconds"
            );
            assert_eq!(
                units.resolve(Some(&NumberInputUnits::new(&FrequencyHertz))).id(),
                "frequency_hertz"
            );
            assert_eq!(
                units.resolve(Some(&NumberInputUnits::new(&RatioPercent))).id(),
                "ratio_percent"
            );
        }

        let text_h = app.world_mut().resource_mut::<UiPool>().alloc_text();
        let _ = app
            .world_mut()
            .resource_mut::<UiPool>()
            .set_text(text_h, "Gain");

        let slider = app
            .world_mut()
            .spawn((
                UiSlider {
                    value: 0.25,
                    min: 0.0,
                    max: 1.0,
                    step: 0.05,
                    precision: 2,
                    ..Default::default()
                },
                UiCheckbox {
                    checked: 0,
                    pool_handle: text_h,
                    ..Default::default()
                },
                UiNumberInput {
                    value: 12.5,
                    min: 0.0,
                    max: 100.0,
                    step: 0.5,
                    precision: 1,
                    unit: 4, // LengthCentimeters
                    ..Default::default()
                },
            ))
            .id();

        app.update();
        assert_eq!(app.world().get::<SliderValue>(slider).map(|s| s.0), Some(0.25));
        assert_eq!(app.world().get::<SliderStep>(slider).map(|s| s.0), Some(0.05));
        assert!(app.world().get::<NumberInputUnits>(slider).is_some());
        assert!(!app.world().entity(slider).contains::<Checked>());

        // Host widget value change updates POD + queues UiValueChange without overwriting with stale POD.
        app.world_mut().trigger(ValueChange {
            source: slider,
            value: 0.8_f32,
            is_final: true,
        });
        app.world_mut().trigger(ValueChange {
            source: slider,
            value: true,
            is_final: true,
        });
        app.update();

        assert_eq!(app.world().get::<UiSlider>(slider).map(|s| s.value), Some(0.8));
        assert_eq!(app.world().get::<UiCheckbox>(slider).map(|c| c.checked), Some(1));
        assert_eq!(app.world().get::<SliderValue>(slider).map(|s| s.0), Some(0.8));
        assert!(app.world().entity(slider).contains::<Checked>());

        let queued = &app.world().resource::<KalpaPendingHostEvents>().events;
        assert!(queued.iter().any(|e| e.event_name == "UiValueChange" && e.target == slider));
        assert!(queued.iter().any(|e| e.event_name == "UiCheckedChange" && e.target == slider));
    }

    #[test]
    fn theme_preset_switch_and_themed_text_propagation() {
        let mut app = test_app();
        let root = app
            .world_mut()
            .spawn((
                InheritableThemeTextColor(bevy_feathers::tokens::TEXT_MAIN),
                InheritableFont::default(),
            ))
            .id();
        let leaf = app
            .world_mut()
            .spawn((ChildOf(root), ThemedText, Text::new("ThemeText"), TextColor::default()))
            .id();

        app.update();
        let dark_color = app.world().get::<TextColor>(leaf).map(|c| c.0);

        // Switch to light preset first, then apply explicit token override on the next frame.
        app.world_mut().resource_mut::<FeathersTheme>().preset = 1;
        app.update();
        let light_color = app.world().get::<TextColor>(leaf).map(|c| c.0);
        assert_ne!(dark_color, light_color);
        assert!(app.world().entity(root).contains::<bevy_app::Propagate<TextColor>>());

        {
            let tok_name = bevy_feathers::tokens::TEXT_MAIN.to_string();
            let mut ui_theme = app.world_mut().resource_mut::<UiTheme>();
            feathers_theme::set_token(
                &mut ui_theme,
                InlineStr::from_str_trunc(&tok_name),
                bevy_math::Vec4::new(0.1, 0.2, 0.3, 1.0),
            );
        }
        app.update();
        let overridden_color = app.world().get::<TextColor>(leaf).map(|c| c.0);
        assert_eq!(
            overridden_color,
            Some(bevy_color::Color::linear_rgba(0.1, 0.2, 0.3, 1.0))
        );
    }

    #[test]
    fn activate_queues_ui_activate_host_event() {
        let mut app = test_app();
        let btn = app.world_mut().spawn(UiButton::default()).id();
        app.update();
        app.world_mut().trigger(Activate { entity: btn });
        let queued = &app.world().resource::<KalpaPendingHostEvents>().events;
        assert!(queued.iter().any(|e| e.event_name == "UiActivate" && e.target == btn));
    }
}
