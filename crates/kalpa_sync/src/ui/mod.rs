//! Complete Bevy `0.20.1` `bevy_ui`, `bevy_input_focus`, and `bevy_ui_render` POD sync plugin.
#![forbid(unsafe_code)]

pub mod interaction;
pub mod layout;
pub mod material;
pub mod pool;
pub mod visuals;

use bevy_app::prelude::*;
use bevy_asset::{AssetApp, AssetServer};
use bevy_ecs::prelude::*;
use bevy_ui_render::{UiRenderPlugin, prelude::UiMaterialPlugin};

pub use interaction::{
    UiComputed, UiCursorRel, UiFocusState, UiHovered, UiInteractionDisabled, UiPressed, UiTabStop,
};
pub use layout::{
    UiBoxSpacing, UiGridPlacement, UiGridTemplate, UiLayout, UiRectVal, UiScaleConfig, UiScroll,
    UiTargetCam, UiVal, UiZIndex, kalpa_ui_auto, kalpa_ui_em, kalpa_ui_pct, kalpa_ui_px,
    kalpa_ui_rem, kalpa_ui_vh, kalpa_ui_vmax, kalpa_ui_vmin, kalpa_ui_vw, ui,
};
pub use material::{
    AbstractUiMaterial, KalpaUiShaderKey, OwnedUiMaterialHandle, UiMaterialCache, UiShaderAsset,
    UiShaderParams,
};
pub use pool::{
    UiGradientStop, UiPool, UiShadowSpec, UiSliceHandle, UiTextHandle,
    kalpa_ui_pool_alloc_gradient_stops, kalpa_ui_pool_alloc_options, kalpa_ui_pool_alloc_shadows,
    kalpa_ui_pool_alloc_swatches, kalpa_ui_pool_alloc_text, kalpa_ui_pool_clear_text,
    kalpa_ui_pool_free_slice, kalpa_ui_pool_free_text, kalpa_ui_pool_push_gradient_stop,
    kalpa_ui_pool_push_option, kalpa_ui_pool_push_shadow, kalpa_ui_pool_push_str,
    kalpa_ui_pool_push_swatch, kalpa_ui_pool_set_text, ui_pool,
};
pub use visuals::{
    UiBorderPerSide, UiGradient, UiImageAsset, UiImageParams, UiShadow, UiStyle, UiTextContent,
    UiTextParams, UiTextSpan, UiViewport,
};

/// Registers UI resources, [`UiMaterialPlugin<AbstractUiMaterial>`] (when [`AssetServer`] exists),
/// and `PostUpdate` layout, visual, material, and interaction readback sync systems.
#[derive(Default, Debug, Clone, Copy)]
pub struct KalpaUiSyncPlugin;

impl Plugin for KalpaUiSyncPlugin {
    fn build(&self, app: &mut App) {
        if app.world().contains_resource::<AssetServer>() {
            if app.is_plugin_added::<UiRenderPlugin>() {
                app.add_plugins(UiMaterialPlugin::<AbstractUiMaterial>::default());
            } else {
                app.init_asset::<AbstractUiMaterial>();
            }
        }
        app.init_resource::<bevy_picking::pointer::PointerMap>()
            .init_resource::<UiPool>()
            .init_resource::<UiFocusState>()
            .init_resource::<UiScaleConfig>()
            .init_resource::<UiMaterialCache>()
            .add_systems(
                PostUpdate,
                (
                    (
                        layout::sync_ui_node,
                        layout::sync_ui_scroll,
                        layout::sync_ui_zindex,
                        layout::sync_ui_target_cam,
                        layout::sync_ui_scale,
                    ),
                    (
                        visuals::sync_ui_style,
                        visuals::sync_ui_border_only,
                        visuals::sync_ui_shadow,
                        visuals::sync_ui_gradient,
                        visuals::sync_ui_image,
                        visuals::sync_ui_viewport,
                        visuals::sync_ui_text_params,
                        visuals::sync_ui_text_content,
                        visuals::sync_ui_text_span,
                        material::sync_ui_shader_material,
                    ),
                    (
                        interaction::sync_ui_computed,
                        interaction::sync_ui_cursor_rel,
                        interaction::sync_ui_pointer_tags,
                        interaction::sync_ui_focus_state,
                        interaction::sync_ui_tab_stops,
                    ),
                )
                    .chain(),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KalpaSyncPlugin;
    use bevy_ecs::hierarchy::ChildOf;
    use bevy_input_focus::{InputFocus, InputFocusVisible};
    use bevy_text::FontSize;
    use bevy_ui::widget::{Text, ViewportNode};
    use bevy_ui::{BackgroundColor, BoxShadow, Node, UiScale, Val};
    use kalpa_abi::InlineStr;

    #[test]
    fn ui_pool_generational_handles_and_slices() {
        let mut pool = UiPool::default();
        let h1 = pool.alloc_text();
        assert!(pool.set_text(h1, "Hello"));
        assert!(pool.push_str(h1, " Kalpa"));
        assert_eq!(pool.get_text(h1), Some("Hello Kalpa"));

        pool.free_text(h1);
        assert_eq!(pool.get_text(h1), None);
        assert!(!pool.set_text(h1, "Stale"));

        let h2 = pool.alloc_text();
        assert_ne!(h1, h2);
        assert_eq!(pool.get_text(h1), None);

        let stops = pool.alloc_gradient_stops();
        assert!(pool.push_gradient_stop(
            stops,
            UiGradientStop {
                color: [1.0, 0.0, 0.0, 1.0],
                point: 0.25,
                hint: 0.5,
            },
        ));
        assert_eq!(pool.get_gradient_stops(stops).len(), 1);
        pool.free_slice(stops);
        assert!(pool.get_gradient_stops(stops).is_empty());
    }

    #[test]
    fn ui_val_all_nine_variants_convert() {
        assert_eq!(UiVal::AUTO.to_bevy(), Val::Auto);
        assert_eq!(UiVal::px(12.0).to_bevy(), Val::Px(12.0));
        assert_eq!(UiVal::pct(50.0).to_bevy(), Val::Percent(50.0));
        assert_eq!(UiVal::vw(10.0).to_bevy(), Val::Vw(10.0));
        assert_eq!(UiVal::vh(20.0).to_bevy(), Val::Vh(20.0));
        assert_eq!(UiVal::vmin(5.0).to_bevy(), Val::VMin(5.0));
        assert_eq!(UiVal::vmax(8.0).to_bevy(), Val::VMax(8.0));
        assert_eq!(UiVal::em(1.5).to_bevy(), Val::Em(1.5));
        assert_eq!(UiVal::rem(2.0).to_bevy(), Val::Rem(2.0));
    }

    #[test]
    fn headless_ui_layout_style_text_viewport_and_focus_sync() {
        let mut app = App::new();
        app.add_plugins(KalpaSyncPlugin)
            .init_resource::<UiScale>()
            .init_resource::<InputFocus>()
            .init_resource::<InputFocusVisible>();

        let cam = app.world_mut().spawn_empty().id();
        let text_h = {
            let mut pool = app.world_mut().resource_mut::<UiPool>();
            let h = pool.alloc_text();
            pool.set_text(h, "Dynamic from UiPool");
            h
        };

        let root = app
            .world_mut()
            .spawn((
                UiLayout {
                    width: UiVal::px(320.0),
                    height: UiVal::px(180.0),
                    ..Default::default()
                },
                UiGridTemplate {
                    cols: InlineStr::from_str_trunc("1fr 2fr auto 120px"),
                    rows: InlineStr::from_str_trunc("40px minmax(20px, 1fr)"),
                },
                UiStyle {
                    bg_color: [0.1, 0.2, 0.3, 1.0],
                    border_radius: [6.0; 4],
                    ..Default::default()
                },
                UiShadow::default(),
                UiViewport { camera: cam },
            ))
            .id();

        let label = app
            .world_mut()
            .spawn((
                ChildOf(root),
                UiTextParams {
                    font_size: 1.25,
                    ..Default::default()
                },
                UiTextContent {
                    text: InlineStr::from_str_trunc("Fallback"),
                    pool_handle: text_h,
                    _pad: 0,
                },
            ))
            .id();

        app.world_mut().resource_mut::<UiFocusState>().focused = label;
        app.world_mut().resource_mut::<UiFocusState>().visible_ring = 1;
        app.update();

        let node = app.world().get::<Node>(root).expect("Node synced");
        assert_eq!(node.width, Val::Px(320.0));
        assert_eq!(node.grid_template_columns.len(), 4);
        assert_eq!(node.grid_template_rows.len(), 2);
        assert!(app.world().get::<BackgroundColor>(root).is_some());
        assert!(app.world().get::<BoxShadow>(root).is_some());
        assert_eq!(
            app.world()
                .get::<ViewportNode>(root)
                .expect("ViewportNode")
                .camera,
            Some(cam)
        );
        assert_eq!(
            app.world().get::<Text>(label).expect("Text").0,
            "Dynamic from UiPool"
        );
        assert_eq!(
            app.world()
                .get::<bevy_text::TextFont>(label)
                .expect("TextFont")
                .font_size,
            FontSize::Rem(1.25)
        );
        assert_eq!(app.world().resource::<InputFocus>().get(), Some(label));
        assert!(app.world().resource::<InputFocusVisible>().0);
    }
}
