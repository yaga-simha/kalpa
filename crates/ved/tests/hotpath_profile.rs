#![forbid(unsafe_code)]
//! Opt-in `hotpath` CPU & allocation profiling harness for `ved`.
//!
//! Run with:
//! `cargo test --profile profiling -p ved --features profiling --test hotpath_profile -- --nocapture`
//! `cargo test --profile profiling -p ved --features profiling-alloc --test hotpath_profile -- --nocapture`

#[cfg(feature = "profiling")]
mod prof {
    use std::time::Duration;

    use bevy::a11y::AccessibilityPlugin;
    use bevy::asset::AssetPlugin;
    use bevy::gizmos::GizmoPlugin;
    use bevy::input::InputPlugin;
    use bevy::input_focus::{FocusCause, InputDispatchPlugin, InputFocus, InputFocusPlugin};
    use bevy::mesh::MeshPlugin;
    use bevy::picking::DefaultPickingPlugins;
    use bevy::prelude::*;
    use bevy::scene::ScenePlugin;
    use bevy::state::app::StatesPlugin;
    use bevy::text::{EditableText, TextPlugin};
    use bevy::time::TimeUpdateStrategy;
    use bevy::ui::UiPlugin;
    use bevy::ui_widgets::UiWidgetsPlugins;
    use bevy::window::{ExitCondition, WindowPlugin};
    use kalpa_abi::InlineStr;
    use kalpa_runtime::{EntityName, KalpaPlugin, SurfaceParams};
    use ved::{VedInputFocus, VedPlugin, VedState, VedTab};

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

    fn new_headless_ved_app(start_open: bool, dt_ms: u64) -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            ScenePlugin,
            TransformPlugin,
            InputPlugin,
            InputFocusPlugin,
            InputDispatchPlugin,
            WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..Default::default()
            },
            AccessibilityPlugin,
            TextPlugin,
        ));
        app.add_plugins((
            MeshPlugin,
            UiPlugin,
            UiWidgetsPlugins,
            DefaultPickingPlugins,
            GizmoPlugin,
            StatesPlugin,
        ));
        app.init_asset::<Shader>();
        app.init_asset::<Image>();
        app.init_asset::<TextureAtlasLayout>();
        app.add_plugins((
            KalpaPlugin::default(),
            VedPlugin {
                start_open,
                ..Default::default()
            },
        ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            dt_ms,
        )));
        app
    }

    fn spawn_entities(world: &mut World, count: usize) -> Entity {
        let mut first = None;
        for i in 0..count {
            let mut e = world.spawn((
                Transform::from_xyz(i as f32 * 0.1, 1.0, 0.0),
                GlobalTransform::default(),
                SurfaceParams::default(),
            ));
            if i == 0 {
                e.insert(EntityName(InlineStr::<64>::from_str_trunc("BenchFocus")));
                first = Some(e.id());
            }
        }
        first.unwrap_or(Entity::PLACEHOLDER)
    }

    #[hotpath::measure]
    fn step_collapsed_idle(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn step_expanded_10hz(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn step_picker_rebuild(app: &mut App, filter: &str) {
        app.world_mut()
            .resource_mut::<VedState>()
            .entity_filter
            .clear();
        app.world_mut()
            .resource_mut::<VedState>()
            .entity_filter
            .push_str(filter);
        app.update();
    }

    #[hotpath::measure]
    fn step_input_focus_arbitration(app: &mut App, text_ent: Entity, step: usize) {
        match step % 3 {
            0 => {
                app.world_mut().resource_mut::<InputFocus>().clear();
                app.world_mut().resource_mut::<VedState>().detach_cam = false;
            }
            1 => {
                app.world_mut().resource_mut::<InputFocus>().clear();
                app.world_mut().resource_mut::<VedState>().detach_cam = true;
            }
            _ => {
                app.world_mut()
                    .resource_mut::<InputFocus>()
                    .set(text_ent, FocusCause::Navigated);
            }
        }
        app.update();
        let _ = *app.world().resource::<VedInputFocus>();
    }

    #[test]
    fn hotpath_profile_ved_scenarios() {
        let _guard = hotpath::HotpathGuardBuilder::new("ved")
            .functions_limit(30)
            .build();

        // 1. Collapsed idle (1,000 entities, 60 frames @ 16 ms)
        let mut collapsed = new_headless_ved_app(false, 16);
        let selected = spawn_entities(collapsed.world_mut(), 1_000);
        collapsed.world_mut().resource_mut::<VedState>().selected = Some(selected);
        for _ in 0..3 {
            collapsed.update();
        }
        for _ in 0..60 {
            step_collapsed_idle(&mut collapsed);
        }

        // 2. Expanded 10 Hz refresh (1,000 entities, 30 frames @ 110 ms)
        let mut expanded = new_headless_ved_app(true, 110);
        let selected = spawn_entities(expanded.world_mut(), 1_000);
        {
            let mut state = expanded.world_mut().resource_mut::<VedState>();
            state.selected = Some(selected);
            state.active_tab = VedTab::Entity;
        }
        for _ in 0..3 {
            expanded.update();
        }
        for _ in 0..30 {
            step_expanded_10hz(&mut expanded);
        }

        // 3. Expanded picker rebuild (20 alternating filter changes)
        for i in 0..20 {
            let filter = if i % 2 == 0 { "Bench" } else { "" };
            step_picker_rebuild(&mut expanded, filter);
        }

        // 4. Input focus arbitration (60 frames cycling Game / DetachCam / TextInput)
        let mut focus_app = new_headless_ved_app(true, 16);
        let text_ent = focus_app
            .world_mut()
            .spawn((Node::default(), EditableText::new("filter")))
            .id();
        for _ in 0..2 {
            focus_app.update();
        }
        for step in 0..60 {
            step_input_focus_arbitration(&mut focus_app, text_ent, step);
        }
    }
}
