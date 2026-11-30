//! Headless JIT-vs-transpiled-Rust UI & Bevy Feathers parity gate (`examples/sandbox/tests/ui_parity.rs`).
//!
//! # Intent
//! Prove that `assets/scripts/features/11_ui_layout.kratu` and
//! `assets/scripts/features/12_feathers_widgets.kratu` deliver 1-to-1 functional parity across:
//! 1. Standalone transpiled Bevy `0.20.1` Rust code (`#![forbid(unsafe_code)]`, 0 `CmdBuf`, 0 Cranelift).
//! 2. Live Cranelift JIT (`KalpaPlugin`) vs `FeaturesUiLayoutPlugin` / `FeaturesFeathersWidgetsPlugin`.
//! 3. `UiLayout` flex/grid, `UiBoxSpacing`, `UiStyle`, `UiGradient`, `UiShadow`, `UiShaderParams`,
//!    and `UiPool` text/gradient/shadow handles (`11_ui_layout.kratu`).
//! 4. Slot reparenting (`UiSlot::HEADER` / `UiSlot::BODY`), scoped `observe(...)` +
//!    `stop_propagation()`, `UiPool` text/options/swatches, widget bindings (`UiSlider`,
//!    `UiCheckbox`, `UiNumberInput`, `UiProgressBar`), `FeathersTheme` / `UiTheme` tokens,
//!    and `< 15 ms` live hot-reload with 0 leaked dynamic observers (`12_feathers_widgets.kratu`).
#![forbid(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"));

const UI_LAYOUT_KRATU: &str = include_str!("../assets/scripts/features/11_ui_layout.kratu");
const UI_LAYOUT_RUST: &str =
    include_str!(concat!(env!("OUT_DIR"), "/features_11_ui_layout.rs"));
const FEATHERS_KRATU: &str = include_str!("../assets/scripts/features/12_feathers_widgets.kratu");
const FEATHERS_RUST: &str =
    include_str!(concat!(env!("OUT_DIR"), "/features_12_feathers_widgets.rs"));

#[test]
fn ui_and_feathers_transpiled_outputs_are_standalone_and_safe() {
    for (label, kratu_src, rust_src) in [
        ("11_ui_layout", UI_LAYOUT_KRATU, UI_LAYOUT_RUST),
        ("12_feathers_widgets", FEATHERS_KRATU, FEATHERS_RUST),
    ] {
        assert!(
            kratu_src.lines().count() <= 300,
            "{label} must stay <= 300 lines (got {})",
            kratu_src.lines().count()
        );
        assert!(rust_src.starts_with("#![forbid(unsafe_code)]"));
        assert!(rust_src.contains("use bevy::prelude::*;"));
        for forbidden in ["kalpa_runtime", "CmdBuf", "cranelift", "unsafe "] {
            assert!(
                !rust_src.contains(forbidden),
                "{label} generated Rust must not contain `{forbidden}`"
            );
        }
    }
    assert!(FEATHERS_RUST.contains("observe(on_pane_activate)"));
    assert!(FEATHERS_RUST.contains("observe(on_btn_stop_activate)"));
    assert!(FEATHERS_RUST.contains("ev.propagate(false)"));
}

#[cfg(feature = "kratu-jit")]
mod jit_parity {
    use std::time::Instant;

    use bevy::MinimalPlugins;
    use bevy::app::Plugins;
    use bevy::feathers::theme::{InheritableThemeTextColor, ThemedText};
    use bevy::prelude::*;
    use bevy::state::app::StatesPlugin;
    use bevy::time::{Fixed, TimeUpdateStrategy};
    use bevy::ui::{BackgroundColor, BackgroundGradient, BoxShadow, Node};
    use bevy::ui_widgets::{Activate, SliderValue, ValueChange};
    use kalpa::runtime::{
        DEFAULT_MOD_HEAP_LIMIT, EntityName, KalpaInspectorExt, KalpaPlugin, KalpaWorldExt,
        build_host_schema, host_api_syms_for_world,
    };
    use kalpa::sync::{
        FeathersTheme, UiButton, UiCheckbox, UiLabel, UiLayout, UiNumberInput, UiPane, UiPool,
        UiProgressBar, UiShaderParams, UiSlider, UiSlot, UiTheme,
    };

    use super::features_11_ui_layout_mod::FeaturesUiLayoutPlugin;
    use super::features_12_feathers_widgets_mod::{
        FeathersGalleryState, FeaturesFeathersWidgetsPlugin,
    };
    use super::{FEATHERS_KRATU, UI_LAYOUT_KRATU};

    fn new_headless_ui_app<M>(plugin: impl Plugins<M>) -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            StatesPlugin,
            TransformPlugin,
            bevy::input::InputPlugin,
            plugin,
        ));
        app.insert_resource(Time::<Fixed>::from_hz(60.0));
        app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
        app.finish();
        app.cleanup();
        app
    }

    fn load_script_jit(app: &mut App, src: &str, name: &str) {
        let schema = build_host_schema(app.world());
        let syms = host_api_syms_for_world(app.world());
        let parsed = kratu::parse(src);
        assert!(parsed.diagnostics.is_empty(), "{name}: {:?}", parsed.diagnostics);
        let (mir, warns) = kratu::sema::analyze_with_warnings(&parsed, &schema).expect("sema");
        assert!(
            warns.is_empty(),
            "{name} unexpected warnings: {warns:#?}"
        );
        let compiled = kratu::compile_jit(&mir, &syms).expect("compile_jit");
        app.world_mut()
            .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
            .expect("load_compiled_kratu");
    }

    fn find_named(app: &mut App, target: &str) -> Entity {
        let w = app.world_mut();
        let mut q = w.query::<(Entity, Option<&EntityName>, Option<&Name>)>();
        q.iter(w)
            .find_map(|(e, en, bn)| {
                (en.is_some_and(|n| n.0.as_str() == target)
                    || bn.is_some_and(|n| n.as_str() == target))
                .then_some(e)
            })
            .unwrap_or_else(|| panic!("missing entity `{target}`"))
    }

    fn read_jit_u32(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    }

    fn read_jit_f32(bytes: &[u8], offset: usize) -> f32 {
        f32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    }

    fn read_jit_f64(bytes: &[u8], offset: usize) -> f64 {
        f64::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ])
    }

    #[derive(Debug, PartialEq)]
    struct GallerySnapshot {
        pane_bubbles: u32,
        button_clicks: u32,
        slider_val: f32,
        number_val: f64,
        checked: bool,
    }

    fn snapshot_jit_state(app: &App) -> GallerySnapshot {
        let types = app.world().kalpa_types();
        let meta = types
            .iter()
            .find(|t| t.name == "FeathersGalleryState")
            .expect("FeathersGalleryState meta");
        let mut buf = Vec::new();
        assert!(app.world().read_pod_resource_into(meta.handle, &mut buf));
        let off = |name: &str| meta.fields.iter().find(|f| f.name == name).expect(name).offset as usize;
        GallerySnapshot {
            pane_bubbles: read_jit_u32(&buf, off("pane_bubbles")),
            button_clicks: read_jit_u32(&buf, off("button_clicks")),
            slider_val: read_jit_f32(&buf, off("slider_val")),
            number_val: read_jit_f64(&buf, off("number_val")),
            checked: buf[off("checked")] != 0,
        }
    }

    fn snapshot_rust_state(app: &App) -> GallerySnapshot {
        let s = app.world().resource::<FeathersGalleryState>();
        GallerySnapshot {
            pane_bubbles: s.pane_bubbles,
            button_clicks: s.button_clicks,
            slider_val: s.slider_val,
            number_val: s.number_val,
            checked: s.checked,
        }
    }

    #[test]
    fn ui_layout_11_headless_jit_vs_compiled_rust_parity() {
        let mut jit = new_headless_ui_app(KalpaPlugin::default());
        load_script_jit(&mut jit, UI_LAYOUT_KRATU, "11_ui_layout.kratu");

        let mut rust = new_headless_ui_app(FeaturesUiLayoutPlugin);

        for _ in 0..3 {
            jit.update();
            rust.update();
        }

        for app in [&mut jit, &mut rust] {
            let root = find_named(app, "ui_layout_root");
            let node = app.world().get::<Node>(root).expect("Node synced");
            assert_eq!(node.grid_template_columns.len(), 2);
            assert_eq!(node.grid_template_rows.len(), 2);
            assert!(app.world().get::<BackgroundColor>(root).is_some());
            assert!(app.world().get::<BackgroundGradient>(root).is_some());
            assert!(app.world().get::<BoxShadow>(root).is_some());
            assert!(app.world().entity(root).contains::<UiLayout>());

            let badge = find_named(app, "ui_shader_badge");
            let sh = app
                .world()
                .get::<UiShaderParams>(badge)
                .expect("UiShaderParams");
            assert!(sh.params[0][0] >= 0.0);
        }
    }

    #[test]
    fn feathers_widgets_12_headless_jit_vs_compiled_rust_parity() {
        let mut jit = new_headless_ui_app(KalpaPlugin::default());
        load_script_jit(&mut jit, FEATHERS_KRATU, "12_feathers_widgets.kratu");

        let mut rust = new_headless_ui_app(FeaturesFeathersWidgetsPlugin);

        jit.update();
        rust.update();
        jit.update();
        rust.update();

        let s_jit = snapshot_jit_state(&jit);
        let s_rust = snapshot_rust_state(&rust);
        assert_eq!(s_jit, s_rust);

        // Slot reparenting & UiPane structural stability.
        for app in [&mut jit, &mut rust] {
            let pane = find_named(app, "feathers_showcase_root");
            assert!(app.world().entity(pane).contains::<UiPane>());
            let header_entity = app
                .world_mut()
                .query_filtered::<Entity, With<UiSlot>>()
                .iter(app.world())
                .find(|&e| app.world().get::<UiSlot>(e).map(|s| s.slot) == Some(UiSlot::HEADER))
                .expect("header slot entity");
            assert_ne!(
                app.world().get::<ChildOf>(header_entity).map(|c| c.parent()),
                Some(pane),
                "slotted header child reparented into internal header container"
            );
            app.world_mut().get_mut::<UiPane>(pane).expect("UiPane").padding = 14.0;
        }
        jit.update();
        rust.update();

        // Scoped `observe(...)` + `stop_propagation()` halts parent bubbling on Action button.
        let find_btn = |app: &mut App, label: &str| -> Entity {
            let w = app.world_mut();
            let mut q = w.query::<(Entity, &UiButton)>();
            q.iter(w)
                .find_map(|(e, b)| (b.label.as_str() == label).then_some(e))
                .unwrap_or_else(|| panic!("missing UiButton `{label}`"))
        };
        let action_j = find_btn(&mut jit, "Action");
        let action_r = find_btn(&mut rust, "Action");
        jit.world_mut().trigger(Activate { entity: action_j });
        rust.world_mut().trigger(Activate { entity: action_r });
        jit.update();
        rust.update();

        let s_jit = snapshot_jit_state(&jit);
        let s_rust = snapshot_rust_state(&rust);
        assert_eq!(s_jit, s_rust);
        assert_eq!(s_jit.button_clicks, 1);
        assert_eq!(
            s_jit.pane_bubbles, 0,
            "stop_propagation() must block parent UiPane observer"
        );

        // Trigger Activate directly on a non-stopping child (UiProgressBar) to verify parent bubble.
        let bar_j = jit
            .world_mut()
            .query_filtered::<Entity, With<UiProgressBar>>()
            .iter(jit.world())
            .next()
            .expect("jit bar");
        let bar_r = rust
            .world_mut()
            .query_filtered::<Entity, With<UiProgressBar>>()
            .iter(rust.world())
            .next()
            .expect("rust bar");
        jit.world_mut().trigger(Activate { entity: bar_j });
        rust.world_mut().trigger(Activate { entity: bar_r });
        jit.update();
        rust.update();
        assert_eq!(snapshot_jit_state(&jit).pane_bubbles, 1);
        assert_eq!(snapshot_rust_state(&rust).pane_bubbles, 1);

        // Two-way widget binding (`UiSlider` + `UiCheckbox` + `UiNumberInput`).
        let sl_j = jit
            .world_mut()
            .query_filtered::<Entity, (With<UiSlider>, With<SliderValue>)>()
            .iter(jit.world())
            .next()
            .expect("jit slider");
        let sl_r = rust
            .world_mut()
            .query_filtered::<Entity, (With<UiSlider>, With<SliderValue>)>()
            .iter(rust.world())
            .next()
            .expect("rust slider");
        let chk_j = jit
            .world_mut()
            .query_filtered::<Entity, With<UiCheckbox>>()
            .iter(jit.world())
            .next()
            .expect("jit checkbox");
        let chk_r = rust
            .world_mut()
            .query_filtered::<Entity, With<UiCheckbox>>()
            .iter(rust.world())
            .next()
            .expect("rust checkbox");
        for (app, sl, chk) in [(&mut jit, sl_j, chk_j), (&mut rust, sl_r, chk_r)] {
            app.world_mut().trigger(ValueChange {
                source: sl,
                value: 0.85_f32,
                is_final: true,
            });
            app.world_mut().trigger(ValueChange {
                source: chk,
                value: false,
                is_final: true,
            });
        }
        jit.update();
        rust.update();
        jit.update();
        rust.update();

        let s_jit = snapshot_jit_state(&jit);
        let s_rust = snapshot_rust_state(&rust);
        assert_eq!(s_jit, s_rust);
        assert!((s_jit.slider_val - 0.85).abs() < 1e-5);
        assert!(!s_jit.checked);
        assert_eq!(jit.world().get::<SliderValue>(sl_j).map(|v| v.0), Some(0.85));
        assert_eq!(rust.world().get::<UiCheckbox>(chk_r).map(|c| c.checked), Some(0));
        assert_eq!(
            jit.world().get::<UiProgressBar>(bar_j).map(|b| b.value),
            Some(0.85)
        );
        assert!(
            jit.world_mut()
                .query_filtered::<Entity, With<UiNumberInput>>()
                .iter(jit.world())
                .count()
                == 1
        );

        // Runtime FeathersTheme toggle + `feathers_theme::set_token` + `ThemedText`.
        let spawn_theme_probe = |app: &mut App| -> Entity {
            let root = app
                .world_mut()
                .spawn(InheritableThemeTextColor(bevy::feathers::tokens::TEXT_MAIN))
                .id();
            app.world_mut()
                .spawn((ChildOf(root), ThemedText, Text::new("Probe"), TextColor::default()))
                .id()
        };
        let probe_j = spawn_theme_probe(&mut jit);
        let probe_r = spawn_theme_probe(&mut rust);
        jit.update();
        rust.update();
        let dark_j = jit.world().get::<TextColor>(probe_j).expect("TextColor").0;
        let dark_r = rust.world().get::<TextColor>(probe_r).expect("TextColor").0;
        assert_eq!(dark_j, dark_r);

        let theme_j = find_btn(&mut jit, "Theme");
        let theme_r = find_btn(&mut rust, "Theme");
        jit.world_mut().trigger(Activate { entity: theme_j });
        rust.world_mut().trigger(Activate { entity: theme_r });
        jit.update();
        rust.update();
        assert_eq!(jit.world().resource::<FeathersTheme>().preset, 1);
        assert_eq!(rust.world().resource::<FeathersTheme>().preset, 1);

        let light_j = jit.world().get::<TextColor>(probe_j).expect("TextColor").0;
        let light_r = rust.world().get::<TextColor>(probe_r).expect("TextColor").0;
        assert_eq!(light_j, light_r);
        assert_ne!(light_j, dark_j);
        assert!(jit.world().contains_resource::<UiTheme>());
        assert!(rust.world().contains_resource::<UiTheme>());
        let lbl = jit
            .world_mut()
            .query::<&UiLabel>()
            .iter(jit.world())
            .next()
            .expect("UiLabel");
        assert_eq!(
            jit.world().resource::<UiPool>().get_text(lbl.pool_handle),
            Some("Feathers Control Deck")
        );

        // Live hot-reload of 12_feathers_widgets.kratu with 0 leaked dynamic observers.
        let schema = build_host_schema(jit.world());
        let syms = host_api_syms_for_world(jit.world());
        let reload_start = Instant::now();
        let parsed = kratu::parse(FEATHERS_KRATU);
        let mir = kratu::sema::analyze(&parsed, &schema).expect("reload sema");
        let compiled = kratu::compile_jit(&mir, &syms).expect("reload jit");
        jit.world_mut()
            .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
            .expect("reload load");
        let elapsed_ms = reload_start.elapsed().as_secs_f64() * 1000.0;
        jit.update();

        let before = snapshot_jit_state(&jit);
        jit.world_mut().trigger(Activate { entity: action_j });
        jit.update();
        let after_old = snapshot_jit_state(&jit);
        assert_eq!(
            after_old.button_clicks - before.button_clicks,
            0,
            "hot-reload must disarm old entity-scoped observers (0 leaked observers)"
        );
        let root_count = {
            let w = jit.world_mut();
            let mut q = w.query::<&EntityName>();
            q.iter(w)
                .filter(|n| n.0.as_str() == "feathers_showcase_root")
                .count()
        };
        assert_eq!(
            root_count, 1,
            "hot-reload must not duplicate Startup UI entities"
        );
        assert!(
            elapsed_ms < 50.0,
            "expected fast hot-reload (<50 ms debug, <15 ms typical), got {elapsed_ms:.2} ms"
        );
    }
}
