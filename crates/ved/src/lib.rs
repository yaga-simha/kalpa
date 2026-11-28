#![forbid(unsafe_code)]
//! Slim, out-of-the-way Blender-dark-slate runtime overlay and POD ECS inspector for Kalpa + Kratu.
//!
//! # Intent
//! Give Bevy + Kalpa developers live runtime inspection and POD state tuning directly inside the
//! running game window—while staying collapsed by default (`F12`), keeping the 3D game 100%
//! visible at native aspect ratio, and deferring code, art, terminal logs, and deep profiling to
//! dedicated external tools.

mod camera;
mod entity_tab;
mod overlay;
mod systems_world_tabs;
mod theme;

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub use camera::VedEditorCamera;
pub use entity_tab::InspectorEulerCache;
pub use theme::ved_blender_theme;

use bevy::feathers::{FeathersCorePlugin, FeathersPlugins, theme::UiTheme};
use bevy::picking::mesh_picking::MeshPickingPlugin;
use bevy::prelude::*;

/// Active tab inside VEd's collapsible right-hand drawer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VedTab {
    /// Entity picker, 3D selection bounds/triad, and POD component inspector.
    #[default]
    Entity,
    /// Loaded `.kratu` modules and Kalpa dynamic schedule controls (`ScheduleControl`).
    Systems,
    /// Global POD resources, `DynamicStates` switcher, and compact stats footer.
    World,
}

/// 3-state input focus arbiter governing when VEd masks Kalpa's `InputSnapshot`.
#[derive(Resource, Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VedInputFocus {
    /// Gameplay owns all keyboard and mouse input.
    #[default]
    Game,
    /// Pointer is hovering/dragging VEd UI or `Detach Cam` is active.
    VedHoverOrDrag,
    /// User is actively typing inside a VEd text input field.
    VedTextInput,
}

/// Central shared UI state for the VEd overlay.
#[derive(Resource, Debug)]
pub struct VedState {
    /// Whether the VEd top transport pill and right drawer are expanded (`F12` toggles).
    pub open: bool,
    /// Currently active right-drawer tab.
    pub active_tab: VedTab,
    /// Currently selected entity in the 3D scene / entity picker.
    pub selected: Option<Entity>,
    /// When `true`, opt-in free-cam (`C`) is active instead of the game's `CameraParams` camera.
    pub detach_cam: bool,
    /// Plain-text substring filter for the `Entity` tab's picker.
    pub entity_filter: String,
    /// Archetype indices expanded in the `O(archetypes)` batch-folded entity picker.
    pub expanded_groups: HashSet<usize>,
    /// Optional external editor binary override (`zed`, `$EDITOR`, or OS default).
    pub external_editor: Option<String>,
    /// Optional on-disk assets directory used to resolve `.kratu`/`.wesl`/image paths.
    pub assets_root: Option<PathBuf>,
    /// Transient toast notification `(message, remaining_seconds)`.
    pub last_toast: Option<(String, f32)>,
    /// Selectable fallback text shown when OS clipboard pipe is unavailable.
    pub clipboard_fallback: Option<String>,
    /// Entity of any UI widget currently mid-drag (pauses inbound ECS->UI sync for that widget).
    pub active_drag_widget: Option<Entity>,
    /// Monotonic counter incremented when the entity picker needs a rebuild.
    pub(crate) picker_revision: u64,
}

impl Default for VedState {
    fn default() -> Self {
        Self {
            open: false,
            active_tab: VedTab::Entity,
            selected: None,
            detach_cam: false,
            entity_filter: String::new(),
            expanded_groups: HashSet::new(),
            external_editor: None,
            assets_root: None,
            last_toast: None,
            clipboard_fallback: None,
            active_drag_widget: None,
            picker_revision: 0,
        }
    }
}

/// Throttled (`10 Hz`) runtime telemetry snapshot displayed by VEd.
#[derive(Resource, Debug)]
pub struct VedTelemetry {
    /// Smoothed frames per second.
    pub fps: f32,
    /// Smoothed frame duration in milliseconds.
    pub frame_ms: f32,
    /// Total live Bevy entity count.
    pub entity_count: usize,
    /// Total live Bevy archetype count.
    pub archetype_count: usize,
    /// Cached `AbstractMaterial` count from `SurfaceMaterialCache`.
    pub mat_cache_count: usize,
    /// `0.1 s` (`10 Hz`) refresh timer.
    pub timer: Timer,
}

impl Default for VedTelemetry {
    fn default() -> Self {
        Self {
            fps: 0.0,
            frame_ms: 0.0,
            entity_count: 0,
            archetype_count: 0,
            mat_cache_count: 0,
            timer: Timer::from_seconds(0.1, TimerMode::Repeating),
        }
    }
}

/// Top-level Bevy [`Plugin`] installing VEd's slim Blender-dark-slate runtime overlay.
#[derive(Clone, Debug, Default)]
pub struct VedPlugin {
    /// Whether the overlay starts expanded on boot (`false` = zero-chrome gameplay by default).
    pub start_open: bool,
    /// Optional external editor binary (defaults to `zed`, then `$EDITOR`, then OS `open`/`xdg-open`).
    pub external_editor: Option<String>,
    /// Optional on-disk assets directory used when resolving relative script and asset paths.
    pub assets_root: Option<PathBuf>,
}

impl Plugin for VedPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<FeathersCorePlugin>() {
            app.add_plugins(FeathersPlugins);
        }
        if !app.is_plugin_added::<MeshPickingPlugin>() {
            app.add_plugins(MeshPickingPlugin);
        }

        app.insert_resource(UiTheme(theme::ved_blender_theme()))
            .init_resource::<VedInputFocus>()
            .insert_resource(VedState {
                open: self.start_open,
                external_editor: self.external_editor.clone(),
                assets_root: self.assets_root.clone(),
                ..Default::default()
            })
            .init_resource::<VedTelemetry>();

        overlay::register(app);
        entity_tab::register(app);
        systems_world_tabs::register(app);
        camera::register(app);
    }
}

/// Copies `text` to the OS clipboard using standard platform pipes without external crates.
///
/// Returns `true` if the clipboard command exited cleanly, or `false` if unavailable so callers
/// can present [`VedState::clipboard_fallback`].
pub fn copy_to_clipboard(text: &str) -> bool {
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("pbcopy", &[])]
    } else if cfg!(target_os = "windows") {
        &[("cmd", &["/C", "clip"])]
    } else {
        &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    };

    for (cmd, args) in candidates {
        let Ok(mut child) = Command::new(cmd)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        let wrote = if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(text.as_bytes()).is_ok()
        } else {
            false
        };
        if wrote && child.wait().is_ok_and(|s| s.success()) {
            return true;
        }
    }
    false
}

/// Launches an external editor asynchronously on `path` (with optional 1-based `line`/`col`).
pub fn open_in_external_editor(
    editor_override: Option<&str>,
    path: &str,
    line: Option<u32>,
    col: Option<u32>,
) {
    open_in_external_editor_in(editor_override, None, path, line, col);
}

/// Launches an external editor asynchronously on `path`, preferring `assets_root` when resolving
/// relative asset paths.
pub(crate) fn open_in_external_editor_in(
    editor_override: Option<&str>,
    assets_root: Option<&Path>,
    path: &str,
    line: Option<u32>,
    col: Option<u32>,
) {
    let resolved_path = resolve_asset_disk_path_in(assets_root, path);
    let env_editor = std::env::var("EDITOR").ok();
    let editor = editor_override
        .filter(|s| !s.is_empty())
        .or_else(|| env_editor.as_deref().filter(|s| !s.is_empty()))
        .unwrap_or("zed");

    let target_with_loc = match (line, col) {
        (Some(l), Some(c)) => format!("{resolved_path}:{l}:{c}"),
        (Some(l), None) => format!("{resolved_path}:{l}"),
        _ => resolved_path.clone(),
    };

    let launched = if editor.contains("zed") || editor.contains("code") {
        let mut cmd = Command::new(editor);
        if editor.contains("code") {
            cmd.arg("--goto").arg(&target_with_loc);
        } else {
            cmd.arg(&target_with_loc);
        }
        cmd.stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    } else {
        Command::new(editor)
            .arg(&resolved_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    };

    if !launched {
        let fallback_cmd = if cfg!(target_os = "macos") {
            "open"
        } else if cfg!(target_os = "windows") {
            "cmd"
        } else {
            "xdg-open"
        };
        let mut cmd = Command::new(fallback_cmd);
        if cfg!(target_os = "windows") {
            cmd.args(["/C", "start", "", &resolved_path]);
        } else {
            cmd.arg(&resolved_path);
        }
        let _ = cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn();
    }
}

/// Resolves an asset-relative path (e.g. `"scripts/cube.kratu"`) against `assets_root` or common
/// local asset directories if present on disk.
pub(crate) fn resolve_asset_disk_path_in(assets_root: Option<&Path>, path: &str) -> String {
    let direct = Path::new(path);
    if direct.exists() {
        return direct.display().to_string();
    }
    if let Some(root) = assets_root {
        let under_root = root.join(path);
        if under_root.exists() {
            return under_root.display().to_string();
        }
    }
    let under_assets = Path::new("assets").join(path);
    if under_assets.exists() {
        return under_assets.display().to_string();
    }
    let under_sandbox = Path::new("examples/sandbox/assets").join(path);
    if under_sandbox.exists() {
        return under_sandbox.display().to_string();
    }
    assets_root
        .map(|root| root.join(path))
        .unwrap_or(under_assets)
        .display()
        .to_string()
}

#[cfg(test)]
pub(crate) fn new_headless_ved_app(ved: VedPlugin) -> App {
    new_headless_ved_app_inner(ved, None)
}

#[cfg(test)]
pub(crate) fn new_headless_ved_app_with_asset_dir(ved: VedPlugin, asset_dir: &Path) -> App {
    new_headless_ved_app_inner(ved, Some(asset_dir))
}

#[cfg(test)]
fn new_headless_ved_app_inner(ved: VedPlugin, asset_dir: Option<&Path>) -> App {
    use bevy::a11y::AccessibilityPlugin;
    use bevy::asset::AssetPlugin;
    use bevy::gizmos::GizmoPlugin;
    use bevy::input::InputPlugin;
    use bevy::input_focus::{InputDispatchPlugin, InputFocusPlugin};
    use bevy::mesh::MeshPlugin;
    use bevy::picking::DefaultPickingPlugins;
    use bevy::scene::ScenePlugin;
    use bevy::state::app::StatesPlugin;
    use bevy::text::TextPlugin;
    use bevy::time::TimeUpdateStrategy;
    use bevy::ui::UiPlugin;
    use bevy::ui_widgets::UiWidgetsPlugins;
    use bevy::window::WindowPlugin;
    use kalpa_runtime::KalpaPlugin;
    use std::time::Duration;

    let mut app = App::new();
    let asset_plugin = match asset_dir {
        Some(dir) => AssetPlugin {
            file_path: dir.to_string_lossy().into_owned(),
            ..Default::default()
        },
        None => AssetPlugin::default(),
    };
    app.add_plugins((
        MinimalPlugins,
        asset_plugin,
        ScenePlugin,
        TransformPlugin,
        InputPlugin,
        InputFocusPlugin,
        InputDispatchPlugin,
        WindowPlugin {
            primary_window: None,
            exit_condition: bevy::window::ExitCondition::DontExit,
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
    app.add_plugins((KalpaPlugin::default(), ved));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        16,
    )));
    app
}

#[cfg(all(test, feature = "profiling-alloc"))]
#[global_allocator]
static HOTPATH_ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("ved_lib_test_{tag}_{nanos}"));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn ved_state_and_telemetry_defaults() {
        let state = VedState::default();
        assert!(!state.open);
        assert_eq!(state.active_tab, VedTab::Entity);
        assert_eq!(state.selected, None);
        assert!(!state.detach_cam);
        assert!(state.entity_filter.is_empty());
        assert!(state.expanded_groups.is_empty());
        assert_eq!(state.external_editor, None);
        assert_eq!(state.assets_root, None);
        assert_eq!(state.last_toast, None);
        assert_eq!(state.clipboard_fallback, None);
        assert_eq!(state.active_drag_widget, None);
        assert_eq!(state.picker_revision, 0);

        let tel = VedTelemetry::default();
        assert_eq!(tel.fps, 0.0);
        assert_eq!(tel.frame_ms, 0.0);
        assert_eq!(tel.entity_count, 0);
        assert_eq!(tel.archetype_count, 0);
        assert_eq!(tel.mat_cache_count, 0);
        assert_eq!(tel.timer.mode(), TimerMode::Repeating);
        assert!((tel.timer.duration().as_secs_f32() - 0.1).abs() < 1e-6);
    }

    #[test]
    fn ved_plugin_respects_start_open_and_assets_root() {
        let root = PathBuf::from("/tmp/ved_custom_assets");
        let mut app_closed = new_headless_ved_app(VedPlugin::default());
        app_closed.update();
        let closed_state = app_closed.world().resource::<VedState>();
        assert!(!closed_state.open);
        assert_eq!(closed_state.assets_root, None);

        let mut app_open = new_headless_ved_app(VedPlugin {
            start_open: true,
            external_editor: Some("zed".to_owned()),
            assets_root: Some(root.clone()),
        });
        app_open.update();
        let open_state = app_open.world().resource::<VedState>();
        assert!(open_state.open);
        assert_eq!(open_state.external_editor.as_deref(), Some("zed"));
        assert_eq!(open_state.assets_root.as_ref(), Some(&root));
        assert!(app_open.world().contains_resource::<UiTheme>());
        assert!(app_open.world().contains_resource::<VedInputFocus>());
        assert!(app_open.world().contains_resource::<VedTelemetry>());
    }

    #[test]
    fn ved_plugin_is_idempotent_when_feathers_and_mesh_picking_already_added() {
        use bevy::a11y::AccessibilityPlugin;
        use bevy::asset::AssetPlugin;
        use bevy::gizmos::GizmoPlugin;
        use bevy::input::InputPlugin;
        use bevy::input_focus::{InputDispatchPlugin, InputFocusPlugin};
        use bevy::mesh::MeshPlugin;
        use bevy::picking::DefaultPickingPlugins;
        use bevy::scene::ScenePlugin;
        use bevy::state::app::StatesPlugin;
        use bevy::text::TextPlugin;
        use bevy::time::TimeUpdateStrategy;
        use bevy::ui::UiPlugin;
        use bevy::ui_widgets::UiWidgetsPlugins;
        use bevy::window::WindowPlugin;
        use kalpa_runtime::KalpaPlugin;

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
                exit_condition: bevy::window::ExitCondition::DontExit,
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
            FeathersPlugins,
            MeshPickingPlugin,
            KalpaPlugin::default(),
            VedPlugin::default(),
        ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            16,
        )));
        app.update();

        assert!(app.world().contains_resource::<VedState>());
        assert!(app.world().contains_resource::<VedTelemetry>());
    }

    #[test]
    fn resolve_asset_disk_path_in_handles_direct_assets_root_and_fallbacks() {
        let temp = unique_temp_dir("resolve");
        let direct_file = temp.join("direct.kratu");
        std::fs::write(&direct_file, "// direct").expect("write direct");

        let root_dir = temp.join("custom_assets");
        let nested_rel = "scripts/sample.kratu";
        let nested_abs = root_dir.join(nested_rel);
        std::fs::create_dir_all(nested_abs.parent().expect("parent")).expect("mkdir");
        std::fs::write(&nested_abs, "// nested").expect("write nested");

        // 1. Direct existing path wins regardless of assets_root.
        assert_eq!(
            resolve_asset_disk_path_in(Some(&root_dir), &direct_file.display().to_string()),
            direct_file.display().to_string()
        );

        // 2. Existing relative path under assets_root resolves to root/path.
        assert_eq!(
            resolve_asset_disk_path_in(Some(&root_dir), nested_rel),
            nested_abs.display().to_string()
        );

        // 3. Missing relative path with assets_root falls back to root/missing.
        assert_eq!(
            resolve_asset_disk_path_in(Some(&root_dir), "scripts/nonexistent_ved_test.kratu"),
            root_dir
                .join("scripts/nonexistent_ved_test.kratu")
                .display()
                .to_string()
        );

        // 4. Missing relative path without assets_root falls back to assets/missing.
        assert_eq!(
            resolve_asset_disk_path_in(None, "scripts/nonexistent_ved_test.kratu"),
            Path::new("assets")
                .join("scripts/nonexistent_ved_test.kratu")
                .display()
                .to_string()
        );

        let _ = std::fs::remove_dir_all(&temp);
    }

    #[cfg(feature = "profiling")]
    #[test]
    fn hotpath_profile_ved_frames_and_filter() {
        use bevy::time::TimeUpdateStrategy;
        use kalpa_abi::InlineStr;
        use kalpa_runtime::{EntityName, SurfaceParams};
        use std::time::Duration;

        let _guard = hotpath::HotpathGuardBuilder::new("ved_profile")
            .functions_limit(30)
            .build();

        // 1. Collapsed idle (1000 entities, 60 frames)
        let mut collapsed = new_headless_ved_app(VedPlugin::default());
        for i in 0..1000 {
            let mut e = collapsed.world_mut().spawn((
                Transform::from_xyz(i as f32 * 0.1, 1.0, 0.0),
                GlobalTransform::default(),
                SurfaceParams::default(),
            ));
            if i == 0 {
                e.insert(EntityName(InlineStr::<64>::from_str_trunc("BenchFocus")));
            }
        }
        for _ in 0..60 {
            collapsed.update();
        }

        // 2. Expanded 10 Hz refresh + 10 filter keystrokes
        let mut expanded = new_headless_ved_app(VedPlugin {
            start_open: true,
            ..Default::default()
        });
        expanded.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
            110,
        )));
        let mut selected = None;
        for i in 0..1000 {
            let mut e = expanded.world_mut().spawn((
                Transform::from_xyz(i as f32 * 0.1, 1.0, 0.0),
                GlobalTransform::default(),
                SurfaceParams::default(),
            ));
            if i == 0 {
                e.insert(EntityName(InlineStr::<64>::from_str_trunc("BenchFocus")));
                selected = Some(e.id());
            }
        }
        expanded.world_mut().resource_mut::<VedState>().selected = selected;
        for _ in 0..20 {
            expanded.update();
        }
        for step in 0..10 {
            expanded
                .world_mut()
                .resource_mut::<VedState>()
                .entity_filter = if step % 2 == 0 {
                "Bench".to_owned()
            } else {
                String::new()
            };
            expanded.update();
        }
    }
}
