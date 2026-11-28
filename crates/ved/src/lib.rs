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
use std::process::{Command, Stdio};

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
    let resolved_path = resolve_asset_disk_path(path);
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

/// Resolves an asset-relative path (e.g. `"scripts/cube.kratu"`) against `assets/` if present on disk.
pub(crate) fn resolve_asset_disk_path(path: &str) -> String {
    let direct = std::path::Path::new(path);
    if direct.exists() {
        return direct.display().to_string();
    }
    let under_assets = std::path::Path::new("assets").join(path);
    if under_assets.exists() {
        return under_assets.display().to_string();
    }
    under_assets.display().to_string()
}
