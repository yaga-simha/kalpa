#![forbid(unsafe_code)]
//! Kalpa Arcade Studio Host (`kalpa-arcade`) — 8 live-scripted `.kratu` games + Live Lab HUD.
//!
//! # Intent
//! Showcase Kalpa + Kratu as a zero-restart live game arcade and hot-reload laboratory:
//! switch cleanly between 8 distinct 2D and 3D `.kratu` cartridges (`F1`–`F8`), inspect and
//! mutate live constants and `resource` schemas (`F10` Hot-Patch + POD Migration), cycle live
//! GPU textures and `.wesl` shaders on disk (`F11` Disk Assets), demonstrate non-crashing
//! Last-Known-Good (LKG) error rollback, and drive simulation transport (`F9`, `.`, `O`, `R`)
//! from a collapsible native `bevy_feathers` Studio HUD (`Tab`).
//!
//! # Constraints
//! - Strictly `#![forbid(unsafe_code)]`.
//! - Zero `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, or `unreachable!()`.
//! - Compiles cleanly both with and without `--features kratu-jit`.

#[cfg(feature = "kratu-jit")]
use std::collections::VecDeque;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use bevy::asset::AssetPlugin;
use bevy::camera::ClearColorConfig;
use bevy::feathers::{
    controls::{ButtonVariant, FeathersButton},
    display::{caption, label, label_small},
    rounded_corners::RoundedCorners,
    theme::ThemeBackgroundColor,
    tokens,
};
use bevy::input_focus::InputFocus;
use bevy::log::{BoxedLayer, LogPlugin};
use bevy::prelude::*;
use bevy::ui_widgets::Activate;
use kalpa::KalpaDefaultPlugins;
use kalpa::abi::{LOG_LEVEL_ERROR, LOG_LEVEL_WARN};
use kalpa::runtime::{
    CameraParams, EntityName, KalpaDespawnOnExit, KalpaLogLayer, LightParams, LogRingBuffer,
    MeshSource, SimTransport, SurfaceParams,
};
#[cfg(feature = "kratu-jit")]
use kalpa::runtime::{KalpaModuleAsset, KalpaWorldExt, KratuAssetRegistry};
use ved::{VedEditorCamera, VedInputFocus, VedPlugin, VedState};

/// Default cartridge on startup (`F8`: Flagship 3D Aether Coliseum).
const DEFAULT_CARTRIDGE_INDEX: usize = 7;

/// Maximum log tail lines shown in the bottom status bar.
const STATUS_LOG_TAIL_LINES: usize = 3;

/// Maximum characters displayed per log line in the compact HUD bar.
const MAX_LOG_LINE_CHARS: usize = 132;

/// Relative asset path for the live-replaced Coliseum texture (`F11`).
const LIVE_TEX_REL: &str = "textures/clm_aether.png";

/// Relative asset path for the live-replaced shader (`F11`).
const LIVE_FX_SHADER_REL: &str = "shaders/live_fx.wesl";

/// Relative asset path for the `F11` Preset 0 texture skin.
const SKIN_AETHER_REL: &str = "textures/skins/clm_aether_orig.png";

/// Relative asset path for the `F11` Preset 1 texture skin.
const SKIN_SOLAR_REL: &str = "textures/skins/clm_solar_skin.png";

/// Relative asset path for the `F11` Preset 2 texture skin.
const SKIN_VOID_REL: &str = "textures/skins/clm_void_skin.png";

/// Broken Kratu snippet appended during the LKG error rollback demonstration.
const LKG_BROKEN_SNIPPET: &str = "\nsys __lkg_broken { let x = ; }\n";

/// Coliseum `resource ClmConfig` closing anchor for live POD field migration (`F10`).
const CLM_CFG_ANCHOR_CLOSE: &str = "} // @hotpatch-anchor-cfg";

/// Coliseum `resource ClmConfig` injected POD field (`F10`).
const CLM_CFG_INJECTED_FIELD: &str = "    overdrive_mult: f32 = 2.2,\n";

/// Preset 0 `.wesl` shader source: Electric Aether Weave (Cyan).
const LIVE_FX_PRESET_AETHER: &str = r#"import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let freq = select(kalpa_params[0].y, 6.0, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.5, kalpa_params[0].z <= 0.0);
    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(0.20, 0.85, 1.0, 1.0), dot(raw_tint, raw_tint) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 2.4);

    let p = in.world_position.xyz * freq;
    let diag_a = abs(fract(p.x + p.y - time * 0.45) - 0.5);
    let diag_b = abs(fract(p.z - p.y + time * 0.35) - 0.5);
    let weave = 1.0 - smoothstep(0.05, 0.16, min(diag_a, diag_b));

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let glow = (0.35 + 0.9 * weave + 1.4 * fresnel) * intensity;
    let rgb = tint.rgb * tex_mod.rgb * glow + vec3<f32>(0.10, 0.55, 0.95) * weave * 0.55;
    return vec4<f32>(rgb, clamp(tint.a * tex_mod.a, 0.0, 1.0));
}
"#;

/// Preset 1 `.wesl` shader source: Molten Solar Forge (Orange/Gold).
const LIVE_FX_PRESET_SOLAR: &str = r#"import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let freq = select(kalpa_params[0].y, 4.5, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.7, kalpa_params[0].z <= 0.0);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 2.0);

    let wp = in.world_position.xyz * (freq * 0.65);
    let warp = sin(wp.x + time * 1.9) * cos(wp.z - time * 1.4) + 0.5 * sin(wp.y * 1.8 + time * 2.5);
    let plasma = clamp(0.5 + 0.5 * warp, 0.0, 1.0);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let ember = vec3<f32>(1.0, 0.28, 0.04);
    let flare = vec3<f32>(1.0, 0.88, 0.22);
    let core = mix(ember, flare, plasma) * tex_mod.rgb;
    let rgb = core * (0.65 + 1.35 * fresnel) * intensity;
    return vec4<f32>(rgb, tex_mod.a);
}
"#;

/// Preset 2 `.wesl` shader source: Void Matrix Grid Pulse (Amethyst/Emerald).
const LIVE_FX_PRESET_VOID: &str = r#"import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let freq = select(kalpa_params[0].y, 5.0, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.6, kalpa_params[0].z <= 0.0);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 2.2);

    let cell = abs(fract(in.world_position.xz * (freq * 0.5) + vec2<f32>(0.0, time * 0.25)) - 0.5);
    let grid = 1.0 - smoothstep(0.03, 0.09, min(cell.x, cell.y));
    let pulse = 0.5 + 0.5 * sin(in.world_position.y * 6.0 - time * 5.0);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let amethyst = vec3<f32>(0.68, 0.22, 1.0);
    let emerald = vec3<f32>(0.12, 0.96, 0.72);
    let band = mix(amethyst, emerald, grid * (0.4 + 0.6 * pulse));
    let rgb = band * tex_mod.rgb * (0.45 + 1.25 * grid + 1.3 * fresnel) * intensity;
    return vec4<f32>(rgb, tex_mod.a);
}
"#;

/// Static metadata and hot-patch anchor definition for a single `.kratu` game cartridge.
struct CartridgeSpec {
    hotkey_label: &'static str,
    title: &'static str,
    module_name: &'static str,
    script_path: &'static str,
    controls_hint: &'static str,
    hotpatch_label: &'static str,
    hotpatch_from: &'static str,
    hotpatch_to: &'static str,
    has_cfg_migration: bool,
}

/// All 8 playable Kratu arcade cartridges (`F1`–`F8`).
const CARTRIDGES: [CartridgeSpec; 8] = [
    CartridgeSpec {
        hotkey_label: "F1",
        title: "2D Neon Breaker",
        module_name: "games::neon_breaker",
        script_path: "scripts/games/neon_breaker.kratu",
        controls_hint: "A/D/Arrows: Paddle | Space/Enter: Launch/Restart | T: Skin",
        hotpatch_label: "Ball Speed 10.5 -> 17.5",
        hotpatch_from: "const BRK_BALL_SPEED: f32 = 10.5; // @hotpatch-anchor",
        hotpatch_to: "const BRK_BALL_SPEED: f32 = 17.5; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F2",
        title: "2D Cyber Snake",
        module_name: "games::cyber_snake",
        script_path: "scripts/games/cyber_snake.kratu",
        controls_hint: "WASD/Arrows: Steer | Enter: Restart | T: Skin",
        hotpatch_label: "Wrap Walls false -> true",
        hotpatch_from: "const SNK_WRAP_WALLS: bool = false; // @hotpatch-anchor",
        hotpatch_to: "const SNK_WRAP_WALLS: bool = true; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F3",
        title: "2D Astro Vector",
        module_name: "games::astro_vector",
        script_path: "scripts/games/astro_vector.kratu",
        controls_hint: "A/D: Rotate | W: Thrust | Space/J: Fire | Shift/K: Shield | T: Skin",
        hotpatch_label: "Triple Shot false -> true",
        hotpatch_from: "const AST_TRIPLE_SHOT: bool = false; // @hotpatch-anchor",
        hotpatch_to: "const AST_TRIPLE_SHOT: bool = true; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F4",
        title: "2D Dungeon Tactics",
        module_name: "games::dungeon_tactics",
        script_path: "scripts/games/dungeon_tactics.kratu",
        controls_hint: "WASD/Arrows: Move/Melee | J/Space: Firebolt | Enter: Stairs | T: Tileset",
        hotpatch_label: "Bolt Damage 15 -> 45",
        hotpatch_from: "const DNG_BOLT_DAMAGE: i32 = 15; // @hotpatch-anchor",
        hotpatch_to: "const DNG_BOLT_DAMAGE: i32 = 45; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F5",
        title: "3D Sky Hopper",
        module_name: "games::sky_hopper",
        script_path: "scripts/games/sky_hopper.kratu",
        controls_hint: "A/D/Arrows: Lane | W/Up/Space: Jump | Enter: Retry | T: Hull Skin",
        hotpatch_label: "Gravity 26.0 -> 13.0",
        hotpatch_from: "const HOP_GRAVITY: f32 = 26.0; // @hotpatch-anchor",
        hotpatch_to: "const HOP_GRAVITY: f32 = 13.0; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F6",
        title: "3D Orbital TD",
        module_name: "games::orbital_td",
        script_path: "scripts/games/orbital_td.kratu",
        controls_hint: "WASD/Arrows: Cursor | 1/Enter: Spire | 2: Mortar | U: Upgrade | Space: Wave | T: Skin",
        hotpatch_label: "Fire Mult 1.0 -> 2.5",
        hotpatch_from: "const TWD_FIRE_MULT: f32 = 1.0; // @hotpatch-anchor",
        hotpatch_to: "const TWD_FIRE_MULT: f32 = 2.5; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F7",
        title: "3D Marble Labyrinth",
        module_name: "games::marble_labyrinth",
        script_path: "scripts/games/marble_labyrinth.kratu",
        controls_hint: "WASD/Arrows: Tilt | Space: Hop | Enter: Restart | T: Skin/Shader",
        hotpatch_label: "Bounce 0.45 -> 1.15",
        hotpatch_from: "const MRB_BOUNCE: f32 = 0.45; // @hotpatch-anchor",
        hotpatch_to: "const MRB_BOUNCE: f32 = 1.15; // @hotpatch-anchor",
        has_cfg_migration: false,
    },
    CartridgeSpec {
        hotkey_label: "F8",
        title: "3D Aether Coliseum",
        module_name: "games::coliseum",
        script_path: "scripts/games/coliseum.kratu",
        controls_hint: "WASD: Move | Arrows/J: Fire | Space/Shift: Dash | 1:Nova 2:Homing 3:Siphon | T: Theme",
        hotpatch_label: "Overdrive 2.2 + ClmConfig POD Migration",
        hotpatch_from: "const CLM_OVERDRIVE: f32 = 1.0; // @hotpatch-anchor",
        hotpatch_to: "const CLM_OVERDRIVE: f32 = 2.2; // @hotpatch-anchor",
        has_cfg_migration: true,
    },
];

/// Disk preset metadata for `F11` live texture + `.wesl` replacement.
struct DiskPreset {
    name: &'static str,
    skin_rel: &'static str,
    shader_src: &'static str,
}

const DISK_PRESETS: [DiskPreset; 3] = [
    DiskPreset {
        name: "Aether Cyan",
        skin_rel: SKIN_AETHER_REL,
        shader_src: LIVE_FX_PRESET_AETHER,
    },
    DiskPreset {
        name: "Solar Forge",
        skin_rel: SKIN_SOLAR_REL,
        shader_src: LIVE_FX_PRESET_SOLAR,
    },
    DiskPreset {
        name: "Void Matrix",
        skin_rel: SKIN_VOID_REL,
        shader_src: LIVE_FX_PRESET_VOID,
    },
];

/// Marker component protecting host-owned entities (UI overlay camera and Feathers HUD) from
/// cartridge-switch despawning.
#[derive(Component, Copy, Clone, Default)]
struct ArcadeHostEntity;

/// Marker on the root container of the collapsible Studio HUD (`Tab` toggles visibility).
#[derive(Component, Copy, Clone, Default)]
struct ArcadeHudRoot;

/// Identifies a cartridge selector button in the left drawer.
#[derive(Component, Copy, Clone, Default)]
struct CartridgeButton(usize);

/// Role of a dynamically updated HUD status text entity.
#[derive(Component, Copy, Clone, Default, PartialEq, Eq)]
enum StatusTextRole {
    #[default]
    Lab,
    Header,
    Log,
}

/// Resource holding the cloned [`KalpaLogLayer`] drain handle registered on Bevy's `LogPlugin`.
#[derive(Resource, Clone)]
struct ArcadeLogDrain(KalpaLogLayer);

/// Resource tracking the resolved on-disk assets directory (`examples/sandbox/assets`).
#[derive(Resource, Clone)]
struct ArcadePaths {
    assets_dir: Option<PathBuf>,
}

/// Resource tracking the currently active cartridge index and strong `KalpaModuleAsset` handle.
#[derive(Resource)]
struct ActiveCartridge {
    index: usize,
    #[cfg(feature = "kratu-jit")]
    handle: Option<Handle<KalpaModuleAsset>>,
}

/// Resource tracking whether the Studio HUD is currently visible (`Tab` toggle) and auto-hide state
/// while VEd (`F12`) is expanded.
#[derive(Resource)]
struct HudVisibility {
    visible: bool,
    was_open_before_ved: bool,
    ved_was_open: bool,
}

impl Default for HudVisibility {
    fn default() -> Self {
        Self {
            visible: true,
            was_open_before_ved: false,
            ved_was_open: false,
        }
    }
}

/// Snapshot guard restoring any disk mutations (`.kratu` hot-patches, LKG tests, `F11` assets)
/// automatically on cartridge switch, manual restore, or application exit (`Drop`).
#[derive(Resource, Default)]
struct DiskMutationGuard {
    originals: HashMap<PathBuf, Vec<u8>>,
    active_hotpatch: Option<usize>,
    lkg_broken_path: Option<PathBuf>,
    disk_preset_idx: usize,
    disk_assets_modified: bool,
}

impl DiskMutationGuard {
    /// Captures original file bytes on disk if `path` has not been snapshotted yet.
    fn snapshot_if_needed(&mut self, path: &Path) -> Result<(), String> {
        if self.originals.contains_key(path) {
            return Ok(());
        }
        let bytes = fs::read(path)
            .map_err(|err| format!("failed to snapshot {}: {err}", path.display()))?;
        self.originals.insert(path.to_path_buf(), bytes);
        Ok(())
    }

    /// Restores only snapshotted `.kratu` script files (used before switching cartridges).
    fn restore_kratu_files(&mut self) -> usize {
        let kratu_paths: Vec<PathBuf> = self
            .originals
            .keys()
            .filter(|p| p.extension().is_some_and(|ext| ext == "kratu"))
            .cloned()
            .collect();
        let mut restored = 0usize;
        for path in kratu_paths {
            if let Some(bytes) = self.originals.remove(&path)
                && fs::write(&path, &bytes).is_ok()
            {
                restored += 1;
            }
        }
        self.active_hotpatch = None;
        self.lkg_broken_path = None;
        restored
    }

    /// Restores every snapshotted file on disk back to its exact pre-mutation bytes.
    fn restore_all(&mut self) -> usize {
        let mut restored = 0usize;
        for (path, bytes) in self.originals.drain() {
            if fs::write(&path, &bytes).is_ok() {
                restored += 1;
            }
        }
        self.active_hotpatch = None;
        self.lkg_broken_path = None;
        self.disk_preset_idx = 0;
        self.disk_assets_modified = false;
        restored
    }
}

impl Drop for DiskMutationGuard {
    fn drop(&mut self) {
        for (path, bytes) in self.originals.drain() {
            let _ = fs::write(&path, &bytes);
        }
    }
}

/// Attaches [`KalpaLogLayer`] to Bevy's `LogPlugin` subscriber so host + guest logs stream into
/// [`LogRingBuffer`].
fn attach_kalpa_log_layer(app: &mut App) -> Option<BoxedLayer> {
    let layer = KalpaLogLayer::default();
    app.insert_resource(ArcadeLogDrain(layer.clone()));
    Some(Box::new(layer))
}

/// Resolves `examples/sandbox/assets` safely via `CARGO_MANIFEST_DIR` or `current_dir` fallbacks.
fn resolve_assets_dir() -> Option<PathBuf> {
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        let candidate = Path::new(manifest).join("assets");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    if let Ok(manifest_env) = env::var("CARGO_MANIFEST_DIR") {
        let candidate = Path::new(&manifest_env).join("assets");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let sandbox_assets = cwd.join("examples/sandbox/assets");
        if sandbox_assets.is_dir() {
            return Some(sandbox_assets);
        }
        let direct_assets = cwd.join("assets");
        if direct_assets.is_dir() {
            return Some(direct_assets);
        }
    }
    None
}

/// Parses an optional `--cartridge <0..7>` CLI argument, falling back to [`DEFAULT_CARTRIDGE_INDEX`].
fn parse_initial_cartridge_index() -> usize {
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if let Some(val) = arg.strip_prefix("--cartridge=")
            && let Ok(idx) = val.parse::<usize>()
        {
            return idx.min(CARTRIDGES.len() - 1);
        }
        if arg == "--cartridge"
            && let Some(val) = args.next()
            && let Ok(idx) = val.parse::<usize>()
        {
            return idx.min(CARTRIDGES.len() - 1);
        }
    }
    DEFAULT_CARTRIDGE_INDEX
}

/// Entry point configuring `AssetPlugin`, `WindowPlugin`, `KalpaLogLayer`, `KalpaPlugin`,
/// `VedPlugin`, and the Arcade Studio host systems.
fn main() {
    let initial_cartridge = parse_initial_cartridge_index();
    let assets_dir = resolve_assets_dir();
    let asset_plugin = match &assets_dir {
        Some(dir) => AssetPlugin {
            file_path: dir.to_string_lossy().into_owned(),
            #[cfg(target_arch = "wasm32")]
            meta_check: bevy::asset::AssetMetaCheck::Never,
            ..default()
        },
        None => AssetPlugin {
            #[cfg(target_arch = "wasm32")]
            meta_check: bevy::asset::AssetMetaCheck::Never,
            ..default()
        },
    };

    let mut app = App::new();
    app.add_plugins((
        KalpaDefaultPlugins
            .set(LogPlugin {
                filter: format!("{}cranelift_jit=warn", bevy::log::DEFAULT_FILTER),
                custom_layer: attach_kalpa_log_layer,
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Kalpa Arcade — Live Kratu Studio".to_owned(),
                    resolution: bevy::window::WindowResolution::new(1440, 860),
                    #[cfg(target_arch = "wasm32")]
                    fit_canvas_to_parent: true,
                    ..default()
                }),
                ..default()
            })
            .set(asset_plugin),
        VedPlugin {
            assets_root: assets_dir.clone(),
            ..Default::default()
        },
    ))
    .insert_resource(ArcadePaths { assets_dir })
    .insert_resource(ActiveCartridge {
        index: initial_cartridge,
        #[cfg(feature = "kratu-jit")]
        handle: None,
    })
    .init_resource::<HudVisibility>()
    .init_resource::<DiskMutationGuard>()
    .add_systems(
        Startup,
        (setup_host_camera, setup_arcade_hud, load_default_cartridge),
    )
    .add_systems(
        Update,
        (
            drain_kalpa_logs,
            handle_arcade_hotkeys,
            sync_hud_visibility.after(handle_arcade_hotkeys),
            sync_cartridge_button_variants,
            refresh_hud_status_text,
        ),
    )
    .run();
}

// ============================================================================
// 1. Persistent Overlay Camera & Startup Cartridge Load
// ============================================================================

/// Spawns the persistent UI overlay camera (`order: 100`, `ClearColorConfig::None`,
/// `IsDefaultUiCamera`) marked [`ArcadeHostEntity`] so Feathers UI stays visible across all
/// cartridge switches.
fn setup_host_camera(mut commands: Commands) {
    commands.spawn((
        ArcadeHostEntity,
        Camera2d,
        Camera {
            order: 100,
            clear_color: ClearColorConfig::None,
            ..default()
        },
        IsDefaultUiCamera,
    ));
}

/// Loads the initial default cartridge (or CLI `--cartridge <0..7>`) on startup.
fn load_default_cartridge(
    #[cfg(feature = "kratu-jit")] asset_server: Res<AssetServer>,
    #[cfg(feature = "kratu-jit")] mut active: ResMut<ActiveCartridge>,
    mut ring: ResMut<LogRingBuffer>,
) {
    let idx = active.index.min(CARTRIDGES.len() - 1);
    let spec = &CARTRIDGES[idx];
    #[cfg(feature = "kratu-jit")]
    {
        active.index = idx;
        active.handle = Some(asset_server.load::<KalpaModuleAsset>(spec.script_path));
        bevy::log::info!(
            target: "kalpa::arcade",
            cartridge = spec.module_name,
            path = spec.script_path,
            "Loaded default arcade cartridge"
        );
    }
    #[cfg(not(feature = "kratu-jit"))]
    {
        let msg = format!(
            "Built without `kratu-jit` (selected {} `{}`). Run with `--features kratu-jit` to play live cartridges.",
            spec.hotkey_label, spec.title
        );
        bevy::log::warn!(target: "kalpa::arcade", "{msg}");
        ring.push(kalpa::runtime::LogEntry {
            level: LOG_LEVEL_WARN,
            target: "kalpa::arcade".to_owned(),
            message: msg,
        });
    }
    let _ = &mut ring;
}

// ============================================================================
// 2. Native `bevy_feathers` Studio HUD (`Tab` Collapsible)
// ============================================================================

/// Spawns the collapsible Studio HUD with Left Cartridge Drawer, Right Live Lab Drawer, and
/// Bottom compact status & log bar.
fn setup_arcade_hud(mut commands: Commands) {
    commands.queue_spawn_scene(bsn! {
        Node {
            position_type: PositionType::Absolute,
            left: px(0),
            right: px(0),
            top: px(0),
            bottom: px(0),
        }
        Pickable::IGNORE
        ArcadeHostEntity
        ArcadeHudRoot
        Children [
            // Left Drawer: 8 Game Cartridges (F1 - F8)
            Node {
                position_type: PositionType::Absolute,
                left: px(12),
                top: px(12),
                width: px(214),
                padding: UiRect::all(px(10)),
                flex_direction: FlexDirection::Column,
                row_gap: px(6),
                border_radius: BorderRadius::all(px(6)),
            }
            ThemeBackgroundColor(tokens::WINDOW_BG)
            ArcadeHostEntity
            Children [
                @label("KALPA ARCADE [Tab|F12:VEd]")
                --
                @label_small("Select Cartridge (F1-F8):")
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F1  Neon Breaker (2D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(0)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F2  Cyber Snake (2D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(1)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F3  Astro Vector (2D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(2)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F4  Dungeon Tactics (2D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(3)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F5  Sky Hopper (3D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(4)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F6  Orbital TD (3D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(5)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F7  Marble Lab (3D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(6)
                on(on_select_cartridge_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Primary,
                    @caption: bsn! { @caption("F8  Aether Coliseum (3D)") },
                    @corners: RoundedCorners::All,
                }
                CartridgeButton(7)
                on(on_select_cartridge_btn)
            ]
            --
            // Right Drawer: Live Lab Controls
            Node {
                position_type: PositionType::Absolute,
                right: px(12),
                top: px(12),
                width: px(218),
                padding: UiRect::all(px(10)),
                flex_direction: FlexDirection::Column,
                row_gap: px(6),
                border_radius: BorderRadius::all(px(6)),
            }
            ThemeBackgroundColor(tokens::WINDOW_BG)
            ArcadeHostEntity
            Children [
                @label("LIVE LAB")
                --
                @label_small("Sim: Running | Patch: OFF")
                StatusTextRole::Lab
                --
                @FeathersButton {
                    @variant: ButtonVariant::Primary,
                    @caption: bsn! { @caption("Play / Pause (F9)") },
                    @corners: RoundedCorners::All,
                }
                on(on_play_pause_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Step +1 (.)") },
                    @corners: RoundedCorners::All,
                }
                on(on_step_once_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Run Once (O)") },
                    @corners: RoundedCorners::All,
                }
                on(on_run_once_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Reset (R)") },
                    @corners: RoundedCorners::All,
                }
                on(on_reset_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Hot-Patch (F10)") },
                    @corners: RoundedCorners::All,
                }
                on(on_hotpatch_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Disk Assets (F11)") },
                    @corners: RoundedCorners::All,
                }
                on(on_disk_assets_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Test LKG Error") },
                    @corners: RoundedCorners::All,
                }
                on(on_lkg_error_btn)
                --
                @FeathersButton {
                    @caption: bsn! { @caption("Restore Files") },
                    @corners: RoundedCorners::All,
                }
                on(on_restore_files_btn)
            ]
            --
            // Bottom Compact Status & Log Bar
            Node {
                position_type: PositionType::Absolute,
                left: px(12),
                right: px(12),
                bottom: px(12),
                padding: UiRect::all(px(10)),
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                border_radius: BorderRadius::all(px(6)),
            }
            ThemeBackgroundColor(tokens::WINDOW_BG)
            ArcadeHostEntity
            Children [
                @label("F8: 3D Aether Coliseum | Mods: 0")
                StatusTextRole::Header
                --
                @label_small("Logs ready...")
                StatusTextRole::Log
            ]
        ]
    });
}

/// Clears Bevy UI keyboard focus after button clicks so `Space`/`Enter` stay routed to games.
fn clear_ui_focus(focus: Option<ResMut<InputFocus>>) {
    if let Some(mut f) = focus {
        f.clear();
    }
}

/// Button observer for Left Drawer cartridge selectors (`F1`–`F8`).
fn on_select_cartridge_btn(
    ev: On<Activate>,
    buttons: Query<&CartridgeButton>,
    mut commands: Commands,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    if let Ok(btn) = buttons.get(ev.entity) {
        let index = btn.0;
        commands.queue(move |world: &mut World| switch_cartridge(world, index));
    }
}

/// Button observer: toggles [`SimTransport::paused`] (`F9`).
fn on_play_pause_btn(
    _ev: On<Activate>,
    mut transport: ResMut<SimTransport>,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    toggle_pause(&mut transport);
}

/// Button observer: pauses and steps `+1` fixed tick (`.`).
fn on_step_once_btn(
    _ev: On<Activate>,
    mut transport: ResMut<SimTransport>,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    trigger_step(&mut transport);
}

/// Button observer: re-triggers all loaded Kratu `once` verification systems (`O`).
fn on_run_once_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    trigger_once_command(&mut commands);
}

/// Button observer: resets the active cartridge cleanly (`R`).
fn on_reset_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    commands.queue(reset_active_cartridge);
}

/// Button observer: toggles the active cartridge's disk hot-patch (`F10`).
fn on_hotpatch_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    commands.queue(toggle_active_hotpatch);
}

/// Button observer: cycles disk texture & `.wesl` shader presets (`F11`).
fn on_disk_assets_btn(
    _ev: On<Activate>,
    mut commands: Commands,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    commands.queue(cycle_disk_assets);
}

/// Button observer: appends broken syntax to test LKG error rollback.
fn on_lkg_error_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    commands.queue(trigger_lkg_error_demo);
}

/// Button observer: restores all snapshotted disk files to their exact originals.
fn on_restore_files_btn(
    _ev: On<Activate>,
    mut commands: Commands,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    commands.queue(restore_all_disk_files);
}

// ============================================================================
// 3. Keyboard Shortcuts & HUD Sync Systems
// ============================================================================

/// Handles `F1`–`F8` cartridge switching, `Tab` HUD collapse, `F9`/`.`/`O`/`R` transport,
/// `F10` hot-patch toggle, and `F11` live disk asset cycling.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn handle_arcade_hotkeys(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    ved_focus: Res<VedInputFocus>,
    mut ved_state: ResMut<VedState>,
    mut transport: ResMut<SimTransport>,
    mut hud_vis: ResMut<HudVisibility>,
    mut focus: Option<ResMut<InputFocus>>,
) {
    if *ved_focus == VedInputFocus::VedTextInput {
        return;
    }

    if keys.just_pressed(KeyCode::Tab) {
        hud_vis.visible = !hud_vis.visible;
        if hud_vis.visible && ved_state.open {
            ved_state.open = false;
            hud_vis.was_open_before_ved = false;
            hud_vis.ved_was_open = false;
        }
        if let Some(ref mut f) = focus {
            f.clear();
        }
    }

    let cartridge_keys = [
        KeyCode::F1,
        KeyCode::F2,
        KeyCode::F3,
        KeyCode::F4,
        KeyCode::F5,
        KeyCode::F6,
        KeyCode::F7,
        KeyCode::F8,
    ];
    for (idx, code) in cartridge_keys.iter().enumerate() {
        if keys.just_pressed(*code) {
            commands.queue(move |world: &mut World| switch_cartridge(world, idx));
        }
    }

    if keys.just_pressed(KeyCode::F9) {
        toggle_pause(&mut transport);
    }
    if !ved_state.open {
        if keys.just_pressed(KeyCode::Period) {
            trigger_step(&mut transport);
        }
        if keys.just_pressed(KeyCode::KeyO) {
            trigger_once_command(&mut commands);
        }
        if keys.just_pressed(KeyCode::KeyR) {
            commands.queue(reset_active_cartridge);
        }
    }
    if keys.just_pressed(KeyCode::F10) {
        commands.queue(toggle_active_hotpatch);
    }
    if keys.just_pressed(KeyCode::F11) {
        commands.queue(cycle_disk_assets);
    }
}

/// Auto-hides the Arcade Studio HUD whenever VEd (`F12`) opens, restores it when VEd closes
/// (if it was previously open), and syncs [`HudVisibility`] into the root HUD node's `Node::display`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn sync_hud_visibility(
    ved_state: Res<VedState>,
    mut hud_vis: ResMut<HudVisibility>,
    mut query: Query<&mut Node, With<ArcadeHudRoot>>,
) {
    if ved_state.open && !hud_vis.ved_was_open {
        hud_vis.was_open_before_ved = hud_vis.visible;
        hud_vis.visible = false;
        hud_vis.ved_was_open = true;
    } else if !ved_state.open && hud_vis.ved_was_open {
        if hud_vis.was_open_before_ved {
            hud_vis.visible = true;
        }
        hud_vis.was_open_before_ved = false;
        hud_vis.ved_was_open = false;
    }

    if !hud_vis.is_changed() {
        return;
    }
    let target = if hud_vis.visible {
        Display::Flex
    } else {
        Display::None
    };
    for mut node in &mut query {
        if node.display != target {
            node.display = target;
        }
    }
}

/// Highlights the currently active cartridge button using [`ButtonVariant::Primary`].
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn sync_cartridge_button_variants(
    active: Res<ActiveCartridge>,
    mut query: Query<(&CartridgeButton, &mut ButtonVariant)>,
) {
    if !active.is_changed() {
        return;
    }
    for (btn, mut variant) in &mut query {
        *variant = ButtonVariant::selected(btn.0 == active.index);
    }
}

/// Drains captured `tracing` events from [`KalpaLogLayer`] into [`LogRingBuffer`],
/// avoiding spurious `ResMut<LogRingBuffer>` change-detection triggers on quiet frames.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn drain_kalpa_logs(drain: Option<Res<ArcadeLogDrain>>, mut ring: ResMut<LogRingBuffer>) {
    if let Some(drain) = drain
        && !drain.0.shared_buffer().lock().is_empty()
    {
        drain.0.drain_into(&mut ring);
    }
}

#[derive(Default)]
struct HudStatusScratch {
    initialized: bool,
    lab: String,
    header: String,
    log: String,
}

/// Updates Live Lab status and bottom status/log bar text each frame when changed.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn refresh_hud_status_text(
    active: Res<ActiveCartridge>,
    transport: Res<SimTransport>,
    guard: Res<DiskMutationGuard>,
    ring: Res<LogRingBuffer>,
    #[cfg(feature = "kratu-jit")] registry: Option<Res<KratuAssetRegistry>>,
    added_texts: Query<(), Added<StatusTextRole>>,
    mut q_texts: Query<(&mut Text, &StatusTextRole)>,
    mut scratch: Local<HudStatusScratch>,
) {
    use std::fmt::Write as _;

    #[cfg(feature = "kratu-jit")]
    let registry_changed = registry.as_ref().is_some_and(DetectChanges::is_changed);
    #[cfg(not(feature = "kratu-jit"))]
    let registry_changed = false;

    let any_changed = !scratch.initialized
        || !added_texts.is_empty()
        || active.is_changed()
        || transport.is_changed()
        || guard.is_changed()
        || ring.is_changed()
        || registry_changed;
    if !any_changed {
        return;
    }
    scratch.initialized = true;

    let spec = &CARTRIDGES[active.index.min(CARTRIDGES.len() - 1)];

    let sim_label = if transport.paused {
        "Paused"
    } else {
        "Running"
    };
    let patch_label = if guard.active_hotpatch.is_some() {
        "ON"
    } else {
        "OFF"
    };
    let lkg_label = if guard.lkg_broken_path.is_some() {
        "Broken(LKG)"
    } else {
        "OK"
    };
    let preset_name = DISK_PRESETS[guard.disk_preset_idx % DISK_PRESETS.len()].name;
    scratch.lab.clear();
    let _ = write!(
        &mut scratch.lab,
        "Sim: {sim_label} | Patch: {patch_label}\nSkin: {preset_name} | LKG: {lkg_label}"
    );

    #[cfg(feature = "kratu-jit")]
    let mod_count = registry.as_ref().map_or(0, |r| r.len());
    #[cfg(not(feature = "kratu-jit"))]
    let mod_count = 0usize;

    #[cfg(feature = "kratu-jit")]
    let jit_tag = "JIT";
    #[cfg(not(feature = "kratu-jit"))]
    let jit_tag = "NO-JIT";

    scratch.header.clear();
    let _ = write!(
        &mut scratch.header,
        "{}: {} ({}) | Mods: {} [{}] | {}",
        spec.hotkey_label, spec.title, spec.module_name, mod_count, jit_tag, spec.controls_hint
    );

    format_recent_logs(&ring, &mut scratch.log);

    for (mut text, role) in &mut q_texts {
        let next = match role {
            StatusTextRole::Lab => &scratch.lab,
            StatusTextRole::Header => &scratch.header,
            StatusTextRole::Log => &scratch.log,
        };
        if text.0 != *next {
            text.0.clone_from(next);
        }
    }
}

/// Formats the last 3 [`LogRingBuffer`] entries cleanly for the compact bottom bar into `out`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn format_recent_logs(ring: &LogRingBuffer, out: &mut String) {
    use std::fmt::Write as _;

    out.clear();
    let total = ring.len();
    if total == 0 {
        out.push_str("Logs: (waiting for Kratu/runtime events...)");
        return;
    }
    let skip = total.saturating_sub(STATUS_LOG_TAIL_LINES);
    for (idx, entry) in ring.entries().iter().skip(skip).enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let lvl = match entry.level {
            LOG_LEVEL_ERROR => "ERR",
            LOG_LEVEL_WARN => "WARN",
            _ => "INFO",
        };
        let _ = write!(out, "[{lvl}] ");
        let mut count = 0usize;
        for ch in entry.message.chars() {
            if count >= MAX_LOG_LINE_CHARS {
                // Trim last 3 chars and replace with "..."
                for _ in 0..3 {
                    out.pop();
                }
                out.push_str("...");
                break;
            }
            if ch == '\n' {
                out.push_str(" | ");
                count += 3;
            } else {
                out.push(ch);
                count += 1;
            }
        }
    }
}

// ============================================================================
// 4. Simulation Transport & Cartridge Switching
// ============================================================================

/// Toggles [`SimTransport::paused`].
fn toggle_pause(transport: &mut SimTransport) {
    transport.paused = !transport.paused;
    bevy::log::info!(
        target: "kalpa::arcade",
        paused = transport.paused,
        "Simulation transport toggled"
    );
}

/// Pauses simulation and arms [`SimTransport::step_once`] for one `FixedUpdate` tick.
fn trigger_step(transport: &mut SimTransport) {
    transport.paused = true;
    transport.step_once = true;
    bevy::log::info!(target: "kalpa::arcade", "Stepped +1 fixed tick");
}

/// Enqueues a world command to re-run all loaded Kratu `once` systems (`O`).
fn trigger_once_command(commands: &mut Commands) {
    #[cfg(feature = "kratu-jit")]
    commands.queue(|world: &mut World| {
        let count = world.trigger_once_systems();
        bevy::log::info!(
            target: "kalpa::arcade",
            count,
            "Triggered Kratu `once` verification systems"
        );
    });
    #[cfg(not(feature = "kratu-jit"))]
    {
        let _ = commands;
        bevy::log::warn!(
            target: "kalpa::arcade",
            "Cannot trigger `once` systems: built without `--features kratu-jit`"
        );
    }
}

/// Collects the active cartridge `AssetId` and all transitive `dependencies` IDs in `Assets`.
#[cfg(feature = "kratu-jit")]
fn collect_transitive_asset_ids(
    root: AssetId<KalpaModuleAsset>,
    assets: &Assets<KalpaModuleAsset>,
) -> Vec<AssetId<KalpaModuleAsset>> {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut ordered = Vec::new();

    visited.insert(root);
    queue.push_back(root);

    while let Some(id) = queue.pop_front() {
        ordered.push(id);
        if let Some(asset) = assets.get(id) {
            for dep in &asset.dependencies {
                let dep_id = dep.id();
                if visited.insert(dep_id) {
                    queue.push_back(dep_id);
                }
            }
        }
    }
    ordered
}

/// Despawns every game-owned entity while preserving [`ArcadeHostEntity`] cameras, HUD nodes,
/// [`VedEditorCamera`], and non-game internal Bevy entities.
fn despawn_game_entities(world: &mut World) {
    let mut host_protected: HashSet<Entity> = HashSet::new();
    {
        let mut q_host = world.query_filtered::<Entity, Or<(
            With<ArcadeHostEntity>,
            With<Node>,
            With<VedEditorCamera>,
        )>>();
        for entity in q_host.iter(world) {
            host_protected.insert(entity);
        }
    }

    let candidates: Vec<(Entity, Option<Entity>)> = {
        let mut q_game = world.query_filtered::<(Entity, Option<&ChildOf>), (
            Without<ArcadeHostEntity>,
            Without<Node>,
            Without<VedEditorCamera>,
            Or<(
                With<Transform>,
                With<MeshSource>,
                With<SurfaceParams>,
                With<LightParams>,
                With<CameraParams>,
                With<EntityName>,
                With<Name>,
                With<KalpaDespawnOnExit>,
            )>,
        )>();
        q_game
            .iter(world)
            .map(|(e, parent)| (e, parent.map(ChildOf::parent)))
            .collect()
    };

    let parent_map: HashMap<Entity, Entity> = {
        let mut q_parents = world.query::<(Entity, &ChildOf)>();
        q_parents
            .iter(world)
            .map(|(e, p)| (e, p.parent()))
            .collect()
    };

    for (entity, initial_parent) in candidates {
        let mut protected = false;
        let mut cursor = initial_parent;
        let mut hops = 0usize;
        while let Some(parent) = cursor {
            if host_protected.contains(&parent) || hops > 64 {
                protected = host_protected.contains(&parent);
                break;
            }
            cursor = parent_map.get(&parent).copied();
            hops += 1;
        }
        if !protected && world.get_entity(entity).is_ok() {
            world.despawn(entity);
        }
    }
}

/// Switches cleanly to cartridge `index`:
/// 1. Restores any active `.kratu` disk hot-patch or LKG test file.
/// 2. Unloads active module(s) + transitive dependencies and removes them from `Assets`.
/// 3. Despawns all non-host game entities.
/// 4. Resets `SimTransport` and loads the new cartridge via `AssetServer`.
fn switch_cartridge(world: &mut World, index: usize) {
    let clamped_index = index.min(CARTRIDGES.len() - 1);
    let current_index = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| a.index);
    if clamped_index == current_index
        && world
            .get_resource::<ActiveCartridge>()
            .is_some_and(|a| a.handle.is_some())
    {
        reset_active_cartridge(world);
        return;
    }

    let spec = &CARTRIDGES[clamped_index];

    if let Some(mut guard) = world.get_resource_mut::<DiskMutationGuard>() {
        let restored = guard.restore_kratu_files();
        if restored > 0 {
            bevy::log::info!(
                target: "kalpa::arcade",
                restored,
                "Restored dirty `.kratu` files prior to cartridge switch"
            );
        }
    }

    #[cfg(feature = "kratu-jit")]
    {
        let prev_handle = world
            .get_resource_mut::<ActiveCartridge>()
            .and_then(|mut active| active.handle.take());

        kalpa::runtime::unload_kratu_assets(world);

        if let Some(root_handle) = prev_handle {
            let asset_ids = world
                .get_resource::<Assets<KalpaModuleAsset>>()
                .map(|assets| collect_transitive_asset_ids(root_handle.id(), assets))
                .unwrap_or_else(|| vec![root_handle.id()]);

            drop(root_handle);

            if let Some(mut assets) = world.get_resource_mut::<Assets<KalpaModuleAsset>>() {
                for id in asset_ids {
                    let _ = assets.remove(id);
                }
            }
        }
    }

    despawn_game_entities(world);

    if let Some(mut ved_state) = world.get_resource_mut::<VedState>() {
        ved_state.selected = None;
        ved_state.detach_cam = false;
    }

    if let Some(mut transport) = world.get_resource_mut::<SimTransport>() {
        transport.paused = false;
        transport.step_once = false;
    }

    #[cfg(feature = "kratu-jit")]
    {
        let next_handle = world
            .get_resource::<AssetServer>()
            .map(|srv| srv.load::<KalpaModuleAsset>(spec.script_path));
        if let Some(mut active) = world.get_resource_mut::<ActiveCartridge>() {
            active.index = clamped_index;
            active.handle = next_handle;
        }
        bevy::log::info!(
            target: "kalpa::arcade",
            cartridge = spec.module_name,
            path = spec.script_path,
            "Switched cartridge"
        );
    }

    #[cfg(not(feature = "kratu-jit"))]
    {
        if let Some(mut active) = world.get_resource_mut::<ActiveCartridge>() {
            active.index = clamped_index;
        }
        bevy::log::warn!(
            target: "kalpa::arcade",
            cartridge = spec.module_name,
            "Selected cartridge, but binary was built without `--features kratu-jit`"
        );
    }
}

/// Resets the currently active cartridge cleanly (`R`).
fn reset_active_cartridge(world: &mut World) {
    let active_idx = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| a.index);
    despawn_game_entities(world);
    if let Some(mut ved_state) = world.get_resource_mut::<VedState>() {
        ved_state.selected = None;
        ved_state.detach_cam = false;
    }
    if let Some(mut transport) = world.get_resource_mut::<SimTransport>() {
        transport.paused = false;
        transport.step_once = false;
    }
    #[cfg(feature = "kratu-jit")]
    {
        kalpa::runtime::reload_kratu_assets(world);
    }
    let spec = &CARTRIDGES[active_idx.min(CARTRIDGES.len() - 1)];
    bevy::log::info!(
        target: "kalpa::arcade",
        cartridge = spec.module_name,
        "Reset active cartridge"
    );
}

// ============================================================================
// 5. Live Hot-Patch (F10), Disk Assets (F11), & LKG Rollback Demos
// ============================================================================

/// Resolves an asset-relative path under `examples/sandbox/assets` safely.
fn resolve_asset_path(world: &World, rel_path: &str) -> Option<PathBuf> {
    let assets_dir = world.get_resource::<ArcadePaths>()?.assets_dir.as_ref()?;
    Some(assets_dir.join(rel_path))
}

/// Toggles the active cartridge's `@hotpatch-anchor` on disk (`F10`), including `ClmConfig`
/// resource field-wise POD migration for Coliseum (`F8`).
fn toggle_active_hotpatch(world: &mut World) {
    let active_idx = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| {
            a.index.min(CARTRIDGES.len() - 1)
        });
    let spec = &CARTRIDGES[active_idx];

    let Some(script_path) = resolve_asset_path(world, spec.script_path) else {
        bevy::log::error!(
            target: "kalpa::arcade",
            "Could not locate `examples/sandbox/assets` on disk for F10 hot-patch"
        );
        return;
    };

    let currently_patched = world
        .get_resource::<DiskMutationGuard>()
        .is_some_and(|g| g.active_hotpatch == Some(active_idx));

    if currently_patched {
        let restored = world
            .get_resource_mut::<DiskMutationGuard>()
            .map_or(0, |mut g| g.restore_kratu_files());
        bevy::log::info!(
            target: "kalpa::arcade",
            cartridge = spec.module_name,
            restored,
            "Restored original cartridge script (Hot-Patch OFF)"
        );
        return;
    }

    // Clear any leftover `.kratu` edits before applying this cartridge's hot-patch.
    if let Some(mut guard) = world.get_resource_mut::<DiskMutationGuard>() {
        let _ = guard.restore_kratu_files();
        if let Err(err) = guard.snapshot_if_needed(&script_path) {
            bevy::log::error!(target: "kalpa::arcade", "{err}");
            return;
        }
    }

    let Ok(source) = fs::read_to_string(&script_path) else {
        bevy::log::error!(
            target: "kalpa::arcade",
            path = %script_path.display(),
            "Failed to read cartridge script for F10 hot-patch"
        );
        return;
    };

    if !source.contains(spec.hotpatch_from) {
        bevy::log::warn!(
            target: "kalpa::arcade",
            path = %script_path.display(),
            anchor = spec.hotpatch_from,
            "Hot-patch anchor line not found in script"
        );
        return;
    }

    let mut patched = source.replacen(spec.hotpatch_from, spec.hotpatch_to, 1);
    if spec.has_cfg_migration {
        if patched.contains(CLM_CFG_ANCHOR_CLOSE) && !patched.contains("overdrive_mult:") {
            let replacement = format!("{CLM_CFG_INJECTED_FIELD}{CLM_CFG_ANCHOR_CLOSE}");
            patched = patched.replacen(CLM_CFG_ANCHOR_CLOSE, &replacement, 1);
        } else {
            bevy::log::warn!(
                target: "kalpa::arcade",
                "Coliseum `@hotpatch-anchor-cfg` marker missing or already migrated"
            );
        }
    }

    if let Err(err) = fs::write(&script_path, patched.as_bytes()) {
        bevy::log::error!(
            target: "kalpa::arcade",
            path = %script_path.display(),
            error = %err,
            "Failed to write F10 hot-patch to disk"
        );
        return;
    }

    if let Some(mut guard) = world.get_resource_mut::<DiskMutationGuard>() {
        guard.active_hotpatch = Some(active_idx);
    }

    bevy::log::info!(
        target: "kalpa::arcade",
        cartridge = spec.module_name,
        patch = spec.hotpatch_label,
        "Applied F10 live hot-patch on disk"
    );
}

/// Cycles `textures/clm_aether.png` and `shaders/live_fx.wesl` across 3 presets on disk (`F11`)
/// so Bevy's `file_watcher` hot-reloads the live GPU texture and shader.
fn cycle_disk_assets(world: &mut World) {
    let (Some(tex_dst), Some(shader_dst)) = (
        resolve_asset_path(world, LIVE_TEX_REL),
        resolve_asset_path(world, LIVE_FX_SHADER_REL),
    ) else {
        bevy::log::error!(
            target: "kalpa::arcade",
            "Could not locate `examples/sandbox/assets` on disk for F11 asset replacement"
        );
        return;
    };

    let next_idx = {
        let Some(mut guard) = world.get_resource_mut::<DiskMutationGuard>() else {
            return;
        };
        if let Err(err) = guard.snapshot_if_needed(&tex_dst) {
            bevy::log::error!(target: "kalpa::arcade", "{err}");
            return;
        }
        if let Err(err) = guard.snapshot_if_needed(&shader_dst) {
            bevy::log::error!(target: "kalpa::arcade", "{err}");
            return;
        }
        let next = (guard.disk_preset_idx + 1) % DISK_PRESETS.len();
        guard.disk_preset_idx = next;
        guard.disk_assets_modified = true;
        next
    };

    let preset = &DISK_PRESETS[next_idx];
    let Some(skin_src) = resolve_asset_path(world, preset.skin_rel) else {
        bevy::log::error!(target: "kalpa::arcade", "Could not resolve skin path");
        return;
    };

    if let Err(err) = fs::copy(&skin_src, &tex_dst) {
        bevy::log::error!(
            target: "kalpa::arcade",
            src = %skin_src.display(),
            dst = %tex_dst.display(),
            error = %err,
            "Failed to copy live texture skin"
        );
        return;
    }

    if let Err(err) = fs::write(&shader_dst, preset.shader_src.as_bytes()) {
        bevy::log::error!(
            target: "kalpa::arcade",
            dst = %shader_dst.display(),
            error = %err,
            "Failed to write live_fx.wesl preset"
        );
        return;
    }

    bevy::log::info!(
        target: "kalpa::arcade",
        preset = next_idx,
        name = preset.name,
        "F11 replaced live texture & shader on disk (file_watcher reloading)"
    );
}

/// Appends broken Kratu syntax to the active cartridge so the compiler logs a diagnostic while
/// Kalpa keeps the running game alive on its Last-Known-Good (LKG) module.
fn trigger_lkg_error_demo(world: &mut World) {
    let active_idx = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| {
            a.index.min(CARTRIDGES.len() - 1)
        });
    let spec = &CARTRIDGES[active_idx];

    let Some(script_path) = resolve_asset_path(world, spec.script_path) else {
        bevy::log::error!(
            target: "kalpa::arcade",
            "Could not locate `examples/sandbox/assets` on disk for LKG error demo"
        );
        return;
    };

    let already_broken = world
        .get_resource::<DiskMutationGuard>()
        .is_some_and(|g| g.lkg_broken_path.is_some());

    if already_broken {
        let restored = world
            .get_resource_mut::<DiskMutationGuard>()
            .map_or(0, |mut g| g.restore_kratu_files());
        bevy::log::info!(
            target: "kalpa::arcade",
            restored,
            "Restored script after LKG error rollback demo"
        );
        return;
    }

    if let Some(mut guard) = world.get_resource_mut::<DiskMutationGuard>()
        && let Err(err) = guard.snapshot_if_needed(&script_path)
    {
        bevy::log::error!(target: "kalpa::arcade", "{err}");
        return;
    }

    let Ok(mut source) = fs::read_to_string(&script_path) else {
        bevy::log::error!(
            target: "kalpa::arcade",
            path = %script_path.display(),
            "Failed to read script for LKG error demo"
        );
        return;
    };

    source.push_str(LKG_BROKEN_SNIPPET);
    if let Err(err) = fs::write(&script_path, source.as_bytes()) {
        bevy::log::error!(
            target: "kalpa::arcade",
            path = %script_path.display(),
            error = %err,
            "Failed to write broken snippet for LKG demo"
        );
        return;
    }

    if let Some(mut guard) = world.get_resource_mut::<DiskMutationGuard>() {
        guard.lkg_broken_path = Some(script_path);
    }

    bevy::log::warn!(
        target: "kalpa::arcade",
        cartridge = spec.module_name,
        "Injected syntax error on disk — watch diagnostic log while LKG keeps running!"
    );
}

/// Restores every disk file snapshotted by [`DiskMutationGuard`] (`Restore Files` button).
fn restore_all_disk_files(world: &mut World) {
    let restored = world
        .get_resource_mut::<DiskMutationGuard>()
        .map_or(0, |mut guard| guard.restore_all());
    bevy::log::info!(
        target: "kalpa::arcade",
        restored,
        "Restored all snapshotted disk files to originals"
    );
}

#[cfg(all(test, feature = "profiling-alloc"))]
#[global_allocator]
static HOTPATH_ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

#[cfg(all(test, feature = "profiling"))]
mod profiling_tests {
    use super::*;

    #[test]
    fn hotpath_profile_arcade_hud_frame() {
        let _guard = hotpath::HotpathGuardBuilder::new("arcade_hud_profile")
            .functions_limit(20)
            .build();
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, KalpaPlugin::default()));
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<VedInputFocus>();
        app.init_resource::<VedState>();
        app.insert_resource(ActiveCartridge {
            index: DEFAULT_CARTRIDGE_INDEX,
            #[cfg(feature = "kratu-jit")]
            handle: None,
        });
        app.init_resource::<HudVisibility>();
        app.init_resource::<DiskMutationGuard>();
        app.add_systems(
            Update,
            (
                drain_kalpa_logs,
                handle_arcade_hotkeys,
                sync_hud_visibility.after(handle_arcade_hotkeys),
                sync_cartridge_button_variants,
                refresh_hud_status_text,
            ),
        );
        app.world_mut().spawn((Text::new(""), StatusTextRole::Lab));
        app.world_mut()
            .spawn((Text::new(""), StatusTextRole::Header));
        app.world_mut().spawn((Text::new(""), StatusTextRole::Log));
        app.world_mut()
            .resource_mut::<LogRingBuffer>()
            .push(kalpa::runtime::LogEntry {
                level: kalpa::abi::LOG_LEVEL_INFO,
                target: "kalpa::arcade".to_owned(),
                message: "Loaded default arcade cartridge\nReady".to_owned(),
            });
        for _ in 0..120 {
            app.update();
        }
    }
}
