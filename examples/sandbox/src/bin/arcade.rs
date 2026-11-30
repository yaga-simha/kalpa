#![forbid(unsafe_code)]
//! Kalpa Examples Studio Host (`kalpa-arcade`) — Interactive launcher for all `features/`,
//! `combined/`, and `stress/` `.kratu` scripts + Live Lab HUD.
//!
//! # Intent
//! Showcase Kalpa + Kratu as a zero-restart live scripting studio:
//! switch cleanly across all 25 runnable catalog entries (covering all 28 `.kratu` scripts in
//! `features/`, `combined/`, and `stress/`), toggle live hot-patches (`F10`), cycle GPU textures
//! and `.wesl` shaders on disk (`F11`), demonstrate non-crashing Last-Known-Good (LKG) error
//! rollback, and drive simulation transport (`F9`, `.`, `O`, `R`) from a collapsible native
//! `bevy_feathers` Studio HUD (`Tab`).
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
use kalpa::abi::{InlineStr, LOG_LEVEL_ERROR, LOG_LEVEL_WARN};
use kalpa::runtime::{
    CameraParams, EntityName, KalpaDespawnOnExit, KalpaLogLayer, LightParams, LogRingBuffer,
    MeshSource, SimTransport, SurfaceParams,
};
#[cfg(feature = "kratu-jit")]
use kalpa::runtime::{KalpaModuleAsset, KalpaWorldExt, KratuAssetRegistry};

/// Default catalog entry on startup (`combined/physics_ui_sandbox.kratu`).
const DEFAULT_CARTRIDGE_INDEX: usize = 14;

/// Number of quick-select slot buttons visible per page in the left Studio drawer.
const SLOTS_PER_PAGE: usize = 8;

/// Maximum log tail lines shown in the bottom status bar.
const STATUS_LOG_TAIL_LINES: usize = 3;

/// Maximum characters displayed per log line in the compact HUD bar.
const MAX_LOG_LINE_CHARS: usize = 132;

/// Relative asset path for the live-replaced texture (`F11`).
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

/// Catalog grouping matching `assets/scripts/{features,combined,stress}/`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum ExampleCategory {
    #[default]
    Features,
    Combined,
    Stress,
}

impl ExampleCategory {
    const fn label(self) -> &'static str {
        match self {
            Self::Features => "Features (14)",
            Self::Combined => "Combined (4)",
            Self::Stress => "Stress (7)",
        }
    }
}

/// Static metadata and optional live hot-patch pair for a catalog `.kratu` example.
struct CartridgeSpec {
    category: ExampleCategory,
    title: &'static str,
    module_name: &'static str,
    script_path: &'static str,
    preload_paths: &'static [&'static str],
    controls_hint: &'static str,
    hotpatch_label: &'static str,
    hotpatch_from: &'static str,
    hotpatch_to: &'static str,
    needs_host_3d_cam: bool,
}

/// Complete 25-entry runnable catalog covering all 28 `.kratu` scripts under
/// `assets/scripts/{features,combined,stress}/`.
const CARTRIDGES: [CartridgeSpec; 25] = [
    // --- Features (14 runnable entries covering 15 files) ---
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "01 ECS Queries",
        module_name: "features::ecs_queries",
        script_path: "scripts/features/01_ecs_queries.kratu",
        preload_paths: &[],
        controls_hint: "Orbit/Bounce queries, With/Without/Changed, @sparse BoostTag",
        hotpatch_label: "BASE_SPEED 1.6 -> 3.2",
        hotpatch_from: "const BASE_SPEED: f32 = 1.6;",
        hotpatch_to: "const BASE_SPEED: f32 = 3.2;",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "02 Prefabs & Hierarchy",
        module_name: "features::prefabs_hierarchy",
        script_path: "scripts/features/02_prefabs_hierarchy.kratu",
        preload_paths: &[],
        controls_hint: "@prefab rigs, children [...], ChildOf, spawn_batch",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "03 States & FSM",
        module_name: "features::states_fsm",
        script_path: "scripts/features/03_states_fsm.kratu",
        preload_paths: &[],
        controls_hint: "Space: Advance MatchFlow | DespawnOnExit + BeaconFsm",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "04 Events & Messages",
        module_name: "features::events_messages",
        script_path: "scripts/features/04_events_messages.kratu",
        preload_paths: &[],
        controls_hint: "Global/entity events, observe + stop_propagation, messages<M>()",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "05 Parallel & SIMD",
        module_name: "features::parallel_simd",
        script_path: "scripts/features/05_parallel_simd.kratu",
        preload_paths: &[],
        controls_hint: "@par chunks, vec/quat/mat4 math, deterministic reduce",
        hotpatch_label: "COLOR_HI Pink -> Gold",
        hotpatch_from: "const COLOR_HI: vec4 = vec4(0.98, 0.36, 0.68, 1.0);",
        hotpatch_to: "const COLOR_HI: vec4 = vec4(1.0, 0.85, 0.22, 1.0);",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "06 3D PBR & Camera",
        module_name: "features::pbr_camera_3d",
        script_path: "scripts/features/06_3d_pbr_camera.kratu",
        preload_paths: &[],
        controls_hint: "V: Toggle Aux Ortho Camera | PBR, Bloom, AgX, Fog, Lights",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "07 Custom Shaders",
        module_name: "features::custom_shaders",
        script_path: "scripts/features/07_custom_shaders.kratu",
        preload_paths: &[],
        controls_hint: "neon_grid + hologram + plasma_core + toon_rim + live_fx (.wesl)",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "08 2D Sprites & Text",
        module_name: "features::sprites_text_2d",
        script_path: "scripts/features/08_2d_sprites_text.kratu",
        preload_paths: &[],
        controls_hint: "2D Camera, SpriteParams/SpriteAssets, WorldText, sprite_2d.wesl",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "09 Audio Input Pick",
        module_name: "features::audio_input_picking",
        script_path: "scripts/features/09_audio_input_picking.kratu",
        preload_paths: &[],
        controls_hint: "Space/Click: Audio + Picking observers (pointer_click/over/out)",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "10 Physics Avian3D",
        module_name: "features::physics_avian3d",
        script_path: "scripts/features/10_physics_avian3d.kratu",
        preload_paths: &[],
        controls_hint: "BodyCollider, Impulses, CollisionHit, avian::raycast & shapecast",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "11 UI Layout & Style",
        module_name: "features::ui_layout",
        script_path: "scripts/features/11_ui_layout.kratu",
        preload_paths: &[],
        controls_hint: "UiLayout flex/grid, UiPool, gradients, shadows, ui_badge.wesl",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "12 Feathers Widgets",
        module_name: "features::feathers_widgets",
        script_path: "scripts/features/12_feathers_widgets.kratu",
        preload_paths: &[],
        controls_hint: "Buttons, sliders, toggles, tabs, dialog, swatches, theme tokens",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "13 Module DAG (2-file)",
        module_name: "features::modules_consumer",
        script_path: "scripts/features/13_modules_consumer.kratu",
        preload_paths: &["scripts/features/13_modules_export.kratu"],
        controls_hint: "2-file DAG: 13_modules_export -> 13_modules_consumer after(...)",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Features,
        title: "14 glTF & Animation",
        module_name: "features::gltf_animation",
        script_path: "scripts/features/14_gltf_animation.kratu",
        preload_paths: &[],
        controls_hint: "SceneSource, AnimPlayback, InputSnapshot gamepad/gilrs",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    // --- Combined Projects (4 projects spanning 6 files) ---
    CartridgeSpec {
        category: ExampleCategory::Combined,
        title: "Physics + UI Sandbox",
        module_name: "combined::physics_ui_sandbox",
        script_path: "scripts/combined/physics_ui_sandbox.kratu",
        preload_paths: &[],
        controls_hint: "Click crates to impulse | Live Feathers HUD controls physics & PBR",
        hotpatch_label: "ACCENT_CYAN -> Emerald",
        hotpatch_from: "const ACCENT_CYAN: vec4 = vec4(0.18, 0.84, 1.0, 1.0);",
        hotpatch_to: "const ACCENT_CYAN: vec4 = vec4(0.18, 0.96, 0.62, 1.0);",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Combined,
        title: "Tactical FSM + HUD",
        module_name: "combined::tactical_fsm_hud",
        script_path: "scripts/combined/tactical_fsm_hud.kratu",
        preload_paths: &[],
        controls_hint: "States/SubStates, FSM squads, @prefab rigs, Feathers HUD, audio",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Combined,
        title: "2D Arcade Shader+Audio",
        module_name: "combined::arcade_2d_shader_audio",
        script_path: "scripts/combined/arcade_2d_shader_audio.kratu",
        preload_paths: &[],
        controls_hint: "WASD/Arrows + Space: 2D sprites, retro_crt_bg.wesl, HUD, audio",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Combined,
        title: "Multi-Module World (3-file)",
        module_name: "combined::multi_module_world_ui",
        script_path: "scripts/combined/multi_module_world_ui.kratu",
        preload_paths: &[],
        controls_hint: "3-file use DAG: core (Avian3D) -> fx (.wesl/post) -> ui (Feathers)",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    // --- Stress Tests (7 scripts) ---
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: @par Swarm",
        module_name: "stress::stress_par_swarm",
        script_path: "scripts/stress/stress_par_swarm.kratu",
        preload_paths: &[],
        controls_hint: "256/512-entity @par swarm, trig/quat/vec math, 0%/10%/100% dirty",
        hotpatch_label: "SWARM_COUNT 256 -> 512",
        hotpatch_from: "const SWARM_COUNT: u32 = 256;",
        hotpatch_to: "const SWARM_COUNT: u32 = 512;",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: CmdBuf Churn",
        module_name: "stress::stress_cmd_churn",
        script_path: "scripts/stress/stress_cmd_churn.kratu",
        preload_paths: &[],
        controls_hint: "Per-frame spawn_batch, @sparse insert/remove, recursive despawn",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: Observer Cascade",
        module_name: "stress::stress_observer_cascade",
        script_path: "scripts/stress/stress_observer_cascade.kratu",
        preload_paths: &[],
        controls_hint: "Deep ChildOf bubbling, stop_propagation, FIFO re-entrant triggers",
        hotpatch_label: "CHAIN_DEPTH 12 -> 18",
        hotpatch_from: "const TARGET_CHAIN_DEPTH: u32 = 12;",
        hotpatch_to: "const TARGET_CHAIN_DEPTH: u32 = 18;",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: Material/UI COW",
        module_name: "stress::stress_material_sync_cow",
        script_path: "scripts/stress/stress_material_sync_cow.kratu",
        preload_paths: &[],
        controls_hint: "Static key dedup vs hot SurfaceParams vs cold COW + UiPool churn",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: Physics Queries",
        module_name: "stress::stress_physics_queries",
        script_path: "scripts/stress/stress_physics_queries.kratu",
        preload_paths: &[],
        controls_hint: "Dense Avian3D grid + continuous raycast/shapecast + impulses",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
    },
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: Compiler Mega",
        module_name: "stress::stress_compiler_mega",
        script_path: "scripts/stress/stress_compiler_mega.kratu",
        preload_paths: &[],
        controls_hint: "ParamSet, fsm hooks, match, let..else, @fuel, Rust-2024 idents",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: true,
    },
    CartridgeSpec {
        category: ExampleCategory::Stress,
        title: "Stress: HotReload Life",
        module_name: "stress::stress_hotreload_lifecycle",
        script_path: "scripts/stress/stress_hotreload_lifecycle.kratu",
        preload_paths: &[],
        controls_hint: "States/SubStates DespawnOnExit cycling + OncePre/OncePost",
        hotpatch_label: "",
        hotpatch_from: "",
        hotpatch_to: "",
        needs_host_3d_cam: false,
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

/// Marker protecting host-owned entities (UI overlay camera and Studio HUD) from example-switch despawn.
#[derive(Component, Copy, Clone, Default)]
struct ArcadeHostEntity;

/// Marker on the root container of the collapsible Studio HUD (`Tab` toggles visibility).
#[derive(Component, Copy, Clone, Default)]
struct ArcadeHudRoot;

/// Identifies a category filter tab button in the left drawer.
#[derive(Component, Copy, Clone, Default)]
struct CategoryButton(ExampleCategory);

/// Identifies a page navigation button (`-1` prev, `+1` next) in the left drawer.
#[derive(Component, Copy, Clone, Default)]
struct PageButton(i32);

/// Identifies one of the 8 reusable example slot buttons in the left drawer (`0..SLOTS_PER_PAGE`).
#[derive(Component, Copy, Clone, Default)]
struct SlotButton(usize);

/// Role of a dynamically updated HUD status text entity.
#[derive(Component, Copy, Clone, Default, PartialEq, Eq)]
enum StatusTextRole {
    #[default]
    Lab,
    Header,
    Log,
    PageInfo,
}

/// Resource holding the cloned [`KalpaLogLayer`] drain handle registered on Bevy's `LogPlugin`.
#[derive(Resource, Clone)]
struct ArcadeLogDrain(KalpaLogLayer);

/// Resource tracking the resolved on-disk assets directory (`examples/sandbox/assets`).
#[derive(Resource, Clone)]
struct ArcadePaths {
    assets_dir: Option<PathBuf>,
}

/// Resource tracking the currently active catalog entry, browser category/page, and strong handles.
#[derive(Resource)]
struct ActiveCartridge {
    index: usize,
    browse_category: ExampleCategory,
    page: usize,
    #[cfg(feature = "kratu-jit")]
    handles: Vec<Handle<KalpaModuleAsset>>,
}

/// Resource tracking whether the Studio HUD is currently visible (`Tab` toggle).
#[derive(Resource)]
struct HudVisibility {
    visible: bool,
}

impl Default for HudVisibility {
    fn default() -> Self {
        Self { visible: true }
    }
}

/// Snapshot guard restoring any disk mutations (`.kratu` hot-patches, LKG tests, `F11` assets)
/// automatically on example switch, manual restore, or application exit (`Drop`).
#[derive(Resource, Default)]
struct DiskMutationGuard {
    originals: HashMap<PathBuf, Vec<u8>>,
    active_hotpatch: Option<usize>,
    lkg_broken_path: Option<PathBuf>,
    disk_preset_idx: usize,
    disk_assets_modified: bool,
}

impl DiskMutationGuard {
    fn snapshot_if_needed(&mut self, path: &Path) -> Result<(), String> {
        if self.originals.contains_key(path) {
            return Ok(());
        }
        let bytes = fs::read(path)
            .map_err(|err| format!("failed to snapshot {}: {err}", path.display()))?;
        self.originals.insert(path.to_path_buf(), bytes);
        Ok(())
    }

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

/// Returns global `CARTRIDGES` indices matching `category`.
fn category_indices(category: ExampleCategory) -> Vec<usize> {
    CARTRIDGES
        .iter()
        .enumerate()
        .filter_map(|(idx, spec)| (spec.category == category).then_some(idx))
        .collect()
}

/// Computes the slice of global `CARTRIDGES` indices visible on `(category, page)`.
fn visible_page_indices(category: ExampleCategory, page: usize) -> (Vec<usize>, usize, usize) {
    let all = category_indices(category);
    let page_count = all.len().div_ceil(SLOTS_PER_PAGE).max(1);
    let clamped_page = page.min(page_count - 1);
    let start = clamped_page * SLOTS_PER_PAGE;
    let end = (start + SLOTS_PER_PAGE).min(all.len());
    (all[start..end].to_vec(), clamped_page, page_count)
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

/// Resolves `--example <name|idx>` or `--cartridge <idx>`, plus `--list` mode.
fn parse_cli_selection<I>(iter: I) -> (usize, bool)
where
    I: IntoIterator<Item = String>,
{
    let mut args = iter.into_iter();
    let mut selected = DEFAULT_CARTRIDGE_INDEX;
    let mut list_only = false;

    while let Some(arg) = args.next() {
        if arg == "--list" {
            list_only = true;
            continue;
        }
        let query = if let Some(val) = arg.strip_prefix("--example=") {
            Some(val.to_owned())
        } else if arg == "--example" {
            args.next()
        } else if let Some(val) = arg.strip_prefix("--cartridge=") {
            Some(val.to_owned())
        } else if arg == "--cartridge" {
            args.next()
        } else {
            None
        };

        if let Some(q) = query
            && !q.is_empty()
        {
            if let Ok(idx) = q.parse::<usize>() {
                selected = idx.min(CARTRIDGES.len() - 1);
            } else {
                let ql = q.to_ascii_lowercase();
                if let Some((idx, _)) = CARTRIDGES.iter().enumerate().find(|(_, spec)| {
                    spec.script_path.to_ascii_lowercase().contains(&ql)
                        || spec.module_name.to_ascii_lowercase().contains(&ql)
                        || spec.title.to_ascii_lowercase().contains(&ql)
                }) {
                    selected = idx;
                }
            }
        }
    }
    (selected, list_only)
}

fn print_catalog() {
    println!("Kalpa Examples Studio Catalog ({} runnable entries):", CARTRIDGES.len());
    for (idx, spec) in CARTRIDGES.iter().enumerate() {
        println!(
            "  [{idx:02}] {:<14} | {:<28} | {:<32} | {}",
            spec.category.label(),
            spec.title,
            spec.module_name,
            spec.script_path
        );
        for pre in spec.preload_paths {
            println!("       preload: {pre}");
        }
    }
}

fn main() {
    let (initial_cartridge, list_only) = parse_cli_selection(env::args().skip(1));
    if list_only {
        print_catalog();
        return;
    }

    let initial_spec = &CARTRIDGES[initial_cartridge.min(CARTRIDGES.len() - 1)];
    let initial_cat_idx = category_indices(initial_spec.category)
        .iter()
        .position(|&i| i == initial_cartridge)
        .unwrap_or(0);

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
    app.add_plugins(
        KalpaDefaultPlugins
            .set(LogPlugin {
                filter: format!("{}cranelift_jit=warn", bevy::log::DEFAULT_FILTER),
                custom_layer: attach_kalpa_log_layer,
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Kalpa Examples Studio — Live Kratu".to_owned(),
                    resolution: bevy::window::WindowResolution::new(1440, 860),
                    #[cfg(target_arch = "wasm32")]
                    fit_canvas_to_parent: true,
                    ..default()
                }),
                ..default()
            })
            .set(asset_plugin),
    )
    .insert_resource(ArcadePaths { assets_dir })
    .insert_resource(ActiveCartridge {
        index: initial_cartridge,
        browse_category: initial_spec.category,
        page: initial_cat_idx / SLOTS_PER_PAGE,
        #[cfg(feature = "kratu-jit")]
        handles: Vec::new(),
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
            sync_browser_buttons,
            refresh_hud_status_text,
        ),
    )
    .run();
}

// ============================================================================
// 1. Persistent Overlay Camera, Fallback 3D Stage & Startup Load
// ============================================================================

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

fn spawn_fallback_3d_stage(world: &mut World) {
    world.spawn((
        EntityName(InlineStr::from_str_trunc("StudioFallbackCam")),
        CameraParams::default(),
        Transform::from_xyz(0.0, 4.2, 8.5).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    world.spawn((
        EntityName(InlineStr::from_str_trunc("StudioFallbackSun")),
        LightParams {
            kind: 1,
            color: [1.0, 0.98, 0.94, 1.0],
            intensity: 4800.0,
            ..Default::default()
        },
        Transform::from_xyz(5.0, 9.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn load_default_cartridge(
    mut commands: Commands,
    #[cfg(feature = "kratu-jit")] asset_server: Res<AssetServer>,
    #[cfg(feature = "kratu-jit")] mut active: ResMut<ActiveCartridge>,
    #[cfg(not(feature = "kratu-jit"))] active: Res<ActiveCartridge>,
    mut ring: ResMut<LogRingBuffer>,
) {
    let idx = active.index.min(CARTRIDGES.len() - 1);
    let spec = &CARTRIDGES[idx];
    if spec.needs_host_3d_cam {
        commands.queue(spawn_fallback_3d_stage);
    }
    #[cfg(feature = "kratu-jit")]
    {
        active.index = idx;
        active.handles.clear();
        for pre in spec.preload_paths {
            active
                .handles
                .push(asset_server.load::<KalpaModuleAsset>(*pre));
        }
        active
            .handles
            .push(asset_server.load::<KalpaModuleAsset>(spec.script_path));
        bevy::log::info!(
            target: "kalpa::arcade",
            example = spec.module_name,
            path = spec.script_path,
            "Loaded initial Kratu example"
        );
    }
    #[cfg(not(feature = "kratu-jit"))]
    {
        let msg = format!(
            "Built without `kratu-jit` (selected `{}`). Run with `--features kratu-jit` to run live examples.",
            spec.title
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
            // Left Drawer: Category Tabs + Paged Catalog Selector
            Node {
                position_type: PositionType::Absolute,
                left: px(12),
                top: px(12),
                width: px(244),
                padding: UiRect::all(px(10)),
                flex_direction: FlexDirection::Column,
                row_gap: px(5),
                border_radius: BorderRadius::all(px(6)),
            }
            ThemeBackgroundColor(tokens::WINDOW_BG)
            ArcadeHostEntity
            Children [
                @label("KALPA EXAMPLES [Tab:HUD]")
                --
                Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: px(4),
                }
                ArcadeHostEntity
                Children [
                    @FeathersButton {
                        @variant: ButtonVariant::Normal,
                        @caption: bsn! { @caption("Feat") },
                        @corners: RoundedCorners::All,
                    }
                    CategoryButton(ExampleCategory::Features)
                    on(on_select_category_btn)
                    --
                    @FeathersButton {
                        @variant: ButtonVariant::Primary,
                        @caption: bsn! { @caption("Comb") },
                        @corners: RoundedCorners::All,
                    }
                    CategoryButton(ExampleCategory::Combined)
                    on(on_select_category_btn)
                    --
                    @FeathersButton {
                        @variant: ButtonVariant::Normal,
                        @caption: bsn! { @caption("Stress") },
                        @corners: RoundedCorners::All,
                    }
                    CategoryButton(ExampleCategory::Stress)
                    on(on_select_category_btn)
                ]
                --
                Node {
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: px(4),
                }
                ArcadeHostEntity
                Children [
                    @FeathersButton {
                        @caption: bsn! { @caption("<") },
                        @corners: RoundedCorners::All,
                    }
                    PageButton(-1)
                    on(on_page_btn)
                    --
                    @label_small("Page 1/1 | [/]:Cycle")
                    StatusTextRole::PageInfo
                    --
                    @FeathersButton {
                        @caption: bsn! { @caption(">") },
                        @corners: RoundedCorners::All,
                    }
                    PageButton(1)
                    on(on_page_btn)
                ]
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F1  Slot 1") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(0)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F2  Slot 2") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(1)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F3  Slot 3") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(2)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F4  Slot 4") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(3)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F5  Slot 5") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(4)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F6  Slot 6") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(5)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F7  Slot 7") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(6)
                on(on_select_slot_btn)
                --
                @FeathersButton {
                    @variant: ButtonVariant::Normal,
                    @caption: bsn! { @caption("F8  Slot 8") },
                    @corners: RoundedCorners::All,
                }
                SlotButton(7)
                on(on_select_slot_btn)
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
                @label("Combined: Physics + UI Sandbox | Mods: 0")
                StatusTextRole::Header
                --
                @label_small("Logs ready...")
                StatusTextRole::Log
            ]
        ]
    });
}

/// Clears Bevy UI keyboard focus after button clicks so `Space`/`Enter` stay routed to scripts.
fn clear_ui_focus(focus: Option<ResMut<InputFocus>>) {
    if let Some(mut f) = focus {
        f.clear();
    }
}

fn on_select_category_btn(
    ev: On<Activate>,
    buttons: Query<&CategoryButton>,
    mut active: ResMut<ActiveCartridge>,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    if let Ok(btn) = buttons.get(ev.entity) {
        active.browse_category = btn.0;
        active.page = 0;
    }
}

fn on_page_btn(
    ev: On<Activate>,
    buttons: Query<&PageButton>,
    mut active: ResMut<ActiveCartridge>,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    if let Ok(btn) = buttons.get(ev.entity) {
        let (_, current_page, page_count) = visible_page_indices(active.browse_category, active.page);
        let next = if btn.0 < 0 {
            if current_page == 0 {
                page_count - 1
            } else {
                current_page - 1
            }
        } else {
            (current_page + 1) % page_count
        };
        active.page = next;
    }
}

fn on_select_slot_btn(
    ev: On<Activate>,
    buttons: Query<&SlotButton>,
    active: Res<ActiveCartridge>,
    mut commands: Commands,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    if let Ok(slot) = buttons.get(ev.entity) {
        let (visible, _, _) = visible_page_indices(active.browse_category, active.page);
        if let Some(&global_idx) = visible.get(slot.0) {
            commands.queue(move |world: &mut World| switch_cartridge(world, global_idx));
        }
    }
}

fn on_play_pause_btn(
    _ev: On<Activate>,
    mut transport: ResMut<SimTransport>,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    toggle_pause(&mut transport);
}

fn on_step_once_btn(
    _ev: On<Activate>,
    mut transport: ResMut<SimTransport>,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    trigger_step(&mut transport);
}

fn on_run_once_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    trigger_once_command(&mut commands);
}

fn on_reset_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    commands.queue(reset_active_cartridge);
}

fn on_hotpatch_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    commands.queue(toggle_active_hotpatch);
}

fn on_disk_assets_btn(
    _ev: On<Activate>,
    mut commands: Commands,
    focus: Option<ResMut<InputFocus>>,
) {
    clear_ui_focus(focus);
    commands.queue(cycle_disk_assets);
}

fn on_lkg_error_btn(_ev: On<Activate>, mut commands: Commands, focus: Option<ResMut<InputFocus>>) {
    clear_ui_focus(focus);
    commands.queue(trigger_lkg_error_demo);
}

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

#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn handle_arcade_hotkeys(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    active: Res<ActiveCartridge>,
    mut transport: ResMut<SimTransport>,
    mut hud_vis: ResMut<HudVisibility>,
    mut focus: Option<ResMut<InputFocus>>,
) {
    if keys.just_pressed(KeyCode::Tab) {
        hud_vis.visible = !hud_vis.visible;
        if let Some(ref mut f) = focus {
            f.clear();
        }
    }

    let slot_keys = [
        KeyCode::F1,
        KeyCode::F2,
        KeyCode::F3,
        KeyCode::F4,
        KeyCode::F5,
        KeyCode::F6,
        KeyCode::F7,
        KeyCode::F8,
    ];
    let (visible, _, _) = visible_page_indices(active.browse_category, active.page);
    for (slot_idx, code) in slot_keys.iter().enumerate() {
        if keys.just_pressed(*code)
            && let Some(&global_idx) = visible.get(slot_idx)
        {
            commands.queue(move |world: &mut World| switch_cartridge(world, global_idx));
        }
    }

    if keys.just_pressed(KeyCode::BracketLeft) {
        let prev = if active.index == 0 {
            CARTRIDGES.len() - 1
        } else {
            active.index - 1
        };
        commands.queue(move |world: &mut World| switch_cartridge(world, prev));
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        let next = (active.index + 1) % CARTRIDGES.len();
        commands.queue(move |world: &mut World| switch_cartridge(world, next));
    }

    if keys.just_pressed(KeyCode::F9) {
        toggle_pause(&mut transport);
    }
    if keys.just_pressed(KeyCode::Period) {
        trigger_step(&mut transport);
    }
    if keys.just_pressed(KeyCode::KeyO) {
        trigger_once_command(&mut commands);
    }
    if keys.just_pressed(KeyCode::KeyR) {
        commands.queue(reset_active_cartridge);
    }
    if keys.just_pressed(KeyCode::F10) {
        commands.queue(toggle_active_hotpatch);
    }
    if keys.just_pressed(KeyCode::F11) {
        commands.queue(cycle_disk_assets);
    }
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn sync_hud_visibility(
    hud_vis: Res<HudVisibility>,
    mut query: Query<&mut Node, With<ArcadeHudRoot>>,
) {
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

/// Updates category tab highlights, slot button labels/visibility, and active selection state.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn sync_browser_buttons(
    active: Res<ActiveCartridge>,
    added_slots: Query<(), Added<SlotButton>>,
    mut q_cats: Query<(&CategoryButton, &mut ButtonVariant), Without<SlotButton>>,
    mut q_slots: Query<(
        &SlotButton,
        &mut ButtonVariant,
        &mut Node,
        Option<&Children>,
    )>,
    mut q_texts: Query<&mut Text>,
) {
    if !active.is_changed() && added_slots.is_empty() {
        return;
    }
    for (cat, mut variant) in &mut q_cats {
        *variant = ButtonVariant::selected(cat.0 == active.browse_category);
    }
    let (visible, _, _) = visible_page_indices(active.browse_category, active.page);
    for (slot, mut variant, mut node, children) in &mut q_slots {
        if let Some(&global_idx) = visible.get(slot.0) {
            let spec = &CARTRIDGES[global_idx];
            node.display = Display::Flex;
            *variant = ButtonVariant::selected(global_idx == active.index);
            if let Some(children) = children {
                for child in children.iter() {
                    if let Ok(mut text) = q_texts.get_mut(child) {
                        let next_caption = format!("F{}  {}", slot.0 + 1, spec.title);
                        if text.0 != next_caption {
                            text.0 = next_caption;
                        }
                    }
                }
            }
        } else {
            node.display = Display::None;
        }
    }
}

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
    page: String,
}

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
    let (_, cur_page, page_count) = visible_page_indices(active.browse_category, active.page);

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
        "[{:02}/{}] {} ({}) | Mods: {} [{}] | {}",
        active.index + 1,
        CARTRIDGES.len(),
        spec.title,
        spec.module_name,
        mod_count,
        jit_tag,
        spec.controls_hint
    );

    scratch.page.clear();
    let _ = write!(
        &mut scratch.page,
        "Pg {}/{} | [/]",
        cur_page + 1,
        page_count
    );

    format_recent_logs(&ring, &mut scratch.log);

    for (mut text, role) in &mut q_texts {
        let next = match role {
            StatusTextRole::Lab => &scratch.lab,
            StatusTextRole::Header => &scratch.header,
            StatusTextRole::Log => &scratch.log,
            StatusTextRole::PageInfo => &scratch.page,
        };
        if text.0 != *next {
            text.0.clone_from(next);
        }
    }
}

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
// 4. Simulation Transport & Example Switching
// ============================================================================

fn toggle_pause(transport: &mut SimTransport) {
    transport.paused = !transport.paused;
    bevy::log::info!(
        target: "kalpa::arcade",
        paused = transport.paused,
        "Simulation transport toggled"
    );
}

fn trigger_step(transport: &mut SimTransport) {
    transport.paused = true;
    transport.step_once = true;
    bevy::log::info!(target: "kalpa::arcade", "Stepped +1 fixed tick");
}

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

/// Despawns every script-owned entity (including script-spawned UI `Node`s) while preserving
/// [`ArcadeHostEntity`] cameras and the Studio HUD tree.
fn despawn_game_entities(world: &mut World) {
    let mut host_protected: HashSet<Entity> = HashSet::new();
    {
        let mut q_host = world.query_filtered::<Entity, With<ArcadeHostEntity>>();
        for entity in q_host.iter(world) {
            host_protected.insert(entity);
        }
    }

    let candidates: Vec<(Entity, Option<Entity>)> = {
        let mut q_game = world.query_filtered::<(Entity, Option<&ChildOf>), (
            Without<ArcadeHostEntity>,
            Or<(
                With<Transform>,
                With<MeshSource>,
                With<SurfaceParams>,
                With<LightParams>,
                With<CameraParams>,
                With<EntityName>,
                With<Name>,
                With<Node>,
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

fn switch_cartridge(world: &mut World, index: usize) {
    let clamped_index = index.min(CARTRIDGES.len() - 1);
    let current_index = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| a.index);
    if clamped_index == current_index
        && world
            .get_resource::<ActiveCartridge>()
            .is_some_and(|a| !a.handles.is_empty())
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
                "Restored dirty `.kratu` files prior to example switch"
            );
        }
    }

    #[cfg(feature = "kratu-jit")]
    {
        let prev_handles = world
            .get_resource_mut::<ActiveCartridge>()
            .map(|mut active| std::mem::take(&mut active.handles))
            .unwrap_or_default();

        kalpa::runtime::unload_kratu_assets(world);

        for root_handle in prev_handles {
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

    if spec.needs_host_3d_cam {
        spawn_fallback_3d_stage(world);
    }

    if let Some(mut transport) = world.get_resource_mut::<SimTransport>() {
        transport.paused = false;
        transport.step_once = false;
    }

    let cat_pos = category_indices(spec.category)
        .iter()
        .position(|&i| i == clamped_index)
        .unwrap_or(0);

    #[cfg(feature = "kratu-jit")]
    {
        let mut next_handles = Vec::new();
        if let Some(srv) = world.get_resource::<AssetServer>() {
            for pre in spec.preload_paths {
                next_handles.push(srv.load::<KalpaModuleAsset>(*pre));
            }
            next_handles.push(srv.load::<KalpaModuleAsset>(spec.script_path));
        }
        if let Some(mut active) = world.get_resource_mut::<ActiveCartridge>() {
            active.index = clamped_index;
            active.browse_category = spec.category;
            active.page = cat_pos / SLOTS_PER_PAGE;
            active.handles = next_handles;
        }
        bevy::log::info!(
            target: "kalpa::arcade",
            example = spec.module_name,
            path = spec.script_path,
            "Switched example"
        );
    }

    #[cfg(not(feature = "kratu-jit"))]
    {
        if let Some(mut active) = world.get_resource_mut::<ActiveCartridge>() {
            active.index = clamped_index;
            active.browse_category = spec.category;
            active.page = cat_pos / SLOTS_PER_PAGE;
        }
        bevy::log::warn!(
            target: "kalpa::arcade",
            example = spec.module_name,
            "Selected example, but binary was built without `--features kratu-jit`"
        );
    }
}

fn reset_active_cartridge(world: &mut World) {
    let active_idx = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| a.index);
    let spec = &CARTRIDGES[active_idx.min(CARTRIDGES.len() - 1)];
    despawn_game_entities(world);
    if spec.needs_host_3d_cam {
        spawn_fallback_3d_stage(world);
    }
    if let Some(mut transport) = world.get_resource_mut::<SimTransport>() {
        transport.paused = false;
        transport.step_once = false;
    }
    #[cfg(feature = "kratu-jit")]
    {
        kalpa::runtime::reload_kratu_assets(world);
    }
    bevy::log::info!(
        target: "kalpa::arcade",
        example = spec.module_name,
        "Reset active example"
    );
}

// ============================================================================
// 5. Live Hot-Patch (F10), Disk Assets (F11), & LKG Rollback Demos
// ============================================================================

fn resolve_asset_path(world: &World, rel_path: &str) -> Option<PathBuf> {
    let assets_dir = world.get_resource::<ArcadePaths>()?.assets_dir.as_ref()?;
    Some(assets_dir.join(rel_path))
}

fn toggle_active_hotpatch(world: &mut World) {
    let active_idx = world
        .get_resource::<ActiveCartridge>()
        .map_or(DEFAULT_CARTRIDGE_INDEX, |a| {
            a.index.min(CARTRIDGES.len() - 1)
        });
    let spec = &CARTRIDGES[active_idx];
    if spec.hotpatch_from.is_empty() {
        bevy::log::info!(
            target: "kalpa::arcade",
            example = spec.module_name,
            "No F10 preset on this script — edit the .kratu file directly or test LKG rollback"
        );
        return;
    }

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
            example = spec.module_name,
            restored,
            "Restored original example script (Hot-Patch OFF)"
        );
        return;
    }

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
            "Failed to read example script for F10 hot-patch"
        );
        return;
    };

    if !source.contains(spec.hotpatch_from) {
        bevy::log::warn!(
            target: "kalpa::arcade",
            path = %script_path.display(),
            anchor = spec.hotpatch_from,
            "Hot-patch target line not found in script"
        );
        return;
    }

    let patched = source.replacen(spec.hotpatch_from, spec.hotpatch_to, 1);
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
        example = spec.module_name,
        patch = spec.hotpatch_label,
        "Applied F10 live hot-patch on disk"
    );
}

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
        example = spec.module_name,
        "Injected syntax error on disk — watch diagnostic log while LKG keeps running!"
    );
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_paths_exist_and_cli_selection_works() {
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
        for spec in &CARTRIDGES {
            assert!(
                assets.join(spec.script_path).is_file(),
                "missing script {}",
                spec.script_path
            );
            for pre in spec.preload_paths {
                assert!(assets.join(pre).is_file(), "missing preload {pre}");
            }
            if !spec.hotpatch_from.is_empty() {
                let src = fs::read_to_string(assets.join(spec.script_path)).expect("read script");
                assert!(
                    src.contains(spec.hotpatch_from),
                    "{} missing hotpatch anchor {}",
                    spec.script_path,
                    spec.hotpatch_from
                );
            }
        }

        assert_eq!(
            parse_cli_selection(["--example".to_owned(), "stress_par_swarm".to_owned()]),
            (18, false)
        );
        assert_eq!(
            parse_cli_selection(["--example=12_feathers".to_owned()]),
            (11, false)
        );
        assert_eq!(
            parse_cli_selection(["--list".to_owned()]),
            (DEFAULT_CARTRIDGE_INDEX, true)
        );
    }
}

#[cfg(all(test, feature = "profiling"))]
mod profiling_tests {
    use super::*;

    #[test]
    fn hotpath_profile_arcade_hud_frame() {
        let _guard = hotpath::HotpathGuardBuilder::new("arcade_hud_profile")
            .functions_limit(20)
            .build();
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, kalpa::runtime::KalpaPlugin::default()));
        app.init_resource::<ButtonInput<KeyCode>>();
        app.insert_resource(ActiveCartridge {
            index: DEFAULT_CARTRIDGE_INDEX,
            browse_category: ExampleCategory::Combined,
            page: 0,
            #[cfg(feature = "kratu-jit")]
            handles: Vec::new(),
        });
        app.init_resource::<HudVisibility>();
        app.init_resource::<DiskMutationGuard>();
        app.add_systems(
            Update,
            (
                drain_kalpa_logs,
                handle_arcade_hotkeys,
                sync_hud_visibility.after(handle_arcade_hotkeys),
                sync_browser_buttons,
                refresh_hud_status_text,
            ),
        );
        app.world_mut().spawn((Text::new(""), StatusTextRole::Lab));
        app.world_mut()
            .spawn((Text::new(""), StatusTextRole::Header));
        app.world_mut().spawn((Text::new(""), StatusTextRole::Log));
        app.world_mut()
            .spawn((Text::new(""), StatusTextRole::PageInfo));
        app.world_mut()
            .resource_mut::<LogRingBuffer>()
            .push(kalpa::runtime::LogEntry {
                level: kalpa::abi::LOG_LEVEL_INFO,
                target: "kalpa::arcade".to_owned(),
                message: "Loaded default example\nReady".to_owned(),
            });
        for _ in 0..120 {
            app.update();
        }
    }
}
