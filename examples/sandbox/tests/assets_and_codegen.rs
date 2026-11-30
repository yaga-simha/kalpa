#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Default-feature (no `kratu-jit` required) asset integrity and codegen hygiene checks for
//! `examples/sandbox`.

include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"));

use std::fs;
use std::path::{Path, PathBuf};

use bevy::MinimalPlugins;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::{Fixed, TimeUpdateStrategy};

/// PNG magic header (`\x89PNG\r\n\x1a\n`).
const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Expected `.wesl` shader filenames under `examples/sandbox/assets/shaders/`.
const EXPECTED_SHADERS: [&str; 8] = [
    "hologram.wesl",
    "live_fx.wesl",
    "neon_grid.wesl",
    "plasma_core.wesl",
    "retro_crt_bg.wesl",
    "sprite_2d.wesl",
    "toon_rim.wesl",
    "ui_badge.wesl",
];

/// Every transpiled `.rs` module emitted by `examples/sandbox/build.rs` into `$OUT_DIR`.
const TRANSPILED_MODULES: [(&str, &str); 31] = [
    ("combat_arena.rs", include_str!(concat!(env!("OUT_DIR"), "/combat_arena.rs"))),
    ("hologram_field.rs", include_str!(concat!(env!("OUT_DIR"), "/hologram_field.rs"))),
    ("semantics_matrix.rs", include_str!(concat!(env!("OUT_DIR"), "/semantics_matrix.rs"))),
    ("features_01_ecs_queries.rs", include_str!(concat!(env!("OUT_DIR"), "/features_01_ecs_queries.rs"))),
    ("features_02_prefabs_hierarchy.rs", include_str!(concat!(env!("OUT_DIR"), "/features_02_prefabs_hierarchy.rs"))),
    ("features_03_states_fsm.rs", include_str!(concat!(env!("OUT_DIR"), "/features_03_states_fsm.rs"))),
    ("features_04_events_messages.rs", include_str!(concat!(env!("OUT_DIR"), "/features_04_events_messages.rs"))),
    ("features_05_parallel_simd.rs", include_str!(concat!(env!("OUT_DIR"), "/features_05_parallel_simd.rs"))),
    ("features_06_3d_pbr_camera.rs", include_str!(concat!(env!("OUT_DIR"), "/features_06_3d_pbr_camera.rs"))),
    ("features_07_custom_shaders.rs", include_str!(concat!(env!("OUT_DIR"), "/features_07_custom_shaders.rs"))),
    ("features_08_2d_sprites_text.rs", include_str!(concat!(env!("OUT_DIR"), "/features_08_2d_sprites_text.rs"))),
    ("features_09_audio_input_picking.rs", include_str!(concat!(env!("OUT_DIR"), "/features_09_audio_input_picking.rs"))),
    ("features_10_physics_avian3d.rs", include_str!(concat!(env!("OUT_DIR"), "/features_10_physics_avian3d.rs"))),
    ("features_11_ui_layout.rs", include_str!(concat!(env!("OUT_DIR"), "/features_11_ui_layout.rs"))),
    ("features_12_feathers_widgets.rs", include_str!(concat!(env!("OUT_DIR"), "/features_12_feathers_widgets.rs"))),
    ("features_13_modules_export.rs", include_str!(concat!(env!("OUT_DIR"), "/features_13_modules_export.rs"))),
    ("features_13_modules_consumer.rs", include_str!(concat!(env!("OUT_DIR"), "/features_13_modules_consumer.rs"))),
    ("features_14_gltf_animation.rs", include_str!(concat!(env!("OUT_DIR"), "/features_14_gltf_animation.rs"))),
    ("combined_physics_ui_sandbox.rs", include_str!(concat!(env!("OUT_DIR"), "/combined_physics_ui_sandbox.rs"))),
    ("combined_tactical_fsm_hud.rs", include_str!(concat!(env!("OUT_DIR"), "/combined_tactical_fsm_hud.rs"))),
    ("combined_arcade_2d_shader_audio.rs", include_str!(concat!(env!("OUT_DIR"), "/combined_arcade_2d_shader_audio.rs"))),
    ("combined_multi_module_world_core.rs", include_str!(concat!(env!("OUT_DIR"), "/combined_multi_module_world_core.rs"))),
    ("combined_multi_module_world_fx.rs", include_str!(concat!(env!("OUT_DIR"), "/combined_multi_module_world_fx.rs"))),
    ("combined_multi_module_world_ui.rs", include_str!(concat!(env!("OUT_DIR"), "/combined_multi_module_world_ui.rs"))),
    ("stress_par_swarm.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_par_swarm.rs"))),
    ("stress_cmd_churn.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_cmd_churn.rs"))),
    ("stress_observer_cascade.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_observer_cascade.rs"))),
    ("stress_material_sync_cow.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_material_sync_cow.rs"))),
    ("stress_physics_queries.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_physics_queries.rs"))),
    ("stress_compiler_mega.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_compiler_mega.rs"))),
    ("stress_hotreload_lifecycle.rs", include_str!(concat!(env!("OUT_DIR"), "/stress_hotreload_lifecycle.rs"))),
];

fn sandbox_assets_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}

fn collect_files_recursive(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_files_recursive(&path, ext, out);
        } else if path.extension().is_some_and(|e| e == ext) {
            out.push(path);
        }
    }
}

fn strip_line_comments(src: &str) -> String {
    src.lines()
        .map(|line| match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn all_png_textures_have_valid_magic_and_nonzero_ihdr_dimensions() {
    let tex_dir = sandbox_assets_dir().join("textures");
    assert!(
        tex_dir.is_dir(),
        "missing textures dir at {}",
        tex_dir.display()
    );

    let mut pngs = Vec::new();
    collect_files_recursive(&tex_dir, "png", &mut pngs);
    pngs.sort();

    assert!(
        pngs.len() >= 15,
        "expected at least 15 PNG textures under {}, found {}",
        tex_dir.display(),
        pngs.len()
    );

    for path in pngs {
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert!(
            bytes.len() >= 24,
            "PNG {} is too short ({} bytes) for header + IHDR",
            path.display(),
            bytes.len()
        );
        assert!(
            bytes.starts_with(&PNG_MAGIC),
            "PNG {} has invalid PNG magic header",
            path.display()
        );
        let ihdr_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        assert_eq!(
            ihdr_len,
            13,
            "PNG {} IHDR chunk length must be 13, got {ihdr_len}",
            path.display()
        );
        assert_eq!(
            &bytes[12..16],
            b"IHDR",
            "PNG {} first chunk must be IHDR",
            path.display()
        );
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        assert!(
            width > 0 && height > 0,
            "PNG {} has zero IHDR dimensions ({width}x{height})",
            path.display()
        );
    }
}

#[test]
fn all_wesl_shaders_exist_and_use_bevy_020_material_bind_group() {
    let shaders_dir = sandbox_assets_dir().join("shaders");
    assert!(
        shaders_dir.is_dir(),
        "missing shaders dir at {}",
        shaders_dir.display()
    );

    for expected in EXPECTED_SHADERS {
        let p = shaders_dir.join(expected);
        assert!(
            p.is_file(),
            "missing expected .wesl shader at {}",
            p.display()
        );
    }

    let mut wesl_files = Vec::new();
    collect_files_recursive(&shaders_dir, "wesl", &mut wesl_files);
    wesl_files.sort();
    assert!(
        wesl_files.len() >= EXPECTED_SHADERS.len(),
        "expected at least {} .wesl shaders, found {}",
        EXPECTED_SHADERS.len(),
        wesl_files.len()
    );

    for path in wesl_files {
        let raw =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let code = strip_line_comments(&raw);
        assert!(
            !code.contains("@group(2)"),
            "{} must never hardcode @group(2)",
            path.display()
        );
        assert!(
            !code.contains("#{MATERIAL_BIND_GROUP}"),
            "{} must never use legacy #{{MATERIAL_BIND_GROUP}}",
            path.display()
        );
        if code.contains("bevy_ui_render::ui_vertex_output") {
            assert!(
                code.contains("@group(1)"),
                "{} UI material shader must bind via @group(1)",
                path.display()
            );
        } else {
            assert!(
                code.contains("@group(constants::MATERIAL_BIND_GROUP)"),
                "{} must bind via @group(constants::MATERIAL_BIND_GROUP)",
                path.display()
            );
            assert!(
                !code.contains("bevy_pbr::forward_io")
                    && !code.contains("bevy_pbr::mesh_view_bindings"),
                "{} must use Bevy 0.20 `bevy_pbr::render::*` import paths",
                path.display()
            );
            assert!(
                code.contains("bevy_pbr::render::forward_io"),
                "{} must import `bevy_pbr::render::forward_io`",
                path.display()
            );
        }
    }
}

#[test]
fn canonical_example_catalog_files_exist_with_no_legacy_scripts() {
    let scripts_dir = sandbox_assets_dir().join("scripts");
    assert!(!scripts_dir.join("cube.kratu").exists());
    assert!(!scripts_dir.join("arena_physics.kratu").exists());
    assert!(!scripts_dir.join("feathers_gallery.kratu").exists());
    assert!(!scripts_dir.join("games").exists());

    let mut on_disk = Vec::new();
    collect_files_recursive(&scripts_dir, "kratu", &mut on_disk);
    assert_eq!(
        on_disk.len(),
        28,
        "expected 28 canonical .kratu files (15 features + 6 combined + 7 stress), found {}",
        on_disk.len()
    );
}

#[test]
fn build_rs_transpiled_modules_are_standalone_and_unsafe_free() {
    for (label, rust) in TRANSPILED_MODULES {
        assert!(
            rust.starts_with("#![forbid(unsafe_code)]"),
            "{label} must begin with #![forbid(unsafe_code)]"
        );
        assert!(
            rust.contains("use bevy::prelude::*;"),
            "{label} must import `bevy::prelude::*`"
        );

        let body = rust
            .strip_prefix("#![forbid(unsafe_code)]")
            .expect("prefix checked above")
            .replace("r#unsafe", "");

        for forbidden in [
            "kalpa_runtime",
            "unsafe",
            "CmdBuf",
            ".probe(",
            "debug::gizmo_",
        ] {
            assert!(
                !body.contains(forbidden),
                "{label} must not reference `{forbidden}`"
            );
        }
    }

    let (_, ecs_rust) = TRANSPILED_MODULES
        .iter()
        .find(|(name, _)| *name == "features_01_ecs_queries.rs")
        .expect("ecs queries rust");
    let (_, arena_rust) = TRANSPILED_MODULES
        .iter()
        .find(|(name, _)| *name == "combat_arena.rs")
        .expect("arena rust");
    assert!(ecs_rust.contains("use kalpa_sync::{KalpaSyncPlugin,"));
    assert!(!arena_rust.contains("kalpa_sync"));
}

#[test]
fn build_rs_transpiled_plugins_boot_and_step_without_kratu_jit() {
    let mut ecs_app = App::new();
    ecs_app.add_plugins((
        MinimalPlugins,
        StatesPlugin,
        features_01_ecs_queries_mod::FeaturesEcsQueriesPlugin,
    ));
    ecs_app.insert_resource(Time::<Fixed>::from_hz(60.0));
    ecs_app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    for _ in 0..5 {
        ecs_app.update();
    }
    let mover_count = ecs_app
        .world_mut()
        .query_filtered::<Entity, With<features_01_ecs_queries_mod::Mover>>()
        .iter(ecs_app.world())
        .count();
    assert_eq!(mover_count, 4);

    let mut arena_app = App::new();
    arena_app.add_plugins((
        MinimalPlugins,
        StatesPlugin,
        combat_arena_mod::DemoArenaPlugin,
    ));
    arena_app.init_resource::<ButtonInput<KeyCode>>();
    arena_app.init_resource::<ButtonInput<MouseButton>>();
    arena_app.insert_resource(Time::<Fixed>::from_hz(60.0));
    arena_app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    arena_app.update();
    assert_eq!(
        arena_app
            .world()
            .resource::<State<combat_arena_mod::MatchState>>()
            .get(),
        &combat_arena_mod::MatchState::Ready
    );
    arena_app
        .world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Enter);
    arena_app.update();
    {
        let mut keys = arena_app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.release(KeyCode::Enter);
        keys.clear();
    }
    arena_app.update();
    assert_eq!(
        arena_app
            .world()
            .resource::<State<combat_arena_mod::MatchState>>()
            .get(),
        &combat_arena_mod::MatchState::Active
    );
}
