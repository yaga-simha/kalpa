#![forbid(unsafe_code)]
//! Compile-time Kratu-to-Rust build script for `sandbox` codegen, parity tests, and benchmarks.
//!
//! # Intent
//! Pre-transpile every canonical `.kratu` example under `assets/scripts/{features,combined,stress}/`
//! as well as the self-contained fixtures under `tests/fixtures/` into standalone Bevy `0.20.1`
//! Rust modules under `$OUT_DIR`, emitting `parity_mods.rs` so `sandbox` tests and benchmarks can
//! compile them directly and assert tick-for-tick equivalence against live Cranelift JIT execution.
//!
//! # Constraints & Order of Operations
//! - Enforces `#![forbid(unsafe_code)]` and zero `.unwrap()` / `.expect()` / `panic!()`.
//! - Registers explicit `cargo:rerun-if-changed` directives for every `.kratu` script and
//!   `../../.kalpa/schema_manifest.json`.

use std::env;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use kratu::HostSchema;
use kratu::mir::{HostFnSig, MirType};

/// Script entry `(mod_name, rel_path, out_stem)` transpiled into `$OUT_DIR`.
struct TranspileSpec {
    mod_name: &'static str,
    rel_path: &'static str,
    out_stem: &'static str,
}

const FIXTURE_SPECS: &[TranspileSpec] = &[
    TranspileSpec {
        mod_name: "combat_arena_mod",
        rel_path: "tests/fixtures/arena.kratu",
        out_stem: "combat_arena",
    },
    TranspileSpec {
        mod_name: "semantics_matrix_mod",
        rel_path: "tests/fixtures/semantics_matrix.kratu",
        out_stem: "semantics_matrix",
    },
];

const EXAMPLE_SPECS: &[TranspileSpec] = &[
    // --- Features (15) ---
    TranspileSpec {
        mod_name: "features_01_ecs_queries_mod",
        rel_path: "assets/scripts/features/01_ecs_queries.kratu",
        out_stem: "features_01_ecs_queries",
    },
    TranspileSpec {
        mod_name: "features_02_prefabs_hierarchy_mod",
        rel_path: "assets/scripts/features/02_prefabs_hierarchy.kratu",
        out_stem: "features_02_prefabs_hierarchy",
    },
    TranspileSpec {
        mod_name: "features_03_states_fsm_mod",
        rel_path: "assets/scripts/features/03_states_fsm.kratu",
        out_stem: "features_03_states_fsm",
    },
    TranspileSpec {
        mod_name: "features_04_events_messages_mod",
        rel_path: "assets/scripts/features/04_events_messages.kratu",
        out_stem: "features_04_events_messages",
    },
    TranspileSpec {
        mod_name: "features_05_parallel_simd_mod",
        rel_path: "assets/scripts/features/05_parallel_simd.kratu",
        out_stem: "features_05_parallel_simd",
    },
    TranspileSpec {
        mod_name: "features_06_3d_pbr_camera_mod",
        rel_path: "assets/scripts/features/06_3d_pbr_camera.kratu",
        out_stem: "features_06_3d_pbr_camera",
    },
    TranspileSpec {
        mod_name: "features_07_custom_shaders_mod",
        rel_path: "assets/scripts/features/07_custom_shaders.kratu",
        out_stem: "features_07_custom_shaders",
    },
    TranspileSpec {
        mod_name: "features_08_2d_sprites_text_mod",
        rel_path: "assets/scripts/features/08_2d_sprites_text.kratu",
        out_stem: "features_08_2d_sprites_text",
    },
    TranspileSpec {
        mod_name: "features_09_audio_input_picking_mod",
        rel_path: "assets/scripts/features/09_audio_input_picking.kratu",
        out_stem: "features_09_audio_input_picking",
    },
    TranspileSpec {
        mod_name: "features_10_physics_avian3d_mod",
        rel_path: "assets/scripts/features/10_physics_avian3d.kratu",
        out_stem: "features_10_physics_avian3d",
    },
    TranspileSpec {
        mod_name: "features_11_ui_layout_mod",
        rel_path: "assets/scripts/features/11_ui_layout.kratu",
        out_stem: "features_11_ui_layout",
    },
    TranspileSpec {
        mod_name: "features_12_feathers_widgets_mod",
        rel_path: "assets/scripts/features/12_feathers_widgets.kratu",
        out_stem: "features_12_feathers_widgets",
    },
    TranspileSpec {
        mod_name: "features_13_modules_export_mod",
        rel_path: "assets/scripts/features/13_modules_export.kratu",
        out_stem: "features_13_modules_export",
    },
    TranspileSpec {
        mod_name: "features_13_modules_consumer_mod",
        rel_path: "assets/scripts/features/13_modules_consumer.kratu",
        out_stem: "features_13_modules_consumer",
    },
    TranspileSpec {
        mod_name: "features_14_gltf_animation_mod",
        rel_path: "assets/scripts/features/14_gltf_animation.kratu",
        out_stem: "features_14_gltf_animation",
    },
    // --- Combined (6) ---
    TranspileSpec {
        mod_name: "combined_physics_ui_sandbox_mod",
        rel_path: "assets/scripts/combined/physics_ui_sandbox.kratu",
        out_stem: "combined_physics_ui_sandbox",
    },
    TranspileSpec {
        mod_name: "combined_tactical_fsm_hud_mod",
        rel_path: "assets/scripts/combined/tactical_fsm_hud.kratu",
        out_stem: "combined_tactical_fsm_hud",
    },
    TranspileSpec {
        mod_name: "combined_arcade_2d_shader_audio_mod",
        rel_path: "assets/scripts/combined/arcade_2d_shader_audio.kratu",
        out_stem: "combined_arcade_2d_shader_audio",
    },
    TranspileSpec {
        mod_name: "combined_multi_module_world_core_mod",
        rel_path: "assets/scripts/combined/multi_module_world_core.kratu",
        out_stem: "combined_multi_module_world_core",
    },
    TranspileSpec {
        mod_name: "combined_multi_module_world_fx_mod",
        rel_path: "assets/scripts/combined/multi_module_world_fx.kratu",
        out_stem: "combined_multi_module_world_fx",
    },
    TranspileSpec {
        mod_name: "combined_multi_module_world_ui_mod",
        rel_path: "assets/scripts/combined/multi_module_world_ui.kratu",
        out_stem: "combined_multi_module_world_ui",
    },
    // --- Stress (7) ---
    TranspileSpec {
        mod_name: "stress_par_swarm_mod",
        rel_path: "assets/scripts/stress/stress_par_swarm.kratu",
        out_stem: "stress_par_swarm",
    },
    TranspileSpec {
        mod_name: "stress_cmd_churn_mod",
        rel_path: "assets/scripts/stress/stress_cmd_churn.kratu",
        out_stem: "stress_cmd_churn",
    },
    TranspileSpec {
        mod_name: "stress_observer_cascade_mod",
        rel_path: "assets/scripts/stress/stress_observer_cascade.kratu",
        out_stem: "stress_observer_cascade",
    },
    TranspileSpec {
        mod_name: "stress_material_sync_cow_mod",
        rel_path: "assets/scripts/stress/stress_material_sync_cow.kratu",
        out_stem: "stress_material_sync_cow",
    },
    TranspileSpec {
        mod_name: "stress_physics_queries_mod",
        rel_path: "assets/scripts/stress/stress_physics_queries.kratu",
        out_stem: "stress_physics_queries",
    },
    TranspileSpec {
        mod_name: "stress_compiler_mega_mod",
        rel_path: "assets/scripts/stress/stress_compiler_mega.kratu",
        out_stem: "stress_compiler_mega",
    },
    TranspileSpec {
        mod_name: "stress_hotreload_lifecycle_mod",
        rel_path: "assets/scripts/stress/stress_hotreload_lifecycle.kratu",
        out_stem: "stress_hotreload_lifecycle",
    },
];

/// Builds a [`HostSchema`] starting from `.kalpa/schema_manifest.json` and adding the test
/// fixture externs (`noise::fbm3`, `host::sync_bounds`) required by `hologram_field.kratu`.
fn hologram_fixture_schema(base: &HostSchema) -> HostSchema {
    let mut schema = base.clone();
    schema.extern_fns.push(HostFnSig {
        path: "noise::fbm3".to_owned(),
        symbol: "noise_fbm3".to_owned(),
        params: vec![MirType::Vec3, MirType::U32],
        ret: MirType::F32,
        ..HostFnSig::default()
    });
    schema.extern_systems.push("host::sync_bounds".to_owned());
    schema
}

/// Parses, semantically analyzes, and transpiles `src_path` (`.kratu`) into standalone Bevy Rust at `out_path`.
fn transpile_to(
    src_path: &Path,
    out_path: &Path,
    schema: &HostSchema,
) -> Result<(), Box<dyn Error>> {
    let src = fs::read_to_string(src_path)
        .map_err(|e| format!("failed to read {}: {e}", src_path.display()))?;
    let parsed = kratu::parse(&src);
    if !parsed.diagnostics.is_empty() {
        return Err(format!(
            "parse errors in {}: {:?}",
            src_path.display(),
            parsed.diagnostics
        )
        .into());
    }
    let mir = kratu::analyze(&parsed, schema)
        .map_err(|e| format!("analyze failed for {}: {e:#?}", src_path.display()))?;
    let rust = kratu::transpile_rust(&mir)
        .map_err(|e| format!("transpile_rust failed for {}: {e}", src_path.display()))?;
    fs::write(out_path, rust)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    Ok(())
}

/// Appends a `pub mod <name>` include directive for `out_path` into `mods`.
fn append_mod_decl(mods: &mut String, mod_name: &str, out_path: &Path) -> Result<(), Box<dyn Error>> {
    writeln!(
        mods,
        "#[allow(unreachable_pub, unused_imports, unused_variables, unused_mut, dead_code, \
         unused_braces, clippy::all)]\n\
         #[path = {:?}]\n\
         pub mod {mod_name};",
        out_path
    )?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR")?);

    let manifest_path = manifest_dir.join("../../.kalpa/schema_manifest.json");
    println!("cargo:rerun-if-changed={}", manifest_path.display());
    let manifest_schema = HostSchema::load_manifest(&manifest_path)
        .map_err(|e| format!("load {}: {e}", manifest_path.display()))?;
    let hologram_schema = hologram_fixture_schema(&manifest_schema);

    let mut mods = String::new();

    for spec in FIXTURE_SPECS.iter().chain(EXAMPLE_SPECS.iter()) {
        println!("cargo:rerun-if-changed={}", spec.rel_path);
        let src_path = manifest_dir.join(spec.rel_path);
        let out_path = out_dir.join(format!("{}.rs", spec.out_stem));
        transpile_to(&src_path, &out_path, &manifest_schema)?;
        append_mod_decl(&mut mods, spec.mod_name, &out_path)?;
    }

    // `tests/fixtures/hologram_field.kratu` uses a test-only `noise::fbm3` extern leaf.
    let hologram_rel = "tests/fixtures/hologram_field.kratu";
    println!("cargo:rerun-if-changed={hologram_rel}");
    let hologram_out = out_dir.join("hologram_field.rs");
    let hologram_wrapped_out = out_dir.join("hologram_field_wrapped.rs");
    transpile_to(
        &manifest_dir.join(hologram_rel),
        &hologram_out,
        &hologram_schema,
    )?;
    let hologram_raw = fs::read_to_string(&hologram_out)?;
    let mut inner_attrs = String::new();
    let mut rest_idx = 0usize;
    for line in hologram_raw.split_inclusive('\n') {
        if line.trim_start().starts_with("#![") || line.trim().is_empty() {
            inner_attrs.push_str(line);
            rest_idx += line.len();
        } else {
            break;
        }
    }
    let hologram_body = &hologram_raw[rest_idx..];
    let hologram_wrapped = format!(
        "{inner_attrs}\
         pub mod noise {{\n\
             pub fn fbm3(p: bevy::math::Vec3, octaves: u32) -> f32 {{\n\
                 (p.x + p.z) * 0.25 + (octaves as f32) * 0.05\n\
             }}\n\
         }}\n\
         {hologram_body}"
    );
    fs::write(&hologram_wrapped_out, hologram_wrapped)?;
    append_mod_decl(&mut mods, "hologram_field_mod", &hologram_wrapped_out)?;

    fs::write(out_dir.join("parity_mods.rs"), mods)
        .map_err(|e| format!("write parity_mods.rs: {e}"))?;
    Ok(())
}
