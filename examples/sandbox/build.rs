#![forbid(unsafe_code)]
//! Compile-time Kratu-to-Rust build script for `sandbox` parity tests.
//!
//! # Intent
//! Pre-transpile the orbit-cube script (`assets/scripts/cube.kratu`) and the combat-arena
//! fixture (`tests/fixtures/arena.kratu`) into standalone Bevy `0.20.1` Rust modules under
//! `$OUT_DIR` so `examples/sandbox/tests/parity.rs` can compile them directly and assert
//! tick-for-tick equivalence against live Cranelift JIT execution.
//!
//! # How It Delivers
//! 1. Registers `cargo:rerun-if-changed` paths for both `.kratu` scripts.
//! 2. Builds a [`HostSchema`] via [`host_schema`], runs `kratu::parse` ->
//!    `kratu::analyze` -> `kratu::transpile_rust` inside [`transpile_to`], and writes
//!    `orbit_cube.rs`, `combat_arena.rs`, and the `parity_mods.rs` include file into `$OUT_DIR`
//!    so both default-feature codegen checks (`assets_and_codegen.rs`) and `kratu-jit` parity
//!    tests/benchmarks can compile and verify the transpiled modules directly.
//!
//! # Constraints & Order of Operations
//! - Enforces `#![forbid(unsafe_code)]`.
//! - Field sizes, alignments, byte offsets, and `default_bytes` in [`host_schema`] must stay
//!   synchronized with `kalpa_sync` and `kalpa_runtime::build_host_schema`.
//!
//! # Outcomes
//! Exposes `mod orbit_cube_mod;` and `mod combat_arena_mod;` for
//! `include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"))`.
//!
//! # Examples
//!
//! ```text
//! cargo test -p sandbox --features kratu-jit --test parity
//! ```

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use kratu::mir::{MirField, MirType};
use kratu::{
    ExternParamMode, HostFieldSchema, HostFnSig, HostItemKind, HostSchema, HostTypeSchema,
};

/// Builds a [`MirField`] for struct-typed host return payloads in [`host_schema`].
fn mir_field(name: &str, ty: MirType, offset: u32) -> MirField {
    MirField {
        name: name.to_owned(),
        size: ty.size(),
        align: ty.align(),
        type_hash: ty.type_hash(),
        type_tag: ty.abi_field_tag().unwrap_or(0),
        ty,
        offset,
        is_padding: false,
    }
}

/// Builds a [`HostFieldSchema`] from a field name, [`MirType`], byte offset, and mutability flag.
fn field(name: &str, ty: MirType, offset: u32, readonly: bool) -> HostFieldSchema {
    HostFieldSchema {
        name: name.to_owned(),
        size: ty.size(),
        align: ty.align(),
        ty,
        offset,
        readonly,
    }
}

/// Writes little-endian `f32` defaults into `buf` starting at `offset`.
fn write_f32s(buf: &mut [u8], offset: usize, vals: &[f32]) {
    for (i, v) in vals.iter().enumerate() {
        buf[offset + i * 4..offset + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Constructs a [`HostTypeSchema`] entry with explicit layout metadata and `default_bytes`.
fn schema_type(
    name: &str,
    size: u32,
    align: u32,
    readonly: bool,
    fields: Vec<HostFieldSchema>,
    default_bytes: Vec<u8>,
) -> HostTypeSchema {
    HostTypeSchema {
        name: name.to_owned(),
        schema_hash: 0,
        size,
        align,
        readonly,
        fields,
        default_bytes,
        ..HostTypeSchema::default()
    }
}

/// Builds the host ECS [`HostSchema`] matching `kalpa_sync` and `kalpa_runtime` for build-time transpilation.
///
/// # Constraints & Order of Operations
/// Non-zero default payloads (identity `Transform` quaternion/scale, white `SurfaceParams`,
/// default `LightParams`, default `CameraParams`) are patched into `default_bytes` before
/// `kratu::analyze` embeds them into generated Rust `Default` / `spawn` initializers.
fn host_schema() -> HostSchema {
    let mut tf_def = vec![0u8; 48];
    write_f32s(&mut tf_def, 28, &[1.0, 1.0, 1.0, 1.0]);

    let mut sp_def = vec![0u8; 48];
    write_f32s(&mut sp_def, 0, &[1.0, 1.0, 1.0, 1.0]);
    write_f32s(&mut sp_def, 36, &[0.5]);

    let mut lp_def = vec![0u8; 28];
    write_f32s(&mut lp_def, 0, &[1.0, 1.0, 1.0, 1.0, 1000.0, 20.0]);
    lp_def[24] = 1;

    let mut cp_def = vec![0u8; 32];
    write_f32s(&mut cp_def, 0, &[0.05, 0.05, 0.07, 1.0, 45.0, 0.1, 1000.0]);
    cp_def[28] = 1;

    HostSchema {
        components: vec![
            schema_type(
                "Transform",
                48,
                16,
                false,
                vec![
                    field("translation", MirType::Vec3, 0, false),
                    field("rotation", MirType::Quat, 16, false),
                    field("scale", MirType::Vec3, 32, false),
                ],
                tf_def,
            ),
            schema_type("GlobalTransform", 64, 16, true, Vec::new(), vec![0u8; 64]),
            schema_type(
                "SurfaceParams",
                48,
                4,
                false,
                vec![
                    field("base_color", MirType::Vec4, 0, false),
                    field("emissive", MirType::Vec4, 16, false),
                    field("metallic", MirType::F32, 32, false),
                    field("roughness", MirType::F32, 36, false),
                    field("unlit", MirType::U8, 40, false),
                    field("alpha_mode", MirType::U8, 41, false),
                    field("cull_mode", MirType::U8, 42, false),
                    field("shader_defs", MirType::U32, 44, false),
                ],
                sp_def,
            ),
            schema_type(
                "ShaderUniforms",
                128,
                4,
                false,
                vec![field(
                    "params",
                    MirType::Array(Box::new(MirType::Vec4), 8),
                    0,
                    false,
                )],
                vec![0u8; 128],
            ),
            schema_type(
                "SurfaceAssets",
                792,
                4,
                false,
                vec![
                    field("vert_shader", MirType::InlineStr(128), 0, false),
                    field("frag_shader", MirType::InlineStr(128), 132, false),
                    field(
                        "tex_paths",
                        MirType::Array(Box::new(MirType::InlineStr(128)), 4),
                        264,
                        false,
                    ),
                ],
                vec![0u8; 792],
            ),
            schema_type(
                "MeshSource",
                152,
                4,
                false,
                vec![
                    field("kind", MirType::U8, 0, false),
                    HostFieldSchema {
                        name: "dims".to_owned(),
                        ty: MirType::Vec4,
                        offset: 4,
                        size: 16,
                        align: 4,
                        readonly: false,
                    },
                    field("path", MirType::InlineStr(128), 20, false),
                ],
                vec![0u8; 152],
            ),
            schema_type(
                "LightParams",
                28,
                4,
                false,
                vec![
                    HostFieldSchema {
                        name: "color".to_owned(),
                        ty: MirType::Vec4,
                        offset: 0,
                        size: 16,
                        align: 4,
                        readonly: false,
                    },
                    field("intensity", MirType::F32, 16, false),
                    field("range", MirType::F32, 20, false),
                    field("shadows_enabled", MirType::U8, 24, false),
                    field("kind", MirType::U8, 25, false),
                ],
                lp_def,
            ),
            schema_type(
                "CameraParams",
                32,
                4,
                false,
                vec![
                    HostFieldSchema {
                        name: "clear_color".to_owned(),
                        ty: MirType::Vec4,
                        offset: 0,
                        size: 16,
                        align: 4,
                        readonly: false,
                    },
                    field("fov_deg", MirType::F32, 16, false),
                    field("near", MirType::F32, 20, false),
                    field("far", MirType::F32, 24, false),
                    field("active", MirType::U8, 28, false),
                ],
                cp_def,
            ),
            schema_type(
                "EntityName",
                68,
                4,
                false,
                vec![field("value", MirType::InlineStr(64), 0, false)],
                vec![0u8; 68],
            ),
            schema_type(
                "DespawnOnExit",
                8,
                4,
                false,
                vec![
                    field("state", MirType::U32, 0, false),
                    field("variant", MirType::U32, 4, false),
                ],
                vec![0u8; 8],
            ),
            schema_type(
                "ChildOf",
                8,
                8,
                true,
                vec![field("parent", MirType::Entity, 0, true)],
                vec![0u8; 8],
            ),
            HostTypeSchema {
                name: "BodyCollider".to_owned(),
                kind: HostItemKind::Component,
                schema_hash: 0,
                size: 32,
                align: 4,
                readonly: false,
                fields: vec![
                    field("body_kind", MirType::U8, 0, false),
                    field("shape_kind", MirType::U8, 1, false),
                    field("sensor", MirType::U8, 2, false),
                    field("friction", MirType::F32, 4, false),
                    field("restitution", MirType::F32, 8, false),
                    field("dims", MirType::Vec4, 12, false),
                ],
                default_bytes: {
                    let mut b = vec![0u8; 32];
                    write_f32s(&mut b, 4, &[0.5, 0.0, 1.0, 1.0, 1.0, 0.0]);
                    b
                },
                rust_import_path: "kalpa_avian3d::BodyCollider".to_owned(),
                rust_plugin_path: Some("kalpa_avian3d::KalpaAvianPlugin".to_owned()),
                required_feature: Some("kalpa/avian3d".to_owned()),
                ..HostTypeSchema::default()
            },
            HostTypeSchema {
                name: "LinearVelocity".to_owned(),
                kind: HostItemKind::Component,
                schema_hash: 0,
                size: 12,
                align: 4,
                readonly: false,
                fields: vec![field("value", MirType::Vec3, 0, false)],
                default_bytes: vec![0u8; 12],
                rust_import_path: "avian3d::prelude::LinearVelocity".to_owned(),
                rust_plugin_path: Some("kalpa_avian3d::KalpaAvianPlugin".to_owned()),
                required_feature: Some("kalpa/avian3d".to_owned()),
                ..HostTypeSchema::default()
            },
            HostTypeSchema {
                name: "RayProbeHit".to_owned(),
                kind: HostItemKind::Component,
                schema_hash: 0,
                size: 24,
                align: 8,
                readonly: true,
                fields: vec![
                    field("entity", MirType::U64, 0, true),
                    field("toi", MirType::F32, 8, true),
                    field("normal", MirType::Vec3, 12, true),
                ],
                default_bytes: vec![0u8; 24],
                rust_import_path: "kalpa_avian3d::RayProbeHit".to_owned(),
                rust_plugin_path: Some("kalpa_avian3d::KalpaAvianPlugin".to_owned()),
                required_feature: Some("kalpa/avian3d".to_owned()),
                ..HostTypeSchema::default()
            },
        ],
        resources: vec![
            schema_type(
                "FrameTime",
                24,
                8,
                true,
                vec![
                    field("dt", MirType::F32, 0, true),
                    field("fixed_dt", MirType::F32, 4, true),
                    field("elapsed", MirType::F64, 8, true),
                    field("frame", MirType::U64, 16, true),
                ],
                vec![0u8; 24],
            ),
            schema_type(
                "InputSnapshot",
                96,
                8,
                true,
                vec![
                    field(
                        "keys_down",
                        MirType::Array(Box::new(MirType::U64), 4),
                        0,
                        true,
                    ),
                    field(
                        "keys_just_pressed",
                        MirType::Array(Box::new(MirType::U64), 4),
                        32,
                        true,
                    ),
                    field("mouse_buttons", MirType::U32, 64, true),
                    field("cursor_pos", MirType::Vec2, 72, true),
                    field("cursor_delta", MirType::Vec2, 80, true),
                    field("scroll_delta", MirType::Vec2, 88, true),
                ],
                vec![0u8; 96],
            ),
            schema_type(
                "TransformLayout",
                24,
                4,
                true,
                vec![
                    field("size", MirType::U32, 0, true),
                    field("align", MirType::U32, 4, true),
                    field("translation_offset", MirType::U32, 8, true),
                    field("rotation_offset", MirType::U32, 12, true),
                    field("scale_offset", MirType::U32, 16, true),
                    field("pad", MirType::U32, 20, true),
                ],
                vec![0u8; 24],
            ),
            HostTypeSchema {
                name: "SpatialWorld".to_owned(),
                kind: HostItemKind::OpaqueResource,
                schema_hash: 0,
                size: 0,
                align: 1,
                readonly: true,
                fields: Vec::new(),
                default_bytes: Vec::new(),
                rust_import_path: "kalpa_avian3d::SpatialWorld".to_owned(),
                rust_plugin_path: Some("kalpa_avian3d::KalpaAvianPlugin".to_owned()),
                required_feature: Some("kalpa/avian3d".to_owned()),
                ..HostTypeSchema::default()
            },
        ],
        events: Vec::new(),
        messages: vec![schema_type(
            "AppExit",
            1,
            1,
            false,
            vec![field("code", MirType::U8, 0, false)],
            vec![0u8],
        )],
        extern_fns: vec![
            HostFnSig {
                path: "math::quat_from_euler".to_owned(),
                symbol: "host_quat_from_euler".to_owned(),
                params: vec![MirType::Vec3],
                ret: MirType::Quat,
                ..HostFnSig::default()
            },
            HostFnSig {
                path: "noise::fbm3".to_owned(),
                symbol: "noise_fbm3".to_owned(),
                params: vec![MirType::Vec3, MirType::U32],
                ret: MirType::F32,
                ..HostFnSig::default()
            },
            HostFnSig {
                path: "avian::raycast".to_owned(),
                symbol: "avian_raycast".to_owned(),
                params: vec![
                    MirType::OpaqueResource("SpatialWorld".to_owned()),
                    MirType::Vec3,
                    MirType::Vec3,
                    MirType::F32,
                    MirType::Option(Box::new(MirType::Entity)),
                ],
                param_modes: vec![
                    ExternParamMode::Ref,
                    ExternParamMode::Value,
                    ExternParamMode::Value,
                    ExternParamMode::Value,
                    ExternParamMode::Value,
                ],
                ret: MirType::Struct {
                    name: "RayProbeHit".to_owned(),
                    size: 24,
                    align: 8,
                    fields: vec![
                        mir_field("entity", MirType::U64, 0),
                        mir_field("toi", MirType::F32, 8),
                        mir_field("normal", MirType::Vec3, 12),
                    ],
                },
                rust_import_path: Some("kalpa_avian3d::raycast".to_owned()),
                required_feature: Some("kalpa/avian3d".to_owned()),
            },
        ],
        extern_systems: vec!["host::sync_bounds".to_owned()],
        extern_sets: Vec::new(),
        disabled_catalog: Vec::new(),
    }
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

/// Build script entry point: emits Cargo watch directives and transpiles `cube.kratu`,
/// `arena.kratu`, `hologram_field.kratu`, and `semantics_matrix.kratu`.
fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=assets/scripts/cube.kratu");
    println!("cargo:rerun-if-changed=assets/scripts/arena_physics.kratu");
    println!("cargo:rerun-if-changed=tests/fixtures/arena.kratu");
    println!("cargo:rerun-if-changed=tests/fixtures/hologram_field.kratu");
    println!("cargo:rerun-if-changed=tests/fixtures/semantics_matrix.kratu");

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR")?);
    let schema = host_schema();

    let cube_out = out_dir.join("orbit_cube.rs");
    let arena_physics_out = out_dir.join("arena_physics.rs");
    let arena_out = out_dir.join("combat_arena.rs");
    let hologram_out = out_dir.join("hologram_field.rs");
    let hologram_wrapped_out = out_dir.join("hologram_field_wrapped.rs");
    let semantics_out = out_dir.join("semantics_matrix.rs");
    transpile_to(
        &manifest_dir.join("assets/scripts/cube.kratu"),
        &cube_out,
        &schema,
    )?;
    transpile_to(
        &manifest_dir.join("assets/scripts/arena_physics.kratu"),
        &arena_physics_out,
        &schema,
    )?;
    transpile_to(
        &manifest_dir.join("tests/fixtures/arena.kratu"),
        &arena_out,
        &schema,
    )?;
    transpile_to(
        &manifest_dir.join("tests/fixtures/hologram_field.kratu"),
        &hologram_out,
        &schema,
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

    transpile_to(
        &manifest_dir.join("tests/fixtures/semantics_matrix.kratu"),
        &semantics_out,
        &schema,
    )?;

    let mods = format!(
        "#[allow(unreachable_pub)]\n\
         #[path = {:?}]\n\
         mod orbit_cube_mod;\n\
         #[allow(unreachable_pub, clippy::derivable_impls, clippy::single_match, clippy::explicit_auto_deref)]\n\
         #[path = {:?}]\n\
         mod arena_physics_mod;\n\
         #[allow(unreachable_pub)]\n\
         #[path = {:?}]\n\
         mod combat_arena_mod;\n\
         #[allow(unreachable_pub)]\n\
         #[path = {:?}]\n\
         mod hologram_field_mod;\n\
         #[allow(unreachable_pub, clippy::zero_divided_by_zero, clippy::eq_op, clippy::collapsible_match, clippy::single_match)]\n\
         #[path = {:?}]\n\
         mod semantics_matrix_mod;\n",
        cube_out, arena_physics_out, arena_out, hologram_wrapped_out, semantics_out
    );
    fs::write(out_dir.join("parity_mods.rs"), mods)
        .map_err(|e| format!("write parity_mods.rs: {e}"))?;
    Ok(())
}
