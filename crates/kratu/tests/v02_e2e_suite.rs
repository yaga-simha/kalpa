#![forbid(unsafe_code)]
//! Opaque-box Kratu v0.2 E2E compiler pipeline test suite (Tiers 1–4 across F1–F11).
//!
//! Exercises `parse`, `sema::analyze_with_warnings`, `jit::compile_jit_with_clif` (with CLIF
//! trap/libc auditing), `compile_wasm` (with Wasm 2.0 `dylink.0`/export verification and optional
//! Node V8 validation), `transpile_rust` (with forbidden-token, `#![forbid(unsafe_code)]`, and
//! `rustfmt --edition 2024 --check` verification), `format_kratu` idempotence, and `lint_kratu`.

mod common;

use std::sync::atomic::{AtomicU64, Ordering};

use common::{
    COMBAT_ARENA_SCRIPT, CUBE_SANDBOX_SCRIPT, HOLOGRAM_FIELD_SCRIPT, HostSymTable,
    assert_clif_clean, assert_has_diag_code, verify_query_sync,
};
use kratu::fmt::check_formatted;
use kratu::jit::compile_jit_with_clif;
use kratu::lint::LintConfig;
use kratu::sema::analyze_with_warnings;
use kratu::{
    Diagnostic, HostSchema, MirModule, Severity, compile_wasm, format_kratu, lint_kratu, parse,
    transpile_rust,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Runs the full Kratu v0.2 compiler pipeline on a clean module:
/// `parse` -> `analyze_with_warnings` (0 warnings) -> `verify_query_sync` ->
/// `compile_jit_with_clif` + CLIF audit -> `compile_wasm` (+ optional V8 check) ->
/// `transpile_rust` (+ forbidden-token + `rustfmt` check) -> `format_kratu` idempotence ->
/// `lint_kratu` (0 errors, 0 warnings).
fn assert_full_pipeline_clean(label: &str, src: &str) -> (MirModule, String) {
    assert_full_pipeline_with_schema(label, src, &HostSchema::standard(), true)
}

fn assert_full_pipeline_with_schema(
    label: &str,
    src: &str,
    schema: &HostSchema,
    require_lint_clean: bool,
) -> (MirModule, String) {
    let parsed = parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "[{label}] parse diagnostics:\n{:#?}",
        parsed.diagnostics
    );

    let (mir, warnings) = analyze_with_warnings(&parsed, schema)
        .unwrap_or_else(|e| panic!("[{label}] sema failed:\n{e:#?}"));
    assert!(
        warnings.is_empty(),
        "[{label}] unexpected sema warnings:\n{warnings:#?}"
    );
    verify_query_sync(&mir);

    let syms = HostSymTable::standard();
    let (_compiled, clif) = compile_jit_with_clif(&mir, syms.as_slice())
        .unwrap_or_else(|e| panic!("[{label}] compile_jit_with_clif failed: {e}"));
    assert_clif_clean(&clif);

    let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("[{label}] compile_wasm failed: {e}"));
    assert_wasm_valid(label, &wasm.wasm_bytes);

    let rust =
        transpile_rust(&mir).unwrap_or_else(|e| panic!("[{label}] transpile_rust failed: {e}"));
    assert_transpiled_rust_clean(label, &rust);

    let formatted =
        format_kratu(src).unwrap_or_else(|e| panic!("[{label}] format_kratu failed:\n{e:#?}"));
    let is_idempotent = check_formatted(&formatted)
        .unwrap_or_else(|e| panic!("[{label}] check_formatted failed:\n{e:#?}"));
    assert!(
        is_idempotent,
        "[{label}] format_kratu output is not idempotent:\n{formatted}"
    );

    if require_lint_clean {
        let report = lint_kratu(src, schema, &LintConfig::default());
        assert_eq!(
            report.error_count, 0,
            "[{label}] lint_kratu errors:\n{:#?}",
            report.diagnostics
        );
        assert_eq!(
            report.warning_count, 0,
            "[{label}] lint_kratu warnings:\n{:#?}",
            report.diagnostics
        );
    }

    (mir, rust)
}

fn assert_wasm_valid(label: &str, wasm: &[u8]) {
    assert!(wasm.len() >= 8, "[{label}] wasm too short");
    assert_eq!(
        &wasm[..8],
        b"\0asm\x01\0\0\0",
        "[{label}] invalid Wasm magic/version"
    );

    let mut pos = 8usize;
    let mut exports = Vec::new();
    let mut has_dylink = false;
    let mut has_code = false;

    while pos < wasm.len() {
        let sec_id = wasm[pos];
        pos += 1;
        let sec_len = read_uleb128(wasm, &mut pos) as usize;
        assert!(pos + sec_len <= wasm.len(), "[{label}] wasm section OOB");
        let payload = &wasm[pos..pos + sec_len];
        pos += sec_len;

        if sec_id == 0 {
            let mut sp = 0usize;
            if read_wasm_str(payload, &mut sp) == "dylink.0" {
                has_dylink = true;
            }
        } else if sec_id == 7 {
            let mut sp = 0usize;
            let count = read_uleb128(payload, &mut sp);
            for _ in 0..count {
                let name = read_wasm_str(payload, &mut sp);
                sp += 1; // kind
                let _idx = read_uleb128(payload, &mut sp);
                exports.push(name);
            }
        } else if sec_id == 10 {
            let mut sp = 0usize;
            let count = read_uleb128(payload, &mut sp);
            has_code = count >= 1;
        }
    }
    assert_eq!(pos, wasm.len(), "[{label}] wasm trailing bytes");
    assert!(has_dylink, "[{label}] missing dylink.0 section");
    assert!(has_code, "[{label}] missing wasm code section");
    assert!(
        exports.iter().any(|e| e == "kalpa_module_init"),
        "[{label}] missing kalpa_module_init export in {exports:?}"
    );
    assert!(
        exports.iter().any(|e| e == "__wasm_apply_data_relocs"),
        "[{label}] missing __wasm_apply_data_relocs export in {exports:?}"
    );

    if let Ok(status) = std::process::Command::new("node").arg("--version").output()
        && status.status.success()
    {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let safe_label: String = label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let tmp = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "kratu_v02_{}_{}_{}.wasm",
            std::process::id(),
            seq,
            safe_label
        ));
        std::fs::write(&tmp, wasm).expect("write temp wasm");
        let out = std::process::Command::new("node")
            .args([
                "-e",
                "new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));",
            ])
            .arg(&tmp)
            .output()
            .expect("invoke node");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "[{label}] V8 WebAssembly.Module rejected module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn read_uleb128(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        res |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return res;
        }
        shift += 7;
    }
}

fn read_wasm_str(bytes: &[u8], pos: &mut usize) -> String {
    let len = read_uleb128(bytes, pos) as usize;
    let s = std::str::from_utf8(&bytes[*pos..*pos + len]).expect("utf8 wasm str");
    *pos += len;
    s.to_owned()
}

fn assert_transpiled_rust_clean(label: &str, rust: &str) {
    assert!(
        rust.starts_with("#![forbid(unsafe_code)]"),
        "[{label}] missing #![forbid(unsafe_code)]"
    );
    assert!(
        rust.contains("use bevy::prelude::*;"),
        "[{label}] missing `use bevy::prelude::*;`"
    );
    for forbidden in [
        "kalpa_runtime",
        "CmdBuf",
        "MaterialExtension",
        ".probe(",
        "gizmo_",
        "__kratu_",
        "KratuQ",
        "__obs_",
    ] {
        assert!(
            !rust.contains(forbidden),
            "[{label}] forbidden token `{forbidden}` in transpiled Rust:\n{rust}"
        );
    }
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    if let Ok(mut child) = Command::new("rustfmt")
        .args(["--edition", "2024", "--check", "--color=never"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(rust.as_bytes());
        }
        let out = child.wait_with_output().expect("wait rustfmt");
        assert!(
            out.status.success(),
            "[{label}] rustfmt --check failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Asserts that `src` fails either parsing or semantic analysis with non-empty `Severity::Error`
/// diagnostics, and returns all collected error diagnostics.
fn expect_compile_error(label: &str, src: &str) -> Vec<Diagnostic> {
    let parsed = parse(src);
    if !parsed.diagnostics.is_empty() {
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error),
            "[{label}] expected Severity::Error parse diagnostic, got:\n{:#?}",
            parsed.diagnostics
        );
        return parsed.diagnostics;
    }
    let errs = analyze_with_warnings(&parsed, &HostSchema::standard())
        .expect_err(&format!("[{label}] expected compile error, but succeeded"));
    assert!(
        errs.iter().any(|d| d.severity == Severity::Error),
        "[{label}] expected Severity::Error diagnostic, got:\n{errs:#?}"
    );
    errs
}

/// Asserts that `src` parses cleanly and fails semantic analysis with exact diagnostic `code`.
fn expect_sema_error_code(label: &str, src: &str, code: &str) -> Vec<Diagnostic> {
    let parsed = parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "[{label}] unexpected parse diagnostics before sema `{code}`:\n{:#?}",
        parsed.diagnostics
    );
    let errs = analyze_with_warnings(&parsed, &HostSchema::standard())
        .expect_err(&format!("[{label}] expected sema error `{code}`, got Ok"));
    assert_has_diag_code!(errs, code, "label={label}");
    errs
}

// ============================================================================
// TIER 1: HAPPY-PATH FUNCTIONAL TESTS (F1..F11, >= 5 per feature -> 61 tests)
// ============================================================================

// --- F1: `use kalpa::prelude;` (6 tests) ---

#[test]
fn t1_f01_01_prelude_standard_components_resources_messages_fn() {
    let src = r#"
module test::f01_01;
use kalpa::prelude;

state MatchState { @default Active, Done }

sys setup_all {
    spawn {
        EntityName("cam"),
        DespawnOnExit(MatchState::Active),
        Transform { translation: vec3(0.0, 2.0, 5.0), rotation: math::quat_from_euler(vec3(0.0, 0.5, 0.0)) },
        CameraParams { fov_deg: 60.0 },
        LightParams { intensity: 1500.0 },
        MeshSource { kind: 1, dims: vec4::ONE },
        SurfaceParams { base_color: vec4(0.2, 0.8, 1.0, 1.0) },
        ShaderUniforms { params: [vec4::ONE; 8] },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    };
}

sys tick_all(time: &FrameTime, input: &InputSnapshot, layout: &TransformLayout) {
    if time.dt >= 0.0 && layout.size == 48_u32 {
        query(gt: &GlobalTransform, ch: ?&ChildOf).for_each(|c| {
            let _t = c.gt.translation();
            if let Some(rel) = c.ch {
                let _p = rel.parent;
            }
        });
    }
    if input.just_pressed(Key::Escape) {
        send(AppExit { code: 0_u8 });
    }
}

schedule Startup { setup_all }
schedule Update { tick_all }
"#;
    assert_full_pipeline_clean("t1_f01_01", src);
}

#[test]
fn t1_f01_02_prelude_coexists_with_explicit_extern() {
    let src = r#"
module test::f01_02;
extern resource FrameTime;
use kalpa::prelude;
extern component Transform, SurfaceParams;

sys move_box(time: &FrameTime) {
    let dt = time.fixed_dt;
    query(tf: &mut Transform, surf: &mut SurfaceParams).update(|c| {
        c.tf.translation.x += dt;
        c.surf.metallic = 0.5;
    });
}

schedule FixedUpdate { move_box }
"#;
    let (mir, _rust) = assert_full_pipeline_clean("t1_f01_02", src);
    let tf_count = mir
        .components
        .iter()
        .filter(|c| c.name == "Transform")
        .count();
    let ft_count = mir
        .resources
        .iter()
        .filter(|r| r.name == "FrameTime")
        .count();
    assert_eq!(tf_count, 1, "Transform must merge idempotently");
    assert_eq!(ft_count, 1, "FrameTime must merge idempotently");
}

#[test]
fn t1_f01_03_prelude_alongside_file_use_import() {
    let src = r#"
module test::f01_03;
use kalpa::prelude;
use helper::math_utils;

sys spawn_item {
    spawn {
        EntityName("prelude_and_use"),
        Transform { translation: vec3(1.0, 0.0, 0.0) },
    };
}

schedule Startup { spawn_item }
"#;
    let (mir, _rust) = assert_full_pipeline_clean("t1_f01_03", src);
    assert!(mir.imports.iter().any(|i| i == "helper::math_utils"));
}

#[test]
fn t1_f01_04_prelude_unused_items_emit_no_w0102() {
    let src = r#"
module test::f01_04;
use kalpa::prelude;

sys nudge {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.y += 1.0;
    });
}

schedule Update { nudge }
"#;
    assert_full_pipeline_clean("t1_f01_04", src);
}

#[test]
fn t1_f01_05_prelude_transpile_rust_valid_imports_no_crate_prelude() {
    let src = r#"
module test::f01_05;
use kalpa::prelude;

sys spin(time: &FrameTime) {
    let dt = time.dt;
    query(tf: &mut Transform, surf: &mut SurfaceParams).update(|c| {
        c.tf.rotation = math::quat_from_euler(vec3(0.0, dt, 0.0));
        c.surf.roughness = 0.25;
    });
}

schedule Update { spin }
"#;
    let (_mir, rust) = assert_full_pipeline_clean("t1_f01_05", src);
    assert!(
        !rust.contains("kalpa::prelude"),
        "transpiled Rust must not emit broken `kalpa::prelude` use:\n{rust}"
    );
    assert!(rust.contains("use kalpa_sync::"));
}

#[test]
fn t1_f01_06_prelude_duplicate_use_idempotent() {
    let src = r#"
module test::f01_06;
use kalpa::prelude;
use kalpa::prelude;

sys pulse {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.z += 0.5;
    });
}

schedule Update { pulse }
"#;
    let (mir, _rust) = assert_full_pipeline_clean("t1_f01_06", src);
    assert_eq!(
        mir.components
            .iter()
            .filter(|c| c.name == "Transform")
            .count(),
        1
    );
}

// --- F2: `Option<&T>` / `Option<&mut T>` + `.is_some()` / `.is_none()` (6 tests) ---

#[test]
fn t1_f02_01_opt_query_is_some_is_none_absent_vs_present() {
    let src = r#"
module test::f02_01;

component Hp { v: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { Hp { v: 10.0 }, Shield { pts: 5.0 } };
    spawn { Hp { v: 10.0 } };
}

sys check_opt {
    query(hp: &mut Hp, sh: Option<&Shield>).update(|c| {
        if c.sh.is_some() {
            c.hp.v += 1.0;
        }
        if c.sh.is_none() {
            c.hp.v += 100.0;
        }
    });
    query(hp: &mut Hp, sh: ?&Shield).update(|c| {
        if c.sh.is_some() {
            c.hp.v += 2.0;
        } else if c.sh.is_none() {
            c.hp.v += 200.0;
        }
    });
}

schedule Startup { setup }
schedule Update { check_opt }
"#;
    assert_full_pipeline_clean("t1_f02_01", src);
}

#[test]
fn t1_f02_02_opt_mut_query_syntax_and_predicates() {
    let src = r#"
module test::f02_02;

component Hp { v: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { Hp { v: 10.0 }, Shield { pts: 5.0 } };
    spawn { Hp { v: 10.0 } };
}

sys drain_shield {
    query(hp: &mut Hp, sh: Option<&mut Shield>)
        .filter(|c| c.sh.is_some())
        .update(|c| {
            if let Some(s) = c.sh {
                s.pts -= 2.0;
            }
            c.hp.v += 1.0;
        });
}

schedule Startup { setup }
schedule Update { drain_shield }
"#;
    assert_full_pipeline_clean("t1_f02_02", src);
}

#[test]
fn t1_f02_03_opt_query_is_none_in_fsm_transition() {
    let src = r#"
module test::f02_03;

component Brain { ready: bool = true }
@sparse component Shield { pts: f32 = 10.0 }

fsm Boss for entity query(ai: &mut Brain, sh: Option<&Shield>) {
    @default Shielded,
    Exposed,
    transition Shielded -> Exposed when |c| c.sh.is_none() && c.ai.ready;
}

sys setup {
    spawn { Boss::Shielded, Brain {}, Shield {} };
}

schedule Startup { setup }
schedule FixedUpdate { Boss }
"#;
    assert_full_pipeline_clean("t1_f02_03", src);
}

#[test]
fn t1_f02_04_opt_stored_niche_layouts_is_some_is_none() {
    let src = r#"
module test::f02_04;

enum Tier { @default Low = 0, High = 1 }

component Bundle {
    ent: Option<Entity> = None,
    flag: Option<bool> = None,
    tier: Option<Tier> = None,
    pos: Option<vec3> = None,
}

resource Tally {
    some_cnt: u32 = 0,
    none_cnt: u32 = 0,
}

sys setup {
    spawn {
        Bundle {
            ent: None,
            flag: Some(false),
            tier: Some(Tier::High),
            pos: Some(vec3(1.0, 2.0, 3.0)),
        },
    };
}

sys inspect_options(tally: &mut Tally) {
    query(e: Entity, b: &Bundle).for_each(|c| {
        if c.b.ent.is_none() { tally.none_cnt += 1_u32; }
        if c.b.flag.is_some() { tally.some_cnt += 1_u32; }
        if c.b.tier.is_some() { tally.some_cnt += 1_u32; }
        if c.b.pos.is_some() { tally.some_cnt += 1_u32; }
        let e_opt: Option<Entity> = Some(c.e);
        if e_opt.is_some() {
            let _chosen = c.b.pos.unwrap_or(vec3::ZERO);
        }
    });
}

schedule Startup { setup }
schedule Update { inspect_options }
"#;
    assert_full_pipeline_clean("t1_f02_04", src);
}

#[test]
fn t1_f02_05_opt_query_sparse_component_is_some() {
    let src = r#"
module test::f02_05;

@sparse component Mark { v: u32 = 7 }
resource Counter { hits: u32 = 0 }

sys setup {
    spawn { Mark { v: 7 } };
}

sys count_marked(cnt: &mut Counter) {
    query(m: Option<&Mark>).for_each(|c| {
        if c.m.is_some() {
            cnt.hits += 1_u32;
        }
    });
}

schedule Startup { setup }
schedule Update { count_marked }
"#;
    assert_full_pipeline_clean("t1_f02_05", src);
}

#[test]
fn t1_f02_06_opt_query_is_some_in_any_and_count() {
    let src = r#"
module test::f02_06;

component Base { id: u32 = 0 }
component Shield { pts: f32 = 1.0 }
resource Report { has_any: bool = false, missing: u32 = 0 }

sys setup {
    spawn { Base { id: 1_u32 }, Shield {} };
    spawn { Base { id: 2_u32 } };
}

sys summarize(rep: &mut Report) {
    rep.has_any = query(sh: Option<&Shield>).with<Base>().any(|c| c.sh.is_some());
    rep.missing = query(sh: Option<&Shield>).with<Base>().filter(|c| c.sh.is_none()).count() as u32;
}

schedule Startup { setup }
schedule Update { summarize }
"#;
    assert_full_pipeline_clean("t1_f02_06", src);
}

// --- F3: Sparse Fixed-Array Initialization (5 tests) ---

#[test]
fn t1_f03_01_sparse_array_shader_uniforms_and_surface_assets() {
    let src = r#"
module test::f03_01;
use kalpa::prelude;

sys setup_fx {
    spawn {
        EntityName("fx_quad"),
        ShaderUniforms {
            params: [0: vec4(1.0, 2.0, 3.0, 4.0), 2: vec4(5.0, 6.0, 7.0, 8.0), ..],
        },
        SurfaceAssets {
            frag_shader: "shaders/hologram.wesl",
            tex_paths: [0: "a.png", 3: "d.png", ..],
        },
    };
}

schedule Startup { setup_fx }
"#;
    assert_full_pipeline_clean("t1_f03_01", src);
}

#[test]
fn t1_f03_02_sparse_array_out_of_order_and_single_entry() {
    let src = r#"
module test::f03_02;

resource Out { sum: u32 = 0, tail: f32 = 0.0 }

sys compute(out: &mut Out) {
    let arr: [u32; 5] = [4: 99_u32, 1: 11_u32, ..];
    let one: [f32; 3] = [2: 3.5, ..];
    out.sum = arr[0] + arr[1] + arr[4];
    out.tail = one[0] + one[2];
}

schedule Update { compute }
"#;
    assert_full_pipeline_clean("t1_f03_02", src);
}

#[test]
fn t1_f03_03_sparse_array_struct_and_quat_default_fill() {
    let src = r#"
module test::f03_03;

struct Item { hp: f32 = 42.0, active: bool = true }
resource Out { hp0: f32 = 0.0, w1: f32 = 0.0 }

sys verify_defaults(out: &mut Out) {
    let items: [Item; 3] = [1: Item { hp: 10.0 }, ..];
    let qs: [quat; 2] = [0: quat(0.0, 1.0, 0.0, 0.0), ..];
    if items[0].active {
        out.hp0 = items[0].hp;
    }
    out.w1 = qs[1].w;
}

schedule Update { verify_defaults }
"#;
    assert_full_pipeline_clean("t1_f03_03", src);
}

#[test]
fn t1_f03_04_sparse_array_in_const_and_component_default() {
    let src = r#"
module test::f03_04;

const WEIGHTS: [f32; 4] = [0: 1.0, 3: 0.5, ..];
component Slots { vals: [u32; 4] = [2: 7_u32, ..] }

sys setup {
    spawn { Slots {} };
}

sys read_slots {
    query(s: &Slots).for_each(|c| {
        let _sum = (c.s.vals[2] as f32) + WEIGHTS[3];
    });
}

schedule Startup { setup }
schedule Update { read_slots }
"#;
    assert_full_pipeline_clean("t1_f03_04", src);
}

#[test]
fn t1_f03_05_sparse_array_const_index_expression() {
    let src = r#"
module test::f03_05;

const IDX: u32 = 2_u32;
resource Out { v: i32 = 0 }

sys read_const_idx(out: &mut Out) {
    let a: [i32; 4] = [IDX: 55, ..];
    let all_def: [i32; 3] = [..];
    out.v = a[2] + a[0] + all_def[1];
}

schedule Update { read_const_idx }
"#;
    assert_full_pipeline_clean("t1_f03_05", src);
}

// --- F4: Bidirectional Integer Literal Inference (6 tests) ---

#[test]
fn t1_f04_01_int_infer_compound_assign_and_arith() {
    let src = r#"
module test::f04_01;

resource Stats { hits: u32 = 0, delta: i16 = 0, mask: u8 = 1 }

sys step_stats(stats: &mut Stats) {
    stats.hits += 1;
    stats.delta -= 5;
    stats.mask <<= 2;
    let x: u32 = stats.hits - 1;
    let y = 10 + stats.hits;
    if y > x {
        stats.hits += 0;
    }
}

schedule Update { step_stats }
"#;
    assert_full_pipeline_clean("t1_f04_01", src);
}

#[test]
fn t1_f04_02_int_infer_spawn_batch_and_for_ranges() {
    let src = r#"
module test::f04_02;

tag Unit;
resource Acc { sum_u32: u32 = 0, sum_u16: u16 = 0 }

sys spawn_many(acc: &mut Acc) {
    let count: u32 = 4;
    spawn_batch(0..count, |i| {
        Unit,
    });
    let n: u32 = 3;
    for j in 0..n {
        acc.sum_u32 += j;
    }
    let lim: u16 = 2;
    for k in 0..=lim {
        acc.sum_u16 += k;
    }
}

sys count_units {
    let _c = query(e: Entity).with<Unit>().count();
}

schedule Startup { spawn_many }
schedule Update { count_units }
"#;
    assert_full_pipeline_clean("t1_f04_02", src);
}

#[test]
fn t1_f04_03_int_infer_if_and_match_arms() {
    let src = r#"
module test::f04_03;

resource Out { count: u32 = 0, pts: u16 = 0 }

sys eval_arms(out: &mut Out) {
    let flag = out.count == 0;
    let count: u32 = if flag { 3 } else { 1 };
    let tier: u8 = 1;
    let pts: u16 = match tier {
        0 => 10,
        1 => 25,
        _ => 50,
    };
    out.count = count;
    out.pts = pts;
}

schedule Update { eval_arms }
"#;
    assert_full_pipeline_clean("t1_f04_03", src);
}

#[test]
fn t1_f04_04_int_infer_struct_fields_and_fn_args() {
    let src = r#"
module test::f04_04;

component SmallData { byte_val: u8 = 0, small: i8 = 0 }

fn scale_u8(v: u8, mul: u8) -> u8 {
    v * mul
}

sys setup {
    let scaled = scale_u8(3, 4);
    spawn { SmallData { byte_val: scaled + 188, small: -5 } };
}

sys read_it {
    let _n = query(d: &SmallData).count();
}

schedule Startup { setup }
schedule Update { read_it }
"#;
    assert_full_pipeline_clean("t1_f04_04", src);
}

#[test]
fn t1_f04_05_int_infer_comparison_with_typed_var() {
    let src = r#"
module test::f04_05;

resource Flag { ok: bool = false }

sys cmp_vars(flag: &mut Flag) {
    let a: u64 = 10;
    let b: u8 = 250;
    if a > 5 && 3 < a && a != 0 && b == 250 {
        flag.ok = true;
    }
}

schedule Update { cmp_vars }
"#;
    assert_full_pipeline_clean("t1_f04_05", src);
}

#[test]
fn t1_f04_06_int_infer_let_binding_from_later_or_rhs() {
    let src = r#"
module test::f04_06;

resource Out { val: u16 = 0, byte_sum: u8 = 0 }

sys infer_chain(out: &mut Out) {
    let a: u16 = 7;
    let b = a + 3;
    let c: u16 = b * 2;
    let deferred = 1;
    let _as_u32: u32 = deferred;
    let arr: [u8; 3] = [1, 2, 250];
    out.val = c;
    out.byte_sum = arr[0] + arr[1] + arr[2];
}

schedule Update { infer_chain }
"#;
    assert_full_pipeline_clean("t1_f04_06", src);
}

// --- F5: Destructured Query Closures `|(a, b)|` (6 tests) ---

#[test]
fn t1_f05_01_destruct_update_and_for_each_multi_term() {
    let src = r#"
module test::f05_01;
use kalpa::prelude;

component Vel { v: vec3 = vec3(1.0, 0.0, 0.0) }
resource Sum { x: f32 = 0.0 }

sys setup {
    spawn { Transform {}, Vel {} };
}

sys step(sum: &mut Sum) {
    query(e: Entity, tf: &mut Transform, vel: &Vel).update(|(e, tf, vel)| {
        let _id = e;
        tf.translation += vel.v;
    });
    query(e: Entity, tf: &Transform, vel: &Vel).for_each(|(_, tf, _)| {
        sum.x += tf.translation.x;
    });
}

schedule Startup { setup }
schedule Update { step }
"#;
    assert_full_pipeline_clean("t1_f05_01", src);
}

#[test]
fn t1_f05_02_destruct_filter_any_trigger_send() {
    let src = r#"
module test::f05_02;

component Hp { cur: f32 = 10.0 }
tag Active;
event Pulse { val: f32 }
message Score { pts: i32 }
resource Out { any_ok: bool = false, msg_total: i32 = 0 }

sys setup {
    spawn { Hp { cur: 12.0 }, Active };
}

sys run_chain(out: &mut Out) {
    out.any_ok = query(hp: &Hp, e: Entity)
        .with<Active>()
        .filter(|(hp, _)| hp.cur > 0.0)
        .any(|(_, _)| true);

    let _t = query(hp: &Hp, e: Entity)
        .filter(|(hp, _)| hp.cur > 5.0)
        .trigger(|(hp, _)| Pulse { val: hp.cur });

    let _s = query(hp: &Hp, e: Entity)
        .send(|(hp, _)| Score { pts: hp.cur as i32 });
}

sys read_msgs(out: &mut Out) {
    out.msg_total += messages<Score>().reduce(0, |acc, m| acc + m.pts);
}

on Pulse(ev) {
    info!("pulse {}", ev.val);
}

schedule Startup { setup }
schedule Update { chain Loop { run_chain, read_msgs } }
"#;
    assert_full_pipeline_clean("t1_f05_02", src);
}

#[test]
fn t1_f05_03_destruct_reduce_query() {
    let src = r#"
module test::f05_03;

component PartA { x: i32 = 3 }
component PartB { y: i32 = 4 }
resource Totals { one: i32 = 0, two: i32 = 0 }

sys setup {
    spawn { PartA {}, PartB {} };
    spawn { PartA { x: 5 }, PartB { y: 6 } };
}

sys sum_parts(tot: &mut Totals) {
    tot.one = query(a: &PartA).reduce(0, |acc, (a,)| acc + a.x);
    tot.two = query(a: &PartA, b: &PartB).reduce(0, |acc, (a, b)| acc + a.x + b.y);
}

schedule Startup { setup }
schedule Update { sum_parts }
"#;
    assert_full_pipeline_clean("t1_f05_03", src);
}

#[test]
fn t1_f05_04_destruct_wildcards_and_single_term() {
    let src = r#"
module test::f05_04;
use kalpa::prelude;

component CompA { v: f32 = 1.0 }
component CompB { v: f32 = 2.0 }

sys setup {
    spawn { Transform {}, CompA {}, CompB {} };
}

sys move_all {
    query(tf: &mut Transform, a: &CompA, b: &CompB).update(|(tf, _, _)| {
        tf.translation.y += 1.0;
    });
    query(tf: &mut Transform).update(|(tf)| {
        tf.translation.x += 2.0;
    });
    query(tf: &mut Transform).update(|(tf,)| {
        tf.translation.z += 3.0;
    });
}

schedule Startup { setup }
schedule Update { move_all }
"#;
    assert_full_pipeline_clean("t1_f05_04", src);
}

#[test]
fn t1_f05_05_destruct_with_optional_col_and_if_let() {
    let src = r#"
module test::f05_05;

component Hp { cur: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { Hp {}, Shield {} };
    spawn { Hp {} };
}

sys tick_dmg {
    query(hp: &mut Hp, sh: ?&mut Shield).update(|(hp, sh)| {
        if sh.is_some() {
            if let Some(s) = sh {
                s.pts -= 1.0;
            }
        } else {
            hp.cur -= 1.0;
        }
    });
}

schedule Startup { setup }
schedule Update { tick_dmg }
"#;
    assert_full_pipeline_clean("t1_f05_05", src);
}

#[test]
fn t1_f05_06_destruct_in_fsm_when_and_do() {
    let src = r#"
module test::f05_06;
use kalpa::prelude;

component Brain { ready: bool = true, timer: f32 = 0.0 }

fsm Ai for entity require(Transform) query(tf: &mut Transform, ai: &mut Brain) {
    @default Idle,
    Active,
    transition Idle -> Active
        when |(tf, ai)| ai.ready && tf.translation.x > 0.0
        do |(_, ai)| { ai.timer = 1.0; };
}

sys setup {
    spawn { Ai::Idle, Transform { translation: vec3(2.0, 0.0, 0.0) }, Brain {} };
}

schedule Startup { setup }
schedule FixedUpdate { Ai }
"#;
    assert_full_pipeline_clean("t1_f05_06", src);
}

// --- F6: `single(...)` + `let Some(...) = ... else` + Tuple Pattern Destructuring (6 tests) ---

#[test]
fn t1_f06_01_single_exact_one_match_happy_path() {
    let src = r#"
module test::f06_01;
use kalpa::prelude;

tag BossTag;
resource BossCache { x: f32 = 0.0, hits: u32 = 0 }

sys setup {
    spawn { BossTag, Transform { translation: vec3(3.0, 0.0, 0.0) } };
}

sys track_boss(cache: &mut BossCache) {
    let Some((b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<BossTag>() else {
        return;
    };
    let _id = b_ent;
    cache.x = b_tf.translation.x;
    cache.hits += 1_u32;
}

schedule Startup { setup }
schedule Update { track_boss }
"#;
    assert_full_pipeline_clean("t1_f06_01", src);
}

#[test]
fn t1_f06_02_single_zero_matches_runs_else() {
    let src = r#"
module test::f06_02;
use kalpa::prelude;

tag BossTag;
resource Probe { missed: u32 = 0, hit: u32 = 0 }

sys check_boss(probe: &mut Probe) {
    let Some((_b_ent, _b_tf)) = single(e: Entity, tf: &Transform).with<BossTag>() else {
        probe.missed += 1_u32;
        return;
    };
    probe.hit += 1_u32;
}

schedule Update { check_boss }
"#;
    assert_full_pipeline_clean("t1_f06_02", src);
}

#[test]
fn t1_f06_03_single_multiple_matches_returns_none() {
    let src = r#"
module test::f06_03;
use kalpa::prelude;

tag BossTag;
resource Probe { ambiguous: u32 = 0, hit: u32 = 0 }

sys setup {
    spawn { BossTag, Transform {} };
    spawn { BossTag, Transform {} };
}

sys check_boss(probe: &mut Probe) {
    let Some((_, _)) = single(e: Entity, tf: &Transform).with<BossTag>() else {
        probe.ambiguous += 1_u32;
        return;
    };
    probe.hit += 1_u32;
}

schedule Startup { setup }
schedule Update { check_boss }
"#;
    assert_full_pipeline_clean("t1_f06_03", src);
}

#[test]
fn t1_f06_04_single_one_term_if_let_and_match() {
    let src = r#"
module test::f06_04;
use kalpa::prelude;

component Pos { x: f32 = 2.0 }
tag Dead;
resource Out { if_hits: u32 = 0, match_hits: u32 = 0 }

sys setup {
    spawn { EntityName("hero"), Pos { x: 7.0 } };
}

sys inspect(out: &mut Out) {
    if let Some(p) = single(p: &Pos).named("hero") {
        if p.x > 0.0 {
            out.if_hits += 1_u32;
        }
    }
    match single(e: Entity, p: &Pos).without<Dead>() {
        Some((_e, p)) => {
            if p.x > 0.0 {
                out.match_hits += 1_u32;
            }
        }
        None => {}
    }
}

schedule Startup { setup }
schedule Update { inspect }
"#;
    assert_full_pipeline_clean("t1_f06_04", src);
}

#[test]
fn t1_f06_05_single_with_wildcard_in_tuple_pattern() {
    let src = r#"
module test::f06_05;
use kalpa::prelude;

tag Hero;
resource Out { y: f32 = 0.0 }

sys setup {
    spawn { Hero, Transform { translation: vec3(0.0, 9.0, 0.0) } };
}

sys read_hero(out: &mut Out) {
    let Some((_, tf)) = single(e: Entity, tf: &Transform).with<Hero>() else {
        return;
    };
    out.y = tf.translation.y;
}

schedule Startup { setup }
schedule Update { read_hero }
"#;
    assert_full_pipeline_clean("t1_f06_05", src);
}

#[test]
fn t1_f06_06_single_in_system_with_subsequent_query() {
    let src = r#"
module test::f06_06;
use kalpa::prelude;

tag Boss, Bolt;
entity event Hit { dmg: f32 }
resource Stats { hits: u32 = 0 }

sys setup {
    spawn { Boss, Transform { translation: vec3::ZERO } };
    spawn { Bolt, Transform { translation: vec3(0.5, 0.0, 0.0) } };
}

sys resolve_bolts {
    let Some((b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<Boss>() else {
        return;
    };
    query(e: Entity, tf: &Transform).with<Bolt>().for_each(|(e, tf)| {
        if length(tf.translation - b_tf.translation) < 1.5 {
            trigger(b_ent, Hit { dmg: 10.0 });
            despawn(e);
        }
    });
}

on Hit(ev, _target: Entity, stats: &mut Stats) {
    if ev.dmg > 0.0 {
        stats.hits += 1_u32;
    }
}

schedule Startup { setup }
schedule Update { resolve_bolts }
"#;
    assert_full_pipeline_clean("t1_f06_06", src);
}

// --- F7: Compile-time `prefab` Templates + `..Name(args...)` (6 tests) ---

#[test]
fn t1_f07_01_prefab_basic_spawn_and_field_override() {
    let src = r#"
module test::f07_01;
use kalpa::prelude;

tag HomingTag;
component Proj require(Transform) { vel: vec3 = vec3::ZERO, dmg: f32 = 10.0, life: f32 = 1.5 }

prefab Projectile(pos: vec3, vel: vec3, dmg: f32) {
    Transform { translation: pos },
    Proj { vel: vel, dmg: dmg, life: 1.5 },
    SurfaceParams { unlit: 1_u8 },
}

sys setup {
    spawn {
        EntityName("salvo_bolt"),
        ..Projectile(vec3(1.0, 2.0, 3.0), vec3::X, 25.0),
        Proj { life: 4.0 },
        HomingTag,
    };
}

sys check_spawned {
    let _n = query(p: &Proj).with<HomingTag>().count();
}

schedule Startup { setup }
schedule Update { check_spawned }
"#;
    let (_mir, rust) = assert_full_pipeline_clean("t1_f07_01", src);
    assert!(
        !rust.contains("bevy_scene") && !rust.contains("bsn!"),
        "transpile_rust must graduate prefabs cleanly without bevy_scene/bsn!:\n{rust}"
    );
}

#[test]
fn t1_f07_02_prefab_in_spawn_batch_and_query_spawn() {
    let src = r#"
module test::f07_02;
use kalpa::prelude;

tag Spawner;
component Proj require(Transform) { vel: vec3 = vec3::Z, dmg: f32 = 10.0 }

prefab Bolt(pos: vec3, dmg: f32) {
    Transform { translation: pos },
    Proj { vel: vec3::Z, dmg: dmg },
}

sys setup {
    spawn { Spawner, Transform { translation: vec3(0.0, 1.0, 0.0) } };
    spawn_batch(0_u32..4_u32, |i| {
        ..Bolt(vec3(i as f32, 0.0, 0.0), 10.0),
        EntityName("bolt"),
    });
}

sys emit_from_spawner {
    query(tf: &Transform).with<Spawner>().spawn(|c| {
        ..Bolt(c.tf.translation, 20.0),
    });
}

schedule Startup { setup }
schedule Update { emit_from_spawner }
"#;
    assert_full_pipeline_clean("t1_f07_02", src);
}

#[test]
fn t1_f07_03_prefab_with_children_hierarchy() {
    let src = r#"
module test::f07_03;
use kalpa::prelude;

prefab Turret(pos: vec3) {
    EntityName("turret"),
    Transform { translation: pos },
    children [
        spawn {
            EntityName("barrel"),
            Transform { translation: vec3(0.0, 1.0, 0.0) },
        },
    ],
}

sys setup {
    spawn { ..Turret(vec3(5.0, 0.0, 0.0)) };
}

schedule Startup { setup }
"#;
    assert_full_pipeline_clean("t1_f07_03", src);
}

#[test]
fn t1_f07_04_prefab_nested_composition() {
    let src = r#"
module test::f07_04;
use kalpa::prelude;

tag BossTag;
component Health { cur: f32 = 100.0, max: f32 = 100.0 }

prefab BaseActor(hp: f32) {
    Health { cur: hp, max: hp },
    Transform {},
}

prefab BossActor(pos: vec3) {
    ..BaseActor(500.0),
    Transform { translation: pos },
    BossTag,
}

sys setup {
    spawn { EntityName("boss"), ..BossActor(vec3(0.0, 2.0, 0.0)) };
}

sys poll_boss {
    let _n = query(h: &Health).with<BossTag>().count();
}

schedule Startup { setup }
schedule Update { poll_boss }
"#;
    assert_full_pipeline_clean("t1_f07_04", src);
}

#[test]
fn t1_f07_05_prefab_zero_param_and_field_shorthand() {
    let src = r#"
module test::f07_05;
use kalpa::prelude;

tag MarkerTag;
component Info { code: u32 = 0 }

prefab Marker() {
    MarkerTag,
    Info { code: 7_u32 },
}

prefab Mover(translation: vec3) {
    Transform { translation },
}

sys setup {
    spawn { ..Marker(), ..Mover(vec3(1.0, 0.0, 0.0)) };
}

sys check_marker {
    let _n = query(i: &Info).with<MarkerTag>().count();
}

schedule Startup { setup }
schedule Update { check_marker }
"#;
    assert_full_pipeline_clean("t1_f07_05", src);
}

#[test]
fn t1_f07_06_prefab_with_despawn_on_exit_and_fsm() {
    let src = r#"
module test::f07_06;
use kalpa::prelude;

state Match { @default Active, End }

fsm Ai for entity {
    @default Idle,
    Alert,
    transition Idle -> Alert when false;
}

prefab Raider(pos: vec3) {
    DespawnOnExit(Match::Active),
    Ai::Idle,
    Transform { translation: pos },
}

sys spawn_raiders {
    spawn { EntityName("raider_one"), ..Raider(vec3(2.0, 0.0, 0.0)) };
}

schedule OnEnter(Match::Active) { spawn_raiders }
schedule FixedUpdate { Ai }
"#;
    assert_full_pipeline_clean("t1_f07_06", src);
}

// --- F8: Composable `when` Conditions (5 tests) ---

#[test]
fn t1_f08_01_when_logical_or_two_states() {
    let src = r#"
module test::f08_01;

state Match { @default Playing, Victory, Defeat }
resource Counter { end_ticks: u32 = 0 }

sys on_end(cnt: &mut Counter) {
    cnt.end_ticks += 1_u32;
}

schedule Update when in_state(Match::Victory) || in_state(Match::Defeat) {
    on_end,
}
"#;
    assert_full_pipeline_clean("t1_f08_01", src);
}

#[test]
fn t1_f08_02_when_logical_and_and_not() {
    let src = r#"
module test::f08_02;

state AppState { @default Menu, Playing }
state SubPause { @default Running, Paused }
resource Counter { ticks: u32 = 0 }

sys step(cnt: &mut Counter) {
    cnt.ticks += 1_u32;
}

schedule FixedUpdate when in_state(AppState::Playing) && !in_state(SubPause::Paused) {
    step,
}
"#;
    assert_full_pipeline_clean("t1_f08_02", src);
}

#[test]
fn t1_f08_03_when_parenthesized_precedence() {
    let src = r#"
module test::f08_03;

state S { @default A, B, C }
state Mode { @default Free, Locked }
resource Out { a: u32 = 0, b: u32 = 0 }

sys run_a(out: &mut Out) { out.a += 1_u32; }
sys run_b(out: &mut Out) { out.b += 1_u32; }

schedule Update when (in_state(S::A) || in_state(S::B)) && !in_state(Mode::Locked) {
    run_a,
}

schedule FixedUpdate when in_state(S::A) || !in_state(Mode::Locked) && in_state(S::B) {
    run_b,
}
"#;
    assert_full_pipeline_clean("t1_f08_03", src);
}

#[test]
fn t1_f08_04_when_nested_set_chain_and_system_combining() {
    let src = r#"
module test::f08_04;

state A { @default Off, On }
state B { @default Idle, Ready, Bonus }
state C { @default Loud, Muted }
resource Out { a: u32 = 0, b: u32 = 0 }

sys tick_a(out: &mut Out) { out.a += 1_u32; }
sys tick_b(out: &mut Out) { out.b += 1_u32; }

schedule Update when in_state(A::On) {
    set Logic when in_state(B::Ready) || in_state(B::Bonus) {
        tick_a,
        tick_b when !in_state(C::Muted),
    }
}
"#;
    assert_full_pipeline_clean("t1_f08_04", src);
}

#[test]
fn t1_f08_05_when_single_in_state_fast_path_preserved() {
    let src = r#"
module test::f08_05;

state Match { @default Menu, Playing }
resource Out { ticks: u32 = 0 }

sys tick(out: &mut Out) { out.ticks += 1_u32; }

schedule Update when in_state(Match::Playing) {
    tick,
}
"#;
    let (mir, rust) = assert_full_pipeline_clean("t1_f08_05", src);
    assert!(
        mir.schedules.iter().any(|s| s.when_state.is_some()),
        "single `when in_state(S::V)` must preserve MirScheduleEntry::when_state fast path"
    );
    assert!(rust.contains("in_state("));
}

// --- F9: `@immutable` Component Attribute (5 tests) ---

#[test]
fn t1_f09_01_immutable_component_spawn_and_read_query() {
    let src = r#"
module test::f09_01;

@immutable component Stats { power: u32 = 10, crit: f32 = 0.25 }
resource Sum { power: u32 = 0 }

sys setup {
    spawn { Stats { power: 25_u32 } };
}

sys read_stats(sum: &mut Sum) {
    query(s: &Stats).for_each(|c| {
        sum.power += c.s.power;
    });
}

schedule Startup { setup }
schedule Update { read_stats }
"#;
    let (_mir, rust) = assert_full_pipeline_clean("t1_f09_01", src);
    assert!(
        rust.contains("#[component(immutable)]"),
        "expected #[component(immutable)] in:\n{rust}"
    );
}

#[test]
fn t1_f09_02_immutable_component_insert_overwrite_and_remove() {
    let src = r#"
module test::f09_02;

@immutable component Stats { power: u32 = 10 }
tag Upgrade, Clear;

sys setup {
    spawn { Stats { power: 10_u32 }, Upgrade };
}

sys mutate_via_commands {
    query(e: Entity, s: &Stats).with<Upgrade>().for_each(|c| {
        if c.s.power < 99_u32 {
            insert(c.e, { Stats { power: 99_u32 } });
        }
    });
    query(e: Entity).with<Clear>().for_each(|c| {
        remove<Stats>(c.e);
    });
}

schedule Startup { setup }
schedule Update { mutate_via_commands }
"#;
    assert_full_pipeline_clean("t1_f09_02", src);
}

#[test]
fn t1_f09_03_immutable_component_with_sparse_no_pad_and_require() {
    let src = r#"
module test::f09_03;
use kalpa::prelude;

@meta(group: "cards")
@immutable
@sparse
@no_pad
component Card require(Transform) {
    id: u32 = 1,
    cost: u32 = 2,
}

sys setup {
    spawn { Card { id: 42_u32, cost: 3_u32 }, Transform {} };
}

sys count_cards {
    let _n = query(c: &Card, tf: &Transform).count();
}

schedule Startup { setup }
schedule Update { count_cards }
"#;
    let (_mir, rust) = assert_full_pipeline_clean("t1_f09_03", src);
    assert!(rust.contains("#[component(immutable)]"));
    assert!(rust.contains("#[require(Transform)]"));
}

#[test]
fn t1_f09_04_immutable_component_transpile_emits_bevy_attr() {
    let src = r#"
module test::f09_04;

@immutable component Config { seed: u64 = 42 }

sys setup {
    spawn { Config { seed: 77_u64 } };
}

sys read_cfg {
    let _n = query(c: &Config).count();
}

schedule Startup { setup }
schedule Update { read_cfg }
"#;
    let (_mir, rust) = assert_full_pipeline_clean("t1_f09_04", src);
    assert!(
        rust.contains("#[component(immutable)]"),
        "expected #[component(immutable)] on Config:\n{rust}"
    );
}

#[test]
fn t1_f09_05_immutable_component_optional_read_and_single() {
    let src = r#"
module test::f09_05;

@immutable component Stats { power: u32 = 10 }
resource Out { p: u32 = 0, opt_cnt: u32 = 0 }

sys setup {
    spawn { Stats { power: 55_u32 } };
}

sys inspect(out: &mut Out) {
    out.opt_cnt = query(s: Option<&Stats>).filter(|c| c.s.is_some()).count() as u32;
    let Some(s) = single(s: &Stats) else {
        return;
    };
    out.p = s.power;
}

schedule Startup { setup }
schedule Update { inspect }
"#;
    assert_full_pipeline_clean("t1_f09_05", src);
}

// --- F10: Self-Contained `fsm` Behavior (`on_enter`, `tick`, `on_exit`) (5 tests) ---

#[test]
fn t1_f10_01_fsm_tick_runs_per_state_every_frame() {
    let src = r#"
module test::f10_01;
use kalpa::prelude;

component Data { ticks: u32 = 0 }

fsm Mover for entity require(Transform) query(tf: &mut Transform, d: &mut Data) {
    @default Patrol {
        tick |(tf, d)| {
            tf.translation.x += 1.0;
            d.ticks += 1_u32;
        }
    },
    Idle,
    transition Patrol -> Idle when |(_, d)| d.ticks >= 10_u32;
}

sys setup {
    spawn { Mover::Patrol, Transform {}, Data {} };
    spawn { Mover::Idle, Transform {}, Data {} };
}

schedule Startup { setup }
schedule FixedUpdate { Mover }
"#;
    assert_full_pipeline_clean("t1_f10_01", src);
}

#[test]
fn t1_f10_02_fsm_on_enter_and_on_exit_transition_order() {
    let src = r#"
module test::f10_02;

component Trace { seq: u32 = 0, go: bool = false }

fsm SequenceFsm for entity query(log: &mut Trace) {
    @default StateA {
        tick |(log)| {
            log.seq = log.seq * 10_u32 + 1_u32;
        }
        on_exit |(log)| {
            log.seq = log.seq * 10_u32 + 2_u32;
        }
    },
    StateB {
        on_enter |(log)| {
            log.seq = log.seq * 10_u32 + 3_u32;
        }
        tick |(log)| {
            log.seq = log.seq * 10_u32 + 4_u32;
        }
    },
    transition StateA -> StateB
        when |(log)| log.go
        do |(log)| {
            log.seq = log.seq * 10_u32 + 9_u32;
        };
}

sys setup {
    spawn { SequenceFsm::StateA, Trace { seq: 0_u32, go: true } };
}

schedule Startup { setup }
schedule FixedUpdate { SequenceFsm }
"#;
    assert_full_pipeline_clean("t1_f10_02", src);
}

#[test]
fn t1_f10_03_fsm_mixed_plain_and_self_contained_variants() {
    let src = r#"
module test::f10_03;

component Brain { steps: u32 = 0, alert: bool = false, trigger_chase: bool = false }

fsm Ai for entity query(b: &mut Brain) {
    @default Idle,
    Chase {
        tick |c| {
            c.b.steps += 1_u32;
        }
    },
    Alert {
        on_enter |c| {
            c.b.alert = true;
        }
    },
    transition Idle -> Chase when |c| c.b.trigger_chase;
    transition Chase -> Alert when |c| c.b.steps >= 2_u32;
}

sys setup {
    spawn { Ai::Idle, Brain { trigger_chase: true } };
}

schedule Startup { setup }
schedule FixedUpdate { Ai }
"#;
    assert_full_pipeline_clean("t1_f10_03", src);
}

#[test]
fn t1_f10_04_fsm_hooks_with_cursor_and_destructured_closures() {
    let src = r#"
module test::f10_04;
use kalpa::prelude;

component Brain { ticks: u32 = 0, exit_flag: bool = false }

fsm HybridAi for entity require(Transform) query(tf: &mut Transform, ai: &mut Brain) {
    @default Alpha {
        on_enter |c| {
            c.tf.translation.y = 1.0;
        }
        tick |(tf, ai)| {
            tf.translation.x += 1.0;
            ai.ticks += 1_u32;
        }
        on_exit |(_, ai)| {
            ai.exit_flag = true;
        }
    },
    Beta {
        on_enter |(tf, _)| {
            tf.translation.z = 5.0;
        }
    },
    transition Alpha -> Beta when |(_, ai)| ai.ticks >= 2_u32;
}

sys setup {
    spawn { HybridAi::Alpha, Transform {}, Brain {} };
}

schedule Startup { setup }
schedule FixedUpdate { HybridAi }
"#;
    assert_full_pipeline_clean("t1_f10_04", src);
}

#[test]
fn t1_f10_05_fsm_hooks_emit_commands_trigger_send() {
    let src = r#"
module test::f10_05;
use kalpa::prelude;

tag Marked;
component Brain { fire: bool = true }
entity event Ping { v: f32 }
message Notice { code: u32 }
resource Res { count: u32 = 0 }

fsm Emitter for entity require(Transform) query(tf: &Transform, ai: &mut Brain) {
    @default Ready {
        tick |(tf, ai)| {
            debug::gizmo_sphere(tf.translation, 0.5, vec4::ONE);
            if ai.fire {
                ai.fire = false;
            }
        }
        on_exit |(tf, _)| {
            send(Notice { code: 7_u32 });
            let _x = tf.translation.x;
        }
    },
    Done {
        on_enter |c| {
            insert(c.entity, { Marked });
            trigger(c.entity, Ping { v: 2.0 });
        }
        tick |c| {
            remove<Marked>(c.entity);
        }
    },
    transition Ready -> Done when |(_, ai)| !ai.fire;
}

sys setup {
    spawn { Emitter::Ready, Transform {}, Brain {} };
}

sys read_msgs(res: &mut Res) {
    res.count += messages<Notice>().count() as u32;
}

on Ping(ev, _target: Entity, res: &mut Res) {
    if ev.v > 0.0 {
        res.count += 1_u32;
    }
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { Emitter, read_msgs } }
"#;
    assert_full_pipeline_clean("t1_f10_05", src);
}

// --- F11: Kratu v0.1 Backward Compatibility (5 tests) ---

#[test]
fn t1_f11_01_v01_canonical_scripts_unchanged() {
    assert_full_pipeline_clean("t1_f11_01_cube", CUBE_SANDBOX_SCRIPT);
    let (arena_mir, arena_warnings) = common::analyze_ok_with_warnings(COMBAT_ARENA_SCRIPT);
    assert!(
        arena_warnings.iter().all(|w| w.code == "W0105"),
        "[t1_f11_01_arena] unexpected non-W0105 warnings:\n{arena_warnings:#?}"
    );
    let syms = common::HostSymTable::standard();
    let (_, arena_clif) = compile_jit_with_clif(&arena_mir, syms.as_slice()).unwrap();
    common::assert_clif_clean(&arena_clif);
    let arena_wasm = compile_wasm(&arena_mir).unwrap();
    assert_wasm_valid("t1_f11_01_arena", &arena_wasm.wasm_bytes);
    assert_full_pipeline_with_schema(
        "t1_f11_01_hologram",
        HOLOGRAM_FIELD_SCRIPT,
        common::standard_host_schema(),
        true,
    );
    let coliseum_src =
        include_str!("../../../examples/sandbox/assets/scripts/games/coliseum.kratu");
    let (coliseum_mir, coliseum_warnings) = common::analyze_ok_with_warnings(coliseum_src);
    assert!(
        coliseum_warnings.iter().all(|w| w.code == "W0105"),
        "[t1_f11_01_coliseum] unexpected non-W0105 warnings:\n{coliseum_warnings:#?}"
    );
    let (_, coliseum_clif) = compile_jit_with_clif(&coliseum_mir, syms.as_slice()).unwrap();
    common::assert_clif_clean(&coliseum_clif);
    let coliseum_wasm = compile_wasm(&coliseum_mir).unwrap();
    assert_wasm_valid("t1_f11_01_coliseum", &coliseum_wasm.wasm_bytes);
    let _coliseum_rust = transpile_rust(&coliseum_mir).unwrap();
}

#[test]
fn t1_f11_02_v01_cursor_closures_and_optional_qmark_ref() {
    let src = r#"
module test::f11_02;

component Hp { cur: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { Hp { cur: 10.0 }, Shield { pts: 5.0 } };
}

sys tick_combat {
    query(e: Entity, hp: &mut Hp, sh: ?&mut Shield)
        .filter(|c| c.hp.cur > 0.0)
        .update(|c| {
            let _id = c.e;
            if let Some(s) = c.sh {
                s.pts -= 1.0;
            }
        });
}

schedule Startup { setup }
schedule Update { tick_combat }
"#;
    assert_full_pipeline_clean("t1_f11_02", src);
}

#[test]
fn t1_f11_03_v01_repeat_and_dense_arrays_with_explicit_suffixes() {
    let src = r#"
module test::f11_03;
extern component ShaderUniforms, EntityName;

resource Stats { hits: u32 = 0 }

sys setup(stats: &mut Stats) {
    let count: u32 = 3_u32;
    let dense: [u32; 3] = [0_u32, 1_u32, 2_u32];
    spawn_batch(0_u32..count, |i| {
        EntityName("item"),
        ShaderUniforms { params: [vec4::ZERO; 8] },
    });
    stats.hits += 1_u32 + dense[1];
}

schedule Startup { setup }
"#;
    assert_full_pipeline_clean("t1_f11_03", src);
}

#[test]
fn t1_f11_04_v01_duplicated_when_schedules_and_plain_fsm() {
    let src = r#"
module test::f11_04;

state Mode { @default A, B }
component Flag { ready: bool = true, ticks: u32 = 0 }

fsm PlainFsm for entity query(f: &mut Flag) {
    @default One,
    Two,
    transition One -> Two when |c| c.f.ready do |c| { c.f.ticks += 1_u32; };
}

sys setup {
    spawn { PlainFsm::One, Flag {} };
}

sys count_ticks {
    query(f: &mut Flag).update(|c| {
        c.f.ticks += 1_u32;
    });
}

schedule Startup { setup }
schedule Update when in_state(Mode::A) { count_ticks }
schedule Update when in_state(Mode::B) { count_ticks }
schedule FixedUpdate { PlainFsm }
"#;
    assert_full_pipeline_clean("t1_f11_04", src);
}

#[test]
fn t1_f11_05_v01_relations_observers_messages_and_children() {
    let src = r#"
module test::f11_05;
extern component Transform, EntityName;

tag Root, Child;
relation TargetOf;
component Score { val: i32 = 5 }
entity event Ping { dmg: f32 }
message Feed { pts: i32 }
resource Total { pts: i32 = 0 }

sys setup {
    spawn {
        EntityName("parent"),
        Root,
        Transform { translation: vec3(1.0, 2.0, 3.0) },
        children [
            spawn {
                EntityName("child"),
                Child,
                Score { val: 10 },
                Transform {},
            },
        ],
    };
}

on add<Child>(ent: Entity) {
    query(r: Entity).with<Root>().for_each(|c| {
        add_relation<TargetOf>(ent, c.r);
    });
}

on remove<Score>(_ent: Entity) {
    send(Feed { pts: 1 });
}

on Ping(ev, _target: Entity, total: &mut Total) {
    total.pts += ev.dmg as i32;
}

sys process {
    query(e: Entity, rel: &TargetOf).for_each(|c| {
        query(tf: &Transform).entity(c.rel.target).for_each(|p| {
            if p.tf.translation.y > 0.0 {
                trigger(c.e, Ping { dmg: 3.0 });
                send(Feed { pts: 2 });
            }
        });
    });
}

sys tally(total: &mut Total) {
    total.pts += messages<Feed>().reduce(0, |acc, m| acc + m.pts);
}

schedule Startup { setup }
schedule Update { chain Loop { process, tally } }
"#;
    assert_full_pipeline_clean("t1_f11_05", src);
}

// ============================================================================
// TIER 2: BOUNDARY, CORNER & NEGATIVE ERROR TESTS (F1..F11, >= 5 each -> 59 tests)
// ============================================================================

// --- F1 Negative / Boundary (5 tests) ---

#[test]
fn t2_f01_01_prelude_conflict_with_local_component_name() {
    let src = r#"
module test::f01_n1;
use kalpa::prelude;
component Transform { x: f32 = 0.0 }
"#;
    expect_sema_error_code("t2_f01_01", src, "E0303");
}

#[test]
fn t2_f01_02_prelude_conflict_with_local_resource_name() {
    let src = r#"
module test::f01_n2;
use kalpa::prelude;
resource FrameTime { dt: f32 = 0.0 }
"#;
    expect_sema_error_code("t2_f01_02", src, "E0303");
}

#[test]
fn t2_f01_03_prelude_conflict_with_local_message_name() {
    let src = r#"
module test::f01_n3;
use kalpa::prelude;
message AppExit { x: u8 = 0 }
"#;
    expect_sema_error_code("t2_f01_03", src, "E0303");
}

#[test]
fn t2_f01_04_prelude_enforces_readonly_on_host_types() {
    let src_res = r#"
module test::f01_n4a;
use kalpa::prelude;
sys s(t: &mut FrameTime) { t.dt = 0.1; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f01_04a", src_res, "E0302");

    let src_comp = r#"
module test::f01_n4b;
use kalpa::prelude;
sys s { query(g: &mut GlobalTransform).count(); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f01_04b", src_comp, "E0302");
}

#[test]
fn t2_f01_05_prelude_unknown_kalpa_submodule_does_not_inject_and_self_import_fails() {
    let src_nonexistent = r#"
module test::f01_n5a;
use kalpa::nonexistent;
sys s { spawn { Transform {} }; }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f01_05a", src_nonexistent, "E0101");

    let src_self = r#"
module test::self_mod;
use test::self_mod;
"#;
    expect_sema_error_code("t2_f01_05b", src_self, "E0301");
}

// --- F2 Negative / Boundary (5 tests) ---

#[test]
fn t2_f02_01_opt_query_bare_question_still_rejected() {
    let src = r#"
module test::f02_n1;
component Shield { pts: f32 = 1.0 }
sys s { let _n = query(s: ?Shield).count(); }
schedule Update { s }
"#;
    let diags = expect_compile_error("t2_f02_01", src);
    assert_has_diag_code!(diags, "E0002");
}

#[test]
fn t2_f02_02_opt_query_option_without_ref_rejected() {
    let src = r#"
module test::f02_n2;
component Shield { pts: f32 = 1.0 }
sys s { let _n = query(s: Option<Shield>).count(); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f02_02", src);
}

#[test]
fn t2_f02_03_opt_query_mut_on_readonly_and_immutable_rejected() {
    let src_ro = r#"
module test::f02_n3a;
use kalpa::prelude;
sys s { let _n = query(g: Option<&mut GlobalTransform>).count(); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f02_03a", src_ro, "E0302");

    let src_imm = r#"
module test::f02_n3b;
@immutable component C { x: u32 = 1 }
sys s { let _n = query(c: Option<&mut C>).count(); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f02_03b", src_imm, "E0302");
}

#[test]
fn t2_f02_04_opt_query_direct_field_write_without_unwrap_rejected() {
    let src = r#"
module test::f02_n4;
component Shield { pts: f32 = 1.0 }
sys s {
    query(sh: Option<&mut Shield>).update(|c| {
        c.sh.pts = 0.0;
    });
}
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f02_04", src);
}

#[test]
fn t2_f02_05_opt_is_some_wrong_arity_and_enum_255() {
    let src_arity = r#"
module test::f02_n5a;
component Shield { pts: f32 = 1.0 }
sys s {
    query(sh: Option<&Shield>).for_each(|c| {
        let _b = c.sh.is_some(1);
    });
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f02_05a", src_arity, "E0102");

    let src_enum = r#"
module test::f02_n5b;
enum Bad { V = 255 }
component H { o: Option<Bad> = None }
"#;
    expect_sema_error_code("t2_f02_05b", src_enum, "E0105");
}

// --- F3 Negative / Boundary (6 tests) ---

#[test]
fn t2_f03_01_sparse_array_index_out_of_bounds() {
    let src_eq = r#"
module test::f03_n1a;
sys s { let _a: [f32; 4] = [4: 1.0, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_01a", src_eq);

    let src_far = r#"
module test::f03_n1b;
sys s { let _a: [f32; 4] = [100: 1.0, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_01b", src_far);
}

#[test]
fn t2_f03_02_sparse_array_duplicate_index() {
    let src = r#"
module test::f03_n2;
sys s { let _a: [f32; 4] = [1: 2.0, 1: 3.0, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_02", src);
}

#[test]
fn t2_f03_03_sparse_array_non_const_negative_float_index() {
    let src_var = r#"
module test::f03_n3a;
sys s {
    let idx = 1;
    let _a: [f32; 4] = [idx: 1.0, ..];
}
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_03a", src_var);

    let src_neg = r#"
module test::f03_n3b;
sys s { let _a: [f32; 4] = [-1: 1.0, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_03b", src_neg);

    let src_flt = r#"
module test::f03_n3c;
sys s { let _a: [f32; 4] = [1.0: 1.0, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_03c", src_flt);
}

#[test]
fn t2_f03_04_sparse_array_missing_length_context() {
    let src = r#"
module test::f03_n4;
sys s { let _a = [0: 1.0, 1: 2.0, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_04", src);
}

#[test]
fn t2_f03_05_sparse_array_missing_dotdot_and_type_mismatch() {
    let src_no_dots = r#"
module test::f03_n5a;
sys s { let _a: [f32; 4] = [0: 1.0]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_05a", src_no_dots);

    let src_bad_ty = r#"
module test::f03_n5b;
sys s { let _b: [f32; 4] = [0: true, ..]; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f03_05b", src_bad_ty);
}

#[test]
fn t2_f03_06_sparse_array_pod_budget_enforced() {
    let src = r#"
module test::f03_n6;
sys s { let _big: [u8; 65537] = [0: 1_u8, ..]; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f03_06", src, "E0104");
}

// --- F4 Negative / Boundary (6 tests) ---

#[test]
fn t2_f04_01_int_infer_u8_i8_overflow_boundaries() {
    let src_pass = r#"
module test::f04_b1;
resource Out { a: u8 = 0, b: i8 = 0, c: i8 = 0 }
sys ok(out: &mut Out) {
    let a: u8 = 255;
    let b: i8 = -128;
    let c: i8 = 127;
    out.a = a;
    out.b = b;
    out.c = c;
}
schedule Update { ok }
"#;
    assert_full_pipeline_clean("t2_f04_01_pass", src_pass);

    for (tag, bad_let) in [
        ("u8_256", "let _d: u8 = 256;"),
        ("i8_neg129", "let _e: i8 = -129;"),
        ("i8_128", "let _f: i8 = 128;"),
    ] {
        let src = format!(
            "module test::f04_fail_{tag};\nsys s {{ {bad_let} }}\nschedule Update {{ s }}\n"
        );
        expect_sema_error_code(tag, &src, "E0102");
    }
}

#[test]
fn t2_f04_02_int_infer_negative_into_unsigned() {
    let src_let = r#"
module test::f04_n2a;
sys s { let _a: u32 = -1; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_02a", src_let, "E0102");

    let src_add = r#"
module test::f04_n2b;
sys s { let mut u: u32 = 10; u += -1; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_02b", src_add, "E0102");
}

#[test]
fn t2_f04_03_int_infer_no_implicit_cross_width_coercion() {
    let src_sign = r#"
module test::f04_n3a;
sys s { let a: u32 = 5; let _b: i32 = a; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_03a", src_sign, "E0102");

    let src_widen = r#"
module test::f04_n3b;
sys s { let c: u8 = 1; let _d: u16 = c + 1; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_03b", src_widen, "E0102");
}

#[test]
fn t2_f04_04_int_infer_unconstrained_defaults_to_i32_or_i64() {
    let src_ok = r#"
module test::f04_b4;
sys ok {
    let unc_small = 1;
    let _unc_sum = unc_small + 2;
    let unc_big = 5_000_000_000;
    let _unc_big_sum = unc_big + 1;
}
schedule Update { ok }
"#;
    let (_mir, rust) = assert_full_pipeline_clean("t2_f04_04_ok", src_ok);
    assert!(
        rust.contains("1_i32") && rust.contains("2_i32"),
        "expected unconstrained small int literal to default to i32 in transpiled Rust:\n{rust}"
    );
    assert!(
        rust.contains("5000000000_i64") && rust.contains("1_i64"),
        "expected unconstrained >u32::MAX int literal to default to i64 in transpiled Rust:\n{rust}"
    );

    let src_mismatch = r#"
module test::f04_n4;
sys s {
    let c = 1;
    let _ok: i32 = c;
    let _bad: u32 = c;
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_04_err", src_mismatch, "E0102");
}

#[test]
fn t2_f04_05_int_infer_if_branch_conflict() {
    let src_mix_int = r#"
module test::f04_n5a;
sys s { let cond = true; let _x = if cond { 1_u32 } else { 1_i32 }; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_05a", src_mix_int, "E0102");

    let src_mix_flt = r#"
module test::f04_n5b;
sys s { let cond = true; let _y: u32 = if cond { 1 } else { 1.0 }; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f04_05b", src_mix_flt, "E0102");
}

#[test]
fn t2_f04_06_int_infer_spawn_batch_invalid_bound_types() {
    let src_flt = r#"
module test::f04_n6a;
tag T;
sys s { let f = 3.0; spawn_batch(0..f, |_i| { T }); }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f04_06a", src_flt, "E0102");

    let src_neg = r#"
module test::f04_n6b;
tag T;
sys s { spawn_batch(-1..3, |_i| { T }); }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f04_06b", src_neg, "E0102");
}

// --- F5 Negative / Boundary (5 tests) ---

#[test]
fn t2_f05_01_destruct_arity_too_few_too_many_empty() {
    let src_few = r#"
module test::f05_n1a;
component A { x: f32 = 0.0 }
component B { y: f32 = 0.0 }
sys s { query(a: &A, b: &B).for_each(|(a)| { let _x = a.x; }); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_01a", src_few);

    let src_many = r#"
module test::f05_n1b;
component A { x: f32 = 0.0 }
sys s { query(a: &A).for_each(|(a, b)| { let _x = a.x; }); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_01b", src_many);

    let src_empty = r#"
module test::f05_n1c;
component A { x: f32 = 0.0 }
sys s { query(a: &A).for_each(|()| {}); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_01c", src_empty);
}

#[test]
fn t2_f05_02_destruct_duplicate_binding_name() {
    let src = r#"
module test::f05_n2;
component A { x: f32 = 0.0 }
component B { y: f32 = 0.0 }
sys s { query(a: &A, b: &B).for_each(|(x, x)| { let _v = x.x; }); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_02", src);
}

#[test]
fn t2_f05_03_destruct_mutate_immutable_or_unnarrowed_opt() {
    let src_imm = r#"
module test::f05_n3a;
component A { x: f32 = 0.0 }
component B { y: f32 = 0.0 }
sys s { query(a: &A, b: ?&mut B).update(|(a, _)| { a.x = 1.0; }); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f05_03a", src_imm, "E0302");

    let src_opt = r#"
module test::f05_n3b;
component A { x: f32 = 0.0 }
component B { y: f32 = 0.0 }
sys s { query(a: &A, b: ?&mut B).update(|(_, b)| { b.y = 1.0; }); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_03b", src_opt);
}

#[test]
fn t2_f05_04_destruct_fsm_must_not_count_implicit_state() {
    let src = r#"
module test::f05_n4;
component A { ready: bool = true }
fsm S for entity query(a: &mut A) {
    @default X,
    Y,
    transition X -> Y when |(st, a)| a.ready;
}
schedule FixedUpdate { S }
"#;
    let _ = expect_compile_error("t2_f05_04", src);
}

#[test]
fn t2_f05_05_destruct_reduce_msg_arity_and_shadow() {
    let src_arity = r#"
module test::f05_n5a;
message Ping { v: i32 }
sys s { let _n = messages<Ping>().reduce(0, |acc, (a, b)| acc); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_05a", src_arity);

    let src_dup = r#"
module test::f05_n5b;
component A { v: i32 = 1 }
sys s { let _n = query(a: &A).reduce(0, |x, (x,)| x); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f05_05b", src_dup);
}

// --- F6 Negative / Boundary (6 tests) ---

#[test]
fn t2_f06_01_single_non_diverging_else_rejected() {
    let src = r#"
module test::f06_n1;
component Pos { x: f32 = 0.0 }
sys s {
    let Some(p) = single(p: &Pos) else {
        let _x = 1;
    };
    let _v = p.x;
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f06_01", src, "E0102");
}

#[test]
fn t2_f06_02_single_mismatched_or_literal_let_else_pattern_rejected() {
    let src_arity = r#"
module test::f06_n2a;
component Pos { x: f32 = 0.0 }
sys s {
    let Some((a, b)) = single(p: &Pos) else { return; };
    let _v = a.x;
}
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f06_02a", src_arity);

    let src_lit = r#"
module test::f06_n2b;
component Pos { x: f32 = 0.0 }
sys s {
    let 42 = single(p: &Pos) else { return; };
}
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f06_02b", src_lit);
}

#[test]
fn t2_f06_03_single_nested_inside_conflicting_outer_query_rejected() {
    let src = r#"
module test::f06_n3;
component Pos { x: f32 = 0.0 }
sys s {
    query(p: &mut Pos).for_each(|(p)| {
        let Some(p2) = single(p2: &Pos) else { return; };
        p.x += p2.x;
    });
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f06_03", src, "E0201");
}

#[test]
fn t2_f06_04_single_forbidden_in_pure_fn() {
    let src = r#"
module test::f06_n4;
component Pos { x: f32 = 0.0 }
fn bad() -> f32 {
    let Some(p) = single(p: &Pos) else { return 0.0; };
    p.x
}
sys s { let _x = bad(); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f06_04", src, "E0204");
}

#[test]
fn t2_f06_05_single_empty_args_or_unknown_comp() {
    let src_empty = r#"
module test::f06_n5a;
sys s { let Some(_x) = single() else { return; }; }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f06_05a", src_empty);

    let src_unknown = r#"
module test::f06_n5b;
sys s { let Some(_m) = single(m: &MissingComp) else { return; }; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f06_05b", src_unknown, "E0101");
}

#[test]
fn t2_f06_06_single_chained_sink_rejected() {
    let src_count = r#"
module test::f06_n6a;
component Pos { x: f32 = 0.0 }
sys s { let _n = single(p: &Pos).count(); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f06_06a", src_count);

    let src_update = r#"
module test::f06_n6b;
component Pos { x: f32 = 0.0 }
sys s { single(p: &Pos).update(|c| {}); }
schedule Update { s }
"#;
    let _ = expect_compile_error("t2_f06_06b", src_update);
}

// --- F7 Negative / Boundary (6 tests) ---

#[test]
fn t2_f07_01_prefab_direct_and_mutual_cycles_rejected() {
    let src_self = r#"
module test::f07_n1a;
prefab A() { ..A() }
sys s { spawn { ..A() }; }
schedule Startup { s }
"#;
    let _ = expect_compile_error("t2_f07_01a", src_self);

    let src_mutual = r#"
module test::f07_n1b;
prefab A() { ..B() }
prefab B() { ..A() }
sys s { spawn { ..A() }; }
schedule Startup { s }
"#;
    let _ = expect_compile_error("t2_f07_01b", src_mutual);
}

#[test]
fn t2_f07_02_prefab_unknown_name_rejected() {
    let src = r#"
module test::f07_n2;
sys s { spawn { ..MissingPrefab(1.0) }; }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f07_02", src, "E0101");
}

#[test]
fn t2_f07_03_prefab_arg_count_and_type_mismatch() {
    let src_few = r#"
module test::f07_n3a;
tag TagA;
prefab P(a: f32, b: u32) { TagA }
sys s { spawn { ..P(1.0) }; }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f07_03a", src_few, "E0102");

    let src_many = r#"
module test::f07_n3b;
tag TagA;
prefab P(a: f32, b: u32) { TagA }
sys s { spawn { ..P(1.0, 2_u32, 3_u32) }; }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f07_03b", src_many, "E0102");

    let src_ty = r#"
module test::f07_n3c;
tag TagA;
prefab P(a: f32, b: u32) { TagA }
sys s { spawn { ..P(true, 2_u32) }; }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f07_03c", src_ty, "E0102");
}

#[test]
fn t2_f07_04_prefab_duplicate_component_in_body_rejected() {
    let src = r#"
module test::f07_n4;
component Pos { x: f32 = 0.0 }
prefab Bad() {
    Pos { x: 1.0 },
    Pos { x: 2.0 },
}
sys s { spawn { ..Bad() }; }
schedule Startup { s }
"#;
    let _ = expect_compile_error("t2_f07_04", src);
}

#[test]
fn t2_f07_05_prefab_readonly_host_comp_and_non_pod_param_rejected() {
    let src_nonpod = r#"
module test::f07_n5a;
tag TagA;
prefab P(s: String) { TagA }
sys go { spawn { ..P("x") }; }
schedule Startup { go }
"#;
    expect_sema_error_code("t2_f07_05a", src_nonpod, "E0103");

    let src_ro = r#"
module test::f07_n5b;
use kalpa::prelude;
prefab P() { GlobalTransform {} }
sys go { spawn { ..P() }; }
schedule Startup { go }
"#;
    expect_sema_error_code("t2_f07_05b", src_ro, "E0302");
}

#[test]
fn t2_f07_06_prefab_spread_outside_spawn_and_children_in_batch() {
    let src_let = r#"
module test::f07_n6a;
tag TagA;
prefab P() { TagA }
sys s { let _x = ..P(); }
schedule Startup { s }
"#;
    let _ = expect_compile_error("t2_f07_06a", src_let);

    let src_batch_children = r#"
module test::f07_n6b;
use kalpa::prelude;
prefab WithChild() {
    Transform {},
    children [ spawn { Transform {} } ],
}
sys s {
    spawn_batch(0_u32..2_u32, |_i| { ..WithChild() });
}
schedule Startup { s }
"#;
    let _ = expect_compile_error("t2_f07_06b", src_batch_children);
}

// --- F8 Negative / Boundary (5 tests) ---

#[test]
fn t2_f08_01_when_non_in_state_predicate_rejected() {
    for (tag, cond) in [
        ("bool_lit", "true"),
        ("cmp_expr", "1 == 1"),
        ("mixed_and", "in_state(S::A) && true"),
    ] {
        let src = format!(
            "module test::f08_n1_{tag};\nstate S {{ @default A, B }}\nsys s {{}}\nschedule Update when {cond} {{ s }}\n"
        );
        expect_sema_error_code(tag, &src, "E0102");
    }
}

#[test]
fn t2_f08_02_when_unknown_state_or_variant_rejected() {
    let src_state = r#"
module test::f08_n2a;
state S { @default A, B }
sys s { let _x = 1; }
schedule Update when in_state(S::A) || in_state(Missing::B) { s }
"#;
    expect_sema_error_code("t2_f08_02a", src_state, "E0101");

    let src_var = r#"
module test::f08_n2b;
state S { @default A, B }
sys s { let _x = 1; }
schedule Update when in_state(S::Missing) { s }
"#;
    expect_sema_error_code("t2_f08_02b", src_var, "E0101");
}

#[test]
fn t2_f08_03_when_on_once_rejected() {
    let src = r#"
module test::f08_n3;
state S { @default A, B }
sys s { let _x = 1; }
schedule Update {
    once s when in_state(S::A) || in_state(S::B),
}
"#;
    expect_sema_error_code("t2_f08_03", src, "E0208");
}

#[test]
fn t2_f08_04_when_malformed_boolean_syntax() {
    let src_or = r#"
module test::f08_n4a;
state S { @default A, B }
sys s { let _x = 1; }
schedule Update when in_state(S::A) || { s }
"#;
    let _ = expect_compile_error("t2_f08_04a", src_or);

    let src_not = r#"
module test::f08_n4b;
state S { @default A, B }
sys s { let _x = 1; }
schedule Update when ! { s }
"#;
    let _ = expect_compile_error("t2_f08_04b", src_not);
}

#[test]
fn t2_f08_05_when_impossible_contradiction_compiles_cleanly() {
    let src = r#"
module test::f08_b5;
state S { @default A, B }
resource Counter { n: u32 = 0 }
sys s(c: &mut Counter) { c.n += 1_u32; }
schedule Update when in_state(S::A) && !in_state(S::A) { s }
"#;
    assert_full_pipeline_clean("t2_f08_05", src);
}

// --- F9 Negative / Boundary (5 tests) ---

#[test]
fn t2_f09_01_immutable_mut_query_rejected_e0302() {
    let src = r#"
module test::f09_n1;
@immutable component C { v: u32 = 1 }
sys s {
    query(c: &mut C).update(|c| { c.c.v = 2_u32; });
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f09_01", src, "E0302");
}

#[test]
fn t2_f09_02_immutable_opt_mut_query_rejected_e0302() {
    let src_qmark = r#"
module test::f09_n2a;
@immutable component C { v: u32 = 1 }
sys s { let _n = query(c: ?&mut C).count(); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f09_02a", src_qmark, "E0302");

    let src_opt = r#"
module test::f09_n2b;
@immutable component C { v: u32 = 1 }
sys s { let _n = query(c: Option<&mut C>).count(); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f09_02b", src_opt, "E0302");
}

#[test]
fn t2_f09_03_immutable_mut_in_fsm_query_rejected_e0302() {
    let src = r#"
module test::f09_n3;
@immutable component C { v: u32 = 1 }
fsm F for entity query(c: &mut C) {
    @default A,
    B,
    transition A -> B when |c| c.c.v > 0_u32;
}
schedule FixedUpdate { F }
"#;
    expect_sema_error_code("t2_f09_03", src, "E0302");
}

#[test]
fn t2_f09_04_immutable_global_transform_still_non_constructible() {
    let src_spawn = r#"
module test::f09_n4a;
use kalpa::prelude;
sys s { spawn { GlobalTransform {} }; }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f09_04a", src_spawn, "E0302");

    let src_insert = r#"
module test::f09_n4b;
use kalpa::prelude;
sys s {
    query(e: Entity).for_each(|c| {
        insert(c.e, { GlobalTransform {} });
    });
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f09_04b", src_insert, "E0302");
}

#[test]
fn t2_f09_05_immutable_on_resource_rejected_and_multiple_shared_reads_allowed() {
    let src_res = r#"
module test::f09_n5a;
@immutable resource R { x: u32 = 0 }
"#;
    let _ = expect_compile_error("t2_f09_05a", src_res);

    let src_multi_read = r#"
module test::f09_b5b;
@immutable component C { v: u32 = 1 }
resource Out { sum: u32 = 0 }
sys setup { spawn { C { v: 4_u32 } }; }
sys read_both(out: &mut Out) {
    query(a: &C, b: &C).for_each(|c| {
        out.sum += c.a.v + c.b.v;
    });
}
schedule Startup { setup }
schedule Update { read_both }
"#;
    assert_full_pipeline_clean("t2_f09_05b", src_multi_read);
}

// --- F10 Negative / Boundary (5 tests) ---

#[test]
fn t2_f10_01_fsm_duplicate_hook_in_variant_rejected() {
    let src_tick = r#"
module test::f10_n1a;
component A { x: u32 = 0 }
fsm F for entity query(a: &mut A) {
    @default S {
        tick |c| { c.a.x += 1_u32; }
        tick |c| { c.a.x += 2_u32; }
    },
}
schedule FixedUpdate { F }
"#;
    let _ = expect_compile_error("t2_f10_01a", src_tick);

    let src_enter = r#"
module test::f10_n1b;
component A { x: u32 = 0 }
fsm F for entity query(a: &mut A) {
    @default S {
        on_enter |c| { c.a.x += 1_u32; }
        on_enter |c| { c.a.x += 2_u32; }
    },
}
schedule FixedUpdate { F }
"#;
    let _ = expect_compile_error("t2_f10_01b", src_enter);
}

#[test]
fn t2_f10_02_fsm_unknown_hook_name_rejected() {
    let src = r#"
module test::f10_n2;
component A { x: u32 = 0 }
fsm F for entity query(a: &mut A) {
    @default S {
        on_update |c| { c.a.x += 1_u32; }
    },
}
schedule FixedUpdate { F }
"#;
    let _ = expect_compile_error("t2_f10_02", src);
}

#[test]
fn t2_f10_03_fsm_hook_closure_arity_and_mutability_violation() {
    let src_mut = r#"
module test::f10_n3a;
component A { x: f32 = 0.0 }
fsm F for entity query(a: &A) {
    @default X {
        tick |(a)| { a.x = 1.0; }
    },
}
schedule FixedUpdate { F }
"#;
    expect_sema_error_code("t2_f10_03a", src_mut, "E0302");

    let src_arity = r#"
module test::f10_n3b;
component A { x: f32 = 0.0 }
fsm F for entity query(a: &A) {
    @default X {
        tick |(a, b)| { let _v = a.x; }
    },
}
schedule FixedUpdate { F }
"#;
    let _ = expect_compile_error("t2_f10_03b", src_arity);
}

#[test]
fn t2_f10_04_fsm_unknown_transition_variant_still_e0108() {
    let src = r#"
module test::f10_n4;
component A { x: u32 = 0 }
fsm F for entity query(a: &A) {
    @default X {
        tick |c| { let _v = c.a.x; }
    },
    transition X -> Z when |c| c.a.x > 0_u32;
}
schedule FixedUpdate { F }
"#;
    expect_sema_error_code("t2_f10_04", src, "E0108");
}

#[test]
fn t2_f10_05_fsm_self_transition_compiles_without_infinite_loop() {
    let src = r#"
module test::f10_b5;
component Counter { n: u32 = 0 }
fsm F for entity query(c: &mut Counter) {
    @default Loop {
        on_exit |(c)| { c.n += 10_u32; }
        on_enter |(c)| { c.n += 100_u32; }
    },
    transition Loop -> Loop when |(c)| c.n < 5_u32;
}
sys setup { spawn { F::Loop, Counter { n: 0_u32 } }; }
schedule Startup { setup }
schedule FixedUpdate { F }
"#;
    assert_full_pipeline_clean("t2_f10_05", src);
}

// --- F11 Negative Compatibility Guards (5 tests) ---

#[test]
fn t2_f11_01_v01_while_loop_and_recursion_still_banned() {
    let src_while = r#"
module test::f11_n1a;
sys s { while true {} }
schedule Update { s }
"#;
    let diags = expect_compile_error("t2_f11_01_while", src_while);
    assert_has_diag_code!(diags, "E0205");

    let src_loop = r#"
module test::f11_n1b;
sys s { loop {} }
schedule Update { s }
"#;
    let diags = expect_compile_error("t2_f11_01_loop", src_loop);
    assert_has_diag_code!(diags, "E0205");

    let src_rec = r#"
module test::f11_n1c;
fn f(n: i32) -> i32 { f(n - 1) }
sys s { let _x = f(3); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_01_rec", src_rec, "E0206");
}

#[test]
fn t2_f11_02_v01_non_pod_types_still_banned() {
    for (tag, decl) in [
        ("string", "component Bad { s: String }"),
        ("usize", "component Bad { u: usize }"),
        ("vec", "component Bad { v: Vec }"),
    ] {
        let src = format!("module test::f11_n2_{tag};\n{decl}\n");
        expect_sema_error_code(tag, &src, "E0103");
    }
}

#[test]
fn t2_f11_03_v01_multiple_sinks_and_pure_fn_ecs_banned() {
    let src_sinks = r#"
module test::f11_n3a;
extern component Transform;
sys s {
    query(tf: &mut Transform).update(|c| { c.tf.translation.x += 1.0; }).despawn();
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_03_sinks", src_sinks, "E0207");

    let src_pure = r#"
module test::f11_n3b;
tag TagA;
fn f() { spawn { TagA }; }
sys s { f(); }
schedule Startup { s }
"#;
    expect_sema_error_code("t2_f11_03_pure", src_pure, "E0204");
}

#[test]
fn t2_f11_04_v01_par_send_and_conflicting_res_banned() {
    let src_par = r#"
module test::f11_n4a;
message M { v: i32 = 0 }
@par
sys s {
    send(M { v: 1 });
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_04_par", src_par, "E0202");

    let src_res = r#"
module test::f11_n4b;
resource R { x: i32 = 0 }
sys s(a: &R, b: &mut R) { b.x = a.x + 1; }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_04_res", src_res, "E0201");

    let src_msg = r#"
module test::f11_n4c;
message M { v: i32 = 0 }
sys s {
    send(M { v: 1 });
    let _n = messages<M>().count();
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_04_msg", src_msg, "E0201");
}

#[test]
fn t2_f11_05_v01_entity_vs_global_event_arity_and_match_exhaustive() {
    let src_ent = r#"
module test::f11_n5a;
entity event EntEv { x: f32 }
sys s { trigger(EntEv { x: 1.0 }); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_05_ent", src_ent, "E0403");

    let src_glob = r#"
module test::f11_n5b;
event GlobEv { x: f32 }
sys s {
    query(e: Entity).for_each(|c| { trigger(c.e, GlobEv { x: 1.0 }); });
}
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_05_glob", src_glob, "E0403");

    let src_match = r#"
module test::f11_n5c;
enum E { @default A, B }
fn f(e: E) -> i32 {
    match e { E::A => 1 }
}
sys s { let _x = f(E::A); }
schedule Update { s }
"#;
    expect_sema_error_code("t2_f11_05_match", src_match, "E0112");
}

// ============================================================================
// TIER 3: PAIRWISE CROSS-FEATURE COMBINATIONS (21 tests)
// ============================================================================

#[test]
fn t3_pair_01_f1_prelude_x_f3_sparse_array() {
    let src = r#"
module test::p01;
use kalpa::prelude;

sys setup {
    spawn {
        EntityName("shader_card"),
        ShaderUniforms { params: [0: vec4(1.0), 7: vec4(2.0), ..] },
        SurfaceAssets { tex_paths: [1: "t.png", ..] },
    };
}
schedule Startup { setup }
"#;
    assert_full_pipeline_clean("t3_pair_01", src);
}

#[test]
fn t3_pair_02_f1_prelude_x_f7_prefab() {
    let src = r#"
module test::p02;
use kalpa::prelude;

state S { @default Play, End }

prefab Unit(p: vec3) {
    EntityName("u"),
    DespawnOnExit(S::Play),
    Transform { translation: p },
    MeshSource { kind: 0_u8 },
}

sys setup {
    spawn { ..Unit(vec3(1.0, 2.0, 3.0)) };
}
schedule OnEnter(S::Play) { setup }
"#;
    assert_full_pipeline_clean("t3_pair_02", src);
}

#[test]
fn t3_pair_03_f1_prelude_x_f8_composable_when() {
    let src = r#"
module test::p03;
use kalpa::prelude;

state A { @default Zero, One, Two }

sys setup { spawn { Transform {} }; }
sys advance(time: &FrameTime) {
    let dt = time.dt;
    query(tf: &mut Transform).update(|c| { c.tf.translation.x += dt; });
}

schedule Startup { setup }
schedule Update when in_state(A::One) || in_state(A::Two) { advance }
"#;
    assert_full_pipeline_clean("t3_pair_03", src);
}

#[test]
fn t3_pair_04_f2_opt_mut_x_f5_destructured_closure() {
    let src = r#"
module test::p04;

component Hp { cur: f32 = 10.0 }
component Shield { pts: f32 = 5.0 }

sys setup {
    spawn { Hp {}, Shield {} };
    spawn { Hp {} };
}

sys tick {
    query(hp: &mut Hp, sh: Option<&mut Shield>)
        .filter(|(_, sh)| sh.is_some())
        .update(|(hp, sh)| {
            if let Some(s) = sh {
                s.pts -= 1.0;
            }
            hp.cur += 0.5;
        });
}
schedule Startup { setup }
schedule Update { tick }
"#;
    assert_full_pipeline_clean("t3_pair_04", src);
}

#[test]
fn t3_pair_05_f2_opt_x_f10_self_contained_fsm() {
    let src = r#"
module test::p05;
use kalpa::prelude;

@sparse component Shield { pts: f32 = 10.0 }
component BossData { exposed_ticks: u32 = 0 }

fsm Boss for entity require(Transform) query(tf: &mut Transform, sh: Option<&Shield>, bd: &mut BossData) {
    @default Guarded {
        tick |(tf, sh, _)| {
            if sh.is_some() {
                tf.translation.y = 1.0;
            }
        }
    },
    Exposed {
        on_enter |(tf, _, _)| { tf.translation.y = 0.0; }
        tick |(_, _, bd)| { bd.exposed_ticks += 1_u32; }
    },
    transition Guarded -> Exposed when |(_, sh, _)| sh.is_none();
}

sys setup { spawn { Boss::Guarded, Transform {}, Shield {}, BossData {} }; }
schedule Startup { setup }
schedule FixedUpdate { Boss }
"#;
    assert_full_pipeline_clean("t3_pair_05", src);
}

#[test]
fn t3_pair_06_f3_sparse_array_x_f4_int_inference() {
    let src = r#"
module test::p06;

component Buf { lanes: [u8; 4] = [1: 255, ..] }
resource Sum { total: u32 = 0 }

sys setup { spawn { Buf {} }; }
sys read_buf(sum: &mut Sum) {
    let vals: [u32; 4] = [0: 10, 3: 40, ..];
    query(b: &Buf).for_each(|c| {
        sum.total += vals[0] + vals[3] + (c.b.lanes[1] as u32);
    });
}
schedule Startup { setup }
schedule Update { read_buf }
"#;
    assert_full_pipeline_clean("t3_pair_06", src);
}

#[test]
fn t3_pair_07_f3_sparse_array_x_f7_prefab_override() {
    let src = r#"
module test::p07;
use kalpa::prelude;

prefab FxCube(c: vec4) {
    ShaderUniforms { params: [0: c, 3: vec4::ONE, ..] },
}

sys setup {
    spawn {
        EntityName("fx"),
        ..FxCube(vec4(1.0, 0.0, 0.0, 1.0)),
        ShaderUniforms { params: [0: vec4(0.0, 1.0, 0.0, 1.0), ..] },
    };
}
schedule Startup { setup }
"#;
    assert_full_pipeline_clean("t3_pair_07", src);
}

#[test]
fn t3_pair_08_f4_int_inference_x_f5_destructured_closure() {
    let src = r#"
module test::p08;

component Counter { n: u32 = 0 }
resource Out { prev: u32 = 0 }

sys setup { spawn { Counter {} }; }
sys step(out: &mut Out) {
    query(cnt: &mut Counter).update(|(cnt)| {
        cnt.n += 1;
        let x: u32 = cnt.n - 1;
        out.prev = x;
    });
}
schedule Startup { setup }
schedule Update { step }
"#;
    assert_full_pipeline_clean("t3_pair_08", src);
}

#[test]
fn t3_pair_09_f4_int_inference_x_f6_single_range() {
    let src = r#"
module test::p09;

component Score { waves: u32 = 3 }
tag Wave;

sys setup { spawn { Score { waves: 3 } }; }
sys spawn_waves {
    let Some((_e, stats)) = single(e: Entity, stats: &Score) else { return; };
    spawn_batch(0..stats.waves, |_i| { Wave });
}
sys count_waves { let _n = query(e: Entity).with<Wave>().count(); }

schedule Startup { setup }
schedule Update { spawn_waves, count_waves }
"#;
    assert_full_pipeline_clean("t3_pair_09", src);
}

#[test]
fn t3_pair_10_f4_int_inference_x_f7_prefab_params() {
    let src = r#"
module test::p10;

component Clip { rounds: u8 = 0 }
prefab Ammo(n: u8) { Clip { rounds: n } }

sys setup {
    spawn { ..Ammo(12) };
    let count: u32 = 3;
    spawn_batch(0..count, |i| { ..Ammo(i as u8) });
}
sys check_clips { let _n = query(c: &Clip).count(); }

schedule Startup { setup }
schedule Update { check_clips }
"#;
    assert_full_pipeline_clean("t3_pair_10", src);
}

#[test]
fn t3_pair_11_f5_destructured_x_f6_single() {
    let src = r#"
module test::p11;
use kalpa::prelude;

tag Boss, Proj;
resource Hits { n: u32 = 0 }

sys setup {
    spawn { Boss, Transform { translation: vec3::ZERO } };
    spawn { Proj, Transform { translation: vec3(0.2, 0.0, 0.0) } };
}

sys collide(hits: &mut Hits) {
    let Some((_b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<Boss>() else {
        return;
    };
    query(e: Entity, tf: &Transform).with<Proj>().for_each(|(e, tf)| {
        if length(tf.translation - b_tf.translation) < 1.0 {
            hits.n += 1;
            despawn(e);
        }
    });
}

schedule Startup { setup }
schedule Update { collide }
"#;
    assert_full_pipeline_clean("t3_pair_11", src);
}

#[test]
fn t3_pair_12_f5_destructured_x_f9_immutable() {
    let src_ok = r#"
module test::p12_ok;
use kalpa::prelude;

@immutable component Config { rate: f32 = 2.0 }

sys setup { spawn { Config {}, Transform {} }; }
sys step {
    query(cfg: &Config, tf: &mut Transform).update(|(cfg, tf)| {
        tf.translation.x += cfg.rate;
    });
}
schedule Startup { setup }
schedule Update { step }
"#;
    assert_full_pipeline_clean("t3_pair_12_ok", src_ok);

    let src_err = r#"
module test::p12_err;
use kalpa::prelude;
@immutable component Config { rate: f32 = 2.0 }
sys step {
    query(cfg: &mut Config, tf: &mut Transform).update(|(cfg, _)| {
        cfg.rate = 3.0;
    });
}
schedule Update { step }
"#;
    expect_sema_error_code("t3_pair_12_err", src_err, "E0302");
}

#[test]
fn t3_pair_13_f5_destructured_x_f10_self_contained_fsm() {
    let src = r#"
module test::p13;
use kalpa::prelude;

component AiData { timer: f32 = 0.0, done: bool = false }

fsm UnitFsm for entity require(Transform) query(tf: &mut Transform, ai: &mut AiData) {
    @default Move {
        on_enter |(tf, _)| { tf.translation.y = 1.0; }
        tick |(tf, ai)| {
            tf.translation.x += 0.5;
            ai.timer += 1.0;
        }
        on_exit |(_, ai)| { ai.done = true; }
    },
    Rest,
    transition Move -> Rest when |(_, ai)| ai.timer >= 2.0;
}

sys setup { spawn { UnitFsm::Move, Transform {}, AiData {} }; }
schedule Startup { setup }
schedule FixedUpdate { UnitFsm }
"#;
    assert_full_pipeline_clean("t3_pair_13", src);
}

#[test]
fn t3_pair_14_f6_single_x_f8_composable_when() {
    let src = r#"
module test::p14;

state M { @default Prep, Fight, SuddenDeath }
component Player { hp: f32 = 100.0 }
resource Out { hp: f32 = 0.0 }

sys setup { spawn { Player { hp: 80.0 } }; }
sys resolve(out: &mut Out) {
    let Some(p) = single(p: &Player) else { return; };
    out.hp = p.hp;
}

schedule Startup { setup }
schedule Update when in_state(M::Fight) || in_state(M::SuddenDeath) { resolve }
"#;
    assert_full_pipeline_clean("t3_pair_14", src);
}

#[test]
fn t3_pair_15_f6_single_x_f9_immutable() {
    let src = r#"
module test::p15;

@immutable component BossConfig { armor: f32 = 10.0 }
resource Out { armor: f32 = 0.0 }

sys setup { spawn { BossConfig { armor: 15.0 } }; }
sys read_boss_cfg(out: &mut Out) {
    let Some(cfg) = single(cfg: &BossConfig) else { return; };
    out.armor = cfg.armor;
}

schedule Startup { setup }
schedule Update { read_boss_cfg }
"#;
    assert_full_pipeline_clean("t3_pair_15", src);
}

#[test]
fn t3_pair_16_f6_single_x_f10_fsm_nested_query_conflict_and_companion() {
    let src_conflict = r#"
module test::p16_err;
use kalpa::prelude;
tag Player;
component AiData { v: f32 = 0.0 }
fsm BadFsm for entity require(Transform) query(tf: &mut Transform, ai: &mut AiData) {
    @default A {
        tick |(tf, _)| {
            let Some((_p, ptf)) = single(e: Entity, tf: &Transform).with<Player>() else { return; };
            tf.translation.x = ptf.translation.x;
        }
    },
}
schedule FixedUpdate { BadFsm }
"#;
    expect_sema_error_code("t3_pair_16_err", src_conflict, "E0201");

    let src_ok = r#"
module test::p16_ok;
use kalpa::prelude;
tag Player;
component AiData { target_x: f32 = 0.0 }
fsm CompanionFsm for entity require(Transform) query(tf: &mut Transform, ai: &AiData) {
    @default Chase {
        tick |(tf, ai)| { tf.translation.x = ai.target_x; }
    },
}
sys sync_target {
    let Some((_e, ptf)) = single(e: Entity, tf: &Transform).with<Player>() else { return; };
    query(ai: &mut AiData).update(|(ai)| { ai.target_x = ptf.translation.x; });
}
sys setup {
    spawn { Player, Transform { translation: vec3(4.0, 0.0, 0.0) } };
    spawn { CompanionFsm::Chase, Transform {}, AiData {} };
}
schedule Startup { setup }
schedule FixedUpdate { sync_target, CompanionFsm }
"#;
    assert_full_pipeline_clean("t3_pair_16_ok", src_ok);
}

#[test]
fn t3_pair_17_f7_prefab_x_f9_immutable() {
    let src = r#"
module test::p17;

@immutable component ArchetypeId { kind: u8 = 1 }
prefab Unit(k: u8) { ArchetypeId { kind: k } }
resource Sum { total: u32 = 0 }

sys setup {
    spawn { ..Unit(1) };
    spawn { ..Unit(1), ArchetypeId { kind: 2 } };
}

sys tally(sum: &mut Sum) {
    query(a: &ArchetypeId).for_each(|(a)| {
        sum.total += a.kind as u32;
    });
}

schedule Startup { setup }
schedule Update { tally }
"#;
    assert_full_pipeline_clean("t3_pair_17", src);
}

#[test]
fn t3_pair_18_f7_prefab_x_f10_self_contained_fsm() {
    let src = r#"
module test::p18;
use kalpa::prelude;

component BotData { steps: u32 = 0 }

fsm BotFsm for entity require(Transform) query(tf: &mut Transform, d: &mut BotData) {
    @default Patrol {
        tick |(tf, d)| {
            tf.translation.x += 1.0;
            d.steps += 1;
        }
    },
    Stop,
    transition Patrol -> Stop when |(_, d)| d.steps >= 3;
}

prefab Bot(pos: vec3) {
    Transform { translation: pos },
    BotFsm::Patrol,
    BotData {},
}

sys setup {
    spawn_batch(0..3, |i| { ..Bot(vec3(i as f32, 0.0, 0.0)) });
}

schedule Startup { setup }
schedule FixedUpdate { BotFsm }
"#;
    assert_full_pipeline_clean("t3_pair_18", src);
}

#[test]
fn t3_pair_19_f8_composable_when_x_f10_fsm() {
    let src = r#"
module test::p19;
use kalpa::prelude;

state Game { @default Menu, Play }
state Sub { @default Live, Cutscene }
component Boss { rage: u32 = 0 }

fsm BossFsm for entity query(b: &mut Boss) {
    @default Calm {
        tick |(b)| { b.rage += 1; }
    },
    Enraged,
    transition Calm -> Enraged when |(b)| b.rage >= 5;
}

sys setup { spawn { BossFsm::Calm, Boss {} }; }

schedule Startup { setup }
schedule FixedUpdate when in_state(Game::Play) && !in_state(Sub::Cutscene) {
    BossFsm,
}
"#;
    assert_full_pipeline_clean("t3_pair_19", src);
}

#[test]
fn t3_pair_20_f2_opt_x_f6_single() {
    let src = r#"
module test::p20;

tag Boss;
component Shield { pts: f32 = 10.0 }
resource Out { shielded: u32 = 0, unshielded: u32 = 0 }

sys setup {
    spawn { Boss, Shield { pts: 20.0 } };
}

sys probe(out: &mut Out) {
    let Some((_e, sh)) = single(e: Entity, sh: Option<&Shield>).with<Boss>() else {
        return;
    };
    if sh.is_some() {
        out.shielded += 1;
    } else if sh.is_none() {
        out.unshielded += 1;
    }
}

schedule Startup { setup }
schedule Update { probe }
"#;
    assert_full_pipeline_clean("t3_pair_20", src);
}

#[test]
fn t3_pair_21_f1_to_f10_all_features_combined_pipeline() {
    let src = r#"
module test::p21_all;
use kalpa::prelude;

state Mode { @default Idle, Active, Over }
state Pause { @default Running, Paused }

@immutable component UnitSpec { speed: f32 = 3.0 }
@sparse component Armor { pts: f32 = 10.0 }
component Actor { ticks: u32 = 0 }
resource Score { value: u32 = 0 }

fsm ActorFsm for entity require(Transform, UnitSpec) query(tf: &mut Transform, spec: &UnitSpec, arm: Option<&Armor>, act: &mut Actor) {
    @default Advance {
        on_enter |(_, _, _, act)| { act.ticks = 1; }
        tick |(tf, spec, arm, act)| {
            let mul = if arm.is_some() { 1.0 } else { 2.0 };
            tf.translation.x += spec.speed * mul;
            act.ticks += 1;
        }
    },
    Rest,
    transition Advance -> Rest when |(_, _, _, act)| act.ticks >= 4;
}

prefab Trooper(pos: vec3) {
    Transform { translation: pos },
    UnitSpec { speed: 2.5 },
    ShaderUniforms { params: [0: vec4::ONE, ..] },
    ActorFsm::Advance,
    Actor {},
}

sys setup {
    spawn_batch(0..2, |i| { ..Trooper(vec3(i as f32, 0.0, 0.0)) });
}

sys tally(score: &mut Score) {
    let Some((_, tf)) = single(e: Entity, tf: &Transform) else {
        return;
    };
    if tf.translation.x > 0.0 {
        score.value += 1;
    }
}

schedule Startup { setup }
schedule FixedUpdate when (in_state(Mode::Active) || in_state(Mode::Over)) && !in_state(Pause::Paused) {
    ActorFsm,
    tally,
}
"#;
    assert_full_pipeline_clean("t3_pair_21", src);
}

// ============================================================================
// TIER 4: REALISTIC REAL-WORLD APPLICATION SCENARIOS (All 6 Scenarios)
// ============================================================================

#[test]
fn t4_app_01_boss_arena() {
    let src = r##"
@meta(title: "V0.2 Boss Arena", color: "#f97316")
module v02::boss_arena;
use kalpa::prelude;

state Match { @default Fighting, Victory, Defeat }
substate BossPhase of Match::Fighting { @default PhaseOne, Enraged }

tag Player, Boss, Minion, Bolt;
relation TargetOf;

component Health { cur: f32 = 100.0, max: f32 = 100.0 }
@sparse component Shield { pts: f32 = 40.0 }
component BossBrain { timer: f32 = 1.0, enraged_spawned: bool = false }
component Proj require(Transform) { vel: vec3 = vec3::ZERO, dmg: f32 = 15.0, friendly: bool = true, life: f32 = 2.0 }
resource ArenaStats { score: i32 = 0, hits: u32 = 0, restarts: u32 = 0 }

entity event Hit { dmg: f32 }
message Feed { pts: i32 }

prefab Projectile(pos: vec3, vel: vec3, dmg: f32, friendly: bool) {
    DespawnOnExit(Match::Fighting),
    Transform { translation: pos },
    Proj { vel: vel, dmg: dmg, friendly: friendly, life: 1.5 },
    SurfaceParams { base_color: vec4(0.25, 0.95, 1.0, 1.0), unlit: 1 },
}

fsm BossAi for entity require(Transform, Health) query(tf: &Transform, ai: &mut BossBrain, sh: Option<&Shield>, hp: &Health) {
    @default Orbiting {
        tick |(tf, ai, _, _)| {
            ai.timer -= 0.1;
            let _x = tf.translation.x;
        }
    },
    Staggered {
        on_enter |(_, ai, _, _)| { ai.timer = 1.0; }
        tick |(_, ai, _, _)| { ai.timer -= 0.1; }
    },
    transition Orbiting -> Staggered when |(_, _, sh, _)| sh.is_none();
    transition Staggered -> Orbiting when |(_, ai, _, hp)| ai.timer <= 0.0 && hp.cur > 0.0;
}

sys spawn_arena {
    spawn {
        EntityName("player"),
        DespawnOnExit(Match::Fighting),
        Player,
        Health { cur: 100.0, max: 100.0 },
        Transform { translation: vec3(0.0, 0.7, 5.0) },
    };
    spawn {
        EntityName("boss"),
        DespawnOnExit(Match::Fighting),
        Boss,
        BossAi::Orbiting,
        BossBrain {},
        Health { cur: 200.0, max: 200.0 },
        Shield { pts: 30.0 },
        Transform { translation: vec3(0.0, 1.0, -4.0) },
        ShaderUniforms { params: [0: vec4(1.0, 0.4, 0.2, 1.0), ..] },
        SurfaceAssets { frag_shader: "shaders/toon_rim.wesl", tex_paths: [0: "textures/boss.png", ..] },
        children [
            spawn {
                EntityName("boss_light"),
                Transform { translation: vec3(0.0, 2.0, 0.0) },
                LightParams { intensity: 50000.0 },
            },
        ],
    };
}

sys spawn_minions {
    let count: u32 = 3;
    spawn_batch(0..count, |i| {
        DespawnOnExit(Match::Fighting),
        Minion,
        Health { cur: 30.0, max: 30.0 },
        Transform { translation: vec3((i as f32 - 1.0) * 3.0, 1.0, -6.0) },
    });
}

on add<Bolt>(bolt: Entity) {
    let Some((boss_e, _)) = single(e: Entity, tf: &Transform).with<Boss>() else { return; };
    add_relation<TargetOf>(bolt, boss_e);
}

on remove<Shield>(_target: Entity) {
    send(Feed { pts: 50 });
}

on Hit(ev, target: Entity, stats: &mut ArenaStats) {
    let mut dmg = ev.dmg;
    query(hp: &mut Health, sh: ?&mut Shield).entity(target).update(|(hp, sh)| {
        if let Some(s) = sh {
            let absorbed = min(s.pts, dmg);
            s.pts -= absorbed;
            dmg -= absorbed;
            if s.pts <= 0.0 {
                remove<Shield>(target);
            }
        }
        if dmg > 0.0 {
            hp.cur = max(0.0, hp.cur - dmg);
            if hp.cur <= hp.max * 0.5 && hp.cur > 0.0 {
                set_state(BossPhase::Enraged);
            }
            if hp.cur <= 0.0 {
                set_state(Match::Victory);
            }
        }
    });
    stats.hits += 1;
}

sys fire_salvo(input: &InputSnapshot) {
    let Some((_, p_tf)) = single(e: Entity, tf: &Transform).with<Player>() else { return; };
    if input.just_pressed(Key::J) {
        spawn {
            Bolt,
            ..Projectile(p_tf.translation, vec3(0.0, 0.0, -20.0), 22.0, true),
            Proj { life: 2.8 },
        };
    }
}

sys move_and_hit {
    let Some((b_ent, b_tf)) = single(e: Entity, tf: &Transform).with<Boss>() else { return; };
    query(e: Entity, tf: &mut Transform, p: &mut Proj).update(|(e, tf, p)| {
        tf.translation += p.vel * 0.05;
        p.life -= 0.05;
        if p.friendly && length(tf.translation - b_tf.translation) < 1.5 {
            trigger(b_ent, Hit { dmg: p.dmg });
            send(Feed { pts: 25 });
            despawn(e);
        } else if p.life <= 0.0 {
            despawn(e);
        }
    });
}

sys tally_feed(stats: &mut ArenaStats) {
    stats.score += messages<Feed>().reduce(0, |acc, m| acc + m.pts);
}

sys restart_match(input: &InputSnapshot, stats: &mut ArenaStats) {
    if input.just_pressed(Key::Enter) {
        stats.restarts += 1;
        set_state(Match::Fighting);
    }
}

schedule OnEnter(Match::Fighting) { spawn_arena }
schedule OnEnter(BossPhase::Enraged) { spawn_minions }
schedule Update when in_state(Match::Victory) || in_state(Match::Defeat) { restart_match }
schedule FixedUpdate when in_state(BossPhase::PhaseOne) || in_state(BossPhase::Enraged) {
    chain Loop { fire_salvo, move_and_hit, BossAi, tally_feed }
}
"##;
    assert_full_pipeline_clean("t4_app_01_boss_arena", src);
}

#[test]
fn t4_app_02_tower_defense() {
    let src = r##"
@meta(title: "V0.2 Tower Defense", color: "#22c55e")
module v02::tower_defense;
use kalpa::prelude;

state TdMatch { @default Active, Defeat }
tag TowerTag, CreepTag, NexusTag;

const WAVE_SCALE: [f32; 4] = [0: 1.5, 2: 3.0, ..];

@immutable component TowerSpec { range: f32 = 5.0, dmg: f32 = 12.0, tier: u8 = 1 }
component TowerCd { remaining: f32 = 0.0 }
component CreepHp { hp: f32 = 30.0, slow_timer: f32 = 0.0 }
component Nexus { hp: f32 = 20.0 }
resource TdStats { wave: u32 = 0, kills: u32 = 0 }
resource ActiveVolley { active: bool = false, pos: vec3 = vec3::ZERO, range: f32 = 0.0, dmg: f32 = 0.0 }

fsm CreepFsm for entity require(Transform) query(tf: &mut Transform, hp: &mut CreepHp) {
    @default Marching {
        tick |(tf, _)| { tf.translation.x += 1.0; }
    },
    Slowed {
        on_enter |(_, hp)| { hp.slow_timer = 2.0; }
        tick |(tf, hp)| {
            tf.translation.x += 0.4;
            hp.slow_timer -= 0.5;
        }
        on_exit |(_, hp)| { hp.slow_timer = 0.0; }
    },
    ReachedGoal,
    transition Marching -> Slowed when |(_, hp)| hp.slow_timer > 0.0;
    transition Slowed -> Marching when |(_, hp)| hp.slow_timer <= 0.0;
    transition Marching -> ReachedGoal when |(tf, _)| tf.translation.x >= 10.0;
}

prefab Tower(pos: vec3, tier: u8) {
    DespawnOnExit(TdMatch::Active),
    TowerTag,
    Transform { translation: pos },
    TowerSpec { range: 6.0, dmg: 12.0 * (tier as f32), tier: tier },
    TowerCd {},
    children [
        spawn {
            Transform { translation: vec3(0.0, 1.5, 0.0) },
            LightParams { intensity: 40000.0 },
        },
    ],
}

prefab Creep(pos: vec3, hp: f32) {
    DespawnOnExit(TdMatch::Active),
    CreepTag,
    CreepFsm::Marching,
    Transform { translation: pos },
    CreepHp { hp: hp },
}

sys setup_board(stats: &mut TdStats) {
    spawn { EntityName("nexus"), DespawnOnExit(TdMatch::Active), NexusTag, Nexus { hp: 20.0 }, Transform { translation: vec3(10.0, 0.0, 0.0) } };
    spawn { EntityName("tower_0"), ..Tower(vec3(3.0, 0.0, 0.0), 1) };
    let count: u32 = 3;
    let hp_mul = WAVE_SCALE[stats.wave as usize];
    spawn_batch(0..count, |i| { ..Creep(vec3(-(i as f32), 0.0, 0.0), 30.0 * hp_mul) });
}

sys upgrade_towers(input: &InputSnapshot) {
    if input.just_pressed(Key::U) {
        query(e: Entity, spec: &TowerSpec).with<TowerTag>().for_each(|(e, spec)| {
            if spec.tier == 1 {
                insert(e, { TowerSpec { range: spec.range + 2.0, dmg: spec.dmg * 2.0, tier: 2 } });
            }
        });
    }
}

sys towers_fire(volley: &mut ActiveVolley) {
    volley.active = false;
    query(tf: &Transform, spec: &TowerSpec, cd: &mut TowerCd).with<TowerTag>().update(|(tf, spec, cd)| {
        if cd.remaining > 0.0 {
            cd.remaining -= 0.5;
        } else if !volley.active {
            volley.active = true;
            volley.pos = tf.translation;
            volley.range = spec.range;
            volley.dmg = spec.dmg;
            cd.remaining = 1.0;
        }
    });
}

sys apply_volley(volley: &ActiveVolley, stats: &mut TdStats) {
    if !volley.active {
        return;
    }
    query(ce: Entity, ctf: &Transform, chp: &mut CreepHp).with<CreepTag>().update(|(ce, ctf, chp)| {
        if length(ctf.translation - volley.pos) <= volley.range {
            chp.hp -= volley.dmg;
            if chp.hp <= 0.0 {
                stats.kills += 1;
                despawn(ce);
            }
        }
    });
}

sys check_nexus {
    let Some(nex) = single(n: &Nexus).with<NexusTag>() else { return; };
    if nex.hp <= 0.0 {
        set_state(TdMatch::Defeat);
    }
}

schedule OnEnter(TdMatch::Active) { setup_board }
schedule FixedUpdate when in_state(TdMatch::Active) {
    chain Loop {
        upgrade_towers,
        CreepFsm,
        towers_fire,
        apply_volley,
        check_nexus,
    }
}
"##;
    assert_full_pipeline_clean("t4_app_02_tower_defense", src);
}

#[test]
fn t4_app_03_shader_grid_lab() {
    let src = r##"
@meta(title: "V0.2 Shader Grid Lab", color: "#a855f7")
module v02::shader_grid_lab;
use kalpa::prelude;

state LabMode { @default Live, Static }
state PauseState { @default Running, Paused }

tag GridTile;
@immutable component GridCoord { col: u8 = 0, row: u8 = 0 }
component TilePhase { phase: f32 = 0.0 }
resource LabStats { uniform_tiles: u32 = 0, plain_tiles: u32 = 0 }

sys spawn_grid {
    let rows: u32 = 4;
    for r in 0..rows {
        let _r = r;
    }
    spawn_batch(0..8, |i| {
        GridTile,
        GridCoord { col: (i % 4) as u8, row: (i / 4) as u8 },
        TilePhase { phase: (i as f32) * 0.2 },
        Transform { translation: vec3((i % 4) as f32, 0.0, (i / 4) as f32) },
        ShaderUniforms { params: [0: vec4(1.0, 0.0, 0.0, 1.0), 4: vec4(0.0, 1.0, 0.0, 1.0), ..] },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl", tex_paths: [0: "tiles/a.png", ..] },
    });
    spawn_batch(0..8, |i| {
        GridTile,
        GridCoord { col: (i % 4) as u8, row: ((i / 4) + 2) as u8 },
        TilePhase { phase: (i as f32) * 0.1 },
        Transform { translation: vec3((i % 4) as f32, 0.0, ((i / 4) + 2) as f32) },
    });
}

@par
sys animate_tiles(time: &FrameTime) {
    let t = time.elapsed as f32;
    query(coord: &GridCoord, ph: &TilePhase, tf: &mut Transform, uni: Option<&mut ShaderUniforms>)
        .with<GridTile>()
        .update(|(coord, ph, tf, uni)| {
            tf.translation.y = sin(t + ph.phase + (coord.col as f32) * 0.2);
            if let Some(u) = uni {
                u.params[0] = vec4(t, ph.phase, coord.row as f32, 1.0);
            }
        });
}

sys count_variants(stats: &mut LabStats) {
    stats.uniform_tiles = query(u: Option<&ShaderUniforms>).with<GridTile>().filter(|(u)| u.is_some()).count() as u32;
    stats.plain_tiles = query(u: Option<&ShaderUniforms>).with<GridTile>().filter(|(u)| u.is_none()).count() as u32;
}

schedule Startup { spawn_grid }
schedule FixedUpdate when in_state(LabMode::Live) && !in_state(PauseState::Paused) {
    animate_tiles,
    count_variants,
}
"##;
    assert_full_pipeline_clean("t4_app_03_shader_grid_lab", src);
}

#[test]
fn t4_app_04_squad_tactics() {
    let src = r##"
@meta(title: "V0.2 Squad Tactics", color: "#38bdf8")
module v02::squad_tactics;
use kalpa::prelude;

state Turn { @default Player, Reaction, Enemy }
state Overlay { @default None, Modal }

tag CursorTag, SquadTag;
component UnitStats { hp: i32 = 10, ap: u8 = 2, move_done: bool = false }
@sparse component Buff { bonus: i32 = 5 }
resource TacticsState { total_hp: i32 = 0, transitions: u32 = 0 }
message TurnEvent { code: u8 = 1 }

fsm UnitState for entity require(Transform, UnitStats) query(tf: &mut Transform, st: &mut UnitStats) {
    @default Ready {
        tick |(tf, _)| { tf.translation.y = 0.0; }
    },
    Moving {
        on_enter |(tf, _)| { tf.translation.y = 0.5; }
        tick |(tf, st)| {
            tf.translation.x += 1.0;
            st.move_done = true;
        }
        on_exit |(_, st)| {
            if st.ap > 0 { st.ap -= 1; }
            send(TurnEvent { code: 2 });
        }
    },
    Exhausted {
        on_enter |(tf, _)| { tf.translation.y = 0.1; }
    },
    transition Ready -> Moving when |(_, st)| st.ap > 0 && !st.move_done;
    transition Moving -> Exhausted when |(_, st)| st.move_done;
}

prefab SquadMember(pos: vec3, hp: i32) {
    SquadTag,
    UnitState::Ready,
    Transform { translation: pos },
    UnitStats { hp: hp, ap: 2 },
}

prefab SquadLeader(pos: vec3) {
    ..SquadMember(pos, 25),
    Buff { bonus: 10 },
}

sys setup {
    spawn { EntityName("cursor"), CursorTag, Transform { translation: vec3(1.0, 0.0, 0.0) } };
    spawn { EntityName("leader"), ..SquadLeader(vec3::ZERO) };
    spawn { EntityName("member"), ..SquadMember(vec3(2.0, 0.0, 0.0), 15) };
}

sys apply_cursor_and_buffs(ts: &mut TacticsState) {
    ts.total_hp = query(st: &UnitStats).reduce(0, |acc, (st,)| acc + st.hp);
    query(st: &mut UnitStats, buf: Option<&mut Buff>).update(|(st, buf)| {
        if buf.is_some() {
            if let Some(b) = buf {
                st.hp += b.bonus;
                b.bonus = 0;
            }
        }
    });
    let Some((_cursor_e, cursor_tf)) = single(e: Entity, tf: &Transform).with<CursorTag>() else {
        return;
    };
    if cursor_tf.translation.x >= 0.0 {
        ts.transitions += messages<TurnEvent>().reduce(0_u32, |acc, m| acc + (m.code as u32));
    }
}

schedule Startup { setup }
schedule FixedUpdate when (in_state(Turn::Player) || in_state(Turn::Reaction)) && !in_state(Overlay::Modal) {
    chain Loop {
        UnitState,
        apply_cursor_and_buffs,
    }
}
"##;
    assert_full_pipeline_clean("t4_app_04_squad_tactics", src);
}

#[test]
fn t4_app_05_asset_cascade_game() {
    // Validates the standalone main module (and shared_prefabs counterpart) through the full
    // compiler pipeline; cross-file `AssetServer` DAG cascade & LKG rollback run in `v02_e2e_runtime.rs`.
    let shared_src = r#"
module v02::shared_prefabs;
use kalpa::prelude;

@immutable component UnitRole { kind: u8 = 1 }
component Health { hp: f32 = 50.0 }

prefab Sentinel(pos: vec3) {
    EntityName("sentinel"),
    Transform { translation: pos },
    UnitRole { kind: 2 },
    Health { hp: 80.0 },
    ShaderUniforms { params: [0: vec4::ONE, ..] },
}
"#;
    let parsed_shared = parse(shared_src);
    assert!(parsed_shared.diagnostics.is_empty());
    let (mir_shared, w_shared) =
        analyze_with_warnings(&parsed_shared, &HostSchema::standard()).expect("shared sema");
    assert!(w_shared.is_empty());
    assert_wasm_valid(
        "t4_app_05_shared",
        &compile_wasm(&mir_shared).expect("shared wasm").wasm_bytes,
    );

    let main_src = r#"
module v02::asset_cascade_game;
use kalpa::prelude;
use v02::shared_prefabs;

state WaveState { @default Active, Paused }
@immutable component UnitRole { kind: u8 = 1 }
component Health { hp: f32 = 50.0 }
resource GameScore { count: u32 = 0 }

fsm SentinelFsm for entity require(Transform, Health) query(tf: &mut Transform, hp: &Health) {
    @default Guard {
        tick |(tf, _)| { tf.translation.y += 0.25; }
    },
    Downed,
    transition Guard -> Downed when |(_, hp)| hp.hp <= 0.0;
}

prefab Sentinel(pos: vec3) {
    EntityName("sentinel"),
    SentinelFsm::Guard,
    Transform { translation: pos },
    UnitRole { kind: 2 },
    Health { hp: 80.0 },
    ShaderUniforms { params: [0: vec4::ONE, ..] },
}

sys setup {
    spawn { ..Sentinel(vec3(1.0, 0.0, 0.0)) };
}

sys update_score(score: &mut GameScore) {
    let Some(role) = single(r: &UnitRole) else { return; };
    score.count += role.kind as u32;
}

schedule Startup { setup }
schedule FixedUpdate when in_state(WaveState::Active) && !in_state(WaveState::Paused) {
    SentinelFsm,
    update_score,
}
"#;
    assert_full_pipeline_clean("t4_app_05_main", main_src);
}

#[test]
fn t4_app_06_cube_modernized() {
    let src = r##"
@meta(title: "Kalpa Live Cube Sandbox v0.2", color: "#38bdf8")
module v02::cube_modernized;
use kalpa::prelude;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag Cube, Frozen, Pillar;

component CubeMotion require(Transform) {
    euler: vec3 = vec3::ZERO,
    active: bool = true,
}

resource SandboxConfig {
    orbit_speed: f32 = 1.4,
    pulse_amp: f32 = 0.28,
}

fn pulse_01(t: f32, freq: f32) -> f32 {
    0.5 + 0.5 * sin(t * freq)
}

prefab PillarTile(x: f32) {
    Pillar,
    Transform { translation: vec3(x, 0.5, -4.0) },
    MeshSource { kind: 0, dims: vec4(0.5, 1.0, 0.5, 0.0) },
    SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
}

prefab HeroCube(pos: vec3) {
    EntityName("hero_cube"),
    Cube,
    CubeMotion {},
    Transform { translation: pos },
    MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },
    SurfaceParams { base_color: COLOR_CYAN, metallic: 0.35, roughness: 0.25 },
    SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    children [
        spawn {
            EntityName("orbit_light"),
            Transform { translation: vec3(1.8, 1.5, 1.8) },
            LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
        },
    ],
}

sys setup_scene {
    spawn { ..HeroCube(vec3(0.0, 1.35, 0.0)) };
    let count: u32 = 12;
    spawn_batch(0..count, |i| {
        ..PillarTile((i as f32 - 5.5) * 1.4),
    });
}

@par
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;

    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .without<Frozen>()
        .filter(|(m, _, _)| m.active)
        .probe("active_cubes")
        .update(|(m, tf, surf)| {
            tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * amp, sin(t * speed) * 0.75);
            m.euler += vec3(0.65, 1.35, 0.35) * dt;
            tf.rotation = math::quat_from_euler(m.euler);
            surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, pulse_01(t, 1.8));
            debug::gizmo_sphere(tf.translation, 0.08, COLOR_CYAN);
        });
}

sys verify_scene {
    let clamped = query(e: Entity, tf: &mut Transform)
        .with<Cube>()
        .filter(|(_, tf)| tf.translation.y < 0.0)
        .update(|(e, tf)| {
            warn!("Clamping cube {} above floor (y={})", e, tf.translation.y);
            tf.translation.y = 1.35;
        });
    assert!(clamped == 0, "Detected cubes below floor plane!");
}

schedule Startup { setup_scene }
schedule FixedUpdate {
    set Motion { orbit_cubes }
    once verify_scene,
}
"##;
    assert_full_pipeline_clean("t4_app_06_cube_modernized", src);
}
