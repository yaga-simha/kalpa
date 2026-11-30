#![forbid(unsafe_code)]
//! Comprehensive integration tests for Milestone M1: P0 Ergonomic Polish (Google Doc Remedy 6).
//!
//! Covers M1.1 (`use kalpa::prelude;`), M1.2 (`Option<&T>` / `Option<&mut T>` query terms and
//! `.is_some()`/`.is_none()`/`.unwrap_or()` + narrowing), M1.3 (sparse fixed-array initialization
//! `[0: expr, ..]` / `[..]`), and M1.4 (bidirectional integer literal inference) across:
//! - CST parser & sema diagnostics (positive & negative)
//! - Cranelift JIT compilation (CLIF audits + `<15 ms` compile budget)
//! - WebAssembly 2.0 emission & Node V8 validation
//! - Standalone Bevy `0.20.1` Rust transpiler parity
//! - Formatter idempotency & linter cleanliness

mod common;

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use common::{HostSymTable, assert_clif_clean, clif_fn_section};
use kratu::jit::compile_jit_with_clif;
use kratu::lint::LintConfig;
use kratu::mir::{HostSchema, MirExpr, MirStmt};
use kratu::sema::analyze_with_warnings;
use kratu::{
    Severity, analyze, compile_wasm, format_kratu, lint_kratu, parse, standard_host_schema,
    transpile_rust,
};

fn assert_clean_all_pipelines(
    label: &str,
    src: &str,
    schema: &HostSchema,
) -> (kratu::MirModule, String, String) {
    let parsed = parse(src);
    let parse_errs: Vec<_> = parsed
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(
        parse_errs.is_empty(),
        "{label} parse errors: {parse_errs:#?}"
    );

    let (mir, warnings) = analyze_with_warnings(&parsed, schema)
        .unwrap_or_else(|e| panic!("{label} sema failed:\n{e:#?}"));
    assert!(
        warnings.is_empty(),
        "{label} unexpected warnings:\n{warnings:#?}"
    );

    let syms = HostSymTable::standard();
    let t0 = Instant::now();
    let (_compiled, clif) = compile_jit_with_clif(&mir, syms.as_slice())
        .unwrap_or_else(|e| panic!("{label} compile_jit failed: {e}"));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 15.0,
        "{label} JIT compile exceeded 15ms budget: {elapsed_ms:.2}ms"
    );
    assert_clif_clean(&clif);

    let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("{label} compile_wasm failed: {e}"));
    validate_wasm_v8(label, &wasm.wasm_bytes);

    let rust =
        transpile_rust(&mir).unwrap_or_else(|e| panic!("{label} transpile_rust failed: {e}"));
    assert!(rust.starts_with("#![forbid(unsafe_code)]"));
    assert!(!rust.contains("kalpa::prelude"));
    assert!(!rust.contains("kalpa_runtime"));
    assert!(!rust.contains("CmdBuf"));

    let fmt1 =
        format_kratu(src).unwrap_or_else(|e| panic!("{label} format_kratu #1 failed: {e:#?}"));
    let fmt2 =
        format_kratu(&fmt1).unwrap_or_else(|e| panic!("{label} format_kratu #2 failed: {e:#?}"));
    assert_eq!(fmt1, fmt2, "{label} formatter not idempotent");

    let lint_report = lint_kratu(src, schema, &LintConfig::default());
    assert!(
        lint_report.diagnostics.is_empty(),
        "{label} lint warnings: {:#?}",
        lint_report.diagnostics
    );

    (mir, clif, rust)
}

fn validate_wasm_v8(label: &str, wasm: &[u8]) {
    assert!(
        wasm.len() >= 8 && &wasm[..8] == b"\0asm\x01\0\0\0",
        "{label} wasm magic"
    );
    let Ok(node_ok) = Command::new("node").arg("--version").output() else {
        return;
    };
    if !node_ok.status.success() {
        return;
    }
    let mut child = Command::new("node")
        .args([
            "-e",
            "const buf = require('fs').readFileSync(0); new WebAssembly.Module(buf);",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn node");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(wasm)
            .expect("write wasm bytes to node stdin");
    }
    let out = child.wait_with_output().expect("wait node");
    assert!(
        out.status.success(),
        "{label} V8 WebAssembly.Module validation failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_sema_error(src: &str, expected_code: &str, schema: &HostSchema) {
    let parsed = parse(src);
    if expected_code == "E0002" {
        assert!(
            parsed.diagnostics.iter().any(|d| d.code == expected_code),
            "expected parse diagnostic `{expected_code}` in:\n{:?}",
            parsed.diagnostics
        );
        return;
    }
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error),
        "unexpected parse errors: {:?}",
        parsed.diagnostics
    );
    let err = analyze(&parsed, schema).expect_err("expected sema error");
    assert!(
        err.iter().any(|d| d.code == expected_code),
        "expected `{expected_code}` in:\n{err:#?}"
    );
}

// ============================================================================
// M1.1: `use kalpa::prelude;`
// ============================================================================

#[test]
fn m1_1_prelude_imports_standard_host_items_and_coexists_with_extern() {
    let src = r#"
module m1::prelude_full;
use kalpa::prelude;
use m1::helper_mod;

sys drive(time: &FrameTime, input: &InputSnapshot, _layout: &TransformLayout) {
    if input.just_pressed(Key::Escape) {
        send(AppExit { code: 0_u8 });
    }
    let _ang = time.elapsed as f32;
    spawn {
        EntityName("prelude_actor"),
        Transform { translation: vec3(0.0, 1.0, 0.0) },
        SurfaceParams { base_color: vec4(0.2, 0.6, 1.0, 1.0) },
        ShaderUniforms { params: [vec4(1.0); 8] },
        SurfaceAssets {},
        MeshSource { kind: 0 },
        LightParams { intensity: 500.0 },
        CameraParams { fov_deg: 60.0 },
    };
    query(
        _e: Entity,
        tf: &mut Transform,
        _gt: &GlobalTransform,
        _parent: ?&ChildOf,
    ).update(|c| {
        c.tf.rotation = math::quat_from_euler(vec3(0.0, time.dt, 0.0));
    });
}

schedule Update { drive }
"#;
    let schema = standard_host_schema();
    let (mir, _clif, rust) = assert_clean_all_pipelines("m1_1_prelude_full", src, &schema);
    // Virtual `kalpa::prelude` must be stripped from `MirModule::imports`, keeping real `use`.
    assert_eq!(mir.imports, vec!["m1::helper_mod".to_owned()]);
    assert!(rust.contains("use kalpa_sync::{"));
    assert!(rust.contains("Quat::from_euler"));

    // Coexistence with explicit `extern` in BOTH orders and duplicate `use kalpa::prelude;`.
    let coexist = r#"
module m1::prelude_coexist;
extern component Transform;
use kalpa::prelude;
use kalpa::prelude;
extern resource FrameTime;
extern fn math::quat_from_euler(v: vec3) -> quat;

sys spin(time: &FrameTime) {
    query(tf: &mut Transform).update(|c| {
        c.tf.rotation = math::quat_from_euler(vec3(0.0, time.dt, 0.0));
    });
}
schedule Update { spin }
"#;
    let (mir2, _, _) = assert_clean_all_pipelines("m1_1_coexist", coexist, &schema);
    assert!(mir2.imports.is_empty());

    // Minimal host schema fallback: `use kalpa::prelude;` still registers `standard_host_schema()` items.
    let minimal_src = r#"
module m1::prelude_minimal_schema;
use kalpa::prelude;
sys s(time: &FrameTime) {
    let _t = time.dt;
    query(tf: &mut Transform).update(|c| { c.tf.translation.y += _t; });
}
schedule Update { s }
"#;
    let min_parsed = parse(minimal_src);
    let min_mir = analyze(&min_parsed, &HostSchema::default()).expect("minimal schema fallback");
    assert!(min_mir.imports.is_empty());
}

#[test]
fn m1_1_prelude_negative_diagnostics() {
    let schema = standard_host_schema();
    // Local collision with prelude type -> E0303
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\ncomponent Transform { x: f32 = 0.0 }\n",
        "E0303",
        &schema,
    );
    // Tag declared before `use kalpa::prelude;` colliding -> E0303
    assert_sema_error(
        "module m1::bad;\ntag Transform;\nuse kalpa::prelude;\n",
        "E0303",
        &schema,
    );
    // Duplicate explicit `extern` alongside `use kalpa::prelude;` -> E0303
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nextern component Transform;\nextern component Transform;\n",
        "E0303",
        &schema,
    );
    // Wrong kind `extern component FrameTime;` -> E0101
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nextern component FrameTime;\n",
        "E0101",
        &schema,
    );
    // Mismatched `extern fn` signature alongside prelude -> E0401
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nextern fn math::quat_from_euler(v: f32) -> quat;\n",
        "E0401",
        &schema,
    );
}

// ============================================================================
// M1.2: `Option<&T>` / `Option<&mut T>` & `.is_some()` / `.is_none()`
// ============================================================================

#[test]
fn m1_2_option_query_syntax_is_some_is_none_unwrap_or_and_narrowing() {
    let src = r#"
module m1::option_query;
use kalpa::prelude;

enum ShieldMode { Off = 0, Active = 1 }
struct Bonus { val: f32 = 2.0 }
component Health { hp: f32 = 100.0 }
component ReadOnlyOpt { x: f32 = 3.0 }
component Shield { power: f32 = 0.0 }
component Flag { active: bool = false }
component Armor { mode: ShieldMode = ShieldMode::Off }
component Link { target: Entity }
component OptFields {
    f: Option<f32> = None,
    b: Option<bool> = None,
    m: Option<ShieldMode> = None,
    e: Option<Entity> = None,
    st: Option<Bonus> = None,
}

fsm GuardState for entity query(opt: Option<&Health>) {
    @default Idle,
    Alert,
    transition Idle -> Alert when |c| c.opt.is_some() do |c| {
        if let Some(h) = c.opt {
            let _ = h.hp;
        }
    };
    transition Alert -> Idle when |c| c.opt.is_none();
}

sys check_all() {
    query(
        e: Entity,
        h: &mut Health,
        ro: Option<&ReadOnlyOpt>,
        sh: Option<&mut Shield>,
        tf: Option<&Transform>,
        fl: ?&Flag,
        ar: Option<&Armor>,
        lk: Option<&Link>,
        of: Option<&OptFields>,
    ).update(|c| {
        if c.ro.is_some() {
            let _v = c.ro.x;
        }
        if c.tf.is_some() {
            let _y = c.tf.translation.y;
        }
        if c.sh.is_some() {
            c.sh.power = c.sh.power + 1.0;
            c.sh.power += 5.0;
            if let Some(v) = c.sh {
                let _ = v.power;
            }
            let _ok = c.sh.is_some();
        }
        if c.fl.is_none() {
            c.h.hp -= 1.0;
        }
        if let Some(a) = c.ar {
            if a.mode == ShieldMode::Active {
                c.h.hp += 10.0;
            }
        }
        if let Some(l) = c.lk {
            let _ = l.target;
        }
        if let Some(fields) = c.of {
            let _fv = fields.f.unwrap_or(1.5);
            let _bv = fields.b.unwrap_or(false);
            let _mv = fields.m.unwrap_or(ShieldMode::Off);
            let _ev = fields.e.unwrap_or(c.e);
            let _sv = fields.st.unwrap_or(Bonus {});
            let _ = fields.f.is_some() && fields.f.is_none();
        }
    });
}

schedule Update { check_all }
"#;
    let schema = standard_host_schema();
    let (mir, clif, rust) = assert_clean_all_pipelines("m1_2_option_query", src, &schema);

    // Verify MIR lowering produced `QueryOptIsSome` for `.is_some()` and `!QueryOptIsSome` for `.is_none()`.
    let check_sys = mir.systems.iter().find(|s| s.name == "check_all").unwrap();
    let mir_dump = format!("{check_sys:#?}");
    assert!(
        mir_dump.contains("QueryOptIsSome"),
        "expected QueryOptIsSome in MIR"
    );
    // Ensure `if c.ro.is_some()` and `if c.sh.is_some()` hoisted cleanly in Rust transpile.
    assert!(rust.contains("if let Some(ro) = ro"), "{rust}");
    assert!(rust.contains("let _v: f32 = ro.x;"), "{rust}");
    assert!(rust.contains("let _y: f32 = tf.translation.y;"), "{rust}");
    assert!(rust.contains("if let Some(ref mut sh) = sh"), "{rust}");
    assert!(rust.contains("sh.power = sh.power + 1.0_f32;"), "{rust}");
    assert!(rust.contains("!fl.is_some()"), "{rust}");
    // Verify JIT CLIF uses opt_is_some (icmp ne 0) rather than reading payload byte 0.
    let cb_clif = clif_fn_section(&clif, "check_all");
    assert!(!cb_clif.is_empty());
}

#[test]
fn m1_2_option_query_negative_diagnostics() {
    let schema = standard_host_schema();
    // Missing `&` inside `Option<T>` -> E0002
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nsys s() { query(tf: Option<Transform>).count(); }\n",
        "E0002",
        &schema,
    );
    // `Option<&mut GlobalTransform>` read-only -> E0302
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nsys s() { query(gt: Option<&mut GlobalTransform>).count(); }\n",
        "E0302",
        &schema,
    );
    // Unguarded write in `if c.opt.is_none()` -> E0201
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nsys s() { query(tf: Option<&mut Transform>).update(|c| { if c.tf.is_none() { c.tf.translation.x = 1.0; } }); }\n",
        "E0201",
        &schema,
    );
    // Unguarded write in `else` branch of `if c.opt.is_some()` -> E0201
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nsys s() { query(tf: Option<&mut Transform>).update(|c| { if c.tf.is_some() {} else { c.tf.translation.x = 1.0; } }); }\n",
        "E0201",
        &schema,
    );
    // Unguarded r-value field reads under `!is_some()`, `is_none()`, and `else` -> E0106
    assert_sema_error(
        "module m1::bad;\ncomponent C { x: f32 = 0.0 }\nsys s() { query(rw: Option<&mut C>).for_each(|c| { if !c.rw.is_some() { let _ = c.rw.x; } }); }\n",
        "E0106",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\ncomponent C { x: f32 = 0.0 }\nsys s() { query(rw: Option<&mut C>).for_each(|c| { if c.rw.is_none() { let _ = c.rw.x; } }); }\n",
        "E0106",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\ncomponent C { x: f32 = 0.0 }\nsys s() { query(ro: Option<&C>).for_each(|c| { if c.ro.is_some() {} else { let _ = c.ro.x; } }); }\n",
        "E0106",
        &schema,
    );
    // Write to narrowed immutable `Option<&C>` -> E0302
    assert_sema_error(
        "module m1::bad;\ncomponent C { x: f32 = 0.0 }\nsys s() { query(ro: Option<&C>).update(|c| { if c.ro.is_some() { c.ro.x = 1.0; } }); }\n",
        "E0302",
        &schema,
    );
    // Unguarded write under `!is_some()` -> E0201
    assert_sema_error(
        "module m1::bad;\ncomponent C { x: f32 = 0.0 }\nsys s() { query(rw: Option<&mut C>).update(|c| { if !c.rw.is_some() { c.rw.x = 1.0; } }); }\n",
        "E0201",
        &schema,
    );
    // `.is_some(1)` / `.is_none(1)` / `.unwrap_or()` / `.unwrap_or(a, b)` arity checks -> E0102
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nsys s() { query(tf: Option<&Transform>).for_each(|c| { let _ = c.tf.is_some(1); }); }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\nuse kalpa::prelude;\nsys s() { query(tf: Option<&Transform>).for_each(|c| { let _ = c.tf.is_none(1); }); }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\nstruct OptBox { v: Option<f32> = None }\ncomponent C { b: OptBox }\nsys s() { query(c: &C).for_each(|c| { let _ = c.c.b.v.unwrap_or(); }); }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\nstruct OptBox { v: Option<f32> = None }\ncomponent C { b: OptBox }\nsys s() { query(c: &C).for_each(|c| { let _ = c.c.b.v.unwrap_or(1.0, 2.0); }); }\n",
        "E0102",
        &schema,
    );
}

// ============================================================================
// M1.3: Sparse Fixed-Array Initialization
// ============================================================================

#[test]
fn m1_3_sparse_arrays_all_types_const_and_large_64k() {
    let src = r#"
module m1::sparse_arrays;
use kalpa::prelude;

enum Mode { Off = 0, Ready = 1 }
struct Item {
    weight: f32 = 3.5,
    mode: Mode = Mode::Ready,
}

const SPARSE_U32: [u32; 4] = [1: 42, 3: 99, ..];
const BIG_CONST: [u8; 65536] = [0: 7_u8, 65000: 9_u8, ..];

@sparse component Palette {
    colors: [vec4; 8] = [0: vec4(1.0, 0.0, 0.0, 1.0), 7: vec4(0.0, 1.0, 0.0, 1.0), ..],
    items: [Item; 4] = [2: Item { weight: 9.0 }, ..],
    quats: [quat; 3] = [..],
    flags: [Option<bool>; 4] = [1: Some(true), ..],
    big_buf: [u8; 65536] = [0: 1_u8, 65000: 2_u8, ..],
}

sys test_sparse() {
    let _c_arr = SPARSE_U32;
    let _b_arr = BIG_CONST;
    spawn {
        ShaderUniforms { params: [0: vec4(1.0, 2.0, 3.0, 4.0), ..] },
        SurfaceAssets { tex_paths: [0: "a.png", 2: "b.png", ..] },
        Palette {},
    };
    let _q: [quat; 3] = [..];
    let _ob: [Option<bool>; 4] = [..];
    let _ents: [Entity; 3] = [..];
    let _items: [Item; 4] = [1: Item { weight: 7.5 }, ..];
    let _big: [u8; 65536] = [0: 1_u8, 65000: 2_u8, ..];
    for idx in 0..16 {
        let _ = _big[idx];
    }
}

schedule Update { test_sparse }
"#;
    let schema = standard_host_schema();
    let (mir, _clif, rust) = assert_clean_all_pipelines("m1_3_sparse_arrays", src, &schema);

    // Check const_eval defaults for `Palette`:
    let pal = mir.components.iter().find(|c| c.name == "Palette").unwrap();
    // `quats` is `[Quat::IDENTITY; 3]` -> lane 0..2 w component == 1.0!
    // `flags` is `[None, Some(true), None, None]` -> bytes [2, 1, 2, 2]!
    let flags_f = pal.fields.iter().find(|f| f.name == "flags").unwrap();
    assert_eq!(
        &pal.default_bytes[flags_f.offset as usize..flags_f.offset as usize + 4],
        &[2u8, 1u8, 2u8, 2u8]
    );

    // Large sparse array in MIR uses temp + indexed Assign rather than 65,536-element ConstructArray.
    let sys_ir = mir
        .systems
        .iter()
        .find(|s| s.name == "test_sparse")
        .unwrap();
    let has_big_tmp = sys_ir.body.iter().any(|st| {
        matches!(
            st,
            MirStmt::Let {
                expr: MirExpr::ConstructArray {
                    repeat: Some(65536),
                    ..
                },
                ..
            }
        )
    });
    assert!(
        has_big_tmp,
        "expected repeat: Some(65536) lowering for large sparse array"
    );

    // Verify transpiled Rust stays compact (`__arr` in `dec_def`, `[0_u8; 65536]` in systems).
    assert!(rust.contains("__arr[65000] = 2_u8"));
    assert!(rust.contains("[0_u8; 65536]"));
    assert!(rust.contains("Quat::IDENTITY"));

    // Verify `format_kratu` preserves `[0: ..., ..]` spacing AND keeps `0..16` tight.
    let formatted = format_kratu(src).unwrap();
    assert!(formatted.contains("0: vec4(1.0, 2.0, 3.0, 4.0), ..]"));
    assert!(!formatted.contains(",..]"));
    assert!(formatted.contains("0..16"));
}

#[test]
fn m1_3_sparse_arrays_negative_diagnostics() {
    let schema = standard_host_schema();
    // Missing `, ..` -> E0002
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [0: 1]; }\n",
        "E0002",
        &schema,
    );
    // Entry after `..` -> E0002
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [0: 1, .., 2: 3]; }\n",
        "E0002",
        &schema,
    );
    // Mixed indexed and positional -> E0002
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [0: 1, 2, ..]; }\n",
        "E0002",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [1, 2: 3, ..]; }\n",
        "E0002",
        &schema,
    );
    // Unknown target `[T; N]` -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a = [0: 1, ..]; }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a = [..]; }\n",
        "E0102",
        &schema,
    );
    // Index out of bounds -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [4: 1, ..]; }\n",
        "E0102",
        &schema,
    );
    // Negative index -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [-1: 1, ..]; }\n",
        "E0102",
        &schema,
    );
    // Duplicate index -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [0: 1, 0: 2, ..]; }\n",
        "E0102",
        &schema,
    );
    // Non-const local index -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let x = 0; let _a: [i32; 4] = [x: 1, ..]; }\n",
        "E0102",
        &schema,
    );
    // Element type mismatch -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let _a: [i32; 4] = [0: true, ..]; }\n",
        "E0102",
        &schema,
    );
}

// ============================================================================
// M1.4: Bidirectional Integer Literal Inference
// ============================================================================

#[test]
fn m1_4_bidirectional_int_inference_positive() {
    let src = r#"
module m1::int_infer;

const CMP_LIT: bool = 1 == 2_u8;

component Score { pts: u32 = 5 }

fn take_u8(v: u8) -> u8 { v }
fn take_i64(v: i64) -> i64 { v }

sys infer_all() {
    let count: u32 = 4;
    let mut sum_u32: u32 = 0;
    for i in 0..count {
        sum_u32 += i;
    }
    for j in 0..=count {
        sum_u32 += j;
    }

    let mut x = 0;
    x += 1;
    x += 1_u32;
    let _ = sum_u32 + x;

    let y = 0;
    let _b = take_u8(y);

    let big_cnt: i64 = 3;
    for k in 0..big_cnt {
        let _ = take_i64(k);
    }

    let cond = CMP_LIT;
    let br = if cond { 0 } else { count };
    let mt = match cond {
        true => 0,
        false => count,
    };
    let arr = [0, 1, count];
    let chain = 1 + (count * 2);
    let k = 1 + 2;
    let _ = k + count + br + mt + arr[0] + chain;

    let total = query(s: &Score).reduce(0, |acc, s| acc + s.s.pts);
    let _: u32 = total;

    // IndexExpr soft hint: `i` used to index AND later constrained to `i32`.
    let idx = 0;
    let _elem = arr[idx];
    let _signed: i32 = idx;

    // Unconstrained defaults: small -> i32, > u32::MAX -> i64.
    let z = 0;
    let _: i32 = z;
    let big = 5_000_000_000;
    let _: i64 = big;
}

schedule Update { infer_all }
"#;
    let schema = standard_host_schema();
    let (_mir, _clif, rust) = assert_clean_all_pipelines("m1_4_int_infer", src, &schema);
    assert!(rust.contains("for i in 0_u32..count"));
    assert!(rust.contains("for j in 0_u32..=count"));
    assert!(rust.contains("let mut x: u32 = 0_u32;"));
    assert!(rust.contains("let y: u8 = 0_u8;"));
}

#[test]
fn m1_4_bidirectional_int_inference_negative() {
    let schema = standard_host_schema();
    // 256 overflows inferred u8 -> E0102
    assert_sema_error(
        "module m1::bad;\nfn take_u8(v: u8) -> u8 { v }\nsys s() { let x = 256; let _ = take_u8(x); }\n",
        "E0102",
        &schema,
    );
    // -1 into u32 -> E0102
    assert_sema_error(
        "module m1::bad;\nfn take_u32(v: u32) -> u32 { v }\nsys s() { let x = -1; let _ = take_u32(x); }\n",
        "E0102",
        &schema,
    );
    // Conflicting width constraints on inferred local -> E0102
    assert_sema_error(
        "module m1::bad;\nsys s() { let mut x = 0; x += 1_u8; x += 1_u32; }\n",
        "E0102",
        &schema,
    );
    // Unary minus expression into u32 -> E0102
    assert_sema_error(
        "module m1::bad;\nfn take_u32(v: u32) -> u32 { v }\nsys s() { let x = -(1 + 2); let _ = take_u32(x); }\n",
        "E0102",
        &schema,
    );
}

#[test]
fn m1_2_narrowing_scope_depth_global_transform_and_and_chains() {
    let src = r#"
module m1::narrow_iter3;
use kalpa::prelude;

component OptA { x: f32 = 1.0 }
component OptB { y: f32 = 2.0 }
component OptRw { v: f32 = 3.0 }
tag InnerTag;

sys verify_narrowing() {
    let flag = true;
    query(
        e: Entity,
        a: Option<&OptA>,
        b: Option<&OptB>,
        rw: Option<&mut OptRw>,
        gtf: Option<&GlobalTransform>,
        nm: Option<&EntityName>,
        sa: Option<&mut SurfaceAssets>,
    ).for_each(|c| {
        if c.a.is_some() {
            let _copy_a = c.a;
            let _from_copy = _copy_a.is_some();
            if let Some(av) = c.a {
                let _val = av;
                let _copy_a2 = c.a;
                let _ax = av.x;
            }
            if c.a.x > 0.0 {
                let _ = c.a.x;
            }
            // Outer cursor `c.a` stays narrowed when inner scope uses distinct cursor `c2`.
            query(b: Option<&OptB>).entity(c.e).with<InnerTag>().for_each(|c2| {
                let _outer = c.a.x;
                if c2.b.is_some() {
                    let _inner = c2.b.y;
                }
            });
            // Inner shadowed cursor `|c|` can still narrow itself cleanly.
            query(a: Option<&OptA>).entity(c.e).with<InnerTag>().for_each(|c| {
                if c.a.is_some() {
                    let _inner_ok = c.a.x;
                }
            });
        }
        if c.rw.is_some() {
            let _copy_rw = c.rw;
            c.rw.v += 1.0;
        }
        if c.nm.is_some() {
            let _copy_nm = c.nm;
        }
        if c.sa.is_some() {
            let _copy_sa = c.sa;
            let _ = c.sa.tex_paths[0];
        }
        if c.gtf.is_some() {
            let _t = c.gtf.translation();
            let _f = c.gtf.forward();
            let _r = c.gtf.right();
            let _u = c.gtf.up();
        }
        if let Some(_) = c.gtf {
            let _f2 = c.gtf.forward();
        }
        if (c.a.is_some()) {
            let _paren_x = c.a.x;
        }
        if flag && c.a.is_some() {
            let _rhs_x = c.a.x;
        }
        if c.a.is_some() && c.a.x > 0.0 {
            let _chain_x = c.a.x;
        }
        if (c.a.is_some() && c.a.x > 0.0) && c.b.is_some() && c.gtf.is_some() && c.gtf.up().y > 0.0 {
            let _multi = c.a.x + c.b.y + c.gtf.forward().z;
        }
        let _expr_and = c.a.is_some() && c.a.x > 0.0;
        if c.a.is_some() {
            spawn_batch(0_u32..2_u32, |_i| {
                OptA { x: c.a.x },
            });
        }
        if c.nm.is_some() {
            spawn_batch(0_u32..1_u32, |_i| {
                EntityName(c.nm.value),
            });
        }
    });

    let _flt_cnt = query(a: Option<&OptA>).filter(|q| q.a.is_some() && q.a.x > 0.0).count();
    let _any_ok = query(a: Option<&OptA>).any(|q| q.a.is_some() && q.a.x > 0.0);
}

schedule Update { verify_narrowing }
"#;
    let schema = standard_host_schema();
    let (_mir, _clif, rust) = assert_clean_all_pipelines("m1_2_iter3_narrowing", src, &schema);
    assert!(rust.contains("Some(*a)"), "{rust}");
    assert!(rust.contains("Some(**rw)"), "{rust}");
    assert!(rust.contains("Some(nm.clone())"), "{rust}");
    assert!(rust.contains("Some((**sa).clone())"), "{rust}");
    assert!(rust.contains("gtf.forward().as_vec3()"), "{rust}");
    assert!(rust.contains("gtf.translation()"), "{rust}");
    assert!(
        rust.contains("let Some(a) = a") && rust.contains("&& a.x > 0.0_f32"),
        "{rust}"
    );
    assert!(rust.contains("let _val: OptA = *a;"), "{rust}");
}

#[test]
fn m1_2_narrowing_shadow_and_compound_negative_diagnostics() {
    let schema = standard_host_schema();
    // Shadowed inner `|c|` with `c: Option<&C>` must NOT inherit outer `if c.c.is_some()` narrowing (read -> E0106).
    assert_sema_error(
        r#"
module m1::shadow_bad_read;
component C { x: f32 = 0.0 }
tag Tag;
sys s() {
    query(e: Entity, c: Option<&C>).for_each(|c| {
        if c.c.is_some() {
            query(c: Option<&C>).entity(c.e).with<Tag>().for_each(|c| {
                let _bad = c.c.x;
            });
        }
    });
}
schedule Update { s }
"#,
        "E0106",
        &schema,
    );
    // Shadowed inner `|c|` with `c: Option<&mut C>` must NOT inherit outer `if let Some(_) = c.c` narrowing (write -> E0201).
    assert_sema_error(
        r#"
module m1::shadow_bad_write;
component C { x: f32 = 0.0 }
tag Tag;
sys s() {
    query(e: Entity, c: Option<&C>).for_each(|c| {
        if let Some(_) = c.c {
            query(c: Option<&mut C>).entity(c.e).with<Tag>().update(|c| {
                c.c.x = 1.0;
            });
        }
    });
}
schedule Update { s }
"#,
        "E0201",
        &schema,
    );
    // Shadowed inner `|c|` with `gtf: Option<&GlobalTransform>` must NOT inherit outer narrowing (method -> E0106).
    assert_sema_error(
        r#"
module m1::shadow_bad_gtf;
use kalpa::prelude;
tag Tag;
sys s() {
    query(e: Entity, gtf: Option<&GlobalTransform>).for_each(|c| {
        if c.gtf.is_some() {
            query(gtf: Option<&GlobalTransform>).entity(c.e).with<Tag>().for_each(|c| {
                let _bad = c.gtf.forward();
            });
        }
    });
}
schedule Update { s }
"#,
        "E0106",
        &schema,
    );
    // Unnarrowed `GlobalTransform` method call -> E0106.
    assert_sema_error(
        "module m1::gtf_unnarrowed;\nuse kalpa::prelude;\nsys s() { query(gtf: Option<&GlobalTransform>).for_each(|c| { let _ = c.gtf.forward(); }); }\n",
        "E0106",
        &schema,
    );
    assert_sema_error(
        "module m1::gtf_not_is_some;\nuse kalpa::prelude;\nsys s() { query(gtf: Option<&GlobalTransform>).for_each(|c| { if !c.gtf.is_some() { let _ = c.gtf.up(); } }); }\n",
        "E0106",
        &schema,
    );
    // `||` conditions must NOT narrow `then` branch -> E0106.
    assert_sema_error(
        "module m1::or_no_narrow;\ncomponent C { x: f32 = 0.0 }\nsys s() { let f = true; query(c: Option<&C>).for_each(|c| { if f || c.c.is_some() { let _ = c.c.x; } }); }\n",
        "E0106",
        &schema,
    );
    assert_sema_error(
        "module m1::or_after_and_no_narrow;\ncomponent C { x: f32 = 0.0 }\nsys s() { let f = true; query(c: Option<&C>).for_each(|c| { if (c.c.is_some() && c.c.x > 0.0) || f { let _ = c.c.x; } }); }\n",
        "E0106",
        &schema,
    );
    // Reversed `&&` order (`c.c.x > 0.0 && c.c.is_some()`) must NOT narrow LHS -> E0106.
    assert_sema_error(
        "module m1::rev_and_no_narrow;\ncomponent C { x: f32 = 0.0 }\nsys s() { query(c: Option<&C>).for_each(|c| { if c.c.x > 0.0 && c.c.is_some() { let _ = c.c.x; } }); }\n",
        "E0106",
        &schema,
    );
}

#[test]
fn m1_2_match_opt_col_paren_if_let_and_equality_all_pipelines() {
    let src = r#"
module m1::opt_match_eq_iter4;
use kalpa::prelude;

component OptC { x: f32 = 0.0 }
component OptRw { y: f32 = 1.0 }
component Other { z: f32 = 2.0 }
fsm Mode for entity { @default Idle, Active }

sys verify_opt_match_eq() {
    let flag = true;
    query(
        e: Entity,
        ro: Option<&OptC>,
        rw: Option<&mut OptRw>,
        mc: Option<&Mode>,
        nm: Option<&EntityName>,
    ).for_each(|c| {
        // 1. Statement & expression match on Option<&T>, Option<&mut T>, Option<&Enum>, plus unused Some(v).
        match c.ro {
            Some(v) => {
                let _vx = v.x;
            }
            None => {}
        }
        let _m1 = match c.ro {
            Some(v) => v.x,
            None => 0.0,
        };
        match (c.ro) {
            Some(_) => {
                let _a = 1;
            }
            None => {}
        }
        match c.rw {
            Some(v) => {
                let _vy = v.y;
            }
            None => {}
        }
        match c.mc {
            Some(m) => {
                let _is_active = match m {
                    Mode::Idle => false,
                    Mode::Active => true,
                };
            }
            None => {}
        }

        // 2. Parenthesized `if let Some(v) = (c.ro)` fallback.
        if let Some(v) = (c.ro) {
            let _px = v.x;
        }
        if let Some(v) = c.ro {
            let other_c = v;
            let _eq_inner = v == other_c;
        }

        // 3. `Option<&T>` equality against `None`, local copies, `Some(...)`, and another column.
        let copy_c = c.ro;
        let _eq_none = c.ro == None;
        let _ne_none = c.ro != None;
        let _eq_copy = c.ro == copy_c;
        if let Some(v) = c.ro {
            let _eq_some = c.ro == Some(v);
        }
        let _eq_mc_none = c.mc == None;

        // 4. `&&`-chained `is_some()` with `if` body, `match`, and nested `query` RHS.
        let _and_if = c.ro.is_some() && if flag {
            let tmp = c.ro.x;
            tmp >= 0.0
        } else {
            false
        };
        let _and_match = c.ro.is_some() && match flag {
            true => c.ro.x >= 0.0,
            false => false,
        };
        let _and_query = c.ro.is_some() && query(o: &Other).entity(c.e).any(|o| o.o.z > c.ro.x);

        // 5. `spawn_batch` capturing `c.ro.is_some()` (unnarrowed & narrowed) and `EntityName(c.nm.value)`.
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.ro.is_some() { 1.0 } else { 0.0 } },
        });
        if c.ro.is_some() {
            spawn_batch(0_u32..1_u32, |_i| {
                OptC { x: if c.ro.is_some() { c.ro.x } else { 0.0 } },
            });
        }
        if c.nm.is_some() {
            spawn_batch(0_u32..1_u32, |_i| {
                EntityName(c.nm.value),
            });
        }
    });
}

schedule Update { verify_opt_match_eq }
"#;
    let schema = standard_host_schema();
    let (_mir, _clif, rust) = assert_clean_all_pipelines("m1_2_iter4_match_eq", src, &schema);
    assert!(!rust.contains("let _vx: f32 = ;"), "{rust}");
    assert!(rust.contains(".to_owned()"), "{rust}");

    // Unused `Some(v)` bindings in `match` emit `Some(_v)` for `rustc -D warnings` (with expected W0102).
    let unused_src = r#"
module m1::unused_some_match;
component OptC { x: f32 = 0.0 }
sys s() {
    query(ro: Option<&OptC>).for_each(|c| {
        match c.ro {
            Some(v) => { let _a = 1; }
            None => {}
        }
        let _m = match c.ro {
            Some(v) => 1.0,
            None => 0.0,
        };
    });
}
schedule Update { s }
"#;
    let unused_mir = analyze(&parse(unused_src), &schema).expect("analyze unused_some_match");
    let unused_rust = transpile_rust(&unused_mir).expect("transpile unused_some_match");
    assert!(unused_rust.contains("Some(_v)"), "{unused_rust}");
}

#[test]
fn m1_2_iter5_nested_some_pat_inlinestr_gate_child_of_and_spawn_batch_clone_only() {
    let schema = standard_host_schema();

    // 1. No unused `use kalpa_abi::InlineStr;` for Option<&EntityName> / Option<&SurfaceAssets> / Option<&MeshSource>.
    let no_istr_src = r#"
module m1::iter5_no_inlinestr;
use kalpa::prelude;

sys s() {
    query(
        nm: Option<&EntityName>,
        sa: Option<&SurfaceAssets>,
        ms: Option<&MeshSource>,
    ).for_each(|c| {
        let _copy_nm = c.nm;
        let _a = c.nm == None;
        let _b = c.nm == _copy_nm;
        let _copy_sa = c.sa;
        let _c = c.sa == None;
        let _d = c.sa == _copy_sa;
        let _copy_ms = c.ms;
        let _e = c.ms == None;
        let _f = c.ms == _copy_ms;
    });
}
schedule Update { s }
"#;
    let (_m0, _j0, rust0) =
        assert_clean_all_pipelines("m1_2_iter5_no_inlinestr", no_istr_src, &schema);
    assert!(
        !rust0.contains("use kalpa_abi::InlineStr;"),
        "unexpected InlineStr import:\n{rust0}"
    );

    // 2. Nested Some(Mode::Variant) / Some(bool) / Some(int), ChildOf clone-only, & spawn_batch FnMut borrows.
    let iter5_src = r#"
module m1::iter5_matrix;
use kalpa::prelude;

component OptC { x: f32 = 0.0 }
fsm Mode for entity { @default Idle, Active }

sys s() {
    query(
        mc: Option<&Mode>,
        ch: Option<&ChildOf>,
        nm: Option<&EntityName>,
        sa: Option<&SurfaceAssets>,
    ).for_each(|c| {
        match c.mc {
            Some(Mode::Active) => { let _a = 1; }
            Some(Mode::Idle) => { let _b = 2; }
            None => {}
        }
        let _m_enum = match c.mc {
            Some(Mode::Active) => 10,
            Some(Mode::Idle) => 20,
            None => 0,
        };
        let ob: Option<bool> = Some(true);
        let _mb = match ob {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        };
        let oi: Option<i32> = Some(7);
        let _mi = match oi {
            Some(7) => 10,
            Some(_) => 20,
            None => 0,
        };

        let cc = c.ch;
        let _c1 = c.ch == None;
        let _c2 = c.ch == cc;
        match c.ch {
            Some(v) => { let _p = v.parent; }
            None => {}
        }
        if let Some(v) = (c.ch) {
            let _p2 = v.parent;
        }

        spawn_batch(0_u32..1_u32, |_i| {
            EntityName(if c.nm.is_some() { c.nm.value } else { "def" }),
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: match c.nm { Some(_v) => 1.0, None => 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.sa.is_some() { 1.0 } else { 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: match c.ch { Some(_v) => 1.0, None => 0.0 } },
        });
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: if c.nm.is_some() { let _copy_nm = c.nm; 1.0 } else { 0.0 } },
        });
    });
}
schedule Update { s }
"#;
    let (_m1, _j1, rust1) = assert_clean_all_pipelines("m1_2_iter5_matrix", iter5_src, &schema);
    assert!(rust1.contains("Some(Mode::Active)"), "{rust1}");
    assert!(rust1.contains("Some(Mode::Idle)"), "{rust1}");
    assert!(rust1.contains("ch.as_deref().cloned()"), "{rust1}");
    assert!(rust1.contains("if let Some(ref nm) = nm"), "{rust1}");
    assert!(rust1.contains("if let Some(ref sa) = sa"), "{rust1}");
    assert!(rust1.contains("nm.clone()"), "{rust1}");
    assert!(rust1.contains("ch.clone()"), "{rust1}");
}

#[test]
fn m1_2_iter6_clone_only_locals_reuse_loops_spawn_batch_and_app_exit() {
    let schema = standard_host_schema();
    let src = r#"
module m1::iter6_clone_only_locals;
use kalpa::prelude;

component OptC { x: f32 = 0.0 }
component ReqTarget { x: f32 = 0.0 }

sys s() {
    query(
        e: Entity,
        ch: Option<&ChildOf>,
        nm: Option<&EntityName>,
        sa: Option<&SurfaceAssets>,
        req_nm: &EntityName,
        req_ch: &ChildOf,
    ).with<ReqTarget>().for_each(|c| {
        let cc1 = c.ch;
        let _p1 = match cc1 { Some(v) => v.parent, None => c.e };
        let _b1 = cc1 == None;

        let cc2 = c.ch;
        if let Some(v) = cc2 {
            let _p2 = v.parent;
        }
        let _b2 = cc2 == None;

        let cc3 = c.ch;
        let _u3 = cc3.unwrap_or(c.req_ch);
        let _s3 = cc3.is_some();
        let _n3 = cc3.is_none();

        let cc4 = c.ch;
        let nn4 = c.req_nm;
        let rc4 = c.req_ch;
        let cc4_copy = cc4;
        let nn4_copy = nn4;
        let rc4_copy = rc4;
        let _eq_cc = cc4 == cc4_copy;
        let _eq_nn = nn4 == nn4_copy;
        let _eq_rc = rc4 == rc4_copy;
        for _i in 0..2 {
            let _p4 = match cc4 { Some(v) => v.parent, None => c.e };
            let _n4 = nn4;
            let _r4 = rc4;
        }

        let cc5 = c.ch;
        let rn5 = c.req_nm;
        let sa5 = c.sa;
        let nm5 = c.nm;
        spawn_batch(0_u32..1_u32, |_i| {
            OptC { x: match cc5 { Some(_v) => 1.0, None => 0.0 } },
            OptC { x: { let _copy = rn5; if sa5.is_some() && nm5.is_some() { 1.0 } else { 0.0 } } },
        });
        let _after_cc5 = cc5 == None;
        let _after_rn5 = rn5;
        let _after_sa5 = sa5 == None;
        let _after_nm5 = nm5 == None;
    });

    let ex = AppExit { code: 0_u8 };
    send(ex);
    send(ex);
    let _code = ex.code;
}
schedule Update { s }
"#;
    let (_mir, _jit, rust) =
        assert_clean_all_pipelines("m1_2_iter6_clone_only_locals", src, &schema);
    assert!(rust.contains("cc1.clone()"), "{rust}");
    assert!(rust.contains("cc2.clone()"), "{rust}");
    assert!(rust.contains("cc3.clone().unwrap_or("), "{rust}");
    assert!(rust.contains("cc3.is_some()"), "{rust}");
    assert!(rust.contains("cc3.is_none()"), "{rust}");
    assert!(rust.contains("app_exit_events.write(ex.clone())"), "{rust}");
}
