#![forbid(unsafe_code)]
//! Comprehensive integration tests for Milestone M3: P1 Composable `prefab` Templates (Google Doc Remedy 1).
//!
//! Covers:
//! 1. `prefab Name(params...) { ... }` declarations and `..Name(args...)` spreads inside
//!    `spawn`, `spawn_batch`, `query(...).spawn(|c| ...)`, `children [...]`, and nested `prefab`s.
//! 2. Parameter evaluation & hygiene (single-eval outside `spawn_batch`, hygienic `Subst` inside
//!    `spawn_batch` with shadowed parameter names, field shorthand `Transform { translation }`).
//! 3. Component & field-level overrides, sparse-array lane preservation (`<= 16` and `> 16`),
//!    multi-spread composition, `children` appending, `DespawnOnExit`, `fsm::Var`, and `W0102` exemption.
//! 4. Negative diagnostics (`E0206` cycles, `E0101`, `E0102`, `E0103`, `E0201`, `E0204`, `E0302`, `E0303`,
//!    `E0002`, `W0201`), Cranelift JIT `< 15 ms` + clean CLIF, Node V8 Wasm validation,
//!    standalone Bevy Rust transpilation, and lossless formatter idempotence.

mod common;

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use common::{HostSymTable, assert_clif_clean};
use kratu::jit::compile_jit_with_clif;
use kratu::lint::LintConfig;
use kratu::mir::{HostSchema, MirConst, MirExpr, MirStmt};
use kratu::sema::analyze_with_warnings;
use kratu::{
    Severity, compile_wasm, format_kratu, lint_kratu, parse, standard_host_schema, transpile_rust,
};

fn assert_clean_all_pipelines(
    label: &str,
    src: &str,
    schema: &HostSchema,
) -> (kratu::MirModule, String, String, Vec<u8>) {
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
    assert!(!rust.contains("kalpa_runtime"));
    assert!(!rust.contains("CmdBuf"));
    assert!(!rust.contains("bevy_scene"));
    assert!(!rust.contains("bsn!"));
    assert!(!rust.contains("__kratu_"));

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

    (mir, clif, rust, wasm.wasm_bytes)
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
        "unexpected parse errors while expecting `{expected_code}`:\n{:#?}",
        parsed.diagnostics
    );
    let errs = analyze_with_warnings(&parsed, schema)
        .expect_err("expected semantic failure")
        .into_iter()
        .collect::<Vec<_>>();
    assert!(
        errs.iter().any(|d| d.code == expected_code),
        "expected `{expected_code}`, got:\n{errs:#?}"
    );
}

#[test]
fn m3_prefab_basic_nested_shorthand_children_and_overrides_all_pipelines() {
    let schema = standard_host_schema();
    let src = r#"
module m3::basic_prefabs;
use kalpa::prelude;

tag BossTag;
tag Homing;

state Match { @default Active, Over }

fsm Ai for entity {
    @default Idle,
    Alert,
    transition Idle -> Alert when false;
}

component Stats { hp: f32 = 10.0, max_hp: f32 = 10.0, dmg: f32 = 1.0 }

prefab Base(hp: f32) {
    Stats { hp: hp, max_hp: hp, dmg: 5.0 },
    Transform {},
    DespawnOnExit(Match::Active),
    Ai::Idle,
}

prefab Turret(translation: vec3, dmg: f32) {
    ..Base(250.0),
    Transform { translation },
    Stats { dmg: dmg },
    BossTag,
    children [
        spawn {
            EntityName("barrel"),
            Transform { translation: vec3(0.0, 1.0, 0.0) },
        },
    ],
}

sys spawn_all {
    spawn {
        EntityName("main_turret"),
        ..Turret(vec3(3.0, 0.0, 4.0), 40.0),
        Homing,
        children [
            spawn {
                EntityName("antenna"),
                Transform { translation: vec3(0.0, 2.0, 0.0) },
            },
        ],
    };
}

schedule Startup { spawn_all }
schedule FixedUpdate { Ai }
"#;
    let (mir, _clif, rust, _wasm) =
        assert_clean_all_pipelines("m3_basic_nested_shorthand_children", src, &schema);

    let sys = mir.systems.iter().find(|s| s.name == "spawn_all").unwrap();
    let sp = sys
        .body
        .iter()
        .find_map(|st| match st {
            MirStmt::Spawn(sp) => Some(sp),
            _ => None,
        })
        .expect("MirStmt::Spawn");
    assert_eq!(sp.children.len(), 2, "barrel + antenna children merged");
    assert!(sp.temp_slot.is_some(), "Pass 4 assigned temp_slot");
    let stats_comp = sp.comps.iter().find(|c| c.comp_name == "Stats").unwrap();
    // Base sets hp(0), max_hp(4), dmg(8); Turret overrides dmg(8) -> 3 writes total
    assert_eq!(stats_comp.field_writes.len(), 3);
    assert!(rust.contains("Name::new(\"main_turret\")"));
    assert!(rust.contains("Name::new(\"barrel\")"));
    assert!(rust.contains("Name::new(\"antenna\")"));
}

#[test]
fn m3_prefab_hygiene_shadowed_params_and_single_eval_outside_batch() {
    let schema = standard_host_schema();
    let src = r#"
module m3::hygiene;
use kalpa::prelude;

component Pair { a: f32 = 0.0, b: f32 = 0.0 }
component TagCode { code: u32 = 0 }
resource Counter { n: f32 = 3.0 }

fn bump(v: f32) -> f32 {
    v * 2.0 + 1.0
}

prefab Shadowed(i: f32, code: u32) {
    Pair { a: i, b: i + 10.0 },
    TagCode { code },
}

sys spawn_items(c: &Counter) {
    let i = 999.0;
    let code = 777_u32;
    spawn {
        EntityName("single_item"),
        ..Shadowed(bump(c.n + i), code + 1_u32),
    };
    spawn_batch(0_u32..4_u32, |i| {
        ..Shadowed((i as f32) * 10.0, i + 100_u32),
        EntityName("batch_item"),
    });
}

schedule Startup { spawn_items }
"#;
    let (mir, _clif, _rust, _wasm) =
        assert_clean_all_pipelines("m3_prefab_hygiene_shadowed_params", src, &schema);

    let sys = mir
        .systems
        .iter()
        .find(|s| s.name == "spawn_items")
        .unwrap();
    // Outside spawn_batch, `bump(...)` is spilled once into a `__kratu_tmp_*` Let before Spawn
    let let_count = sys
        .body
        .iter()
        .filter(|st| matches!(st, MirStmt::Let { name, .. } if name.starts_with("__kratu_tmp_")))
        .count();
    assert!(
        let_count >= 2,
        "expected single-eval temp spills for non-trivial args outside spawn_batch"
    );
}

#[test]
fn m3_prefab_sparse_array_override_small_and_large_arrays() {
    let schema = standard_host_schema();
    let src = r#"
module m3::sparse_override;
use kalpa::prelude;

@sparse component BigTable {
    weights: [f32; 20] = [0: 1.0, 19: 9.0, ..],
}

prefab FxWithBig(c: vec4, w5: f32) {
    ShaderUniforms { params: [0: c, 3: vec4::ONE, ..] },
    BigTable { weights: [5: w5, 12: 7.5, ..] },
}

sys setup {
    spawn {
        EntityName("fx_merged"),
        ..FxWithBig(vec4(1.0, 0.0, 0.0, 1.0), 3.25),
        ShaderUniforms { params: [0: vec4(0.0, 1.0, 0.0, 1.0), ..] },
        BigTable { weights: [12: 8.5, ..] },
    };
    spawn_batch(0_u32..2_u32, |i| {
        ..FxWithBig(vec4(i as f32, 0.0, 0.0, 1.0), 2.0),
        ShaderUniforms { params: [1: vec4::Y, ..] },
        BigTable { weights: [6: 4.0, ..] },
        EntityName("fx_batch"),
    });
}

schedule Startup { setup }
"#;
    let (mir, _clif, _rust, _wasm) =
        assert_clean_all_pipelines("m3_prefab_sparse_array_override", src, &schema);

    let sys = mir.systems.iter().find(|s| s.name == "setup").unwrap();
    let sp = sys
        .body
        .iter()
        .find_map(|st| match st {
            MirStmt::Spawn(sp) => Some(sp),
            _ => None,
        })
        .unwrap();
    let uni = sp
        .comps
        .iter()
        .find(|c| c.comp_name == "ShaderUniforms")
        .unwrap();
    assert_eq!(uni.field_writes.len(), 1);
    let MirExpr::ConstructArray { elems, repeat, .. } = &uni.field_writes[0].1 else {
        panic!("expected ConstructArray for ShaderUniforms.params");
    };
    assert!(repeat.is_none());
    assert_eq!(elems.len(), 8);
    // Lane 0 is overridden (0, 1, 0, 1); lane 3 stays vec4::ONE (1, 1, 1, 1)
    assert!(matches!(
        &elems[0],
        MirExpr::ConstructVec { elems: v, .. }
            if matches!(v.get(1), Some(MirExpr::Literal(MirConst::F32(y))) if (*y - 1.0).abs() < 1e-6)
    ));
    assert!(matches!(
        &elems[3],
        MirExpr::ConstructVec { elems: v, .. }
            if matches!(v.first(), Some(MirExpr::Literal(MirConst::F32(x))) if (*x - 1.0).abs() < 1e-6)
    ));
}

#[test]
fn m3_prefab_unused_library_module_emits_zero_warnings() {
    let schema = standard_host_schema();
    let src = r#"
module m3::shared_lib;
use kalpa::prelude;

tag GuardTag;
component Shield { hp: f32 = 50.0 }

prefab Sentinel(pos: vec3) {
    EntityName("sentinel"),
    Transform { translation: pos },
    Shield { hp: 80.0 },
    GuardTag,
}
"#;
    let parsed = parse(src);
    assert!(parsed.diagnostics.is_empty());
    let (_mir, warnings) = analyze_with_warnings(&parsed, &schema).unwrap();
    assert!(
        warnings.is_empty(),
        "unused prefab library must emit zero W0102 warnings: {warnings:#?}"
    );
    let lint = lint_kratu(src, &schema, &LintConfig::default());
    assert!(
        lint.diagnostics.is_empty(),
        "unused prefab library must emit zero lint warnings: {:#?}",
        lint.diagnostics
    );
}

#[test]
fn m3_prefab_negative_diagnostics_and_lint_naming() {
    let schema = standard_host_schema();

    // Direct cycle & cycle through children
    assert_sema_error(
        "module m;\ntag T;\nprefab A() { ..A(), T }\nsys s { spawn { ..A() }; }\nschedule Startup { s }\n",
        "E0206",
        &schema,
    );
    assert_sema_error(
        "module m;\nuse kalpa::prelude;\nprefab A() { children [ spawn { ..B() } ] }\nprefab B() { ..A() }\nsys s { spawn { ..A() }; }\nschedule Startup { s }\n",
        "E0206",
        &schema,
    );

    // Unknown prefab
    assert_sema_error(
        "module m;\nsys s { spawn { ..NoSuch(1.0) }; }\nschedule Startup { s }\n",
        "E0101",
        &schema,
    );

    // Arity and type mismatch
    assert_sema_error(
        "module m;\ntag T;\nprefab P(a: f32, b: u32) { T }\nsys s { spawn { ..P(1.0) }; }\nschedule Startup { s }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m;\ntag T;\nprefab P(a: f32, b: u32) { T }\nsys s { spawn { ..P(1.0, true) }; }\nschedule Startup { s }\n",
        "E0102",
        &schema,
    );

    // Non-POD param types: String, usize, tuple, ()
    for param_ty in ["String", "usize", "(i32, i32)", "()"] {
        let src = format!("module m;\ntag T;\nprefab P(x: {param_ty}) {{ T }}\n");
        assert_sema_error(&src, "E0103", &schema);
    }

    // Duplicate param & duplicate direct component
    assert_sema_error(
        "module m;\ntag T;\nprefab P(a: f32, a: f32) { T }\n",
        "E0303",
        &schema,
    );
    assert_sema_error(
        "module m;\ncomponent P { x: f32 }\nprefab Bad() { P { x: 1.0 }, P { x: 2.0 } }\n",
        "E0303",
        &schema,
    );

    // Readonly host component inside prefab
    assert_sema_error(
        "module m;\nuse kalpa::prelude;\nprefab P() { GlobalTransform {} }\n",
        "E0302",
        &schema,
    );

    // Pure-context ECS ban inside prefab (E0204): query / single / in_state
    assert_sema_error(
        "module m;\ncomponent C { v: i32 }\nprefab P() { C { v: query(c: &C).count() as i32 } }\n",
        "E0204",
        &schema,
    );
    assert_sema_error(
        "module m;\nstate S { @default A, B }\ncomponent C { flag: bool }\nprefab P() { C { flag: in_state(S::A) } }\n",
        "E0204",
        &schema,
    );

    // Spread outside spawn & child-bearing prefab in spawn_batch
    assert_sema_error(
        "module m;\ntag T;\nprefab P() { T }\nsys s { let _x = ..P(); }\nschedule Startup { s }\n",
        "E0002",
        &schema,
    );
    assert_sema_error(
        "module m;\nuse kalpa::prelude;\nprefab Child() { Transform {}, children [ spawn { Transform {} } ] }\nprefab Wrapper() { ..Child() }\nsys s { spawn_batch(0_u32..2_u32, |_i| { ..Wrapper() }); }\nschedule Startup { s }\n",
        "E0201",
        &schema,
    );

    // Lint W0201 PascalCase on lowercase prefab name
    let lint_bad = "module m;\ntag T;\nprefab bad_name() { T }\n";
    let rep = lint_kratu(lint_bad, &schema, &LintConfig::default());
    assert!(
        rep.diagnostics
            .iter()
            .any(|d| d.code == "W0201" && d.message.contains("bad_name")),
        "expected W0201 for lowercase prefab name, got: {:#?}",
        rep.diagnostics
    );

    // Shorthand const with mismatched type emits E0102 (not E0301)
    assert_sema_error(
        "module m;\nuse kalpa::prelude;\nconst translation: f32 = 1.0;\nprefab P() { Transform { translation } }\n",
        "E0102",
        &schema,
    );
}

#[test]
fn m3_prefab_sibling_spreads_preserve_sparse_lanes_small_and_large() {
    let schema = standard_host_schema();
    let src = r#"
module m3::sibling_sparse;
use kalpa::prelude;

@sparse component BigU8 {
    bytes: [u8; 32] = [0: 1_u8, ..],
}

prefab Red() {
    ShaderUniforms { params: [0: vec4(1.0, 0.0, 0.0, 1.0), 3: vec4::ONE, ..] },
    BigU8 { bytes: [0: 11_u8, 31: 99_u8, ..] },
}

prefab Bright() {
    ShaderUniforms { params: [1: vec4(0.0, 1.0, 0.0, 1.0), ..] },
    BigU8 { bytes: [5: 42_u8, ..] },
}

prefab Combined() {
    ..Red(),
    ..Bright(),
    EntityName("combined_prefab"),
}

sys setup {
    spawn {
        EntityName("sib"),
        ..Red(),
        ..Bright(),
    };
    spawn {
        ..Combined(),
    };
    spawn_batch(0_u32..2_u32, |_i| {
        ..Red(),
        ..Bright(),
        EntityName("sib_batch"),
    });
}

schedule Startup { setup }
"#;
    let (mir, _clif, _rust, _wasm) = assert_clean_all_pipelines("m3_sibling_sparse", src, &schema);

    let sys = mir.systems.iter().find(|s| s.name == "setup").unwrap();
    let spawns: Vec<_> = sys
        .body
        .iter()
        .filter_map(|st| match st {
            MirStmt::Spawn(sp) => Some(sp),
            _ => None,
        })
        .collect();
    assert_eq!(spawns.len(), 2);

    for sp in spawns {
        let uni = sp
            .comps
            .iter()
            .find(|c| c.comp_name == "ShaderUniforms")
            .expect("ShaderUniforms");
        assert_eq!(uni.field_writes.len(), 1);
        let MirExpr::ConstructArray { elems, repeat, .. } = &uni.field_writes[0].1 else {
            panic!("expected ConstructArray for ShaderUniforms.params");
        };
        assert!(repeat.is_none());
        assert_eq!(elems.len(), 8);
        // Lane 0 from Red (1, 0, 0, 1)
        assert!(matches!(
            &elems[0],
            MirExpr::ConstructVec { elems: v, .. }
                if matches!(v.first(), Some(MirExpr::Literal(MirConst::F32(x))) if (*x - 1.0).abs() < 1e-6)
        ));
        // Lane 1 from Bright (0, 1, 0, 1)
        assert!(matches!(
            &elems[1],
            MirExpr::ConstructVec { elems: v, .. }
                if matches!(v.get(1), Some(MirExpr::Literal(MirConst::F32(y))) if (*y - 1.0).abs() < 1e-6)
        ));
        // Lane 3 from Red vec4::ONE (1, 1, 1, 1)
        assert!(matches!(
            &elems[3],
            MirExpr::ConstructVec { elems: v, .. }
                if matches!(v.first(), Some(MirExpr::Literal(MirConst::F32(x))) if (*x - 1.0).abs() < 1e-6)
                    && matches!(v.get(3), Some(MirExpr::Literal(MirConst::F32(w))) if (*w - 1.0).abs() < 1e-6)
        ));
    }

    // Large >16 sparse array BigU8 has index writes for 0, 31 (Red) AND 5 (Bright)
    let assigned_indices: Vec<u32> = sys
        .body
        .iter()
        .filter_map(|st| match st {
            MirStmt::Assign {
                target: kratu::mir::MirLValue::Index { index, .. },
                ..
            } => match index.as_ref() {
                MirExpr::Literal(MirConst::U32(i)) => Some(*i),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(assigned_indices.contains(&0), "{assigned_indices:?}");
    assert!(assigned_indices.contains(&31), "{assigned_indices:?}");
    assert!(assigned_indices.contains(&5), "{assigned_indices:?}");
}

#[test]
fn m3_prefab_const_shorthand_and_struct_enum_entity_nested_params() {
    let schema = standard_host_schema();
    let src = r#"
module m3::const_and_typed_params;
use kalpa::prelude;

const translation: vec3 = vec3(1.0, 2.0, 3.0);

struct Loadout {
    power: f32 = 1.0,
    tier: u32 = 1_u32,
}

enum Faction {
    @default Neutral = 0,
    Allied = 1,
    Hostile = 2,
}

tag Anchor;

component UnitData {
    loadout: Loadout,
    faction: Faction = Faction::Neutral,
    leader: Entity,
}

prefab ConstShorthand() {
    EntityName("const_prefab"),
    Transform { translation },
}

prefab BaseUnit(loadout: Loadout, faction: Faction, leader: Entity) {
    UnitData { loadout, faction, leader },
}

prefab MidUnit(loadout: Loadout, faction: Faction, leader: Entity) {
    ..BaseUnit(loadout, faction, leader),
    Transform { translation },
}

prefab TopUnit(loadout: Loadout, faction: Faction, leader: Entity) {
    ..MidUnit(loadout, faction, leader),
    EntityName("typed_unit"),
}

sys spawn_all {
    spawn {
        ..ConstShorthand(),
    };
    spawn {
        EntityName("sys_const_shorthand"),
        Transform { translation },
        Anchor,
    };
}

sys spawn_typed {
    query(e: Entity).with<Anchor>().spawn(|c| {
        ..TopUnit(
            Loadout { power: 42.5, tier: 3_u32 },
            Faction::Allied,
            c.e,
        ),
    });
}

schedule Startup { spawn_all }
schedule Update { spawn_typed }
"#;
    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error),
        "parse errors: {:#?}",
        parsed.diagnostics
    );
    let (mir, warnings) = analyze_with_warnings(&parsed, &schema)
        .unwrap_or_else(|e| panic!("m3_const_and_typed_params sema failed:\n{e:#?}"));
    assert!(
        warnings.is_empty(),
        "unexpected sema warnings:\n{warnings:#?}"
    );
    let syms = HostSymTable::standard();
    let (_compiled, clif) = compile_jit_with_clif(&mir, syms.as_slice()).expect("compile_jit");
    assert_clif_clean(&clif);
    let wasm = compile_wasm(&mir).expect("compile_wasm");
    validate_wasm_v8("m3_const_and_typed_params", &wasm.wasm_bytes);
    let rust = transpile_rust(&mir).expect("transpile_rust");
    assert!(rust.contains("Faction::Allied"), "{rust}");
    assert!(rust.contains("Loadout"), "{rust}");
    let fmt1 = format_kratu(src).expect("fmt1");
    let fmt2 = format_kratu(&fmt1).expect("fmt2");
    assert_eq!(fmt1, fmt2);
    // Only W0201 naming hint on lowercase `const translation` (zero other lint warnings)
    let lint_rep = lint_kratu(src, &schema, &LintConfig::default());
    assert!(
        lint_rep
            .diagnostics
            .iter()
            .all(|d| d.code == "W0201" && d.message.contains("translation")),
        "unexpected lint warnings: {:#?}",
        lint_rep.diagnostics
    );
}
