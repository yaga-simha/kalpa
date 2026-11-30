#![forbid(unsafe_code)]
//! Comprehensive integration tests for Milestone M4:
//! - P1 Composable `when` Boolean Conditions (`||`, `&&`, `!`, `()` over `in_state(...)`)
//! - P2 `@immutable` User Component Attribute (`E0302` on `&mut`, `#[component(immutable)]`)

mod common;

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use common::{HostSymTable, assert_clif_clean};
use kratu::jit::compile_jit_with_clif;
use kratu::lint::LintConfig;
use kratu::mir::{HostSchema, MirWhenCond};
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
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error),
        "unexpected parse errors while expecting `{expected_code}`:\n{:#?}",
        parsed.diagnostics
    );
    let errs = analyze_with_warnings(&parsed, schema).expect_err("expected semantic failure");
    assert!(
        errs.iter().any(|d| d.code == expected_code),
        "expected `{expected_code}`, got:\n{errs:#?}"
    );
}

#[test]
fn m4_composable_when_mir_jit_wasm_transpile_and_fmt() {
    let schema = standard_host_schema();
    let src = r#"
module m4::composable_when;
use kalpa::prelude;

state Match { @default Lobby, Playing, Victory, Defeat }
state Pause { @default Unpaused, Paused }
state Mode { @default Normal, Hard }

resource Counter { a: u32 = 0, b: u32 = 0 }

sys tick_a(cnt: &mut Counter) {
    if in_state(Mode::Hard) {
        cnt.a += 10_u32;
    } else {
        cnt.a += 1_u32;
    }
}

sys tick_b(cnt: &mut Counter) {
    cnt.b += 1_u32;
}

sys fast_path(cnt: &mut Counter) {
    cnt.a += 2_u32;
}

sys init_once(cnt: &mut Counter) {
    cnt.a += 1_u32;
}

schedule Update when in_state(Match::Playing) && !in_state(Pause::Paused) {
    set logic when (in_state(Mode::Normal) || in_state(Mode::Hard)) {
        tick_a,
        tick_b when !(in_state(Match::Victory) && in_state(Match::Defeat)),
        once init_once,
    }
}

schedule FixedUpdate when in_state(Match::Playing) {
    fast_path,
}

schedule PostUpdate when in_state(Match::Victory) || in_state(Match::Defeat) {
    tick_b,
}

schedule OnEnter(Match::Playing) {
    tick_b when in_state(Mode::Hard),
}

schedule OnExit(Match::Lobby) when in_state(Mode::Normal) {
    tick_a,
}
"#;
    let (mir, clif, rust, _wasm) = assert_clean_all_pipelines("m4_composable_when", src, &schema);

    // Single positive `when` retains `when_state` fast-path and `when_cond == None`.
    let fp = mir
        .schedules
        .iter()
        .find(|s| s.system == "fast_path")
        .expect("fast_path schedule");
    assert_eq!(fp.when_state, Some(("Match".into(), 1)));
    assert!(fp.when_cond.is_none());

    // Compound `when` keeps `when_state == None` and populates `MirWhenCond`.
    let ta = mir
        .schedules
        .iter()
        .find(|s| s.system == "tick_a" && s.schedule == "Update")
        .expect("tick_a schedule");
    assert!(ta.when_state.is_none());
    assert!(matches!(ta.when_cond, Some(MirWhenCond::And(_, _))));

    // Single positive `when` on `OnEnter` / `OnExit` routes through `when_cond` wrapper so JIT/Wasm enforce it.
    let on_enter_tb = mir
        .schedules
        .iter()
        .find(|s| s.system == "tick_b" && s.schedule == "OnEnter")
        .expect("OnEnter tick_b");
    assert!(on_enter_tb.when_state.is_none());
    assert_eq!(
        on_enter_tb.when_cond,
        Some(MirWhenCond::InState {
            state: "Mode".into(),
            variant: 1
        })
    );
    let on_exit_ta = mir
        .schedules
        .iter()
        .find(|s| s.system == "tick_a" && s.schedule == "OnExit")
        .expect("OnExit tick_a");
    assert!(on_exit_ta.when_state.is_none());
    assert_eq!(
        on_exit_ta.when_cond,
        Some(MirWhenCond::InState {
            state: "Mode".into(),
            variant: 0
        })
    );

    // `once` inside `schedule/set ... when ...` ignores inherited `when` so JIT and Rust both run once.
    let once_entry = mir
        .schedules
        .iter()
        .find(|s| s.system == "init_once")
        .expect("init_once schedule");
    assert!(once_entry.once_phase.is_some());
    assert!(once_entry.when_state.is_none());
    assert!(once_entry.when_cond.is_none());

    // Duplicate scheduling of `tick_b` gets distinct `when_cond` trees.
    let tb_entries: Vec<_> = mir
        .schedules
        .iter()
        .filter(|s| s.system == "tick_b")
        .collect();
    assert_eq!(tb_entries.len(), 3);
    assert!(tb_entries[0].when_cond.is_some());
    assert!(matches!(
        tb_entries[1].when_cond,
        Some(MirWhenCond::Or(_, _))
    ));

    // JIT emits `when_guard_*` wrapper functions calling target system functions.
    assert!(clif.contains("; fn when_guard_"), "expected guard:\n{clif}");
    assert!(clif.contains("; fn tick_a"), "expected tick_a:\n{clif}");

    // Transpiler emits Bevy 0.20.1 `.and_then(...)` / `.or_else(...)` / `not(...)`.
    let compact: String = rust.split_whitespace().collect();
    assert!(
        compact.contains(".and_then(not(in_state(Pause::Paused)))"),
        "missing .and_then(not(...)):\n{rust}"
    );
    assert!(
        compact.contains(".or_else(in_state(Mode::Hard))"),
        "missing .or_else(...):\n{rust}"
    );
    assert!(
        compact.contains("not(in_state(Match::Victory).and_then(in_state(Match::Defeat)))"),
        "missing not(A.and_then(B)):\n{rust}"
    );
    assert!(
        compact.contains(".run_if(in_state(Match::Playing))"),
        "missing single .run_if:\n{rust}"
    );
    assert!(
        !compact.contains("init_once.after(KratuSet::DynUpdate).run_if("),
        "once inside `schedule ... when ...` must not emit `.run_if`:\n{rust}"
    );

    // Formatter preserves `when (` space and keeps `!in_state(...)` tight.
    let formatted = format_kratu(src).expect("format_kratu");
    assert!(
        formatted.contains("when (in_state(Mode::Normal) || in_state(Mode::Hard))"),
        "expected space after `when` before `(`:\n{formatted}"
    );
    assert!(formatted.contains("&& !in_state(Pause::Paused)"));
}

#[test]
fn m4_immutable_component_all_pipelines() {
    let schema = standard_host_schema();
    let src = r#"
module m4::immutable_comp;
use kalpa::prelude;

@immutable
component Stats {
    power: u32 = 10,
    crit: f32 = 0.25,
}

@immutable
@sparse
@no_pad
component Card require(Transform) {
    id: u32 = 1,
    cost: u32 = 2,
}

resource Out { total: u32 = 0 }

sys setup {
    spawn { Stats { power: 40_u32 }, Card { id: 7_u32, cost: 3_u32 } };
}

sys read_all(out: &mut Out) {
    query(s: &Stats, c: &Card).for_each(|r| {
        out.total += r.s.power + r.c.id;
    });
    if let Some(s) = single(s: &Stats) {
        out.total += s.power;
    }
}

schedule Startup { setup }
schedule Update { read_all }
"#;
    let (mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m4_immutable_comp", src, &schema);

    let stats = mir
        .components
        .iter()
        .find(|c| c.name == "Stats")
        .expect("Stats");
    assert!(stats.immutable);
    let card = mir
        .components
        .iter()
        .find(|c| c.name == "Card")
        .expect("Card");
    assert!(card.immutable);

    assert!(rust.contains("#[component(summary_tick)]\n#[component(immutable)]\npub struct Stats"));
    assert!(rust.contains(
        "#[component(storage = \"SparseSet\")]\n#[component(immutable)]\n#[require(Transform)]\npub struct Card"
    ));
}

#[test]
fn m4_negative_diagnostics() {
    let schema = standard_host_schema();

    // Non-in_state predicates in `when`
    assert_sema_error(
        "module m4::bad_when1;\nstate S { @default A }\nsys s {}\nschedule Update when true { s }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_when2;\nstate S { @default A }\nsys s {}\nschedule Update when in_state(S::A) && 1 == 1 { s }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_when3;\nstate S { @default A }\nsys s {}\nschedule Update when -in_state(S::A) { s }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_when4;\nstate S { @default A, B }\nsys s {}\nschedule Update when in_state(S::A) == in_state(S::B) { s }\n",
        "E0102",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_when5;\nstate S { @default A }\nsys s {}\nschedule Update when in_state(S::A) || in_state(S::Missing) { s }\n",
        "E0101",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_when6;\nstate S { @default A, B }\nsys s {}\nschedule Update { once s when in_state(S::A) || in_state(S::B) }\n",
        "E0208",
        &schema,
    );

    // `@immutable` invalid placement, args, and `&mut` queries
    assert_sema_error(
        "module m4::bad_imm1;\n@immutable resource R { x: u32 = 0 }\n",
        "E0002",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_imm2;\n@immutable struct P { x: u32 }\n",
        "E0002",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_imm3;\n@immutable(flag: true) component C { x: u32 = 0 }\n",
        "E0002",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_imm4;\n@immutable component C { x: u32 = 0 }\nsys s { query(c: &mut C).update(|r| { r.c.x = 1_u32; }); }\nschedule Update { s }\n",
        "E0302",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_imm5;\n@immutable component C { x: u32 = 0 }\nsys s { let _n = query(c: ?&mut C).count(); }\nschedule Update { s }\n",
        "E0302",
        &schema,
    );
    assert_sema_error(
        "module m4::bad_imm6;\n@immutable component C { x: u32 = 0 }\nsys s { let _n = query(c: Option<&mut C>).count(); }\nschedule Update { s }\n",
        "E0302",
        &schema,
    );
}
