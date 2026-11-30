#![forbid(unsafe_code)]
//! Comprehensive integration tests for Milestone M5:
//! - P2 Self-Contained `fsm` Behavior (`on_enter`, `tick`, `on_exit` — Remedy 4)

mod common;

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use common::{HostSymTable, assert_clif_clean};
use kratu::jit::compile_jit_with_clif;
use kratu::lint::LintConfig;
use kratu::mir::{HostSchema, MirPattern, MirSink, MirStmt};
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
fn m5_fsm_behavior_mir_jit_wasm_transpile_and_fmt() {
    let schema = standard_host_schema();
    let src = r#"
module m5::fsm_behavior;
use kalpa::prelude;

tag Marked;
@sparse component Shield { pts: f32 = 10.0 }
component Trace { seq: u32 = 0, ticks: u32 = 0, go: bool = false, early: bool = false }
resource GlobalOut { transitions: u32 = 0, tick_hits: u32 = 0 }
entity event Ping { code: u32 }
message Notice { code: u32 }

fsm UnitFsm(out: &mut GlobalOut) for entity require(Transform) query(tf: &mut Transform, sh: Option<&Shield>, tr: &mut Trace) {
    @default Patrol {
        on_enter || {
            out.transitions += 1_u32;
        }
        tick |(tf, sh, tr)| {
            tr.seq = tr.seq * 10_u32 + 1_u32;
            if sh.is_some() {
                tf.translation.x += 1.0;
            }
            if tr.early {
                return;
            }
            tr.ticks += 1_u32;
        }
        on_exit |(_, _, tr)| {
            tr.seq = tr.seq * 10_u32 + 2_u32;
            send(Notice { code: 7_u32 });
        }
    }
    Alert {
        on_enter |c| {
            c.tr.seq = c.tr.seq * 10_u32 + 3_u32;
            insert(c.entity, { Marked });
            trigger(c.entity, Ping { code: 9_u32 });
        }
        tick |c| {
            for i in 0..4 {
                if i == 1 {
                    return;
                }
                c.tr.ticks += 1_u32;
            }
            c.tr.ticks += 100_u32;
        }
        on_exit {
            out.transitions += 10_u32;
        }
    },
    PlainIdle,
    Terminal {
        tick {
            out.tick_hits += 1_u32;
        }
    },
    transition Patrol -> Alert
        when |(_, _, tr)| tr.go
        do |(_, _, tr)| {
            tr.seq = tr.seq * 10_u32 + 9_u32;
            out.transitions += 1_u32;
        };
    transition Alert -> Alert when |(_, _, tr)| tr.ticks < 5_u32;
    transition Alert -> Terminal when |(_, _, tr)| tr.ticks >= 5_u32;
}

sys setup {
    spawn { UnitFsm::Patrol, Transform {}, Shield {}, Trace { go: true } };
}

sys read_msgs(out: &mut GlobalOut) {
    out.transitions += messages<Notice>().count() as u32;
}

on Ping(ev, _target: Entity, out: &mut GlobalOut) {
    out.transitions += ev.code;
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { UnitFsm, read_msgs } }
"#;
    let (mir, _clif, _rust, _wasm) = assert_clean_all_pipelines("m5_fsm_behavior", src, &schema);

    let fsm_sys = mir
        .systems
        .iter()
        .find(|s| s.name == "UnitFsm")
        .expect("UnitFsm MirSystem");
    assert_eq!(fsm_sys.queries.len(), 1);
    let MirSink::Update { body, .. } = &fsm_sys.queries[0].sink else {
        panic!("expected MirSink::Update");
    };
    let Some(MirStmt::Match { arms, .. }) = body.first() else {
        panic!("expected top-level Match in UnitFsm");
    };

    // Patrol(0), Alert(1), Terminal(3) all have explicit arms; PlainIdle(2) falls into Wildcard.
    let pat_discs: Vec<Option<u8>> = arms
        .iter()
        .map(|(p, _)| match p {
            MirPattern::EnumVariant(d) => Some(*d),
            MirPattern::Wildcard => None,
            _ => panic!("unexpected pattern {p:?}"),
        })
        .collect();
    assert_eq!(pat_discs, vec![Some(0), Some(1), Some(3), None]);

    // Patrol arm: tick (isolated in ForRange(0..1)) runs before transition `If`.
    let patrol_arm = &arms[0].1;
    assert_eq!(patrol_arm.len(), 2, "Patrol should have tick + if-chain");
    assert!(
        matches!(&patrol_arm[0], MirStmt::ForRange { var, .. } if var.starts_with("__fsm_hook_")),
        "Patrol tick return; must be isolated in ForRange(0..1): {:?}",
        patrol_arm[0]
    );
    let MirStmt::If { then_body, .. } = &patrol_arm[1] else {
        panic!("expected transition If after Patrol.tick");
    };
    // Verify execution order inside `then_body`:
    // Patrol.on_exit (Assign + SendMsg) -> Assign(*__fsm_state = Alert(1)) -> do (Assign + Assign) -> Alert.on_enter (Assign + Insert + Trigger)
    assert!(matches!(&then_body[0], MirStmt::Assign { .. }));
    assert!(matches!(&then_body[1], MirStmt::SendMsg { message, .. } if message == "Notice"));
    assert!(
        matches!(&then_body[2], MirStmt::Assign { .. }),
        "expected *__fsm_state = Alert assignment at index 2, got {:?}",
        then_body[2]
    );
    assert!(matches!(&then_body[3], MirStmt::Assign { .. }));
    assert!(matches!(&then_body[4], MirStmt::Assign { .. }));
    assert!(matches!(&then_body[5], MirStmt::Assign { .. }));
    assert!(matches!(&then_body[6], MirStmt::Insert { .. }));
    assert!(matches!(&then_body[7], MirStmt::Trigger { event, .. } if event == "Ping"));

    // Alert arm: tick has nested loop `return;` isolated via `__fsm_ret_` + outer `ForRange(0..1)`.
    let alert_arm = &arms[1].1;
    assert!(
        matches!(
            &alert_arm[0],
            MirStmt::ForRange { var, body, .. }
                if var.starts_with("__fsm_hook_")
                    && matches!(&body[0], MirStmt::Let { name, .. } if name.starts_with("__fsm_ret_"))
        ),
        "Alert tick loop return; must introduce __fsm_ret_ flag: {:?}",
        alert_arm[0]
    );
}

#[test]
fn m5_fsm_behavior_negative_diagnostics() {
    let schema = standard_host_schema();

    // 1. Duplicate on_enter / tick / on_exit -> E0303
    for hook in ["on_enter", "tick", "on_exit"] {
        let dup_src = format!(
            "module m5::dup;\ncomponent A {{ x: u32 = 0 }}\nfsm F for entity query(a: &mut A) {{\n @default S {{ {hook} |c| {{ c.a.x += 1_u32; }} {hook} |c| {{}} }},\n}}\nschedule FixedUpdate {{ F }}\n"
        );
        assert_sema_error(&dup_src, "E0303", &schema);
    }

    // 2. Unknown hook name -> E0002 parse error
    let unk_src = r#"
module m5::unk;
component A { x: u32 = 0 }
fsm F for entity query(a: &mut A) {
    @default S {
        on_update |c| { c.a.x += 1_u32; }
    },
}
schedule FixedUpdate { F }
"#;
    let parsed = parse(unk_src);
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error && d.code == "E0002"),
        "expected E0002 for unknown hook, got {:?}",
        parsed.diagnostics
    );

    // 3. Mutating &T or @immutable component in hook -> E0302
    let mut_ro = r#"
module m5::ro;
@immutable component Spec { v: f32 = 1.0 }
fsm F for entity query(s: &Spec) {
    @default S {
        on_enter |(s)| { s.v = 2.0; }
    },
}
schedule FixedUpdate { F }
"#;
    assert_sema_error(mut_ro, "E0302", &schema);

    let mut_imm = r#"
module m5::imm;
@immutable component Spec { v: f32 = 1.0 }
fsm F for entity query(s: &mut Spec) {
    @default S {
        tick |c| {}
    },
}
schedule FixedUpdate { F }
"#;
    assert_sema_error(mut_imm, "E0302", &schema);

    // 4. Closure arity mismatch -> E0102
    let bad_arity = r#"
module m5::arity;
component A { x: u32 = 0 }
fsm F for entity query(a: &A) {
    @default S {
        on_exit |(a, b)| { let _x = a.x; }
    },
}
schedule FixedUpdate { F }
"#;
    assert_sema_error(bad_arity, "E0102", &schema);

    // 5. Unknown transition variant -> E0108
    let bad_var = r#"
module m5::var;
component A { x: u32 = 0 }
fsm F for entity query(a: &A) {
    @default X { tick |c| {} },
    transition X -> Missing when |c| true;
}
schedule FixedUpdate { F }
"#;
    assert_sema_error(bad_var, "E0108", &schema);

    // 6. Nested single(...) / query(...) in hook -> E0201
    let bad_nested = r#"
module m5::nested;
component A { x: u32 = 0 }
fsm F for entity query(a: &mut A) {
    @default X {
        on_enter |(a)| {
            let Some(other) = single(o: &A) else { return; };
            a.x = other.x;
        }
    },
}
schedule FixedUpdate { F }
"#;
    assert_sema_error(bad_nested, "E0201", &schema);

    // 7. Send + read same message inside one fsm -> E0201
    let bad_msg = r#"
module m5::msg_rw;
component A { x: u32 = 0 }
message Ev { v: u32 = 1 }
fsm F for entity query(a: &mut A) {
    @default X {
        on_exit |c| { send(Ev { v: 2_u32 }); }
        tick |c| { c.a.x += messages<Ev>().count() as u32; }
    },
}
schedule FixedUpdate { F }
"#;
    assert_sema_error(bad_msg, "E0201", &schema);

    // 8. `while` / `loop` inside hook -> E0205
    let bad_while = r#"
module m5::while_err;
component A { x: u32 = 0 }
fsm F for entity query(a: &mut A) {
    @default X {
        tick |c| { while true { break; } }
    },
}
schedule FixedUpdate { F }
"#;
    let pw = parse(bad_while);
    assert!(pw.diagnostics.iter().any(|d| d.code == "E0205"));
}

#[test]
fn m5_fsm_lint_warnings_and_fmt_preservation() {
    let schema = standard_host_schema();
    let src = r#"
@meta(title: "FSM Demo")
module m5::lint_fmt;

component A { x: u32 = 0 }

fsm F for entity query(a: &mut A) {
    // leading variant comment
    @default S {
        tick |c| {
            let mut unused_m = 1_u32;
            c.a.x += unused_m;
            return;
            c.a.x += 2_u32;
        }
    },
}

schedule FixedUpdate { F }
"#;
    let fmt1 = format_kratu(src).expect("format with comments and meta");
    let fmt2 = format_kratu(&fmt1).expect("re-format");
    assert_eq!(fmt1, fmt2);
    assert!(fmt1.contains("@meta(title: \"FSM Demo\")"));
    assert!(fmt1.contains("// leading variant comment"));

    let report = lint_kratu(src, &schema, &LintConfig::default());
    let codes: Vec<_> = report.diagnostics.iter().map(|d| d.code).collect();
    assert!(codes.contains(&"W0209"), "expected W0209 in {codes:?}");
    assert!(codes.contains(&"W0210"), "expected W0210 in {codes:?}");
}

#[test]
fn m5_iter2_exhaustive_divergence_and_if_expr_return_truncation() {
    let schema = standard_host_schema();
    let src = r#"
module m5::iter2_diverge;
use kalpa::prelude;

component FsmData { cond: bool = true, mode: u32 = 0, hit: u32 = 0, v: u32 = 0 }

fsm DivFsm for entity query(f: &mut FsmData) {
    @default P1a {
        tick |(f)| {
            if f.cond {
                return;
            } else {
                return;
            }
            f.hit += 1_u32;
        }
    },
    P1b {
        on_enter |(f)| {
            match f.mode {
                0_u32 => { return; }
                _ => { return; }
            }
            f.hit += 1_u32;
        }
        tick |(f)| {
            match f.cond {
                true => { return; }
                false => { return; }
                _ => {}
            }
            f.hit += 1_u32;
        }
    },
    P1f {
        tick |(f)| {
            let x = if f.cond { return; 1_u32 } else { 2_u32 };
            f.v += x;
        }
        on_exit |(f)| {
            let y = if f.cond { return; 1_u32 } else { return; 2_u32 };
            f.hit += y;
        }
    },
    transition P1a -> P1b when |(f)| f.mode == 1_u32;
    transition P1b -> P1f when |(f)| f.mode == 2_u32;
    transition P1f -> P1a when |(f)| f.mode == 3_u32;
}

sys setup {
    spawn { DivFsm::P1a, FsmData {} };
}

schedule Startup { setup }
schedule FixedUpdate { DivFsm }
"#;
    let (mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m5_iter2_diverge", src, &schema);

    let fsm_sys = mir
        .systems
        .iter()
        .find(|s| s.name == "DivFsm")
        .expect("DivFsm");
    let MirSink::Update { body, .. } = &fsm_sys.queries[0].sink else {
        panic!("expected Update sink");
    };
    let MirStmt::Match { arms, .. } = &body[0] else {
        panic!("expected top-level Match");
    };

    // P1a.tick: trailing `f.hit += 1_u32` must be truncated (only `If` inside `ForRange(0..1)`).
    let MirStmt::ForRange { body: p1a_body, .. } = &arms[0].1[0] else {
        panic!("expected ForRange in P1a");
    };
    assert_eq!(
        p1a_body.len(),
        1,
        "P1a trailing stmt should be truncated: {p1a_body:?}"
    );

    // P1b.tick: exhaustive bool match with trailing `_ => {}` must truncate `f.hit += 1_u32`.
    let MirStmt::ForRange { body: p1b_body, .. } = &arms[1].1[0] else {
        panic!("expected ForRange in P1b");
    };
    assert_eq!(
        p1b_body.len(),
        1,
        "P1b trailing stmt should be truncated: {p1b_body:?}"
    );

    // P1f.tick: `IfExpr` `then_val` (`1_u32`) must be stripped to `None`.
    let MirStmt::ForRange { body: p1f_body, .. } = &arms[2].1[0] else {
        panic!("expected ForRange in P1f");
    };
    let MirStmt::Let {
        expr: kratu::mir::MirExpr::IfExpr {
            then_val, else_val, ..
        },
        ..
    } = &p1f_body[0]
    else {
        panic!("expected Let with IfExpr in P1f: {p1f_body:?}");
    };
    assert!(
        then_val.is_none(),
        "expected then_val stripped, got {then_val:?}"
    );
    assert!(else_val.is_some(), "expected else_val kept");

    // Transpiled Rust must not emit unreachable `f.hit += 1_u32` or `1_u32` inside `IfExpr`.
    assert!(
        !rust.contains("f.hit +="),
        "unexpected unreachable f.hit += in transpiled Rust:\n{rust}"
    );
    assert!(
        !rust.contains("1_u32\n") && !rust.contains("1_u32;"),
        "unexpected unreachable 1_u32 in transpiled Rust:\n{rust}"
    );
}

#[test]
fn m5_tier5_compound_diverging_if_match_in_fsm_hooks_all_pipelines() {
    let schema = standard_host_schema();
    let src = r#"
module m5::tier5_compound_div;

component Cfg { flag: bool = true, mode: u32 = 0, out: f32 = 0.0 }

fsm CompDivFsm for entity query(cfg: &mut Cfg) {
    @default A {
        tick |(cfg,)| {
            let _x = 1_u32 + if cfg.flag { return; 1_u32 } else { return; 2_u32 };
        }
    },
    B {
        on_enter |(cfg,)| {
            let (_a, _b) = (if cfg.flag { return; 1_u32 } else { return; 2_u32 }, 3_u32);
        }
        tick |(cfg,)| {
            cfg.out = 1.0 + if cfg.flag { return; 1.0 } else { return; 2.0 };
        }
    },
    C {
        on_enter |(cfg,)| {
            let _m1 = 10_u32 + match cfg.mode {
                0_u32 => { return; 1_u32 }
                _ => { return; 2_u32 }
            };
        }
        tick |(cfg,)| {
            let _sc = cfg.flag && if cfg.mode == 0_u32 { return; true } else { return; false };
            cfg.out += 2.0;
        }
        on_exit |(cfg,)| {
            let _nested = if cfg.flag {
                1_u32 + if cfg.mode == 0_u32 { return; 1_u32 } else { return; 2_u32 }
            } else {
                5_u32
            };
            cfg.out += _nested as f32;
        }
    },
    transition A -> B when |(cfg,)| cfg.mode == 1_u32;
    transition B -> C when |(cfg,)| cfg.mode == 2_u32;
}

sys setup {
    spawn { CompDivFsm::A, Cfg {} };
}

schedule Startup { setup }
schedule FixedUpdate { CompDivFsm }
"#;
    let (_mir, _clif, rust, _wasm) =
        assert_clean_all_pipelines("m5_tier5_compound_div", src, &schema);
    assert!(
        !rust.contains("1_u32 + (if")
            && !rust.contains("1.0_f32 + (if")
            && !rust.contains("10_u32 + (match")
            && !rust.contains(", 3_u32)"),
        "compound diverging expressions must be flattened before transpiling:\n{rust}"
    );
}

#[test]
fn m5_tier5_synthetic_block_diverging_tails_in_fsm_hooks_all_pipelines() {
    let schema = standard_host_schema();
    // Covers GAP-1 ([c1], [c2], [c3], [c4], [c1e]) plus nested blocks, ForRange bounds,
    // Assign RHS, HelperFnCall args, and standalone diverging block statement inside `if`.
    let src = r#"
module m5::tier5_synth_blk_div;

component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }

fn combine(a: u32, b: u32) -> u32 {
    a + b
}

fsm SynthBlkFsm for entity query(cfg: &mut Cfg) {
    @default C1 {
        tick |(cfg,)| {
            // [c1] Block with diverging `if` tail in binary expression
            let _x: u32 = 1_u32 + {
                cfg.log += 10_u32;
                if cfg.flag { return; 3_u32 } else { return; 4_u32 }
            };
        }
    },
    C2 {
        on_enter |(cfg,)| {
            // [c2] Block with direct `return;` in binary expression
            let _x: u32 = 1_u32 + { cfg.log += 10_u32; return; 3_u32 };
        }
        tick |(cfg,)| {
            // [c3] Diverging block in `if` condition
            if ({ cfg.log += 1_u32; if cfg.flag { return; true } else { return; false } }) {
                cfg.log += 99_u32;
            }
        }
        on_exit |(cfg,)| {
            // [c4] Diverging block in `match` scrutinee
            match ({ cfg.log += 1_u32; if cfg.flag { return; 0_u32 } else { return; 1_u32 } }) {
                0_u32 => { cfg.log += 10_u32; }
                _ => {}
            }
        }
    },
    C1e {
        on_enter |(cfg,)| {
            // [c1e] `if` whose branches are both diverging blocks inside binary expression
            let _x: u32 = 1_u32 + (if cfg.flag { { cfg.log += 10_u32; return; 3_u32 } } else { { cfg.log += 20_u32; return; 4_u32 } });
        }
        tick |(cfg,)| {
            // Nested block inside binary expression
            let _x: u32 = 1_u32 + {
                let _a = 1_u32;
                {
                    cfg.log += 10_u32;
                    if cfg.flag { return; 3_u32 } else { return; 4_u32 }
                }
            };
        }
        on_exit |(cfg,)| {
            // Assign RHS + ForRange bounds + HelperFnCall args + nested block stmt in `if`
            if cfg.mode == 0_u32 {
                cfg.log = 1_u32 + { cfg.log += 10_u32; return; 3_u32 };
            } else if cfg.mode == 1_u32 {
                for _i in 0_u32..({ cfg.log += 2_u32; return; 3_u32 }) {
                    cfg.log += 50_u32;
                }
            } else if cfg.mode == 2_u32 {
                let _c = combine(1_u32, { cfg.log += 3_u32; return; 4_u32 });
            } else {
                {
                    cfg.log += 4_u32;
                    return;
                };
                cfg.log += 99_u32;
            }
        }
    },
    transition C1 -> C2 when |(cfg,)| cfg.mode == 1_u32;
    transition C2 -> C1e when |(cfg,)| cfg.mode == 2_u32;
    transition C1e -> C1 when |(cfg,)| cfg.mode == 3_u32;
}

sys setup {
    spawn { SynthBlkFsm::C1, Cfg {} };
}

schedule Startup { setup }
schedule FixedUpdate { SynthBlkFsm }
"#;
    let (_mir, _clif, rust, _wasm) =
        assert_clean_all_pipelines("m5_tier5_synth_blk_div", src, &schema);
    assert!(
        !rust.contains("1_u32 +")
            && !rust.contains("if true")
            && !rust.contains("cfg.log += 99_u32")
            && !rust.contains("cfg.log += 50_u32")
            && !rust.contains("combine(1_u32"),
        "diverging synthetic blocks must flatten cleanly with unreachable tails truncated:\n{rust}"
    );
}

#[test]
fn m5_tier5_gap2_gap3_gap4_fsm_break_continue_when_and_closure_ctrl_flow() {
    let schema = standard_host_schema();

    // GAP-2: `fsm` hooks without `return;` containing diverging `break;` / `continue;` expressions in `for` loops.
    // Also tests `when` with an inner `for` loop diverging `break;` (`p_when_for_break_div`) and
    // `spawn_batch` with an inner `for` loop diverging `break;`.
    let ok_src = r#"
module m5::tier5_gaps_ok;

component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
component Extra { val: u32 = 1 }

fsm LoopDivFsm for entity query(cfg: &mut Cfg) {
    @default A {
        tick |(cfg,)| {
            for _i in 0_u32..3_u32 {
                if cfg.flag {
                    let _x: u32 = 1_u32 + { cfg.log += 1_u32; break; 2_u32 };
                } else {
                    let _y: u32 = 1_u32 + { cfg.log += 2_u32; continue; 3_u32 };
                }
            }
        }
    },
    B {
        on_enter |(cfg,)| {
            spawn_batch(0_u32..2_u32, |idx| {
                Cfg {
                    flag: true,
                    mode: idx,
                    log: {
                        for _j in 0_u32..2_u32 {
                            let _k: u32 = 1_u32 + { break; 2_u32 };
                        }
                        idx
                    },
                }
            });
        }
        tick |c| {
            let _n: usize = query(ex: &Extra).entity(c.entity).filter(|(ex,)| {
                for _i in 0_u32..2_u32 {
                    let _x: u32 = 1_u32 + { break; 2_u32 };
                }
                ex.val > 0_u32
            }).count();
        }
    },
    transition A -> B when |(cfg,)| {
        for _i in 0_u32..2_u32 {
            let _x: u32 = 1_u32 + { break; 2_u32 };
        }
        cfg.mode == 1_u32
    };
}

sys setup {
    spawn { LoopDivFsm::A, Cfg {} };
    spawn { Extra {} };
}

sys filter_for_break {
    let _n: usize = query(c: &Cfg).filter(|(c,)| {
        for _i in 0_u32..2_u32 {
            let _x: u32 = 1_u32 + { break; 2_u32 };
        }
        c.flag
    }).count();
}

schedule Startup { setup }
schedule FixedUpdate { LoopDivFsm, filter_for_break }
"#;
    let (_mir, _clif, rust, _wasm) =
        assert_clean_all_pipelines("m5_tier5_gaps_ok", ok_src, &schema);
    assert!(
        !rust.contains("1_u32 +")
            && !rust.contains("let _x")
            && !rust.contains("let _y")
            && !rust.contains("let _k"),
        "diverging break/continue expressions must flatten in hooks, when, filter, and spawn_batch:\n{rust}"
    );

    // GAP-3 & GAP-4: `return` / escaping `break` inside `spawn_batch`, `fsm ... when`,
    // `.filter`, `.any`, `.reduce`, `.trigger`, `.send`, `.spawn`, and `prefab` are rejected cleanly with E0002.
    let err_cases = [
        (
            "p_spawn_batch_div",
            r#"
module m5::sb_ret;
component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
fsm F for entity query(cfg: &mut Cfg) {
    @default A {
        tick |(cfg,)| {
            spawn_batch(0_u32..3_u32, |i| {
                Cfg { flag: true, mode: i, log: { cfg.log += 1_u32; return; 0_u32 } }
            });
        }
    },
}
schedule FixedUpdate { F }
"#,
        ),
        (
            "p_spawn_batch_break",
            r#"
module m5::sb_brk;
component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
sys s {
    for _k in 0_u32..2_u32 {
        spawn_batch(0_u32..3_u32, |i| {
            Cfg { flag: true, mode: i, log: { break; 0_u32 } }
        });
    }
}
schedule Update { s }
"#,
        ),
        (
            "p_when_div",
            r#"
module m5::when_ret;
component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
fsm F for entity query(cfg: &mut Cfg) {
    @default A,
    B,
    transition A -> B when |(cfg,)| { if cfg.flag { return; true } else { false } };
}
schedule FixedUpdate { F }
"#,
        ),
        (
            "p_filter_ret",
            r#"
module m5::flt_ret;
component Cfg { flag: bool = true }
sys s {
    let _n = query(cfg: &Cfg).filter(|(cfg,)| { if cfg.flag { return; true } else { false } }).count();
}
schedule Update { s }
"#,
        ),
        (
            "p_any_ret",
            r#"
module m5::any_ret;
component Cfg { flag: bool = true }
sys s {
    let _b = query(cfg: &Cfg).any(|(cfg,)| { if cfg.flag { return; true } else { false } });
}
schedule Update { s }
"#,
        ),
        (
            "p_reduce_ret",
            r#"
module m5::red_ret;
component Cfg { mode: u32 = 0 }
sys s {
    let _sum = query(cfg: &Cfg).reduce(0_u32, |acc, (cfg,)| { if cfg.mode == 0_u32 { return; acc } else { acc + cfg.mode } });
}
schedule Update { s }
"#,
        ),
        (
            "p_query_update_outer_break",
            r#"
module m5::upd_outer_brk;
component Cfg { mode: u32 = 0 }
sys s {
    for _i in 0_u32..2_u32 {
        query(cfg: &mut Cfg).update(|(cfg,)| {
            if cfg.mode == 0_u32 { break; }
        });
    }
}
schedule Update { s }
"#,
        ),
        (
            "p_prefab_ret",
            r#"
module m5::prefab_ret;
component Cfg { mode: u32 = 0 }
prefab Bad() {
    Cfg { mode: { return; 0_u32 } }
}
sys s { spawn { ..Bad() }; }
schedule Update { s }
"#,
        ),
    ];

    for (label, src) in err_cases {
        let parsed = parse(src);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error),
            "{label}: unexpected parse errors: {:#?}",
            parsed.diagnostics
        );
        let errs = analyze_with_warnings(&parsed, &schema)
            .expect_err(&format!("{label}: expected E0002 semantic failure"));
        assert!(
            errs.iter().any(|d| d.code == "E0002"),
            "{label}: expected E0002, got: {errs:#?}"
        );
    }
}
