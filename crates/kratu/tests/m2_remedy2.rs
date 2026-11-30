#![forbid(unsafe_code)]
//! Comprehensive integration tests for Milestone M2: P0 Query Ergonomics (Google Doc Remedy 2).
//!
//! Covers:
//! 1. Destructured query & FSM closures (`|(a, b)|`, `|(tf)|`, `|(tf,)|`, `_` wildcards,
//!    `.reduce(init, |acc, (a, b)| ...)`, `fsm` `transition ... when |(a, b)| ... do |(a, b)|`,
//!    `Option<&T>`/`?&mut T` destructured narrowing, `Entity`, and 100% v0.1 `|c|` compatibility).
//! 2. `single(...)` query source (0 -> `E0002`, 1 term -> `Option<T>`, >=2 -> `Option<(T0, ...)>`,
//!    `&mut`/`?&mut` rejection, `.with`/`.without`/`.changed`/`.added`/`.filter`/`.named`/`.probe`,
//!    sink rejection, `E0204` pure fn / `E0201` nested, `Option<Single<D, F>>` vs `Query` fallback).
//! 3. `let <Pat> = <Expr> else <Block>;` (diverging `else`, refutable `let` rejection, scoping),
//!    tuple expressions/types/patterns (`E0103` POD field ban, `PatCover::Tuple` exhaustiveness).
//! 4. Execution parity across Cranelift JIT (`compile_jit_with_clif`), WebAssembly 2.0 (real
//!    execution in Node V8 across 0/1/2 entities & multi-chunk `CHUNK_STOP`), standalone Rust
//!    transpilation, lossless formatter idempotency, and linter cleanliness.

mod common;

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use common::{HostSymTable, assert_clif_clean};
use kratu::jit::compile_jit_with_clif;
use kratu::lint::LintConfig;
use kratu::mir::HostSchema;
use kratu::sema::analyze_with_warnings;
use kratu::{
    Severity, analyze, compile_wasm, format_kratu, lint_kratu, parse, standard_host_schema,
    transpile_rust,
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
// 1. Destructured Query & FSM Closures (Positive + Negative + Transpile)
// ============================================================================

#[test]
fn m2_destructured_closures_all_forms_and_transpile_clean() {
    let src = r#"
module m2::destructured;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { dx: f32 = 1.0, dy: f32 = 0.0 }
component Shield { hp: f32 = 10.0 }
tag Active;
message HitMsg { dmg: i32 = 5 }
resource Out { sum: f32 = 0.0, msg_sum: i32 = 0 }

fsm GuardFsm for entity query(p: &Pos, s: ?&Shield) {
    @default Patrol,
    Alert,
    transition Patrol -> Alert when |(p, _)| p.x > 5.0 do |(p, sh)| {
        if sh.is_some() {
            info!("alert at {}", p.x);
        }
    };
}

sys integrate_and_check(out: &mut Out) {
    // 1-term parenthesized without and with trailing comma
    query(tf: &mut Transform).update(|(tf)| {
        tf.translation.x += 1.0;
    });
    query(tf: &mut Transform).for_each(|(tf,)| {
        let _y = tf.translation.y;
    });

    // Multi-term destructured with wildcards, Entity, optional narrowing & legacy |c| coexistence
    query(e: Entity, p: &mut Pos, v: &Vel, sh: ?&mut Shield)
        .with<Active>()
        .filter(|(_, p, v, _)| p.x + v.dx > -100.0)
        .update(|(ent, p, v, sh)| {
            p.x += v.dx;
            if sh.is_some() {
                sh.hp += 1.0;
                if let Some(s) = sh {
                    let _ = s.hp + p.y;
                }
            }
            if sh.is_none() {
                let _ = ent;
            }
        });

    // Wildcard-only destructuring
    let _cnt = query(p: &Pos, v: &Vel).filter(|(_, _)| true).count();

    // Legacy |c| cursor closure still 100% valid
    query(p: &mut Pos).update(|c| {
        c.p.y += 2.0;
    });

    // Reduce with destructured item (1-term & 2-term) and message reduce
    out.sum = query(p: &Pos).reduce(0.0, |acc, (p,)| acc + p.x);
    out.msg_sum = messages<HitMsg>().reduce(0, |acc, (m)| acc + m.dmg);
}

schedule FixedUpdate { GuardFsm, integrate_and_check }
"#;

    let (_, _, rust, _) =
        assert_clean_all_pipelines("m2_destructured", src, &standard_host_schema());
    // Transpile must emit `|mut tf|` / `|tf|` (never `|(mut tf)|`) and clean tuple patterns
    assert!(!rust.contains("|(mut tf)|"), "{rust}");
    assert!(!rust.contains("|(tf)|"), "{rust}");
    assert!(
        rust.contains("for mut tf in &mut") || rust.contains("par_iter_mut().for_each(|mut tf|"),
        "{rust}"
    );
}

#[test]
fn m2_destructured_closures_negative_diagnostics() {
    let schema = standard_host_schema();

    // Empty tuple destructuring `|()|`
    assert_sema_error(
        r#"
module m2::neg_empty;
component Pos { x: f32 = 0.0 }
sys s { query(p: &Pos).for_each(|()| {}); }
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Positional arity mismatch (too few / too many)
    assert_sema_error(
        r#"
module m2::neg_arity;
component Pos { x: f32 = 0.0 }
component Vel { dx: f32 = 1.0 }
sys s { query(p: &Pos, v: &Vel).for_each(|(p)| { let _ = p.x; }); }
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Duplicate bindings `|(x, x)|`
    assert_sema_error(
        r#"
module m2::neg_dup;
component Pos { x: f32 = 0.0 }
component Vel { dx: f32 = 1.0 }
sys s { query(p: &Pos, v: &Vel).for_each(|(x, x)| { let _ = x; }); }
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Duplicate across accumulator and element in reduce: `|acc, (acc,)|`
    assert_sema_error(
        r#"
module m2::neg_reduce_dup;
component Pos { x: f32 = 0.0 }
sys s { let _ = query(p: &Pos).reduce(0.0, |acc, (acc,)| acc + acc.x); }
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // `messages<M>().reduce` expects 1 element in tuple
    assert_sema_error(
        r#"
module m2::neg_msg_arity;
message Hit { dmg: i32 = 1 }
sys s { let _ = messages<Hit>().reduce(0, |acc, (a, b)| acc); }
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Immutable write `E0302`
    assert_sema_error(
        r#"
module m2::neg_immut_write;
component Pos { x: f32 = 0.0 }
sys s { query(p: &Pos).update(|(p)| { p.x = 1.0; }); }
schedule Update { s }
"#,
        "E0302",
        &schema,
    );

    // Un-narrowed optional write `E0201`
    assert_sema_error(
        r#"
module m2::neg_opt_unnarrowed;
component Shield { hp: f32 = 10.0 }
sys s { query(sh: ?&mut Shield).update(|(sh)| { sh.hp = 5.0; }); }
schedule Update { s }
"#,
        "E0201",
        &schema,
    );

    // FSM arity must exclude implicit `__fsm_state` (`query` has 1 term, passing 2 fails)
    assert_sema_error(
        r#"
module m2::neg_fsm_arity;
component Pos { x: f32 = 0.0 }
fsm F for entity query(p: &Pos) {
    @default A, B,
    transition A -> B when |(s, p)| p.x > 0.0;
}
schedule Update { F }
"#,
        "E0102",
        &schema,
    );
}

// ============================================================================
// 2. `single(...)`, `let ... else`, Tuple Patterns & Types
// ============================================================================

#[test]
fn m2_single_let_else_and_tuples_all_pipelines_and_transpile_modes() {
    let src = r#"
module m2::single_and_let_else;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { dx: f32 = 1.0 }
component Shield { hp: f32 = 5.0 }
tag Hero;
resource Out { score: f32 = 0.0, fallback_hit: i32 = 0 }

fn pair_sum(p: (f32, f32)) -> f32 {
    let (a, b) = p;
    a + b
}

sys process_single(out: &mut Out) {
    // 1. Native Single<&Pos, (With<Hero>, Without<Vel>)> (1 term -> Option<Pos>, NOT Option<(Pos,)>)
    let hero_pos = single(p: &Pos).with<Hero>().without<Vel>().probe("hero_pos");
    if hero_pos.is_none() {
        out.fallback_hit += 1;
    }

    // 2. Native Option<Single<(&Pos, Option<&Shield>)>> + `let Some((p, sh)) = ... else { return; }`
    let Some((p, sh)) = single(p: &Pos, sh: ?&Shield).with<Hero>() else {
        out.fallback_hit += 10;
        return;
    };

    // 3. Fallback Query mode (.named + .filter) + tuple destructuring
    let Some((e, fp)) = single(e: Entity, p: &Pos)
        .named("boss")
        .filter(|(_, p)| p.x >= 0.0)
    else {
        return;
    };
    let _ = e;

    // 4. let ... else inside bounded loop using `break` / `continue`
    let opt_pair: Option<(f32, f32)> = Some((p.x, fp.y));
    for i in 0..3 {
        let Some((x, y)) = opt_pair else {
            continue;
        };
        if i == 2 {
            out.score = pair_sum((x, y));
            break;
        }
    }

    // 5. match with tuple patterns & Option<(T0, T1)>
    let s = match sh {
        Some(v) => v.hp,
        None => 0.0,
    };
    out.score += s;
    let tup: (bool, i32) = (true, 7);
    let m: i32 = match tup {
        (true, n) => n,
        (false, _) => 0,
    };
    let _ = m;
}

schedule FixedUpdate { process_single }
"#;

    let (_, _, rust, _) =
        assert_clean_all_pipelines("m2_single_and_let_else", src, &standard_host_schema());
    assert!(
        rust.contains("Option<Single<&Pos, (With<Hero>, Without<Vel>)>>"),
        "expected native Option<Single<...>>:\n{rust}"
    );
    assert!(
        rust.contains("Option<Single<(&Pos, Option<&Shield>), With<Hero>>>"),
        "expected native multi-term Option<Single<...>>:\n{rust}"
    );
    assert!(
        rust.contains("Query<(Entity, &Pos, &Name)>"),
        "expected Query fallback for .named/.filter:\n{rust}"
    );
    assert!(rust.contains("else {"), "{rust}");
}

#[test]
fn m2_single_let_else_and_tuple_negative_diagnostics() {
    let schema = standard_host_schema();

    // `single()` with 0 terms -> E0002
    assert_sema_error(
        r#"
module m2::neg_single_empty;
sys s { let _ = single(); }
schedule Update { s }
"#,
        "E0002",
        &schema,
    );

    // `single` with `&mut` -> E0302
    assert_sema_error(
        r#"
module m2::neg_single_mut;
component Pos { x: f32 = 0.0 }
sys s { let _ = single(p: &mut Pos); }
schedule Update { s }
"#,
        "E0302",
        &schema,
    );

    // `single` with sink `.count()` / `.update()` -> E0207
    assert_sema_error(
        r#"
module m2::neg_single_sink;
component Pos { x: f32 = 0.0 }
sys s { let _ = single(p: &Pos).count(); }
schedule Update { s }
"#,
        "E0207",
        &schema,
    );

    // `single` inside pure `fn` -> E0204
    assert_sema_error(
        r#"
module m2::neg_single_fn;
component Pos { x: f32 = 0.0 }
fn bad() -> i32 {
    let _ = single(p: &Pos);
    0
}
"#,
        "E0204",
        &schema,
    );

    // `single` nested inside `query` -> E0201
    assert_sema_error(
        r#"
module m2::neg_single_nested;
component Pos { x: f32 = 0.0 }
component Vel { dx: f32 = 1.0 }
sys s {
    query(v: &Vel).for_each(|(v)| {
        let _ = single(p: &Pos);
        let _ = v.dx;
    });
}
schedule Update { s }
"#,
        "E0201",
        &schema,
    );

    // Non-diverging `else` in `let ... else` -> E0102
    assert_sema_error(
        r#"
module m2::neg_let_else_nondiv;
sys s {
    let opt: Option<i32> = Some(1);
    let Some(x) = opt else {
        let _y = 2;
    };
    let _ = x;
}
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Refutable `let` without `else` -> E0102
    assert_sema_error(
        r#"
module m2::neg_let_refutable;
sys s {
    let opt: Option<i32> = Some(1);
    let Some(x) = opt;
    let _ = x;
}
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Tuple type banned in POD component field -> E0103
    assert_sema_error(
        r#"
module m2::neg_tuple_pod;
component Bad { pair: (f32, f32) }
"#,
        "E0103",
        &schema,
    );
}

#[test]
fn m2_single_uses_entity_sets_clif_entities_load_and_transpile_entity() {
    let valid_src = r#"
module m2::single_entity_flag;
component Pos { x: f32 = 0.0 }
sys check {
    let _e_opt = single(e: Entity, p: &Pos);
}
schedule Update { check }
"#;
    let (_mir, clif, rust, _) =
        assert_clean_all_pipelines("m2_single_entity_flag", valid_src, &standard_host_schema());
    assert!(
        rust.contains("Option<Single<(Entity, &Pos)>>"),
        "expected Entity in Single query:\n{rust}"
    );
    // `ChunkView::entities` sits at offset +8 on 64-bit targets; chunk_cb_0 must load it
    // when `single(e: Entity, ...)` is used even without `.filter(...)`.
    assert!(
        clif.contains("+8"),
        "expected ChunkView::entities load in CLIF:\n{clif}"
    );
}

// ============================================================================
// 3. Real Node V8 WebAssembly Execution Parity (0, 1, 2+ entities, BoolNiche)
// ============================================================================

#[test]
fn m2_wasm_executes_single_and_destructured_closures_in_node_v8() {
    let Ok(node_ok) = Command::new("node").arg("--version").output() else {
        return;
    };
    if !node_ok.status.success() {
        return;
    }

    let src = r#"
module m2::wasm_exec_test;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Flag { ok: bool = false }
resource Out { single_x: f32 = -1.0, sum_x: f32 = 0.0, count_hits: i32 = 0, flag_val: i32 = -1 }

sys step(out: &mut Out) {
    // 1. Destructured query update + reduce
    out.sum_x = query(p: &Pos).reduce(0.0, |acc, (p,)| acc + p.x);

    // 2. Single on Enum/Pod + let ... else
    if let Some((p, fl)) = single(p: &Pos, fl: &Flag) {
        out.flag_val = if fl.ok { 1 } else { 0 };
        out.single_x = p.x + p.y;
    } else {
        out.flag_val = 2;
        out.single_x = -99.0;
    }

    let Some(p_only) = single(p: &Pos) else {
        out.count_hits = 0;
        return;
    };
    out.count_hits = 1;
    out.single_x += p_only.y;
}

schedule Update { step }
"#;
    let mir = analyze(&parse(src), &standard_host_schema()).expect("sema");
    let wasm = compile_wasm(&mir).expect("compile_wasm");

    // Pass Wasm bytes as base64 on stdin/env or temp file and test 0, 1, 2 (1 chunk), and 2 (2 chunks -> CHUNK_STOP)!
    let wasm_b64 = base64_encode(&wasm.wasm_bytes);
    let js = r#"
const wasmBytes = Buffer.from(process.argv[1], "base64");
const mem = new WebAssembly.Memory({ initial: 16 });
const tbl = new WebAssembly.Table({ initial: 64, element: "anyfunc" });
const memBase = new WebAssembly.Global({ value: "i32", mutable: false }, 0x10000);
const tblBase = new WebAssembly.Global({ value: "i32", mutable: false }, 16);
const sp = new WebAssembly.Global({ value: "i32", mutable: true }, 0x8000);
const dv = () => new DataView(mem.buffer);
const readStr = (ptr, len) => Buffer.from(mem.buffer, ptr, len).toString("utf8");

let nextHandle = 1;
const systems = {};
const outPtr = 0x2000;
const sysCtxPtr = 0x2400;

// Layout 2 chunks in memory:
// Chunk 0 @ 0x2280, Chunk 1 @ 0x2300
let activeChunks = [];
let stopSeen = false;

const slots = {
  s0: (_ctx, mdPtr) => {
    const view = dv();
    const sysPtr = view.getUint32(mdPtr + 32, true);
    const sysCount = view.getUint32(mdPtr + 36, true);
    for (let i = 0; i < sysCount; i++) {
      const base = sysPtr + i * 76;
      const name = readStr(view.getUint32(base + 0, true), view.getUint32(base + 4, true));
      const entryIdx = view.getUint32(base + 40, true);
      systems[name] = entryIdx;
    }
    return 0;
  },
  s1: (_ctx, _k, _np, _h, outP) => { dv().setUint32(outP, nextHandle++, true); return 0; },
  s2: (_sysCtx, _qIdx, _mode, cbIdx, userData) => {
    const fn = tbl.get(cbIdx);
    stopSeen = false;
    for (const chunkPtr of activeChunks) {
      const mask = fn(chunkPtr, userData);
      if ((mask & (1n << 63n)) !== 0n) {
        stopSeen = true;
        break;
      }
    }
    return 0;
  },
  s3: () => 2,
  s4: () => outPtr,
  s5: () => 0, s6: () => 0, s7: () => 0, s8: () => 0, s9: () => {}, s10: () => 2, s11: () => 2, s12: () => {},
};

const leb = (n) => {
  const out = []; let v = n >>> 0;
  do { let b = v & 0x7f; v >>>= 7; if (v !== 0) b |= 0x80; out.push(b); } while (v !== 0);
  return out;
};
const encStr = (s) => [...leb(s.length), ...Buffer.from(s, "utf8")];
const sec = (id, body) => [id, ...leb(body.length), ...body];
const slotDefs = [
  ["s0", [0x7f,0x7f],[0x7f]], ["s1", [0x7f,0x7f,0x7f,0x7e,0x7f],[0x7f]],
  ["s2", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s3", [0x7f,0x7f,0x7f],[0x7f]],
  ["s4", [0x7f,0x7f,0x7f],[0x7f]], ["s5", [0x7f,0x7f,0x7e,0x7f,0x7f],[0x7f]],
  ["s6", [0x7f,0x7f,0x7f],[0x7f]], ["s7", [0x7f,0x7f,0x7f],[0x7f]],
  ["s8", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s9", [0x7f,0x7f,0x7f,0x7f],[]],
  ["s10", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s11", [0x7f,0x7f,0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]],
  ["s12", [0x7f,0x7f,0x7f,0x7f],[]],
];
const te = [], ie = [], ee = [];
slotDefs.forEach(([n, p, r], i) => {
  te.push(0x60, p.length, ...p, r.length, ...r);
  ie.push(...encStr("js"), ...encStr(n), 0x00, i);
  ee.push(...encStr(n), 0x00, i);
});
const tramp = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  ...sec(1,[slotDefs.length,...te]), ...sec(2,[slotDefs.length,...ie]), ...sec(7,[slotDefs.length,...ee]),
])), { js: slots });

const hostApiPtr = 0x1000;
dv().setUint32(hostApiPtr + 0, 60, true);
dv().setUint32(hostApiPtr + 4, 1, true);
for (let i = 0; i < 13; i++) {
  tbl.set(1 + i, tramp.exports["s" + i]);
  dv().setUint32(hostApiPtr + 8 + i * 4, 1 + i, true);
}

const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
  env: {
    __memory_base: memBase, __table_base: tblBase, __stack_pointer: sp,
    memory: mem, __indirect_function_table: tbl,
    host_sinf: Math.sin, host_cosf: Math.cos, host_quat_from_euler: () => {},
  },
});
inst.exports.__wasm_apply_data_relocs();
if (inst.exports.kalpa_module_init(hostApiPtr, 0x2500, 0x2600, 0x2700) !== 0) {
  throw new Error("init failed");
}
const stepFn = tbl.get(systems["step"]);

function makeChunk(chunkBase, entsBase, colsBase, rows) {
  const posData = colsBase + 64;
  const flagData = colsBase + 128;
  rows.forEach((r, idx) => {
    dv().setBigUint64(entsBase + idx * 8, BigInt(r.id), true);
    dv().setFloat32(posData + idx * 8 + 0, r.x, true);
    dv().setFloat32(posData + idx * 8 + 4, r.y, true);
    dv().setUint8(flagData + idx, r.ok ? 1 : 0);
  });
  // Col 0: Pos (stride 8)
  dv().setUint32(colsBase + 0, posData, true);
  dv().setUint32(colsBase + 12, 8, true);
  // Col 1: Flag (stride 1)
  dv().setUint32(colsBase + 20 + 0, flagData, true);
  dv().setUint32(colsBase + 20 + 12, 1, true);
  dv().setUint32(chunkBase + 0, sysCtxPtr, true);
  dv().setUint32(chunkBase + 4, entsBase, true);
  dv().setUint32(chunkBase + 8, colsBase, true);
  dv().setUint32(chunkBase + 12, 0x2100, true);
  dv().setUint32(chunkBase + 16, rows.length, true);
  dv().setUint32(chunkBase + 20, 1, true);
}

const readOut = () => ({
  single_x: dv().getFloat32(outPtr + 0, true),
  sum_x: dv().getFloat32(outPtr + 4, true),
  count_hits: dv().getInt32(outPtr + 8, true),
  flag_val: dv().getInt32(outPtr + 12, true),
  stopSeen,
});

// Case 0: 0 entities
activeChunks = [];
stepFn(sysCtxPtr);
console.log("C0:" + JSON.stringify(readOut()));

// Case 1: 1 entity (x=10, y=5, ok=true)
makeChunk(0x2280, 0x2800, 0x2900, [{ id: 1, x: 10.0, y: 5.0, ok: true }]);
activeChunks = [0x2280];
stepFn(sysCtxPtr);
console.log("C1:" + JSON.stringify(readOut()));

// Case 2: 2 entities in same chunk -> CHUNK_STOP & None!
makeChunk(0x2280, 0x2800, 0x2900, [{ id: 1, x: 10.0, y: 5.0, ok: true }, { id: 2, x: 20.0, y: 3.0, ok: false }]);
activeChunks = [0x2280];
stepFn(sysCtxPtr);
console.log("C2:" + JSON.stringify(readOut()));

// Case 3: 2 entities across 2 chunks (1 each) -> CHUNK_STOP on 2nd chunk & None!
makeChunk(0x2280, 0x2800, 0x2900, [{ id: 1, x: 10.0, y: 5.0, ok: true }]);
makeChunk(0x2300, 0x2A00, 0x2B00, [{ id: 2, x: 20.0, y: 3.0, ok: false }]);
activeChunks = [0x2280, 0x2300];
stepFn(sysCtxPtr);
console.log("C3:" + JSON.stringify(readOut()));
"#;
    let out = Command::new("node")
        .args(["-e", js, &wasm_b64])
        .output()
        .expect("run node wasm exec");
    assert!(
        out.status.success(),
        "node wasm exec failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(
            r#"C0:{"single_x":-99,"sum_x":0,"count_hits":0,"flag_val":2,"stopSeen":false}"#
        ),
        "C0 mismatch:\n{stdout}"
    );
    assert!(
        stdout.contains(
            r#"C1:{"single_x":20,"sum_x":10,"count_hits":1,"flag_val":1,"stopSeen":false}"#
        ),
        "C1 mismatch:\n{stdout}"
    );
    assert!(
        stdout.contains(
            r#"C2:{"single_x":-99,"sum_x":30,"count_hits":0,"flag_val":2,"stopSeen":true}"#
        ),
        "C2 mismatch:\n{stdout}"
    );
    assert!(
        stdout.contains(
            r#"C3:{"single_x":-99,"sum_x":30,"count_hits":0,"flag_val":2,"stopSeen":true}"#
        ),
        "C3 mismatch:\n{stdout}"
    );
}

// ============================================================================
// 4. Iteration 2 Regression Matrix (Fixes 1-5: `(x)` pat, Tuple Exhaustiveness,
//    `let None`, Narrowed `Option<&GlobalTransform>`, Unit / `(f32)` / Irrefutable)
// ============================================================================

#[test]
fn m2_iter2_fixes_1_to_5_all_pipelines_and_diagnostics() {
    let schema = standard_host_schema();

    // Fix 1, 2, 3, 4, 5 positive matrix across parse, sema, CLIF/JIT, V8 Wasm, transpile, fmt, lint
    let positive_src = r#"
module m2::iter2_fixes;
use kalpa::prelude;

enum Color { Red, Blue }
fsm Mode for entity { @default Idle, Active }
resource Out { fval: f32 = 0.0, ival: i32 = 0, fwd_len: f32 = 0.0 }

fn take_paren_ty(x: (f32)) -> (f32,) {
    (x,)
}

fn check_match_exhaustiveness(
    opt_b: (Option<bool>, bool),
    nested: ((bool, bool), bool),
    en_pair: (Color, bool),
    unit_pair: ((), bool),
) -> i32 {
    let a = match opt_b {
        (Some(true), true) => 1,
        (Some(false), true) => 2,
        (Some(true), false) => 3,
        (Some(false), false) => 4,
        (None, _) => 5,
    };
    let b = match nested {
        ((true, _), _) => 10,
        ((false, _), _) => 20,
    };
    let c = match en_pair {
        (Color::Red, true) => 100,
        (Color::Red, false) => 200,
        (Color::Blue, true) => 300,
        (Color::Blue, false) => 400,
    };
    let d = match unit_pair {
        ((), true) => 1,
        ((), false) => 2,
    };
    a + b + c + d
}

sys verify_fixes(out: &mut Out) {
    // Fix 1: Parenthesized 1-elem pattern `(x)` without comma vs 1-tuple `(x,)`
    let (paren_f) = 42.0;
    let (tup1_f,) = take_paren_ty(paren_f);
    let (wrapped_tup1) = (1.5,);
    let (unwrapped_tup1,) = wrapped_tup1;
    let opt_i: Option<i32> = Some(7);
    let matched_i = match opt_i {
        Some((x)) => x,
        None => 0,
    };

    // Fix 2: Tuple exhaustiveness on FSM + Option + nested + enum
    let fsm_pair: (Mode, bool) = (Mode::Active, true);
    let fsm_score = match fsm_pair {
        (Mode::Idle, _) => 1,
        (Mode::Active, true) => 2,
        (Mode::Active, false) => 3,
    };
    let m_score = check_match_exhaustiveness(
        (Some(false), false),
        ((true, false), true),
        (Color::Blue, false),
        ((), true),
    );

    // Fix 5: Unit `let () = ();` and irrefutable `let ... else`
    let () = ();
    let () = () else {
        return;
    };
    let (ia, ib) = (10, 20) else {
        return;
    };

    // Fix 4: Narrowed destructured `Option<&GlobalTransform>` method calls
    query(gtf: Option<&GlobalTransform>).for_each(|(gtf)| {
        if gtf.is_some() {
            let f = gtf.forward();
            let t = gtf.translation();
            out.fwd_len += f.x + t.y;
        }
    });

    // Fix 3: `let None = opt else { return; };`
    let should_be_none: Option<i32> = None;
    let None = should_be_none else {
        return;
    };

    out.fval = tup1_f + unwrapped_tup1;
    out.ival = matched_i + fsm_score + m_score + ia + ib;
}

schedule Update { verify_fixes }
"#;
    let (_, _, rust, _) = assert_clean_all_pipelines("m2_iter2_fixes", positive_src, &schema);
    assert!(
        rust.contains("#[allow(irrefutable_let_patterns)]"),
        "expected irrefutable let-else allow attr in transpiled Rust:\n{rust}"
    );
    assert!(
        rust.contains("let None: Option<i32> = should_be_none else"),
        "expected `let None` pattern in transpiled Rust:\n{rust}"
    );

    // Fix 2 negative: missing `(Some(false), false)` MUST fail with E0112
    assert_sema_error(
        r#"
module m2::iter2_neg_opt_bool_tuple;
fn bad(x: (Option<bool>, bool)) -> i32 {
    match x {
        (Some(true), true) => 1,
        (Some(false), true) => 2,
        (Some(true), false) => 3,
        (None, _) => 0,
    }
}
"#,
        "E0112",
        &schema,
    );

    // Fix 2 negative: incomplete nested tuple MUST fail with E0112
    assert_sema_error(
        r#"
module m2::iter2_neg_nested_tuple;
fn bad(x: ((bool, bool), bool)) -> i32 {
    match x {
        ((true, _), _) => 1,
        ((false, true), _) => 2,
    }
}
"#,
        "E0112",
        &schema,
    );

    // Fix 2 negative: incomplete enum tuple MUST fail with E0112
    assert_sema_error(
        r#"
module m2::iter2_neg_enum_tuple;
enum E { A, B }
fn bad(x: (E, bool)) -> i32 {
    match x {
        (E::A, _) => 1,
        (E::B, true) => 2,
    }
}
"#,
        "E0112",
        &schema,
    );

    // Fix 3 negative: `let None = opt;` without `else` MUST fail with E0102
    assert_sema_error(
        r#"
module m2::iter2_neg_let_none;
sys s {
    let o: Option<i32> = Some(1);
    let None = o;
}
schedule Update { s }
"#,
        "E0102",
        &schema,
    );

    // Fix 3 negative: `let Some = opt;` without `(pat)` MUST fail with E0102
    assert_sema_error(
        r#"
module m2::iter2_neg_let_some_bare;
sys s {
    let o: Option<i32> = Some(1);
    let Some = o;
}
schedule Update { s }
"#,
        "E0102",
        &schema,
    );
}

#[test]
fn m2_iter2_wasm_executes_paren_pattern_and_let_none() {
    let Ok(node_ok) = Command::new("node").arg("--version").output() else {
        return;
    };
    if !node_ok.status.success() {
        return;
    }
    let src = r#"
module m2::iter2_wasm_exec;
resource Out { a: f32 = 0.0, b: i32 = 0, c: i32 = 0 }

sys step(out: &mut Out) {
    let (a) = 42.0;
    out.a = a;

    let o: Option<i32> = Some(17);
    out.b = match o {
        Some((x)) => x,
        None => 0,
    };

    let n: Option<i32> = None;
    let None = n else {
        out.c = -1;
        return;
    };
    out.c = 99;
}

schedule Update { step }
"#;
    let mir = analyze(&parse(src), &standard_host_schema()).expect("sema");
    let wasm = compile_wasm(&mir).expect("compile_wasm");
    let wasm_b64 = base64_encode(&wasm.wasm_bytes);
    let js = r#"
const wasmBytes = Buffer.from(process.argv[1], "base64");
const mem = new WebAssembly.Memory({ initial: 16 });
const tbl = new WebAssembly.Table({ initial: 64, element: "anyfunc" });
const memBase = new WebAssembly.Global({ value: "i32", mutable: false }, 0x10000);
const tblBase = new WebAssembly.Global({ value: "i32", mutable: false }, 16);
const sp = new WebAssembly.Global({ value: "i32", mutable: true }, 0x8000);
const dv = () => new DataView(mem.buffer);
const readStr = (ptr, len) => Buffer.from(mem.buffer, ptr, len).toString("utf8");
let nextHandle = 1;
const systems = {};
const outPtr = 0x2000;
const slots = {
  s0: (_ctx, mdPtr) => {
    const view = dv();
    const sysPtr = view.getUint32(mdPtr + 32, true);
    const sysCount = view.getUint32(mdPtr + 36, true);
    for (let i = 0; i < sysCount; i++) {
      const base = sysPtr + i * 76;
      systems[readStr(view.getUint32(base, true), view.getUint32(base + 4, true))] = view.getUint32(base + 40, true);
    }
    return 0;
  },
  s1: (_ctx, _k, _np, _h, outP) => { dv().setUint32(outP, nextHandle++, true); return 0; },
  s2: () => 0, s3: () => 2, s4: () => outPtr, s5: () => 0, s6: () => 0, s7: () => 0,
  s8: () => 0, s9: () => {}, s10: () => 2, s11: () => 2, s12: () => {},
};
const leb = (n) => { const o = []; let v = n >>> 0; do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; o.push(b); } while (v); return o; };
const encStr = (s) => [...leb(s.length), ...Buffer.from(s, "utf8")];
const sec = (id, b) => [id, ...leb(b.length), ...b];
const slotDefs = [
  ["s0", [0x7f,0x7f],[0x7f]], ["s1", [0x7f,0x7f,0x7f,0x7e,0x7f],[0x7f]],
  ["s2", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s3", [0x7f,0x7f,0x7f],[0x7f]],
  ["s4", [0x7f,0x7f,0x7f],[0x7f]], ["s5", [0x7f,0x7f,0x7e,0x7f,0x7f],[0x7f]],
  ["s6", [0x7f,0x7f,0x7f],[0x7f]], ["s7", [0x7f,0x7f,0x7f],[0x7f]],
  ["s8", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s9", [0x7f,0x7f,0x7f,0x7f],[]],
  ["s10", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s11", [0x7f,0x7f,0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]],
  ["s12", [0x7f,0x7f,0x7f,0x7f],[]],
];
const te = [], ie = [], ee = [];
slotDefs.forEach(([n, p, r], i) => {
  te.push(0x60, p.length, ...p, r.length, ...r);
  ie.push(...encStr("js"), ...encStr(n), 0x00, i);
  ee.push(...encStr(n), 0x00, i);
});
const tramp = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  ...sec(1,[slotDefs.length,...te]), ...sec(2,[slotDefs.length,...ie]), ...sec(7,[slotDefs.length,...ee]),
])), { js: slots });
const hostApiPtr = 0x1000;
dv().setUint32(hostApiPtr, 60, true);
dv().setUint32(hostApiPtr + 4, 1, true);
for (let i = 0; i < 13; i++) { tbl.set(1 + i, tramp.exports["s" + i]); dv().setUint32(hostApiPtr + 8 + i * 4, 1 + i, true); }
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
  env: {
    __memory_base: memBase, __table_base: tblBase, __stack_pointer: sp,
    memory: mem, __indirect_function_table: tbl,
    host_sinf: Math.sin, host_cosf: Math.cos, host_quat_from_euler: () => {},
  },
});
inst.exports.__wasm_apply_data_relocs();
if (inst.exports.kalpa_module_init(hostApiPtr, 0x2500, 0x2600, 0x2700) !== 0) throw new Error("init failed");
tbl.get(systems["step"])(0x2400);
console.log(JSON.stringify({
  a: dv().getFloat32(outPtr, true),
  b: dv().getInt32(outPtr + 4, true),
  c: dv().getInt32(outPtr + 8, true),
}));
"#;
    let out = Command::new("node")
        .args(["-e", js, &wasm_b64])
        .output()
        .expect("run node wasm exec");
    assert!(
        out.status.success(),
        "node wasm exec failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(r#"{"a":42,"b":17,"c":99}"#),
        "unexpected wasm output:\n{stdout}"
    );
}

// ============================================================================
// 5. Iteration 3 Regression Matrix (Parenthesized Multi-Element Tuple Patterns
//    and Exhaustive Tuple/Unit Match Trailing Wildcard Elision)
// ============================================================================

#[test]
fn m2_iter3_paren_multi_tuple_patterns_and_exhaustive_wildcard_strip() {
    let schema = standard_host_schema();
    let src = r#"
module m2::iter3_fixes;
use kalpa::prelude;

enum TagKind { Alpha, Beta }
resource Out { sum: i32 = 0, msum: i32 = 0 }

fn eval_paren_tuple(x: (bool, bool)) -> i32 {
    match x {
        ((true, true)) => 1,
        ((true, false)) => 2,
        ((false, _)) => 3,
    }
}

sys verify_iter3(out: &mut Out) {
    // 1. Parenthesized multi-element tuple pattern & parenthesized tuple binding
    let ((p, q)) = (10, 20);
    let (pair) = (30, 40);
    let (r, s) = pair;
    let m1 = eval_paren_tuple((true, false));

    // 2. Exhaustive tuple & unit match statements/exprs with trailing `_ => {}`
    let mut r_stmt = 0;
    let pair_b = (false, true);
    match pair_b {
        (true, true) => { r_stmt = 1; }
        (true, false) => { r_stmt = 2; }
        (false, _) => { r_stmt = 3; }
        _ => {}
    }

    let opt_pair: (Option<bool>, bool) = (Some(false), false);
    let mut r_opt = 0;
    match opt_pair {
        (Some(true), _) => { r_opt = 1; }
        (Some(false), true) => { r_opt = 2; }
        (Some(false), false) => { r_opt = 3; }
        (None, _) => { r_opt = 4; }
        _ => {}
    }

    let enum_pair: (TagKind, bool) = (TagKind::Beta, false);
    let mut r_enum = 0;
    match enum_pair {
        (TagKind::Alpha, _) => { r_enum = 10; }
        (TagKind::Beta, true) => { r_enum = 20; }
        (TagKind::Beta, false) => { r_enum = 30; }
        _ => {}
    }

    let u = ();
    let mut r_unit = 0;
    match u {
        () => { r_unit = 5; }
        _ => {}
    }

    out.sum = p + q + r + s + m1;
    out.msum = r_stmt + r_opt + r_enum + r_unit;
}

schedule Update { verify_iter3 }
"#;
    let (_, _, rust, _) = assert_clean_all_pipelines("m2_iter3_fixes", src, &schema);
    assert!(
        !rust.contains("_ => {}"),
        "expected exhaustive tuple/unit trailing `_ => {{}}` stripped in transpiled Rust:\n{rust}"
    );

    // Negative regressions for `(x)` vs `(x,)` must remain rejected with E0102
    assert_sema_error(
        r#"
module m2::iter3_neg_paren_vs_1tup;
fn bad() {
    let (a) = (10,);
    let _: i32 = a;
}
"#,
        "E0102",
        &schema,
    );
    assert_sema_error(
        r#"
module m2::iter3_neg_2pat_scalar;
fn bad() {
    let (a, b) = (10);
    let _ = (a, b);
}
"#,
        "E0102",
        &schema,
    );
    assert_sema_error(
        r#"
module m2::iter3_neg_match_1tup;
fn bad() -> i32 {
    match (10,) {
        (x) => x,
    }
}
"#,
        "E0102",
        &schema,
    );
}

#[test]
fn m2_iter3_wasm_executes_paren_multi_tuple_and_match() {
    let Ok(node_ok) = Command::new("node").arg("--version").output() else {
        return;
    };
    if !node_ok.status.success() {
        return;
    }
    let src = r#"
module m2::iter3_wasm_exec;
resource Out { a: i32 = 0, b: i32 = 0, c: i32 = 0 }

fn eval_pt(x: (bool, bool)) -> i32 {
    match x {
        ((true, true)) => 1,
        ((true, false)) => 2,
        ((false, _)) => 3,
    }
}

sys step(out: &mut Out) {
    let ((p, q)) = (10, 20);
    let (pair) = (3, 4);
    let (r, s) = pair;
    out.a = p + q + r + s;
    out.b = eval_pt((true, true)) * 100 + eval_pt((true, false)) * 10 + eval_pt((false, true));

    let mut res = 0;
    match (false, false) {
        (true, true) => { res = 1; }
        (true, false) => { res = 2; }
        (false, _) => { res = 3; }
        _ => {}
    }
    out.c = res;
}

schedule Update { step }
"#;
    let mir = analyze(&parse(src), &standard_host_schema()).expect("sema");
    let wasm = compile_wasm(&mir).expect("compile_wasm");
    let wasm_b64 = base64_encode(&wasm.wasm_bytes);
    let js = r#"
const wasmBytes = Buffer.from(process.argv[1], "base64");
const mem = new WebAssembly.Memory({ initial: 16 });
const tbl = new WebAssembly.Table({ initial: 64, element: "anyfunc" });
const memBase = new WebAssembly.Global({ value: "i32", mutable: false }, 0x10000);
const tblBase = new WebAssembly.Global({ value: "i32", mutable: false }, 16);
const sp = new WebAssembly.Global({ value: "i32", mutable: true }, 0x8000);
const dv = () => new DataView(mem.buffer);
const readStr = (ptr, len) => Buffer.from(mem.buffer, ptr, len).toString("utf8");
let nextHandle = 1;
const systems = {};
const outPtr = 0x2000;
const slots = {
  s0: (_ctx, mdPtr) => {
    const view = dv();
    const sysPtr = view.getUint32(mdPtr + 32, true);
    const sysCount = view.getUint32(mdPtr + 36, true);
    for (let i = 0; i < sysCount; i++) {
      const base = sysPtr + i * 76;
      systems[readStr(view.getUint32(base, true), view.getUint32(base + 4, true))] = view.getUint32(base + 40, true);
    }
    return 0;
  },
  s1: (_ctx, _k, _np, _h, outP) => { dv().setUint32(outP, nextHandle++, true); return 0; },
  s2: () => 0, s3: () => 2, s4: () => outPtr, s5: () => 0, s6: () => 0, s7: () => 0,
  s8: () => 0, s9: () => {}, s10: () => 2, s11: () => 2, s12: () => {},
};
const leb = (n) => { const o = []; let v = n >>> 0; do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; o.push(b); } while (v); return o; };
const encStr = (s) => [...leb(s.length), ...Buffer.from(s, "utf8")];
const sec = (id, b) => [id, ...leb(b.length), ...b];
const slotDefs = [
  ["s0", [0x7f,0x7f],[0x7f]], ["s1", [0x7f,0x7f,0x7f,0x7e,0x7f],[0x7f]],
  ["s2", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s3", [0x7f,0x7f,0x7f],[0x7f]],
  ["s4", [0x7f,0x7f,0x7f],[0x7f]], ["s5", [0x7f,0x7f,0x7e,0x7f,0x7f],[0x7f]],
  ["s6", [0x7f,0x7f,0x7f],[0x7f]], ["s7", [0x7f,0x7f,0x7f],[0x7f]],
  ["s8", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s9", [0x7f,0x7f,0x7f,0x7f],[]],
  ["s10", [0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]], ["s11", [0x7f,0x7f,0x7f,0x7f,0x7f,0x7f,0x7f],[0x7f]],
  ["s12", [0x7f,0x7f,0x7f,0x7f],[]],
];
const te = [], ie = [], ee = [];
slotDefs.forEach(([n, p, r], i) => {
  te.push(0x60, p.length, ...p, r.length, ...r);
  ie.push(...encStr("js"), ...encStr(n), 0x00, i);
  ee.push(...encStr(n), 0x00, i);
});
const tramp = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  ...sec(1,[slotDefs.length,...te]), ...sec(2,[slotDefs.length,...ie]), ...sec(7,[slotDefs.length,...ee]),
])), { js: slots });
const hostApiPtr = 0x1000;
dv().setUint32(hostApiPtr, 60, true);
dv().setUint32(hostApiPtr + 4, 1, true);
for (let i = 0; i < 13; i++) { tbl.set(1 + i, tramp.exports["s" + i]); dv().setUint32(hostApiPtr + 8 + i * 4, 1 + i, true); }
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
  env: {
    __memory_base: memBase, __table_base: tblBase, __stack_pointer: sp,
    memory: mem, __indirect_function_table: tbl,
    host_sinf: Math.sin, host_cosf: Math.cos, host_quat_from_euler: () => {},
  },
});
inst.exports.__wasm_apply_data_relocs();
if (inst.exports.kalpa_module_init(hostApiPtr, 0x2500, 0x2600, 0x2700) !== 0) throw new Error("init failed");
tbl.get(systems["step"])(0x2400);
console.log(JSON.stringify({
  a: dv().getInt32(outPtr, true),
  b: dv().getInt32(outPtr + 4, true),
  c: dv().getInt32(outPtr + 8, true),
}));
"#;
    let out = Command::new("node")
        .args(["-e", js, &wasm_b64])
        .output()
        .expect("run node wasm exec");
    assert!(
        out.status.success(),
        "node wasm exec failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(r#"{"a":37,"b":123,"c":3}"#),
        "unexpected wasm output:\n{stdout}"
    );
}

#[test]
fn m2_iter4_exhaustive_match_prefix_truncation_and_diverging_overwrite_hygiene() {
    let schema = standard_host_schema();
    let src = r#"
module m2::iter4_match_hygiene;
resource Out { r: i32 = 0, expr_r: i32 = 0, stmt_r: i32 = 0, acc: i32 = 0 }

sys check(out: &mut Out) {
    let x = (true, false);

    let r_expr: i32 = match x {
        (true, true) => 1,
        (true, false) => 2,
        (false, _) => 3,
        _ => 0,
    };
    out.expr_r = r_expr;

    let mut r_stmt = 0;
    match x {
        (true, true) => { r_stmt = 1; }
        (true, false) => { r_stmt = 2; }
        (false, _) => { r_stmt = 3; }
        _ => { r_stmt = 99; }
    }
    out.stmt_r = r_stmt;

    let mut acc = 0;
    let _u: () = match x {
        (true, true) => { acc = 1; },
        (true, false) => { acc = 2; },
        (false, _) => { acc = 3; },
        _ => {},
    };
    out.acc = acc;

    let mut r = 0;
    match x {
        (true, true) => { r = 1; }
        (true, false) => { r = 2; }
        (false, _) => { return; }
        _ => {}
    }
    out.r = r;
}

schedule Update { check }
"#;
    let (_mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m2_iter4_fixes", src, &schema);
    assert!(
        !rust.contains("_ => 0"),
        "expected unreachable `_ => 0` arm stripped from MatchExpr:\n{rust}"
    );
    assert!(
        !rust.contains("99_i32"),
        "expected unreachable `_ => {{ r_stmt = 99; }}` arm stripped from Match:\n{rust}"
    );
    assert!(
        !rust.contains("_ => { }"),
        "expected unreachable `_ => {{}}` arm stripped:\n{rust}"
    );
    assert!(
        rust.matches("#[allow(unused_assignments)]").count() >= 3,
        "expected #[allow(unused_assignments)] on r_stmt, acc, and r:\n{rust}"
    );
}

#[test]
fn m2_iter5_middle_unreachable_match_and_write_flow_let_else_shadow() {
    let schema = standard_host_schema();
    let src = r#"
module m2::iter5_fixes;
resource Out { a: i32 = 0, b: i32 = 0, c: i32 = 0, d: i32 = 0, e: i32 = 0 }

sys check(out: &mut Out) {
    let x = (true, false);
    let opt_b: Option<bool> = Some(false);
    let opt_i: Option<i32> = Some(42);

    out.a = match x {
        (true, _) => 1,
        (true, false) => 222,
        (false, _) => 3,
    };

    out.b = match opt_b {
        Some(true) => 1,
        Some(_) => 2,
        Some(false) => 333,
        None => 0,
    };

    let mut r_stmt = 0;
    match x {
        (true, _) => { r_stmt = 10; }
        (true, false) => { r_stmt = 444; }
        (false, _) => { r_stmt = 30; }
    }
    out.c = r_stmt;

    let mut r_le = 0;
    let Some(v) = opt_i else {
        r_le = 99;
        out.d = r_le;
        return;
    };
    r_le = v;
    out.d = r_le;

    let mut r_sh = 0;
    if opt_b.is_some() {
        let r_sh = 1;
        out.e = r_sh;
    } else {
        r_sh = 2;
    }
    r_sh = 3;
    out.e = r_sh;
}

schedule Update { check }
"#;
    let (_mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m2_iter5_fixes", src, &schema);
    assert!(
        !rust.contains("222_i32") && !rust.contains("333_i32") && !rust.contains("444_i32"),
        "expected unreachable middle match arms stripped:\n{rust}"
    );
    assert!(
        rust.matches("#[allow(unused_assignments)]").count() >= 4,
        "expected #[allow(unused_assignments)] on r_stmt, r_le, r_sh, and overwritten else r_sh = 2:\n{rust}"
    );
}

#[test]
fn m2_iter6_write_only_mut_shadow_let_pat_flow_and_cursor_shadow() {
    let schema = standard_host_schema();
    let src = r#"
module m2::iter6_fixes;

struct PosVal { x: f32 = 0.0, y: f32 = 0.0 }
component OuterComp { x: f32 = 1.0 }
resource Out { r: i32 = 0, a: i32 = 0, b: i32 = 0, c: i32 = 0, fx: f32 = 0.0 }

sys check_b6_b7(out: &mut Out) {
    let mut r1: i32 = 0;
    r1 = 1;
    let r1: i32 = 2;
    out.r = r1;

    let mut r2: i32 = 0;
    if out.a > 0 {
        r2 = 1;
    } else {
        r2 = 2;
    }
    let r2: i32 = 3;
    out.a = r2;
}

sys check_b5_b3(out: &mut Out) {
    let mut r5: i32 = 0;
    let (a5, b5) = if out.r > 0 {
        (1, 2)
    } else {
        r5 = 2;
        (3, 4)
    };
    r5 = 3;
    out.b = r5 + a5 + b5;

    let opt: Option<i32> = Some(7);
    let mut r3: i32 = 0;
    let Some(r3) = opt else {
        r3 = 99;
        out.a = r3;
        return;
    };
    out.c = r3;
}

sys check_cursor_shadow(out: &mut Out) {
    let c: PosVal = PosVal { x: 9.0, y: 8.0 };
    out.fx += c.x;

    query(p: &OuterComp).for_each(|c| {
        out.fx += c.p.x;
        if true {
            let c: PosVal = PosVal { x: 1.0, y: 2.0 };
            out.fx += c.x;
        }
        let c: PosVal = PosVal { x: 3.0, y: 4.0 };
        out.fx += c.y;
    });
}

schedule Update { check_b6_b7, check_b5_b3, check_cursor_shadow }
"#;
    let (_mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m2_iter6_fixes", src, &schema);
    assert!(
        !rust.contains("let mut _r1") && !rust.contains("let mut _r2"),
        "write-only mut shadowed locals must not be `_`-prefixed:\n{rust}"
    );
    assert!(
        rust.contains("#[allow(unused_variables)]")
            && rust.matches("#[allow(unused_assignments)]").count() >= 3,
        "expected unused_variables and unused_assignments suppresses:\n{rust}"
    );
}

#[test]
fn m2_iter7_compound_shadow_writeflow_and_let_else_always_diverges() {
    let schema = standard_host_schema();
    let src = r#"
module m2::iter7_fixes;

struct PosVal { x: f32 = 0.0, y: f32 = 0.0 }
resource Out { r: i32 = 0, a: i32 = 0, b: i32 = 0, c: i32 = 0, d: i32 = 0 }

sys check_e3(out: &mut Out) {
    let mut r: i32 = 0;
    r += 1;
    let r: i32 = 2;
    out.r = r;

    let mut s: PosVal = PosVal { x: 0.0, y: 1.0 };
    s.x += 1.0;
    let s: i32 = 3;
    out.a = s;
}

sys check_e4_e6(out: &mut Out) {
    let opt: Option<i32> = Some(10);

    let mut r4: i32 = 0;
    if out.a > 0 {
        r4 = 1;
        out.r = r4;
    } else {
        let r4: i32 = 2;
        out.a = r4;
    }

    let mut r6: i32 = 0;
    if out.a > 0 {
        r6 = 1;
        out.r = r6;
        return;
    }
    let Some(r6) = opt else { return; };
    out.b = r6;
}

sys check_e8_p1_p2(out: &mut Out) {
    let opt: Option<i32> = Some(7);

    let mut r8: i32 = 0;
    out.a = r8;
    r8 = 1;
    let r8: i32 = 2;
    out.b = r8;

    let mut rp1: i32 = 0;
    if out.a > 0 {
        out.b = rp1;
    }
    rp1 = 1;
    let Some(rp1) = opt else { return; };
    out.c = rp1;

    let mut rp2: i32 = 0;
    let Some(rp2) = opt else {
        if out.a > 0 {
            rp2 = 1;
            out.a = rp2;
        }
        return;
    };
    out.d = rp2;
}

schedule Update { check_e3, check_e4_e6, check_e8_p1_p2 }
"#;
    let (_mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m2_iter7_fixes", src, &schema);
    assert!(
        !rust.contains("let mut _r:") && !rust.contains("let mut _s:"),
        "compound-assigned shadowed locals must not be `_`-prefixed:\n{rust}"
    );
    assert!(
        rust.matches("#[allow(unused_variables)]").count() >= 2
            && rust.matches("#[allow(unused_assignments)]").count() >= 5,
        "expected unused_variables and unused_assignments suppresses across E3/E4/E6/E8/P1/P2:\n{rust}"
    );
}

fn base64_encode(bytes: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(ALPHA[((n >> 18) & 63) as usize] as char);
        out.push(ALPHA[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHA[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHA[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[test]
fn m2_tier5_let_some_else_on_opt_col_query_and_fsm_all_pipelines() {
    let schema = standard_host_schema();
    let src = r#"
module m2::tier5_opt_let_else;
use kalpa::prelude;

component C { x: u32 = 1 }
component OptMut { acc: u32 = 0 }
resource Out { observed: u32 = 0 }

fsm OptFsm for entity query(om: Option<&mut OptMut>, ro: Option<&C>) {
    @default Idle {
        tick |(om, ro)| {
            let Some(m) = om else {
                return;
            };
            m.acc += 5_u32;
            let Some(_) = ro else {
                return;
            };
            m.acc += 1_u32;
        }
        on_exit |(om, _)| {
            let Some(m) = om else {
                return;
            };
            m.acc += 10_u32;
        }
    },
    Active {
        on_enter |(om, _)| {
            let Some(m) = om else {
                return;
            };
            m.acc += 100_u32;
        }
    },
    transition Idle -> Active when |(om, _)| {
        if let Some(m) = om {
            m.acc >= 6_u32
        } else {
            false
        }
    } do |(om, _)| {
        let Some(m) = om else {
            return;
        };
        m.acc += 20_u32;
    };
}

sys init {
    spawn { C { x: 10_u32 } };
    spawn { OptFsm::Idle, OptMut { acc: 0_u32 }, C { x: 20_u32 } };
}

sys step(out: &mut Out) {
    query(c: Option<&mut C>).with<C>().update(|(opt_c,)| {
        let Some(c) = opt_c else {
            return;
        };
        c.x += 5_u32;
    });
    query(c: Option<&mut C>).with<C>().update(|row| {
        let Some(c) = row.c else {
            return;
        };
        c.x += 1_u32;
    });
    if let Some(c) = single(c: &C).filter(|(c,)| c.x > 20_u32) {
        out.observed = c.x;
    }
}

schedule Startup { init }
schedule Update { OptFsm, step }
"#;
    let (_mir, _clif, rust, _wasm) =
        assert_clean_all_pipelines("m2_tier5_opt_let_else", src, &schema);
    assert!(
        rust.contains("if let Some(ref mut "),
        "expected hoisted Some(ref mut ...) in transpiled Rust:\n{rust}"
    );

    // Negative test: mutating `let Some(c) = ro_opt else { return; };` when `ro_opt: Option<&C>` MUST emit E0302.
    let bad_src = r#"
module m2::tier5_opt_let_else_ro_err;
component C { x: u32 = 1 }
sys bad {
    query(c: Option<&C>).with<C>().for_each(|(ro_c,)| {
        let Some(c) = ro_c else { return; };
        c.x += 1_u32;
    });
}
schedule Update { bad }
"#;
    let parsed_bad = parse(bad_src);
    assert!(parsed_bad.diagnostics.is_empty());
    let diags =
        analyze(&parsed_bad, &schema).expect_err("mutating Option<&C> must fail with E0302");
    assert!(
        diags.iter().any(|d| d.code == "E0302"),
        "expected E0302, got: {diags:?}"
    );
}

#[test]
fn m2_tier5_gap4_fn_sys_update_obs_for_break_and_spawn_control_flow_all_pipelines() {
    let schema = standard_host_schema();
    // Covers GAP-4 reproducers across fn, sys, query().update(), on, sys for+break,
    // plus dead query compaction after diverging expression and Pass-4 SpawnBatch guard
    // when a `for` loop spawns with conditional `return;`.
    let src = r#"
module m2::tier5_gap4_all;
use kalpa::prelude;

component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
event Ping { v: u32 = 1 }

fn helper_div(flag: bool) -> u32 {
    let x: u32 = 1_u32 + {
        if flag { return 10_u32; 2_u32 } else { return 20_u32; 3_u32 }
    };
    x
}

fn helper_ret_div(flag: bool) -> u32 {
    return 1_u32 + {
        if flag { return 30_u32; 2_u32 } else { return 40_u32; 3_u32 }
    };
}

sys s_ret {
    let _h1: u32 = helper_div(true);
    let _h2: u32 = helper_ret_div(false);
    let _a: u32 = 1_u32 + { return; 2_u32 };
    let _dead: usize = query(cfg: &Cfg).count();
}

sys s_update_for {
    query(cfg: &mut Cfg).update(|(cfg,)| {
        let _b: u32 = 1_u32 + { cfg.log += 1_u32; return; 2_u32 };
    });
    for _i in 0_u32..3_u32 {
        let _x: u32 = 1_u32 + { break; 2_u32 };
    }
}

on Ping(ev) {
    let _x: u32 = ev.v + { return; 1_u32 };
}

schedule Update { s_ret, s_update_for }
"#;
    let (mir, _clif, rust, _wasm) = assert_clean_all_pipelines("m2_tier5_gap4_all", src, &schema);

    // Dead query after diverging `let _a` in `s_ret` must be compacted out of `queries`.
    let s_ret = mir.systems.iter().find(|s| s.name == "s_ret").unwrap();
    assert!(
        s_ret.queries.is_empty(),
        "expected dead query after diverging expression to be compacted, got: {:#?}",
        s_ret.queries
    );

    assert!(
        !rust.contains("1_u32 +") && !rust.contains("ev.v +"),
        "diverging expressions in fn/sys/update/on/for must be flattened:\n{rust}"
    );

    // `for j in 0..2 { spawn { ... if j == 9 { return; } ... } }` must NOT coalesce into SpawnBatch
    // (emits intentional W0103 advisory warning).
    let for_spawn_src = r#"
module m2::tier5_for_spawn_ret;
component Cfg { flag: bool = true, mode: u32 = 0, log: u32 = 0 }
sys s {
    for j in 0_u32..2_u32 {
        spawn { Cfg { flag: true, mode: j, log: if j == 9_u32 { return; 0_u32 } else { 5_u32 } } };
    }
}
schedule Update { s }
"#;
    let parsed_fs = parse(for_spawn_src);
    assert!(parsed_fs.diagnostics.is_empty());
    let (mir_fs, warns_fs) = analyze_with_warnings(&parsed_fs, &schema).expect("analyzes cleanly");
    assert!(
        warns_fs.iter().all(|w| w.code == "W0103"),
        "unexpected warnings: {warns_fs:#?}"
    );
    let syms = HostSymTable::standard();
    let (_compiled, clif) =
        compile_jit_with_clif(&mir_fs, syms.as_slice()).expect("JIT compiles for+spawn");
    assert_clif_clean(&clif);
    let wasm_fs = compile_wasm(&mir_fs).expect("Wasm compiles for+spawn");
    validate_wasm_v8("m2_tier5_for_spawn_ret", &wasm_fs.wasm_bytes);
    let rust_fs = transpile_rust(&mir_fs).expect("transpile for+spawn");
    let sys_fs = mir_fs.systems.iter().find(|s| s.name == "s").unwrap();
    assert!(
        !sys_fs
            .body
            .iter()
            .any(|st| matches!(st, kratu::mir::MirStmt::SpawnBatch { .. })),
        "for+spawn with conditional return must not coalesce into SpawnBatch: {:#?}",
        sys_fs.body
    );
    assert!(
        !rust_fs.contains("spawn_batch"),
        "for+spawn with conditional return must not emit spawn_batch closure:\n{rust_fs}"
    );
}
