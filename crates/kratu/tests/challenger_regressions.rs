#![forbid(unsafe_code)]
//! Regression tests covering all 12 compiler bugs identified in the Kratu audit (#1–#12):
//! 1. `.related_from<Rel>(e)` lowering `target_expr` after `(`.
//! 2. Sequential `chunk_cb` shared fuel (no per-row reset + recharge back to caller `*fuel_ptr`).
//! 3. Wasm backend fixes (a–f): `TaggedEnumLit`, `OpaqueResource`, `related_from`/`children_of`,
//!    `VariantStruct` aggregate bindings, `TaggedEnum` / `Option<TaggedEnum>` `==`/`!=`, and `@fuel(N)`.
//! 4. `spawn` / `insert` of tagged `fsm` variant preserving explicit `FieldInitList`.
//! 5. `extern fn` `&mut T` params across MIR passes, JIT, and Rust transpiler.
//! 6. Exact JIT fuel count (top-of-body check), `MirObserver::fuel_limit`, and helper `&mut u32` fuel.
//! 7. `static_loop_multiplier: Option<u128>` (`None` inside dynamic `for` loops and helper `fn`s).
//! 8. `TaggedEnumLit::default_bytes` across `const_eval`, `StructLitExpr`, `impl Default`, and FSMs.
//! 9. `const` of `TaggedEnum` type transpiling cleanly (not `()`).
//! 10. `sync_vec_array` 6 missing `[f32; N]` fields + 5 sync structs excluded from `InlineStr` recursion.
//! 11. `VariantStruct` wildcard field pattern `field: _` not shadowing outer local `field`.
//! 12. `extern set` propagating `HostItemKind::Set` and emitting host `SystemSet` path.

mod common;

use common::{assert_clif_clean, clif_fn_section};
use kratu::jit::compile_jit_with_clif;
use kratu::mir::{
    ExternParamMode, HostFnSig, HostItemKind, HostTypeSchema, MirExpr, MirModule, MirPattern,
    MirSink, MirStmt, MirType, standard_host_schema,
};
use kratu::{HostSchema, analyze, compile_wasm, parse, transpile_rust};

fn analyze_src(src: &str, schema: &HostSchema) -> MirModule {
    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    analyze(&parsed, schema).unwrap_or_else(|e| panic!("analyze errors: {e:#?}"))
}

fn validate_wasm_with_node(label: &str, wasm: &[u8]) {
    let Ok(status) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !status.status.success() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "kalpa_reg_validate_{}_{}.wasm",
        std::process::id(),
        label.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    std::fs::write(&tmp, wasm).expect("write temp wasm");
    let out = std::process::Command::new("node")
        .args([
            "-e",
            "new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));",
        ])
        .arg(&tmp)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "V8 WebAssembly.Module validation failed for `{label}`:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Instantiates a compiled Wasm module in Node, runs all registered systems (and optionally
/// invokes the first registered observer), and returns all Slot 12 log messages.
fn exec_wasm_logs_in_node(label: &str, wasm: &[u8], invoke_obs: bool) -> Vec<String> {
    let tmp = std::env::temp_dir().join(format!(
        "kalpa_reg_exec_{}_{}.wasm",
        std::process::id(),
        label.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    std::fs::write(&tmp, wasm).expect("write temp wasm");
    let invoke_obs_js = if invoke_obs { "true" } else { "false" };
    let js = format!(
        r#"
const fs = require("fs");
const wasmBytes = fs.readFileSync(process.argv[1]);
const mem = new WebAssembly.Memory({{ initial: 16 }});
const tbl = new WebAssembly.Table({{ initial: 64, element: "anyfunc" }});
const memBase = new WebAssembly.Global({{ value: "i32", mutable: false }}, 0x10000);
const tblBase = new WebAssembly.Global({{ value: "i32", mutable: false }}, 16);
const sp = new WebAssembly.Global({{ value: "i32", mutable: true }}, 0x8000);
const dv = () => new DataView(mem.buffer);
const readStr = (ptr, len) => Buffer.from(mem.buffer, ptr, len).toString("utf8");

const sysFns = [];
const obsFns = [];
const logs = [];
const sysCtxPtr = 0x2400;
const resPtr = 0x2500;
const cmdBufPtr = 0x2100;
dv().setUint32(cmdBufPtr + 0, 0x3000, true);
dv().setUint32(cmdBufPtr + 4, 0, true);
dv().setUint32(cmdBufPtr + 8, 4096, true);
let nextHandle = 1;

const hostSlots = {{
  s0: (_ctx, mdPtr) => {{
    const v = dv();
    const sPtr = v.getUint32(mdPtr + 32, true);
    const sCnt = v.getUint32(mdPtr + 36, true);
    for (let i = 0; i < sCnt; i++) {{
      const entry = v.getUint32(sPtr + i * 76 + 40, true);
      if (entry) sysFns.push(entry);
    }}
    const oCnt = v.getUint32(mdPtr + 40, true);
    const oPtr = v.getUint32(mdPtr + 44, true);
    for (let i = 0; i < oCnt; i++) {{
      const entry = v.getUint32(oPtr + i * 48 + 24, true);
      if (entry) obsFns.push(entry);
    }}
    return 0;
  }},
  s1: (_ctx, _kind, _namePtr, _hash, outPtr) => {{
    dv().setUint32(outPtr, nextHandle++, true);
    return 0;
  }},
  s2: () => 0,
  s3: () => 2,
  s4: () => resPtr,
  s5: () => 0,
  s6: () => 0,
  s7: () => 0,
  s8: () => 0,
  s9: () => {{}},
  s10: () => 2,
  s11: () => 2,
  s12: (_hostCtx, _lvl, _tgtPtr, msgPtr) => {{
    const v = dv();
    logs.push(readStr(v.getUint32(msgPtr + 0, true), v.getUint32(msgPtr + 4, true)));
  }},
}};
const leb = (n) => {{
  const out = [];
  let v = n >>> 0;
  do {{
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  }} while (v !== 0);
  return out;
}};
const encStr = (s) => [...leb(s.length), ...Buffer.from(s, "utf8")];
const sec = (id, body) => [id, ...leb(body.length), ...body];
const slotDefs = [
  ["s0", [0x7f, 0x7f], [0x7f]],
  ["s1", [0x7f, 0x7f, 0x7f, 0x7e, 0x7f], [0x7f]],
  ["s2", [0x7f, 0x7f, 0x7f, 0x7f, 0x7f], [0x7f]],
  ["s3", [0x7f, 0x7f, 0x7f], [0x7f]],
  ["s4", [0x7f, 0x7f, 0x7f], [0x7f]],
  ["s5", [0x7f, 0x7f, 0x7e, 0x7f, 0x7f], [0x7f]],
  ["s6", [0x7f, 0x7f, 0x7f], [0x7f]],
  ["s7", [0x7f, 0x7f, 0x7f], [0x7f]],
  ["s8", [0x7f, 0x7f, 0x7f, 0x7f, 0x7f], [0x7f]],
  ["s9", [0x7f, 0x7f, 0x7f, 0x7f], []],
  ["s10", [0x7f, 0x7f, 0x7f, 0x7f, 0x7f], [0x7f]],
  ["s11", [0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f], [0x7f]],
  ["s12", [0x7f, 0x7f, 0x7f, 0x7f], []],
];
const typeEntries = [];
const impEntries = [];
const expEntries = [];
slotDefs.forEach(([name, params, res], i) => {{
  typeEntries.push(0x60, params.length, ...params, res.length, ...res);
  impEntries.push(...encStr("js"), ...encStr(name), 0x00, i);
  expEntries.push(...encStr(name), 0x00, i);
}});
const trampWasm = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...sec(1, [slotDefs.length, ...typeEntries]),
  ...sec(2, [slotDefs.length, ...impEntries]),
  ...sec(7, [slotDefs.length, ...expEntries]),
]);
const trampInst = new WebAssembly.Instance(new WebAssembly.Module(trampWasm), {{ js: hostSlots }});
const apiPtr = 0x1000;
dv().setUint32(apiPtr + 0, 1, true);
dv().setUint32(apiPtr + 4, 13, true);
for (let i = 0; i < 13; i++) {{
  tbl.set(i + 1, trampInst.exports[slotDefs[i][0]]);
  dv().setUint32(apiPtr + 8 + i * 4, i + 1, true);
}}
const imports = {{
  env: {{
    memory: mem,
    __indirect_function_table: tbl,
    __memory_base: memBase,
    __table_base: tblBase,
    __stack_pointer: sp,
    host_sinf: Math.sin,
    host_cosf: Math.cos,
    host_quat_from_euler: (_x, _y, _z, outPtr) => {{
      dv().setFloat32(outPtr + 0, 0, true);
      dv().setFloat32(outPtr + 4, 0, true);
      dv().setFloat32(outPtr + 8, 0, true);
      dv().setFloat32(outPtr + 12, 1, true);
    }},
  }},
}};
const mod = new WebAssembly.Module(wasmBytes);
const inst = new WebAssembly.Instance(mod, imports);
inst.exports.__wasm_apply_data_relocs();
const rc = inst.exports.kalpa_module_init(apiPtr, 0x2000);
if (rc !== 0) throw new Error("kalpa_module_init returned " + rc);
for (const idx of sysFns) {{
  tbl.get(idx)(sysCtxPtr);
}}
if ({invoke_obs_js}) {{
  for (const idx of obsFns) {{
    tbl.get(idx)(sysCtxPtr, 0n, 0, 0);
  }}
}}
console.log(JSON.stringify(logs));
"#
    );
    let out = std::process::Command::new("node")
        .args(["-e", &js])
        .arg(&tmp)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "Node execution failed for `{label}`:\nstderr={}\nstdout={}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout),
    );
    let s = String::from_utf8_lossy(&out.stdout);
    let trimmed = s.trim();
    // Minimal JSON string-array parse without extra deps.
    assert!(trimmed.starts_with('[') && trimmed.ends_with(']'));
    let inner = &trimmed[1..trimmed.len() - 1];
    if inner.is_empty() {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    let mut esc = false;
    for ch in inner.chars() {
        if !in_str {
            if ch == '"' {
                in_str = true;
                cur.clear();
            }
        } else if esc {
            cur.push(ch);
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            in_str = false;
            result.push(cur.clone());
        } else {
            cur.push(ch);
        }
    }
    result
}

// ============================================================================
// #1 [P0] `.related_from<Rel>(e)` lowering
// ============================================================================

#[test]
fn bug01_related_from_lowers_entity_expr_after_lparen() {
    let src = r#"
module test::bug01;
component Hp { v: f32 = 10.0, }
relation TargetOf;

sys check_rel {
    let mut boss_opt: Option<Entity> = None;
    query(boss: Entity).with<Hp>().for_each(|c| {
        boss_opt = Some(c.boss);
    });
    if let Some(boss_e) = boss_opt {
        query(h: &Hp).related_from<TargetOf>(boss_e).for_each(|r| {
            info!("hp={}", r.h.v);
        });
    }
}
schedule Update { check_rel }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    let rel_q = mir.systems[0]
        .queries
        .iter()
        .find(|q| q.relation_target.is_some())
        .expect("relation_target query");
    let rt = rel_q.relation_target.as_ref().expect("rt");
    assert_eq!(rt.rel_name, "TargetOf");
    assert!(
        matches!(&rt.target_expr, MirExpr::Local { name, ty } if name == "boss_e" && *ty == MirType::Entity),
        "expected Local(boss_e: Entity), got {:?}",
        rt.target_expr
    );

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);

    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug01_related_from", &wasm.wasm_bytes);

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains(".get(boss_e)"),
        "expected `.get(boss_e)` in transpiled Rust, got:\n{rust}"
    );
    assert!(
        !rust.contains(".get(())"),
        "must not emit `.get(())`:\n{rust}"
    );
}

// ============================================================================
// #2 [P0] Sequential chunk_cb shared fuel (no recharge)
// ============================================================================

#[test]
fn bug02_sequential_chunk_cb_shares_caller_fuel_without_recharge() {
    let src = r#"
module test::bug02;
component Marker { v: i32 = 1, }
resource Cfg { n: i32 = 100, }

@fuel(12)
sys seq_query_in_loop(cfg: &Cfg) {
    let mut hits: i32 = 0;
    for _i in 0..cfg.n {
        query(m: &Marker).for_each(|c| {
            hits += c.m.v;
        });
    }
    info!("hits={}", hits);
}

@fuel(12)
sys par_query_row_fuel(cfg: &Cfg) {
    query(m: &mut Marker).update(|c| {
        let mut s: i32 = 0;
        for _i in 0..cfg.n {
            s += 1;
        }
        c.m.v = s;
    });
}

schedule Update { seq_query_in_loop, par_query_row_fuel }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    assert!(
        !mir.systems[0].queries[0].parallel,
        "seq query must be sequential"
    );
    assert!(
        mir.systems[1].queries[0].parallel,
        "par query must be auto-@par"
    );

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);

    // Sequential chunk_cb_0: loads *fuel_ptr at entry and does NOT reload iconst.i32 12 inside the row body.
    let cb0 = clif_fn_section(&clif, "chunk_cb_0");
    assert!(
        cb0.contains("store.i32"),
        "sequential chunk_cb_0 must flush caller fuel back on exit:\n{cb0}"
    );
    // Count occurrences of `iconst.i32 12`: only the null-pointer fallback in block2 should have it (1 occurrence),
    // NOT a per-row reset inside row_body.
    assert_eq!(
        cb0.matches("iconst.i32 12").count(),
        1,
        "sequential chunk_cb_0 must not reset fuel to 12 per row:\n{cb0}"
    );

    // Parallel chunk_cb_1: clamps caller fuel to 12 via umin and NEVER flushes back to caller *fuel_ptr.
    let cb1 = clif_fn_section(&clif, "chunk_cb_1");
    assert!(
        cb1.contains("umin"),
        "parallel chunk_cb_1 must clamp worker fuel via umin:\n{cb1}"
    );

    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug02_fuel_sharing", &wasm.wasm_bytes);

    let rust = transpile_rust(&mir).expect("transpile");
    // In `seq_query_in_loop`, outer `__kratu_fuel` is declared once and NOT reset inside the sequential query.
    let seq_fn = rust
        .split("pub fn seq_query_in_loop")
        .nth(1)
        .and_then(|s| s.split("pub fn ").next())
        .expect("seq_query_in_loop fn");
    assert_eq!(
        seq_fn.matches("let mut kratu_fuel: u32 = 12;").count(),
        1,
        "sequential query must share outer fuel without per-row reset:\n{seq_fn}"
    );
}

// ============================================================================
// #3 [P0] All 6 Wasm backend issues (a–f) validated + executed in Node V8
// ============================================================================

#[test]
fn bug03_wasm_backend_all_six_fixes_valid_and_executed_in_node() {
    extern "C" fn dummy_cast(_w: *const u8, _x: f32) -> f32 {
        1.0
    }
    let mut schema = standard_host_schema();
    schema.resources.push(HostTypeSchema {
        name: "SpatialWorld".into(),
        size: 0,
        align: 1,
        kind: HostItemKind::OpaqueResource,
        readonly: true,
        rust_import_path: "kalpa_avian::SpatialWorld".into(),
        ..HostTypeSchema::default()
    });
    schema.extern_fns.push(HostFnSig {
        path: "spatial::probe".into(),
        symbol: "spatial_probe".into(),
        params: vec![MirType::OpaqueResource("SpatialWorld".into()), MirType::F32],
        param_modes: vec![ExternParamMode::Ref, ExternParamMode::Value],
        ret: MirType::F32,
        rust_import_path: Some("kalpa_avian::spatial_probe".into()),
        required_feature: None,
    });

    let src = r#"
module test::bug03;
extern component EntityName;
extern opaque resource SpatialWorld;
extern fn spatial::probe(world: &SpatialWorld, d: f32) -> f32;

struct Info { code: i32 = 7, }
enum Action {
    Idle,
    Move { pos: vec3 = vec3(1.0, 2.0, 3.0), info: Info = Info { code: 7 }, label: InlineStr<16> = "go" },
}
component Dummy { v: i32 = 0, }
relation LinkedTo;
event FuelPing { lim: i32 = 50, }

@fuel(8)
sys test_all(sw: &SpatialWorld) {
    // (b) OpaqueResource read
    let _p: f32 = spatial::probe(&sw, 1.0);

    // (a) TaggedEnumLit + (e) TaggedEnum & Option<TaggedEnum> == / !=
    let a1: Action = Action::Move { pos: vec3(1.0, 2.0, 3.0) };
    let a2: Action = Action::Move { pos: vec3(1.0, 2.0, 3.0) };
    let a3: Action = Action::Move { pos: vec3(1.0, 2.0, 9.0) };
    let eq_same: bool = a1 == a2;
    let ne_diff: bool = a1 != a3;
    let oa1: Option<Action> = Some(a1);
    let oa2: Option<Action> = Some(a2);
    let oa_none: Option<Action> = None;
    let opt_eq: bool = oa1 == oa2;
    let opt_ne: bool = oa1 != oa_none;
    info!("eq={},{},{},{}", eq_same, ne_diff, opt_eq, opt_ne);

    // (d) VariantStruct binding aggregate fields (vec3, Struct, InlineStr) in match & if let
    let mut tgt_opt: Option<Entity> = None;
    if let Action::Move { pos, info, label } = a1 {
        let px: f32 = pos.x;
        let icode: i32 = info.code;
        let llen: u32 = label.len();
        info!("agg={},{},{}", px, icode, llen);
        // Also capture aggregate pattern binding inside a query closure
        query(e: Entity).with<Dummy>().for_each(|c| {
            tgt_opt = Some(c.e);
            info!("cap={}", pos.y);
        });
    }
    // (c) related_from + named + children_of
    if let Some(te) = tgt_opt {
        let _n1 = query(d: &Dummy).related_from<LinkedTo>(te).named("ally").count();
        let _n2 = query(d: &Dummy).children_of(te).count();
    }

    // (f) @fuel(8) exact loop bound in sys
    let mut lim: i32 = 100;
    lim += 0;
    let mut iters: i32 = 0;
    for _i in 0..lim {
        iters += 1;
    }
    info!("sys_iters={}", iters);
}

@fuel(8)
on FuelPing(_ev) {
    let mut lim: i32 = 100;
    lim += 0;
    let mut iters: i32 = 0;
    for _i in 0..lim {
        iters += 1;
    }
    info!("obs_iters={}", iters);
}

schedule Update { test_all }
"#;
    let mir = analyze_src(src, &schema);
    let (_, clif) =
        compile_jit_with_clif(&mir, &[("spatial_probe", dummy_cast as *const u8)]).expect("jit");
    assert_clif_clean(&clif);

    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug03_all_six", &wasm.wasm_bytes);

    let logs = exec_wasm_logs_in_node("bug03_all_six_exec", &wasm.wasm_bytes, true);
    assert!(
        logs.iter().any(|l| l == "eq=true,true,true,true"),
        "TaggedEnum / Option<TaggedEnum> ==/!= failed in Wasm: {logs:?}"
    );
    assert!(
        logs.iter().any(|l| l == "agg=1.000,7,2"),
        "VariantStruct aggregate bindings failed in Wasm: {logs:?}"
    );
    assert!(
        logs.iter().any(|l| l == "sys_iters=8"),
        "Wasm @fuel(8) on sys must run exactly 8 iterations: {logs:?}"
    );
    assert!(
        logs.iter().any(|l| l == "obs_iters=8"),
        "Wasm @fuel(8) on observer must run exactly 8 iterations: {logs:?}"
    );
}

// ============================================================================
// #4 [P0] `spawn` / `insert` of tagged `fsm` variant preserves explicit fields
// ============================================================================

#[test]
fn bug04_spawn_and_insert_tagged_fsm_variant_preserve_explicit_fields() {
    let src = r#"
module test::bug04;
component Tag { v: i32 = 0, }

fsm BotAi for entity query(t: &Tag) {
    @default Idle,
    Attack { remaining: f32 = 1.0, active: Option<bool> = None },
    transition Idle -> Attack when |c| c.t.v > 0;
}

sys setup {
    spawn {
        Tag {},
        BotAi::Attack { remaining: 5.0 },
    };
    query(e: Entity).with<Tag>().for_each(|c| {
        insert(c.e, { BotAi::Attack { remaining: 7.5 } });
    });
}
schedule Startup { setup }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    let setup = mir
        .systems
        .iter()
        .find(|s| s.name == "setup")
        .expect("setup");

    // Verify spawn MIR
    let MirStmt::Spawn(sp) = &setup.body[0] else {
        panic!("expected Spawn stmt");
    };
    let bot_comp = sp
        .comps
        .iter()
        .find(|c| c.comp_name == "BotAi")
        .expect("BotAi");
    let MirExpr::TaggedEnumLit {
        variant,
        default_bytes,
        field_writes,
        ..
    } = &bot_comp.field_writes[0].1
    else {
        panic!("expected TaggedEnumLit in spawn");
    };
    assert_eq!(variant, "Attack");
    assert_eq!(
        field_writes.len(),
        1,
        "explicit FieldInitList must be preserved in spawn: {field_writes:?}"
    );
    assert!(
        default_bytes.contains(&2u8),
        "default_bytes must encode Option<bool>::None (2): {default_bytes:?}"
    );

    // Verify insert MIR
    let MirStmt::QueryChain(q) = &setup.body[1] else {
        panic!("expected QueryChain stmt");
    };
    let MirSink::ForEach { body } = &q.sink else {
        panic!("expected ForEach");
    };
    let MirStmt::Insert { comps, .. } = &body[0] else {
        panic!("expected Insert");
    };
    let MirExpr::TaggedEnumLit {
        field_writes: iw, ..
    } = &comps[0].field_writes[0].1
    else {
        panic!("expected TaggedEnumLit in insert");
    };
    assert_eq!(
        iw.len(),
        1,
        "explicit FieldInitList must be preserved in insert"
    );

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);
    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug04_fsm_spawn_insert", &wasm.wasm_bytes);

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains("remaining: 5.0"),
        "transpiled spawn must preserve remaining: 5.0:\n{rust}"
    );
    assert!(
        rust.contains("remaining: 7.5"),
        "transpiled insert must preserve remaining: 7.5:\n{rust}"
    );
}

// ============================================================================
// #5 [P0] `extern fn` `&mut T` params across MIR, JIT, and transpiler
// ============================================================================

#[test]
fn bug05_extern_fn_ref_mut_params_mir_jit_transpile() {
    extern "C" fn dummy_bump(_x: *mut i32) {}
    extern "C" fn dummy_shift(_v: *mut f32) {}

    let mut schema = standard_host_schema();
    schema.extern_fns.push(HostFnSig {
        path: "ext::bump".into(),
        symbol: "ext_bump".into(),
        params: vec![MirType::I32],
        param_modes: vec![ExternParamMode::RefMut],
        ret: MirType::Unit,
        rust_import_path: Some("my_host::bump".into()),
        required_feature: None,
    });
    schema.extern_fns.push(HostFnSig {
        path: "ext::shift".into(),
        symbol: "ext_shift".into(),
        params: vec![MirType::Vec3],
        param_modes: vec![ExternParamMode::RefMut],
        ret: MirType::Unit,
        rust_import_path: Some("my_host::shift".into()),
        required_feature: None,
    });

    let src = r#"
module test::bug05;
extern component Transform;
extern fn ext::bump(x: &mut i32);
extern fn ext::shift(v: &mut vec3);

resource Cfg { count: i32 = 0, }

sys mutate_places(cfg: &mut Cfg) {
    let mut local_n: i32 = 1;
    ext::bump(&mut local_n);
    ext::bump(&mut cfg.count);
    info!("n={} c={}", local_n, cfg.count);

    let mut outer_acc: i32 = 0;
    query(tf: &mut Transform).update(|c| {
        ext::bump(&mut outer_acc);
        ext::shift(&mut c.tf.translation);
    });
    info!("outer={}", outer_acc);

    query(tf: &mut Transform).update(|c| {
        ext::shift(&mut c.tf.translation);
    });
}
schedule Update { mutate_places }
"#;
    let mir = analyze_src(src, &schema);
    let q0 = &mir.systems[0].queries[0];
    let q1 = &mir.systems[0].queries[1];

    // Pass 1: query writing outer local via `&mut` extern fn MUST NOT auto-promote to `@par`.
    assert!(
        !q0.parallel,
        "query calling extern fn with &mut outer_acc must not be parallel"
    );
    // Pass 2: query writing `c.tf.translation` via `&mut` extern fn MUST record col 0 in selective_dirty_cols.
    let MirSink::Update {
        selective_dirty_cols: d0,
        ..
    } = &q0.sink
    else {
        panic!("expected Update sink");
    };
    assert_eq!(
        d0,
        &[0],
        "WrittenColsCollector must capture RefMut column writes"
    );
    let MirSink::Update {
        selective_dirty_cols: d1,
        ..
    } = &q1.sink
    else {
        panic!("expected Update sink");
    };
    assert_eq!(
        d1,
        &[0],
        "WrittenColsCollector must capture RefMut column writes on q1"
    );

    let (_, clif) = compile_jit_with_clif(
        &mir,
        &[
            ("ext_bump", dummy_bump as *const u8),
            ("ext_shift", dummy_shift as *const u8),
        ],
    )
    .expect("jit");
    assert_clif_clean(&clif);

    // Check JIT CLIF marks query column dirty (`bor.i64`) in chunk_cb_1 even though the only write is `ext::shift(&mut c.tf.translation)`.
    let cb1 = clif_fn_section(&clif, "chunk_cb_1");
    assert!(
        cb1.contains("bor.i64"),
        "JIT chunk_cb_1 must mark dirty_mask for &mut c.tf.translation:\n{cb1}"
    );

    // Check transpiled Rust emits `let mut`, `mut cfg: ResMut<Cfg>`, `mut tf`, and `&mut` places.
    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains("let mut local_n: i32 = 1"),
        "scan_local_use_full must emit `let mut local_n`:\n{rust}"
    );
    assert!(
        rust.contains("let mut outer_acc: i32 = 0"),
        "scan_local_use_full must emit `let mut outer_acc`:\n{rust}"
    );
    assert!(
        rust.contains("mut cfg: ResMut<Cfg>"),
        "RefMut nested field `&mut cfg.count` must mark `mut cfg: ResMut<Cfg>`:\n{rust}"
    );
    assert!(
        rust.contains("bump(&mut cfg.count)"),
        "expected `bump(&mut cfg.count)`:\n{rust}"
    );
    assert!(
        rust.contains("shift(&mut tf.translation)"),
        "expected `shift(&mut tf.translation)`:\n{rust}"
    );
    assert!(
        rust.contains("for mut tf in"),
        "RefMut nested field `&mut c.tf.translation` must mark `mut tf`:\n{rust}"
    );
}

// ============================================================================
// #6 [P1] Exact JIT fuel check, MirObserver::fuel_limit, helper &mut u32 fuel
// ============================================================================

#[test]
fn bug06_observer_fuel_limit_and_helper_shared_fuel() {
    let src = r#"
module test::bug06;
event Ping { n: i32 = 50, }

fn spin(n: i32) -> i32 {
    let mut acc: i32 = 0;
    for _i in 0..n {
        acc += 1;
    }
    acc
}

fn call_spin(n: i32) -> i32 {
    spin(n) + spin(n)
}

@fuel(8)
sys run_helper {
    let mut n: i32 = 100;
    n += 0;
    let total: i32 = call_spin(n);
    info!("helper_total={}", total);
}

@fuel(6)
on Ping(ev) {
    let mut acc: i32 = 0;
    for _i in 0..ev.n {
        acc += 1;
    }
    info!("obs_acc={}", acc);
}

schedule Update { run_helper }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    assert_eq!(mir.observers[0].fuel_limit, Some(6));

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);
    let obs_clif = clif_fn_section(&clif, "__obs_ev_Ping");
    assert!(
        obs_clif.contains("iconst.i32 6"),
        "JIT observer must initialize fuel to @fuel(6):\n{obs_clif}"
    );

    // Wasm executes both `spin` calls sharing one @fuel(8) budget -> total MUST be 8 (not 16 or 200!).
    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug06_helper_obs_fuel", &wasm.wasm_bytes);
    let logs = exec_wasm_logs_in_node("bug06_helper_obs_fuel_exec", &wasm.wasm_bytes, false);
    assert!(
        logs.iter().any(|l| l == "helper_total=8"),
        "helper calls must share caller @fuel(8) -> expected 8, got {logs:?}"
    );

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains("pub fn spin(n: i32, kratu_fuel: &mut u32) -> i32"),
        "transpiled helper with dynamic loop must take `&mut u32` fuel:\n{rust}"
    );
    assert!(
        rust.contains("pub fn call_spin(n: i32, kratu_fuel: &mut u32) -> i32"),
        "transitive helper caller must also take `&mut u32` fuel:\n{rust}"
    );
    assert!(
        rust.contains("call_spin(n, &mut kratu_fuel)"),
        "sys must pass `&mut kratu_fuel` to helper:\n{rust}"
    );
    assert!(
        rust.contains("let mut kratu_fuel: u32 = 6;"),
        "transpiled observer must honor @fuel(6):\n{rust}"
    );
}

// ============================================================================
// #7 [P1] Static `for` trip-count elision disabled in dynamic loops & helper fns
// ============================================================================

#[test]
fn bug07_static_for_elision_disabled_in_dynamic_loops_and_helper_fns() {
    let src = r#"
module test::bug07;
resource Cfg { n: i32 = 10, }

fn helper_const_loop() -> i32 {
    let mut acc: i32 = 0;
    for _j in 0..100 {
        acc += 1;
    }
    acc
}

@fuel(10)
sys check_elision(cfg: &Cfg) {
    let mut a: i32 = 0;
    for _k in 0..5 {
        a += 1;
    }
    for _i in 0..cfg.n {
        for _j in 0..100 {
            a += 1;
        }
    }
    let h: i32 = helper_const_loop();
    info!("a={} h={}", a, h);
}

schedule Update { check_elision }
"#;
    let mir = analyze_src(src, &HostSchema::default());

    // 1. Helper `for _j in 0..100` must NOT elide fuel (`static_trip_count == None`).
    let helper_for = mir.helper_fns[0]
        .body
        .iter()
        .find_map(|s| match s {
            MirStmt::ForRange {
                static_trip_count, ..
            } => Some(*static_trip_count),
            _ => None,
        })
        .expect("helper ForRange");
    assert_eq!(
        helper_for, None,
        "constant for loop inside helper fn must NOT elide runtime fuel checks"
    );

    // 2. Top-level `for _k in 0..5` in sys STILL elides cleanly (`Some(5)`).
    let sys_fors: Vec<(&MirStmt, Option<u32>)> = mir.systems[0]
        .body
        .iter()
        .filter_map(|s| match s {
            MirStmt::ForRange {
                static_trip_count, ..
            } => Some((s, *static_trip_count)),
            _ => None,
        })
        .collect();
    assert_eq!(sys_fors.len(), 2);
    assert_eq!(sys_fors[0].1, Some(5));
    assert_eq!(sys_fors[1].1, None);

    // 3. Inner `for _j in 0..100` inside dynamic `for _i in 0..cfg.n` MUST NOT elide (`None`).
    let MirStmt::ForRange {
        body: outer_body, ..
    } = sys_fors[1].0
    else {
        panic!("expected outer ForRange");
    };
    let MirStmt::ForRange {
        static_trip_count: inner_trips,
        ..
    } = &outer_body[0]
    else {
        panic!("expected inner ForRange");
    };
    assert_eq!(
        *inner_trips, None,
        "constant for loop inside dynamic outer loop must NOT elide runtime fuel checks"
    );

    // 4. Verify in Wasm execution: `@fuel(10)` stops `helper_const_loop()` at 10 (not 100!).
    let wasm_src = r#"
module test::bug07_exec;
fn helper_const_loop() -> i32 {
    let mut acc: i32 = 0;
    for _j in 0..100 {
        acc += 1;
    }
    acc
}
@fuel(10)
sys run_it {
    let h: i32 = helper_const_loop();
    info!("h={}", h);
}
schedule Update { run_it }
"#;
    let wmir = analyze_src(wasm_src, &HostSchema::default());
    let wasm = compile_wasm(&wmir).expect("wasm");
    validate_wasm_with_node("bug07_helper_fuel", &wasm.wasm_bytes);
    let logs = exec_wasm_logs_in_node("bug07_helper_fuel_exec", &wasm.wasm_bytes, false);
    assert!(
        logs.iter().any(|l| l == "h=10"),
        "helper const loop called from @fuel(10) sys must halt at 10 iterations: {logs:?}"
    );
}

// ============================================================================
// #8 & #9 [P1] TaggedEnumLit defaults + `const` of TaggedEnum type
// ============================================================================

#[test]
fn bug08_and_bug09_tagged_enum_defaults_and_const_transpile() {
    let src = r#"
module test::bug08_09;

component BotMarker { v: i32 = 0, }

enum Phase {
    A,
    B { speed: f32 = 5.0, opt: Option<bool> = None },
}

const C_PHASE: Phase = Phase::B { speed: 2.5 };

fsm Bot for entity query(m: &BotMarker) {
    @default Ready { hp: f32 = 42.0, flag: Option<bool> = None },
    Active { speed: f32 = 5.0, opt: Option<bool> = None },
    transition Ready -> Active when |c| c.m.v >= 0;
}

sys test_defaults {
    let partial: Phase = Phase::B { opt: None };
    let from_const: Phase = C_PHASE;
    let partial_opt_omitted: Phase = Phase::B { speed: 1.0 };
    if let Phase::B { speed, opt } = partial {
        info!("p1={},{}", speed, opt.is_none());
    }
    if let Phase::B { speed, opt } = from_const {
        info!("c1={},{}", speed, opt.is_none());
    }
    if let Phase::B { speed, opt } = partial_opt_omitted {
        info!("p2={},{}", speed, opt.is_none());
    }
}

schedule Update { test_defaults }
"#;
    let mir = analyze_src(src, &HostSchema::default());

    // #9: `const C_PHASE: Phase` must lower to `TaggedEnumLit` (NOT `ConstructStruct`)
    let sys = mir
        .systems
        .iter()
        .find(|s| s.name == "test_defaults")
        .expect("sys");
    let MirStmt::Let {
        expr:
            MirExpr::TaggedEnumLit {
                variant,
                default_bytes,
                ..
            },
        ..
    } = &sys.body[1]
    else {
        panic!(
            "const of TaggedEnum must lower to TaggedEnumLit, got {:?}",
            sys.body[1]
        );
    };
    assert_eq!(variant, "B");
    assert!(
        default_bytes.contains(&2u8),
        "const TaggedEnumLit must preserve Option<bool>::None"
    );

    // #8: JIT & Wasm compile cleanly and Wasm execution preserves omitted defaults (5.0 & None)!
    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);
    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug08_09_tagged_defaults", &wasm.wasm_bytes);
    let logs = exec_wasm_logs_in_node("bug08_09_exec", &wasm.wasm_bytes, false);
    assert!(
        logs.iter().any(|l| l == "p1=5.000,true"),
        "omitted speed default must be 5.0 (not 0.0): {logs:?}"
    );
    assert!(
        logs.iter().any(|l| l == "c1=2.500,true"),
        "const TaggedEnum omitted Option<bool> default must be None: {logs:?}"
    );
    assert!(
        logs.iter().any(|l| l == "p2=1.000,true"),
        "partial TaggedEnum omitted Option<bool> default must be None (not Some(false)): {logs:?}"
    );

    // #8 & #9: Rust transpiler emits real defaults and never `()` for `const` TaggedEnum.
    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains("hp: 42.0_f32") || rust.contains("hp: 42.0"),
        "tagged_enm impl Default must preserve @default variant field default (42.0):\n{rust}"
    );
    assert!(
        rust.contains("let from_const: Phase = Phase::B"),
        "const TaggedEnum must transpile to Phase::B, not `()`:\n{rust}"
    );
    assert!(
        rust.contains("speed: 5.0"),
        "omitted speed field in Phase::B must transpile to 5.0:\n{rust}"
    );
}

// ============================================================================
// #10 [P1] `sync_vec_array` 6 fields + 5 sync structs excluded from InlineStr
// ============================================================================

#[test]
fn bug10_sync_vec_array_and_no_unused_inlinestr_import() {
    use kratu::mir::HostFieldSchema;
    let mut schema = standard_host_schema();
    let add_comp =
        |s: &mut HostSchema, name: &str, size: u32, align: u32, fields: Vec<HostFieldSchema>| {
            s.components.push(HostTypeSchema {
                name: name.into(),
                size,
                align,
                fields,
                default_bytes: vec![0u8; size as usize],
                kind: HostItemKind::Component,
                rust_import_path: format!("kalpa_sync::{name}"),
                rust_plugin_path: Some("kalpa_sync::KalpaSyncPlugin".into()),
                ..HostTypeSchema::default()
            });
        };
    let f = |name: &str, ty: MirType, offset: u32| {
        let (size, align) = ty.layout();
        HostFieldSchema {
            name: name.into(),
            ty,
            offset,
            size,
            align,
            readonly: false,
        }
    };
    add_comp(
        &mut schema,
        "PostProcessParams",
        16,
        4,
        vec![f("fog_color", MirType::Vec4, 0)],
    );
    add_comp(
        &mut schema,
        "SpriteParams",
        40,
        4,
        vec![
            f("color", MirType::Vec4, 0),
            f("custom_size", MirType::Vec2, 16),
            f("rect", MirType::Vec4, 24),
        ],
    );
    add_comp(
        &mut schema,
        "PanOrbitParams",
        8,
        4,
        vec![f("orbit_sensitivity", MirType::Vec2, 0)],
    );
    schema.events.push(HostTypeSchema {
        name: "PointerEventPayload".into(),
        size: 20,
        align: 4,
        fields: vec![
            f("position", MirType::Vec2, 0),
            f("world_pos", MirType::Vec3, 8),
        ],
        default_bytes: vec![0u8; 20],
        kind: HostItemKind::Event,
        rust_import_path: "kalpa_sync::PointerEventPayload".into(),
        rust_plugin_path: Some("kalpa_sync::KalpaSyncPlugin".into()),
        ..HostTypeSchema::default()
    });
    for name in [
        "SpriteAssets",
        "WorldText",
        "GltfScene",
        "AnimClip",
        "PlaySound",
    ] {
        add_comp(
            &mut schema,
            name,
            68,
            4,
            vec![f("path", MirType::InlineStr(64), 0)],
        );
    }

    // Part A: All 6 missing `[f32; N]` fields must convert Vec<->array cleanly in Rust transpile.
    let src_vec = r#"
module test::bug10_vec;
extern component SurfaceParams, PostProcessParams, SpriteParams, PanOrbitParams;
extern event PointerEventPayload;

sys update_sync {
    query(s: &mut SurfaceParams).update(|c| {
        c.s.uv_scale = vec2(2.0, 2.0);
        c.s.uv_offset = c.s.uv_scale + vec2(0.5, 0.5);
    });
    query(p: &mut PostProcessParams).update(|c| {
        c.p.fog_color = vec4(0.1, 0.2, 0.3, 1.0);
    });
    query(sp: &mut SpriteParams).update(|c| {
        c.sp.rect = vec4(0.0, 0.0, 16.0, 16.0);
    });
    query(po: &mut PanOrbitParams).update(|c| {
        c.po.orbit_sensitivity = vec2(0.5, 0.5);
    });
}

on PointerEventPayload(ev) {
    let wp: vec3 = ev.world_pos;
    info!("wp={}", wp.x);
}

schedule Update { update_sync }
"#;
    let mir_vec = analyze_src(src_vec, &schema);
    let rust_vec = transpile_rust(&mir_vec).expect("transpile vec");
    assert!(
        rust_vec.contains("s.uv_scale = Vec2::new(2.0_f32, 2.0_f32).to_array()")
            || rust_vec.contains("uv_scale = ") && rust_vec.contains(".to_array()"),
        "SurfaceParams.uv_scale must convert to [f32; 2]:\n{rust_vec}"
    );
    assert!(
        rust_vec.contains("Vec2::from_array(s.uv_scale)"),
        "SurfaceParams.uv_scale read must use Vec2::from_array:\n{rust_vec}"
    );
    assert!(
        rust_vec.contains("fog_color =") && rust_vec.contains("Vec4::new(0.1"),
        "PostProcessParams.fog_color must convert to [f32; 4]:\n{rust_vec}"
    );
    assert!(
        rust_vec.contains("sp.rect =") && rust_vec.contains(".to_array()"),
        "SpriteParams.rect must convert to [f32; 4]:\n{rust_vec}"
    );
    assert!(
        rust_vec.contains("po.orbit_sensitivity =") && rust_vec.contains(".to_array()"),
        "PanOrbitParams.orbit_sensitivity must convert to [f32; 2]:\n{rust_vec}"
    );
    assert!(
        rust_vec.contains("Vec3::from_array(") && rust_vec.contains("world_pos"),
        "PointerEventPayload.world_pos must read via Vec3::from_array:\n{rust_vec}"
    );

    // Part B: Querying or default-spawning the 5 sync structs without string literals must NOT emit `use kalpa_abi::InlineStr;`.
    let src_str = r#"
module test::bug10_str;
extern component SpriteAssets, WorldText, GltfScene, AnimClip, PlaySound;

sys spawn_defaults {
    spawn { SpriteAssets {} };
    spawn { WorldText {} };
    spawn { GltfScene {} };
    spawn { AnimClip {} };
    spawn { PlaySound {} };
    let _c = query(wt: &WorldText).count();
}
schedule Startup { spawn_defaults }
"#;
    let mir_str = analyze_src(src_str, &schema);
    let rust_str = transpile_rust(&mir_str).expect("transpile str");
    assert!(
        !rust_str.contains("use kalpa_abi::InlineStr;"),
        "must not emit unused `use kalpa_abi::InlineStr;`:\n{rust_str}"
    );
}

// ============================================================================
// #11 [P1] `VariantStruct` wildcard field pattern `field: _` does not shadow outer `field`
// ============================================================================

#[test]
fn bug11_variant_struct_wildcard_field_does_not_shadow_outer_local() {
    let src = r#"
module test::bug11;

enum Packet {
    Move { x: vec3, y: f32 },
    Stop,
}

sys test_wildcard {
    let x: f32 = 9.0;
    let p: Packet = Packet::Move { x: vec3(1.0, 2.0, 3.0), y: 4.0 };
    match p {
        Packet::Move { x: _, y } => {
            let sum: f32 = x + y;
            info!("sum={}", sum);
        }
        Packet::Stop => {}
    }
}

schedule Update { test_wildcard }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    let MirStmt::Match { arms, .. } = &mir.systems[0].body[2] else {
        panic!("expected Match stmt");
    };
    let MirPattern::VariantStruct { bindings, .. } = &arms[0].0 else {
        panic!("expected VariantStruct pattern");
    };
    assert_eq!(bindings[0].0, "x");
    assert_eq!(bindings[0].1, "_", "wildcard `x: _` must bind `_`, not `x`");
    assert_eq!(bindings[1].0, "y");
    assert_eq!(bindings[1].1, "y");

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);

    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("bug11_wildcard", &wasm.wasm_bytes);
    let logs = exec_wasm_logs_in_node("bug11_wildcard_exec", &wasm.wasm_bytes, false);
    assert!(
        logs.iter().any(|l| l == "sum=13.000"),
        "outer `x = 9.0` + `y = 4.0` must equal 13.000: {logs:?}"
    );

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains("Packet::Move { x: _, y }"),
        "transpiled pattern must preserve `x: _`:\n{rust}"
    );
}

// ============================================================================
// #12 [P2] `extern set` propagates `HostItemKind::Set` & emits host SystemSet path
// ============================================================================

#[test]
fn bug12_extern_set_propagates_host_import_and_transpiles_host_path() {
    let mut schema = standard_host_schema();
    schema.extern_sets.push("avian::PhysicsSystems".into());

    let src = r#"
module test::bug12;
extern set avian::PhysicsSystems;

sys my_step {
    info!("step");
}

schedule FixedUpdate {
    my_step after(avian::PhysicsSystems),
}
"#;
    let mir = analyze_src(src, &schema);
    assert!(
        mir.host_imports.iter().any(|h| {
            h.kind == HostItemKind::Set
                && h.canonical_name == "avian::PhysicsSystems"
                && h.rust_import_path == "avian::PhysicsSystems"
        }),
        "MirModule::host_imports must include HostItemKind::Set: {:?}",
        mir.host_imports
    );

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains(".after(avian3d::prelude::PhysicsSystems::StepSimulation)"),
        "transpiled plugin must order against imported host SystemSet path:\n{rust}"
    );
    assert!(
        !rust.contains("KratuSet::AvianPhysicsSystems"),
        "must not emit disconnected local KratuSet variant:\n{rust}"
    );
}

// ============================================================================
// Round 2 #1 [P1] 1-lane `Swizzle` `&mut` borrows (`&mut v.x`, `&mut c.tf.translation.x`)
// ============================================================================

#[test]
fn round2_bug01_swizzle_ref_mut_borrows_mir_jit_transpile() {
    extern "C" fn dummy_bump_f(_x: *mut f32) {}

    let mut schema = standard_host_schema();
    schema.extern_fns.push(HostFnSig {
        path: "ext::bump_f".into(),
        symbol: "ext_bump_f".into(),
        params: vec![MirType::F32],
        param_modes: vec![ExternParamMode::RefMut],
        ret: MirType::Unit,
        rust_import_path: Some("my_host::bump_f".into()),
        required_feature: None,
    });

    let src = r#"
module test::r2_bug01;
extern component Transform;
extern fn ext::bump_f(x: &mut f32);

resource Cfg { vel: vec3 = vec3(1.0, 2.0, 3.0), }

sys mutate_lanes(cfg: &mut Cfg) {
    let mut local_v: vec3 = vec3(1.0, 2.0, 3.0);
    ext::bump_f(&mut local_v.x);
    ext::bump_f(&mut cfg.vel.y);
    info!("lv={} cv={}", local_v.x, cfg.vel.y);

    let mut outer_v: vec3 = vec3(0.0, 0.0, 0.0);
    query(tf: &mut Transform).update(|c| {
        ext::bump_f(&mut outer_v.z);
        ext::bump_f(&mut c.tf.translation.x);
    });
    info!("ov={}", outer_v.z);

    query(tf: &mut Transform).update(|c| {
        ext::bump_f(&mut c.tf.translation.x);
    });
}
schedule Update { mutate_lanes }
"#;
    let mir = analyze_src(src, &schema);
    let q0 = &mir.systems[0].queries[0];
    let q1 = &mir.systems[0].queries[1];

    // Pass 1: `&mut outer_v.z` blocks Auto-@par.
    assert!(
        !q0.parallel,
        "query mutating &mut outer_v.z via extern fn must not be parallel"
    );
    // Pass 2: `&mut c.tf.translation.x` marks column 0 dirty on both queries.
    let MirSink::Update {
        selective_dirty_cols: d0,
        ..
    } = &q0.sink
    else {
        panic!("expected Update sink");
    };
    assert_eq!(
        d0,
        &[0],
        "WrittenColsCollector must capture 1-lane Swizzle RefMut write"
    );
    let MirSink::Update {
        selective_dirty_cols: d1,
        ..
    } = &q1.sink
    else {
        panic!("expected Update sink");
    };
    assert_eq!(
        d1,
        &[0],
        "WrittenColsCollector must capture 1-lane Swizzle RefMut write on q1"
    );

    let (_, clif) =
        compile_jit_with_clif(&mir, &[("ext_bump_f", dummy_bump_f as *const u8)]).expect("jit");
    assert_clif_clean(&clif);
    let cb1 = clif_fn_section(&clif, "chunk_cb_1");
    assert!(
        cb1.contains("bor.i64"),
        "JIT chunk_cb_1 must mark dirty_mask for &mut c.tf.translation.x:\n{cb1}"
    );

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains("let mut local_v: Vec3"),
        "must emit `let mut local_v`:\n{rust}"
    );
    assert!(
        rust.contains("let mut outer_v: Vec3"),
        "must emit `let mut outer_v`:\n{rust}"
    );
    assert!(
        rust.contains("mut cfg: ResMut<Cfg>"),
        "must emit `mut cfg: ResMut<Cfg>`:\n{rust}"
    );
    assert!(
        rust.contains("bump_f(&mut local_v.x)"),
        "expected `bump_f(&mut local_v.x)`:\n{rust}"
    );
    assert!(
        rust.contains("bump_f(&mut cfg.vel.y)"),
        "expected `bump_f(&mut cfg.vel.y)`:\n{rust}"
    );
    assert!(
        rust.contains("bump_f(&mut tf.translation.x)"),
        "expected `bump_f(&mut tf.translation.x)`:\n{rust}"
    );
    assert!(
        rust.contains("for mut tf in"),
        "must mark `mut tf` for `&mut c.tf.translation.x`:\n{rust}"
    );
}

// ============================================================================
// Round 2 #2 [P1] `extern fn` `&mut T` on `sync_vec_array` field & swizzle lane
// ============================================================================

#[test]
fn round2_bug02_sync_vec_array_ref_mut_writeback_and_swizzle_lane() {
    extern "C" fn dummy_tint(_v: *mut f32) -> f32 {
        1.0
    }
    extern "C" fn dummy_tint_void(_v: *mut f32) {}
    extern "C" fn dummy_bump_f(_x: *mut f32) {}

    let mut schema = standard_host_schema();
    schema.extern_fns.push(HostFnSig {
        path: "ext::tint".into(),
        symbol: "ext_tint".into(),
        params: vec![MirType::Vec4],
        param_modes: vec![ExternParamMode::RefMut],
        ret: MirType::F32,
        rust_import_path: Some("my_host::tint".into()),
        required_feature: None,
    });
    schema.extern_fns.push(HostFnSig {
        path: "ext::tint_void".into(),
        symbol: "ext_tint_void".into(),
        params: vec![MirType::Vec4],
        param_modes: vec![ExternParamMode::RefMut],
        ret: MirType::Unit,
        rust_import_path: Some("my_host::tint_void".into()),
        required_feature: None,
    });
    schema.extern_fns.push(HostFnSig {
        path: "ext::bump_f".into(),
        symbol: "ext_bump_f".into(),
        params: vec![MirType::F32],
        param_modes: vec![ExternParamMode::RefMut],
        ret: MirType::Unit,
        rust_import_path: Some("my_host::bump_f".into()),
        required_feature: None,
    });

    let src = r#"
module test::r2_bug02;
extern component SurfaceParams;
extern fn ext::tint(c: &mut vec4) -> f32;
extern fn ext::tint_void(c: &mut vec4);
extern fn ext::bump_f(x: &mut f32);

sys tint_surfaces {
    query(s: &mut SurfaceParams).update(|c| {
        let luma: f32 = ext::tint(&mut c.s.base_color);
        ext::tint_void(&mut c.s.emissive);
        ext::bump_f(&mut c.s.base_color.x);
        info!("luma={}", luma);
    });
}
schedule Update { tint_surfaces }
"#;
    let mir = analyze_src(src, &schema);
    let MirSink::Update {
        selective_dirty_cols,
        ..
    } = &mir.systems[0].queries[0].sink
    else {
        panic!("expected Update sink");
    };
    assert_eq!(selective_dirty_cols, &[0]);

    let (_, clif) = compile_jit_with_clif(
        &mir,
        &[
            ("ext_tint", dummy_tint as *const u8),
            ("ext_tint_void", dummy_tint_void as *const u8),
            ("ext_bump_f", dummy_bump_f as *const u8),
        ],
    )
    .expect("jit");
    assert_clif_clean(&clif);

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        !rust.contains("&mut Vec4::from_array("),
        "must NEVER pass temporary `&mut Vec4::from_array(...)`:\n{rust}"
    );
    assert!(
        rust.contains("Vec4::from_array(s.base_color)")
            && rust.contains("tint(&mut __v0)")
            && rust.contains("s.base_color = __v0.to_array()"),
        "expected writeback block for &mut c.s.base_color:\n{rust}"
    );
    assert!(
        rust.contains("Vec4::from_array(s.emissive)")
            && rust.contains("tint_void(&mut __v0)")
            && rust.contains("s.emissive = __v0.to_array()"),
        "expected void writeback block for &mut c.s.emissive:\n{rust}"
    );
    assert!(
        rust.contains("bump_f(&mut s.base_color[0])"),
        "expected direct lane borrow `bump_f(&mut s.base_color[0])`:\n{rust}"
    );
}

// ============================================================================
// Round 2 #3 [P1] `par_iter`/`par_iter_mut` `.filter()` calling fuel helper
// ============================================================================

#[test]
fn round2_bug03_par_filter_fuel_helper_never_captures_outer_fuel() {
    let src = r#"
module test::r2_bug03;
component CounterA { n: i32 = 5, }
component CounterB { n: i32 = 5, }
resource Cfg { lim: i32 = 10, }

fn spin_check(n: i32) -> i32 {
    let mut acc: i32 = 0;
    for _i in 0..n {
        acc += 1;
    }
    acc
}

@fuel(16)
sys run_par_filters(cfg: &Cfg) {
    let mut outer_sum: i32 = 0;
    for _i in 0..cfg.lim {
        outer_sum += 1;
    }
    query(a: &mut CounterA)
        .filter(|c| spin_check(c.a.n) > 0)
        .update(|c| {
            c.a.n += 1;
        });
    let hits: usize = query(b: &CounterB)
        .filter(|c| spin_check(c.b.n) > 0)
        .count();
    info!("s={} h={}", outer_sum, hits);
}
schedule Update { run_par_filters }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    assert!(mir.systems[0].queries[0].parallel, "q0 must be auto-@par");
    assert!(mir.systems[0].queries[1].parallel, "q1 must be auto-@par");

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);

    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("round2_bug03_par_filter_fuel", &wasm.wasm_bytes);

    let rust = transpile_rust(&mir).expect("transpile");
    assert!(
        rust.contains(".par_iter_mut().for_each(") && rust.contains(".par_iter().for_each("),
        "expected both par_iter_mut and par_iter:\n{rust}"
    );
    // Neither par_iter closure may capture outer `&mut kratu_fuel` — each must bind its own local fuel var!
    for closure in rust.split(".for_each(|").skip(1) {
        let body = closure.split("});").next().unwrap_or(closure);
        assert!(
            body.contains("let mut kratu_fuel_"),
            "par closure calling fuel helper in filter must bind its own per-row fuel local:\n{body}"
        );
        assert!(
            !body.contains("&mut kratu_fuel)"),
            "par closure must NOT capture outer `&mut kratu_fuel`:\n{body}"
        );
    }
}

// ============================================================================
// Round 2 #4 [P1] Canonical `MirModule::enum_defaults` for standalone TaggedEnum
// ============================================================================

#[test]
fn round2_bug04_standalone_tagged_enum_canonical_default_bytes() {
    let src = r#"
module test::r2_bug04;

enum Foo {
    A { speed: f32 = 5.0, opt: Option<bool> = None },
    B { count: u32 = 999 },
}

enum UnusedVar0 {
    First { scale: f32 = 3.25 },
    Second { flag: u32 = 777 },
}

component Holder {
    f: Foo = Foo::B { count: 999 },
    u: UnusedVar0 = UnusedVar0::Second { flag: 777 },
}

sys spawn_holder {
    spawn { Holder {} };
}
schedule Startup { spawn_holder }
"#;
    let mir = analyze_src(src, &HostSchema::default());
    let foo_def = mir
        .enum_defaults
        .iter()
        .find(|(k, _)| k == "Foo")
        .map(|(_, b)| b.as_slice())
        .expect("MirModule::enum_defaults must contain Foo");
    assert_eq!(
        foo_def[0], 0,
        "Foo canonical default discriminant must be 0"
    );
    assert!(
        foo_def.windows(4).any(|w| w == 5.0_f32.to_le_bytes()),
        "Foo canonical default must contain 5.0_f32: {foo_def:?}"
    );
    assert!(
        foo_def.contains(&2u8),
        "Foo canonical default must contain Option<bool>::None (2): {foo_def:?}"
    );

    let (_, clif) = compile_jit_with_clif(&mir, &[]).expect("jit");
    assert_clif_clean(&clif);
    let wasm = compile_wasm(&mir).expect("wasm");
    validate_wasm_with_node("round2_bug04_enum_defaults", &wasm.wasm_bytes);

    let rust = transpile_rust(&mir).expect("transpile");
    let foo_impl = rust
        .split("impl Default for Foo")
        .nth(1)
        .and_then(|s| s.split("impl Default for ").next())
        .expect("impl Default for Foo");
    assert!(
        foo_impl.contains("speed: 5.0") && foo_impl.contains("opt: None"),
        "impl Default for Foo must decode canonical variant-0 defaults (5.0, None), not Holder's variant-1 bytes:\n{foo_impl}"
    );
    let unused_impl = rust
        .split("impl Default for UnusedVar0")
        .nth(1)
        .and_then(|s| s.split("pub struct ").next())
        .expect("impl Default for UnusedVar0");
    assert!(
        unused_impl.contains("scale: 3.25"),
        "impl Default for UnusedVar0 must decode canonical variant-0 default (3.25):\n{unused_impl}"
    );
}
