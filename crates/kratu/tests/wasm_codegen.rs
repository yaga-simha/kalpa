#![forbid(unsafe_code)]
//! Integration tests for Kratu -> WebAssembly 2.0 (`compile_wasm`) binary emission.

mod common;

use std::path::PathBuf;

use kratu::{analyze, compile_wasm, parse};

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

fn read_str(bytes: &[u8], pos: &mut usize) -> String {
    let len = read_uleb128(bytes, pos) as usize;
    let s = std::str::from_utf8(&bytes[*pos..*pos + len]).expect("utf8 name");
    *pos += len;
    s.to_owned()
}

fn parse_wasm_sections(wasm: &[u8]) -> (Vec<u8>, Vec<String>, bool, bool) {
    assert!(wasm.len() >= 8);
    assert_eq!(&wasm[..8], b"\0asm\x01\0\0\0", "valid WASM magic/version");

    let mut pos = 8usize;
    let mut sec_ids = Vec::new();
    let mut exports = Vec::new();
    let mut has_dylink = false;
    let mut non_empty_code = false;

    while pos < wasm.len() {
        let sec_id = wasm[pos];
        pos += 1;
        let sec_len = read_uleb128(wasm, &mut pos) as usize;
        assert!(pos + sec_len <= wasm.len(), "section bounds");
        let payload = &wasm[pos..pos + sec_len];
        pos += sec_len;
        sec_ids.push(sec_id);

        if sec_id == 0 {
            let mut sp = 0usize;
            if read_str(payload, &mut sp) == "dylink.0" {
                has_dylink = true;
            }
        } else if sec_id == 7 {
            let mut sp = 0usize;
            let count = read_uleb128(payload, &mut sp);
            for _ in 0..count {
                let name = read_str(payload, &mut sp);
                let _kind = payload[sp];
                sp += 1;
                let _idx = read_uleb128(payload, &mut sp);
                exports.push(name);
            }
        } else if sec_id == 10 {
            let mut sp = 0usize;
            let count = read_uleb128(payload, &mut sp);
            non_empty_code = count >= 2;
        }
    }
    assert_eq!(pos, wasm.len());
    (sec_ids, exports, has_dylink, non_empty_code)
}

fn validate_with_node_v8(label: &str, wasm: &[u8]) {
    let Ok(status) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !status.status.success() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "kalpa_validate_{}_{}.wasm",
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

#[test]
fn compile_wasm_emits_valid_dylink_module_and_all_control_paths() {
    let src = r#"
        module wasm_smoke;
        component Spin { speed: f32 = 1.5, }
        resource Counter { value: u32 = 0, }
        event Pulse { power: f32 = 1.0, }
        state Mode { Idle, Active }

        fn clamp_step(dt: f32, v: f32) -> f32 {
            return clamp(dt * v, 0.0, 10.0);
        }

        sys init {
            for i in 0..4 {
                if i == 2 {
                    continue;
                }
                info!("init tick {}", i);
            }
            spawn {
                Spin { speed: 2.0 },
                children [
                    spawn { Spin { speed: 4.0 } },
                ],
            };
            spawn_batch(0..3, |idx| {
                Spin { speed: clamp_step(0.5, (idx + 1) as f32) },
            });
        }

        sys tick {
            let safe_div = 10 / 0;
            let mut arr = [1, 2, 3];
            let _oob = arr[9];
            query(s: &mut Spin).update(|c| {
                c.s.speed += 0.1;
                if c.s.speed > 5.0 {
                    trigger(Pulse { power: c.s.speed });
                }
            });
            info!("div={} v={}", safe_div, 1.25);
        }

        schedule Startup { init }
        schedule Update { tick }
    "#;

    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let schema = common::standard_host_schema();
    let mir = analyze(&parsed, schema).expect("analyze succeeds");
    let compiled = compile_wasm(&mir).expect("compile_wasm succeeds");
    assert_eq!(compiled.metadata.name, "wasm_smoke");

    let (sec_ids, exports, has_dylink, non_empty_code) = parse_wasm_sections(&compiled.wasm_bytes);
    assert!(has_dylink, "missing dylink.0 custom section");
    assert!(non_empty_code, "missing WASM code bodies");
    assert!(sec_ids.contains(&1) && sec_ids.contains(&2) && sec_ids.contains(&11));
    assert!(exports.contains(&"__wasm_apply_data_relocs".to_owned()));
    assert!(exports.contains(&"kalpa_module_init".to_owned()));
    validate_with_node_v8("wasm_smoke", &compiled.wasm_bytes);
}

#[test]
fn compile_wasm_sandbox_scripts() {
    let mut arcade_schema = common::standard_host_schema().clone();
    arcade_schema.components.push(
        common::HostTypeBuilder::new("CameraParams", 99, 32, 4)
            .field("clear_color", kratu::mir::MirType::Vec4, 0)
            .field("fov_deg", kratu::mir::MirType::F32, 16)
            .field("near", kratu::mir::MirType::F32, 20)
            .field("far", kratu::mir::MirType::F32, 24)
            .field("active", kratu::mir::MirType::U8, 28)
            .build(),
    );
    let schema = &arcade_schema;
    for (name, src) in [
        ("CUBE_SANDBOX_SCRIPT", common::CUBE_SANDBOX_SCRIPT),
        ("COMBAT_ARENA_SCRIPT", common::COMBAT_ARENA_SCRIPT),
        ("HOLOGRAM_FIELD_SCRIPT", common::HOLOGRAM_FIELD_SCRIPT),
    ] {
        let parsed = parse(src);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == kratu::Severity::Error),
            "{name} parse errors: {:?}",
            parsed.diagnostics
        );
        let mir = analyze(&parsed, schema).unwrap_or_else(|e| panic!("{name} analyze: {e:?}"));
        let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("{name} compile_wasm: {e:?}"));
        let (_sec, exports, has_dylink, non_empty) = parse_wasm_sections(&wasm.wasm_bytes);
        assert!(has_dylink, "{name} missing dylink.0");
        assert!(non_empty, "{name} missing code");
        assert!(exports.contains(&"kalpa_module_init".to_owned()));
        assert!(exports.contains(&"__wasm_apply_data_relocs".to_owned()));
        validate_with_node_v8(name, &wasm.wasm_bytes);
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
        .join("sandbox")
        .join("assets")
        .join("scripts");
    let manifest_schema = kratu::HostSchema::from_manifest_json(include_str!(
        "../../../.kalpa/schema_manifest.json"
    ))
    .expect("parse schema_manifest.json");
    let mut script_paths = Vec::new();
    for sub in ["features", "combined", "stress"] {
        if let Ok(entries) = std::fs::read_dir(root.join(sub)) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "kratu") {
                    script_paths.push(p);
                }
            }
        }
    }
    script_paths.sort();

    let mut validated_disk = 0usize;
    for path in script_paths {
        let file = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        let src = std::fs::read_to_string(&path).expect("read sandbox example script");
        let parsed = parse(&src);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == kratu::Severity::Error),
            "{file} parse errors: {:?}",
            parsed.diagnostics
        );
        let mir = analyze(&parsed, &manifest_schema)
            .unwrap_or_else(|e| panic!("{file} analyze failed: {e:?}"));
        let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("{file} compile_wasm: {e:?}"));
        let (_sec, exports, has_dylink, non_empty) = parse_wasm_sections(&wasm.wasm_bytes);
        assert!(has_dylink, "{file} missing dylink.0");
        assert!(non_empty, "{file} missing code");
        assert!(exports.contains(&"kalpa_module_init".to_owned()));
        assert!(exports.contains(&"__wasm_apply_data_relocs".to_owned()));
        validate_with_node_v8(file, &wasm.wasm_bytes);
        validated_disk += 1;
    }
    assert_eq!(
        validated_disk, 28,
        "expected all 28 canonical scripts compiled & validated to WASM, got {validated_disk}"
    );
}

fn run_wasm_module_in_node(label: &str, wasm_bytes: &[u8]) -> Result<String, String> {
    let tmp_wasm = std::env::temp_dir().join(format!(
        "kalpa_exec_{}_{}.wasm",
        std::process::id(),
        label.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    std::fs::write(&tmp_wasm, wasm_bytes).expect("write temp wasm");

    let js = r#"
const fs = require("fs");
const wasmBytes = fs.readFileSync(process.argv[1]);

const mem = new WebAssembly.Memory({ initial: 16 });
const tbl = new WebAssembly.Table({ initial: 64, element: "anyfunc" });
const memBase = new WebAssembly.Global({ value: "i32", mutable: false }, 0x10000);
const tblBase = new WebAssembly.Global({ value: "i32", mutable: false }, 16);
const sp = new WebAssembly.Global({ value: "i32", mutable: true }, 0x8000);

const dv = () => new DataView(mem.buffer);
const readStr = (ptr, len) => Buffer.from(mem.buffer, ptr, len).toString("utf8");

let nextHandle = 1;
const registeredSystems = [];
const logs = [];
const cmdFlushes = [];
let dirtyMaskSeen = 0n;

let nextSlabPtr = 0x3000;
const counterPtr = 0x2000;
const cmdBufPtr = 0x2100;
dv().setUint32(cmdBufPtr + 0, nextSlabPtr, true);
dv().setUint32(cmdBufPtr + 4, 0, true);
dv().setUint32(cmdBufPtr + 8, 4096, true);

const entPtr = 0x2200;
const spinColPtr = 0x2220;
const chgTicksPtr = 0x2240;
const colViewPtr = 0x2260;
const chunkViewPtr = 0x2280;
const sysCtxPtr = 0x2400;

dv().setBigUint64(entPtr + 0, 1n, true);
dv().setBigUint64(entPtr + 8, 2n, true);
dv().setFloat32(spinColPtr + 0, 2.0, true);
dv().setFloat32(spinColPtr + 4, 4.0, true);

dv().setUint32(colViewPtr + 0, spinColPtr, true);
dv().setUint32(colViewPtr + 4, 0, true);
dv().setUint32(colViewPtr + 8, chgTicksPtr, true);
dv().setUint32(colViewPtr + 12, 4, true);
dv().setUint32(colViewPtr + 16, 0x3, true);

dv().setUint32(chunkViewPtr + 0, sysCtxPtr, true);
dv().setUint32(chunkViewPtr + 4, entPtr, true);
dv().setUint32(chunkViewPtr + 8, colViewPtr, true);
dv().setUint32(chunkViewPtr + 12, cmdBufPtr, true);
dv().setUint32(chunkViewPtr + 16, 2, true);
dv().setUint32(chunkViewPtr + 20, 1, true);
dv().setUint32(chunkViewPtr + 24, 0, true);
dv().setUint32(chunkViewPtr + 28, 1, true);

const hostSlots = {
  s0: (_ctx, mdPtr) => {
    const view = dv();
    const sysPtr = view.getUint32(mdPtr + 32, true);
    const sysCount = view.getUint32(mdPtr + 36, true);
    for (let i = 0; i < sysCount; i++) {
      const base = sysPtr + i * 76;
      const name = readStr(view.getUint32(base + 0, true), view.getUint32(base + 4, true));
      const entryIdx = view.getUint32(base + 40, true);
      registeredSystems.push({ name, entryIdx });
    }
    return 0;
  },
  s1: (_ctx, _kind, _namePtr, _hash, outPtr) => {
    dv().setUint32(outPtr, nextHandle++, true);
    return 0;
  },
  s2: (_sysCtx, _qIdx, _mode, cbIdx, userData) => {
    const fn = tbl.get(cbIdx);
    dirtyMaskSeen = fn(chunkViewPtr, userData);
    return 0;
  },
  s3: () => 2,
  s4: (_sysCtx, _resIdx, _isMut) => counterPtr,
  s5: () => 0,
  s6: (_sysCtx, cbPtr, minBytes) => {
    const cur = dv().getUint32(cbPtr + 4, true);
    cmdFlushes.push({ cur, minBytes });
    if (cur > 0) {
      dv().setUint32(cbPtr + 4, 0, true);
    }
    if (minBytes > dv().getUint32(cbPtr + 8, true)) {
      nextSlabPtr += 4096;
      dv().setUint32(cbPtr + 0, nextSlabPtr, true);
      dv().setUint32(cbPtr + 8, minBytes, true);
    }
    return 0;
  },
  s7: () => 0,
  s8: () => 0,
  s9: () => {},
  s10: () => 2,
  s11: () => 2,
  s12: (_hostCtx, level, tgtPtr, msgPtr) => {
    const view = dv();
    const msg = readStr(view.getUint32(msgPtr + 0, true), view.getUint32(msgPtr + 4, true));
    const tgt = readStr(view.getUint32(tgtPtr + 0, true), view.getUint32(tgtPtr + 4, true));
    logs.push({ level, tgt, msg });
  },
};

const leb = (n) => {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
};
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
slotDefs.forEach(([name, params, res], i) => {
  typeEntries.push(0x60, params.length, ...params, res.length, ...res);
  impEntries.push(...encStr("js"), ...encStr(name), 0x00, i);
  expEntries.push(...encStr(name), 0x00, i);
});
const trampWasm = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...sec(1, [slotDefs.length, ...typeEntries]),
  ...sec(2, [slotDefs.length, ...impEntries]),
  ...sec(7, [slotDefs.length, ...expEntries]),
]);
const trampInst = new WebAssembly.Instance(new WebAssembly.Module(trampWasm), { js: hostSlots });
const hostApiPtr = 0x1000;
dv().setUint32(hostApiPtr + 0, 60, true);
dv().setUint32(hostApiPtr + 4, 1, true);
for (let i = 0; i < 13; i++) {
  tbl.set(1 + i, trampInst.exports["s" + i]);
  dv().setUint32(hostApiPtr + 8 + i * 4, 1 + i, true);
}

const env = {
  __memory_base: memBase,
  __table_base: tblBase,
  __stack_pointer: sp,
  memory: mem,
  __indirect_function_table: tbl,
  host_sinf: (x) => Math.sin(x),
  host_cosf: (x) => Math.cos(x),
  host_quat_from_euler: () => {},
};
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env });
inst.exports.__wasm_apply_data_relocs();
const initRc = inst.exports.kalpa_module_init(hostApiPtr, 0x2500, 0x2600, 0x2700);
if (initRc !== 0) throw new Error("kalpa_module_init returned " + initRc);

for (const sys of registeredSystems) {
  tbl.get(sys.entryIdx)(sysCtxPtr);
}

console.log(JSON.stringify({
  systems: registeredSystems.map((s) => s.name),
  spin0: dv().getFloat32(spinColPtr + 0, true),
  spin1: dv().getFloat32(spinColPtr + 4, true),
  dirtyMask: dirtyMaskSeen.toString(),
  counter: dv().getUint32(counterPtr, true),
  cmdFlushes,
  logs,
}));
"#;

    let mut child = std::process::Command::new("node")
        .args(["-e", js])
        .arg(&tmp_wasm)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn node wasm execution");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        if let Some(_status) = child.try_wait().expect("poll node") {
            let out = child.wait_with_output().expect("collect node output");
            let _ = std::fs::remove_file(&tmp_wasm);
            if out.status.success() {
                return Ok(String::from_utf8(out.stdout).expect("utf8 stdout"));
            }
            return Err(format!(
                "stdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(&tmp_wasm);
            return Err("node wasm execution timed out after 3s (infinite loop)".into());
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

#[test]
fn instantiate_and_execute_wasm_module_in_node() {
    let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }

    let src = r#"
module wasm_exec_test;

component Spin { speed: f32 = 1.5 }
resource Counter { value: u32 = 0 }

fn clamp_step(dt: f32, v: f32) -> f32 {
    return clamp(dt * v, 0.0, 10.0);
}

sys init {
    let mut sum = 0;
    for i in 0..4 {
        sum += i;
    }
    spawn { Spin { speed: clamp_step(2.0, 1.5) } };
    info!("init sum={}", sum);
}

sys tick(cnt: &mut Counter) {
    let safe_div = 10 / 0;
    let arr = [10, 20, 30];
    let neg_idx: i32 = -1;
    let oob_lo = arr[neg_idx];
    query(s: &mut Spin).update(|c| {
        c.s.speed += 0.5;
    });
    cnt.value += 1_u32;
    info!("tick div={} lo={} cnt={}", safe_div, oob_lo, cnt.value);
}

schedule Startup { init }
schedule Update { tick }
"#;

    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let mir = analyze(&parsed, common::standard_host_schema()).expect("analyze");
    let compiled = compile_wasm(&mir).expect("compile_wasm");

    let stdout = run_wasm_module_in_node("exec_main", &compiled.wasm_bytes)
        .unwrap_or_else(|e| panic!("node wasm execution failed:\n{e}"));
    assert!(
        stdout.contains("\"systems\":[\"init\",\"tick\"]"),
        "{stdout}"
    );
    assert!(stdout.contains("\"spin0\":2.5"), "{stdout}");
    assert!(stdout.contains("\"spin1\":4.5"), "{stdout}");
    assert!(stdout.contains("\"dirtyMask\":\"1\""), "{stdout}");
    assert!(stdout.contains("\"counter\":1"), "{stdout}");
    assert!(stdout.contains("init sum=6"), "{stdout}");
    assert!(stdout.contains("tick div=0 lo=10 cnt=1"), "{stdout}");
}

#[test]
fn wasm_continue_and_p0_p1_parity_regressions_in_node() {
    let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }

    // Covers:
    // 1. `for` loop `continue` & `break` (`wasm/emit.rs:903,910` off-by-1 depth bugs pre-merge)
    // 2. `return;` inside `.update(|c| ...)` skipping only current row (P0 #2)
    // 3. `arr[9]` clamping high OOB to `len - 1` (`30`) and `999.0 as u8 == 255` (P1 #9)
    let src = r#"
module wasm_reg_test;

component Spin { speed: f32 = 1.5 }

sys init {
    let mut sum = 0;
    for i in 0..5 {
        if i == 2 { continue; }
        if i == 4 { break; }
        sum += i;
    }
    info!("cont sum={}", sum);
}

sys tick {
    let arr = [10, 20, 30];
    let oob_hi = arr[9];
    let sat_u8 = (999.0 as u8) as i32;
    query(s: &mut Spin).update(|c| {
        if c.s.speed < 3.0 {
            return;
        }
        c.s.speed += 0.5;
    });
    info!("hi={} u8={}", oob_hi, sat_u8);
}

schedule Startup { init }
schedule Update { tick }
"#;

    let parsed = parse(src);
    assert!(parsed.diagnostics.is_empty());
    let mir = analyze(&parsed, common::standard_host_schema()).expect("analyze");
    let compiled = compile_wasm(&mir).expect("compile_wasm");

    let stdout = run_wasm_module_in_node("exec_regressions", &compiled.wasm_bytes)
        .unwrap_or_else(|e| panic!("node wasm regression execution failed:\n{e}"));
    assert!(stdout.contains("cont sum=4"), "{stdout}");
    assert!(stdout.contains("\"spin0\":2"), "{stdout}");
    assert!(stdout.contains("\"spin1\":4.5"), "{stdout}");
    assert!(stdout.contains("hi=30 u8=255"), "{stdout}");
}

#[test]
fn wasm_lexical_locals_scoping_adv8_for_match_and_exprs_in_node() {
    let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }

    let src = r#"
module wasm_lexical_scoping;

component Spin { speed: f32 = 1.5 }

sys test_scoping {
    // Adv8_a0: init a = 0 -> else { let r = 2; } -> a=2, r=0
    let mut a0: i32 = 0;
    let mut r0: i32 = 0;
    if a0 > 0 {
        r0 = 1;
    } else {
        let r0: i32 = 2;
        a0 = r0;
    }
    info!("a0={} r0={}", a0, r0);

    // Adv8_a1: init a = 1 -> then { r = 1; } -> a=1, r=1
    let mut a1: i32 = 1;
    let mut r1: i32 = 0;
    if a1 > 0 {
        r1 = 1;
    } else {
        let r1: i32 = 2;
        a1 = r1;
    }
    info!("a1={} r1={}", a1, r1);

    // for_shadow
    let mut rf: i32 = 5;
    let mut af: i32 = 0;
    for _i in 0..1 {
        let rf: i32 = 99;
        af = rf;
    }
    info!("for={}/{}", af, rf);

    // match_shadow
    let mut rm: i32 = 5;
    let mut am: i32 = 0;
    match am {
        0 => {
            let rm: i32 = 99;
            am = rm;
        }
        _ => {}
    }
    info!("match={}/{}", am, rm);

    // if_expr + match_expr shadow
    let mut re: i32 = 5;
    let x = if am == 99 {
        let re: i32 = 12;
        re
    } else {
        let re: i32 = 77;
        re
    };
    let y = match re {
        5 => {
            let re: i32 = 34;
            re
        }
        _ => 0,
    };
    info!("expr={}/{}/{}", x, y, re);

    // let...else shadow
    let mut rl: i32 = 5;
    let mut al: i32 = 0;
    let opt: Option<i32> = None;
    for _i in 0..1 {
        let Some(v) = opt else {
            let rl: i32 = 77;
            al = rl;
            break;
        };
        al = v;
    }
    info!("letelse={}/{}", al, rl);

    // .update closure shadow
    let mut rq: i32 = 5;
    query(s: &mut Spin).update(|(s)| {
        let _s = s.speed;
        let rq: i32 = 88;
        s.speed = rq as f32;
    });
    info!("foreach={}", rq);
    let _touch = (rf, rm, re, rl, rq);
}

schedule Update { test_scoping }
"#;

    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let mir = analyze(&parsed, common::standard_host_schema()).expect("analyze");
    let compiled = compile_wasm(&mir).expect("compile_wasm");

    let stdout = run_wasm_module_in_node("exec_lexical_scoping", &compiled.wasm_bytes)
        .unwrap_or_else(|e| panic!("node wasm lexical scoping failed:\n{e}"));
    assert!(stdout.contains("a0=2 r0=0"), "{stdout}");
    assert!(stdout.contains("a1=1 r1=1"), "{stdout}");
    assert!(stdout.contains("for=99/5"), "{stdout}");
    assert!(stdout.contains("match=99/5"), "{stdout}");
    assert!(stdout.contains("expr=12/34/5"), "{stdout}");
    assert!(stdout.contains("letelse=77/5"), "{stdout}");
    assert!(stdout.contains("\"spin0\":88"), "{stdout}");
    assert!(stdout.contains("foreach=5"), "{stdout}");
}

#[test]
fn wasm_tier5_outer_scalar_capture_writeback_and_coliseum_in_node() {
    // 1. Verify `stress_compiler_mega.kratu` compiles cleanly to Wasm and passes V8 WebAssembly.Module validation.
    let mega_src = include_str!(
        "../../../examples/sandbox/assets/scripts/stress/stress_compiler_mega.kratu"
    );
    let mega_parsed = parse(mega_src);
    assert!(
        !mega_parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "stress_compiler_mega.kratu parse errors: {:?}",
        mega_parsed.diagnostics
    );
    let mega_mir = analyze(&mega_parsed, &kratu::standard_host_schema()).expect("mega analyze");
    let mega_wasm = compile_wasm(&mega_mir).expect("mega compile_wasm");
    let (_sec, mega_exports, has_dylink, non_empty) = parse_wasm_sections(&mega_wasm.wasm_bytes);
    assert!(has_dylink && non_empty);
    assert!(mega_exports.contains(&"kalpa_module_init".to_owned()));
    validate_with_node_v8("mega_tier5", &mega_wasm.wasm_bytes);

    let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }

    // 2. Execute outer scalar capture mutations (`+=`, `=`, nested `if`, early `return;` row skip,
    //    and chained query reuse) in Node V8 against the 13-slot host ABI harness.
    let src = r#"
module wasm_tier5_cap;

component Spin { speed: f32 = 1.5 }
resource Counter { value: u32 = 0 }

sys run_cap(cnt_res: &mut Counter) {
    let mut total: f32 = 0.0;
    let mut cnt: u32 = 0_u32;
    let mut hits64: i64 = 0_i64;
    let mut flag: bool = false;
    query(s: &mut Spin).update(|(s,)| {
        total += s.speed;
        cnt += 1_u32;
        if s.speed > 1.0 {
            hits64 += 10_i64;
            flag = true;
        }
        s.speed += 1.0;
    });

    let mut extra: f32 = 0.0;
    query(s: &Spin).for_each(|(s,)| {
        if s.speed < 4.0 {
            return;
        }
        extra += s.speed;
        total += s.speed;
    });

    cnt_res.value = cnt;
    info!("cap total={} cnt={} hits64={} extra={} flag={}", total, cnt, hits64, extra, flag);
}

schedule Update { run_cap }
"#;
    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let mir = analyze(&parsed, common::standard_host_schema()).expect("analyze");
    let compiled = compile_wasm(&mir).expect("compile_wasm");

    let stdout = run_wasm_module_in_node("tier5_scalar_cap", &compiled.wasm_bytes)
        .unwrap_or_else(|e| panic!("node wasm scalar capture execution failed:\n{e}"));
    // Input rows: [2.0, 4.0] -> mutated to [3.0, 5.0]; total = 2 + 4 + 5 = 11, cnt = 2, hits64 = 20, extra = 5, flag = true
    assert!(stdout.contains("\"spin0\":3"), "{stdout}");
    assert!(stdout.contains("\"spin1\":5"), "{stdout}");
    assert!(stdout.contains("\"counter\":2"), "{stdout}");
    assert!(
        stdout.contains("cap total=11.000 cnt=2 hits64=20 extra=5.000 flag=true"),
        "{stdout}"
    );
}
