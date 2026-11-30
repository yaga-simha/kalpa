//! WebAssembly 2.0 (`wasm32`) compilation pipeline for Kratu MIR modules (`#![forbid(unsafe_code)]`).
//!
//! Emits a standalone dynamic WebAssembly module linked against the host's shared `env.memory`,
//! `env.__indirect_function_table`, `env.__memory_base`, `env.__table_base`, and
//! `env.__stack_pointer` (`dylink.0` convention), exposing `kalpa_module_init` and
//! `__wasm_apply_data_relocs` alongside every system, observer, and Slot 2 chunk callback.

pub(crate) mod data;
pub(crate) mod emit;
pub(crate) mod encode;

use std::collections::HashMap;

use crate::backend_types::{
    CompiledKratuWasm, HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, JIT_LOOP_FUEL,
    KratuError, KratuModuleMeta,
};
use crate::mir::{MirModule, MirType};

use self::data::WasmModuleData;
use self::emit::{
    CommonTypes, FuelMode, FuncEmit, LocalBinding, NUM_IMPORT_FUNCS, build_module_init_func,
    build_reloc_func, wasm_scalar_type, wasm_val_type,
};
use self::encode::{ValType, WasmImport, WasmModuleBuilder};

/// Compiles an analyzed [`MirModule`] into a dynamic WebAssembly 2.0 byte image targeting
/// Bevy `wasm32-unknown-unknown` shared memory and indirect function table (`dylink.0`).
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn compile_wasm(mir: &MirModule) -> Result<CompiledKratuWasm, KratuError> {
    let mut builder = WasmModuleBuilder {
        elem_table_base_global: 1,
        data_mem_base_global: 0,
        ..WasmModuleBuilder::default()
    };
    let types = CommonTypes::new(&mut builder);

    builder.imports.push(WasmImport::Global {
        module: "env".into(),
        name: "__memory_base".into(),
        val_type: ValType::I32,
        mutable: false,
    });
    builder.imports.push(WasmImport::Global {
        module: "env".into(),
        name: "__table_base".into(),
        val_type: ValType::I32,
        mutable: false,
    });
    builder.imports.push(WasmImport::Global {
        module: "env".into(),
        name: "__stack_pointer".into(),
        val_type: ValType::I32,
        mutable: true,
    });
    builder.imports.push(WasmImport::Memory {
        module: "env".into(),
        name: "memory".into(),
        min_pages: 1,
    });
    builder.imports.push(WasmImport::Table {
        module: "env".into(),
        name: "__indirect_function_table".into(),
        min_elems: 0,
    });
    builder.imports.push(WasmImport::Func {
        module: "env".into(),
        name: HOST_SINF_SYM.into(),
        type_idx: types.ty_sin_cos,
    });
    builder.imports.push(WasmImport::Func {
        module: "env".into(),
        name: HOST_COSF_SYM.into(),
        type_idx: types.ty_sin_cos,
    });
    builder.imports.push(WasmImport::Func {
        module: "env".into(),
        name: HOST_QUAT_FROM_EULER_SYM.into(),
        type_idx: types.ty_quat_euler,
    });

    let reloc_fidx = NUM_IMPORT_FUNCS;
    let init_fidx = NUM_IMPORT_FUNCS + 1;
    builder.func_type_indices.push(types.ty_void);
    builder.codes.push(Vec::new());
    builder.func_type_indices.push(types.ty_init);
    builder.codes.push(Vec::new());
    builder
        .exports
        .push(("__wasm_apply_data_relocs".into(), 0x00, reloc_fidx));
    builder
        .exports
        .push(("kalpa_module_init".into(), 0x00, init_fidx));

    let mut helper_func_indices = Vec::with_capacity(mir.helper_fns.len());
    for h in &mir.helper_fns {
        let uses_out_ptr = h.ret != MirType::Unit && wasm_scalar_type(&h.ret).is_none();
        let mut params: Vec<ValType> = h.params.iter().map(|(_, t)| wasm_val_type(t)).collect();
        if uses_out_ptr {
            params.push(ValType::I32);
        }
        // Trailing `fuel_ptr: *mut u32` shared from caller `sys`/`obs` stack frame.
        params.push(ValType::I32);
        let results: Vec<ValType> = if uses_out_ptr {
            Vec::new()
        } else {
            wasm_scalar_type(&h.ret).into_iter().collect()
        };
        let tidx = builder.intern_type(&params, &results);
        let fidx = NUM_IMPORT_FUNCS + builder.func_type_indices.len() as u32;
        builder.func_type_indices.push(tidx);
        builder.codes.push(Vec::new());
        helper_func_indices.push(fidx);
    }

    let mut sys_table_indices = Vec::with_capacity(mir.systems.len());
    let mut sys_func_indices = Vec::with_capacity(mir.systems.len());
    for _ in &mir.systems {
        let fidx = NUM_IMPORT_FUNCS + builder.func_type_indices.len() as u32;
        builder.func_type_indices.push(types.ty_sys);
        builder.codes.push(Vec::new());
        sys_table_indices.push(builder.elem_func_indices.len() as u32);
        builder.elem_func_indices.push(fidx);
        sys_func_indices.push(fidx);
    }

    let sched_entries: Vec<_> = mir.schedules.iter().filter(|s| !s.is_extern_sys).collect();
    let mut when_table_indices = Vec::with_capacity(sched_entries.len());
    let mut when_func_indices = Vec::with_capacity(sched_entries.len());
    for se in &sched_entries {
        if se.when_cond.is_some() {
            let fidx = NUM_IMPORT_FUNCS + builder.func_type_indices.len() as u32;
            builder.func_type_indices.push(types.ty_sys);
            builder.codes.push(Vec::new());
            when_table_indices.push(Some(builder.elem_func_indices.len() as u32));
            builder.elem_func_indices.push(fidx);
            when_func_indices.push(Some(fidx));
        } else {
            when_table_indices.push(None);
            when_func_indices.push(None);
        }
    }

    let mut obs_table_indices = Vec::with_capacity(mir.observers.len());
    let mut obs_func_indices = Vec::with_capacity(mir.observers.len());
    for _ in &mir.observers {
        let fidx = NUM_IMPORT_FUNCS + builder.func_type_indices.len() as u32;
        builder.func_type_indices.push(types.ty_obs);
        builder.codes.push(Vec::new());
        obs_table_indices.push(builder.elem_func_indices.len() as u32);
        builder.elem_func_indices.push(fidx);
        obs_func_indices.push(fidx);
    }

    let mut data = WasmModuleData::build(
        mir,
        &sys_table_indices,
        &when_table_indices,
        &obs_table_indices,
    )?;

    for (hi, h) in mir.helper_fns.iter().enumerate() {
        let uses_out_ptr = h.ret != MirType::Unit && wasm_scalar_type(&h.ret).is_none();
        let fuel_param_idx = h.params.len() as u32 + u32::from(uses_out_ptr);
        let mut fe = FuncEmit::new(
            &mut builder,
            &mut data,
            mir,
            &types,
            &helper_func_indices,
            fuel_param_idx + 1,
            -1,
            None,
            HashMap::new(),
            Some(h.ret.clone()),
            FuelMode::PtrParam {
                param_idx: fuel_param_idx,
            },
        );
        if uses_out_ptr {
            fe.helper_ret_out = Some((h.params.len() as u32, h.ret.clone()));
        }
        for (pi, (pname, pty)) in h.params.iter().enumerate() {
            let bind = if wasm_scalar_type(pty).is_some() {
                LocalBinding::Scalar {
                    local_idx: pi as u32,
                    ty: pty.clone(),
                }
            } else {
                LocalBinding::PtrLocal {
                    local_idx: pi as u32,
                }
            };
            fe.locals.insert(pname.clone(), bind);
        }
        let term = fe.emit_stmts(&h.body)?;
        if !term {
            if let Some((out_ptr, ref ret_ty)) = fe.helper_ret_out.clone() {
                let (sz, _) = ret_ty.layout();
                fe.emit_zero_mem(out_ptr, sz);
            } else if let Some(vty) = wasm_scalar_type(&h.ret) {
                match vty {
                    ValType::I32 => fe.fb.i32_const(0),
                    ValType::I64 => fe.fb.i64_const(0),
                    ValType::F32 => fe.fb.f32_const(0.0),
                    ValType::F64 => fe.fb.f64_const(0.0),
                }
            }
        }
        let code_idx = (helper_func_indices[hi] - NUM_IMPORT_FUNCS) as usize;
        builder.codes[code_idx] = fe.finalize_body();
    }

    let sys_idx_by_name: HashMap<&str, usize> = mir
        .systems
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.as_str(), i))
        .collect();
    let mut sys_unit_idx = vec![0i32; mir.systems.len()];
    let mut non_extern_sched_i = 0i32;
    for se in &mir.schedules {
        if se.is_extern_sys {
            continue;
        }
        if let Some(&s_idx) = sys_idx_by_name.get(se.system.as_str()) {
            sys_unit_idx[s_idx] = non_extern_sched_i;
        }
        non_extern_sched_i += 1;
    }

    for (si, sys) in mir.systems.iter().enumerate() {
        let plan = data.sys_plans[si].clone();
        let mut fe = FuncEmit::new_owned_fuel(
            &mut builder,
            &mut data,
            mir,
            &types,
            &helper_func_indices,
            1,
            sys_unit_idx[si],
            Some(0),
            plan.in_state_res_idx,
            None,
            None,
            sys.fuel_limit.unwrap_or(JIT_LOOP_FUEL),
        );
        let _ = fe.emit_stmts(&sys.body)?;
        let code_idx = (sys_func_indices[si] - NUM_IMPORT_FUNCS) as usize;
        builder.codes[code_idx] = fe.finalize_body();
    }

    let when_wrappers = std::mem::take(&mut data.when_wrappers);
    for w in when_wrappers {
        let fidx = when_func_indices[w.sched_idx].ok_or_else(|| {
            KratuError::Codegen("missing wasm when wrapper function index".into())
        })?;
        let cond_expr = w.cond.to_mir_expr();
        let mut fe = FuncEmit::new_owned_fuel(
            &mut builder,
            &mut data,
            mir,
            &types,
            &helper_func_indices,
            1,
            w.sched_idx as i32,
            Some(0),
            w.in_state_res_idx,
            None,
            None,
            JIT_LOOP_FUEL,
        );
        fe.eval_expr(&cond_expr)?;
        fe.push_if_void();
        fe.fb.local_get(0);
        fe.fb.call(sys_func_indices[w.target_sys_idx]);
        fe.pop_end();
        let code_idx = (fidx - NUM_IMPORT_FUNCS) as usize;
        builder.codes[code_idx] = fe.finalize_body();
    }

    for (oi, obs) in mir.observers.iter().enumerate() {
        let plan = data.obs_plans[oi].clone();
        let mut fe = FuncEmit::new_owned_fuel(
            &mut builder,
            &mut data,
            mir,
            &types,
            &helper_func_indices,
            4,
            oi as i32,
            Some(0),
            plan.in_state_res_idx,
            None,
            None,
            obs.fuel_limit.unwrap_or(JIT_LOOP_FUEL),
        );
        fe.emit_observer_body(obs.kind, &obs.event_ty, &obs.body)?;
        let code_idx = (obs_func_indices[oi] - NUM_IMPORT_FUNCS) as usize;
        builder.codes[code_idx] = fe.finalize_body();
    }

    let init_code = build_module_init_func(&data, &types);
    let reloc_flag_off = data.reloc_flag_off;
    let (packed, _) = data.pack();
    let reloc_code = build_reloc_func(reloc_flag_off, &packed.data_relocs, &packed.table_relocs);

    builder.codes[0] = reloc_code;
    builder.codes[1] = init_code;
    let data_size = packed.data_bytes.len() as u32;
    let table_size = builder.elem_func_indices.len() as u32;
    builder.dylink_mem_size = data_size;
    builder.dylink_table_size = table_size;
    builder.data_bytes = packed.data_bytes;

    let wasm_bytes = builder.finish();
    Ok(CompiledKratuWasm {
        wasm_bytes,
        data_size,
        table_size,
        metadata: KratuModuleMeta {
            name: mir.name.clone(),
            imports: mir.imports.clone(),
            component_hashes: mir
                .components
                .iter()
                .map(|c| (c.name.clone(), c.schema_hash))
                .collect(),
            resource_hashes: mir
                .resources
                .iter()
                .map(|r| (r.name.clone(), r.schema_hash))
                .collect(),
            system_names: mir.systems.iter().map(|s| s.name.clone()).collect(),
            observer_names: mir.observers.iter().map(|o| o.name.clone()).collect(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Severity, analyze, parse, standard_host_schema};

    fn run_wasm_in_node(label: &str, src: &str, js_setup_and_run: &str) -> String {
        let parsed = parse(src);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error),
            "{label} parse errors: {:?}",
            parsed.diagnostics
        );
        let schema = standard_host_schema();
        let mir = analyze(&parsed, &schema).unwrap_or_else(|e| panic!("{label} analyze: {e:?}"));
        run_mir_wasm_in_node(label, &mir, js_setup_and_run)
    }

    fn run_mir_wasm_in_node(label: &str, mir: &MirModule, js_setup_and_run: &str) -> String {
        let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
            return String::new();
        };
        if !ver.status.success() {
            return String::new();
        }
        let compiled = compile_wasm(mir).unwrap_or_else(|e| panic!("{label} compile_wasm: {e}"));

        let pid = std::process::id();
        let safe = label.replace(|c: char| !c.is_ascii_alphanumeric(), "_");
        let wasm_path = std::env::temp_dir().join(format!("kalpa_exec_{pid}_{safe}.wasm"));
        let js_path = std::env::temp_dir().join(format!("kalpa_exec_{pid}_{safe}.js"));
        std::fs::write(&wasm_path, &compiled.wasm_bytes).expect("write temp wasm");

        let harness = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[2]);
const memory = new WebAssembly.Memory({ initial: 64 });
const table = new WebAssembly.Table({ initial: 256, element: 'anyfunc' });
const memBase = 1024 * 1024;
const tableBase = 32;
const sp = new WebAssembly.Global({ value: 'i32', mutable: true }, 512 * 1024);
const dv = new DataView(memory.buffer);
const u8 = new Uint8Array(memory.buffer);
const utf8Fatal = new TextDecoder('utf-8', { fatal: true });

let heapPtr = memBase + 256 * 1024;
function alloc(sz, align = 16) {
  heapPtr = (heapPtr + align - 1) & ~(align - 1);
  const p = heapPtr;
  heapPtr += sz;
  return p;
}

const logs = [];
const systems = [];
const cmds = [];
let nextHandle = 1;
let chunkRunner = null;

function readStrView(svPtr) {
  const p = dv.getUint32(svPtr, true);
  const l = dv.getUint32(svPtr + 4, true);
  return utf8Fatal.decode(u8.slice(p, p + l));
}

// Build a tiny helper Wasm module exporting host ABI functions to put in table slots 1..13.
const hostWasm = new WebAssembly.Module(bytes);
// Wrap JS callbacks using WebAssembly.Function if available or indirect JS dispatch?
// Node doesn't expose WebAssembly.Function by default, so we import JS funcs into a tiny Wasm trampoline!
"#;

        // Wait: in Node.js without --experimental-wasm-type-reflection, `table.set(idx, fn)`
        // requires a WebAssembly function! We can generate a 100-byte Wasm trampoline module
        // that imports our JS host functions and exports them for `table.set(...)`!
        let mut tramp = WasmModuleBuilder::default();
        let mut host_fn_types = Vec::new();
        {
            let ct = CommonTypes::new(&mut tramp);
            host_fn_types.push(("slot0", ct.ty_slot0));
            host_fn_types.push(("slot1", ct.ty_slot1));
            host_fn_types.push(("slot2", ct.ty_slot2));
            host_fn_types.push(("slot4", ct.ty_slot4));
            host_fn_types.push(("slot5", ct.ty_slot5));
            host_fn_types.push(("slot6", ct.ty_slot6));
            host_fn_types.push(("slot12", ct.ty_slot12));
        }
        for (i, (name, tidx)) in host_fn_types.iter().enumerate() {
            tramp.imports.push(WasmImport::Func {
                module: "h".into(),
                name: (*name).into(),
                type_idx: *tidx,
            });
            tramp.exports.push(((*name).into(), 0x00, i as u32));
        }
        let tramp_bytes = tramp.finish();
        let tramp_path = std::env::temp_dir().join(format!("kalpa_tramp_{pid}_{safe}.wasm"));
        std::fs::write(&tramp_path, &tramp_bytes).expect("write tramp wasm");

        let full_js = format!(
            r#"{harness}
const trampMod = new WebAssembly.Module(fs.readFileSync(process.argv[3]));
const trampInst = new WebAssembly.Instance(trampMod, {{
  h: {{
    slot0: (loadCtx, mdPtr) => {{
      const sysPtr = dv.getUint32(mdPtr + 32, true);
      const sysCnt = dv.getUint32(mdPtr + 36, true);
      for (let i = 0; i < sysCnt; i++) {{
        const entryOff = sysPtr + i * 76;
        const name = readStrView(entryOff);
        const fnIdx = dv.getUint32(entryOff + 40, true);
        systems.push({{ name, fnIdx }});
      }}
      return 0;
    }},
    slot1: (hostCtx, kind, svPtr, hash, outPtr) => {{
      dv.setUint32(outPtr, nextHandle++, true);
      return 0;
    }},
    slot2: (sysCtx, qIdx, flags, cbIdx, udPtr) => {{
      if (chunkRunner) {{
        chunkRunner(qIdx, flags, cbIdx, udPtr);
      }}
      return 0;
    }},
    slot4: (sysCtx, resIdx, isMut) => 0,
    slot5: (sysCtx, qIdx, ent, termIdx, isMut) => 0,
    slot6: (sysCtx, cbPtr, needed) => {{
      const curPtr = dv.getUint32(cbPtr, true);
      const cursor = dv.getUint32(cbPtr + 4, true);
      const cap = dv.getUint32(cbPtr + 8, true);
      if (needed === 0) {{
        if (curPtr !== 0 && cursor > 0) {{
          cmds.push({{ ptr: curPtr, len: cursor }});
        }}
        dv.setUint32(cbPtr + 4, 0, true);
        return 0;
      }}
      if (curPtr === 0 || cap - cursor < needed) {{
        if (needed > 1024 * 1024) {{
          dv.setUint32(cbPtr, 0, true);
          return 0;
        }}
        const newCap = Math.max(needed * 2, 4096);
        const newPtr = alloc(newCap, 16);
        if (curPtr !== 0 && cursor > 0) {{
          u8.copyWithin(newPtr, curPtr, curPtr + cursor);
        }}
        dv.setUint32(cbPtr, newPtr, true);
        dv.setUint32(cbPtr + 8, newCap, true);
      }}
      return 0;
    }},
    slot12: (hostCtx, level, tgtSv, msgSv) => {{
      logs.push({{ level, msg: readStrView(msgSv) }});
    }},
  }}
}});

table.set(1, trampInst.exports.slot0);
table.set(2, trampInst.exports.slot1);
table.set(3, trampInst.exports.slot2);
table.set(5, trampInst.exports.slot4);
table.set(6, trampInst.exports.slot5);
table.set(7, trampInst.exports.slot6);
table.set(13, trampInst.exports.slot12);

const apiPtr = alloc(64, 8);
dv.setUint32(apiPtr, 60, true);
dv.setUint32(apiPtr + 4, 1, true);
dv.setUint32(apiPtr + 8 + 0 * 4, 1, true);
dv.setUint32(apiPtr + 8 + 1 * 4, 2, true);
dv.setUint32(apiPtr + 8 + 2 * 4, 3, true);
dv.setUint32(apiPtr + 8 + 4 * 4, 5, true);
dv.setUint32(apiPtr + 8 + 5 * 4, 6, true);
dv.setUint32(apiPtr + 8 + 6 * 4, 7, true);
dv.setUint32(apiPtr + 8 + 12 * 4, 13, true);

const inst = new WebAssembly.Instance(hostWasm, {{
  env: {{
    __memory_base: memBase,
    __table_base: tableBase,
    __stack_pointer: sp,
    memory,
    __indirect_function_table: table,
    host_sinf: Math.sin,
    host_cosf: Math.cos,
    host_quat_from_euler: (x, y, z, out) => {{
      dv.setFloat32(out, 0, true);
      dv.setFloat32(out + 4, 0, true);
      dv.setFloat32(out + 8, 0, true);
      dv.setFloat32(out + 12, 1, true);
    }},
  }}
}});
inst.exports.__wasm_apply_data_relocs();
const initRes = inst.exports.kalpa_module_init(apiPtr, 1, 1, 1);
if (initRes !== 0) throw new Error('kalpa_module_init failed: ' + initRes);

function runSys(name) {{
  const s = systems.find(x => x.name === name);
  if (!s) throw new Error('missing system ' + name);
  table.get(s.fnIdx)(1);
}}

{js_setup_and_run}
"#
        );
        std::fs::write(&js_path, &full_js).expect("write js");
        let out = std::process::Command::new("node")
            .arg(&js_path)
            .arg(&wasm_path)
            .arg(&tramp_path)
            .output()
            .expect("run node");
        let _ = std::fs::remove_file(&wasm_path);
        let _ = std::fs::remove_file(&js_path);
        let _ = std::fs::remove_file(&tramp_path);
        assert!(
            out.status.success(),
            "Node Wasm execution failed for `{label}`:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    #[test]
    fn wasm_exec_p0_fuel_sharing_and_chunk_return_and_for_continue_break() {
        let src = r#"
            module p0_test;
            component Health { val: f32 = 0.0, }

            fn burn() -> u32 {
                let mut acc: u32 = 0;
                for i in 0..(acc + 65536) {
                    acc += 1;
                }
                return acc;
            }

            sys test_helper_fuel {
                let mut outer_runs: u32 = 0;
                let mut total_inner: u32 = 0;
                for j in 0..(outer_runs + 65536) {
                    outer_runs += 1;
                    total_inner += burn();
                }
                info!("outer={} inner={}", outer_runs, total_inner);
            }

            sys test_chunk_return_and_seq_fuel {
                let matched = query(hp: &mut Health).update(|c| {
                    if c.hp.val >= 100.0 {
                        return;
                    }
                    c.hp.val += 1.0;
                });
                info!("matched={}", matched);
            }

            sys test_seq_chunk_fuel_sharing {
                let mut outer_runs: u32 = 0;
                for j in 0..(outer_runs + 65536) {
                    outer_runs += 1;
                    query(hp: &mut Health).for_each(|c| {
                        let mut acc: u32 = 0;
                        for k in 0..(acc + 65536) {
                            acc += 1;
                        }
                        c.hp.val = acc as f32;
                    });
                }
                info!("seq_outer={}", outer_runs);
            }

            @par sys test_par_fuel_cap {
                let mut pre: u32 = 0;
                for j in 0..(pre + 65530) {}
                query(hp: &mut Health).for_each(|c| {
                    let mut inner: u32 = 0;
                    for k in 0..(inner + 65536) {
                        inner += 1;
                    }
                    c.hp.val = inner as f32;
                });
            }

            sys test_continue_break {
                let mut sum: i32 = 0;
                for i in 0..10 {
                    if i == 2 { continue; }
                    if i == 5 { break; }
                    sum += i;
                }
                info!("sum={}", sum);
            }

            schedule Update { test_helper_fuel, test_chunk_return_and_seq_fuel, test_seq_chunk_fuel_sharing, test_par_fuel_cap, test_continue_break }
        "#;

        let stdout = run_wasm_in_node(
            "p0_exec",
            src,
            r#"
// 1. Helper fuel sharing
runSys('test_helper_fuel');
if (!logs.some(l => l.msg === 'loop fuel exhausted')) throw new Error('expected fuel log: ' + JSON.stringify(logs));
if (!logs.some(l => l.msg === 'outer=1 inner=65535')) throw new Error('expected outer=1 inner=65535: ' + JSON.stringify(logs));

// 2. Chunk return; skips only current row, keeps counting matched & updates later rows
logs.length = 0;
const colPtr = alloc(20, 4);
const valsPtr = alloc(12, 4);
const cticksPtr = alloc(12, 4);
dv.setFloat32(valsPtr + 0, 150.0, true);
dv.setFloat32(valsPtr + 4, 50.0, true);
dv.setFloat32(valsPtr + 8, 80.0, true);
dv.setUint32(cticksPtr + 0, 1, true);
dv.setUint32(cticksPtr + 4, 1, true);
dv.setUint32(cticksPtr + 8, 1, true);
dv.setUint32(colPtr + 0, valsPtr, true);
dv.setUint32(colPtr + 8, cticksPtr, true);
dv.setUint32(colPtr + 12, 4, true); // stride
const chunkPtr = alloc(32, 4);
dv.setUint32(chunkPtr + 0, 1, true); // sys_ctx
dv.setUint32(chunkPtr + 8, colPtr, true);
dv.setUint32(chunkPtr + 16, 3, true); // len = 3
dv.setUint32(chunkPtr + 24, 2, true); // last_run_tick
dv.setUint32(chunkPtr + 28, 7, true); // this_run_tick

let lastDirty = -1n;
chunkRunner = (qIdx, flags, cbIdx, udPtr) => {
  lastDirty = table.get(cbIdx)(chunkPtr, udPtr);
};
runSys('test_chunk_return_and_seq_fuel');
if (!logs.some(l => l.msg === 'matched=3')) throw new Error('expected matched=3, got: ' + JSON.stringify(logs));
if (dv.getFloat32(valsPtr + 0, true) !== 150.0) throw new Error('row 0 modified');
if (dv.getFloat32(valsPtr + 4, true) !== 51.0) throw new Error('row 1 not modified');
if (dv.getFloat32(valsPtr + 8, true) !== 81.0) throw new Error('row 2 not modified');
if (dv.getUint32(cticksPtr + 0, true) !== 1) throw new Error('row 0 tick dirtied on return');
if (dv.getUint32(cticksPtr + 4, true) !== 7 || dv.getUint32(cticksPtr + 8, true) !== 7) throw new Error('row 1/2 tick not updated');

// 3. Sequential chunk fuel sharing across outer loop & chunk_cb
logs.length = 0;
dv.setUint32(chunkPtr + 16, 1, true);
runSys('test_seq_chunk_fuel_sharing');
if (!logs.some(l => l.msg === 'loop fuel exhausted')) throw new Error('expected seq chunk fuel log: ' + JSON.stringify(logs));
if (!logs.some(l => l.msg === 'seq_outer=1')) throw new Error('expected seq_outer=1: ' + JSON.stringify(logs));

// 4. @par fuel cap (65536 - 65530 = 6 left)
logs.length = 0;
dv.setUint32(chunkPtr + 16, 1, true);
runSys('test_par_fuel_cap');
if (dv.getFloat32(valsPtr + 0, true) !== 6.0) throw new Error('expected @par fuel capped at 6, got ' + dv.getFloat32(valsPtr + 0, true));

// 4. continue & break
logs.length = 0;
runSys('test_continue_break');
if (!logs.some(l => l.msg === 'sum=8')) throw new Error('expected sum=8 (0+1+3+4), got: ' + JSON.stringify(logs));
console.log('P0_OK');
"#,
        );
        if !stdout.is_empty() {
            assert!(stdout.contains("P0_OK"), "stdout: {stdout}");
        }
    }

    #[test]
    fn wasm_exec_p1_parity_casts_ints_bounds_optwrite_inlinestr_logging_spawnbatch() {
        let src = r#"
            module p1_test;
            component OptComp { x: f32 = 0.0, }
            component BigComp { data: [u8; 65536] = [0_u8; 65536], }
            component TagComp {}
            enum Mode { Alpha, Beta }

            sys test_opt_write_absent {
                query(o: ?&mut OptComp).update(|c| {
                    if let Some(opt) = c.o {
                        opt.x = 42.0;
                    }
                });
            }

            sys test_casts_and_ints {
                let c1 = 999.0_f32 as u8;
                let c2 = (-5.0_f32) as u8;
                let c3 = 99999.0_f64 as i16;
                let c4 = (-99999.0_f64) as i16;
                let c5 = (-1_i8) as u16;
                let c6 = 300_i32 as u8;
                let c7 = 42_i32 != 0;
                let c8 = 0_i32 != 0;
                let a1 = 127_i8 + 1_i8;
                let a2 = (-128_i8) / (-1_i8);
                let a3 = (-128_i8) % (-1_i8);
                let a4 = -(-128_i8);
                let a5 = 1_u8 << 8_u8;
                let a6 = (-128_i8) >> 8_i8;
                info!("casts={} {} {} {} {} {} {} {}", c1, c2, c3, c4, c5, c6, c7, c8);
                info!("ints={} {} {} {} {} {}", a1, a2, a3, a4, a5, a6);
            }

            sys test_bounds_and_str_and_log {
                let arr: [i32; 3] = [10, 20, 30];
                let r_hi = arr[0x1_0000_0001_u64];
                let r_neg = arr[-5_i64];
                let mut s: InlineStr<64> = "hi";
                let eq1 = s == "hi";
                let len1 = s.len();
                let v = vec3(1.5, -2.25, 0.0);
                let m = Mode::Beta;
                let inf_v = 1.0 / 0.0;
                let big_v = -1e20;
                let rnd_v = 1.9999;
                info!("b={} {} eq={} l={}", r_hi, r_neg, eq1, len1);
                info!("fmt={} {} {} {} {}", v, m, inf_v, big_v, rnd_v);
                // 510 'a' + 4-byte crab emoji = 514 B formatted via stack log -> truncates cleanly to 510 B valid UTF-8
                let crab: InlineStr<8> = "🦀";
                info!("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa{}", crab);
                let big_arr = [7_u8; 65536];
                info!("big65535={}", big_arr[65535]);
            }

            sys test_spawn_batch {
                spawn_batch(0_u32..3_u32, |i| {
                    TagComp {},
                });
                spawn_batch(0_u32..65536_u32, |i| {
                    BigComp { data: [1_u8; 65536] },
                });
            }

            schedule Update { test_opt_write_absent, test_casts_and_ints, test_bounds_and_str_and_log, test_spawn_batch }
        "#;

        let stdout = run_wasm_in_node(
            "p1_exec",
            src,
            r#"
// 1. OptWrite absent column must leave dirty_mask == 0
const colPtr = alloc(20, 4);
dv.setUint32(colPtr + 0, 0, true); // null ptr (absent OptWrite)
const chunkPtr = alloc(32, 4);
dv.setUint32(chunkPtr + 0, 1, true);
dv.setUint32(chunkPtr + 8, colPtr, true);
dv.setUint32(chunkPtr + 16, 2, true);
let dm = -1n;
chunkRunner = (qIdx, flags, cbIdx, udPtr) => { dm = table.get(cbIdx)(chunkPtr, udPtr); };
runSys('test_opt_write_absent');
if (dm !== 0n) throw new Error('expected dirty_mask=0 on absent OptWrite, got ' + dm);

// 2. Casts & 8/16-bit arithmetic
logs.length = 0;
runSys('test_casts_and_ints');
if (!logs.some(l => l.msg === 'casts=255 0 32767 -32768 65535 44 true false')) {
  throw new Error('bad casts: ' + JSON.stringify(logs));
}
if (!logs.some(l => l.msg === 'ints=-128 -128 0 -128 1 -128')) {
  throw new Error('bad ints: ' + JSON.stringify(logs));
}

// 3. Bounds, InlineStr, f64/Vec3/Enum formatting, UTF-8 512B truncation, [7_u8; 65536]
logs.length = 0;
runSys('test_bounds_and_str_and_log');
if (!logs.some(l => l.msg === 'b=30 10 eq=true l=2')) {
  throw new Error('bad bounds/str: ' + JSON.stringify(logs));
}
const oobCount = logs.filter(l => l.msg === 'array index out of bounds').length;
if (oobCount !== 2) throw new Error('expected 2 oob logs (hi, neg), got ' + oobCount);
if (!logs.some(l => l.msg === 'fmt=(1.500, -2.250, 0.000) 1 inf -<large> 2.000')) {
  throw new Error('bad fmt: ' + JSON.stringify(logs));
}
if (!logs.some(l => l.msg === 'big65535=7')) {
  throw new Error('bad [7_u8; 65536]: ' + JSON.stringify(logs));
}

// 4. SpawnBatch ZST + u32 overflow clamp
logs.length = 0;
cmds.length = 0;
runSys('test_spawn_batch');
if (!logs.some(l => l.msg === 'spawn_batch byte size overflow')) {
  throw new Error('expected spawn_batch byte size overflow log, got: ' + JSON.stringify(logs));
}
console.log('P1_OK');
"#,
        );
        if !stdout.is_empty() {
            assert!(stdout.contains("P1_OK"), "stdout: {stdout}");
        }

        // Also test MIR-level edge cases (`Cast(I32 -> Bool)` and `len == 0` array LHS OOB) directly.
        use crate::mir::{MirConst, MirExpr, MirLValue, MirScheduleEntry, MirStmt, MirSystem};
        let edge_mir = MirModule {
            name: "p1_mir_edges".into(),
            systems: vec![MirSystem {
                name: "edges".into(),
                is_par: false,
                fuel_limit: None,
                params: vec![],
                queries: vec![],
                body: vec![
                    MirStmt::Let {
                        name: "b1".into(),
                        ty: MirType::Bool,
                        mutable: false,
                        expr: MirExpr::Cast {
                            expr: Box::new(MirExpr::Literal(MirConst::I32(42))),
                            from: MirType::I32,
                            to: MirType::Bool,
                        },
                    },
                    MirStmt::Let {
                        name: "b0".into(),
                        ty: MirType::Bool,
                        mutable: false,
                        expr: MirExpr::Cast {
                            expr: Box::new(MirExpr::Literal(MirConst::I32(0))),
                            from: MirType::I32,
                            to: MirType::Bool,
                        },
                    },
                    MirStmt::Let {
                        name: "empty".into(),
                        ty: MirType::Array(Box::new(MirType::I32), 0),
                        mutable: true,
                        expr: MirExpr::ConstructArray {
                            elem_ty: MirType::I32,
                            elems: vec![],
                            repeat: None,
                        },
                    },
                    MirStmt::Assign {
                        target: MirLValue::Index {
                            base: Box::new(MirLValue::Local {
                                name: "empty".into(),
                                ty: MirType::Array(Box::new(MirType::I32), 0),
                            }),
                            index: Box::new(MirExpr::Literal(MirConst::I32(0))),
                            elem_size: 4,
                            len: 0,
                            elem_ty: MirType::I32,
                        },
                        op: crate::mir::AssignOp::Assign,
                        expr: MirExpr::Literal(MirConst::I32(99)),
                    },
                    MirStmt::Log {
                        level: 2,
                        fmt: "edge={} {}".into(),
                        args: vec![
                            MirExpr::Local {
                                name: "b1".into(),
                                ty: MirType::Bool,
                            },
                            MirExpr::Local {
                                name: "b0".into(),
                                ty: MirType::Bool,
                            },
                        ],
                    },
                ],
            }],
            schedules: vec![MirScheduleEntry {
                system: "edges".into(),
                schedule: "Update".into(),
                set_name: None,
                before_set: None,
                after_set: None,
                schedule_state: None,
                when_state: None,
                when_cond: None,
                once_phase: None,
                is_extern_sys: false,
            }],
            ..MirModule::default()
        };
        let edge_out = run_mir_wasm_in_node(
            "p1_mir_edges",
            &edge_mir,
            r#"
logs.length = 0;
runSys('edges');
if (!logs.some(l => l.msg === 'array index out of bounds')) throw new Error('expected len==0 oob log: ' + JSON.stringify(logs));
if (!logs.some(l => l.msg === 'edge=true false')) throw new Error('expected edge=true false: ' + JSON.stringify(logs));
console.log('P1_EDGE_OK');
"#,
        );
        if !edge_out.is_empty() {
            assert!(edge_out.contains("P1_EDGE_OK"), "stdout: {edge_out}");
        }
    }

    #[test]
    fn wasm_exec_m1_match_opt_col_and_equality() {
        let src = r#"
            module m1_wasm_opt;
            component OptC { x: f32 = 0.0 }
            fsm Mode for entity { @default Idle, Active }

            sys check_opt() {
                query(ro: Option<&OptC>, mc: Option<&Mode>).for_each(|c| {
                    let mut match_some: i32 = 0;
                    let mut match_none: i32 = 0;
                    let mut sum: f32 = 0.0;
                    let mut paren_iflet: f32 = 0.0;
                    let mut enum_some: i32 = 0;
                    let mut enum_none: i32 = 0;
                    let mut eq_none: i32 = 0;
                    let mut ne_none: i32 = 0;
                    let mut eq_copy: i32 = 0;
                    let mut eq_some0: i32 = 0;
                    let mut enum_eq_none: i32 = 0;

                    match c.ro {
                        Some(v) => {
                            match_some += 1;
                            sum += v.x + 10.0;
                        }
                        None => {
                            match_none += 1;
                        }
                    }
                    let m_val = match c.ro {
                        Some(v) => v.x + 2.0,
                        None => 5.0,
                    };
                    if let Some(v) = (c.ro) {
                        paren_iflet += v.x + 1.0;
                    }
                    match c.mc {
                        Some(m) => {
                            enum_some += 1;
                            match m {
                                Mode::Idle => {}
                                Mode::Active => { enum_some += 10; }
                            }
                        }
                        None => {
                            enum_none += 1;
                        }
                    }
                    let copy_c = c.ro;
                    if c.ro == None { eq_none += 1; }
                    if c.ro != None { ne_none += 1; }
                    if c.ro == copy_c { eq_copy += 1; }
                    if let Some(v) = c.ro {
                        if c.ro == Some(v) { eq_some0 += 1; }
                    }
                    if c.mc == None { enum_eq_none += 1; }

                    info!(
                        "row={} {} {} {} {} {} {} {} {} {} {} {}",
                        match_some, match_none, sum, m_val, paren_iflet,
                        enum_some, enum_none, eq_none, ne_none, eq_copy, eq_some0, enum_eq_none
                    );
                });
            }

            schedule Update { check_opt }
        "#;

        let stdout = run_wasm_in_node(
            "m1_opt_match_eq",
            src,
            r#"
// Chunk 0: OptC { x: 0.0 } present (col0 != null), Mode absent (col1 == null)
const roValPtr = alloc(4, 4);
dv.setFloat32(roValPtr + 0, 0.0, true);
const cols0 = alloc(40, 4);
dv.setUint32(cols0 + 0, roValPtr, true); // col 0 ptr
dv.setUint32(cols0 + 12, 4, true); // stride 4
dv.setUint32(cols0 + 20, 0, true); // col 1 ptr = null (absent Mode)
const chunk0 = alloc(32, 4);
dv.setUint32(chunk0 + 0, 1, true);
dv.setUint32(chunk0 + 8, cols0, true);
dv.setUint32(chunk0 + 16, 1, true); // len = 1
dv.setUint32(chunk0 + 20, 2, true); // col_count = 2

// Chunk 1: OptC absent (col0 == null), Mode::Active (1_u8) present (col1 != null)
const mcValPtr = alloc(4, 1);
dv.setUint8(mcValPtr + 0, 1); // Mode::Active
const cols1 = alloc(40, 4);
dv.setUint32(cols1 + 0, 0, true); // col 0 ptr = null (absent OptC)
dv.setUint32(cols1 + 20, mcValPtr, true); // col 1 ptr
dv.setUint32(cols1 + 32, 1, true); // stride 1
const chunk1 = alloc(32, 4);
dv.setUint32(chunk1 + 0, 1, true);
dv.setUint32(chunk1 + 8, cols1, true);
dv.setUint32(chunk1 + 16, 1, true); // len = 1
dv.setUint32(chunk1 + 20, 2, true); // col_count = 2

chunkRunner = (qIdx, flags, cbIdx, udPtr) => {
  const fn = table.get(cbIdx);
  fn(chunk0, udPtr);
  fn(chunk1, udPtr);
};
logs.length = 0;
runSys('check_opt');
const exp0 = 'row=1 0 10.000 2.000 1.000 0 1 0 1 1 1 1';
const exp1 = 'row=0 1 0.000 5.000 0.000 11 0 1 0 1 0 0';
if (!logs.some(l => l.msg === exp0) || !logs.some(l => l.msg === exp1)) {
  throw new Error('expected rows [' + exp0 + ', ' + exp1 + '], got: ' + JSON.stringify(logs));
}
console.log('M1_OPT_WASM_OK');
"#,
        );
        if !stdout.is_empty() {
            assert!(stdout.contains("M1_OPT_WASM_OK"), "stdout: {stdout}");
        }
    }

    #[test]
    fn wasm_compiles_static_loop_elision_tagged_enum_wrapped_secs_and_gamepad() {
        use crate::mir::{
            InputMethodKind, MirConst, MirEnumVariant, MirExpr, MirField, MirPattern, MirResParam,
            MirResource, MirScheduleEntry, MirStmt, MirSystem,
        };
        let tagged_ty = MirType::TaggedEnum {
            name: "Mode".into(),
            size: 8,
            align: 4,
            variants: vec![
                MirEnumVariant {
                    name: "Off".into(),
                    discriminant: 0,
                    payload_offset: 0,
                    fields: vec![],
                },
                MirEnumVariant {
                    name: "Gain".into(),
                    discriminant: 1,
                    payload_offset: 4,
                    fields: vec![MirField {
                        name: "v".into(),
                        ty: MirType::F32,
                        offset: 4,
                        size: 4,
                        align: 4,
                        type_hash: 0,
                        type_tag: 0,
                        is_padding: false,
                    }],
                },
            ],
        };
        let mir = MirModule {
            name: "test::wasm_p2".into(),
            enums: vec![tagged_ty.clone()],
            resources: vec![
                MirResource {
                    name: "FrameTime".into(),
                    size: 24,
                    align: 8,
                    schema_hash: 0,
                    is_extern: true,
                    is_opaque: false,
                    readonly: true,
                    fields: vec![],
                    default_bytes: vec![0; 24],
                },
                MirResource {
                    name: "InputSnapshot".into(),
                    size: 128,
                    align: 8,
                    schema_hash: 0,
                    is_extern: true,
                    is_opaque: false,
                    readonly: true,
                    fields: vec![],
                    default_bytes: vec![0; 128],
                },
            ],
            systems: vec![MirSystem {
                name: "tick".into(),
                is_par: false,
                fuel_limit: None,
                params: vec![
                    MirResParam {
                        name: "t".into(),
                        res_name: "FrameTime".into(),
                        mutable: false,
                        is_extern: true,
                        is_opaque: false,
                        size: 24,
                        align: 8,
                        fields: vec![],
                    },
                    MirResParam {
                        name: "inp".into(),
                        res_name: "InputSnapshot".into(),
                        mutable: false,
                        is_extern: true,
                        is_opaque: false,
                        size: 128,
                        align: 8,
                        fields: vec![],
                    },
                ],
                queries: vec![],
                body: vec![
                    MirStmt::ForRange {
                        var: "i".into(),
                        start: MirExpr::Literal(MirConst::I32(0)),
                        end: MirExpr::Literal(MirConst::I32(4)),
                        inclusive: false,
                        static_trip_count: Some(4),
                        body: vec![],
                    },
                    MirStmt::Let {
                        name: "w".into(),
                        ty: MirType::F32,
                        mutable: false,
                        expr: MirExpr::FrameTimeWrappedSecs {
                            res_idx: 0,
                            period: Box::new(MirExpr::Literal(MirConst::F32(2.0))),
                        },
                    },
                    MirStmt::Let {
                        name: "st".into(),
                        ty: MirType::Vec2,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 1,
                            kind: InputMethodKind::GamepadLeftStick,
                            code: 0,
                        },
                    },
                    MirStmt::Let {
                        name: "tr".into(),
                        ty: MirType::F32,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 1,
                            kind: InputMethodKind::GamepadRightTrigger,
                            code: 0,
                        },
                    },
                    MirStmt::Let {
                        name: "bp".into(),
                        ty: MirType::Bool,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 1,
                            kind: InputMethodKind::GamepadPressed,
                            code: 0,
                        },
                    },
                    MirStmt::Let {
                        name: "m".into(),
                        ty: tagged_ty.clone(),
                        mutable: false,
                        expr: MirExpr::TaggedEnumLit {
                            ty: tagged_ty.clone(),
                            variant: "Gain".into(),
                            discriminant: 1,
                            size: 8,
                            default_bytes: Vec::new(),
                            field_writes: vec![(4, MirExpr::Literal(MirConst::F32(0.5)))],
                        },
                    },
                    MirStmt::Match {
                        scrutinee: MirExpr::Local {
                            name: "m".into(),
                            ty: tagged_ty.clone(),
                        },
                        scrutinee_ty: tagged_ty,
                        arms: vec![
                            (
                                MirPattern::VariantStruct {
                                    discriminant: 1,
                                    bindings: vec![("v".into(), "v".into(), 4, MirType::F32)],
                                },
                                vec![MirStmt::Log {
                                    level: 2,
                                    fmt: "v={}".into(),
                                    args: vec![MirExpr::Local {
                                        name: "v".into(),
                                        ty: MirType::F32,
                                    }],
                                }],
                            ),
                            (MirPattern::Wildcard, vec![]),
                        ],
                    },
                ],
            }],
            schedules: vec![MirScheduleEntry {
                system: "tick".into(),
                schedule: "Update".into(),
                set_name: None,
                before_set: None,
                after_set: None,
                schedule_state: None,
                when_state: None,
                when_cond: None,
                once_phase: None,
                is_extern_sys: false,
            }],
            ..Default::default()
        };
        let compiled = compile_wasm(&mir).expect("compile_wasm p2");
        assert!(compiled.wasm_bytes.starts_with(b"\0asm"));
    }
}
