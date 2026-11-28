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
    CompiledKratuWasm, HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, KratuError,
    KratuModuleMeta,
};
use crate::mir::{MirModule, MirType};

use self::data::WasmModuleData;
use self::emit::{
    CommonTypes, FuncEmit, LocalBinding, NUM_IMPORT_FUNCS, build_module_init_func,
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

    let mut data = WasmModuleData::build(mir, &sys_table_indices, &obs_table_indices)?;

    for (hi, h) in mir.helper_fns.iter().enumerate() {
        let uses_out_ptr = h.ret != MirType::Unit && wasm_scalar_type(&h.ret).is_none();
        let mut fe = FuncEmit::new(
            &mut builder,
            &mut data,
            mir,
            &types,
            &helper_func_indices,
            h.params.len() as u32 + u32::from(uses_out_ptr),
            -1,
            None,
            HashMap::new(),
            Some(h.ret.clone()),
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
        let mut fe = FuncEmit::new(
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
        );
        let _ = fe.emit_stmts(&sys.body)?;
        let code_idx = (sys_func_indices[si] - NUM_IMPORT_FUNCS) as usize;
        builder.codes[code_idx] = fe.finalize_body();
    }

    for (oi, obs) in mir.observers.iter().enumerate() {
        let plan = data.obs_plans[oi].clone();
        let mut fe = FuncEmit::new(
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
