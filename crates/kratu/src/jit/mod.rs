//! In-memory scalar Cranelift JIT compiler (`cranelift-jit`).

mod cmd;
mod data;
mod emit;
mod expr;
pub mod types;

pub use types::*;

use std::collections::HashMap;

use cranelift_codegen::ir;
use cranelift_codegen::ir::types as clif_types;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};

use crate::mir::{MirModule, MirType};
use data::ModuleData;
use emit::{
    SharedEmitEnv, emit_chunk_cb, emit_helper_fn, emit_init_fn, emit_observer_fn, emit_system_fn,
};
use expr::clif_scalar_type;

/// Compiles a validated [`MirModule`] into an in-memory [`CompiledKratuModule`]
/// using `cranelift-jit` and direct-linked pure leaf symbols from `host_api_syms`.
pub fn compile_jit(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
) -> Result<CompiledKratuModule, KratuError> {
    compile_jit_inner(mir, host_api_syms, false).map(|(compiled, _)| compiled)
}

/// Compiles a validated [`MirModule`] into an in-memory [`CompiledKratuModule`]
/// and returns the concatenated, verified Cranelift CLIF IR text for inspection.
pub fn compile_jit_with_clif(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
) -> Result<(CompiledKratuModule, String), KratuError> {
    compile_jit_inner(mir, host_api_syms, true)
}

fn compile_jit_inner(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
    capture_clif: bool,
) -> Result<(CompiledKratuModule, String), KratuError> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| KratuError::JitInit(e.to_string()))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| KratuError::JitInit(e.to_string()))?;
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| KratuError::JitInit(e.to_string()))?;

    let isa_builder =
        cranelift_native::builder().map_err(|msg| KratuError::JitInit(msg.to_owned()))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| KratuError::JitInit(e.to_string()))?;

    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    let mut host_syms: HashMap<&str, *const u8> = HashMap::with_capacity(host_api_syms.len());
    for &(name, ptr) in host_api_syms {
        host_syms.insert(name, ptr);
        if !ptr.is_null() {
            builder.symbol(name, ptr);
        }
    }

    let mut module = JITModule::new(builder);
    let ptr_ty = module.target_config().pointer_type();
    let call_conv = module.target_config().default_call_conv;

    // 1. Declare `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`.
    let mut init_sig = module.make_signature();
    init_sig.call_conv = call_conv;
    for _ in 0..4 {
        init_sig.params.push(ir::AbiParam::new(ptr_ty));
    }
    init_sig.returns.push(ir::AbiParam::new(clif_types::I32));
    let init_func = module.declare_function("kalpa_module_init", Linkage::Export, &init_sig)?;

    // 2. Declare helper functions, systems, and observers upfront.
    let mut helper_funcs: HashMap<String, FuncId> = HashMap::with_capacity(mir.helper_fns.len());
    for hfn in &mir.helper_fns {
        let mut sig = module.make_signature();
        sig.call_conv = call_conv;
        sig.params.push(ir::AbiParam::new(ptr_ty)); // sys_ctx
        for (_, pty) in &hfn.params {
            let ct = if *pty == MirType::Unit {
                clif_types::I8
            } else {
                clif_scalar_type(pty).unwrap_or(ptr_ty)
            };
            sig.params.push(ir::AbiParam::new(ct));
        }
        if hfn.ret != MirType::Unit {
            if let Some(rt) = clif_scalar_type(&hfn.ret) {
                sig.returns.push(ir::AbiParam::new(rt));
            } else {
                sig.params.push(ir::AbiParam::new(ptr_ty));
            }
        }
        let sym = format!("__kalpa_fn_{}_{}", sanitize(&mir.name), sanitize(&hfn.name));
        let fid = module.declare_function(&sym, Linkage::Local, &sig)?;
        helper_funcs.insert(hfn.name.clone(), fid);
    }

    let mut sys_funcs = Vec::with_capacity(mir.systems.len());
    for sys in &mir.systems {
        let mut sig = module.make_signature();
        sig.call_conv = call_conv;
        sig.params.push(ir::AbiParam::new(ptr_ty));
        let sym = format!(
            "__kalpa_sys_{}_{}",
            sanitize(&mir.name),
            sanitize(&sys.name)
        );
        let fid = module.declare_function(&sym, Linkage::Export, &sig)?;
        sys_funcs.push(fid);
    }

    let mut obs_funcs = Vec::with_capacity(mir.observers.len());
    for obs in &mir.observers {
        let mut sig = module.make_signature();
        sig.call_conv = call_conv;
        sig.params.push(ir::AbiParam::new(ptr_ty));
        sig.params.push(ir::AbiParam::new(clif_types::I64));
        sig.params.push(ir::AbiParam::new(ptr_ty));
        sig.params.push(ir::AbiParam::new(ptr_ty));
        let sym = format!(
            "__kalpa_obs_{}_{}",
            sanitize(&mir.name),
            sanitize(&obs.name)
        );
        let fid = module.declare_function(&sym, Linkage::Export, &sig)?;
        obs_funcs.push(fid);
    }

    // 3. Plan ABI descriptors & runtime data.
    let mut data = ModuleData::build(&mut module, mir, &sys_funcs, &obs_funcs)?;
    let mut env = SharedEmitEnv {
        mir,
        helper_funcs: &helper_funcs,
        host_syms: &host_syms,
        leaf_funcs: HashMap::new(),
        chunk_cb_queue: Vec::new(),
        next_cb_id: 0,
    };
    let mut clif_ir = String::new();

    // 4. Emit bodies, verify every function, and drop/clear Contexts immediately.
    emit_init_fn(
        &mut module,
        &mut data,
        init_func,
        capture_clif.then_some(&mut clif_ir),
    )?;

    for hfn in &mir.helper_fns {
        let fid = helper_funcs[&hfn.name];
        emit_helper_fn(
            &mut module,
            &mut data,
            mir,
            hfn,
            fid,
            &mut env,
            capture_clif.then_some(&mut clif_ir),
        )?;
    }

    let sys_plans = data.sys_plans.clone();
    for (i, sys) in mir.systems.iter().enumerate() {
        emit_system_fn(
            &mut module,
            &mut data,
            sys,
            &sys_plans[i].in_state_res_idx,
            sys_funcs[i],
            &mut env,
            capture_clif.then_some(&mut clif_ir),
        )?;
    }

    let obs_plans = data.obs_plans.clone();
    for (i, obs) in mir.observers.iter().enumerate() {
        emit_observer_fn(
            &mut module,
            &mut data,
            obs,
            &obs_plans[i].in_state_res_idx,
            obs_funcs[i],
            &mut env,
            capture_clif.then_some(&mut clif_ir),
        )?;
    }

    while let Some(pcb) = env.chunk_cb_queue.pop() {
        emit_chunk_cb(
            &mut module,
            &mut data,
            mir,
            pcb,
            &mut env,
            capture_clif.then_some(&mut clif_ir),
        )?;
    }

    if capture_clif && !env.leaf_funcs.is_empty() {
        let mut syms: Vec<&str> = env.leaf_funcs.keys().map(String::as_str).collect();
        syms.sort_unstable();
        clif_ir.push_str(&format!("; linked_leaves: {}\n", syms.join(", ")));
    }

    // 5. Finalize string pool data & relocate JIT executable pages.
    data.define_strs(&mut module)?;
    module.finalize_definitions()?;

    let mut system_funcs = Vec::with_capacity(mir.systems.len() + mir.observers.len());
    for (sys, &fid) in mir.systems.iter().zip(sys_funcs.iter()) {
        system_funcs.push((sys.name.clone(), fid));
    }
    for (obs, &fid) in mir.observers.iter().zip(obs_funcs.iter()) {
        system_funcs.push((obs.name.clone(), fid));
    }

    let metadata = KratuModuleMeta {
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
    };

    Ok((
        CompiledKratuModule {
            jit_module: module,
            init_func,
            system_funcs,
            metadata,
        },
        clif_ir,
    ))
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}
