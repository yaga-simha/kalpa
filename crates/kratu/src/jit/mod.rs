//! In-memory scalar Cranelift JIT compiler (`cranelift-jit`) for Kratu MIR.
//!
//! # Architecture Overview (Start Here!)
//!
//! This module turns a type-checked, MIR-optimized [`MirModule`] into native machine code
//! in memory (targeting `< 15 ms` compile latency on typical gameplay scripts). It is
//! strictly `#![forbid(unsafe_code)]`: it builds and finalizes a [`JITModule`], then hands
//! ownership of the executable pages to `kalpa_runtime` inside [`CompiledKratuModule`].
//! Extracting raw function pointers and eventually freeing the pages happen strictly inside
//! `kalpa_runtime::ffi::jit_loader`.
//!
//! ```text
//!   MirModule (from crate::sema + 4 ECS MIR passes)
//!       │
//!       ├──► 1. Declare top-level Cranelift functions (mod.rs)
//!       │         • kalpa_module_init  (Export)  — 2-phase registration & handle patching
//!       │         • __kalpa_fn_*       (Local)   — internal Kratu helper functions
//!       │         • __kalpa_sys_*      (Export)  — Bevy dynamic systems (`SystemEntryFn`)
//!       │         • __kalpa_obs_*      (Export)  — Bevy dynamic observers (`ObserverEntryFn`)
//!       │
//!       ├──► 2. Plan & serialize C-ABI descriptor tables (data.rs)
//!       │         • __kalpa_rt         (RW)      — 13 ABI fn ptrs + host/mod ctx + handles[]
//!       │         • __kalpa_comps / __kalpa_fields / __kalpa_states / __kalpa_defaults
//!       │         • __kalpa_qterms / __kalpa_queries / __kalpa_res / __kalpa_sys / __kalpa_obs
//!       │         • __kalpa_md_p1 & __kalpa_md_p2 (Phase-1 & Phase-2 `ModuleDesc` roots)
//!       │         • __kalpa_strs       (RO, declared now; finalized after step 3)
//!       │
//!       ├──► 3. Emit, verify, and compile function bodies one by one (emit.rs, expr.rs, cmd.rs)
//!       │         • emit.rs — init_func, systems, observers, helpers, query chains,
//!       │                     ChunkCallbackFn worklist, 512 B zero-heap stack logger
//!       │         • expr.rs — scalar/vec/quat/mat4/POD lowering, direct-linked pure leaf
//!       │                     calls (`host_sinf`, `host_cosf`, `host_quat_from_euler`, ...),
//!       │                     zero-fault guards (div/rem, bounds, saturating casts)
//!       │         • cmd.rs  — 16 B-aligned `CmdBuf` framing, `TempSlot` spawn trees,
//!       │                     `SpawnBatch` loops, Seam 3 standalone command flush
//!       │         Each Cranelift `Context` is verified with `verify_function` and immediately
//!       │         cleared after `define_function` so peak compile memory stays tiny.
//!       │
//!       └──► 4. Finalize __kalpa_strs & relocate executable pages (mod.rs)
//!                 module.finalize_definitions() ──► CompiledKratuModule
//! ```
//!
//! # Calling Conventions at a Glance
//!
//! All JIT functions use the host platform's default native C calling convention
//! (`module.target_config().default_call_conv`):
//!
//! | Function kind | C ABI Signature | Notes |
//! |---|---|---|
//! | `kalpa_module_init` | `(api, load_ctx, host_ctx, mod_ctx) -> i32` | Returns [`kalpa_abi::KalpaResult`] |
//! | `SystemEntryFn` | `(sys_ctx) -> ()` | Registered in `SystemDesc.entry_fn` |
//! | `ObserverEntryFn` | `(sys_ctx, target: i64, event_ptr, event_len) -> ()` | Registered in `ObserverDesc.entry_fn` |
//! | `ChunkCallbackFn` | `(chunk_ptr, user_data) -> i64` | Bits `0..=62` dirty mask; bit `63` = `CHUNK_STOP` |
//! | Kratu helper `fn` | `(sys_ctx, args..., [out_ptr]) -> [scalar]` | Aggregates passed by ptr & returned via trailing `out_ptr` |
//! | Direct-linked leaf | Planned by [`LeafCallConv::plan`] | `vec*`/`quat` args flatten to `f32`s; aggregate returns use trailing `out_ptr` |
//!
//! # Zero-Heap & Zero-Fault Safety Invariants
//!
//! Kratu JIT code executes directly on the host thread pool without an interpreter or VM, so
//! runtime safety is enforced directly in emitted Cranelift IR:
//!
//! - **Zero heap allocation:** Slots 7–10 (`ModHeap` / `spawn_task`) are never called.
//!   Formatted log strings build inside a 512-byte stack buffer (`JIT_STACK_LOG_CAP`) with
//!   UTF-8 codepoint-boundary truncation.
//! - **Zero hardware faults:** The backend never emits Cranelift abort instructions or
//!   unguarded integer division/remainder instructions, and never links `libc` libcalls.
//!   - Integer `/` and `%` guard both `divisor == 0` (logs Slot 12 error, returns `0`) and
//!     signed `MIN / -1` (wraps to `MIN` for `/`, `0` for `%` to prevent x86_64 `SIGFPE`).
//!   - Array indexing guards `idx >= len` (logs Slot 12 error, clamps to `0` or `len - 1`).
//!   - Float-to-int casts use saturating instructions (`fcvt_to_sint_sat` / `fcvt_to_uint_sat`).
//!   - Every `for` loop and `spawn_batch` decrements a single per-invocation `loop_fuel: u32`
//!     counter initialized to [`JIT_LOOP_FUEL`] (`65_536`).
//! - **Scalar vector IR (Slice 2):** `vec2`/`vec3`/`vec4`/`quat`/`mat4` lower to clean
//!   scalar `f32` loads/stores (explicit `f32x4` SIMD is deferred to Slice 4).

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

use crate::mir::{MirHelperFn, MirModule, MirType};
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

/// Builds a Cranelift [`ir::Signature`] using `module`'s default native calling convention.
pub(crate) fn make_sig(
    module: &JITModule,
    params: &[ir::Type],
    returns: &[ir::Type],
) -> ir::Signature {
    let mut sig = module.make_signature();
    sig.call_conv = module.target_config().default_call_conv;
    for &ty in params {
        sig.params.push(ir::AbiParam::new(ty));
    }
    for &ty in returns {
        sig.returns.push(ir::AbiParam::new(ty));
    }
    sig
}

/// C ABI signature for `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`.
pub(crate) fn init_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr, ptr, ptr], &[clif_types::I32])
}

/// C ABI signature for a Kratu internal helper function, returning `(signature, uses_agg_out_ptr)`.
///
/// Helpers always take `sys_ctx` first as a uniform internal calling-convention context parameter
/// (pure helpers cannot read resources or emit ECS commands per `E0204`, and Slot 12 logging reads
/// `host_ctx` from `__kalpa_rt`). Aggregate parameters pass by pointer; aggregate returns use a
/// trailing out-pointer parameter so callers and callees agree identically on both x86_64 SysV
/// and AArch64.
pub(crate) fn helper_signature(module: &JITModule, hfn: &MirHelperFn) -> (ir::Signature, bool) {
    let ptr = module.target_config().pointer_type();
    let mut params = Vec::with_capacity(hfn.params.len() + 2);
    params.push(ptr); // sys_ctx
    for (_, pty) in &hfn.params {
        let ct = if *pty == MirType::Unit {
            clif_types::I8
        } else {
            clif_scalar_type(pty).unwrap_or(ptr)
        };
        params.push(ct);
    }
    let uses_agg_out = hfn.ret != MirType::Unit && clif_scalar_type(&hfn.ret).is_none();
    let mut returns = Vec::with_capacity(1);
    if uses_agg_out {
        params.push(ptr);
    } else if let Some(rt) = clif_scalar_type(&hfn.ret) {
        returns.push(rt);
    }
    (make_sig(module, &params, &returns), uses_agg_out)
}

/// C ABI signature for [`kalpa_abi::SystemEntryFn`]: `fn(sys_ctx) -> ()`.
pub(crate) fn system_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr], &[])
}

/// C ABI signature for [`kalpa_abi::ObserverEntryFn`]:
/// `fn(sys_ctx, target: EntityBits, event_ptr, event_len) -> ()`.
pub(crate) fn observer_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, clif_types::I64, ptr, ptr], &[])
}

/// C ABI signature for [`kalpa_abi::ChunkCallbackFn`]: `fn(chunk_ptr, user_data) -> u64`.
pub(crate) fn chunk_cb_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr], &[clif_types::I64])
}

fn compile_jit_inner(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
    capture_clif: bool,
) -> Result<(CompiledKratuModule, String), KratuError> {
    let mut flag_builder = settings::builder();
    for (key, val) in [
        ("use_colocated_libcalls", "false"),
        ("is_pic", "false"),
        ("opt_level", "speed"),
    ] {
        flag_builder
            .set(key, val)
            .map_err(|e| KratuError::JitInit(e.to_string()))?;
    }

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
    let mod_prefix = sanitize(&mir.name);

    // 1. Declare `kalpa_module_init`, helpers, systems, and observers upfront so descriptor
    //    relocations and cross-calls can reference their `FuncId`s before bodies are emitted.
    let init_sig = init_signature(&module);
    let init_func = module.declare_function("kalpa_module_init", Linkage::Export, &init_sig)?;

    let mut helper_funcs: HashMap<String, FuncId> = HashMap::with_capacity(mir.helper_fns.len());
    for hfn in &mir.helper_fns {
        let (sig, _) = helper_signature(&module, hfn);
        let sym = format!("__kalpa_fn_{mod_prefix}_{}", sanitize(&hfn.name));
        let fid = module.declare_function(&sym, Linkage::Local, &sig)?;
        helper_funcs.insert(hfn.name.clone(), fid);
    }

    let sys_sig = system_signature(&module);
    let mut sys_funcs = Vec::with_capacity(mir.systems.len());
    for sys in &mir.systems {
        let sym = format!("__kalpa_sys_{mod_prefix}_{}", sanitize(&sys.name));
        sys_funcs.push(module.declare_function(&sym, Linkage::Export, &sys_sig)?);
    }

    let obs_sig = observer_signature(&module);
    let mut obs_funcs = Vec::with_capacity(mir.observers.len());
    for obs in &mir.observers {
        let sym = format!("__kalpa_obs_{mod_prefix}_{}", sanitize(&obs.name));
        obs_funcs.push(module.declare_function(&sym, Linkage::Export, &obs_sig)?);
    }

    // 2. Plan static C-ABI descriptors, `__kalpa_rt` handle table, and default byte images.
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

    // 3. Emit, verify, and define every function body (clearing each Context immediately).
    emit_init_fn(
        &mut module,
        &mut data,
        init_func,
        capture_clif.then_some(&mut clif_ir),
    )?;

    for hfn in &mir.helper_fns {
        emit_helper_fn(
            &mut module,
            &mut data,
            mir,
            hfn,
            helper_funcs[&hfn.name],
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

    // Drain chunk callbacks queued by systems, observers, and nested queries inside callbacks.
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

    // 4. Finalize the shared string pool (including strings interned during step 3) and
    //    relocate executable JIT memory pages.
    data.define_strs(&mut module)?;
    module.finalize_definitions()?;

    let system_funcs: Vec<(String, FuncId)> = mir
        .systems
        .iter()
        .map(|s| s.name.clone())
        .zip(sys_funcs)
        .chain(mir.observers.iter().map(|o| o.name.clone()).zip(obs_funcs))
        .collect();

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
