//! In-memory scalar Cranelift JIT compiler (`cranelift-jit`) for Kratu MIR.
//!
//! # Intent
//!
//! Translate a validated, MIR-optimized [`MirModule`] into executable native machine code in
//! memory (targeting `< 15 ms` compile latency on typical gameplay scripts) while guaranteeing
//! zero `unsafe` inside `crates/kratu`, zero runtime heap allocations, and zero hardware traps.
//!
//! # How It Delivers
//!
//! Rather than interpreting bytecode or invoking `rustc` during live editing, this module
//! drives `cranelift_jit::JITModule` through four sub-modules (`data`, `emit`, `expr`, `cmd`)
//! and returns a safe [`CompiledKratuModule`] handle. Extracting raw function pointers and
//! eventually calling `JITModule::free_memory()` happen strictly inside
//! `kalpa_runtime::ffi::jit_loader` so `crates/kratu` preserves `#![forbid(unsafe_code)]`.
//!
//! ```text
//!   MirModule (from crate::sema + 4 ECS MIR passes)
//!       │
//!       ├──► 1. Declare all Cranelift function symbols upfront (mod.rs)
//!       │         • kalpa_module_init  (Export)  — two-pass registration & handle patching
//!       │         • __kalpa_fn_*       (Local)   — internal Kratu helper functions
//!       │         • __kalpa_sys_*      (Export)  — Bevy dynamic systems (`SystemEntryFn`)
//!       │         • __kalpa_obs_*      (Export)  — Bevy dynamic observers (`ObserverEntryFn`)
//!       │
//!       ├──► 2. Plan & serialize static C-ABI descriptor tables (`data.rs`)
//!       │         • __kalpa_rt         (RW)      — 13 ABI fn ptrs + host/mod ctx + handles[]
//!       │         • __kalpa_comps / __kalpa_fields / __kalpa_states / __kalpa_defaults
//!       │         • __kalpa_qterms / __kalpa_queries / __kalpa_res / __kalpa_sys / __kalpa_obs
//!       │         • __kalpa_md_p1 & __kalpa_md_p2 (`ModuleDesc` roots for types & runnables)
//!       │         • __kalpa_strs       (RO, declared now; finalized after step 3)
//!       │
//!       ├──► 3. Emit, verify, and compile function bodies one by one (`emit.rs`, `expr.rs`, `cmd.rs`)
//!       │         • `emit` — init_func, systems, observers, helpers, query chains,
//!       │                    `ChunkCallbackFn` worklist, 512 B zero-heap stack logger
//!       │         • `expr` — scalar/vec/quat/mat4/POD lowering, direct-linked pure leaf
//!       │                    calls (`host_sinf`, `host_cosf`, `host_quat_from_euler`, ...),
//!       │                    zero-fault guards (div/rem, bounds, saturating casts)
//!       │         • `cmd`  — 16 B-aligned `CmdBuf` framing, `TempSlot` spawn trees,
//!       │                    `SpawnBatch` loops, stack-scoped command buffer flush
//!       │         Each Cranelift `Context` is verified with `verify_function` and immediately
//!       │         cleared after `define_function` so peak compile memory stays tiny.
//!       │
//!       └──► 4. Finalize `__kalpa_strs` & relocate executable pages (mod.rs)
//!                 module.finalize_definitions() ──► CompiledKratuModule
//! ```
//!
//! # Constraints & Order of Operations
//!
//! 1. **ISA & linker setup:** Configures `cranelift_native` with `is_pic = false`,
//!    `use_colocated_libcalls = false`, and `opt_level = speed`, then registers only explicit
//!    non-null pure leaf pointers from `host_api_syms` (never `libc`).
//! 2. **Forward declarations before data tables:** All `FuncId`s (`kalpa_module_init`,
//!    helpers, systems, observers) are declared before `ModuleData::build` so `__kalpa_sys`
//!    and `__kalpa_obs` can embed Cranelift function relocations immediately.
//! 3. **Deferred `__kalpa_strs` definition:** `__kalpa_strs` is declared before function
//!    emission (so descriptors can relocate against it) and defined *after* all function
//!    bodies and `ChunkCallbackFn` callbacks finish interning log/guard string literals.
//! 4. **ABI thunking across the host boundary:** Host runtime slots (`0..=12`) are **not**
//!    linked via `host_api_syms`; `kalpa_module_init` copies the frozen `KalpaHostApi` table
//!    into `__kalpa_rt` at load time and every JIT function calls them indirectly through
//!    `__kalpa_rt` using native C signatures:
//!
//! | Function kind | C ABI Signature | Notes |
//! |---|---|---|
//! | `kalpa_module_init` | `(api, load_ctx, host_ctx, mod_ctx) -> i32` | Returns `kalpa_abi::KalpaResult` |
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
//!   Formatted log strings build inside a 512-byte stack buffer ([`JIT_STACK_LOG_CAP`]) with
//!   UTF-8 codepoint-boundary truncation.
//! - **Zero hardware faults:** The backend never emits Cranelift abort instructions or
//!   unguarded integer division/remainder instructions, and never links `libc` libcalls.
//!   - Integer `/` and `%` guard both `divisor == 0` (logs Slot 12 error, returns `0`) and
//!     signed `MIN / -1` (wraps to `MIN` for `/`, `0` for `%` to prevent x86_64 `SIGFPE`).
//!   - Array indexing guards `idx >= len` (logs Slot 12 error, clamps to `0` or `len - 1`).
//!   - Float-to-int casts use saturating instructions (`fcvt_to_sint_sat` / `fcvt_to_uint_sat`).
//!   - Every `for` loop and `spawn_batch` decrements a single per-invocation `loop_fuel: u32`
//!     counter initialized to [`JIT_LOOP_FUEL`] (`65_536`).
//! - **Scalar vector IR:** `vec2`/`vec3`/`vec4`/`quat`/`mat4` lower to clean scalar `f32`
//!   loads and stores.
//!
//! # Outcomes
//!
//! Produces a self-contained [`CompiledKratuModule`] whose `init_func` registers all local
//! components/states/systems/observers with the Bevy host and whose exported system and
//! observer functions execute at native speed without heap allocation or trap hazards.
//!
//! # Examples
//!
//! Compiling a parsed + analyzed Kratu script and inspecting its Cranelift CLIF IR:
//!
//! ```rust,ignore
//! use kratu::{analyze, parse};
//! use kratu::jit::{compile_jit_with_clif, HOST_COSF_SYM, HOST_SINF_SYM};
//!
//! // Before: `.kratu` source text
//! let src = r#"
//! module demo::spin;
//! component Speed { value: f32 = 1.0 }
//! sys tick {
//!     query(s: &mut Speed).update(|c| { c.s.value = sin(c.s.value); });
//! }
//! schedule Update { tick }
//! "#;
//!
//! let parsed = parse(src);
//! let mir = analyze(&parsed, &host_schema).expect("valid script");
//! let host_leaves = [
//!     (HOST_SINF_SYM, host_sinf as *const u8),
//!     (HOST_COSF_SYM, host_cosf as *const u8),
//! ];
//!
//! // After: finalized in-memory machine code + verified CLIF IR (`kalpa_module_init`, `__kalpa_sys_*`, `chunk_cb_0`)
//! let (compiled, clif) = compile_jit_with_clif(&mir, &host_leaves)?;
//! assert!(clif.contains("kalpa_module_init"));
//! assert_eq!(compiled.metadata.system_names, vec!["tick"]);
//! ```

mod cmd;
mod data;
mod emit;
mod expr;
pub mod types;

pub use types::*;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

use cranelift_codegen::ir;
use cranelift_codegen::ir::types as clif_types;
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};

use crate::mir::{MirHelperFn, MirModule, MirType};
use data::ModuleData;
use emit::{
    OutlinedHelpers, SharedEmitEnv, emit_chunk_cb, emit_helper_fn, emit_init_fn, emit_observer_fn,
    emit_outlined_helpers, emit_system_fn, emit_when_wrapper_fn,
};
use expr::clif_scalar_type;

/// Compiles a validated [`MirModule`] into an in-memory [`CompiledKratuModule`].
///
/// # Intent
///
/// Primary entry point for live hot-reload compilation in `kalpa_runtime`: produces native
/// executable machine code from MIR in a single pass with zero `unsafe` inside `crates/kratu`.
///
/// # How It Delivers
///
/// Delegates to `compile_jit_module` with `capture_clif = false`, discarding formatted CLIF
/// strings so compile latency stays under `< 15 ms` on typical scripts.
///
/// # Constraints & Order of Operations
///
/// - Every direct-linked pure leaf referenced by `mir` (`host_sinf`, `host_cosf`,
///   `host_quat_from_euler`, and `extern fn` declarations) must appear with a non-null pointer
///   in `host_api_syms`; missing or null symbols return [`KratuError::MissingHostSymbol`].
/// - The 13 `KalpaHostApi` slots are **not** passed in `host_api_syms`; they are supplied at
///   runtime when `kalpa_runtime` calls `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx)`.
///
/// # Outcomes
///
/// Returns `Ok(CompiledKratuModule)` ready for `kalpa_runtime::ffi::jit_loader` to resolve
/// function pointers and register descriptors, or `Err(KratuError)` while leaving any active
/// live module untouched.
///
/// # Examples
///
/// ```rust,ignore
/// let compiled = kratu::jit::compile_jit(&mir, &host_api_syms)?;
/// assert!(!compiled.metadata.name.is_empty());
/// ```
pub fn compile_jit(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
) -> Result<CompiledKratuModule, KratuError> {
    compile_jit_module(mir, host_api_syms, false).map(|(compiled, _)| compiled)
}

/// Compiles a validated [`MirModule`] into an in-memory [`CompiledKratuModule`] and captures
/// its verified Cranelift CLIF IR text for inspection and audits.
///
/// # Intent
///
/// Enables integration tests (`jit_codegen.rs`, `e2e_pipeline.rs`) and diagnostics to audit
/// exact Cranelift instructions (zero traps, zero `libc` calls, saturating casts, `loop_fuel`,
/// `explicit_slot` sizes) alongside the compiled machine code.
///
/// # How It Delivers
///
/// Runs the identical codegen pipeline as [`compile_jit`] with `capture_clif = true`, appending
/// `; fn <label>\n<CLIF>` for every verified function plus a `; linked_leaves:` summary line.
///
/// # Constraints & Order of Operations
///
/// Shares the exact same declaration, descriptor serialization, function emission, and
/// relocation order as [`compile_jit`]; only CLIF text formatting is added.
///
/// # Outcomes
///
/// Returns `(CompiledKratuModule, clif_ir)` where every function in `clif_ir` has already
/// passed `cranelift_codegen::verifier::verify_function`.
///
/// # Examples
///
/// ```rust,ignore
/// let (compiled, clif) = kratu::jit::compile_jit_with_clif(&mir, &host_api_syms)?;
/// assert!(clif.contains("; fn kalpa_module_init"));
/// assert!(!clif.contains("trap "));
/// ```
pub fn compile_jit_with_clif(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
) -> Result<(CompiledKratuModule, String), KratuError> {
    compile_jit_module(mir, host_api_syms, true)
}

/// Builds a Cranelift [`ir::Signature`] using `module`'s default native calling convention.
///
/// All JIT entry points, internal helpers, and direct-linked host leaves use the host
/// platform's default C calling convention (`x86_64` SysV / `aarch64` AAPCS / Windows x64).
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
/// # Intent
///
/// Provide a single predictable ABI for module-local `fn` helpers across x86-64 and AArch64.
///
/// # How It Delivers
///
/// - Prepends `sys_ctx` (`ptr`) and `fuel_ptr` (`ptr`) so any helper can emit Slot 12 logs
///   and share the caller's remaining `loop_fuel` counter across calls.
/// - Maps `Unit` parameters to a 1-byte `I8` placeholder so parameter indices stay 1:1 with
///   `MirHelperFn::params`.
/// - Passes scalar arguments in registers and aggregate arguments (`vec*`, `quat`, `mat4`,
///   `struct`, `[T; N]`, `InlineStr`, `PodTag` options) by pointer.
/// - Returns scalar results in a register, or appends a trailing `out_ptr` (`ptr`) parameter
///   with a `void` return for aggregates (`uses_agg_out_ptr == true`).
pub(crate) fn helper_signature(module: &JITModule, hfn: &MirHelperFn) -> (ir::Signature, bool) {
    let ptr = module.target_config().pointer_type();
    let mut params = Vec::with_capacity(hfn.params.len() + 3);
    params.push(ptr); // sys_ctx
    params.push(ptr); // fuel_ptr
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

/// C ABI signature for `kalpa_abi::SystemEntryFn`: `fn(sys_ctx) -> ()`.
pub(crate) fn system_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr], &[])
}

/// C ABI signature for `kalpa_abi::ObserverEntryFn`:
/// `fn(sys_ctx, target: EntityBits, event_ptr, event_len) -> ()`.
pub(crate) fn observer_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, clif_types::I64, ptr, ptr], &[])
}

/// C ABI signature for `kalpa_abi::ChunkCallbackFn`: `fn(chunk_ptr, user_data) -> u64`.
///
/// Bits `0..=62` encode the modified column dirty mask for Bevy `0.20.1` `summary_tick`
/// updates; bit `63` (`CHUNK_STOP`) requests early termination from `.any()`.
pub(crate) fn chunk_cb_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr], &[clif_types::I64])
}

/// Core 4-step JIT compilation pipeline shared by [`compile_jit`] and [`compile_jit_with_clif`].
fn build_host_isa(opt_level: &str) -> Result<OwnedTargetIsa, String> {
    let mut flag_builder = settings::builder();
    for (key, val) in [
        ("use_colocated_libcalls", "false"),
        ("is_pic", "false"),
        ("opt_level", opt_level),
    ] {
        flag_builder.set(key, val).map_err(|e| e.to_string())?;
    }
    let isa_builder = cranelift_native::builder().map_err(|msg| msg.to_owned())?;
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())
}

fn cached_host_isa() -> Result<OwnedTargetIsa, KratuError> {
    static CACHED_ISA: OnceLock<Result<OwnedTargetIsa, String>> = OnceLock::new();
    CACHED_ISA
        .get_or_init(|| build_host_isa("speed"))
        .clone()
        .map_err(KratuError::JitInit)
}

pub(crate) fn cached_fast_isa() -> Result<OwnedTargetIsa, KratuError> {
    static CACHED_FAST_ISA: OnceLock<Result<OwnedTargetIsa, String>> = OnceLock::new();
    CACHED_FAST_ISA
        .get_or_init(|| build_host_isa("none"))
        .clone()
        .map_err(KratuError::JitInit)
}

thread_local! {
    static CRANELIFT_SCRATCH: RefCell<Option<(cranelift_codegen::Context, FunctionBuilderContext)>> =
        const { RefCell::new(None) };
}

fn take_cranelift_scratch(
    module: &JITModule,
) -> (cranelift_codegen::Context, FunctionBuilderContext) {
    CRANELIFT_SCRATCH
        .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut opt| opt.take()))
        .ok()
        .flatten()
        .unwrap_or_else(|| (module.make_context(), FunctionBuilderContext::new()))
}

fn return_cranelift_scratch(mut ctx: cranelift_codegen::Context, fb_ctx: FunctionBuilderContext) {
    ctx.clear();
    let _ = CRANELIFT_SCRATCH.try_with(|cell| {
        if let Ok(mut opt) = cell.try_borrow_mut() {
            *opt = Some((ctx, fb_ctx));
        }
    });
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn compile_jit_module(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
    capture_clif: bool,
) -> Result<(CompiledKratuModule, String), KratuError> {
    let isa = cached_host_isa()?;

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

    let sched_entries: Vec<_> = mir.schedules.iter().filter(|s| !s.is_extern_sys).collect();
    let mut when_funcs = Vec::with_capacity(sched_entries.len());
    for (wi, sched) in sched_entries.iter().enumerate() {
        if sched.when_cond.is_some() {
            let sym = format!("__kalpa_when_{mod_prefix}_{wi}_{}", sanitize(&sched.system));
            when_funcs.push(Some(module.declare_function(
                &sym,
                Linkage::Local,
                &sys_sig,
            )?));
        } else {
            when_funcs.push(None);
        }
    }

    let obs_sig = observer_signature(&module);
    let mut obs_funcs = Vec::with_capacity(mir.observers.len());
    for obs in &mir.observers {
        let sym = format!("__kalpa_obs_{mod_prefix}_{}", sanitize(&obs.name));
        obs_funcs.push(module.declare_function(&sym, Linkage::Export, &obs_sig)?);
    }

    // 2. Plan static C-ABI descriptors, `__kalpa_rt` handle table, and default byte images.
    let mut data = ModuleData::build(&mut module, mir, &sys_funcs, &when_funcs, &obs_funcs)?;
    let sys_plans = std::mem::take(&mut data.sys_plans);
    let obs_plans = std::mem::take(&mut data.obs_plans);
    let when_wrappers = std::mem::take(&mut data.when_wrappers);
    let (cranelift_ctx, fb_ctx) = take_cranelift_scratch(&module);
    let mut env = SharedEmitEnv {
        mir,
        mod_prefix,
        helper_funcs: &helper_funcs,
        host_syms: &host_syms,
        leaf_funcs: HashMap::new(),
        outlined: OutlinedHelpers::default(),
        chunk_cb_queue: Vec::new(),
        next_cb_id: 0,
        cranelift_ctx,
        fb_ctx,
    };
    let mut clif_ir = String::new();

    // 3. Emit, verify, and define every function body (reusing `cranelift_ctx` & `fb_ctx`).
    emit_init_fn(
        &mut module,
        &mut data,
        init_func,
        &mut env.cranelift_ctx,
        &mut env.fb_ctx,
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

    for w in &when_wrappers {
        emit_when_wrapper_fn(
            &mut module,
            &mut data,
            w,
            sys_funcs[w.target_sys_idx],
            &mut env,
            capture_clif.then_some(&mut clif_ir),
        )?;
    }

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

    emit_outlined_helpers(
        &mut module,
        &mut data,
        &mut env.outlined,
        &mut env.cranelift_ctx,
        &mut env.fb_ctx,
        capture_clif.then_some(&mut clif_ir),
    )?;
    let SharedEmitEnv {
        leaf_funcs,
        cranelift_ctx,
        fb_ctx,
        ..
    } = env;
    return_cranelift_scratch(cranelift_ctx, fb_ctx);

    if capture_clif && !leaf_funcs.is_empty() {
        let mut syms: Vec<&str> = leaf_funcs.keys().map(String::as_str).collect();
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

/// Sanitizes a Kratu module or item identifier into an ASCII-alphanumeric C symbol fragment.
fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{analyze, parse, standard_host_schema};

    fn compile_src(src: &str) -> (CompiledKratuModule, String) {
        let parsed = parse(src);
        assert!(
            parsed.diagnostics.is_empty(),
            "parse errors: {:?}",
            parsed.diagnostics
        );
        let schema = standard_host_schema();
        let mir = analyze(&parsed, &schema).unwrap_or_else(|diags| {
            panic!("analyze failed: {diags:?}");
        });
        compile_jit_with_clif(&mir, &[]).expect("compile_jit_with_clif")
    }

    fn fn_section<'a>(clif: &'a str, label: &str) -> &'a str {
        let hdr = format!("; fn {label}\n");
        let start = clif
            .find(&hdr)
            .unwrap_or_else(|| panic!("missing `{hdr}` in CLIF:\n{clif}"));
        let rest = &clif[start + hdr.len()..];
        let end = rest.find("\n; fn ").unwrap_or(rest.len());
        &rest[..end]
    }

    #[test]
    fn shared_fuel_across_helper_and_seq_chunk() {
        let src = r#"
module test::fuel;
tag Tag;
fn burn() {
    for i in 0..10 {}
}
sys tick {
    burn();
    query(e: Entity).with<Tag>().for_each(|_c| {
        for j in 0..10 {}
    });
}
schedule Update { tick }
"#;
        let (_, clif) = compile_src(src);
        let helper_clif = fn_section(&clif, "burn");
        assert!(
            helper_clif.contains("load.i32 v1"),
            "helper fn must load shared fuel from fuel_ptr (v1):\n{helper_clif}"
        );
        let cb_clif = fn_section(&clif, "chunk_cb_0");
        assert!(
            cb_clif.contains("load.i32 "),
            "sequential chunk_cb must load shared fuel_ptr:\n{cb_clif}"
        );
    }

    #[test]
    fn chunk_callback_return_branches_to_row_step() {
        let src = r#"
module test::cb_ret;
component Hp { val: f32 = 0.0 }
sys tick {
    let n = query(hp: &mut Hp).update(|c| {
        if c.hp.val >= 100.0 {
            return;
        }
        c.hp.val += 1.0;
    });
}
schedule Update { tick }
"#;
        let (_, clif) = compile_src(src);
        let cb_clif = fn_section(&clif, "chunk_cb_0");
        let ret_count = cb_clif.matches("\n    return ").count();
        assert_eq!(
            ret_count, 2,
            "chunk_cb must only return at exit_ret and empty_ret, not inside body:\n{cb_clif}"
        );
    }

    #[test]
    fn opt_read_checks_null_before_load_and_swizzle() {
        let src = r#"
module test::opt_null;
component OptVec { v: vec3 = vec3(1.0, 2.0, 3.0) }
sys tick {
    query(ov: ?&OptVec).for_each(|c| {
        if let Some(ov) = c.ov {
            let x = ov.v.x;
            info!("x={}", x);
        }
    });
}
schedule Update { tick }
"#;
        let (_, clif) = compile_src(src);
        let cb_clif = fn_section(&clif, "chunk_cb_0");
        assert!(
            cb_clif.contains("icmp eq") || cb_clif.contains("icmp.i64 eq"),
            "nullable chunk column must emit null check:\n{cb_clif}"
        );
    }

    #[test]
    fn observer_checks_event_len_and_large_pod_eq_loops() {
        let src = r#"
module test::obs_and_pod;
event Ping { val: i32 }
on Ping(ev) {
    info!("ev={}", ev.val);
}
"#;
        let (compiled, clif) = compile_src(src);
        let obs_name = &compiled.metadata.observer_names[0];
        let obs_clif = fn_section(&clif, obs_name);
        assert!(
            obs_clif.contains("icmp ult v3,"),
            "observer must check event_len (v3) >= event_ty.size():\n{obs_clif}"
        );

        use crate::mir::{BinOp, MirConst, MirExpr, MirScheduleEntry, MirStmt, MirSystem};
        let arr_ty = MirType::Array(Box::new(MirType::U8), 256);
        let repeat_expr = |v: u8| MirExpr::ConstructArray {
            elem_ty: MirType::U8,
            elems: vec![MirExpr::Literal(MirConst::U8(v))],
            repeat: Some(256),
        };
        let mir = MirModule {
            name: "test::large_pod_eq".into(),
            systems: vec![MirSystem {
                name: "cmp".into(),
                is_par: false,
                fuel_limit: None,
                params: vec![],
                queries: vec![],
                body: vec![MirStmt::Let {
                    name: "eq".into(),
                    ty: MirType::Bool,
                    mutable: false,
                    expr: MirExpr::Binary {
                        op: BinOp::Eq,
                        lhs: Box::new(repeat_expr(1)),
                        rhs: Box::new(repeat_expr(1)),
                        ty: arr_ty,
                    },
                }],
            }],
            schedules: vec![MirScheduleEntry {
                system: "cmp".into(),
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
        let (_, eq_clif) = compile_jit_with_clif(&mir, &[]).expect("compile_jit_with_clif");
        let cmp_clif = fn_section(&eq_clif, "cmp");
        assert!(
            cmp_clif.matches("load.i8").count() < 16,
            "large POD eq must loop instead of unrolling 256 loads:\n{cmp_clif}"
        );
    }

    #[test]
    fn reduce_hoists_acc_and_quat_from_euler_inlines_simd() {
        let src = r#"
module test::perf_codegen;
extern component Transform;
extern fn math::quat_from_euler(v: vec3) -> quat;
component Spin { angle: f32 = 0.0 }
sys tick {
    let total = query(s: &Spin).reduce(0.0_f32, |acc, c| acc + c.s.angle);
    query(tf: &mut Transform).update(|c| {
        c.tf.rotation = math::quat_from_euler(vec3(0.0, total, 0.0));
    });
}
schedule Update { tick }
"#;
        let (_, clif) = compile_src(src);
        let cb0 = fn_section(&clif, "chunk_cb_0");
        assert_eq!(
            cb0.matches("load.f32").count(),
            2,
            "reduce should load acc once before loop + col once in loop:\n{cb0}"
        );
        assert_eq!(
            cb0.matches("store.f32").count(),
            1,
            "reduce should flush acc once in exit_ret:\n{cb0}"
        );
        let cb1 = fn_section(&clif, "chunk_cb_1");
        assert!(
            !cb1.contains(HOST_QUAT_FROM_EULER_SYM),
            "quat_from_euler must be inlined in SIMD:\n{cb1}"
        );
        assert!(
            cb1.contains("bitselect") && (cb1.contains("shuffle") || cb1.contains("insertlane")),
            "expected F32X4 SIMD sin/cos + lane permute in quat_from_euler:\n{cb1}"
        );
    }

    #[test]
    fn spawn_batch_zst_and_overflow_guard() {
        let src = r#"
module test::batch;
tag Tag;
sys spawn_tags {
    for i in 0..10 {
        spawn { Tag };
    }
}
schedule Startup { spawn_tags }
"#;
        let (_, clif) = compile_src(src);
        let s_clif = fn_section(&clif, "spawn_tags");
        assert!(
            s_clif.contains("call "),
            "expected SpawnBatch fault log / helper path cleanly compiled:\n{s_clif}"
        );
    }

    #[test]
    fn if_expr_preserves_straight_line_dirty() {
        let src = r#"
module test::dirty_if_expr;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
sys tick {
    let flag = true;
    query(p: &mut Pos).update(|c| {
        let v = if flag {
            c.p.x = 1.0;
            1.0
        } else {
            0.0
        };
        c.p.y = v;
    });
}
schedule Update { tick }
"#;
        let (_, clif) = compile_src(src);
        let cb0 = fn_section(&clif, "chunk_cb_0");
        assert_eq!(
            cb0.matches("store.i32").count(),
            2,
            "both conditional and post-if-expr writes must stamp changed_ticks:\n{cb0}"
        );
    }

    #[test]
    fn per_row_fuel_static_elision_sync_guard_opaque_gamepad_wrapped_tagged_and_rel() {
        use crate::mir::{
            ExternParamMode, HostFnSig, HostItemKind, InputMethodKind, MirComponent, MirConst,
            MirEnumVariant, MirExpr, MirField, MirHostImport, MirLValue, MirPattern,
            MirQueryAccess, MirQueryChain, MirQueryTerm, MirRelationTarget, MirResParam,
            MirResource, MirScheduleEntry, MirSink, MirStmt, MirSystem,
        };
        extern "C" fn dummy_step(_: usize) {}
        let f32_field = |name: &str, offset: u32| MirField {
            name: name.into(),
            ty: MirType::F32,
            offset,
            size: 4,
            align: 4,
            type_hash: 0,
            type_tag: 0,
            is_padding: false,
        };
        let tagged_ty = MirType::TaggedEnum {
            name: "Shape".into(),
            size: 16,
            align: 4,
            variants: vec![
                MirEnumVariant {
                    name: "Empty".into(),
                    discriminant: 0,
                    payload_offset: 0,
                    fields: vec![],
                },
                MirEnumVariant {
                    name: "Circle".into(),
                    discriminant: 1,
                    payload_offset: 4,
                    fields: vec![f32_field("radius", 4)],
                },
            ],
        };
        let surf_ty = MirType::Struct {
            name: "SurfaceParams".into(),
            size: 64,
            align: 4,
            fields: vec![f32_field("roughness", 20)],
        };

        let mut mir = MirModule {
            name: "test::p2_jit_features".into(),
            enums: vec![tagged_ty.clone()],
            components: vec![MirComponent {
                name: "SurfaceParams".into(),
                size: 64,
                align: 4,
                flags: 0,
                schema_hash: 0,
                is_extern: true,
                immutable: false,
                fields: vec![f32_field("roughness", 20)],
                required_comps: vec![],
                default_bytes: vec![0; 64],
                enum_variants: None,
                tagged_variants: None,
            }],
            resources: vec![
                MirResource {
                    name: "SpatialWorld".into(),
                    size: 0,
                    align: 1,
                    schema_hash: 0,
                    is_extern: true,
                    is_opaque: true,
                    readonly: false,
                    fields: vec![],
                    default_bytes: vec![],
                },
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
            extern_fns: vec![HostFnSig {
                path: "spatial::step".into(),
                symbol: "kalpa_test_spatial_step".into(),
                params: vec![MirType::OpaqueResource("SpatialWorld".into())],
                param_modes: vec![ExternParamMode::RefMut],
                ret: MirType::Unit,
                rust_import_path: Some("spatial::step".into()),
                required_feature: None,
            }],
            host_imports: vec![MirHostImport {
                canonical_name: "SurfaceParams".into(),
                kind: HostItemKind::Component,
                rust_import_path: "kalpa_sync::SurfaceParams".into(),
                rust_plugin_path: Some("kalpa_sync::KalpaSyncPlugin".into()),
                is_sync_component: true,
            }],
            systems: vec![MirSystem {
                name: "tick".into(),
                is_par: false,
                fuel_limit: Some(500),
                params: vec![
                    MirResParam {
                        name: "world".into(),
                        res_name: "SpatialWorld".into(),
                        mutable: true,
                        is_extern: true,
                        is_opaque: true,
                        size: 0,
                        align: 1,
                        fields: vec![],
                    },
                    MirResParam {
                        name: "time".into(),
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
                queries: vec![
                    MirQueryChain {
                        query_idx: 0,
                        terms: vec![
                            MirQueryTerm {
                                term_idx: None,
                                col_idx: None,
                                comp_name: "Entity".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Entity,
                                binding: Some("e".into()),
                                ty: MirType::Entity,
                                sparse: false,
                                lazy_mut: false,
                            },
                            MirQueryTerm {
                                term_idx: Some(0),
                                col_idx: Some(0),
                                comp_name: "SurfaceParams".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Write,
                                binding: Some("s".into()),
                                ty: surf_ty.clone(),
                                sparse: false,
                                lazy_mut: false,
                            },
                        ],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: None,
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::ForEach {
                            body: vec![
                                MirStmt::ForRange {
                                    var: "k".into(),
                                    start: MirExpr::Literal(MirConst::I32(0)),
                                    end: MirExpr::Literal(MirConst::I32(4)),
                                    inclusive: false,
                                    static_trip_count: Some(4),
                                    body: vec![],
                                },
                                MirStmt::Assign {
                                    target: MirLValue::Field {
                                        base: Box::new(MirLValue::QueryCol {
                                            query_idx: 0,
                                            term_idx: 0,
                                            col_idx: 0,
                                            is_opt: false,
                                            sparse: false,
                                            ty: surf_ty.clone(),
                                        }),
                                        offset: 20,
                                        ty: MirType::F32,
                                    },
                                    op: crate::mir::AssignOp::Assign,
                                    expr: MirExpr::FrameTimeWrappedSecs {
                                        res_idx: 1,
                                        period: Box::new(MirExpr::Literal(MirConst::F32(2.0))),
                                    },
                                },
                            ],
                        },
                    },
                    MirQueryChain {
                        query_idx: 1,
                        terms: vec![MirQueryTerm {
                            term_idx: Some(0),
                            col_idx: Some(0),
                            comp_name: "SurfaceParams".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Read,
                            binding: Some("c".into()),
                            ty: surf_ty.clone(),
                            sparse: false,
                            lazy_mut: false,
                        }],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: Some(MirRelationTarget {
                            rel_name: "ChildOf".into(),
                            is_builtin_child_of: true,
                            target_expr: MirExpr::Literal(MirConst::U64(0)),
                        }),
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::Count,
                    },
                ],
                body: vec![
                    MirStmt::QueryChain(Box::new(MirQueryChain {
                        query_idx: 0,
                        terms: vec![
                            MirQueryTerm {
                                term_idx: None,
                                col_idx: None,
                                comp_name: "Entity".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Entity,
                                binding: Some("e".into()),
                                ty: MirType::Entity,
                                sparse: false,
                                lazy_mut: false,
                            },
                            MirQueryTerm {
                                term_idx: Some(0),
                                col_idx: Some(0),
                                comp_name: "SurfaceParams".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Write,
                                binding: Some("s".into()),
                                ty: surf_ty.clone(),
                                sparse: false,
                                lazy_mut: false,
                            },
                        ],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: None,
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::ForEach {
                            body: vec![
                                MirStmt::ForRange {
                                    var: "k".into(),
                                    start: MirExpr::Literal(MirConst::I32(0)),
                                    end: MirExpr::Literal(MirConst::I32(4)),
                                    inclusive: false,
                                    static_trip_count: Some(4),
                                    body: vec![],
                                },
                                MirStmt::Assign {
                                    target: MirLValue::Field {
                                        base: Box::new(MirLValue::QueryCol {
                                            query_idx: 0,
                                            term_idx: 0,
                                            col_idx: 0,
                                            is_opt: false,
                                            sparse: false,
                                            ty: surf_ty.clone(),
                                        }),
                                        offset: 20,
                                        ty: MirType::F32,
                                    },
                                    op: crate::mir::AssignOp::Assign,
                                    expr: MirExpr::FrameTimeWrappedSecs {
                                        res_idx: 1,
                                        period: Box::new(MirExpr::Literal(MirConst::F32(2.0))),
                                    },
                                },
                            ],
                        },
                    })),
                    MirStmt::Let {
                        name: "rel_cnt".into(),
                        ty: MirType::Usize,
                        mutable: false,
                        expr: MirExpr::QueryExpr(Box::new(MirQueryChain {
                            query_idx: 1,
                            terms: vec![MirQueryTerm {
                                term_idx: Some(0),
                                col_idx: Some(0),
                                comp_name: "SurfaceParams".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Read,
                                binding: Some("c".into()),
                                ty: surf_ty,
                                sparse: false,
                                lazy_mut: false,
                            }],
                            filter: None,
                            named_target: None,
                            entity_target: None,
                            relation_target: Some(MirRelationTarget {
                                rel_name: "ChildOf".into(),
                                is_builtin_child_of: true,
                                target_expr: MirExpr::Literal(MirConst::U64(0)),
                            }),
                            probe_label: None,
                            parallel: false,
                            is_message: false,
                            needs_param_set: false,
                            bind_result: None,
                            sink: MirSink::Count,
                        })),
                    },
                    MirStmt::Let {
                        name: "ext".into(),
                        ty: MirType::Unit,
                        mutable: false,
                        expr: MirExpr::ExternFnCall {
                            path: "spatial::step".into(),
                            symbol: "kalpa_test_spatial_step".into(),
                            params: vec![MirType::OpaqueResource("SpatialWorld".into())],
                            param_modes: vec![ExternParamMode::RefMut],
                            ret: MirType::Unit,
                            args: vec![MirExpr::ResRead {
                                res_idx: 0,
                                ty: MirType::OpaqueResource("SpatialWorld".into()),
                            }],
                        },
                    },
                    MirStmt::Let {
                        name: "sh".into(),
                        ty: tagged_ty.clone(),
                        mutable: false,
                        expr: MirExpr::TaggedEnumLit {
                            ty: tagged_ty.clone(),
                            variant: "Circle".into(),
                            discriminant: 1,
                            size: 16,
                            default_bytes: Vec::new(),
                            field_writes: vec![(4, MirExpr::Literal(MirConst::F32(3.0)))],
                        },
                    },
                    MirStmt::Match {
                        scrutinee: MirExpr::Local {
                            name: "sh".into(),
                            ty: tagged_ty.clone(),
                        },
                        scrutinee_ty: tagged_ty,
                        arms: vec![
                            (
                                MirPattern::VariantStruct {
                                    discriminant: 1,
                                    bindings: vec![("radius".into(), "r".into(), 4, MirType::F32)],
                                },
                                vec![MirStmt::Log {
                                    level: 2,
                                    fmt: "r={}".into(),
                                    args: vec![MirExpr::Local {
                                        name: "r".into(),
                                        ty: MirType::F32,
                                    }],
                                }],
                            ),
                            (MirPattern::Wildcard, vec![]),
                        ],
                    },
                    MirStmt::Let {
                        name: "gp_ok".into(),
                        ty: MirType::Bool,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 2,
                            kind: InputMethodKind::GamepadPressed,
                            code: 0,
                        },
                    },
                    MirStmt::Let {
                        name: "gp_trig".into(),
                        ty: MirType::F32,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 2,
                            kind: InputMethodKind::GamepadLeftTrigger,
                            code: 0,
                        },
                    },
                    MirStmt::Let {
                        name: "gp_stick".into(),
                        ty: MirType::Vec2,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 2,
                            kind: InputMethodKind::GamepadLeftStick,
                            code: 0,
                        },
                    },
                    MirStmt::Let {
                        name: "dyn_lim".into(),
                        ty: MirType::I32,
                        mutable: false,
                        expr: MirExpr::Literal(MirConst::I32(3)),
                    },
                    MirStmt::ForRange {
                        var: "i".into(),
                        start: MirExpr::Literal(MirConst::I32(0)),
                        end: MirExpr::Local {
                            name: "dyn_lim".into(),
                            ty: MirType::I32,
                        },
                        inclusive: false,
                        static_trip_count: None,
                        body: vec![],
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
        crate::mir::passes::run_passes(&mut mir).expect("mir passes");
        let (compiled, clif) = compile_jit_with_clif(
            &mir,
            &[("kalpa_test_spatial_step", dummy_step as *const u8)],
        )
        .expect("compile_jit");
        let tick_clif = fn_section(&clif, "tick");
        let cb0_clif = fn_section(&clif, "chunk_cb_0");
        assert!(
            tick_clif.contains("iconst.i32 500"),
            "custom @fuel(500) must initialize tick fuel:\n{tick_clif}"
        );
        assert!(
            cb0_clif.contains("iconst.i32 500"),
            "sequential chunk_cb_0 must carry @fuel(500) fallback while sharing caller fuel_ptr:\n{cb0_clif}"
        );
        assert!(
            cb0_clif.contains("fcmp.f32 ne"),
            "sync SurfaceParams write must guard Changed<T> with fcmp.f32 ne:\n{cb0_clif}"
        );
        assert!(
            cb0_clif.contains("floor ") && cb0_clif.contains("fdemote."),
            "FrameTimeWrappedSecs must compute wrapped_secs in f64 and fdemote:\n{cb0_clif}"
        );
        assert_eq!(compiled.metadata.system_names, vec!["tick"]);
    }
}
