//! Cranelift IR emission for `kalpa_module_init`, systems, observers, helpers, queries,
//! control flow, and the 512-byte zero-heap stack log formatter.
//!
//! # Intent
//!
//! Compile every executable unit in a [`MirModule`] (`kalpa_module_init`, helper `fn`s,
//! `sys` entry points, `on` observers, and Slot 2 `ChunkCallbackFn` callbacks) into verified
//! Cranelift IR that integrates directly with `kalpa_runtime`'s 13-slot C ABI.
//!
//! # How It Delivers
//!
//! ## 1. Key Concepts for Readers New to Cranelift
//!
//! - **SSA values & `Variable`s:** Cranelift IR is in Static Single Assignment (SSA) form.
//!   Mutable locals (`loop_fuel`, `dirty_mask`, `let mut x`) are declared as `Variable`s
//!   via `declare_var`, written with `def_var`, and read with `use_var`; Cranelift inserts
//!   block phi parameters automatically once blocks are sealed (`seal_block`).
//! - **Block sealing:** Every basic block must be sealed once all of its predecessors are
//!   emitted. Acyclic branches seal right after switching to the target; loops seal their
//!   header block *after* emitting the back-edge `jump(hdr)`.
//! - **Aggregate representation:** Scalars live in Cranelift registers (`Value`); aggregates
//!   (`vec*`, `quat`, `mat4`, structs, arrays, `InlineStr`, `PodTag` options) are passed and
//!   returned by pointer (`ptr_ty`).
//!
//! ## 2. Host ABI Dispatch (`AbiSlot`)
//!
//! All host calls go indirectly through the function pointer table cached in `__kalpa_rt[0..104]`:
//!
//! ```text
//!   Slot  Name               Caller          Purpose
//!   ────  ─────────────────  ──────────────  ───────────────────────────────────────────
//!     0   register_module    init_func       Type/state pass & system/observer pass
//!     1   resolve_handle     init_func       Name + schema_hash -> dense HandleId
//!     2   for_each_chunk     query chains    Unified SEQ / PAR chunk push (ECS & msgs)
//!     4   res_ptr            ResRead/LValue  Declared POD singleton resource pointer
//!     5   entity_get         .entity(id)     Lazy O(1) lookup (`is_mut=0` guard, `1` write)
//!     6   cmd_flush_or_grow  cmd.rs          Grow chunk CmdBuf or flush stack command scope
//!    12   log_or_fault       log / guards    Structured tracing log (zero-heap, <=512 B)
//! ```
//!
//! ## 3. Unified Slot 2 `ChunkView` (64 B) & `ColView` (32 B) Layout
//!
//! ```text
//!   ChunkView (64 B, align 8)                ColView (32 B, align 8)
//!   ┌───────────────────────────────────┐    ┌───────────────────────────────────┐
//!   │ +0  sys_ctx: *mut SysCtx          │    │ +0  ptr: *mut u8  (or *const *mut │
//!   │ +8  entities: *const EntityBits   │    │                   u8 if SPARSE)   │
//!   │ +16 cols: *const ColView ─────────┼───►│ +8  added_ticks: *const u32       │
//!   │ +24 cmd_buf: *mut CmdBuf          │    │ +16 changed_ticks: *mut u32       │
//!   │ +32 len: usize                    │    │ +24 stride: u32                   │
//!   │ +40 col_count: u32                │    │ +28 flags: u32                    │
//!   │ +44 last_run_tick: u32            │    └───────────────────────────────────┘
//!   │ +48 this_run_tick: u32            │
//!   │ +52 flags: u32                    │    ChunkCallbackFn returns u64:
//!   │ +56 dirty_col_mask: u64           │      bits 0..=62 -> modified columns
//!   └───────────────────────────────────┘      bit  63     -> CHUNK_STOP (.any())
//! ```
//!
//! # Constraints & Order of Operations
//!
//! 1. **Function prologue:** `emit_jit_fn` allocates the entry block, binds parameters, seals
//!    `entry`, and initializes the per-invocation `loop_fuel` register to `JIT_LOOP_FUEL` (`65_536`).
//! 2. **Query lowering split:**
//!    - `.entity(target)` chains lower inline via Slot 5 (`entity_get`), reading with `is_mut=0`
//!      for presence/filter checks and calling `is_mut=1` only on write targets.
//!    - Chunk-pushed chains (`query(...)` and `messages<M>()`) pack outer captures + sink result
//!      into a caller-stack `user_data` struct, invoke Slot 2 (`for_each_chunk`), and push a
//!      `PendingChunkCb` to `chunk_cb_queue` (drained after systems/observers in `compile_jit_inner`).
//! 3. **Selective `Changed<T>` marking:** Write columns in `ChunkCallbackFn` are read untracked
//!    and only stamp `changed_ticks[row] = this_run_tick` + set bit `col_idx` in `dirty_mask_var`
//!    when an assignment executes on a row passing `.filter(...)`.
//! 4. **Zero-heap stack logging:** `emit_stack_log` formats into a 512 B stack slot using
//!    Granlund–Montgomery reciprocal division (`emit_div_rem_10`, zero `udiv`) and UTF-8
//!    continuation-byte boundary backing up, then calls Slot 12.
//!
//! # Outcomes
//!
//! Every emitted function passes `cranelift_codegen::verifier::verify_function`, writes its
//! machine code into `JITModule`, and drops its Cranelift `Context` immediately.
//!
//! # Examples
//!
//! ```text
//! Before (Kratu):
//!   @par sys move_it {
//!       let n = query(tf: &mut Transform).filter(|c| c.tf.translation.x > 0.0).update(|c| {
//!           c.tf.translation.x += 1.0;
//!       });
//!   }
//!
//! After (emitted Cranelift functions):
//!   1. `__kalpa_sys_..._move_it(sys_ctx)`:
//!        packs `user_data = { count: 0 }` on stack -> calls Slot 2 `for_each_chunk(..., FOR_EACH_PAR, chunk_cb_0, &ud)`
//!   2. `chunk_cb_0(chunk_ptr, ud_ptr) -> u64`:
//!        hoists ColView[0], loops `row in 0..chunk.len`, branches on `x > 0.0`, writes `x += 1.0`,
//!        stamps `changed_ticks[row] = this_run_tick`, sets bit 0 in `dirty_mask`, `atomic_rmw.add` count, returns `dirty_mask`.
//! ```

use std::collections::HashMap;
use std::convert::Infallible;
use std::mem::{offset_of, size_of};

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types as clif_types;
use cranelift_codegen::ir::{self, AtomicRmwOp, InstBuilder, MemFlagsData, StackSlot, Value};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module, ModuleError, ModuleReloc};
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, ChunkView, CmdBuf, ColView, FOR_EACH_PAR, FOR_EACH_SEQ, KalpaHostApi,
    KalpaResult, LOG_LEVEL_ERROR, LOG_LEVEL_TRACE, OBS_CTX_STOP_PROPAGATE,
    RelationTargetQueryEnv,
};

use super::data::{
    ModuleData, RT_HANDLES_OFFSET, RT_HOST_CTX_OFFSET, RT_MOD_CTX_OFFSET, WhenWrapperPlan,
    collect_query_captured_locals, collect_query_opaque_res,
};
use super::expr::{
    alloc_stack_slot, clif_scalar_type, emit_mem_copy, emit_mem_zero, load_val_from_mem,
    store_val_to_mem, vec_lanes,
};
use super::types::{JIT_LOOP_FUEL, JIT_STACK_LOG_CAP, KratuError};
use super::{
    cached_fast_isa, chunk_cb_signature, helper_signature, init_signature, make_sig,
    observer_signature, system_signature,
};
use crate::mir::passes::query_uses_entity;
use crate::mir::{
    AssignOp, BinOp, MirExpr, MirHelperFn, MirLValue, MirModule, MirObserver, MirPattern,
    MirQueryAccess, MirQueryChain, MirQueryTerm, MirResParam, MirSink, MirStmt, MirSystem, MirType,
    OptionLayout, align_up,
};

/// Frozen host ABI function-table slots invoked by Kratu JIT code.
///
/// Unused slots (`3` pull iterator, `7..=9` `ModHeap`, `10` async tasks, `11` cross-module
/// exports) are intentionally omitted because Kratu JIT is 100% zero-heap and direct-links
/// pure host leaf symbols instead.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AbiSlot {
    RegisterModule = 0,
    ResolveHandle = 1,
    ForEachChunk = 2,
    ResPtr = 4,
    EntityGet = 5,
    CmdFlushOrGrow = 6,
    LogOrFault = 12,
}

impl AbiSlot {
    /// Byte offset of this slot's cached function pointer inside `__kalpa_rt`.
    pub(crate) const fn rt_offset(self) -> i32 {
        (self as i32) * 8
    }

    /// Builds the native C ABI [`ir::Signature`] matching `CONTRACTS.md §1.4`.
    pub(crate) fn signature(self, module: &JITModule) -> ir::Signature {
        let p = module.target_config().pointer_type();
        let (i8t, i32t, i64t) = (clif_types::I8, clif_types::I32, clif_types::I64);
        match self {
            Self::RegisterModule => make_sig(module, &[p, p], &[i32t]),
            Self::ResolveHandle => make_sig(module, &[p, i32t, p, p, i64t, p], &[i32t]),
            Self::ForEachChunk => make_sig(module, &[p, i32t, i32t, p, p], &[i32t]),
            Self::ResPtr => make_sig(module, &[p, i32t, i8t], &[p]),
            Self::EntityGet => make_sig(module, &[p, i32t, i64t, i32t, i8t], &[p]),
            Self::CmdFlushOrGrow => make_sig(module, &[p, p, p], &[i32t]),
            Self::LogOrFault => make_sig(module, &[p, i32t, p, p, p, p], &[]),
        }
    }
}

/// How a local variable or captured outer binding is materialized in Cranelift IR.
#[derive(Clone)]
pub(crate) enum LocalBinding {
    Scalar {
        var: Variable,
        ty: MirType,
        mutable: bool,
    },
    Stack {
        slot: StackSlot,
        ptr_ty: ir::Type,
    },
    Ptr {
        addr: Value,
        ty: MirType,
    },
    UserDataScalar {
        ud_ptr: Value,
        offset: i32,
        ty: MirType,
        mutable: bool,
    },
    UserDataPtr {
        ud_ptr: Value,
        offset: i32,
    },
    SimdVec {
        var: Variable,
        ty: MirType,
    },
}

impl LocalBinding {
    /// Reads the SSA value (scalar register value or aggregate pointer) of this binding.
    pub(crate) fn read(&self, ctx: &mut FnEmitCtx<'_, '_>) -> Value {
        match self {
            Self::Scalar { var, .. } => ctx.builder.use_var(*var),
            Self::Stack { slot, ptr_ty } => ctx.builder.ins().stack_addr(*ptr_ty, *slot, 0),
            Self::Ptr { addr, ty } => load_val_from_mem(&mut ctx.builder, *addr, ty),
            Self::UserDataScalar {
                ud_ptr, offset, ty, ..
            } => {
                let cty = clif_scalar_type(ty).unwrap_or(ctx.ptr_ty);
                ctx.load(cty, *ud_ptr, *offset)
            }
            Self::UserDataPtr { ud_ptr, offset } => ctx.load(ctx.ptr_ty, *ud_ptr, *offset),
            Self::SimdVec { var, ty } => {
                let v = ctx.builder.use_var(*var);
                ctx.alloc_and_store_f32x4(ty, v)
            }
        }
    }

    /// Returns a memory address for this binding (spilling a register scalar onto a stack
    /// slot if needed so field/index l-value arithmetic always has a valid base pointer).
    pub(crate) fn ensure_addr(&self, ctx: &mut FnEmitCtx<'_, '_>, ty: &MirType) -> Value {
        match self {
            Self::Stack { slot, ptr_ty } => ctx.builder.ins().stack_addr(*ptr_ty, *slot, 0),
            Self::Ptr { addr, .. } => *addr,
            Self::UserDataPtr { ud_ptr, offset } => ctx.load(ctx.ptr_ty, *ud_ptr, *offset),
            Self::UserDataScalar { ud_ptr, offset, .. } => ctx.ptr_add(*ud_ptr, i64::from(*offset)),
            Self::Scalar { var, .. } => {
                let (sz, al) = ty.layout();
                let addr = ctx.alloc_stack_buf(sz, al);
                let v = ctx.builder.use_var(*var);
                store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, addr, ty, v);
                addr
            }
            Self::SimdVec { var, ty: vty } => {
                let v = ctx.builder.use_var(*var);
                ctx.alloc_and_store_f32x4(vty, v)
            }
        }
    }
}

/// Per-row runtime pointers cached for one data column inside a `ChunkCallbackFn`.
#[derive(Clone)]
pub(crate) struct ChunkColRuntime {
    pub(crate) col_idx: u32,
    pub(crate) row_ptr: Option<Value>,
    pub(crate) opt_is_some: Option<Value>,
    pub(crate) changed_ticks_ptr: Option<Value>,
    pub(crate) non_null: bool,
    pub(crate) comp_name: String,
}

/// One arm of a value-producing `match` expression: `(pattern, body_stmts, optional_tail_expr)`.
pub(crate) type MatchExprArm = (MirPattern, Vec<MirStmt>, Option<Box<MirExpr>>);

/// Lazily declared module-local outlined helpers shared across all functions in one [`MirModule`].
#[derive(Default)]
pub(crate) struct OutlinedHelpers {
    pub(crate) fault_log_fn: Option<FuncId>,
    pub(crate) log_fn: Option<FuncId>,
    pub(crate) mem_zero_fn: Option<FuncId>,
    pub(crate) mem_copy_fn: Option<FuncId>,
    pub(crate) cmd_ensure_fn: Option<FuncId>,
    pub(crate) cmd_flush_fn: Option<FuncId>,
    pub(crate) fmt_bytes_fn: Option<FuncId>,
    pub(crate) fmt_u64_fn: Option<FuncId>,
    pub(crate) fmt_f64_fn: Option<FuncId>,
}

/// Module-wide mutable compilation state shared across all functions in one [`MirModule`].
pub(crate) struct SharedEmitEnv<'a> {
    pub(crate) mir: &'a MirModule,
    pub(crate) mod_prefix: String,
    pub(crate) helper_funcs: &'a HashMap<String, FuncId>,
    pub(crate) host_syms: &'a HashMap<&'a str, *const u8>,
    pub(crate) leaf_funcs: HashMap<String, FuncId>,
    pub(crate) outlined: OutlinedHelpers,
    pub(crate) chunk_cb_queue: Vec<PendingChunkCb>,
    pub(crate) next_cb_id: u32,
    pub(crate) cranelift_ctx: cranelift_codegen::Context,
    pub(crate) fb_ctx: FunctionBuilderContext,
}

/// Currently active query scope for resolving `QueryEntity` and `QueryColRead` expressions.
#[derive(Clone)]
pub(crate) enum ActiveQuery {
    Chunk {
        entity: Value,
        cols: Vec<ChunkColRuntime>,
    },
    Entity {
        target_bits: Value,
    },
}

/// Description of one outer local captured into a `ChunkCallbackFn`'s stack `user_data` buffer.
#[derive(Clone)]
pub(crate) struct CaptureItem {
    pub(crate) name: String,
    pub(crate) ty: MirType,
    pub(crate) offset: i32,
    pub(crate) is_scalar: bool,
    pub(crate) mutable: bool,
}

/// Deferred work item describing a `ChunkCallbackFn` queued while lowering a query chain.
pub(crate) struct PendingChunkCb {
    pub(crate) cb_id: u32,
    pub(crate) func_id: FuncId,
    pub(crate) chain: MirQueryChain,
    pub(crate) captures: Vec<CaptureItem>,
    pub(crate) sink_offset: Option<i32>,
    pub(crate) sink_ty: Option<MirType>,
    pub(crate) single_count_offset: Option<i32>,
    pub(crate) named_offset: Option<(i32, u32)>,
    pub(crate) evt_target_offset: Option<i32>,
    pub(crate) evt_payload_offset: Option<(i32, MirType)>,
    pub(crate) fuel_offset: Option<i32>,
    pub(crate) fuel_limit: u32,
    pub(crate) opaque_res_captures: Vec<(u32, i32)>,
    pub(crate) in_state_map: HashMap<String, u32>,
}

/// Register-hoisted `MirSink::Reduce` accumulator flushed once on chunk callback exit.
#[derive(Clone)]
pub(crate) enum ReduceFlush {
    Scalar {
        var: Variable,
        ud_ptr: Value,
        offset: i32,
    },
    SimdVec {
        var: Variable,
        acc_ptr: Value,
        ty: MirType,
    },
}

/// Target blocks for `continue` (`step_block`) and `break` (`exit_block`) inside `for` loops.
#[derive(Clone, Copy)]
pub(crate) struct LoopTargets {
    pub(crate) step_block: ir::Block,
    pub(crate) exit_block: ir::Block,
}

/// Per-function Cranelift IR emission state shared across `emit.rs`, `expr.rs`, and `cmd.rs`.
pub(crate) struct FnEmitCtx<'a, 'b> {
    pub(crate) module: &'a mut JITModule,
    pub(crate) data: &'a mut ModuleData,
    pub(crate) mir: &'a MirModule,
    pub(crate) mod_prefix: &'a str,
    pub(crate) builder: FunctionBuilder<'b>,
    pub(crate) ptr_ty: ir::Type,
    pub(crate) rt_gv: ir::GlobalValue,
    pub(crate) strs_gv: ir::GlobalValue,
    pub(crate) defaults_gv: Option<ir::GlobalValue>,
    pub(crate) sys_ctx: Option<Value>,
    pub(crate) chunk_cmd_buf: Option<Value>,
    pub(crate) chunk_this_run_tick: Option<Value>,
    pub(crate) dirty_mask_var: Option<Variable>,
    pub(crate) loop_fuel_var: Variable,
    pub(crate) fuel_limit: u32,
    pub(crate) fuel_ptr: Option<Value>,
    pub(crate) opaque_res_ptrs: HashMap<u32, Value>,
    pub(crate) ro_res_ptrs: HashMap<u32, Value>,
    pub(crate) locals: HashMap<String, LocalBinding>,
    pub(crate) queries: HashMap<u32, ActiveQuery>,
    pub(crate) in_state_map: &'a HashMap<String, u32>,
    pub(crate) event_payload: Option<(Value, MirType)>,
    pub(crate) event_target: Option<Value>,
    pub(crate) loop_stack: Vec<LoopTargets>,
    pub(crate) helper_funcs: &'a HashMap<String, FuncId>,
    pub(crate) leaf_funcs: &'a mut HashMap<String, FuncId>,
    pub(crate) outlined: &'a mut OutlinedHelpers,
    pub(crate) host_syms: &'a HashMap<&'a str, *const u8>,
    pub(crate) chunk_cb_queue: &'a mut Vec<PendingChunkCb>,
    pub(crate) next_cb_id: &'a mut u32,
    pub(crate) helper_ret_out: Option<(Value, MirType)>,
    pub(crate) is_helper_fn: bool,
    pub(crate) is_chunk_cb: bool,
    pub(crate) chunk_row_exit: Option<ir::Block>,
    pub(crate) abi_sigs: [Option<ir::SigRef>; 13],
    pub(crate) chunk_count_flush: Option<(Variable, Value, i32, bool)>,
    pub(crate) chunk_reduce_flush: Option<ReduceFlush>,
    pub(crate) straight_line_dirty: Option<(u32, u64)>,
    pub(crate) dm_hoisted_mask: u64,
    pub(crate) sincos_cache: Vec<(ir::Block, Value, Value, Value)>,
    pub(crate) f32_mul_const_cache: Vec<(ir::Block, Value, u32, Value)>,
}

/// Emits a counted loop `for idx in start..limit` (`unsigned <`), sealing header & body blocks.
pub(crate) fn emit_counted_loop<F>(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    start: Value,
    limit: Value,
    mut body: F,
) where
    F: FnMut(&mut FunctionBuilder<'_>, Value),
{
    let idx_var = builder.declare_var(ptr_ty);
    builder.def_var(idx_var, start);
    let (hdr, body_b, done_b) = (
        builder.create_block(),
        builder.create_block(),
        builder.create_block(),
    );
    builder.ins().jump(hdr, &[]);

    builder.switch_to_block(hdr);
    let cur = builder.use_var(idx_var);
    let cond = builder.ins().icmp(IntCC::UnsignedLessThan, cur, limit);
    builder.ins().brif(cond, body_b, &[], done_b, &[]);

    builder.switch_to_block(body_b);
    builder.seal_block(body_b);
    body(builder, cur);
    let next = builder.ins().iadd_imm_s(cur, 1);
    builder.def_var(idx_var, next);
    builder.ins().jump(hdr, &[]);
    builder.seal_block(hdr);

    builder.switch_to_block(done_b);
    builder.seal_block(done_b);
}

impl<'a, 'b> FnEmitCtx<'a, 'b> {
    /// Initializes a per-function IR emission context, importing `__kalpa_rt`,
    /// `__kalpa_strs`, and `__kalpa_defaults` globals and declaring `loop_fuel_var`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        module: &'a mut JITModule,
        data: &'a mut ModuleData,
        mir: &'a MirModule,
        mod_prefix: &'a str,
        mut builder: FunctionBuilder<'b>,
        in_state_map: &'a HashMap<String, u32>,
        helper_funcs: &'a HashMap<String, FuncId>,
        leaf_funcs: &'a mut HashMap<String, FuncId>,
        outlined: &'a mut OutlinedHelpers,
        host_syms: &'a HashMap<&'a str, *const u8>,
        chunk_cb_queue: &'a mut Vec<PendingChunkCb>,
        next_cb_id: &'a mut u32,
    ) -> Self {
        let ptr_ty = module.target_config().pointer_type();
        let rt_gv = module.declare_data_in_func(data.rt_data, builder.func);
        let strs_gv = module.declare_data_in_func(data.strs_data, builder.func);
        let defaults_gv = data
            .defaults_data
            .map(|dd| module.declare_data_in_func(dd, builder.func));
        let loop_fuel_var = builder.declare_var(clif_types::I32);
        Self {
            module,
            data,
            mir,
            mod_prefix,
            builder,
            ptr_ty,
            rt_gv,
            strs_gv,
            defaults_gv,
            sys_ctx: None,
            chunk_cmd_buf: None,
            chunk_this_run_tick: None,
            dirty_mask_var: None,
            loop_fuel_var,
            fuel_limit: JIT_LOOP_FUEL,
            fuel_ptr: None,
            opaque_res_ptrs: HashMap::new(),
            ro_res_ptrs: HashMap::new(),
            locals: HashMap::new(),
            queries: HashMap::new(),
            in_state_map,
            event_payload: None,
            event_target: None,
            loop_stack: Vec::new(),
            helper_funcs,
            leaf_funcs,
            outlined,
            host_syms,
            chunk_cb_queue,
            next_cb_id,
            helper_ret_out: None,
            is_helper_fn: false,
            is_chunk_cb: false,
            chunk_row_exit: None,
            abi_sigs: [None; 13],
            chunk_count_flush: None,
            chunk_reduce_flush: None,
            straight_line_dirty: None,
            dm_hoisted_mask: 0,
            sincos_cache: Vec::new(),
            f32_mul_const_cache: Vec::new(),
        }
    }

    // --- Zero-Cost Cranelift IR Shorthands ---

    /// Initializes the per-invocation `loop_fuel` register to `limit`
    /// and allocates a 4-byte stack slot so helper calls & sequential chunk callbacks share it.
    pub(crate) fn init_fuel_with_slot_limit(&mut self, limit: u32) {
        self.fuel_limit = limit;
        let fuel = self.i32(i64::from(limit));
        self.builder.def_var(self.loop_fuel_var, fuel);
        let fp = self.alloc_stack_buf(4, 4);
        self.fuel_ptr = Some(fp);
    }

    /// Initializes the per-invocation `loop_fuel` register to [`JIT_LOOP_FUEL`] (`65_536`)
    /// and allocates a 4-byte stack slot so helper calls & sequential chunk callbacks share it.
    pub(crate) fn init_fuel_with_slot(&mut self) {
        self.init_fuel_with_slot_limit(JIT_LOOP_FUEL);
    }

    /// Caches live resource pointers for `extern opaque resource` parameters once at entry.
    pub(crate) fn cache_opaque_res_ptrs(
        &mut self,
        params: &[MirResParam],
    ) -> Result<(), KratuError> {
        for (idx, rp) in params.iter().enumerate() {
            if rp.is_opaque {
                let ptr = self.call_res_ptr(idx as u32, rp.mutable)?;
                self.opaque_res_ptrs.insert(idx as u32, ptr);
            }
        }
        Ok(())
    }

    /// Caches read-only non-opaque resource pointers (`!mutable`) that are read at least twice
    /// in the top-level body (e.g. `InputSnapshot` across many `is_pressed` checks) so Slot 4 is
    /// called once instead of dozens of times.
    pub(crate) fn cache_hot_ro_res_ptrs(
        &mut self,
        params: &[MirResParam],
        body: &[MirStmt],
    ) -> Result<(), KratuError> {
        if params.is_empty() {
            return Ok(());
        }
        let mut counts = vec![0u32; params.len()];
        count_direct_ro_res_stmts(body, &mut counts);
        for (idx, rp) in params.iter().enumerate() {
            if !rp.is_opaque && !rp.mutable && counts[idx] >= 2 {
                let ptr = self.call_res_ptr(idx as u32, false)?;
                self.ro_res_ptrs.insert(idx as u32, ptr);
            }
        }
        Ok(())
    }

    /// Initializes `loop_fuel_var` by loading from an outer `fuel_ptr` (`*mut u32`).
    pub(crate) fn init_fuel_from_ptr(&mut self, fp: Value) {
        self.fuel_ptr = Some(fp);
        let fallback = self.fuel_limit;
        let nn = self.is_non_null(fp);
        let v = self.emit_branch(
            nn,
            clif_types::I32,
            |ctx| ctx.load(clif_types::I32, fp, 0),
            |ctx| ctx.i32(i64::from(fallback)),
        );
        self.builder.def_var(self.loop_fuel_var, v);
    }

    /// Flushes `loop_fuel_var` back to `*fuel_ptr` before helper/chunk calls or helper return.
    pub(crate) fn flush_fuel_to_ptr(&mut self) {
        if let Some(fp) = self.fuel_ptr {
            let cur = self.builder.use_var(self.loop_fuel_var);
            let nn = self.is_non_null(fp);
            self.emit_if(nn, |ctx| {
                ctx.store(cur, fp, 0);
            });
        }
    }

    /// Reloads `loop_fuel_var` from `*fuel_ptr` after a helper or sequential chunk call returns.
    pub(crate) fn reload_fuel_from_ptr(&mut self) {
        if let Some(fp) = self.fuel_ptr {
            let nn = self.is_non_null(fp);
            let v = self.emit_branch(
                nn,
                clif_types::I32,
                |ctx| ctx.load(clif_types::I32, fp, 0),
                |ctx| ctx.builder.use_var(ctx.loop_fuel_var),
            );
            self.builder.def_var(self.loop_fuel_var, v);
        }
    }

    /// Emits an `I8` constant.
    pub(crate) fn i8(&mut self, v: i64) -> Value {
        self.builder.ins().iconst(clif_types::I8, v)
    }

    /// Emits an `I32` constant.
    pub(crate) fn i32(&mut self, v: i64) -> Value {
        self.builder.ins().iconst(clif_types::I32, v)
    }

    /// Emits an `I64` constant.
    pub(crate) fn i64(&mut self, v: i64) -> Value {
        self.builder.ins().iconst(clif_types::I64, v)
    }

    /// Emits a target-pointer-width integer constant.
    pub(crate) fn ptr_const(&mut self, v: i64) -> Value {
        self.builder.ins().iconst(self.ptr_ty, v)
    }

    /// Loads `ty` from `ptr + offset`.
    pub(crate) fn load(&mut self, ty: ir::Type, ptr: Value, offset: i32) -> Value {
        self.builder
            .ins()
            .load(ty, MemFlagsData::new(), ptr, offset)
    }

    /// Stores `val` at `ptr + offset`.
    pub(crate) fn store(&mut self, val: Value, ptr: Value, offset: i32) {
        self.builder
            .ins()
            .store(MemFlagsData::new(), val, ptr, offset);
    }

    /// Adds a constant byte offset to `ptr` (eliding `iadd_imm` when `offset == 0`).
    pub(crate) fn ptr_add(&mut self, ptr: Value, offset: i64) -> Value {
        if offset == 0 {
            ptr
        } else {
            self.builder.ins().iadd_imm_s(ptr, offset)
        }
    }

    /// Returns `1` (`I8`) when `ptr == 0`.
    pub(crate) fn is_null(&mut self, ptr: Value) -> Value {
        self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0)
    }

    /// Returns `1` (`I8`) when `ptr != 0`.
    pub(crate) fn is_non_null(&mut self, ptr: Value) -> Value {
        self.builder.ins().icmp_imm_s(IntCC::NotEqual, ptr, 0)
    }

    /// Allocates an explicit stack slot of `(size, align)` and returns its base address.
    pub(crate) fn alloc_stack_buf(&mut self, size: u32, align: u32) -> Value {
        let ss = alloc_stack_slot(&mut self.builder, size, align);
        self.builder.ins().stack_addr(self.ptr_ty, ss, 0)
    }

    /// Logical NOT on normalized `bool` (`I8` `0`/`1` XOR `1`).
    pub(crate) fn bool_not(&mut self, v: Value) -> Value {
        let one = self.i8(1);
        self.builder.ins().bxor(v, one)
    }

    /// Interns `s` into `__kalpa_strs` and returns `(ptr, len)` SSA values.
    pub(crate) fn intern_str_ptr_len(&mut self, s: &str) -> (Value, Value) {
        let (off, len) = self.data.str_pool.intern(s);
        let base = self.builder.ins().symbol_value(self.ptr_ty, self.strs_gv);
        (
            self.ptr_add(base, i64::from(off)),
            self.ptr_const(i64::from(len)),
        )
    }

    /// Continues in a fresh sealed block when `cond != 0`, otherwise jumps to `fail_block`.
    pub(crate) fn guard_or_jump(&mut self, cond: Value, fail_block: ir::Block) {
        let next = self.builder.create_block();
        self.builder.ins().brif(cond, next, &[], fail_block, &[]);
        self.builder.switch_to_block(next);
        self.builder.seal_block(next);
    }

    /// Emits an `if cond { then_fn() } else { else_fn() }` diamond merging a `merge_ty` SSA value.
    pub(crate) fn emit_branch_res<E, F1, F2>(
        &mut self,
        cond: Value,
        merge_ty: ir::Type,
        then_fn: F1,
        else_fn: F2,
    ) -> Result<Value, E>
    where
        F1: FnOnce(&mut Self) -> Result<Value, E>,
        F2: FnOnce(&mut Self) -> Result<Value, E>,
    {
        let saved_dirty = self.straight_line_dirty;
        let (then_b, else_b, merge_b) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        self.builder.append_block_param(merge_b, merge_ty);
        self.builder.ins().brif(cond, then_b, &[], else_b, &[]);

        self.builder.switch_to_block(then_b);
        self.builder.seal_block(then_b);
        let tv = then_fn(self)?;
        self.builder.ins().jump(merge_b, &[tv.into()]);

        self.builder.switch_to_block(else_b);
        self.builder.seal_block(else_b);
        self.straight_line_dirty = saved_dirty;
        let ev = else_fn(self)?;
        self.builder.ins().jump(merge_b, &[ev.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        self.straight_line_dirty = saved_dirty;
        Ok(self.builder.block_params(merge_b)[0])
    }

    /// Infallible convenience wrapper over [`Self::emit_branch_res`].
    pub(crate) fn emit_branch<F1, F2>(
        &mut self,
        cond: Value,
        merge_ty: ir::Type,
        then_fn: F1,
        else_fn: F2,
    ) -> Value
    where
        F1: FnOnce(&mut Self) -> Value,
        F2: FnOnce(&mut Self) -> Value,
    {
        match self.emit_branch_res::<Infallible, _, _>(
            cond,
            merge_ty,
            |ctx| Ok(then_fn(ctx)),
            |ctx| Ok(else_fn(ctx)),
        ) {
            Ok(v) => v,
        }
    }

    /// Emits `if cond { body_fn() }` for side-effect-only guards.
    pub(crate) fn emit_if_res<E, F>(&mut self, cond: Value, body_fn: F) -> Result<(), E>
    where
        F: FnOnce(&mut Self) -> Result<(), E>,
    {
        let saved_dirty = self.straight_line_dirty;
        let (body_b, done_b) = (self.builder.create_block(), self.builder.create_block());
        self.builder.ins().brif(cond, body_b, &[], done_b, &[]);
        self.builder.switch_to_block(body_b);
        self.builder.seal_block(body_b);
        body_fn(self)?;
        self.builder.ins().jump(done_b, &[]);
        self.builder.switch_to_block(done_b);
        self.builder.seal_block(done_b);
        self.straight_line_dirty = saved_dirty;
        Ok(())
    }

    pub(crate) fn emit_if<F>(&mut self, cond: Value, body_fn: F)
    where
        F: FnOnce(&mut Self),
    {
        let Ok(()) = self.emit_if_res::<Infallible, _>(cond, |ctx| {
            body_fn(ctx);
            Ok(())
        });
    }

    /// Emits a fallible counted loop `for idx in start..limit` (`unsigned <`) with `&mut Self`.
    pub(crate) fn emit_counted_loop_try<F>(
        &mut self,
        start: Value,
        limit: Value,
        mut body: F,
    ) -> Result<(), KratuError>
    where
        F: FnMut(&mut Self, Value) -> Result<(), KratuError>,
    {
        let idx_var = self.builder.declare_var(self.ptr_ty);
        self.builder.def_var(idx_var, start);
        let (hdr, body_b, done_b) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        self.builder.ins().jump(hdr, &[]);

        self.builder.switch_to_block(hdr);
        let cur = self.builder.use_var(idx_var);
        let cond = self.builder.ins().icmp(IntCC::UnsignedLessThan, cur, limit);
        self.builder.ins().brif(cond, body_b, &[], done_b, &[]);

        let saved_dirty = self.straight_line_dirty;
        self.straight_line_dirty = None;
        self.builder.switch_to_block(body_b);
        self.builder.seal_block(body_b);
        body(self, cur)?;
        let next = self.builder.ins().iadd_imm_s(cur, 1);
        self.builder.def_var(idx_var, next);
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(hdr);

        self.builder.switch_to_block(done_b);
        self.builder.seal_block(done_b);
        self.straight_line_dirty = saved_dirty;
        Ok(())
    }

    /// Creates a [`LocalBinding`] for a scalar SSA value or non-owning aggregate pointer.
    pub(crate) fn make_ref_binding(
        &mut self,
        ty: &MirType,
        val: Value,
        mutable: bool,
    ) -> LocalBinding {
        if *ty == MirType::Unit {
            let var = self.builder.declare_var(clif_types::I8);
            self.builder.def_var(var, val);
            LocalBinding::Scalar {
                var,
                ty: MirType::Unit,
                mutable: false,
            }
        } else if let Some(cty) = clif_scalar_type(ty) {
            let var = self.builder.declare_var(cty);
            self.builder.def_var(var, val);
            LocalBinding::Scalar {
                var,
                ty: ty.clone(),
                mutable,
            }
        } else {
            LocalBinding::Ptr {
                addr: val,
                ty: ty.clone(),
            }
        }
    }

    /// Binds a scalar SSA value or stack-copied aggregate into `self.locals`.
    pub(crate) fn bind_local_val(
        &mut self,
        name: &str,
        ty: &MirType,
        val: Value,
        mutable: bool,
    ) -> Option<LocalBinding> {
        let binding = if clif_scalar_type(ty).is_some() {
            self.make_ref_binding(ty, val, mutable)
        } else {
            let (sz, al) = ty.layout();
            let ss = alloc_stack_slot(&mut self.builder, sz, al);
            let addr = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            store_val_to_mem(&mut self.builder, self.ptr_ty, addr, ty, val);
            LocalBinding::Stack {
                slot: ss,
                ptr_ty: self.ptr_ty,
            }
        };
        self.locals.insert(name.to_owned(), binding)
    }

    pub(crate) fn restore_local(&mut self, name: &str, saved: Option<LocalBinding>) {
        if let Some(prev) = saved {
            self.locals.insert(name.to_owned(), prev);
        } else {
            self.locals.remove(name);
        }
    }

    /// Checks and decrements the per-invocation `loop_fuel` register on a loop back-edge;
    /// if exhausted, logs a Slot 12 error and exits cleanly to `exhaust_block`.
    pub(crate) fn emit_fuel_tick(&mut self, exhaust_block: ir::Block) -> Result<(), KratuError> {
        let fuel = self.builder.use_var(self.loop_fuel_var);
        let exhausted = self.builder.ins().icmp_imm_u(IntCC::Equal, fuel, 0);
        self.emit_if_res(exhausted, |ctx| ctx.emit_fault_log("loop fuel exhausted"))?;
        let still_ok = self.builder.ins().icmp_imm_u(IntCC::NotEqual, fuel, 0);
        self.guard_or_jump(still_ok, exhaust_block);
        let next_fuel = self.builder.ins().iadd_imm_s(fuel, -1);
        self.builder.def_var(self.loop_fuel_var, next_fuel);
        Ok(())
    }

    /// Caps a bulk `SpawnBatch` count against remaining `loop_fuel`, logging if clamped.
    pub(crate) fn consume_batch_fuel(&mut self, requested64: Value) -> Result<Value, KratuError> {
        let fuel32 = self.builder.use_var(self.loop_fuel_var);
        let fuel64 = self.builder.ins().uextend(clif_types::I64, fuel32);
        let exceeded = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, requested64, fuel64);
        let granted64 = self.emit_branch_res::<KratuError, _, _>(
            exceeded,
            clif_types::I64,
            |ctx| {
                ctx.emit_fault_log("loop fuel exhausted")?;
                Ok(fuel64)
            },
            |_| Ok(requested64),
        )?;
        let granted32 = self.builder.ins().ireduce(clif_types::I32, granted64);
        let rem_fuel = self.builder.ins().isub(fuel32, granted32);
        self.builder.def_var(self.loop_fuel_var, rem_fuel);
        Ok(granted64)
    }

    // --- `__kalpa_rt` & 13-Slot Host ABI Calls ---

    /// Materializes the base pointer of `__kalpa_rt`.
    pub(crate) fn rt_ptr(&mut self) -> Value {
        self.builder.ins().symbol_value(self.ptr_ty, self.rt_gv)
    }

    /// Loads one cached `KalpaHostApi` function pointer from `__kalpa_rt`.
    pub(crate) fn load_slot(&mut self, slot: AbiSlot) -> Value {
        let rt = self.rt_ptr();
        self.load(self.ptr_ty, rt, slot.rt_offset())
    }

    /// Loads a resolved 32-bit `HandleId` from `__kalpa_rt.handles[h_idx]`.
    pub(crate) fn load_handle(&mut self, h_idx: u32) -> Value {
        let rt = self.rt_ptr();
        self.load(clif_types::I32, rt, RT_HANDLES_OFFSET + (h_idx as i32) * 4)
    }

    /// Returns the cached Cranelift `SigRef` for `slot`, importing it at most once per function.
    fn slot_sig_ref(&mut self, slot: AbiSlot) -> ir::SigRef {
        if let Some(sig_ref) = self.abi_sigs[slot as usize] {
            return sig_ref;
        }
        let sig = slot.signature(self.module);
        let sig_ref = self.builder.import_signature(sig);
        self.abi_sigs[slot as usize] = Some(sig_ref);
        sig_ref
    }

    /// Null-checked indirect call to a host ABI slot returning one `ret_ty` value.
    fn call_slot_ret<F>(
        &mut self,
        slot: AbiSlot,
        ret_ty: ir::Type,
        fallback: Value,
        build_args: F,
    ) -> Value
    where
        F: FnOnce(&mut Self) -> Vec<Value>,
    {
        let fn_ptr = self.load_slot(slot);
        let is_null = self.is_null(fn_ptr);
        self.emit_branch(
            is_null,
            ret_ty,
            |_| fallback,
            |ctx| {
                let sig_ref = ctx.slot_sig_ref(slot);
                let args = build_args(ctx);
                let call = ctx.builder.ins().call_indirect(sig_ref, fn_ptr, &args);
                ctx.builder.inst_results(call)[0]
            },
        )
    }

    /// Invokes Slot 4 (`res_ptr`) to fetch a declared singleton POD resource pointer.
    pub(crate) fn call_res_ptr(&mut self, res_idx: u32, is_mut: bool) -> Result<Value, KratuError> {
        if !is_mut && let Some(&cached) = self.ro_res_ptrs.get(&res_idx) {
            return Ok(cached);
        }
        let null_ptr = self.ptr_const(0);
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(null_ptr);
        };
        Ok(
            self.call_slot_ret(AbiSlot::ResPtr, self.ptr_ty, null_ptr, |ctx| {
                vec![
                    sys_ctx,
                    ctx.i32(i64::from(res_idx)),
                    ctx.i8(i64::from(is_mut)),
                ]
            }),
        )
    }

    /// Invokes Slot 5 (`entity_get`) for `.entity(target)` lookups (`is_mut = false` for guards,
    /// `true` only on actual write targets).
    pub(crate) fn call_slot5_entity_get(
        &mut self,
        query_idx: u32,
        entity: Value,
        term_idx: u32,
        is_mut: bool,
    ) -> Result<Value, KratuError> {
        let null_ptr = self.ptr_const(0);
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(null_ptr);
        };
        Ok(
            self.call_slot_ret(AbiSlot::EntityGet, self.ptr_ty, null_ptr, |ctx| {
                vec![
                    sys_ctx,
                    ctx.i32(i64::from(query_idx)),
                    entity,
                    ctx.i32(i64::from(term_idx)),
                    ctx.i8(i64::from(is_mut)),
                ]
            }),
        )
    }

    /// Ensures the shared module-local `__kalpa_fault_log` helper is declared and returns its `FuncId`.
    fn ensure_fault_log_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.fault_log_fn {
            return Ok(fid);
        }
        let sig = fault_log_signature(self.module);
        let sym = format!("__kalpa_fault_log_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.fault_log_fn = Some(fid);
        Ok(fid)
    }

    /// Ensures the shared module-local `__kalpa_log` helper is declared and returns its `FuncId`.
    fn ensure_log_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.log_fn {
            return Ok(fid);
        }
        let sig = log_helper_signature(self.module);
        let sym = format!("__kalpa_log_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.log_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_mem_zero_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.mem_zero_fn {
            return Ok(fid);
        }
        let sig = mem_zero_signature(self.module);
        let sym = format!("__kalpa_mem_zero_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.mem_zero_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_mem_copy_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.mem_copy_fn {
            return Ok(fid);
        }
        let sig = mem_copy_signature(self.module);
        let sym = format!("__kalpa_mem_copy_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.mem_copy_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_cmd_ensure_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.cmd_ensure_fn {
            return Ok(fid);
        }
        let sig = cmd_ensure_signature(self.module);
        let sym = format!("__kalpa_cmd_ensure_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.cmd_ensure_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_cmd_flush_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.cmd_flush_fn {
            return Ok(fid);
        }
        let sig = cmd_flush_signature(self.module);
        let sym = format!("__kalpa_cmd_flush_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.cmd_flush_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_fmt_bytes_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.fmt_bytes_fn {
            return Ok(fid);
        }
        let sig = fmt_bytes_signature(self.module);
        let sym = format!("__kalpa_fmt_bytes_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.fmt_bytes_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_fmt_u64_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.fmt_u64_fn {
            return Ok(fid);
        }
        let sig = fmt_u64_signature(self.module);
        let sym = format!("__kalpa_fmt_u64_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.fmt_u64_fn = Some(fid);
        Ok(fid)
    }

    fn ensure_fmt_f64_fn(&mut self) -> Result<FuncId, KratuError> {
        if let Some(fid) = self.outlined.fmt_f64_fn {
            return Ok(fid);
        }
        let _ = self.ensure_fmt_bytes_fn()?;
        let _ = self.ensure_fmt_u64_fn()?;
        let sig = fmt_f64_signature(self.module);
        let sym = format!("__kalpa_fmt_f64_{}", self.mod_prefix);
        let fid = self.module.declare_function(&sym, Linkage::Local, &sig)?;
        self.outlined.fmt_f64_fn = Some(fid);
        Ok(fid)
    }

    /// Zero-fills `size` bytes at `dst`, outlining loops `> 64 B` to `__kalpa_mem_zero`.
    pub(crate) fn mem_zero(&mut self, dst: Value, size: u32) -> Result<(), KratuError> {
        if size == 0 {
            return Ok(());
        }
        if size <= 64 {
            emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
            return Ok(());
        }
        let len_v = self.ptr_const(i64::from(size));
        self.mem_zero_dyn(dst, len_v)
    }

    /// Zero-fills a dynamic `len` byte count at `dst` via outlined `__kalpa_mem_zero`.
    pub(crate) fn mem_zero_dyn(&mut self, dst: Value, len: Value) -> Result<(), KratuError> {
        let fid = self.ensure_mem_zero_fn()?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[dst, len]);
        Ok(())
    }

    /// Copies `size` bytes from `src` to `dst`, outlining loops `> 64 B` to `__kalpa_mem_copy`.
    pub(crate) fn mem_copy(&mut self, dst: Value, src: Value, size: u32) -> Result<(), KratuError> {
        if size == 0 {
            return Ok(());
        }
        if size <= 64 {
            emit_mem_copy(&mut self.builder, self.ptr_ty, dst, src, size);
            return Ok(());
        }
        let fid = self.ensure_mem_copy_fn()?;
        let len_v = self.ptr_const(i64::from(size));
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[dst, src, len_v]);
        Ok(())
    }

    /// Stores a register scalar or POD aggregate into `dst`, using outlined `__kalpa_mem_copy` for `> 64 B`.
    pub(crate) fn store_val_into(
        &mut self,
        dst: Value,
        ty: &MirType,
        val: Value,
    ) -> Result<(), KratuError> {
        if clif_scalar_type(ty).is_some() {
            self.store(val, dst, 0);
        } else if ty.size() > 0 {
            self.mem_copy(dst, val, ty.size())?;
        }
        Ok(())
    }

    /// Ensures `cmd_buf_ptr` has capacity for `total_bytes` via outlined `__kalpa_cmd_ensure`,
    /// returning the writable record pointer (`ptr + cursor`) or `0` on failure.
    pub(crate) fn call_cmd_ensure(
        &mut self,
        cmd_buf_ptr: Value,
        total_bytes: Value,
    ) -> Result<Value, KratuError> {
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(self.ptr_const(0));
        };
        let fid = self.ensure_cmd_ensure_fn()?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        let call = self
            .builder
            .ins()
            .call(fref, &[sys_ctx, cmd_buf_ptr, total_bytes]);
        Ok(self.builder.inst_results(call)[0])
    }

    /// Flushes a standalone stack-local `CmdBuf` via outlined `__kalpa_cmd_flush`.
    pub(crate) fn call_cmd_flush(&mut self, cmd_buf_ptr: Value) -> Result<(), KratuError> {
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(());
        };
        let fid = self.ensure_cmd_flush_fn()?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[sys_ctx, cmd_buf_ptr]);
        Ok(())
    }

    /// Emits a compact direct call to the outlined `__kalpa_fault_log` helper for zero-fault guards.
    pub(crate) fn emit_fault_log(&mut self, msg: &str) -> Result<(), KratuError> {
        let fid = self.ensure_fault_log_fn()?;
        let (mptr, mlen) = self.intern_str_ptr_len(msg);
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[mptr, mlen]);
        Ok(())
    }

    /// Invokes Slot 12 (`log_or_fault`) through the outlined `__kalpa_log` helper.
    pub(crate) fn call_slot12_log(
        &mut self,
        level: u32,
        target: &str,
        msg_ptr: Value,
        msg_len: Value,
    ) -> Result<(), KratuError> {
        let fid = self.ensure_log_fn()?;
        let (tptr, tlen) = self.intern_str_ptr_len(target);
        let lvl_v = self.i32(i64::from(level));
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder
            .ins()
            .call(fref, &[lvl_v, tptr, tlen, msg_ptr, msg_len]);
        Ok(())
    }

    /// Emits a zero-allocation Slot 12 log call for a compile-time string literal.
    pub(crate) fn emit_log_static(
        &mut self,
        level: u32,
        target: &str,
        msg: &str,
    ) -> Result<(), KratuError> {
        if level == LOG_LEVEL_ERROR && target == "kratu_jit" {
            return self.emit_fault_log(msg);
        }
        let (mptr, mlen) = self.intern_str_ptr_len(msg);
        self.call_slot12_log(level, target, mptr, mlen)
    }

    // --- Active Query Column Access & Selective Change Tracking ---

    /// Reads the current row's `EntityBits` (`I64`) for active query `q_idx`.
    pub(crate) fn read_query_entity(&mut self, q_idx: u32) -> Result<Value, KratuError> {
        match self.queries.get(&q_idx) {
            Some(ActiveQuery::Chunk { entity, .. }) => Ok(*entity),
            Some(ActiveQuery::Entity { target_bits }) => Ok(*target_bits),
            None => Err(KratuError::Codegen(format!(
                "QueryEntity({q_idx}) outside active query"
            ))),
        }
    }

    pub(crate) fn read_query_opt_is_some(
        &mut self,
        q_idx: u32,
        term_idx: u32,
        col_idx: u32,
        _sparse: bool,
    ) -> Result<Value, KratuError> {
        match self.queries.get(&q_idx).cloned() {
            Some(ActiveQuery::Chunk { cols, .. }) => {
                let col = cols
                    .iter()
                    .find(|c| c.col_idx == col_idx)
                    .ok_or_else(|| KratuError::Codegen(format!("missing col {col_idx}")))?;
                Ok(col.opt_is_some.unwrap_or_else(|| self.i8(1)))
            }
            Some(ActiveQuery::Entity { target_bits }) => {
                let p = self.call_slot5_entity_get(q_idx, target_bits, term_idx, false)?;
                Ok(self.is_non_null(p))
            }
            None => Err(KratuError::Codegen(format!("inactive query {q_idx}"))),
        }
    }

    pub(crate) fn read_query_col(
        &mut self,
        q_idx: u32,
        term_idx: u32,
        col_idx: u32,
        _is_opt: bool,
        _sparse: bool,
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        match self.queries.get(&q_idx).cloned() {
            Some(ActiveQuery::Chunk { cols, .. }) => {
                let col = cols
                    .iter()
                    .find(|c| c.col_idx == col_idx)
                    .ok_or_else(|| KratuError::Codegen(format!("missing col {col_idx}")))?;
                let ptr = col.row_ptr.unwrap_or_else(|| self.ptr_const(0));
                if col.non_null {
                    Ok(load_val_from_mem(&mut self.builder, ptr, ty))
                } else {
                    self.safe_load_or_zero(ptr, ty)
                }
            }
            Some(ActiveQuery::Entity { target_bits }) => {
                let ptr = self.call_slot5_entity_get(q_idx, target_bits, term_idx, false)?;
                self.safe_load_or_zero(ptr, ty)
            }
            None => Err(KratuError::Codegen(format!("inactive query {q_idx}"))),
        }
    }

    pub(crate) fn resolve_query_col_mut_ptr(
        &mut self,
        q_idx: u32,
        term_idx: u32,
        col_idx: u32,
    ) -> Result<Value, KratuError> {
        match self.queries.get(&q_idx).cloned() {
            Some(ActiveQuery::Chunk { cols, .. }) => {
                let col = cols
                    .iter()
                    .find(|c| c.col_idx == col_idx)
                    .ok_or_else(|| KratuError::Codegen(format!("missing mut col {col_idx}")))?;
                Ok(col.row_ptr.unwrap_or_else(|| self.ptr_const(0)))
            }
            Some(ActiveQuery::Entity { target_bits }) => {
                // Lazy `is_mut = 1` inside write branch so read-only guards never dirty ticks.
                self.call_slot5_entity_get(q_idx, target_bits, term_idx, true)
            }
            None => Err(KratuError::Codegen(format!("inactive mut query {q_idx}"))),
        }
    }

    /// Stamps `changed_ticks[row] = this_run_tick` and sets bit `col_idx` (`0..=62`) in
    /// `dirty_mask_var` whenever a mutable query column is actually written.
    pub(crate) fn mark_query_col_dirty(&mut self, q_idx: u32, col_idx: u32) {
        if col_idx < 63
            && let Some((sq, mask)) = self.straight_line_dirty
            && sq == q_idx
            && (mask & (1u64 << col_idx)) != 0
        {
            return;
        }
        let Some(ActiveQuery::Chunk { cols, .. }) = self.queries.get(&q_idx).cloned() else {
            return;
        };
        if let Some(dm_var) = self.dirty_mask_var
            && col_idx < 63
        {
            if (self.dm_hoisted_mask & (1u64 << col_idx)) == 0 {
                let cur = self.builder.use_var(dm_var);
                let next = self.builder.ins().bor_imm_u(cur, 1i64 << col_idx);
                self.builder.def_var(dm_var, next);
            }
            let prev = match self.straight_line_dirty {
                Some((sq, m)) if sq == q_idx => m,
                _ => 0,
            };
            self.straight_line_dirty = Some((q_idx, prev | (1u64 << col_idx)));
        }
        if let Some(col) = cols.iter().find(|c| c.col_idx == col_idx)
            && let (Some(cticks_ptr), Some(this_run)) =
                (col.changed_ticks_ptr, self.chunk_this_run_tick)
        {
            self.store(this_run, cticks_ptr, 0);
        }
    }

    // --- Statement & Structured Control-Flow Emission ---

    /// Emits a statement list sequentially, returning `true` if a terminator (`return`/`break`/`continue`)
    /// ended control flow early so callers skip unreachable jumps.
    pub(crate) fn emit_stmts(&mut self, stmts: &[MirStmt]) -> Result<bool, KratuError> {
        for stmt in stmts {
            if self.emit_stmt(stmt)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(crate) fn emit_stmt(&mut self, stmt: &MirStmt) -> Result<bool, KratuError> {
        match stmt {
            MirStmt::Let {
                name,
                ty,
                mutable,
                expr,
            } => {
                if *ty == MirType::Unit {
                    let _ = self.eval_expr(expr)?;
                } else if clif_scalar_type(ty).is_some() {
                    let v = self.eval_expr_for_type(expr, ty)?;
                    self.bind_local_val(name, ty, v, *mutable);
                } else if !*mutable && vec_lanes(ty).is_some() {
                    let v = self.eval_vec_simd(expr)?;
                    let var = self.builder.declare_var(clif_types::F32X4);
                    self.builder.def_var(var, v);
                    self.locals.insert(
                        name.clone(),
                        LocalBinding::SimdVec {
                            var,
                            ty: ty.clone(),
                        },
                    );
                } else {
                    let (sz, al) = ty.layout();
                    let ss = alloc_stack_slot(&mut self.builder, sz, al);
                    let addr = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                    self.eval_into_mem(expr, addr, Some(ty))?;
                    self.locals.insert(
                        name.clone(),
                        LocalBinding::Stack {
                            slot: ss,
                            ptr_ty: self.ptr_ty,
                        },
                    );
                }
            }
            MirStmt::LetPat {
                pat,
                ty,
                mutable,
                expr,
                else_body,
            } => {
                let sv = self.eval_expr_for_type(expr, ty)?;
                let (matched, binds) = self.test_pattern(sv, ty, pat)?;
                if let Some(eb) = else_body {
                    let saved_dirty = self.straight_line_dirty;
                    let (else_b, pass_b) =
                        (self.builder.create_block(), self.builder.create_block());
                    self.builder.ins().brif(matched, pass_b, &[], else_b, &[]);

                    self.builder.switch_to_block(else_b);
                    self.builder.seal_block(else_b);
                    self.straight_line_dirty = saved_dirty;
                    let saved_locals = self.locals.clone();
                    let term = self.emit_stmts(eb)?;
                    self.locals = saved_locals;
                    if !term {
                        self.builder.ins().jump(pass_b, &[]);
                    }

                    self.builder.switch_to_block(pass_b);
                    self.builder.seal_block(pass_b);
                    self.straight_line_dirty = saved_dirty;
                }
                for (bname, bty, b) in binds {
                    if bty != MirType::Unit {
                        let val = b.read(self);
                        self.bind_local_val(&bname, &bty, val, *mutable);
                    }
                }
            }
            MirStmt::Assign { target, op, expr } => self.emit_assign(target, *op, expr)?,
            MirStmt::Spawn(sp) => self.emit_cmd_spawn(sp)?,
            MirStmt::SpawnBatch {
                var,
                start,
                end,
                inclusive,
                item,
            } => self.emit_cmd_spawn_batch(var, start, end, *inclusive, item)?,
            MirStmt::Insert {
                entity,
                comps,
                observers,
            } => self.emit_cmd_insert(entity, comps, observers)?,
            MirStmt::Remove { entity, comps } => self.emit_cmd_remove(entity, comps)?,
            MirStmt::Despawn { entity } => {
                let ent = self.eval_expr(entity)?;
                self.emit_cmd_despawn_val(ent)?;
            }
            MirStmt::SetState { state, variant } => self.emit_cmd_set_state(state, *variant)?,
            MirStmt::AddRelation { rel, src, dst } => {
                self.emit_cmd_relation(true, rel, src, dst)?;
            }
            MirStmt::RemoveRelation { rel, src, dst } => {
                self.emit_cmd_relation(false, rel, src, dst)?;
            }
            MirStmt::Trigger {
                target,
                event,
                payload,
            } => self.emit_cmd_trigger(target.as_ref(), event, payload)?,
            MirStmt::SendMsg { message, payload } => self.emit_cmd_send_msg(message, payload)?,
            MirStmt::StopPropagation => {
                let sys_ctx = self.sys_ctx.ok_or_else(|| {
                    KratuError::Unsupported("`stop_propagation()` requires active SysCtx".into())
                })?;
                let cur = self.builder.ins().load(
                    clif_types::I32,
                    MemFlagsData::new(),
                    sys_ctx,
                    0,
                );
                let next = self
                    .builder
                    .ins()
                    .bor_imm_u(cur, i64::from(OBS_CTX_STOP_PROPAGATE));
                self.store(next, sys_ctx, 0);
            }
            MirStmt::QueryChain(q) => {
                let res = self.emit_query_chain(q, false)?;
                if let Some(bname) = &q.bind_result {
                    self.bind_local_val(bname, &q.sink.result_type(), res, false);
                }
            }
            MirStmt::Log { level, fmt, args } => self.emit_stack_log(*level, fmt, args)?,
            MirStmt::Assert { cond, msg } => {
                let c = self.eval_expr(cond)?;
                let failed = self.bool_not(c);
                let target = self.mir.name.clone();
                self.emit_if_res(failed, |ctx| {
                    ctx.emit_log_static(LOG_LEVEL_ERROR, &target, msg)
                })?;
            }
            MirStmt::DebugGizmo { kind, args } => self.emit_cmd_debug_gizmo(*kind, args)?,
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.eval_expr(cond)?;
                let saved_dirty = self.straight_line_dirty;
                let (then_b, else_b) = (self.builder.create_block(), self.builder.create_block());
                self.builder.ins().brif(c, then_b, &[], else_b, &[]);
                let mut merge_b: Option<ir::Block> = None;
                let mut emit_arm = |blk, body| -> Result<bool, KratuError> {
                    self.builder.switch_to_block(blk);
                    self.builder.seal_block(blk);
                    self.straight_line_dirty = saved_dirty;
                    let saved_locals = self.locals.clone();
                    let term = self.emit_stmts(body)?;
                    self.locals = saved_locals;
                    if !term {
                        let mb = *merge_b.get_or_insert_with(|| self.builder.create_block());
                        self.builder.ins().jump(mb, &[]);
                    }
                    Ok(term)
                };
                let t = emit_arm(then_b, then_body)?;
                let e = emit_arm(else_b, else_body)?;
                if let Some(mb) = merge_b {
                    self.builder.switch_to_block(mb);
                    self.builder.seal_block(mb);
                    self.straight_line_dirty = saved_dirty;
                    return Ok(false);
                }
                return Ok(t && e);
            }
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => {
                let sv = self.eval_expr_for_type(scrutinee, scrutinee_ty)?;
                let saved_dirty = self.straight_line_dirty;
                let merge_b = self.builder.create_block();
                for (pat, body) in arms {
                    let (arm_b, next_arm) =
                        (self.builder.create_block(), self.builder.create_block());
                    let (matched, binds) = self.test_pattern(sv, scrutinee_ty, pat)?;
                    self.builder.ins().brif(matched, arm_b, &[], next_arm, &[]);

                    self.builder.switch_to_block(arm_b);
                    self.builder.seal_block(arm_b);
                    self.straight_line_dirty = saved_dirty;
                    let saved_locals = self.locals.clone();
                    for (n, _, b) in binds {
                        self.locals.insert(n, b);
                    }
                    let term = self.emit_stmts(body)?;
                    self.locals = saved_locals;
                    if !term {
                        self.builder.ins().jump(merge_b, &[]);
                    }
                    self.builder.switch_to_block(next_arm);
                    self.builder.seal_block(next_arm);
                    self.straight_line_dirty = saved_dirty;
                }
                self.builder.ins().jump(merge_b, &[]);
                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                self.straight_line_dirty = saved_dirty;
                return Ok(false);
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                static_trip_count,
                body,
            } => self.emit_for_range(var, start, end, *inclusive, *static_trip_count, body)?,
            MirStmt::Break | MirStmt::Continue => {
                if let Some(t) = self.loop_stack.last().copied() {
                    let dst = if matches!(stmt, MirStmt::Break) {
                        t.exit_block
                    } else {
                        t.step_block
                    };
                    self.builder.ins().jump(dst, &[]);
                    return Ok(true);
                }
            }
            MirStmt::Return(expr) => {
                self.emit_return(expr.as_ref())?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn flush_chunk_count(&mut self) {
        if let Some((cnt_var, ud_ptr, soff, parallel)) = self.chunk_count_flush {
            let cnt = self.builder.use_var(cnt_var);
            let non_zero = self.builder.ins().icmp_imm_u(IntCC::NotEqual, cnt, 0);
            self.emit_if(non_zero, |ctx| {
                emit_sink_count_add(&mut ctx.builder, ud_ptr, soff, cnt, parallel);
            });
        }
    }

    fn flush_chunk_reduce(&mut self) {
        match self.chunk_reduce_flush.clone() {
            Some(ReduceFlush::Scalar {
                var,
                ud_ptr,
                offset,
            }) => {
                let val = self.builder.use_var(var);
                self.store(val, ud_ptr, offset);
            }
            Some(ReduceFlush::SimdVec { var, acc_ptr, ty }) => {
                let val = self.builder.use_var(var);
                self.store_f32x4_to_mem(acc_ptr, &ty, val);
            }
            None => {}
        }
    }

    fn emit_return(&mut self, expr: Option<&MirExpr>) -> Result<(), KratuError> {
        if let Some(row_exit) = self.chunk_row_exit {
            self.builder.ins().jump(row_exit, &[]);
        } else if self.is_chunk_cb {
            self.flush_chunk_count();
            self.flush_chunk_reduce();
            self.flush_fuel_to_ptr();
            let dm = self
                .dirty_mask_var
                .map(|v| self.builder.use_var(v))
                .unwrap_or_else(|| self.i64(0));
            self.builder.ins().return_(&[dm]);
        } else if let Some((out_ptr, ret_ty)) = self.helper_ret_out.clone() {
            if let Some(e) = expr {
                self.eval_into_mem(e, out_ptr, Some(&ret_ty))?;
            }
            if self.is_helper_fn {
                self.flush_fuel_to_ptr();
            }
            self.builder.ins().return_(&[]);
        } else if let Some(e) = expr {
            let v = self.eval_expr(e)?;
            if self.is_helper_fn {
                self.flush_fuel_to_ptr();
            }
            if e.ty() == MirType::Unit {
                self.builder.ins().return_(&[]);
            } else {
                self.builder.ins().return_(&[v]);
            }
        } else {
            if self.is_helper_fn {
                self.flush_fuel_to_ptr();
            }
            self.builder.ins().return_(&[]);
        }
        Ok(())
    }

    fn emit_assign(
        &mut self,
        target: &MirLValue,
        op: AssignOp,
        expr: &MirExpr,
    ) -> Result<(), KratuError> {
        let (lhs_ty, rhs_ty) = (lvalue_ty(target), expr.ty());
        // Fast SSA / user_data path for scalar locals (avoids taking a memory address).
        if let MirLValue::Local { name, .. } = target
            && let Some(binding) = self.locals.get(name).cloned()
        {
            match binding {
                LocalBinding::Scalar { var, ty, .. } => {
                    let rv = if op == AssignOp::Assign {
                        self.eval_expr_for_type(expr, &ty)?
                    } else {
                        self.eval_expr(expr)?
                    };
                    let nv = if op == AssignOp::Assign {
                        rv
                    } else {
                        let lv = self.builder.use_var(var);
                        self.apply_binary_vals(assign_to_binop(op), &ty, lv, &rhs_ty, rv, &ty)?
                    };
                    self.builder.def_var(var, nv);
                    return Ok(());
                }
                LocalBinding::UserDataScalar {
                    ud_ptr, offset, ty, ..
                } => {
                    let rv = if op == AssignOp::Assign {
                        self.eval_expr_for_type(expr, &ty)?
                    } else {
                        self.eval_expr(expr)?
                    };
                    let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                    let nv = if op == AssignOp::Assign {
                        rv
                    } else {
                        let lv = self.load(cty, ud_ptr, offset);
                        self.apply_binary_vals(assign_to_binop(op), &ty, lv, &rhs_ty, rv, &ty)?
                    };
                    self.store(nv, ud_ptr, offset);
                    return Ok(());
                }
                _ => {}
            }
        }

        let sync_guard = self.is_sync_lvalue(target);
        let guaranteed_nn = self.lvalue_guaranteed_non_null(target);
        let (addr, qinfo) = self.eval_lvalue_addr(target)?;
        if guaranteed_nn {
            self.emit_assign_into_addr(addr, qinfo, op, &lhs_ty, &rhs_ty, expr, sync_guard)
        } else {
            let non_null = self.is_non_null(addr);
            self.emit_if_res(non_null, |ctx| {
                ctx.emit_assign_into_addr(addr, qinfo, op, &lhs_ty, &rhs_ty, expr, sync_guard)
            })
        }
    }

    pub(crate) fn lvalue_guaranteed_non_null(&self, target: &MirLValue) -> bool {
        match target {
            MirLValue::QueryCol {
                query_idx, col_idx, ..
            } => matches!(
                self.queries.get(query_idx),
                Some(ActiveQuery::Chunk { cols, .. })
                    if cols.iter().any(|c| c.col_idx == *col_idx && c.non_null)
            ),
            MirLValue::Field { base, .. } => self.lvalue_guaranteed_non_null(base),
            _ => false,
        }
    }

    fn is_sync_component_name(&self, name: &str) -> bool {
        if self
            .mir
            .host_imports
            .iter()
            .any(|hi| hi.canonical_name == name && hi.is_sync_component)
        {
            return true;
        }
        matches!(
            name,
            "SurfaceParams"
                | "ShaderUniforms"
                | "SurfaceAssets"
                | "MeshSource"
                | "LightParams"
                | "CameraParams"
                | "BodyCollider"
                | "BodyVelocity"
                | "BodyForce"
                | "RigidBodyConfig"
        )
    }

    fn is_sync_lvalue(&self, target: &MirLValue) -> bool {
        let mut cur = target;
        loop {
            match cur {
                MirLValue::QueryCol {
                    query_idx, col_idx, ..
                } => {
                    if let Some(ActiveQuery::Chunk { cols, .. }) = self.queries.get(query_idx) {
                        return cols.iter().any(|c| {
                            c.col_idx == *col_idx && self.is_sync_component_name(&c.comp_name)
                        });
                    }
                    return false;
                }
                MirLValue::Field { base, .. } | MirLValue::Index { base, .. } => cur = base,
                MirLValue::Local { .. } | MirLValue::Res { .. } => return false,
            }
        }
    }

    fn vals_not_equal(&mut self, ty: &MirType, a: Value, b: Value) -> Value {
        if ty.is_float() {
            self.builder.ins().fcmp(FloatCC::NotEqual, a, b)
        } else if clif_scalar_type(ty).is_some() {
            self.builder.ins().icmp(IntCC::NotEqual, a, b)
        } else {
            let eq = self
                .apply_binary_vals(BinOp::Eq, ty, a, ty, b, &MirType::Bool)
                .unwrap_or_else(|_| self.i8(0));
            self.bool_not(eq)
        }
    }

    fn simd_vecs_not_equal(&mut self, ty: &MirType, a: Value, b: Value) -> Value {
        let lanes = vec_lanes(ty).unwrap_or(4);
        let ne = self.builder.ins().fcmp(FloatCC::NotEqual, a, b);
        let masked = match lanes {
            2 => {
                let m = self.i32x4_const([-1, -1, 0, 0]);
                self.builder.ins().band(ne, m)
            }
            3 => {
                let m = self.i32x4_const([-1, -1, -1, 0]);
                self.builder.ins().band(ne, m)
            }
            _ => ne,
        };
        self.builder.ins().vany_true(masked)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_assign_into_addr(
        &mut self,
        addr: Value,
        qinfo: Option<(u32, u32, u32)>,
        op: AssignOp,
        lhs_ty: &MirType,
        rhs_ty: &MirType,
        expr: &MirExpr,
        sync_guard: bool,
    ) -> Result<(), KratuError> {
        if sync_guard && let Some((q_idx, _, col_idx)) = qinfo {
            if let Some(lanes) = vec_lanes(lhs_ty) {
                let _ = lanes;
                let old_simd = self.load_f32x4(addr, lhs_ty);
                let new_simd = if op == AssignOp::Assign {
                    self.eval_vec_simd(expr)?
                } else {
                    self.apply_vec_binary_rhs_simd(assign_to_binop(op), old_simd, rhs_ty, expr)?
                };
                let changed = self.simd_vecs_not_equal(lhs_ty, old_simd, new_simd);
                self.emit_if(changed, |ctx| {
                    ctx.store_f32x4_to_mem(addr, lhs_ty, new_simd);
                    ctx.mark_query_col_dirty(q_idx, col_idx);
                });
                return Ok(());
            } else if clif_scalar_type(lhs_ty).is_some() {
                let old_val = load_val_from_mem(&mut self.builder, addr, lhs_ty);
                let new_val = if op == AssignOp::Assign {
                    self.eval_expr_for_type(expr, lhs_ty)?
                } else {
                    let rv = self.eval_expr(expr)?;
                    self.apply_binary_vals(
                        assign_to_binop(op),
                        lhs_ty,
                        old_val,
                        rhs_ty,
                        rv,
                        lhs_ty,
                    )?
                };
                let changed = self.vals_not_equal(lhs_ty, old_val, new_val);
                self.emit_if(changed, |ctx| {
                    store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, addr, lhs_ty, new_val);
                    ctx.mark_query_col_dirty(q_idx, col_idx);
                });
                return Ok(());
            } else if op == AssignOp::Assign {
                let (sz, al) = lhs_ty.layout();
                let tmp = self.alloc_stack_buf(sz, al);
                self.eval_into_mem(expr, tmp, Some(lhs_ty))?;
                let eq =
                    self.apply_binary_vals(BinOp::Eq, lhs_ty, addr, lhs_ty, tmp, &MirType::Bool)?;
                let changed = self.bool_not(eq);
                self.emit_if(changed, |ctx| {
                    crate::jit::expr::emit_mem_copy(&mut ctx.builder, ctx.ptr_ty, addr, tmp, sz);
                    ctx.mark_query_col_dirty(q_idx, col_idx);
                });
                return Ok(());
            }
        }
        if op == AssignOp::Assign {
            self.eval_into_mem(expr, addr, Some(lhs_ty))?;
        } else if vec_lanes(lhs_ty).is_some() {
            let lv_simd = self.load_f32x4(addr, lhs_ty);
            let res_simd = if op == AssignOp::AddAssign
                && let MirExpr::Binary {
                    op: BinOp::Mul,
                    lhs: mul_lhs,
                    rhs: mul_rhs,
                    ..
                } = expr
                && vec_lanes(&mul_lhs.ty()).is_some()
                && !matches!(mul_lhs.ty(), MirType::Quat | MirType::Mat4)
            {
                let a = self.eval_vec_simd(mul_lhs)?;
                let b = if vec_lanes(&mul_rhs.ty()).is_some() {
                    self.eval_vec_simd(mul_rhs)?
                } else {
                    let s = self.eval_expr(mul_rhs)?;
                    self.splat_f32x4(s)
                };
                self.fma_or_mul_add(a, b, lv_simd)
            } else {
                self.apply_vec_binary_rhs_simd(assign_to_binop(op), lv_simd, rhs_ty, expr)?
            };
            self.store_f32x4_to_mem(addr, lhs_ty, res_simd);
        } else {
            let rv = self.eval_expr(expr)?;
            let lv = load_val_from_mem(&mut self.builder, addr, lhs_ty);
            let res =
                self.apply_binary_vals(assign_to_binop(op), lhs_ty, lv, rhs_ty, rv, lhs_ty)?;
            store_val_to_mem(&mut self.builder, self.ptr_ty, addr, lhs_ty, res);
        }
        if let Some((q_idx, _, col_idx)) = qinfo {
            self.mark_query_col_dirty(q_idx, col_idx);
        }
        Ok(())
    }

    /// Emits a bounded `for var in start..end` / `..=end` loop guarded by `loop_fuel`.
    /// Inclusive ranges check `cur == end` before incrementing to avoid `MAX + 1` wraparound.
    fn emit_for_range(
        &mut self,
        var_name: &str,
        start: &MirExpr,
        end: &MirExpr,
        inclusive: bool,
        static_trip_count: Option<u32>,
        body: &[MirStmt],
    ) -> Result<(), KratuError> {
        let var_ty = start.ty();
        let cty = clif_scalar_type(&var_ty).unwrap_or(clif_types::I32);
        let signed = var_ty.is_signed_int();

        let (s_val, e_val) = (self.eval_expr(start)?, self.eval_expr(end)?);
        let idx_var = self.builder.declare_var(cty);
        self.builder.def_var(idx_var, s_val);
        let saved_locals = self.locals.clone();
        self.locals.insert(
            var_name.to_owned(),
            LocalBinding::Scalar {
                var: idx_var,
                ty: var_ty,
                mutable: false,
            },
        );

        let (hdr, body_b, step_b, exit_b) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        self.builder.ins().jump(hdr, &[]);
        self.builder.switch_to_block(hdr);
        let cur = self.builder.use_var(idx_var);
        let cc = match (signed, inclusive) {
            (true, true) => IntCC::SignedLessThanOrEqual,
            (true, false) => IntCC::SignedLessThan,
            (false, true) => IntCC::UnsignedLessThanOrEqual,
            (false, false) => IntCC::UnsignedLessThan,
        };
        let cond = self.builder.ins().icmp(cc, cur, e_val);
        self.builder.ins().brif(cond, body_b, &[], exit_b, &[]);

        let saved_dirty = self.straight_line_dirty;
        self.straight_line_dirty = None;
        self.builder.switch_to_block(body_b);
        self.builder.seal_block(body_b);
        if static_trip_count.is_none() {
            self.emit_fuel_tick(exit_b)?;
        }
        self.loop_stack.push(LoopTargets {
            step_block: step_b,
            exit_block: exit_b,
        });
        let term = self.emit_stmts(body)?;
        self.loop_stack.pop();
        if !term {
            self.builder.ins().jump(step_b, &[]);
        }

        self.builder.switch_to_block(step_b);
        self.builder.seal_block(step_b);
        let cur2 = self.builder.use_var(idx_var);
        if inclusive {
            let not_end = self.builder.ins().icmp(IntCC::NotEqual, cur2, e_val);
            self.guard_or_jump(not_end, exit_b);
        }
        let next = self.builder.ins().iadd_imm_s(cur2, 1);
        self.builder.def_var(idx_var, next);
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(hdr);

        self.builder.switch_to_block(exit_b);
        self.builder.seal_block(exit_b);
        self.straight_line_dirty = saved_dirty;
        self.locals = saved_locals;
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn test_pattern(
        &mut self,
        sv: Value,
        sty: &MirType,
        pat: &MirPattern,
    ) -> Result<(Value, Vec<(String, MirType, LocalBinding)>), KratuError> {
        match pat {
            MirPattern::Wildcard => Ok((self.i8(1), Vec::new())),
            MirPattern::Binding(bname) => Ok((
                self.i8(1),
                vec![(
                    bname.clone(),
                    sty.clone(),
                    self.make_ref_binding(sty, sv, false),
                )],
            )),
            MirPattern::Int(imm) => Ok((
                self.builder.ins().icmp_imm_s(IntCC::Equal, sv, *imm),
                Vec::new(),
            )),
            MirPattern::VariantStruct {
                discriminant,
                bindings,
            } => {
                let tag = self.load(ir::types::I8, sv, 0);
                let ok = self
                    .builder
                    .ins()
                    .icmp_imm_u(IntCC::Equal, tag, i64::from(*discriminant));
                let mut binds = Vec::with_capacity(bindings.len());
                for (_, bname, offset, fty) in bindings {
                    if bname == "_" || *fty == MirType::Unit {
                        continue;
                    }
                    let fptr = self.ptr_add(sv, i64::from(*offset));
                    let fval = load_val_from_mem(&mut self.builder, fptr, fty);
                    binds.push((
                        bname.clone(),
                        fty.clone(),
                        self.make_ref_binding(fty, fval, false),
                    ));
                }
                Ok((ok, binds))
            }
            MirPattern::Bool(b) => {
                let nz = self.builder.ins().icmp_imm_u(IntCC::NotEqual, sv, 0);
                Ok((if *b { nz } else { self.bool_not(nz) }, Vec::new()))
            }
            MirPattern::EnumVariant(d) => Ok((
                self.builder
                    .ins()
                    .icmp_imm_u(IntCC::Equal, sv, i64::from(*d)),
                Vec::new(),
            )),
            MirPattern::None => {
                let MirType::Option(inner) = sty else {
                    return Ok((self.i8(0), Vec::new()));
                };
                let is_some = self.option_is_some_val(inner, sv);
                Ok((self.bool_not(is_some), Vec::new()))
            }
            MirPattern::Some { binding, inner } => {
                let MirType::Option(inner_ty) = sty else {
                    return Ok((self.i8(0), Vec::new()));
                };
                let is_some = self.option_is_some_val(inner_ty, sv);
                let unwrapped = self.option_unwrap_val(inner_ty, sv);
                let (inner_ok, inner_binds) = self.test_pattern(unwrapped, inner_ty, inner)?;
                let both = self.builder.ins().band(is_some, inner_ok);
                let mut binds = Vec::new();
                if let Some(bname) = binding {
                    binds.push((
                        bname.clone(),
                        (**inner_ty).clone(),
                        self.make_ref_binding(inner_ty, unwrapped, false),
                    ));
                }
                binds.extend(inner_binds);
                Ok((both, binds))
            }
            MirPattern::Tuple(pats) => {
                if pats.is_empty() && *sty == MirType::Unit {
                    return Ok((self.i8(1), Vec::new()));
                }
                let MirType::Tuple(elem_tys) = sty else {
                    return Ok((self.i8(0), Vec::new()));
                };
                let (_, _, offsets) = MirType::tuple_layout(elem_tys);
                let mut all_ok = self.i8(1);
                let mut binds = Vec::new();
                for (i, sub_pat) in pats.iter().enumerate() {
                    let Some(ety) = elem_tys.get(i) else {
                        return Ok((self.i8(0), Vec::new()));
                    };
                    let elem_val = if *ety == MirType::Unit {
                        self.i8(0)
                    } else {
                        let ep = self.ptr_add(sv, i64::from(offsets[i]));
                        load_val_from_mem(&mut self.builder, ep, ety)
                    };
                    let (sub_ok, sub_binds) = self.test_pattern(elem_val, ety, sub_pat)?;
                    all_ok = self.builder.ins().band(all_ok, sub_ok);
                    binds.extend(sub_binds);
                }
                Ok((all_ok, binds))
            }
        }
    }

    fn jump_merge_tail(
        &mut self,
        merge_b: ir::Block,
        tail: Option<&MirExpr>,
        ty: &MirType,
    ) -> Result<(), KratuError> {
        if *ty == MirType::Unit {
            self.builder.ins().jump(merge_b, &[]);
        } else {
            let v = match tail {
                Some(expr) => self.eval_expr_for_type(expr, ty)?,
                None => self.zero_val(ty),
            };
            self.builder.ins().jump(merge_b, &[v.into()]);
        }
        Ok(())
    }

    pub(crate) fn eval_if_expr(
        &mut self,
        cond: &MirExpr,
        then_body: &[MirStmt],
        then_val: Option<&MirExpr>,
        else_body: &[MirStmt],
        else_val: Option<&MirExpr>,
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let c = self.eval_expr(cond)?;
        let saved_dirty = self.straight_line_dirty;
        let (then_b, else_b, merge_b) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        if *ty != MirType::Unit {
            self.builder
                .append_block_param(merge_b, clif_scalar_type(ty).unwrap_or(self.ptr_ty));
        }
        self.builder.ins().brif(c, then_b, &[], else_b, &[]);
        for (blk, body, tail) in [(then_b, then_body, then_val), (else_b, else_body, else_val)] {
            self.builder.switch_to_block(blk);
            self.builder.seal_block(blk);
            self.straight_line_dirty = saved_dirty;
            let saved_locals = self.locals.clone();
            if !self.emit_stmts(body)? {
                self.jump_merge_tail(merge_b, tail, ty)?;
            }
            self.locals = saved_locals;
        }
        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        self.straight_line_dirty = saved_dirty;
        Ok(if *ty == MirType::Unit {
            self.i8(0)
        } else {
            self.builder.block_params(merge_b)[0]
        })
    }

    pub(crate) fn eval_match_expr(
        &mut self,
        scrutinee: &MirExpr,
        scrutinee_ty: &MirType,
        arms: &[MatchExprArm],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let sv = self.eval_expr_for_type(scrutinee, scrutinee_ty)?;
        let saved_dirty = self.straight_line_dirty;
        let merge_b = self.builder.create_block();
        if *ty != MirType::Unit {
            self.builder
                .append_block_param(merge_b, clif_scalar_type(ty).unwrap_or(self.ptr_ty));
        }
        for (pat, body, tail) in arms {
            let (arm_b, next_arm) = (self.builder.create_block(), self.builder.create_block());
            let (matched, binds) = self.test_pattern(sv, scrutinee_ty, pat)?;
            self.builder.ins().brif(matched, arm_b, &[], next_arm, &[]);

            self.builder.switch_to_block(arm_b);
            self.builder.seal_block(arm_b);
            self.straight_line_dirty = saved_dirty;
            let saved_locals = self.locals.clone();
            for (n, _, b) in binds {
                self.locals.insert(n, b);
            }
            if !self.emit_stmts(body)? {
                self.jump_merge_tail(merge_b, tail.as_deref(), ty)?;
            }
            self.locals = saved_locals;
            self.builder.switch_to_block(next_arm);
            self.builder.seal_block(next_arm);
            self.straight_line_dirty = saved_dirty;
        }
        self.jump_merge_tail(merge_b, None, ty)?;
        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        self.straight_line_dirty = saved_dirty;
        Ok(if *ty == MirType::Unit {
            self.i8(0)
        } else {
            self.builder.block_params(merge_b)[0]
        })
    }

    // --- 512 B Stack Log Formatter (Zero-Heap, UTF-8 Truncation, Zero `udiv`/`urem`) ---

    /// Formats a log statement into a fixed [`JIT_STACK_LOG_CAP`] (512 B) stack slot (safely
    /// below Darwin's 4 KiB stack-probe guard page) and delivers it via Slot 12.
    fn emit_stack_log(&mut self, level: u8, fmt: &str, args: &[MirExpr]) -> Result<(), KratuError> {
        let buf = self.alloc_stack_buf(JIT_STACK_LOG_CAP as u32, 16);
        let cur_ptr = self.alloc_stack_buf(8, 8);
        let z = self.ptr_const(0);
        self.store(z, cur_ptr, 0);

        for (i, part) in fmt.split("{}").enumerate() {
            if !part.is_empty() {
                let (sp, sl) = self.intern_str_ptr_len(part);
                self.call_fmt_bytes(buf, cur_ptr, sp, sl)?;
            }
            if let Some(arg) = args.get(i) {
                let val = self.eval_expr(arg)?;
                self.append_log_arg(buf, cur_ptr, val, &arg.ty())?;
            }
        }
        let total_len = self.load(self.ptr_ty, cur_ptr, 0);
        let tgt = self.mir.name.clone();
        self.call_slot12_log(u32::from(level), &tgt, buf, total_len)?;
        Ok(())
    }

    fn call_fmt_bytes(
        &mut self,
        buf: Value,
        cur_ptr: Value,
        src: Value,
        src_len: Value,
    ) -> Result<(), KratuError> {
        let fid = self.ensure_fmt_bytes_fn()?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[buf, cur_ptr, src, src_len]);
        Ok(())
    }

    fn call_fmt_lit(&mut self, buf: Value, cur_ptr: Value, s: &str) -> Result<(), KratuError> {
        let (sp, sl) = self.intern_str_ptr_len(s);
        self.call_fmt_bytes(buf, cur_ptr, sp, sl)
    }

    fn call_fmt_u64(&mut self, buf: Value, cur_ptr: Value, val: Value) -> Result<(), KratuError> {
        let fid = self.ensure_fmt_u64_fn()?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[buf, cur_ptr, val]);
        Ok(())
    }

    fn call_fmt_f64(&mut self, buf: Value, cur_ptr: Value, val: Value) -> Result<(), KratuError> {
        let fid = self.ensure_fmt_f64_fn()?;
        let fref = self.module.declare_func_in_func(fid, self.builder.func);
        self.builder.ins().call(fref, &[buf, cur_ptr, val]);
        Ok(())
    }

    fn append_log_arg(
        &mut self,
        buf: Value,
        cur_ptr: Value,
        val: Value,
        ty: &MirType,
    ) -> Result<(), KratuError> {
        match ty {
            MirType::Bool => {
                let (tp, tl) = self.intern_str_ptr_len("true");
                let (fp, fl) = self.intern_str_ptr_len("false");
                let sp = self.builder.ins().select(val, tp, fp);
                let sl = self.builder.ins().select(val, tl, fl);
                self.call_fmt_bytes(buf, cur_ptr, sp, sl)?;
            }
            MirType::U8
            | MirType::U16
            | MirType::U32
            | MirType::U64
            | MirType::Usize
            | MirType::Enum { .. } => {
                let u = self.extend_to_i64(val, false);
                self.call_fmt_u64(buf, cur_ptr, u)?;
            }
            MirType::I8 | MirType::I16 | MirType::I32 | MirType::I64 => {
                let s = self.extend_to_i64(val, true);
                let is_neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, s, 0);
                let mag = self.emit_branch_res::<KratuError, _, _>(
                    is_neg,
                    clif_types::I64,
                    |ctx| {
                        ctx.call_fmt_lit(buf, cur_ptr, "-")?;
                        Ok(ctx.builder.ins().ineg(s))
                    },
                    |_| Ok(s),
                )?;
                self.call_fmt_u64(buf, cur_ptr, mag)?;
            }
            MirType::F32 => {
                let f64v = self.builder.ins().fpromote(clif_types::F64, val);
                self.call_fmt_f64(buf, cur_ptr, f64v)?;
            }
            MirType::F64 => self.call_fmt_f64(buf, cur_ptr, val)?,
            MirType::Entity => {
                self.call_fmt_lit(buf, cur_ptr, "Entity(")?;
                self.call_fmt_u64(buf, cur_ptr, val)?;
                self.call_fmt_lit(buf, cur_ptr, ")")?;
            }
            MirType::InlineStr(cap) => {
                let raw_len = self.load(clif_types::I32, val, 0);
                let cap_v = self.i32(i64::from(*cap));
                let clen = self.builder.ins().umin(raw_len, cap_v);
                let clen_ptr = self.builder.ins().uextend(self.ptr_ty, clen);
                let sp = self.ptr_add(val, 4);
                self.call_fmt_bytes(buf, cur_ptr, sp, clen_ptr)?;
            }
            _ if vec_lanes(ty).is_some() => {
                let lanes = vec_lanes(ty).unwrap_or(0);
                self.call_fmt_lit(buf, cur_ptr, "(")?;
                for i in 0..lanes {
                    if i > 0 {
                        self.call_fmt_lit(buf, cur_ptr, ", ")?;
                    }
                    let fv = self.load_f32_lane(val, i);
                    let f64v = self.builder.ins().fpromote(clif_types::F64, fv);
                    self.call_fmt_f64(buf, cur_ptr, f64v)?;
                }
                self.call_fmt_lit(buf, cur_ptr, ")")?;
            }
            _ => self.call_fmt_lit(buf, cur_ptr, "<pod>")?,
        }
        Ok(())
    }

    // --- Query Chain Lowering (Slot 5 `.entity()` & Unified Slot 2 `for_each_chunk`) ---

    /// Dispatches a [`MirQueryChain`] to Slot 5 (`.entity(target)`) or Slot 2 (`for_each_chunk`).
    pub(crate) fn emit_query_chain(
        &mut self,
        chain: &MirQueryChain,
        force_result: bool,
    ) -> Result<Value, KratuError> {
        if let Some(ent_expr) = &chain.entity_target {
            self.emit_entity_query_chain(chain, ent_expr)
        } else {
            self.emit_slot2_query_chain(chain, force_result)
        }
    }

    /// Lowers a `.entity(target)` query using Slot 5 (`entity_get`): read-only (`is_mut = 0`)
    /// for presence/filter guards, lazy `is_mut = 1` inside actual write branches.
    fn emit_entity_query_chain(
        &mut self,
        chain: &MirQueryChain,
        ent_expr: &MirExpr,
    ) -> Result<Value, KratuError> {
        let target_bits = self.eval_expr(ent_expr)?;
        let saved_dirty = self.straight_line_dirty;
        let res_ty = chain.sink.result_type();
        let (match_b, miss_b, merge_b) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        if res_ty != MirType::Unit {
            self.builder
                .append_block_param(merge_b, clif_scalar_type(&res_ty).unwrap_or(self.ptr_ty));
        }

        let is_valid = self.is_non_null(target_bits);
        self.guard_or_jump(is_valid, miss_b);

        for t in &chain.terms {
            let Some(tidx) = t.term_idx else { continue };
            let expect_present = match t.access {
                MirQueryAccess::Read
                | MirQueryAccess::Write
                | MirQueryAccess::With
                | MirQueryAccess::Changed
                | MirQueryAccess::Added => true,
                MirQueryAccess::Without => false,
                MirQueryAccess::Entity | MirQueryAccess::OptRead | MirQueryAccess::OptWrite => {
                    continue;
                }
            };
            let p = self.call_slot5_entity_get(chain.query_idx, target_bits, tidx, false)?;
            let ok = if expect_present {
                self.is_non_null(p)
            } else {
                self.is_null(p)
            };
            self.guard_or_jump(ok, miss_b);
        }

        let prev_q = self
            .queries
            .insert(chain.query_idx, ActiveQuery::Entity { target_bits });

        if let Some(named_expr) = &chain.named_target
            && let Some(tidx) = chain
                .terms
                .iter()
                .find(|t| t.comp_name == "EntityName")
                .and_then(|t| t.term_idx)
        {
            let np = self.call_slot5_entity_get(chain.query_idx, target_bits, tidx, false)?;
            let has_name = self.is_non_null(np);
            self.guard_or_jump(has_name, miss_b);
            let tgt_str = self.eval_expr(named_expr)?;
            let tcap = match named_expr.ty() {
                MirType::InlineStr(c) => c,
                _ => 64,
            };
            let eq = self.emit_inline_str_eq(np, 64, tgt_str, tcap);
            self.guard_or_jump(eq, miss_b);
        }

        if let Some(filt) = &chain.filter {
            let ok = self.eval_expr(filt)?;
            self.builder.ins().brif(ok, match_b, &[], miss_b, &[]);
        } else {
            self.builder.ins().jump(match_b, &[]);
        }

        self.builder.switch_to_block(miss_b);
        self.builder.seal_block(miss_b);
        self.straight_line_dirty = saved_dirty;
        if let MirSink::Reduce { init, .. } = &chain.sink {
            let iv = self.eval_expr(init)?;
            self.builder.ins().jump(merge_b, &[iv.into()]);
        } else {
            self.jump_merge_tail(merge_b, None, &res_ty)?;
        }

        self.builder.switch_to_block(match_b);
        self.builder.seal_block(match_b);
        self.straight_line_dirty = saved_dirty;
        let one64 = self.i64(1);
        let (out_val, sink_term) = match &chain.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                let saved_locals = self.locals.clone();
                let term = self.emit_stmts(body)?;
                self.locals = saved_locals;
                (one64, term)
            }
            MirSink::SpawnBatch { item, .. } => {
                self.emit_cmd_spawn(item)?;
                (one64, false)
            }
            MirSink::Despawn => {
                self.emit_cmd_despawn_val(target_bits)?;
                (one64, false)
            }
            MirSink::Trigger {
                event,
                payload,
                target,
            } => {
                let tv = target.as_ref().map(|te| self.eval_expr(te)).transpose()?;
                self.emit_cmd_trigger_val(tv, event, payload)?;
                (one64, false)
            }
            MirSink::SendMsg { message, payload } => {
                self.emit_cmd_send_msg(message, payload)?;
                (one64, false)
            }
            MirSink::Reduce {
                init,
                acc_name,
                expr,
            } => {
                let iv = self.eval_expr(init)?;
                let ity = init.ty();
                let binding = self.make_ref_binding(&ity, iv, false);
                let saved = self.locals.insert(acc_name.clone(), binding);
                let next_v = self.eval_expr_for_type(expr, &ity)?;
                self.restore_local(acc_name, saved);
                (next_v, false)
            }
            MirSink::Count => (one64, false),
            MirSink::Any { expr } => (self.eval_expr(expr)?, false),
            MirSink::Single { .. } => (one64, false),
        };
        if let Some(prev) = prev_q {
            self.queries.insert(chain.query_idx, prev);
        } else {
            self.queries.remove(&chain.query_idx);
        }
        if !sink_term {
            if res_ty == MirType::Unit {
                self.builder.ins().jump(merge_b, &[]);
            } else {
                self.builder.ins().jump(merge_b, &[out_val.into()]);
            }
        }

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        self.straight_line_dirty = saved_dirty;
        Ok(if res_ty == MirType::Unit {
            self.i8(0)
        } else {
            self.builder.block_params(merge_b)[0]
        })
    }

    /// Lowers a chunk-pushed query chain by packing a caller-stack `user_data` struct,
    /// calling Slot 2 (`for_each_chunk`), and queuing the companion `ChunkCallbackFn`.
    fn emit_slot2_query_chain(
        &mut self,
        chain: &MirQueryChain,
        force_result: bool,
    ) -> Result<Value, KratuError> {
        if chain.parallel && matches!(&chain.sink, MirSink::Reduce { .. }) {
            return Err(KratuError::Codegen(
                "parallel Reduce sink cannot run safely across worker threads".into(),
            ));
        }

        let cb_sig = chunk_cb_signature(self.module);
        let cb_id = *self.next_cb_id;
        *self.next_cb_id += 1;
        let cb_name = format!("__kalpa_cb_{}_{}", self.mod_prefix, cb_id);
        let cb_func_id = self
            .module
            .declare_function(&cb_name, Linkage::Local, &cb_sig)?;

        let mut ud_size = 0u32;
        let mut alloc_ud = |size: u32, align: u32| -> i32 {
            ud_size = align_up(ud_size, align);
            let off = ud_size as i32;
            ud_size += size;
            off
        };

        let sink_ty = match &chain.sink {
            MirSink::Any { .. } => Some(MirType::Bool),
            MirSink::Reduce { init, .. } => Some(init.ty()),
            MirSink::Count => Some(MirType::Usize),
            MirSink::Single { result_ty } => Some(result_ty.clone()),
            _ => (force_result || chain.bind_result.is_some()).then_some(MirType::Usize),
        };
        let sink_offset = sink_ty.as_ref().map(|st| {
            let (sz, al) = st.layout();
            alloc_ud(sz.max(8), al.max(8))
        });
        let single_count_offset =
            matches!(chain.sink, MirSink::Single { .. }).then(|| alloc_ud(8, 8));

        let (referenced_locals, uses_evt_target, uses_evt_payload) =
            collect_query_captured_locals(chain);
        let mut local_names: Vec<String> = self
            .locals
            .keys()
            .filter(|name| referenced_locals.contains(name.as_str()))
            .cloned()
            .collect();
        local_names.sort();
        let mut captures = Vec::new();
        for lname in local_names {
            let Some(binding) = self.locals.get(&lname) else {
                continue;
            };
            let (ty, is_scalar, mutable) = match binding {
                LocalBinding::Scalar { ty, mutable, .. }
                | LocalBinding::UserDataScalar { ty, mutable, .. } => {
                    if *ty == MirType::Unit {
                        continue;
                    }
                    (ty.clone(), true, *mutable)
                }
                LocalBinding::Stack { .. }
                | LocalBinding::Ptr { .. }
                | LocalBinding::UserDataPtr { .. }
                | LocalBinding::SimdVec { .. } => (MirType::Usize, false, false),
            };
            let (sz, al) = if is_scalar {
                (ty.size().max(4), ty.align().max(4))
            } else {
                (8, 8)
            };
            let offset = alloc_ud(sz, al);
            captures.push(CaptureItem {
                name: lname,
                ty,
                offset,
                is_scalar,
                mutable,
            });
        }

        let named_offset = chain.named_target.as_ref().map(|ne| {
            let cap = match ne.ty() {
                MirType::InlineStr(c) => c,
                _ => 64,
            };
            (alloc_ud(4 + cap, 4), cap)
        });
        let evt_target_offset =
            (uses_evt_target && self.event_target.is_some()).then(|| alloc_ud(8, 8));
        let evt_payload_offset = if uses_evt_payload {
            self.event_payload
                .as_ref()
                .map(|(_, ety)| (alloc_ud(8, 8), ety.clone()))
        } else {
            None
        };
        let uses_fuel = !chain.parallel || chain_uses_fuel(chain);
        let fuel_offset = if !uses_fuel {
            None
        } else if chain.parallel {
            Some(alloc_ud(4, 4))
        } else {
            self.fuel_ptr.map(|_| alloc_ud(8, 8))
        };
        let opaque_res_ids = collect_query_opaque_res(chain);
        let mut opaque_res_captures = Vec::new();
        for res_idx in opaque_res_ids {
            if self.opaque_res_ptrs.contains_key(&res_idx) {
                opaque_res_captures.push((res_idx, alloc_ud(8, 8)));
            }
        }

        let ud_alloc = ud_size.max(8);
        let ud_ptr = self.alloc_stack_buf(ud_alloc, 8);
        emit_mem_zero(&mut self.builder, self.ptr_ty, ud_ptr, ud_alloc);

        if let (Some(soff), MirSink::Reduce { init, .. }) = (sink_offset, &chain.sink) {
            let dst = self.ptr_add(ud_ptr, i64::from(soff));
            self.eval_into_mem(init, dst, Some(&init.ty()))?;
        }
        if let (Some(soff), MirSink::Single { result_ty }) = (sink_offset, &chain.sink)
            && let MirType::Option(inner_ty) = result_ty
        {
            let dst = self.ptr_add(ud_ptr, i64::from(soff));
            self.store_option_none(dst, inner_ty);
        }
        for cap in &captures {
            let binding = self.locals[&cap.name].clone();
            let val = binding.read(self);
            let dst = self.ptr_add(ud_ptr, i64::from(cap.offset));
            if cap.is_scalar {
                store_val_to_mem(&mut self.builder, self.ptr_ty, dst, &cap.ty, val);
            } else {
                self.store(val, dst, 0);
            }
        }
        if let (Some((noff, ncap)), Some(ne)) = (named_offset, &chain.named_target) {
            let dst = self.ptr_add(ud_ptr, i64::from(noff));
            self.eval_into_mem(ne, dst, Some(&MirType::InlineStr(ncap)))?;
        }
        if let (Some(toff), Some(tv)) = (evt_target_offset, self.event_target) {
            self.store(tv, ud_ptr, toff);
        }
        if let (Some((poff, _)), Some((pv, _))) = (&evt_payload_offset, &self.event_payload) {
            self.store(*pv, ud_ptr, *poff);
        }
        if let Some(foff) = fuel_offset {
            if chain.parallel {
                let cur_fuel = self.builder.use_var(self.loop_fuel_var);
                self.store(cur_fuel, ud_ptr, foff);
            } else if let Some(fp) = self.fuel_ptr {
                self.flush_fuel_to_ptr();
                self.store(fp, ud_ptr, foff);
            }
        }
        for &(res_idx, roff) in &opaque_res_captures {
            if let Some(&rp) = self.opaque_res_ptrs.get(&res_idx) {
                self.store(rp, ud_ptr, roff);
            }
        }

        let call_ud_ptr = if let Some(rt) = &chain.relation_target {
            let tgt_ent = self.eval_expr(&rt.target_expr)?;
            let env_ptr = self.alloc_stack_buf(size_of::<RelationTargetQueryEnv>() as u32, 8);
            self.store(
                tgt_ent,
                env_ptr,
                offset_of!(RelationTargetQueryEnv, target_entity) as i32,
            );
            self.store(
                ud_ptr,
                env_ptr,
                offset_of!(RelationTargetQueryEnv, inner_user_data) as i32,
            );
            env_ptr
        } else {
            ud_ptr
        };

        // Dispatch unified Slot 2 `for_each_chunk(sys_ctx, query_idx, flags, cb_ptr, ud_ptr)`.
        let sys_ctx = self.sys_ctx.unwrap_or_else(|| self.ptr_const(0));
        let slot2 = self.load_slot(AbiSlot::ForEachChunk);
        let cb_ref = self
            .module
            .declare_func_in_func(cb_func_id, self.builder.func);
        let cb_addr = self.builder.ins().func_addr(self.ptr_ty, cb_ref);
        let qidx_v = self.i32(i64::from(chain.query_idx));
        let fl_v = self.i32(i64::from(if chain.parallel {
            FOR_EACH_PAR
        } else {
            FOR_EACH_SEQ
        }));
        let s2_sig_ref = self.slot_sig_ref(AbiSlot::ForEachChunk);
        self.builder.ins().call_indirect(
            s2_sig_ref,
            slot2,
            &[sys_ctx, qidx_v, fl_v, cb_addr, call_ud_ptr],
        );

        if !chain.parallel {
            if uses_fuel {
                self.reload_fuel_from_ptr();
            }
            for cap in &captures {
                if cap.is_scalar && cap.mutable {
                    match self.locals.get(&cap.name).cloned() {
                        Some(LocalBinding::Scalar { var, ty, .. }) => {
                            let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                            let nv = self.load(cty, ud_ptr, cap.offset);
                            self.builder.def_var(var, nv);
                        }
                        Some(LocalBinding::UserDataScalar {
                            ud_ptr: outer_ud_ptr,
                            offset: outer_off,
                            ty,
                            ..
                        }) => {
                            let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                            let nv = self.load(cty, ud_ptr, cap.offset);
                            self.store(nv, outer_ud_ptr, outer_off);
                        }
                        _ => {}
                    }
                }
            }
        }

        let res_ty = chain.sink.result_type();
        let ret_val = if let Some(soff) = sink_offset {
            let sp = self.ptr_add(ud_ptr, i64::from(soff));
            load_val_from_mem(&mut self.builder, sp, &res_ty)
        } else {
            self.zero_val(&res_ty)
        };

        if let Some(label) = &chain.probe_label {
            let target = self.mir.name.clone();
            self.emit_log_static(LOG_LEVEL_TRACE, &target, &format!("probe:{label}"))?;
        }

        self.chunk_cb_queue.push(PendingChunkCb {
            cb_id,
            func_id: cb_func_id,
            chain: chain.clone(),
            captures,
            sink_offset,
            sink_ty,
            single_count_offset,
            named_offset,
            evt_target_offset,
            evt_payload_offset,
            fuel_offset,
            fuel_limit: self.fuel_limit,
            opaque_res_captures,
            in_state_map: self.in_state_map.clone(),
        });
        Ok(ret_val)
    }

    /// Writes `Some(...)` for a matched `single(...)` row into `dst` (matching `OptionLayout`).
    fn store_single_some(
        &mut self,
        dst: Value,
        inner_ty: &MirType,
        chain: &MirQueryChain,
        row_entity: Value,
    ) -> Result<(), KratuError> {
        let src_terms: Vec<&MirQueryTerm> =
            chain.terms.iter().filter(|t| t.binding.is_some()).collect();
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche | OptionLayout::BoolNiche | OptionLayout::EnumNiche => {
                if let Some(term) = src_terms.first() {
                    self.store_single_term_into(term, chain.query_idx, dst, row_entity)?;
                }
            }
            OptionLayout::TaggedEnumNiche { size, .. } => {
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                if let Some(term) = src_terms.first() {
                    self.store_single_term_into(term, chain.query_idx, dst, row_entity)?;
                }
            }
            OptionLayout::PodTag {
                size, value_offset, ..
            } => {
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                let one = self.i8(1);
                self.store(one, dst, 0);
                let vp = self.ptr_add(dst, i64::from(value_offset));
                if let MirType::Tuple(elem_tys) = inner_ty {
                    let (_, _, offsets) = MirType::tuple_layout(elem_tys);
                    for (i, term) in src_terms.iter().enumerate() {
                        if let Some(&off) = offsets.get(i) {
                            let ep = self.ptr_add(vp, i64::from(off));
                            self.store_single_term_into(term, chain.query_idx, ep, row_entity)?;
                        }
                    }
                } else if let Some(term) = src_terms.first() {
                    self.store_single_term_into(term, chain.query_idx, vp, row_entity)?;
                }
            }
        }
        Ok(())
    }

    fn store_single_term_into(
        &mut self,
        term: &MirQueryTerm,
        query_idx: u32,
        dst: Value,
        row_entity: Value,
    ) -> Result<(), KratuError> {
        if term.access == MirQueryAccess::Entity {
            store_val_to_mem(
                &mut self.builder,
                self.ptr_ty,
                dst,
                &MirType::Entity,
                row_entity,
            );
            return Ok(());
        }
        let tidx = term.term_idx.unwrap_or(0);
        let cidx = term.col_idx.unwrap_or(0);
        if matches!(
            term.access,
            MirQueryAccess::OptRead | MirQueryAccess::OptWrite
        ) {
            let opt_val =
                self.eval_query_col_as_option(query_idx, tidx, cidx, term.sparse, &term.ty)?;
            store_val_to_mem(
                &mut self.builder,
                self.ptr_ty,
                dst,
                &MirType::Option(Box::new(term.ty.clone())),
                opt_val,
            );
        } else {
            let val = self.read_query_col(query_idx, tidx, cidx, false, term.sparse, &term.ty)?;
            store_val_to_mem(&mut self.builder, self.ptr_ty, dst, &term.ty, val);
        }
        Ok(())
    }
}

// --- Top-Level Function Emitters ---

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CompileTier {
    /// `opt_level = none`: skips egraph mid-end for cold glue/init/loop-free entrypoints.
    Fast,
    /// `opt_level = speed`: full Cranelift optimizer for hot chunk callbacks, helpers, and loops.
    Speed,
}

fn stmts_have_loop(stmts: &[MirStmt]) -> bool {
    stmts.iter().any(|s| match s {
        MirStmt::ForRange { .. } => true,
        MirStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_have_loop(then_body) || stmts_have_loop(else_body),
        MirStmt::Match { arms, .. } => arms.iter().any(|(_, b)| stmts_have_loop(b)),
        MirStmt::LetPat {
            else_body: Some(eb),
            ..
        } => stmts_have_loop(eb),
        _ => false,
    })
}

/// Shared prologue/epilogue harness that builds, verifies, defines, and clears a Cranelift function.
#[allow(clippy::too_many_arguments)]
fn emit_jit_fn<F>(
    module: &mut JITModule,
    data: &mut ModuleData,
    mir: &MirModule,
    func_id: FuncId,
    label: &str,
    sig: ir::Signature,
    tier: CompileTier,
    in_state_map: &HashMap<String, u32>,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
    build_body: F,
) -> Result<(), KratuError>
where
    F: FnOnce(&mut FnEmitCtx<'_, '_>, Vec<Value>) -> Result<(), KratuError>,
{
    let target_cfg = module.target_config();
    let SharedEmitEnv {
        mir: _,
        mod_prefix,
        helper_funcs,
        host_syms,
        leaf_funcs,
        outlined,
        chunk_cb_queue,
        next_cb_id,
        cranelift_ctx,
        fb_ctx,
    } = env;
    cranelift_ctx.func.signature = sig;

    {
        let b = FunctionBuilder::new(&mut cranelift_ctx.func, fb_ctx);
        let mut ectx = FnEmitCtx::new(
            module,
            data,
            mir,
            mod_prefix,
            b,
            in_state_map,
            helper_funcs,
            leaf_funcs,
            outlined,
            host_syms,
            chunk_cb_queue,
            next_cb_id,
        );
        let entry = ectx.builder.create_block();
        ectx.builder.append_block_params_for_function_params(entry);
        ectx.builder.switch_to_block(entry);
        ectx.builder.seal_block(entry);
        let params = ectx.builder.block_params(entry).to_vec();
        build_body(&mut ectx, params)?;
        ectx.builder.finalize(target_cfg);
    }
    verify_and_define(module, func_id, label, tier, cranelift_ctx, clif_out)
}

/// Emits `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`.
///
/// Validates `api` header (`struct_size == 112`, `ABI_VERSION`), populates `__kalpa_rt`,
/// loops over static `__kalpa_hkeys` / `__kalpa_patches` tables for pre-registration handles ->
/// type/state `register_module` -> remaining Slot 1 handle resolutions -> post-registration
/// descriptor patches -> system/observer `register_module`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_init_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    init_func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = init_signature(module);

    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (api_ptr, load_ctx, host_ctx, mod_ctx) = (params[0], params[1], params[2], params[3]);

        let (err_null, chk_abi, err_abi, body, fail_ret) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        b.append_block_param(fail_ret, clif_types::I32);

        let api_null = b.ins().icmp_imm_s(IntCC::Equal, api_ptr, 0);
        b.ins().brif(api_null, err_null, &[], chk_abi, &[]);

        b.switch_to_block(err_null);
        let r_null = b
            .ins()
            .iconst(clif_types::I32, i64::from(KalpaResult::ERR_NULL_PTR.0));
        b.ins().return_(&[r_null]);

        b.switch_to_block(chk_abi);
        b.seal_block(chk_abi);
        let flags = MemFlagsData::new();
        let sz = b.ins().load(
            clif_types::I32,
            flags,
            api_ptr,
            offset_of!(KalpaHostApi, struct_size) as i32,
        );
        let ver = b.ins().load(
            clif_types::I32,
            flags,
            api_ptr,
            offset_of!(KalpaHostApi, abi_version) as i32,
        );
        let sz_ok = b
            .ins()
            .icmp_imm_u(IntCC::Equal, sz, size_of::<KalpaHostApi>() as i64);
        let ver_ok = b
            .ins()
            .icmp_imm_u(IntCC::Equal, ver, i64::from(ABI_VERSION));
        let both_ok = b.ins().band(sz_ok, ver_ok);
        b.ins().brif(both_ok, body, &[], err_abi, &[]);

        b.switch_to_block(err_abi);
        b.seal_block(err_abi);
        let r_abi = b.ins().iconst(
            clif_types::I32,
            i64::from(KalpaResult::ERR_SCHEMA_MISMATCH.0),
        );
        b.ins().return_(&[r_abi]);

        b.switch_to_block(body);
        b.seal_block(body);
        let rt_gv = module.declare_data_in_func(data.rt_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);

        let slots_base = offset_of!(KalpaHostApi, register_module) as i32;
        for slot in 0..kalpa_abi::KALPA_HOST_API_SLOT_COUNT as i32 {
            let fn_p = b.ins().load(ptr_ty, flags, api_ptr, slots_base + slot * 8);
            b.ins().store(flags, fn_p, rt_ptr, slot * 8);
        }
        b.ins().store(flags, host_ctx, rt_ptr, RT_HOST_CTX_OFFSET);
        b.ins().store(flags, mod_ctx, rt_ptr, RT_MOD_CTX_OFFSET);

        let slot0 = b
            .ins()
            .load(ptr_ty, flags, rt_ptr, AbiSlot::RegisterModule.rt_offset());
        let slot1 = b
            .ins()
            .load(ptr_ty, flags, rt_ptr, AbiSlot::ResolveHandle.rt_offset());
        let s0_null = b.ins().icmp_imm_s(IntCC::Equal, slot0, 0);
        let s1_null = b.ins().icmp_imm_s(IntCC::Equal, slot1, 0);
        let slots_bad = b.ins().bor(s0_null, s1_null);
        let cont_b = b.create_block();
        b.ins().brif(slots_bad, err_null, &[], cont_b, &[]);
        b.seal_block(err_null);
        b.switch_to_block(cont_b);
        b.seal_block(cont_b);

        let s0_ref = b.import_signature(AbiSlot::RegisterModule.signature(module));
        let s1_ref = b.import_signature(AbiSlot::ResolveHandle.signature(module));
        let rt_handles_base = b.ins().iadd_imm_s(rt_ptr, i64::from(RT_HANDLES_OFFSET));
        let hkeys_base = data.hkeys_data.map(|hk_id| {
            let gv = module.declare_data_in_func(hk_id, b.func);
            b.ins().symbol_value(ptr_ty, gv)
        });
        let patches_base = data.patches_data.map(|p_id| {
            let gv = module.declare_data_in_func(p_id, b.func);
            b.ins().symbol_value(ptr_ty, gv)
        });

        let check_ok = |b: &mut FunctionBuilder<'_>, res: Value| {
            let ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
            let nxt = b.create_block();
            b.ins().brif(ok, nxt, &[], fail_ret, &[res.into()]);
            b.switch_to_block(nxt);
            b.seal_block(nxt);
        };
        let emit_resolve_range = |b: &mut FunctionBuilder<'_>, start_i: u32, end_i: u32| {
            let Some(hk_base) = hkeys_base else { return };
            if start_i >= end_i {
                return;
            }
            let idx_v = b.declare_var(ptr_ty);
            let s_val = b.ins().iconst(ptr_ty, i64::from(start_i));
            let e_val = b.ins().iconst(ptr_ty, i64::from(end_i));
            b.def_var(idx_v, s_val);
            let (hdr, loop_b, done_b) = (b.create_block(), b.create_block(), b.create_block());
            b.ins().jump(hdr, &[]);
            b.switch_to_block(hdr);
            let cur = b.use_var(idx_v);
            let cond = b.ins().icmp(IntCC::UnsignedLessThan, cur, e_val);
            b.ins().brif(cond, loop_b, &[], done_b, &[]);
            b.switch_to_block(loop_b);
            b.seal_block(loop_b);
            let entry_off = b.ins().imul_imm_s(cur, 24);
            let entry = b.ins().iadd(hk_base, entry_off);
            let kind = b.ins().load(clif_types::I32, flags, entry, 0);
            let slen32 = b.ins().load(clif_types::I32, flags, entry, 4);
            let slen = b.ins().uextend(ptr_ty, slen32);
            let sptr = b.ins().load(ptr_ty, flags, entry, 8);
            let hash = b.ins().load(clif_types::I64, flags, entry, 16);
            let out_off = b.ins().imul_imm_s(cur, 4);
            let out_p = b.ins().iadd(rt_handles_base, out_off);
            let call =
                b.ins()
                    .call_indirect(s1_ref, slot1, &[host_ctx, kind, sptr, slen, hash, out_p]);
            let res = b.inst_results(call)[0];
            check_ok(b, res);
            let next_i = b.ins().iadd_imm_s(cur, 1);
            b.def_var(idx_v, next_i);
            b.ins().jump(hdr, &[]);
            b.seal_block(hdr);
            b.switch_to_block(done_b);
            b.seal_block(done_b);
        };
        let emit_patch_range = |b: &mut FunctionBuilder<'_>, start_p: u32, end_p: u32| {
            let Some(p_base) = patches_base else { return };
            if start_p >= end_p {
                return;
            }
            let s_val = b.ins().iconst(ptr_ty, i64::from(start_p));
            let e_val = b.ins().iconst(ptr_ty, i64::from(end_p));
            emit_counted_loop(b, ptr_ty, s_val, e_val, |b, j| {
                let entry_off = b.ins().imul_imm_s(j, 16);
                let entry = b.ins().iadd(p_base, entry_off);
                let target_ptr = b.ins().load(ptr_ty, flags, entry, 0);
                let h_idx32 = b.ins().load(clif_types::I32, flags, entry, 8);
                let h_idx = b.ins().uextend(ptr_ty, h_idx32);
                let h_off = b.ins().imul_imm_s(h_idx, 4);
                let hp = b.ins().iadd(rt_handles_base, h_off);
                let hv = b.ins().load(clif_types::I32, flags, hp, 0);
                b.ins().store(flags, hv, target_ptr, 0);
            });
        };

        emit_resolve_range(&mut b, 0, data.pre_handle_count);
        emit_patch_range(&mut b, 0, data.pre_patch_count);
        if let Some(md_types) = data.types_desc_data {
            let md1_gv = module.declare_data_in_func(md_types, b.func);
            let md1_p = b.ins().symbol_value(ptr_ty, md1_gv);
            let call = b.ins().call_indirect(s0_ref, slot0, &[load_ctx, md1_p]);
            let res = b.inst_results(call)[0];
            check_ok(&mut b, res);
        }
        emit_resolve_range(&mut b, data.pre_handle_count, data.total_handle_count);
        emit_patch_range(&mut b, data.pre_patch_count, data.total_patch_count);
        if data.has_runnables || !data.has_locals {
            let md2_gv = module.declare_data_in_func(data.runnables_desc_data, b.func);
            let md2_p = b.ins().symbol_value(ptr_ty, md2_gv);
            let call = b.ins().call_indirect(s0_ref, slot0, &[load_ctx, md2_p]);
            let res = b.inst_results(call)[0];
            check_ok(&mut b, res);
        }

        let ok_ret = b
            .ins()
            .iconst(clif_types::I32, i64::from(KalpaResult::OK.0));
        b.ins().return_(&[ok_ret]);

        b.switch_to_block(fail_ret);
        b.seal_block(fail_ret);
        let err_code = b.block_params(fail_ret)[0];
        b.ins().return_(&[err_code]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        init_func_id,
        "kalpa_module_init",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits a module-local pure helper function (`__kalpa_fn_*`).
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_helper_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    mir: &MirModule,
    hfn: &MirHelperFn,
    func_id: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let (sig, agg_ret) = helper_signature(module, hfn);
    let empty_states = HashMap::new();
    emit_jit_fn(
        module,
        data,
        mir,
        func_id,
        &hfn.name,
        sig,
        CompileTier::Speed,
        &empty_states,
        env,
        clif_out,
        |ectx, params| {
            ectx.is_helper_fn = true;
            ectx.sys_ctx = Some(params[0]);
            ectx.init_fuel_from_ptr(params[1]);
            for (i, (pname, pty)) in hfn.params.iter().enumerate() {
                let b = ectx.make_ref_binding(pty, params[2 + i], false);
                ectx.locals.insert(pname.clone(), b);
            }
            if agg_ret {
                ectx.helper_ret_out = Some((params[2 + hfn.params.len()], hfn.ret.clone()));
            }
            if !ectx.emit_stmts(&hfn.body)? {
                ectx.flush_fuel_to_ptr();
                if agg_ret || hfn.ret == MirType::Unit {
                    ectx.builder.ins().return_(&[]);
                } else {
                    let z = ectx.zero_val(&hfn.ret);
                    ectx.builder.ins().return_(&[z]);
                }
            }
            Ok(())
        },
    )
}

/// Emits an exported Bevy dynamic system entry point (`SystemEntryFn`).
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_system_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    sys: &MirSystem,
    in_state_map: &HashMap<String, u32>,
    func_id: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let sig = system_signature(module);
    let mir = env.mir;
    let tier = if stmts_have_loop(&sys.body) {
        CompileTier::Speed
    } else {
        CompileTier::Fast
    };
    emit_jit_fn(
        module,
        data,
        mir,
        func_id,
        &sys.name,
        sig,
        tier,
        in_state_map,
        env,
        clif_out,
        |ectx, params| {
            let limit = sys.fuel_limit.unwrap_or(JIT_LOOP_FUEL);
            ectx.init_fuel_with_slot_limit(limit);
            ectx.sys_ctx = Some(params[0]);
            ectx.cache_opaque_res_ptrs(&sys.params)?;
            ectx.cache_hot_ro_res_ptrs(&sys.params, &sys.body)?;
            if !ectx.emit_stmts(&sys.body)? {
                ectx.builder.ins().return_(&[]);
            }
            Ok(())
        },
    )
}

/// Emits a per-schedule-entry `when` boolean guard wrapper (`SystemEntryFn`) that evaluates
/// `w.cond` via Slot 4 `DynamicStates` and tail-calls `target_sys_func(sys_ctx)` only when true.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_when_wrapper_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    w: &WhenWrapperPlan,
    target_sys_func: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let sig = system_signature(module);
    let mir = env.mir;
    let cond_expr = w.cond.to_mir_expr();
    emit_jit_fn(
        module,
        data,
        mir,
        w.func_id,
        &w.label,
        sig,
        CompileTier::Fast,
        &w.in_state_res_idx,
        env,
        clif_out,
        |ectx, params| {
            ectx.init_fuel_with_slot();
            ectx.sys_ctx = Some(params[0]);
            let cond_val = ectx.eval_expr(&cond_expr)?;
            let then_bb = ectx.builder.create_block();
            let done_bb = ectx.builder.create_block();
            ectx.builder
                .ins()
                .brif(cond_val, then_bb, &[], done_bb, &[]);

            ectx.builder.switch_to_block(then_bb);
            ectx.builder.seal_block(then_bb);
            let target_ref = ectx
                .module
                .declare_func_in_func(target_sys_func, ectx.builder.func);
            ectx.builder.ins().call(target_ref, &[params[0]]);
            ectx.builder.ins().jump(done_bb, &[]);

            ectx.builder.switch_to_block(done_bb);
            ectx.builder.seal_block(done_bb);
            ectx.builder.ins().return_(&[]);
            Ok(())
        },
    )
}

/// Emits a Bevy observer entry point (`ObserverEntryFn`). Event payloads (`params[2]`) are
/// null- and length-checked (`params[3] >= obs.event_ty.size()`) before loading.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_observer_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    obs: &MirObserver,
    in_state_map: &HashMap<String, u32>,
    func_id: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let sig = observer_signature(module);
    let mir = env.mir;
    let tier = if stmts_have_loop(&obs.body) {
        CompileTier::Speed
    } else {
        CompileTier::Fast
    };
    emit_jit_fn(
        module,
        data,
        mir,
        func_id,
        &obs.name,
        sig,
        tier,
        in_state_map,
        env,
        clif_out,
        |ectx, params| {
            ectx.init_fuel_with_slot_limit(obs.fuel_limit.unwrap_or(JIT_LOOP_FUEL));
            ectx.sys_ctx = Some(params[0]);
            ectx.cache_opaque_res_ptrs(&obs.params)?;
            ectx.cache_hot_ro_res_ptrs(&obs.params, &obs.body)?;
            ectx.event_target = Some(params[1]);
            if let Some(tb) = &obs.target_binding {
                ectx.bind_local_val(tb, &MirType::Entity, params[1], false);
            }
            if obs.event_ty != MirType::Unit {
                let bad_ptr = ectx.is_null(params[2]);
                let sz = i64::from(obs.event_ty.size());
                let invalid = if sz > 0 {
                    let short =
                        ectx.builder
                            .ins()
                            .icmp_imm_u(IntCC::UnsignedLessThan, params[3], sz);
                    ectx.builder.ins().bor(bad_ptr, short)
                } else {
                    bad_ptr
                };
                let zero_ptr = ectx.ptr_const(0);
                let safe_ev_ptr = ectx.builder.ins().select(invalid, zero_ptr, params[2]);
                ectx.event_payload = Some((safe_ev_ptr, obs.event_ty.clone()));
                if let Some(eb) = &obs.event_binding {
                    let merge_ty = clif_scalar_type(&obs.event_ty).unwrap_or(ectx.ptr_ty);
                    let safe_ev = ectx.emit_branch(
                        invalid,
                        merge_ty,
                        |ctx| ctx.zero_val(&obs.event_ty),
                        |ctx| load_val_from_mem(&mut ctx.builder, params[2], &obs.event_ty),
                    );
                    let b = ectx.make_ref_binding(&obs.event_ty, safe_ev, false);
                    ectx.locals.insert(eb.clone(), b);
                }
            } else {
                ectx.event_payload = Some((params[2], obs.event_ty.clone()));
            }
            if !ectx.emit_stmts(&obs.body)? {
                ectx.builder.ins().return_(&[]);
            }
            Ok(())
        },
    )
}

/// Hoisted per-column metadata & running loop pointers initialized once per chunk.
struct ColMeta {
    col_idx: u32,
    access: MirQueryAccess,
    sparse: bool,
    comp_name: String,
    ptr: Value,
    added_ticks: Value,
    changed_ticks: Value,
    stride: Value,
}

struct HoistedColVars {
    col_idx: u32,
    sparse: bool,
    is_opt: bool,
    comp_name: String,
    cp_nn: Value,
    ptr_var: Variable,
    ptr_step: Value,
    fticks_nn: Option<Value>,
    fticks_var: Option<Variable>,
    fticks_step: Option<Value>,
    cticks_var: Option<Variable>,
    cticks_step: Option<Value>,
}

/// Emits a Slot 2 `ChunkCallbackFn(chunk_ptr, ud_ptr) -> u64` for one queued query chain.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_chunk_cb(
    module: &mut JITModule,
    data: &mut ModuleData,
    mir: &MirModule,
    pcb: PendingChunkCb,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let sig = chunk_cb_signature(module);
    let cb_label = format!("chunk_cb_{}", pcb.cb_id);
    emit_jit_fn(
        module,
        data,
        mir,
        pcb.func_id,
        &cb_label,
        sig,
        CompileTier::Speed,
        &pcb.in_state_map,
        env,
        clif_out,
        |ectx, params| {
            ectx.is_chunk_cb = true;
            ectx.fuel_limit = pcb.fuel_limit;
            let ptr_ty = ectx.ptr_ty;
            let (chunk_ptr, ud_ptr) = (params[0], params[1]);
            let z64 = ectx.i64(0);

            let uses_fuel = pcb.fuel_offset.is_some() || chain_uses_fuel(&pcb.chain);
            let par_row_fuel = if !uses_fuel {
                None
            } else if let Some(foff) = pcb.fuel_offset {
                if pcb.chain.parallel {
                    let cap = ectx.load(clif_types::I32, ud_ptr, foff);
                    let max_f = ectx.i32(i64::from(pcb.fuel_limit));
                    let clamped = ectx.builder.ins().umin(cap, max_f);
                    let worker_fp = ectx.alloc_stack_buf(4, 4);
                    ectx.fuel_ptr = Some(worker_fp);
                    ectx.builder.def_var(ectx.loop_fuel_var, clamped);
                    Some(clamped)
                } else {
                    let fp = ectx.load(ptr_ty, ud_ptr, foff);
                    ectx.init_fuel_from_ptr(fp);
                    None
                }
            } else {
                ectx.init_fuel_with_slot_limit(pcb.fuel_limit);
                pcb.chain
                    .parallel
                    .then(|| ectx.i32(i64::from(pcb.fuel_limit)))
            };
            for &(res_idx, roff) in &pcb.opaque_res_captures {
                let rp = ectx.load(ptr_ty, ud_ptr, roff);
                ectx.opaque_res_ptrs.insert(res_idx, rp);
            }

            let dm_var = ectx.builder.declare_var(clif_types::I64);
            ectx.builder.def_var(dm_var, z64);
            ectx.dirty_mask_var = Some(dm_var);

            // Unpack `ChunkView` (64 B) using compile-time verified field offsets.
            let sys_ctx = ectx.load(ptr_ty, chunk_ptr, offset_of!(ChunkView, sys_ctx) as i32);
            let needs_entity = query_uses_entity(&pcb.chain);
            let entities_ptr = needs_entity
                .then(|| ectx.load(ptr_ty, chunk_ptr, offset_of!(ChunkView, entities) as i32));
            let cols_ptr = ectx.load(ptr_ty, chunk_ptr, offset_of!(ChunkView, cols) as i32);
            let cmd_buf_ptr = ectx.load(ptr_ty, chunk_ptr, offset_of!(ChunkView, cmd_buf) as i32);
            let chunk_len = ectx.load(ptr_ty, chunk_ptr, offset_of!(ChunkView, len) as i32);
            let last_run = ectx.load(
                clif_types::I32,
                chunk_ptr,
                offset_of!(ChunkView, last_run_tick) as i32,
            );
            let this_run = ectx.load(
                clif_types::I32,
                chunk_ptr,
                offset_of!(ChunkView, this_run_tick) as i32,
            );

            ectx.sys_ctx = Some(sys_ctx);
            ectx.chunk_cmd_buf = Some(cmd_buf_ptr);
            ectx.chunk_this_run_tick = Some(this_run);
            if let Some(soff) = pcb.sink_offset
                && !matches!(
                    pcb.chain.sink,
                    MirSink::Reduce { .. } | MirSink::Any { .. } | MirSink::Single { .. }
                )
            {
                let cnt_var = ectx.builder.declare_var(clif_types::I64);
                ectx.builder.def_var(cnt_var, z64);
                ectx.chunk_count_flush = Some((cnt_var, ud_ptr, soff, pcb.chain.parallel));
            }

            for cap in &pcb.captures {
                let b = if cap.is_scalar && !cap.mutable {
                    let cty = clif_scalar_type(&cap.ty).unwrap_or(ptr_ty);
                    let val = ectx.load(cty, ud_ptr, cap.offset);
                    let var = ectx.builder.declare_var(cty);
                    ectx.builder.def_var(var, val);
                    LocalBinding::Scalar {
                        var,
                        ty: cap.ty.clone(),
                        mutable: false,
                    }
                } else if cap.is_scalar {
                    LocalBinding::UserDataScalar {
                        ud_ptr,
                        offset: cap.offset,
                        ty: cap.ty.clone(),
                        mutable: cap.mutable,
                    }
                } else {
                    LocalBinding::UserDataPtr {
                        ud_ptr,
                        offset: cap.offset,
                    }
                };
                ectx.locals.insert(cap.name.clone(), b);
            }
            if let Some(toff) = pcb.evt_target_offset {
                ectx.event_target = Some(ectx.load(clif_types::I64, ud_ptr, toff));
            }
            if let Some((poff, ety)) = &pcb.evt_payload_offset {
                let ep = ectx.load(ptr_ty, ud_ptr, *poff);
                ectx.event_payload = Some((ep, ety.clone()));
            }

            let empty_ret = ectx.builder.create_block();
            let exit_ret = ectx.builder.create_block();
            let len_ok = ectx
                .builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThan, chunk_len, 0);
            ectx.guard_or_jump(len_ok, empty_ret);

            // Pre-load 32 B `ColView` entries & hoist required-column null guards.
            let mut col_metas = Vec::new();
            let mut data_col_i = 0u32;
            for t in &pcb.chain.terms {
                if matches!(
                    t.access,
                    MirQueryAccess::Entity | MirQueryAccess::With | MirQueryAccess::Without
                ) {
                    continue;
                }
                let cidx = t.col_idx.unwrap_or(data_col_i);
                data_col_i += 1;
                let cv = ectx.ptr_add(cols_ptr, i64::from(cidx) * size_of::<ColView>() as i64);
                let col_ptr = ectx.load(ptr_ty, cv, offset_of!(ColView, ptr) as i32);
                let added_ticks = ectx.load(ptr_ty, cv, offset_of!(ColView, added_ticks) as i32);
                let changed_ticks =
                    ectx.load(ptr_ty, cv, offset_of!(ColView, changed_ticks) as i32);
                let stride32 = ectx.load(clif_types::I32, cv, offset_of!(ColView, stride) as i32);
                let stride = ectx.builder.ins().uextend(ptr_ty, stride32);
                if !matches!(t.access, MirQueryAccess::OptRead | MirQueryAccess::OptWrite) {
                    let nn = ectx.is_non_null(col_ptr);
                    ectx.guard_or_jump(nn, empty_ret);
                }
                col_metas.push(ColMeta {
                    col_idx: cidx,
                    access: t.access,
                    sparse: t.sparse || pcb.chain.relation_target.is_some(),
                    comp_name: t.comp_name.clone(),
                    ptr: col_ptr,
                    added_ticks,
                    changed_ticks,
                    stride,
                });
            }

            // Hoist running entity, column, filter-tick, and changed-tick pointers out of `row_body`.
            let eight_ptr = ectx.ptr_const(8);
            let four_ptr = ectx.ptr_const(4);
            let zero_ptr = ectx.ptr_const(0);

            let ent_hoist = entities_ptr.map(|ep| {
                let enn = ectx.is_non_null(ep);
                let ep_var = ectx.builder.declare_var(ptr_ty);
                ectx.builder.def_var(ep_var, ep);
                let estep = ectx.builder.ins().select(enn, eight_ptr, zero_ptr);
                (enn, ep_var, estep)
            });

            let has_writable_col = col_metas
                .iter()
                .any(|cm| matches!(cm.access, MirQueryAccess::Write | MirQueryAccess::OptWrite));
            let dummy_tick_ptr = has_writable_col.then(|| ectx.alloc_stack_buf(4, 4));
            let mut hoisted_cols = Vec::with_capacity(col_metas.len());
            for cm in &col_metas {
                let is_opt = matches!(
                    cm.access,
                    MirQueryAccess::OptRead | MirQueryAccess::OptWrite
                );
                let cp_nn = if !is_opt && !cm.sparse {
                    ectx.i8(1)
                } else {
                    ectx.is_non_null(cm.ptr)
                };
                let ptr_var = ectx.builder.declare_var(ptr_ty);
                ectx.builder.def_var(ptr_var, cm.ptr);
                let ptr_step = if cm.sparse {
                    ectx.builder.ins().select(cp_nn, eight_ptr, zero_ptr)
                } else if is_opt {
                    ectx.builder.ins().select(cp_nn, cm.stride, zero_ptr)
                } else {
                    cm.stride
                };

                let (fticks_nn, fticks_var, fticks_step) = match cm.access {
                    MirQueryAccess::Changed | MirQueryAccess::Added => {
                        let base = if cm.access == MirQueryAccess::Changed {
                            cm.changed_ticks
                        } else {
                            cm.added_ticks
                        };
                        let tnn = ectx.is_non_null(base);
                        let tv = ectx.builder.declare_var(ptr_ty);
                        ectx.builder.def_var(tv, base);
                        let tstep = ectx.builder.ins().select(tnn, four_ptr, zero_ptr);
                        (Some(tnn), Some(tv), Some(tstep))
                    }
                    _ => (None, None, None),
                };

                let (cticks_var, cticks_step) = if let (true, Some(dtp)) = (
                    matches!(cm.access, MirQueryAccess::Write | MirQueryAccess::OptWrite),
                    dummy_tick_ptr,
                ) {
                    let ctnn = ectx.is_non_null(cm.changed_ticks);
                    let init_ct = ectx.builder.ins().select(ctnn, cm.changed_ticks, dtp);
                    let ctstep = ectx.builder.ins().select(ctnn, four_ptr, zero_ptr);
                    let ctv = ectx.builder.declare_var(ptr_ty);
                    ectx.builder.def_var(ctv, init_ct);
                    (Some(ctv), Some(ctstep))
                } else {
                    (None, None)
                };

                hoisted_cols.push(HoistedColVars {
                    col_idx: cm.col_idx,
                    sparse: cm.sparse,
                    is_opt,
                    comp_name: cm.comp_name.clone(),
                    cp_nn,
                    ptr_var,
                    ptr_step,
                    fticks_nn,
                    fticks_var,
                    fticks_step,
                    cticks_var,
                    cticks_step,
                });
            }

            // Hoist scalar or F32X4 `MirSink::Reduce` accumulator into an SSA `Variable`.
            let reduce_acc_binding: Option<(String, LocalBinding, Option<Variable>, MirType)> =
                if let MirSink::Reduce { acc_name, .. } = &pcb.chain.sink {
                    if pcb.chain.parallel {
                        return Err(KratuError::Codegen(
                            "parallel Reduce sink cannot run safely across worker threads".into(),
                        ));
                    }
                    if let (Some(soff), Some(sty)) = (pcb.sink_offset, &pcb.sink_ty) {
                        if let Some(cty) = clif_scalar_type(sty) {
                            let acc_var = ectx.builder.declare_var(cty);
                            let init_v = ectx.load(cty, ud_ptr, soff);
                            ectx.builder.def_var(acc_var, init_v);
                            ectx.chunk_reduce_flush = Some(ReduceFlush::Scalar {
                                var: acc_var,
                                ud_ptr,
                                offset: soff,
                            });
                            Some((
                                acc_name.clone(),
                                LocalBinding::Scalar {
                                    var: acc_var,
                                    ty: sty.clone(),
                                    mutable: false,
                                },
                                Some(acc_var),
                                sty.clone(),
                            ))
                        } else if vec_lanes(sty).is_some() {
                            let acc_ptr = ectx.ptr_add(ud_ptr, i64::from(soff));
                            let acc_var = ectx.builder.declare_var(clif_types::F32X4);
                            let init_vec = ectx.load_f32x4(acc_ptr, sty);
                            ectx.builder.def_var(acc_var, init_vec);
                            ectx.chunk_reduce_flush = Some(ReduceFlush::SimdVec {
                                var: acc_var,
                                acc_ptr,
                                ty: sty.clone(),
                            });
                            Some((
                                acc_name.clone(),
                                LocalBinding::SimdVec {
                                    var: acc_var,
                                    ty: sty.clone(),
                                },
                                Some(acc_var),
                                sty.clone(),
                            ))
                        } else {
                            let acc_ptr = ectx.ptr_add(ud_ptr, i64::from(soff));
                            Some((
                                acc_name.clone(),
                                LocalBinding::Ptr {
                                    addr: acc_ptr,
                                    ty: sty.clone(),
                                },
                                None,
                                sty.clone(),
                            ))
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

            // Hoist unconditional dirty-mask bits for straight-line non-sync `Update`/`ForEach`.
            if let MirSink::Update { body, .. } | MirSink::ForEach { body } = &pcb.chain.sink
                && pcb.chain.filter.is_none()
                && pcb.named_offset.is_none()
                && hoisted_cols.iter().all(|hc| hc.fticks_nn.is_none())
            {
                let mask = collect_unconditional_dirty_mask(
                    body,
                    pcb.chain.query_idx,
                    &hoisted_cols,
                    ectx,
                );
                if mask != 0 {
                    ectx.dm_hoisted_mask = mask;
                    let mv = ectx.i64(mask as i64);
                    ectx.builder.def_var(dm_var, mv);
                }
            }

            // O(1) fast-path for unfiltered `MirSink::Count` (no filter, name, or tick guards).
            if matches!(pcb.chain.sink, MirSink::Count)
                && pcb.chain.filter.is_none()
                && pcb.named_offset.is_none()
                && hoisted_cols.iter().all(|hc| hc.fticks_nn.is_none())
            {
                if let Some((cnt_var, _, _, _)) = ectx.chunk_count_flush {
                    let len64 = if ptr_ty == clif_types::I64 {
                        chunk_len
                    } else {
                        ectx.builder.ins().uextend(clif_types::I64, chunk_len)
                    };
                    ectx.builder.def_var(cnt_var, len64);
                }
                ectx.builder.ins().jump(exit_ret, &[]);
                ectx.builder.switch_to_block(exit_ret);
                ectx.builder.seal_block(exit_ret);
                ectx.flush_chunk_count();
                ectx.builder.ins().return_(&[z64]);
                ectx.builder.switch_to_block(empty_ret);
                ectx.builder.seal_block(empty_ret);
                ectx.builder.ins().return_(&[z64]);
                return Ok(());
            }

            // Inner row loop over `0..chunk_len`.
            let row_var = ectx.builder.declare_var(ptr_ty);
            ectx.builder.def_var(row_var, zero_ptr);
            let (row_hdr, row_body, row_matched_step, row_step) = (
                ectx.builder.create_block(),
                ectx.builder.create_block(),
                ectx.builder.create_block(),
                ectx.builder.create_block(),
            );

            // 64 B/iter SIMD fast-path for dense 1 B bool filtered `MirSink::Count`
            // and 64 B/iter 4-wide SIMD fast-path for contiguous `i32`/`u32`/`i64`/`u64` `MirSink::Reduce`.
            let mut simd_jumped = false;
            if matches!(pcb.chain.sink, MirSink::Count)
                && pcb.named_offset.is_none()
                && ent_hoist.is_none()
                && hoisted_cols.len() == 1
                && !hoisted_cols[0].sparse
                && !hoisted_cols[0].is_opt
                && hoisted_cols[0].fticks_nn.is_none()
                && let Some((cnt_var, _, _, _)) = ectx.chunk_count_flush
                && let Some(negated) = match_simd_bool_count(
                    pcb.chain.filter.as_ref(),
                    pcb.chain.query_idx,
                    hoisted_cols[0].col_idx,
                )
            {
                let hc = &hoisted_cols[0];
                let is_1b = ectx.builder.ins().icmp_imm_u(IntCC::Equal, hc.ptr_step, 1);
                let has_64 =
                    ectx.builder
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, chunk_len, 64);
                let do_simd = ectx.builder.ins().band(is_1b, has_64);
                let (simd_pre, simd_hdr, simd_body, simd_done) = (
                    ectx.builder.create_block(),
                    ectx.builder.create_block(),
                    ectx.builder.create_block(),
                    ectx.builder.create_block(),
                );
                ectx.builder
                    .ins()
                    .brif(do_simd, simd_pre, &[], row_hdr, &[]);

                ectx.builder.switch_to_block(simd_pre);
                ectx.builder.seal_block(simd_pre);
                let simd_limit = ectx.builder.ins().iadd_imm_s(chunk_len, -64);
                let one_b = ectx.i8x16_const([1u8; 16]);
                let acc_v = ectx.builder.declare_var(clif_types::I32X4);
                let z_v = ectx.i32x4_const([0; 4]);
                ectx.builder.def_var(acc_v, z_v);
                ectx.builder.ins().jump(simd_hdr, &[]);

                ectx.builder.switch_to_block(simd_hdr);
                let r = ectx.builder.use_var(row_var);
                let more = ectx
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, r, simd_limit);
                ectx.builder
                    .ins()
                    .brif(more, simd_body, &[], simd_done, &[]);

                ectx.builder.switch_to_block(simd_body);
                ectx.builder.seal_block(simd_body);
                let p = ectx.builder.use_var(hc.ptr_var);
                let mut lanes_01 = [z_v; 4];
                for (i, dst) in lanes_01.iter_mut().enumerate() {
                    let raw = ectx.load(clif_types::I8X16, p, (i * 16) as i32);
                    let mut b = ectx.builder.ins().umin(raw, one_b);
                    if negated {
                        b = ectx.builder.ins().isub(one_b, b);
                    }
                    *dst = b;
                }
                let s01 = ectx.builder.ins().iadd(lanes_01[0], lanes_01[1]);
                let s23 = ectx.builder.ins().iadd(lanes_01[2], lanes_01[3]);
                let s0123 = ectx.builder.ins().iadd(s01, s23);
                let lo16 = ectx.builder.ins().uwiden_low(s0123);
                let hi16 = ectx.builder.ins().uwiden_high(s0123);
                let s16 = ectx.builder.ins().iadd(lo16, hi16);
                let lo32 = ectx.builder.ins().uwiden_low(s16);
                let hi32 = ectx.builder.ins().uwiden_high(s16);
                let s32 = ectx.builder.ins().iadd(lo32, hi32);
                let cur_acc = ectx.builder.use_var(acc_v);
                let next_acc = ectx.builder.ins().iadd(cur_acc, s32);
                ectx.builder.def_var(acc_v, next_acc);
                let next_p = ectx.builder.ins().iadd_imm_s(p, 64);
                ectx.builder.def_var(hc.ptr_var, next_p);
                let next_r = ectx.builder.ins().iadd_imm_s(r, 64);
                ectx.builder.def_var(row_var, next_r);
                ectx.builder.ins().jump(simd_hdr, &[]);
                ectx.builder.seal_block(simd_hdr);

                ectx.builder.switch_to_block(simd_done);
                ectx.builder.seal_block(simd_done);
                let fv = ectx.builder.use_var(acc_v);
                let l0 = ectx.builder.ins().extractlane(fv, 0);
                let l1 = ectx.builder.ins().extractlane(fv, 1);
                let l2 = ectx.builder.ins().extractlane(fv, 2);
                let l3 = ectx.builder.ins().extractlane(fv, 3);
                let e0 = ectx.builder.ins().uextend(clif_types::I64, l0);
                let e1 = ectx.builder.ins().uextend(clif_types::I64, l1);
                let e2 = ectx.builder.ins().uextend(clif_types::I64, l2);
                let e3 = ectx.builder.ins().uextend(clif_types::I64, l3);
                let h01 = ectx.builder.ins().iadd(e0, e1);
                let h23 = ectx.builder.ins().iadd(e2, e3);
                let hsum = ectx.builder.ins().iadd(h01, h23);
                let prev_cnt = ectx.builder.use_var(cnt_var);
                let new_cnt = ectx.builder.ins().iadd(prev_cnt, hsum);
                ectx.builder.def_var(cnt_var, new_cnt);
                ectx.builder.ins().jump(row_hdr, &[]);
                simd_jumped = true;
            } else if pcb.chain.filter.is_none()
                && pcb.named_offset.is_none()
                && ent_hoist.is_none()
                && hoisted_cols.len() == 1
                && !hoisted_cols[0].sparse
                && !hoisted_cols[0].is_opt
                && hoisted_cols[0].fticks_nn.is_none()
                && let Some((acc_name, _, Some(acc_var), sty)) = &reduce_acc_binding
                && let Some(elem_bytes) = match_simd_int_reduce(
                    &pcb.chain.sink,
                    pcb.chain.query_idx,
                    hoisted_cols[0].col_idx,
                    acc_name,
                    sty,
                )
            {
                let hc = &hoisted_cols[0];
                let step_rows = 64i64 / i64::from(elem_bytes);
                let vec_ty = if elem_bytes == 4 {
                    clif_types::I32X4
                } else {
                    clif_types::I64X2
                };
                let is_packed =
                    ectx.builder
                        .ins()
                        .icmp_imm_u(IntCC::Equal, hc.ptr_step, i64::from(elem_bytes));
                let has_step = ectx.builder.ins().icmp_imm_u(
                    IntCC::UnsignedGreaterThanOrEqual,
                    chunk_len,
                    step_rows,
                );
                let do_simd = ectx.builder.ins().band(is_packed, has_step);
                let (simd_pre, simd_hdr, simd_body, simd_done) = (
                    ectx.builder.create_block(),
                    ectx.builder.create_block(),
                    ectx.builder.create_block(),
                    ectx.builder.create_block(),
                );
                ectx.builder
                    .ins()
                    .brif(do_simd, simd_pre, &[], row_hdr, &[]);

                ectx.builder.switch_to_block(simd_pre);
                ectx.builder.seal_block(simd_pre);
                let simd_limit = ectx.builder.ins().iadd_imm_s(chunk_len, -step_rows);
                let z_raw = ectx.i32x4_const([0; 4]);
                let z_vec = if vec_ty == clif_types::I32X4 {
                    z_raw
                } else {
                    ectx.builder
                        .ins()
                        .bitcast(clif_types::I64X2, MemFlagsData::new(), z_raw)
                };
                let v0 = ectx.builder.declare_var(vec_ty);
                let v1 = ectx.builder.declare_var(vec_ty);
                let v2 = ectx.builder.declare_var(vec_ty);
                let v3 = ectx.builder.declare_var(vec_ty);
                for vv in [v0, v1, v2, v3] {
                    ectx.builder.def_var(vv, z_vec);
                }
                ectx.builder.ins().jump(simd_hdr, &[]);

                ectx.builder.switch_to_block(simd_hdr);
                let r = ectx.builder.use_var(row_var);
                let more = ectx
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, r, simd_limit);
                ectx.builder
                    .ins()
                    .brif(more, simd_body, &[], simd_done, &[]);

                ectx.builder.switch_to_block(simd_body);
                ectx.builder.seal_block(simd_body);
                let p = ectx.builder.use_var(hc.ptr_var);
                for (i, vv) in [v0, v1, v2, v3].into_iter().enumerate() {
                    let lv = ectx.load(vec_ty, p, (i * 16) as i32);
                    let cur = ectx.builder.use_var(vv);
                    let sum = ectx.builder.ins().iadd(cur, lv);
                    ectx.builder.def_var(vv, sum);
                }
                let next_p = ectx.builder.ins().iadd_imm_s(p, 64);
                ectx.builder.def_var(hc.ptr_var, next_p);
                let next_r = ectx.builder.ins().iadd_imm_s(r, step_rows);
                ectx.builder.def_var(row_var, next_r);
                ectx.builder.ins().jump(simd_hdr, &[]);
                ectx.builder.seal_block(simd_hdr);

                ectx.builder.switch_to_block(simd_done);
                ectx.builder.seal_block(simd_done);
                let a0 = ectx.builder.use_var(v0);
                let a1 = ectx.builder.use_var(v1);
                let a2 = ectx.builder.use_var(v2);
                let a3 = ectx.builder.use_var(v3);
                let s01 = ectx.builder.ins().iadd(a0, a1);
                let s23 = ectx.builder.ins().iadd(a2, a3);
                let sv = ectx.builder.ins().iadd(s01, s23);
                let lane_sum = if elem_bytes == 4 {
                    let l0 = ectx.builder.ins().extractlane(sv, 0);
                    let l1 = ectx.builder.ins().extractlane(sv, 1);
                    let l2 = ectx.builder.ins().extractlane(sv, 2);
                    let l3 = ectx.builder.ins().extractlane(sv, 3);
                    let h01 = ectx.builder.ins().iadd(l0, l1);
                    let h23 = ectx.builder.ins().iadd(l2, l3);
                    ectx.builder.ins().iadd(h01, h23)
                } else {
                    let l0 = ectx.builder.ins().extractlane(sv, 0);
                    let l1 = ectx.builder.ins().extractlane(sv, 1);
                    ectx.builder.ins().iadd(l0, l1)
                };
                let cur_acc = ectx.builder.use_var(*acc_var);
                let next_acc = ectx.builder.ins().iadd(cur_acc, lane_sum);
                ectx.builder.def_var(*acc_var, next_acc);
                ectx.builder.ins().jump(row_hdr, &[]);
                simd_jumped = true;
            }
            if !simd_jumped {
                ectx.builder.ins().jump(row_hdr, &[]);
            }

            ectx.builder.switch_to_block(row_hdr);
            let row = ectx.builder.use_var(row_var);
            let rcond = ectx
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, row, chunk_len);
            ectx.builder.ins().brif(rcond, row_body, &[], exit_ret, &[]);

            ectx.builder.switch_to_block(row_body);
            ectx.builder.seal_block(row_body);
            if let Some(rf) = par_row_fuel {
                ectx.builder.def_var(ectx.loop_fuel_var, rf);
            }
            ectx.straight_line_dirty = None;

            let row_entity = match ent_hoist {
                Some((enn, ep_var, _)) => ectx.emit_branch(
                    enn,
                    clif_types::I64,
                    |ctx| {
                        let ep = ctx.builder.use_var(ep_var);
                        ctx.load(clif_types::I64, ep, 0)
                    },
                    |_| z64,
                ),
                None => z64,
            };

            let mut runtime_cols = Vec::with_capacity(hoisted_cols.len());
            let mut entity_name_ptr = None;
            for hc in &hoisted_cols {
                let cur_p = ectx.builder.use_var(hc.ptr_var);
                let (rptr, is_some) = if hc.sparse {
                    let rp = ectx.emit_branch(
                        hc.cp_nn,
                        ptr_ty,
                        |ctx| ctx.load(ptr_ty, cur_p, 0),
                        |_| zero_ptr,
                    );
                    (rp, ectx.is_non_null(rp))
                } else {
                    (cur_p, hc.cp_nn)
                };

                if let (Some(tnn), Some(tv)) = (hc.fticks_nn, hc.fticks_var) {
                    let (chk_b, pass_b) =
                        (ectx.builder.create_block(), ectx.builder.create_block());
                    ectx.builder.ins().brif(tnn, chk_b, &[], pass_b, &[]);
                    ectx.builder.switch_to_block(chk_b);
                    ectx.builder.seal_block(chk_b);
                    let tp = ectx.builder.use_var(tv);
                    let tick = ectx.load(clif_types::I32, tp, 0);
                    let newer = emit_is_newer_than(&mut ectx.builder, tick, last_run, this_run);
                    ectx.builder.ins().brif(newer, pass_b, &[], row_step, &[]);
                    ectx.builder.switch_to_block(pass_b);
                    ectx.builder.seal_block(pass_b);
                }

                if hc.comp_name == "EntityName" {
                    entity_name_ptr = Some(rptr);
                }
                let changed_ticks_ptr = hc.cticks_var.map(|v| ectx.builder.use_var(v));
                runtime_cols.push(ChunkColRuntime {
                    col_idx: hc.col_idx,
                    row_ptr: Some(rptr),
                    opt_is_some: Some(is_some),
                    changed_ticks_ptr,
                    non_null: !hc.is_opt && !hc.sparse,
                    comp_name: hc.comp_name.clone(),
                });
            }

            ectx.queries.insert(
                pcb.chain.query_idx,
                ActiveQuery::Chunk {
                    entity: row_entity,
                    cols: runtime_cols,
                },
            );

            let branchless_count = matches!(pcb.chain.sink, MirSink::Count)
                && pcb.chain.filter.is_some()
                && pcb.named_offset.is_none()
                && hoisted_cols.iter().all(|hc| hc.fticks_nn.is_none())
                && ectx.chunk_count_flush.is_some();

            if let (Some((noff, ncap)), Some(en_ptr)) = (pcb.named_offset, entity_name_ptr) {
                let has_name = ectx.is_non_null(en_ptr);
                ectx.guard_or_jump(has_name, row_step);
                let tgt_ptr = ectx.ptr_add(ud_ptr, i64::from(noff));
                let eq = ectx.emit_inline_str_eq(en_ptr, 64, tgt_ptr, ncap);
                ectx.guard_or_jump(eq, row_step);
            }
            if let Some(filt) = &pcb.chain.filter {
                let ok = ectx.eval_expr(filt)?;
                if branchless_count {
                    if let Some((cnt_var, _, _, _)) = ectx.chunk_count_flush {
                        let ok64 = ectx.builder.ins().uextend(clif_types::I64, ok);
                        let cur = ectx.builder.use_var(cnt_var);
                        let next = ectx.builder.ins().iadd(cur, ok64);
                        ectx.builder.def_var(cnt_var, next);
                    }
                } else {
                    ectx.guard_or_jump(ok, row_step);
                }
            }

            let mut matched_row_step = false;
            let sink_term = match &pcb.chain.sink {
                MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                    matched_row_step = true;
                    ectx.chunk_row_exit = Some(row_matched_step);
                    let saved_locals = ectx.locals.clone();
                    let term = ectx.emit_stmts(body)?;
                    ectx.locals = saved_locals;
                    ectx.chunk_row_exit = None;
                    term
                }
                MirSink::SpawnBatch { item, .. } => {
                    matched_row_step = true;
                    ectx.emit_spawn_in_chunk(item)?;
                    false
                }
                MirSink::Despawn => {
                    matched_row_step = true;
                    ectx.emit_cmd_despawn_val(row_entity)?;
                    false
                }
                MirSink::Trigger {
                    event,
                    payload,
                    target,
                } => {
                    matched_row_step = true;
                    let tv = target.as_ref().map(|te| ectx.eval_expr(te)).transpose()?;
                    ectx.emit_cmd_trigger_val(tv, event, payload)?;
                    false
                }
                MirSink::SendMsg { message, payload } => {
                    matched_row_step = true;
                    ectx.emit_cmd_send_msg(message, payload)?;
                    false
                }
                MirSink::Count => {
                    matched_row_step = !branchless_count;
                    false
                }
                MirSink::Reduce { expr, .. } => {
                    if let Some((acc_name, binding, opt_var, sty)) = &reduce_acc_binding {
                        let prev = ectx.locals.insert(acc_name.clone(), binding.clone());
                        match (opt_var, &binding) {
                            (Some(acc_var), LocalBinding::SimdVec { .. }) => {
                                let nv = ectx.eval_vec_simd(expr)?;
                                ectx.builder.def_var(*acc_var, nv);
                            }
                            (Some(acc_var), _) => {
                                let nv = ectx.eval_expr_for_type(expr, sty)?;
                                ectx.builder.def_var(*acc_var, nv);
                            }
                            (None, LocalBinding::Ptr { addr, .. }) => {
                                let nv = ectx.eval_expr_for_type(expr, sty)?;
                                store_val_to_mem(&mut ectx.builder, ptr_ty, *addr, sty, nv);
                            }
                            _ => {}
                        }
                        ectx.restore_local(acc_name, prev);
                    }
                    false
                }
                MirSink::Any { expr } => {
                    let hit = ectx.eval_expr(expr)?;
                    ectx.guard_or_jump(hit, row_step);
                    if let Some(soff) = pcb.sink_offset {
                        let one = ectx.i8(1);
                        if pcb.chain.parallel {
                            let sp = ectx.ptr_add(ud_ptr, i64::from(soff));
                            ectx.builder
                                .ins()
                                .atomic_store(MemFlagsData::new(), one, sp);
                        } else {
                            ectx.store(one, ud_ptr, soff);
                        }
                    }
                    if uses_fuel && !pcb.chain.parallel {
                        ectx.flush_fuel_to_ptr();
                    }
                    let dm = ectx.builder.use_var(dm_var);
                    let stop = ectx.i64(CHUNK_STOP as i64);
                    let ret_mask = ectx.builder.ins().bor(dm, stop);
                    ectx.builder.ins().return_(&[ret_mask]);
                    true
                }
                MirSink::Single { result_ty } => {
                    if let (Some(sc_off), Some(soff)) = (pcb.single_count_offset, pcb.sink_offset)
                        && let MirType::Option(inner_ty) = result_ty
                    {
                        let cnt = ectx.load(clif_types::I64, ud_ptr, sc_off);
                        let next_cnt = ectx.builder.ins().iadd_imm_s(cnt, 1);
                        ectx.store(next_cnt, ud_ptr, sc_off);

                        let is_first = ectx.builder.ins().icmp_imm_u(IntCC::Equal, next_cnt, 1);
                        let (first_b, second_b, done_b) = (
                            ectx.builder.create_block(),
                            ectx.builder.create_block(),
                            ectx.builder.create_block(),
                        );
                        ectx.builder
                            .ins()
                            .brif(is_first, first_b, &[], second_b, &[]);

                        ectx.builder.switch_to_block(first_b);
                        ectx.builder.seal_block(first_b);
                        let sp = ectx.ptr_add(ud_ptr, i64::from(soff));
                        ectx.store_single_some(sp, inner_ty, &pcb.chain, row_entity)?;
                        ectx.builder.ins().jump(done_b, &[]);

                        ectx.builder.switch_to_block(second_b);
                        ectx.builder.seal_block(second_b);
                        let sp2 = ectx.ptr_add(ud_ptr, i64::from(soff));
                        ectx.store_option_none(sp2, inner_ty);
                        if uses_fuel && !pcb.chain.parallel {
                            ectx.flush_fuel_to_ptr();
                        }
                        let dm = ectx.builder.use_var(dm_var);
                        let stop = ectx.i64(CHUNK_STOP as i64);
                        let ret_mask = ectx.builder.ins().bor(dm, stop);
                        ectx.builder.ins().return_(&[ret_mask]);

                        ectx.builder.switch_to_block(done_b);
                        ectx.builder.seal_block(done_b);
                    }
                    false
                }
            };

            if !sink_term {
                let dst = if matched_row_step {
                    row_matched_step
                } else {
                    row_step
                };
                ectx.builder.ins().jump(dst, &[]);
            }

            ectx.builder.switch_to_block(row_matched_step);
            ectx.builder.seal_block(row_matched_step);
            if let Some((cnt_var, _, _, _)) = ectx.chunk_count_flush {
                let cur = ectx.builder.use_var(cnt_var);
                let next = ectx.builder.ins().iadd_imm_s(cur, 1);
                ectx.builder.def_var(cnt_var, next);
            }
            ectx.builder.ins().jump(row_step, &[]);

            ectx.builder.switch_to_block(row_step);
            ectx.builder.seal_block(row_step);
            let cur_r = ectx.builder.use_var(row_var);
            let next_r = ectx.builder.ins().iadd_imm_s(cur_r, 1);
            ectx.builder.def_var(row_var, next_r);
            if let Some((_, ep_var, estep)) = ent_hoist {
                let cur_ep = ectx.builder.use_var(ep_var);
                let next_ep = ectx.builder.ins().iadd(cur_ep, estep);
                ectx.builder.def_var(ep_var, next_ep);
            }
            for hc in &hoisted_cols {
                let cur_p = ectx.builder.use_var(hc.ptr_var);
                let next_p = ectx.builder.ins().iadd(cur_p, hc.ptr_step);
                ectx.builder.def_var(hc.ptr_var, next_p);
                if let (Some(tv), Some(tstep)) = (hc.fticks_var, hc.fticks_step) {
                    let cur_t = ectx.builder.use_var(tv);
                    let next_t = ectx.builder.ins().iadd(cur_t, tstep);
                    ectx.builder.def_var(tv, next_t);
                }
                if let (Some(ctv), Some(ctstep)) = (hc.cticks_var, hc.cticks_step) {
                    let cur_ct = ectx.builder.use_var(ctv);
                    let next_ct = ectx.builder.ins().iadd(cur_ct, ctstep);
                    ectx.builder.def_var(ctv, next_ct);
                }
            }
            ectx.builder.ins().jump(row_hdr, &[]);
            ectx.builder.seal_block(row_hdr);

            ectx.builder.switch_to_block(exit_ret);
            ectx.builder.seal_block(exit_ret);
            ectx.flush_chunk_count();
            ectx.flush_chunk_reduce();
            if uses_fuel && !pcb.chain.parallel {
                ectx.flush_fuel_to_ptr();
            }
            let final_dm = ectx.builder.use_var(dm_var);
            ectx.builder.ins().return_(&[final_dm]);

            ectx.builder.switch_to_block(empty_ret);
            ectx.builder.seal_block(empty_ret);
            ectx.builder.ins().return_(&[z64]);
            Ok(())
        },
    )
}

/// Computes `(v / 10, v % 10)` for any unsigned `u64` **without** a hardware divide instruction.
///
/// Granlund–Montgomery magic reciprocal: `M = ceil(2^67 / 10) = 0xCCCC_CCCC_CCCC_CCCD`, so
/// `q = umulhi(v, M) >> 3` is exact for all `v in 0..=u64::MAX`, and `rem = v - q * 10`.
fn emit_div_rem_10(b: &mut FunctionBuilder<'_>, v: Value) -> (Value, Value) {
    let magic = b
        .ins()
        .iconst(clif_types::I64, 0xCCCC_CCCC_CCCC_CCCD_u64 as i64);
    let hi = b.ins().umulhi(v, magic);
    let q = b.ins().ushr_imm_u(hi, 3);
    let q10 = b.ins().imul_imm_s(q, 10);
    (q, b.ins().isub(v, q10))
}

/// Adds `delta` to the query sink match counter in `user_data` (using `atomic_rmw.add` under `@par`).
fn emit_sink_count_add(
    builder: &mut FunctionBuilder<'_>,
    ud_ptr: Value,
    soff: i32,
    delta: Value,
    parallel: bool,
) {
    let flags = MemFlagsData::new();
    if parallel {
        let sp = builder.ins().iadd_imm_s(ud_ptr, i64::from(soff));
        builder
            .ins()
            .atomic_rmw(clif_types::I64, flags, AtomicRmwOp::Add, sp, delta);
    } else {
        let cur = builder.ins().load(clif_types::I64, flags, ud_ptr, soff);
        let inc = builder.ins().iadd(cur, delta);
        builder.ins().store(flags, inc, ud_ptr, soff);
    }
}

/// Matches Bevy's `Tick::is_newer_than(last_run, this_run)` wrap-around comparison.
fn emit_is_newer_than(
    b: &mut FunctionBuilder<'_>,
    tick: Value,
    last_run: Value,
    this_run: Value,
) -> Value {
    let max_age = b.ins().iconst(clif_types::I32, 0x7FFF_FFFF);
    let d_tick = b.ins().isub(this_run, tick);
    let d_last = b.ins().isub(this_run, last_run);
    let c_tick = b.ins().umin(d_tick, max_age);
    let c_last = b.ins().umin(d_last, max_age);
    b.ins().icmp(IntCC::UnsignedLessThan, c_tick, c_last)
}

fn fault_log_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr], &[])
}

fn log_helper_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[clif_types::I32, ptr, ptr, ptr, ptr], &[])
}

fn mem_zero_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr], &[])
}

fn mem_copy_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr, ptr], &[])
}

fn cmd_ensure_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr, ptr], &[ptr])
}

fn cmd_flush_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr], &[])
}

fn fmt_bytes_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr, ptr, ptr], &[])
}

fn fmt_u64_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr, clif_types::I64], &[])
}

fn fmt_f64_signature(module: &JITModule) -> ir::Signature {
    let ptr = module.target_config().pointer_type();
    make_sig(module, &[ptr, ptr, clif_types::F64], &[])
}

/// Emits all lazily declared module-local outlined helpers once per compiled module.
pub(crate) fn emit_outlined_helpers(
    module: &mut JITModule,
    data: &mut ModuleData,
    outlined: &mut OutlinedHelpers,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    mut clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    if let Some(fid) = outlined.fault_log_fn {
        emit_fault_log_fn(module, data, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.log_fn {
        emit_log_helper_fn(module, data, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.mem_zero_fn {
        emit_mem_zero_fn(module, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.mem_copy_fn {
        emit_mem_copy_fn(module, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.cmd_ensure_fn {
        emit_cmd_ensure_fn(module, data, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.cmd_flush_fn {
        emit_cmd_flush_fn(module, data, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.fmt_bytes_fn {
        emit_fmt_bytes_fn(module, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let Some(fid) = outlined.fmt_u64_fn {
        emit_fmt_u64_fn(module, fid, ctx, fb_ctx, clif_out.as_deref_mut())?;
    }
    if let (Some(fid), Some(bytes_fid), Some(u64_fid)) = (
        outlined.fmt_f64_fn,
        outlined.fmt_bytes_fn,
        outlined.fmt_u64_fn,
    ) {
        emit_fmt_f64_fn(module, data, fid, bytes_fid, u64_fid, ctx, fb_ctx, clif_out)?;
    }
    Ok(())
}

/// Emits the shared outlined `__kalpa_mem_zero(dst, len)` helper (zero `libc`).
fn emit_mem_zero_fn(
    module: &mut JITModule,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = mem_zero_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (dst, len) = (params[0], params[1]);
        let flags = MemFlagsData::new();
        let qwords = b.ins().ushr_imm_u(len, 3);
        let zero_p = b.ins().iconst(ptr_ty, 0);
        let zero64 = b.ins().iconst(clif_types::I64, 0);
        emit_counted_loop(&mut b, ptr_ty, zero_p, qwords, |b, i| {
            let off = b.ins().ishl_imm_u(i, 3);
            let p = b.ins().iadd(dst, off);
            b.ins().store(flags, zero64, p, 0);
        });
        let qbytes = b.ins().ishl_imm_u(qwords, 3);
        let zero8 = b.ins().iconst(clif_types::I8, 0);
        emit_counted_loop(&mut b, ptr_ty, qbytes, len, |b, i| {
            let p = b.ins().iadd(dst, i);
            b.ins().store(flags, zero8, p, 0);
        });
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_mem_zero",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits the shared outlined `__kalpa_mem_copy(dst, src, len)` helper (zero `libc`).
fn emit_mem_copy_fn(
    module: &mut JITModule,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = mem_copy_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (dst, src, len) = (params[0], params[1], params[2]);
        let flags = MemFlagsData::new();
        let qwords = b.ins().ushr_imm_u(len, 3);
        let zero_p = b.ins().iconst(ptr_ty, 0);
        emit_counted_loop(&mut b, ptr_ty, zero_p, qwords, |b, i| {
            let off = b.ins().ishl_imm_u(i, 3);
            let sp = b.ins().iadd(src, off);
            let dp = b.ins().iadd(dst, off);
            let v = b.ins().load(clif_types::I64, flags, sp, 0);
            b.ins().store(flags, v, dp, 0);
        });
        let qbytes = b.ins().ishl_imm_u(qwords, 3);
        emit_counted_loop(&mut b, ptr_ty, qbytes, len, |b, i| {
            let sp = b.ins().iadd(src, i);
            let dp = b.ins().iadd(dst, i);
            let v = b.ins().load(clif_types::I8, flags, sp, 0);
            b.ins().store(flags, v, dp, 0);
        });
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_mem_copy",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits `__kalpa_cmd_ensure(sys_ctx, cmd_buf_ptr, total_bytes) -> rec_ptr` (returns `0` on failure).
fn emit_cmd_ensure_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = cmd_ensure_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (sys_ctx, cb, total_bytes) = (params[0], params[1], params[2]);
        let flags = MemFlagsData::new();
        let ptr_off = offset_of!(CmdBuf, ptr) as i32;
        let cur_off = offset_of!(CmdBuf, cursor) as i32;
        let cap_off = offset_of!(CmdBuf, cap) as i32;

        let cur = b.ins().load(ptr_ty, flags, cb, cur_off);
        let cap = b.ins().load(ptr_ty, flags, cb, cap_off);
        let avail = b.ins().isub(cap, cur);
        let need_grow = b.ins().icmp(IntCC::UnsignedLessThan, avail, total_bytes);

        let (grow_b, ok_b, fail_b) = (b.create_block(), b.create_block(), b.create_block());
        b.ins().brif(need_grow, grow_b, &[], ok_b, &[]);

        b.switch_to_block(grow_b);
        b.seal_block(grow_b);
        let rt_gv = module.declare_data_in_func(data.rt_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);
        let fn_ptr = b
            .ins()
            .load(ptr_ty, flags, rt_ptr, AbiSlot::CmdFlushOrGrow.rt_offset());
        let fn_nn = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
        let call_b = b.create_block();
        b.ins().brif(fn_nn, call_b, &[], fail_b, &[]);

        b.switch_to_block(call_b);
        b.seal_block(call_b);
        let sig_ref = b.import_signature(AbiSlot::CmdFlushOrGrow.signature(module));
        let call = b
            .ins()
            .call_indirect(sig_ref, fn_ptr, &[sys_ctx, cb, total_bytes]);
        let res = b.inst_results(call)[0];
        let res_ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
        b.ins().brif(res_ok, ok_b, &[], fail_b, &[]);

        b.switch_to_block(ok_b);
        b.seal_block(ok_b);
        let ptr = b.ins().load(ptr_ty, flags, cb, ptr_off);
        let cur2 = b.ins().load(ptr_ty, flags, cb, cur_off);
        let rec_ptr = b.ins().iadd(ptr, cur2);
        b.ins().return_(&[rec_ptr]);

        b.switch_to_block(fail_b);
        b.seal_block(fail_b);
        let zero = b.ins().iconst(ptr_ty, 0);
        b.ins().return_(&[zero]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_cmd_ensure",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits `__kalpa_cmd_flush(sys_ctx, cmd_buf_ptr)` calling Slot 6 with `min_bytes = 0`.
fn emit_cmd_flush_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = cmd_flush_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (sys_ctx, cb) = (params[0], params[1]);
        let flags = MemFlagsData::new();
        let rt_gv = module.declare_data_in_func(data.rt_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);
        let fn_ptr = b
            .ins()
            .load(ptr_ty, flags, rt_ptr, AbiSlot::CmdFlushOrGrow.rt_offset());
        let fn_nn = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
        let (call_b, done_b) = (b.create_block(), b.create_block());
        b.ins().brif(fn_nn, call_b, &[], done_b, &[]);

        b.switch_to_block(call_b);
        b.seal_block(call_b);
        let zero = b.ins().iconst(ptr_ty, 0);
        let sig_ref = b.import_signature(AbiSlot::CmdFlushOrGrow.signature(module));
        b.ins().call_indirect(sig_ref, fn_ptr, &[sys_ctx, cb, zero]);
        b.ins().jump(done_b, &[]);

        b.switch_to_block(done_b);
        b.seal_block(done_b);
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_cmd_flush",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits `__kalpa_fmt_bytes(buf, cur_ptr, src, src_len)` with UTF-8 boundary truncation.
fn emit_fmt_bytes_fn(
    module: &mut JITModule,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = fmt_bytes_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (buf, cur_ptr, src, src_len) = (params[0], params[1], params[2], params[3]);
        let flags = MemFlagsData::new();

        let cur = b.ins().load(ptr_ty, flags, cur_ptr, 0);
        let cap = b.ins().iconst(ptr_ty, JIT_STACK_LOG_CAP as i64);
        let avail = b.ins().isub(cap, cur);
        let truncated = b.ins().icmp(IntCC::UnsignedGreaterThan, src_len, avail);
        let copy_len_v = b.declare_var(ptr_ty);
        let raw_copy = b.ins().umin(src_len, avail);
        b.def_var(copy_len_v, raw_copy);

        let (adj_hdr, do_copy) = (b.create_block(), b.create_block());
        b.ins().brif(truncated, adj_hdr, &[], do_copy, &[]);

        b.switch_to_block(adj_hdr);
        let cl = b.use_var(copy_len_v);
        let gt0 = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, cl, 0);
        let chk_cont = b.create_block();
        b.ins().brif(gt0, chk_cont, &[], do_copy, &[]);
        b.switch_to_block(chk_cont);
        b.seal_block(chk_cont);
        let p = b.ins().iadd(src, cl);
        let byte = b.ins().load(clif_types::I8, flags, p, 0);
        let masked = b.ins().band_imm_s(byte, 0xC0);
        let is_cont = b.ins().icmp_imm_u(IntCC::Equal, masked, 0x80);
        let dec_b = b.create_block();
        b.ins().brif(is_cont, dec_b, &[], do_copy, &[]);
        b.switch_to_block(dec_b);
        b.seal_block(dec_b);
        let cl_dec = b.ins().iadd_imm_s(cl, -1);
        b.def_var(copy_len_v, cl_dec);
        b.ins().jump(adj_hdr, &[]);
        b.seal_block(adj_hdr);

        b.switch_to_block(do_copy);
        b.seal_block(do_copy);
        let final_len = b.use_var(copy_len_v);
        let zero = b.ins().iconst(ptr_ty, 0);
        emit_counted_loop(&mut b, ptr_ty, zero, final_len, |b, i| {
            let sp = b.ins().iadd(src, i);
            let cur_plus = b.ins().iadd(cur, i);
            let dp = b.ins().iadd(buf, cur_plus);
            let ch = b.ins().load(clif_types::I8, flags, sp, 0);
            b.ins().store(flags, ch, dp, 0);
        });
        let new_cur = b.ins().iadd(cur, final_len);
        b.ins().store(flags, new_cur, cur_ptr, 0);
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_fmt_bytes",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Appends one ASCII byte into `buf[*cur_ptr]` inside outlined formatting helpers.
fn emit_append_ascii_byte_raw(
    b: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    buf: Value,
    cur_ptr: Value,
    byte_val: Value,
) {
    let flags = MemFlagsData::new();
    let cur = b.ins().load(ptr_ty, flags, cur_ptr, 0);
    let ok = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedLessThan, cur, JIT_STACK_LOG_CAP as i64);
    let (wr_b, done_b) = (b.create_block(), b.create_block());
    b.ins().brif(ok, wr_b, &[], done_b, &[]);
    b.switch_to_block(wr_b);
    b.seal_block(wr_b);
    let dp = b.ins().iadd(buf, cur);
    b.ins().store(flags, byte_val, dp, 0);
    let next = b.ins().iadd_imm_s(cur, 1);
    b.ins().store(flags, next, cur_ptr, 0);
    b.ins().jump(done_b, &[]);
    b.switch_to_block(done_b);
    b.seal_block(done_b);
}

/// Emits `__kalpa_fmt_u64(buf, cur_ptr, val)` using division-free `umulhi` base-10 formatting.
fn emit_fmt_u64_fn(
    module: &mut JITModule,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = fmt_u64_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (buf, cur_ptr, val) = (params[0], params[1], params[2]);
        let flags = MemFlagsData::new();

        let tmp_ss = alloc_stack_slot(&mut b, 24, 1);
        let tmp_ptr = b.ins().stack_addr(ptr_ty, tmp_ss, 0);
        let len_v = b.declare_var(ptr_ty);
        let cur_v = b.declare_var(clif_types::I64);
        let z = b.ins().iconst(ptr_ty, 0);
        b.def_var(len_v, z);
        b.def_var(cur_v, val);

        let (hdr, rev_hdr, rev_body, done) = (
            b.create_block(),
            b.create_block(),
            b.create_block(),
            b.create_block(),
        );
        b.ins().jump(hdr, &[]);

        b.switch_to_block(hdr);
        let v = b.use_var(cur_v);
        let (q, rem) = emit_div_rem_10(&mut b, v);
        let digit = b.ins().iadd_imm_s(rem, i64::from(b'0'));
        let digit8 = b.ins().ireduce(clif_types::I8, digit);
        let l = b.use_var(len_v);
        let tp = b.ins().iadd(tmp_ptr, l);
        b.ins().store(flags, digit8, tp, 0);
        let l1 = b.ins().iadd_imm_s(l, 1);
        b.def_var(len_v, l1);
        b.def_var(cur_v, q);
        let nz = b.ins().icmp_imm_u(IntCC::NotEqual, q, 0);
        b.ins().brif(nz, hdr, &[], rev_hdr, &[]);
        b.seal_block(hdr);

        b.switch_to_block(rev_hdr);
        let rem_len = b.use_var(len_v);
        let gt0 = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, rem_len, 0);
        b.ins().brif(gt0, rev_body, &[], done, &[]);
        b.switch_to_block(rev_body);
        b.seal_block(rev_body);
        let r1 = b.ins().iadd_imm_s(rem_len, -1);
        b.def_var(len_v, r1);
        let sp = b.ins().iadd(tmp_ptr, r1);
        let ch = b.ins().load(clif_types::I8, flags, sp, 0);
        emit_append_ascii_byte_raw(&mut b, ptr_ty, buf, cur_ptr, ch);
        b.ins().jump(rev_hdr, &[]);
        b.seal_block(rev_hdr);

        b.switch_to_block(done);
        b.seal_block(done);
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_fmt_u64",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits `__kalpa_fmt_f64(buf, cur_ptr, val)` with 3 decimal places and zero hardware division.
#[allow(clippy::too_many_arguments)]
fn emit_fmt_f64_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    func_id: FuncId,
    fmt_bytes_fid: FuncId,
    fmt_u64_fid: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = fmt_f64_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (buf, cur_ptr, val) = (params[0], params[1], params[2]);

        let strs_gv = module.declare_data_in_func(data.strs_data, b.func);
        let bytes_ref = module.declare_func_in_func(fmt_bytes_fid, b.func);
        let u64_ref = module.declare_func_in_func(fmt_u64_fid, b.func);
        let mut append_lit = |b: &mut FunctionBuilder<'_>, s: &str| {
            let (off, len) = data.str_pool.intern(s);
            let base = b.ins().symbol_value(ptr_ty, strs_gv);
            let sp = if off == 0 {
                base
            } else {
                b.ins().iadd_imm_s(base, i64::from(off))
            };
            let sl = b.ins().iconst(ptr_ty, i64::from(len));
            b.ins().call(bytes_ref, &[buf, cur_ptr, sp, sl]);
        };

        let done_b = b.create_block();
        let is_nan = b.ins().fcmp(FloatCC::Unordered, val, val);
        let (nan_b, not_nan) = (b.create_block(), b.create_block());
        b.ins().brif(is_nan, nan_b, &[], not_nan, &[]);
        b.switch_to_block(nan_b);
        b.seal_block(nan_b);
        append_lit(&mut b, "NaN");
        b.ins().jump(done_b, &[]);

        b.switch_to_block(not_nan);
        b.seal_block(not_nan);
        let zero = b.ins().f64const(0.0);
        let is_neg = b.ins().fcmp(FloatCC::LessThan, val, zero);
        let (neg_b, pos_b, abs_b) = (b.create_block(), b.create_block(), b.create_block());
        b.append_block_param(abs_b, clif_types::F64);
        b.ins().brif(is_neg, neg_b, &[], pos_b, &[]);
        b.switch_to_block(neg_b);
        b.seal_block(neg_b);
        let minus = b.ins().iconst(clif_types::I8, i64::from(b'-'));
        emit_append_ascii_byte_raw(&mut b, ptr_ty, buf, cur_ptr, minus);
        let neg_v = b.ins().fneg(val);
        b.ins().jump(abs_b, &[neg_v.into()]);
        b.switch_to_block(pos_b);
        b.seal_block(pos_b);
        b.ins().jump(abs_b, &[val.into()]);

        b.switch_to_block(abs_b);
        b.seal_block(abs_b);
        let av = b.block_params(abs_b)[0];

        let max_f = b.ins().f64const(f64::MAX);
        let is_inf = b.ins().fcmp(FloatCC::GreaterThan, av, max_f);
        let (inf_b, fin_chk) = (b.create_block(), b.create_block());
        b.ins().brif(is_inf, inf_b, &[], fin_chk, &[]);
        b.switch_to_block(inf_b);
        b.seal_block(inf_b);
        append_lit(&mut b, "inf");
        b.ins().jump(done_b, &[]);

        b.switch_to_block(fin_chk);
        b.seal_block(fin_chk);
        let lim = b.ins().f64const(1e15);
        let too_big = b.ins().fcmp(FloatCC::GreaterThanOrEqual, av, lim);
        let (big_b, fin_b) = (b.create_block(), b.create_block());
        b.ins().brif(too_big, big_b, &[], fin_b, &[]);
        b.switch_to_block(big_b);
        b.seal_block(big_b);
        append_lit(&mut b, "<large>");
        b.ins().jump(done_b, &[]);

        b.switch_to_block(fin_b);
        b.seal_block(fin_b);
        let ip = b.ins().fcvt_to_uint_sat(clif_types::I64, av);
        let ipf = b.ins().fcvt_from_uint(clif_types::F64, ip);
        let frac = b.ins().fsub(av, ipf);
        let k1000 = b.ins().f64const(1000.0);
        let half = b.ins().f64const(0.5);
        let scaled = b.ins().fmul(frac, k1000);
        let rounded = b.ins().fadd(scaled, half);
        let f_int_raw = b.ins().fcvt_to_uint_sat(clif_types::I64, rounded);
        let carry = b
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, f_int_raw, 1000);
        let ip_plus_1 = b.ins().iadd_imm_s(ip, 1);
        let ip_adj = b.ins().select(carry, ip_plus_1, ip);
        let f_sub = b.ins().iadd_imm_s(f_int_raw, -1000);
        let f_int = b.ins().select(carry, f_sub, f_int_raw);

        b.ins().call(u64_ref, &[buf, cur_ptr, ip_adj]);
        let dot = b.ins().iconst(clif_types::I8, i64::from(b'.'));
        emit_append_ascii_byte_raw(&mut b, ptr_ty, buf, cur_ptr, dot);
        let (q1, d0) = emit_div_rem_10(&mut b, f_int);
        let (q2, d1) = emit_div_rem_10(&mut b, q1);
        let (_, d2) = emit_div_rem_10(&mut b, q2);
        for d in [d2, d1, d0] {
            let dc = b.ins().iadd_imm_s(d, i64::from(b'0'));
            let dc8 = b.ins().ireduce(clif_types::I8, dc);
            emit_append_ascii_byte_raw(&mut b, ptr_ty, buf, cur_ptr, dc8);
        }
        b.ins().jump(done_b, &[]);

        b.switch_to_block(done_b);
        b.seal_block(done_b);
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_fmt_f64",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Counts top-level (outside chunk callbacks) read-only resource accesses per `res_idx` so
/// hot resources like `InputSnapshot` can be cached once at function entry.
fn count_direct_ro_res_stmts(stmts: &[MirStmt], counts: &mut [u32]) {
    for stmt in stmts {
        match stmt {
            MirStmt::Let { expr, .. }
            | MirStmt::Assign { expr, .. }
            | MirStmt::Despawn { entity: expr } => {
                count_direct_ro_res_expr(expr, counts);
            }
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                count_direct_ro_res_expr(expr, counts);
                if let Some(eb) = else_body {
                    count_direct_ro_res_stmts(eb, counts);
                }
            }
            MirStmt::Spawn(sp) => count_direct_ro_res_spawn(sp, counts),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                count_direct_ro_res_expr(start, counts);
                count_direct_ro_res_expr(end, counts);
                count_direct_ro_res_spawn(item, counts);
            }
            MirStmt::Insert { entity, comps, .. } => {
                count_direct_ro_res_expr(entity, counts);
                for c in comps {
                    for (_, e) in &c.field_writes {
                        count_direct_ro_res_expr(e, counts);
                    }
                }
            }
            MirStmt::Remove { entity, .. } => count_direct_ro_res_expr(entity, counts),
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                count_direct_ro_res_expr(src, counts);
                count_direct_ro_res_expr(dst, counts);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    count_direct_ro_res_expr(t, counts);
                }
                count_direct_ro_res_expr(payload, counts);
            }
            MirStmt::SendMsg { payload, .. } => count_direct_ro_res_expr(payload, counts),
            MirStmt::QueryChain(q) => {
                if let Some(et) = &q.entity_target {
                    count_direct_ro_res_expr(et, counts);
                    if let Some(f) = &q.filter {
                        count_direct_ro_res_expr(f, counts);
                    }
                    if let MirSink::Update { body, .. } | MirSink::ForEach { body } = &q.sink {
                        count_direct_ro_res_stmts(body, counts);
                    }
                }
                if let Some(nt) = &q.named_target {
                    count_direct_ro_res_expr(nt, counts);
                }
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    count_direct_ro_res_expr(a, counts);
                }
            }
            MirStmt::Assert { cond, .. } => count_direct_ro_res_expr(cond, counts),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                count_direct_ro_res_expr(cond, counts);
                count_direct_ro_res_stmts(then_body, counts);
                count_direct_ro_res_stmts(else_body, counts);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                count_direct_ro_res_expr(scrutinee, counts);
                for (_, body) in arms {
                    count_direct_ro_res_stmts(body, counts);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                count_direct_ro_res_expr(start, counts);
                count_direct_ro_res_expr(end, counts);
                count_direct_ro_res_stmts(body, counts);
            }
            MirStmt::Return(Some(e)) => count_direct_ro_res_expr(e, counts),
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::StopPropagation
            | MirStmt::Return(None) => {}
        }
    }
}

fn count_direct_ro_res_spawn(sp: &crate::mir::MirSpawn, counts: &mut [u32]) {
    for c in &sp.comps {
        for (_, e) in &c.field_writes {
            count_direct_ro_res_expr(e, counts);
        }
    }
    for ch in &sp.children {
        count_direct_ro_res_spawn(ch, counts);
    }
}

fn count_direct_ro_res_expr(expr: &MirExpr, counts: &mut [u32]) {
    match expr {
        MirExpr::ResRead { res_idx, .. }
        | MirExpr::InputMethod { res_idx, .. }
        | MirExpr::FrameTimeWrappedSecs { res_idx, .. } => {
            if let Some(slot) = counts.get_mut(*res_idx as usize) {
                *slot = slot.saturating_add(1);
            }
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            count_direct_ro_res_expr(base, counts);
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            count_direct_ro_res_expr(expr, counts);
            if let Some(d) = default {
                count_direct_ro_res_expr(d, counts);
            }
        }
        MirExpr::Index { base, index, .. } => {
            count_direct_ro_res_expr(base, counts);
            count_direct_ro_res_expr(index, counts);
        }
        MirExpr::Binary { lhs, rhs, .. } => {
            count_direct_ro_res_expr(lhs, counts);
            count_direct_ro_res_expr(rhs, counts);
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                count_direct_ro_res_expr(e, counts);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, e) in field_writes {
                count_direct_ro_res_expr(e, counts);
            }
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            count_direct_ro_res_expr(cond, counts);
            count_direct_ro_res_stmts(then_body, counts);
            if let Some(tv) = then_val {
                count_direct_ro_res_expr(tv, counts);
            }
            count_direct_ro_res_stmts(else_body, counts);
            if let Some(ev) = else_val {
                count_direct_ro_res_expr(ev, counts);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            count_direct_ro_res_expr(scrutinee, counts);
            for (_, body, tail) in arms {
                count_direct_ro_res_stmts(body, counts);
                if let Some(tv) = tail {
                    count_direct_ro_res_expr(tv, counts);
                }
            }
        }
        _ => {}
    }
}

/// Emits the shared outlined `__kalpa_fault_log(msg_ptr, msg_len)` helper called by guards.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_fault_log_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = fault_log_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (msg_ptr, msg_len) = (params[0], params[1]);
        let rt_gv = module.declare_data_in_func(data.rt_data, b.func);
        let strs_gv = module.declare_data_in_func(data.strs_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);
        let flags = MemFlagsData::new();
        let fn_ptr = b
            .ins()
            .load(ptr_ty, flags, rt_ptr, AbiSlot::LogOrFault.rt_offset());
        let non_null = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
        let (call_b, done_b) = (b.create_block(), b.create_block());
        b.ins().brif(non_null, call_b, &[], done_b, &[]);
        b.switch_to_block(call_b);
        b.seal_block(call_b);
        let host_ctx = b.ins().load(ptr_ty, flags, rt_ptr, RT_HOST_CTX_OFFSET);
        let (toff, tlen) = data.str_pool.intern("kratu_jit");
        let strs_base = b.ins().symbol_value(ptr_ty, strs_gv);
        let tptr = if toff == 0 {
            strs_base
        } else {
            b.ins().iadd_imm_s(strs_base, i64::from(toff))
        };
        let tlen_v = b.ins().iconst(ptr_ty, i64::from(tlen));
        let lvl_v = b.ins().iconst(clif_types::I32, i64::from(LOG_LEVEL_ERROR));
        let sig_ref = b.import_signature(AbiSlot::LogOrFault.signature(module));
        b.ins().call_indirect(
            sig_ref,
            fn_ptr,
            &[host_ctx, lvl_v, tptr, tlen_v, msg_ptr, msg_len],
        );
        b.ins().jump(done_b, &[]);
        b.switch_to_block(done_b);
        b.seal_block(done_b);
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_fault_log",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Emits the shared outlined `__kalpa_log(level, tptr, tlen, mptr, mlen)` helper for Slot 12 logs.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn emit_log_helper_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    func_id: FuncId,
    ctx: &mut cranelift_codegen::Context,
    fb_ctx: &mut FunctionBuilderContext,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    ctx.func.signature = log_helper_signature(module);
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (lvl_v, tptr, tlen, mptr, mlen) =
            (params[0], params[1], params[2], params[3], params[4]);
        let rt_gv = module.declare_data_in_func(data.rt_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);
        let flags = MemFlagsData::new();
        let fn_ptr = b
            .ins()
            .load(ptr_ty, flags, rt_ptr, AbiSlot::LogOrFault.rt_offset());
        let non_null = b.ins().icmp_imm_s(IntCC::NotEqual, fn_ptr, 0);
        let (call_b, done_b) = (b.create_block(), b.create_block());
        b.ins().brif(non_null, call_b, &[], done_b, &[]);
        b.switch_to_block(call_b);
        b.seal_block(call_b);
        let host_ctx = b.ins().load(ptr_ty, flags, rt_ptr, RT_HOST_CTX_OFFSET);
        let sig_ref = b.import_signature(AbiSlot::LogOrFault.signature(module));
        b.ins()
            .call_indirect(sig_ref, fn_ptr, &[host_ctx, lvl_v, tptr, tlen, mptr, mlen]);
        b.ins().jump(done_b, &[]);
        b.switch_to_block(done_b);
        b.seal_block(done_b);
        b.ins().return_(&[]);
        b.finalize(target_cfg);
    }
    verify_and_define(
        module,
        func_id,
        "__kalpa_log",
        CompileTier::Fast,
        ctx,
        clif_out,
    )
}

/// Runs Cranelift's IR verifier when capturing CLIF or in debug builds, compiles the
/// function into `module` using either `opt_level=none` (`Fast`) or `opt_level=speed` (`Speed`),
/// and immediately clears `ctx` to keep peak compile memory tiny.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn verify_and_define(
    module: &mut JITModule,
    func_id: FuncId,
    label: &str,
    tier: CompileTier,
    ctx: &mut cranelift_codegen::Context,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    if (clif_out.is_some() || cfg!(debug_assertions))
        && let Err(errs) = cranelift_codegen::verifier::verify_function(&ctx.func, module.isa())
    {
        return Err(KratuError::Codegen(format!(
            "CLIF verification failed: {errs}"
        )));
    }
    if let Some(out) = clif_out {
        out.push_str(&format!("; fn {label}\n{}\n", ctx.func.display()));
    }
    let mut ctrl_plane = ControlPlane::default();
    let compile_res = match tier {
        CompileTier::Fast => {
            let fast_isa = cached_fast_isa()?;
            ctx.compile(&*fast_isa, &mut ctrl_plane)
        }
        CompileTier::Speed => ctx.compile(module.isa(), &mut ctrl_plane),
    };
    let alignment = u64::from(
        compile_res
            .map_err(|e| ModuleError::Compilation(e.inner))?
            .buffer
            .alignment,
    );
    let compiled = ctx
        .compiled_code()
        .ok_or_else(|| KratuError::Codegen("missing compiled code buffer".into()))?;
    let raw_relocs = compiled.buffer.relocs();
    let mut relocs = Vec::with_capacity(raw_relocs.len());
    for reloc in raw_relocs {
        relocs.push(ModuleReloc::from_mach_reloc(reloc, &ctx.func, func_id));
    }
    module.define_function_bytes(func_id, alignment, compiled.code_buffer(), &relocs)?;
    module.clear_context(ctx);
    Ok(())
}

fn assign_to_binop(op: AssignOp) -> BinOp {
    match op {
        AssignOp::Assign | AssignOp::AddAssign => BinOp::Add,
        AssignOp::SubAssign => BinOp::Sub,
        AssignOp::MulAssign => BinOp::Mul,
        AssignOp::DivAssign => BinOp::Div,
        AssignOp::RemAssign => BinOp::Rem,
        AssignOp::BitAndAssign => BinOp::BitAnd,
        AssignOp::BitOrAssign => BinOp::BitOr,
        AssignOp::BitXorAssign => BinOp::BitXor,
        AssignOp::ShlAssign => BinOp::Shl,
        AssignOp::ShrAssign => BinOp::Shr,
    }
}

fn lvalue_ty(lv: &MirLValue) -> MirType {
    match lv {
        MirLValue::Local { ty, .. }
        | MirLValue::QueryCol { ty, .. }
        | MirLValue::Res { ty, .. }
        | MirLValue::Field { ty, .. } => ty.clone(),
        MirLValue::Index { elem_ty, .. } => elem_ty.clone(),
    }
}

/// Returns `true` if executing `chain`'s chunk callback can ever consume or forward `loop_fuel`
/// (i.e. contains a `ForRange`, `SpawnBatch`, `HelperFnCall`, or nested query chain).
fn chain_uses_fuel(chain: &MirQueryChain) -> bool {
    if chain.filter.as_ref().is_some_and(expr_uses_fuel) {
        return true;
    }
    match &chain.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => stmts_use_fuel(body),
        MirSink::SpawnBatch { item, .. } => spawn_uses_fuel(item),
        MirSink::Trigger {
            payload, target, ..
        } => expr_uses_fuel(payload) || target.as_ref().is_some_and(expr_uses_fuel),
        MirSink::SendMsg { payload, .. } => expr_uses_fuel(payload),
        MirSink::Reduce { expr, .. } | MirSink::Any { expr } => expr_uses_fuel(expr),
        MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => false,
    }
}

fn spawn_uses_fuel(sp: &crate::mir::MirSpawn) -> bool {
    sp.comps
        .iter()
        .any(|c| c.field_writes.iter().any(|(_, e)| expr_uses_fuel(e)))
        || sp.children.iter().any(spawn_uses_fuel)
}

fn stmts_use_fuel(stmts: &[MirStmt]) -> bool {
    stmts.iter().any(|s| match s {
        MirStmt::ForRange { .. } | MirStmt::SpawnBatch { .. } | MirStmt::QueryChain(_) => true,
        MirStmt::Let { expr, .. } => expr_uses_fuel(expr),
        MirStmt::Assign { target, expr, .. } => lvalue_uses_fuel(target) || expr_uses_fuel(expr),
        MirStmt::Spawn(sp) => spawn_uses_fuel(sp),
        MirStmt::Insert { entity, comps, .. } => {
            expr_uses_fuel(entity)
                || comps
                    .iter()
                    .any(|c| c.field_writes.iter().any(|(_, e)| expr_uses_fuel(e)))
        }
        MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => expr_uses_fuel(entity),
        MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
            expr_uses_fuel(src) || expr_uses_fuel(dst)
        }
        MirStmt::Trigger {
            target, payload, ..
        } => target.as_ref().is_some_and(expr_uses_fuel) || expr_uses_fuel(payload),
        MirStmt::SendMsg { payload, .. } => expr_uses_fuel(payload),
        MirStmt::StopPropagation => false,
        MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
            args.iter().any(expr_uses_fuel)
        }
        MirStmt::Assert { cond, .. } => expr_uses_fuel(cond),
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => expr_uses_fuel(cond) || stmts_use_fuel(then_body) || stmts_use_fuel(else_body),
        MirStmt::Match {
            scrutinee, arms, ..
        } => expr_uses_fuel(scrutinee) || arms.iter().any(|(_, b)| stmts_use_fuel(b)),
        MirStmt::Return(e) => e.as_ref().is_some_and(expr_uses_fuel),
        MirStmt::LetPat {
            expr, else_body, ..
        } => expr_uses_fuel(expr) || else_body.as_deref().is_some_and(stmts_use_fuel),
        MirStmt::SetState { .. } | MirStmt::Break | MirStmt::Continue => false,
    })
}

fn lvalue_uses_fuel(lv: &MirLValue) -> bool {
    match lv {
        MirLValue::Field { base, .. } => lvalue_uses_fuel(base),
        MirLValue::Index { base, index, .. } => lvalue_uses_fuel(base) || expr_uses_fuel(index),
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => false,
    }
}

fn expr_uses_fuel(e: &MirExpr) -> bool {
    match e {
        MirExpr::HelperFnCall { .. } | MirExpr::QueryExpr(_) => true,
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. } => expr_uses_fuel(base),
        MirExpr::Index { base, index, .. } => expr_uses_fuel(base) || expr_uses_fuel(index),
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::OptionSome { expr, .. } => expr_uses_fuel(expr),
        MirExpr::Binary { lhs, rhs, .. } => expr_uses_fuel(lhs) || expr_uses_fuel(rhs),
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. } => elems.iter().any(expr_uses_fuel),
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            field_writes.iter().any(|(_, ex)| expr_uses_fuel(ex))
        }
        MirExpr::FrameTimeWrappedSecs { period, .. } => expr_uses_fuel(period),
        MirExpr::OptionMethod { expr, default, .. } => {
            expr_uses_fuel(expr) || default.as_deref().is_some_and(expr_uses_fuel)
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            expr_uses_fuel(cond)
                || stmts_use_fuel(then_body)
                || then_val.as_deref().is_some_and(expr_uses_fuel)
                || stmts_use_fuel(else_body)
                || else_val.as_deref().is_some_and(expr_uses_fuel)
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            expr_uses_fuel(scrutinee)
                || arms.iter().any(|(_, b, tv)| {
                    stmts_use_fuel(b) || tv.as_deref().is_some_and(expr_uses_fuel)
                })
        }
        MirExpr::Literal(_)
        | MirExpr::Local { .. }
        | MirExpr::StateHandle(_)
        | MirExpr::QueryEntity(_)
        | MirExpr::QueryColRead { .. }
        | MirExpr::QueryOptIsSome { .. }
        | MirExpr::ResRead { .. }
        | MirExpr::EventPayload(_)
        | MirExpr::EventTarget
        | MirExpr::InState { .. }
        | MirExpr::OptionNone { .. }
        | MirExpr::InputMethod { .. } => false,
    }
}

fn stmt_may_early_exit(stmt: &MirStmt) -> bool {
    match stmt {
        MirStmt::Return(_) | MirStmt::Break | MirStmt::Continue => true,
        MirStmt::LetPat {
            else_body: Some(_), ..
        } => true,
        MirStmt::If {
            then_body,
            else_body,
            ..
        } => then_body.iter().any(stmt_may_early_exit) || else_body.iter().any(stmt_may_early_exit),
        MirStmt::Match { arms, .. } => arms.iter().any(|(_, b)| b.iter().any(stmt_may_early_exit)),
        _ => false,
    }
}

fn lvalue_root_dense_query_col(lv: &MirLValue, q_idx: u32) -> Option<u32> {
    let mut cur = lv;
    loop {
        match cur {
            MirLValue::QueryCol {
                query_idx,
                col_idx,
                is_opt: false,
                sparse: false,
                ..
            } if *query_idx == q_idx && *col_idx < 63 => return Some(*col_idx),
            MirLValue::Field { base, .. } | MirLValue::Index { base, .. } => cur = base,
            _ => return None,
        }
    }
}

/// Collects the bitmask of non-sync required dense columns written unconditionally on every row
/// of a non-empty chunk, allowing `dm_var` updates to be hoisted outside the inner row loop.
fn collect_unconditional_dirty_mask(
    body: &[MirStmt],
    q_idx: u32,
    hoisted_cols: &[HoistedColVars],
    ectx: &FnEmitCtx<'_, '_>,
) -> u64 {
    let mut mask = 0u64;
    for stmt in body {
        if let MirStmt::Assign { target, .. } = stmt
            && let Some(cidx) = lvalue_root_dense_query_col(target, q_idx)
            && hoisted_cols.iter().any(|hc| {
                hc.col_idx == cidx
                    && !hc.is_opt
                    && !hc.sparse
                    && !ectx.is_sync_component_name(&hc.comp_name)
            })
        {
            mask |= 1u64 << cidx;
        }
        if stmt_may_early_exit(stmt) {
            break;
        }
    }
    mask
}

/// Matches a simple single-column 1-byte `bool` filter (`c.m.active` or `!c.m.active` at offset 0)
/// eligible for the 64 B/iter `I8X16` SIMD `MirSink::Count` fast-path. Returns `Some(negated)`.
fn match_simd_bool_count(filter: Option<&MirExpr>, q_idx: u32, col_idx: u32) -> Option<bool> {
    let (inner, negated) = match filter? {
        MirExpr::Unary {
            op: crate::mir::UnaryOp::Not,
            expr,
            ..
        } => (expr.as_ref(), true),
        other => (other, false),
    };
    let is_offset0_bool = match inner {
        MirExpr::Field {
            base,
            offset: 0,
            ty: MirType::Bool,
        } => matches!(
            base.as_ref(),
            MirExpr::QueryColRead {
                query_idx,
                col_idx: ci,
                is_opt: false,
                sparse: false,
                ..
            } if *query_idx == q_idx && *ci == col_idx
        ),
        MirExpr::QueryColRead {
            query_idx,
            col_idx: ci,
            is_opt: false,
            sparse: false,
            ty: MirType::Bool,
            ..
        } if *query_idx == q_idx && *ci == col_idx => true,
        _ => false,
    };
    is_offset0_bool.then_some(negated)
}

/// Matches a contiguous wrapping integer addition `MirSink::Reduce` (`s + c.v.x` or `c.v.x + s`
/// at offset `0`) for `i32`/`u32`/`i64`/`u64`. Returns `Some(elem_bytes)` (`4` or `8`).
fn match_simd_int_reduce(
    sink: &MirSink,
    q_idx: u32,
    col_idx: u32,
    acc_name: &str,
    sty: &MirType,
) -> Option<u32> {
    let elem_bytes = match sty {
        MirType::I32 | MirType::U32 => 4u32,
        MirType::I64 | MirType::U64 => 8u32,
        _ => return None,
    };
    let MirSink::Reduce { expr, .. } = sink else {
        return None;
    };
    let MirExpr::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
        ty,
    } = expr
    else {
        return None;
    };
    if ty != sty {
        return None;
    }
    let is_acc = |e: &MirExpr| matches!(e, MirExpr::Local { name, .. } if name == acc_name);
    let col_expr = if is_acc(lhs) {
        rhs.as_ref()
    } else if is_acc(rhs) {
        lhs.as_ref()
    } else {
        return None;
    };
    let is_offset0_col = match col_expr {
        MirExpr::Field {
            base,
            offset: 0,
            ty: fty,
        } if fty == sty => matches!(
            base.as_ref(),
            MirExpr::QueryColRead {
                query_idx,
                col_idx: ci,
                is_opt: false,
                sparse: false,
                ..
            } if *query_idx == q_idx && *ci == col_idx
        ),
        MirExpr::QueryColRead {
            query_idx,
            col_idx: ci,
            is_opt: false,
            sparse: false,
            ty: cty,
            ..
        } if *query_idx == q_idx && *ci == col_idx && cty == sty => true,
        _ => false,
    };
    is_offset0_col.then_some(elem_bytes)
}
