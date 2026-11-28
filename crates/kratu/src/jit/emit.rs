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

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types as clif_types;
use cranelift_codegen::ir::{self, AtomicRmwOp, InstBuilder, MemFlagsData, StackSlot, Value};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, ChunkView, ColView, FOR_EACH_PAR, FOR_EACH_SEQ, KalpaHostApi,
    KalpaResult, LOG_LEVEL_ERROR, LOG_LEVEL_TRACE,
};

use super::data::{
    HandlePatch, ModuleData, RT_HANDLES_OFFSET, RT_HOST_CTX_OFFSET, RT_MOD_CTX_OFFSET,
};
use super::expr::{
    alloc_stack_slot, clif_scalar_type, emit_mem_zero, load_val_from_mem, store_val_to_mem,
    vec_lanes,
};
use super::types::{JIT_LOOP_FUEL, JIT_STACK_LOG_CAP, KratuError};
use super::{
    chunk_cb_signature, helper_signature, init_signature, make_sig, observer_signature,
    system_signature,
};
use crate::mir::passes::query_uses_entity;
use crate::mir::{
    AssignOp, BinOp, MirExpr, MirHelperFn, MirLValue, MirModule, MirObserver, MirPattern,
    MirQueryAccess, MirQueryChain, MirSink, MirStmt, MirSystem, MirType, align_up,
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
        }
    }
}

/// Per-row runtime pointers cached for one data column inside a `ChunkCallbackFn`.
#[derive(Clone)]
pub(crate) struct ChunkColRuntime {
    pub(crate) col_idx: u32,
    pub(crate) row_ptr: Option<Value>,
    pub(crate) opt_is_some: Option<Value>,
    pub(crate) changed_ticks_base: Option<Value>,
    pub(crate) row_idx: Option<Value>,
    pub(crate) non_null: bool,
}

/// One arm of a value-producing `match` expression: `(pattern, body_stmts, optional_tail_expr)`.
pub(crate) type MatchExprArm = (MirPattern, Vec<MirStmt>, Option<Box<MirExpr>>);

/// Module-wide mutable compilation state shared across all functions in one [`MirModule`].
pub(crate) struct SharedEmitEnv<'a> {
    pub(crate) mir: &'a MirModule,
    pub(crate) helper_funcs: &'a HashMap<String, FuncId>,
    pub(crate) host_syms: &'a HashMap<&'a str, *const u8>,
    pub(crate) leaf_funcs: HashMap<String, FuncId>,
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
    pub(crate) named_offset: Option<(i32, u32)>,
    pub(crate) evt_target_offset: Option<i32>,
    pub(crate) evt_payload_offset: Option<(i32, MirType)>,
    pub(crate) in_state_map: HashMap<String, u32>,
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
    pub(crate) locals: HashMap<String, LocalBinding>,
    pub(crate) queries: HashMap<u32, ActiveQuery>,
    pub(crate) in_state_map: &'a HashMap<String, u32>,
    pub(crate) event_payload: Option<(Value, MirType)>,
    pub(crate) event_target: Option<Value>,
    pub(crate) loop_stack: Vec<LoopTargets>,
    pub(crate) helper_funcs: &'a HashMap<String, FuncId>,
    pub(crate) leaf_funcs: &'a mut HashMap<String, FuncId>,
    pub(crate) host_syms: &'a HashMap<&'a str, *const u8>,
    pub(crate) chunk_cb_queue: &'a mut Vec<PendingChunkCb>,
    pub(crate) next_cb_id: &'a mut u32,
    pub(crate) helper_ret_out: Option<(Value, MirType)>,
    pub(crate) is_chunk_cb: bool,
    pub(crate) abi_sigs: [Option<ir::SigRef>; 13],
    pub(crate) chunk_count_flush: Option<(Variable, Value, i32, bool)>,
    pub(crate) straight_line_dirty: Option<(u32, u64)>,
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
        mut builder: FunctionBuilder<'b>,
        in_state_map: &'a HashMap<String, u32>,
        helper_funcs: &'a HashMap<String, FuncId>,
        leaf_funcs: &'a mut HashMap<String, FuncId>,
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
            locals: HashMap::new(),
            queries: HashMap::new(),
            in_state_map,
            event_payload: None,
            event_target: None,
            loop_stack: Vec::new(),
            helper_funcs,
            leaf_funcs,
            host_syms,
            chunk_cb_queue,
            next_cb_id,
            helper_ret_out: None,
            is_chunk_cb: false,
            abi_sigs: [None; 13],
            chunk_count_flush: None,
            straight_line_dirty: None,
        }
    }

    // --- Zero-Cost Cranelift IR Shorthands ---

    /// Initializes the per-invocation `loop_fuel` register to [`JIT_LOOP_FUEL`] (`65_536`).
    pub(crate) fn init_fuel(&mut self) {
        let fuel = self.i32(i64::from(JIT_LOOP_FUEL));
        self.builder.def_var(self.loop_fuel_var, fuel);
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
    pub(crate) fn emit_fuel_tick(&mut self, exhaust_block: ir::Block) {
        let fuel = self.builder.use_var(self.loop_fuel_var);
        let exhausted = self.builder.ins().icmp_imm_u(IntCC::Equal, fuel, 0);
        self.emit_if(exhausted, |ctx| {
            ctx.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "loop fuel exhausted");
        });
        let still_ok = self.builder.ins().icmp_imm_u(IntCC::NotEqual, fuel, 0);
        self.guard_or_jump(still_ok, exhaust_block);
        let next_fuel = self.builder.ins().iadd_imm_s(fuel, -1);
        self.builder.def_var(self.loop_fuel_var, next_fuel);
    }

    /// Caps a bulk `SpawnBatch` count against remaining `loop_fuel`, logging if clamped.
    pub(crate) fn consume_batch_fuel(&mut self, requested64: Value) -> Value {
        let fuel32 = self.builder.use_var(self.loop_fuel_var);
        let fuel64 = self.builder.ins().uextend(clif_types::I64, fuel32);
        let exceeded = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, requested64, fuel64);
        let granted64 = self.emit_branch(
            exceeded,
            clif_types::I64,
            |ctx| {
                ctx.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "loop fuel exhausted");
                fuel64
            },
            |_| requested64,
        );
        let granted32 = self.builder.ins().ireduce(clif_types::I32, granted64);
        let rem_fuel = self.builder.ins().isub(fuel32, granted32);
        self.builder.def_var(self.loop_fuel_var, rem_fuel);
        granted64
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

    /// Loads the host opaque `host_ctx` pointer cached at `__kalpa_rt + 104`.
    pub(crate) fn load_host_ctx(&mut self) -> Value {
        let rt = self.rt_ptr();
        self.load(self.ptr_ty, rt, RT_HOST_CTX_OFFSET)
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

    /// Invokes Slot 6 (`cmd_flush_or_grow`) to grow a `CmdBuf` slab or flush a stack command scope.
    pub(crate) fn call_slot6_cmd_grow(
        &mut self,
        cmd_buf_ptr: Value,
        min_bytes: Value,
    ) -> Result<Value, KratuError> {
        let err_null = self.i32(i64::from(KalpaResult::ERR_NULL_PTR.0));
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(err_null);
        };
        Ok(
            self.call_slot_ret(AbiSlot::CmdFlushOrGrow, clif_types::I32, err_null, |_| {
                vec![sys_ctx, cmd_buf_ptr, min_bytes]
            }),
        )
    }

    /// Invokes Slot 12 (`log_or_fault`) if non-null, passing UTF-8 slices from `__kalpa_strs` or stack.
    pub(crate) fn call_slot12_log(
        &mut self,
        level: u32,
        target: &str,
        msg_ptr: Value,
        msg_len: Value,
    ) {
        let fn_ptr = self.load_slot(AbiSlot::LogOrFault);
        let non_null = self.is_non_null(fn_ptr);
        self.emit_if(non_null, |ctx| {
            let host_ctx = ctx.load_host_ctx();
            let (tptr, tlen) = ctx.intern_str_ptr_len(target);
            let lvl_v = ctx.i32(i64::from(level));
            let sig_ref = ctx.slot_sig_ref(AbiSlot::LogOrFault);
            ctx.builder.ins().call_indirect(
                sig_ref,
                fn_ptr,
                &[host_ctx, lvl_v, tptr, tlen, msg_ptr, msg_len],
            );
        });
    }

    /// Emits a zero-allocation Slot 12 log call for a compile-time string literal.
    pub(crate) fn emit_log_static(&mut self, level: u32, target: &str, msg: &str) {
        let (mptr, mlen) = self.intern_str_ptr_len(msg);
        self.call_slot12_log(level, target, mptr, mlen);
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
                Ok(load_val_from_mem(&mut self.builder, ptr, ty))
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
    fn mark_query_col_dirty(&mut self, q_idx: u32, col_idx: u32) {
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
            let cur = self.builder.use_var(dm_var);
            let bit = self.i64(1i64 << col_idx);
            let next = self.builder.ins().bor(cur, bit);
            self.builder.def_var(dm_var, next);
            let prev = match self.straight_line_dirty {
                Some((sq, m)) if sq == q_idx => m,
                _ => 0,
            };
            self.straight_line_dirty = Some((q_idx, prev | (1u64 << col_idx)));
        }
        if let Some(col) = cols.iter().find(|c| c.col_idx == col_idx)
            && let (Some(cticks), Some(row_idx), Some(this_run)) = (
                col.changed_ticks_base,
                col.row_idx,
                self.chunk_this_run_tick,
            )
        {
            let nn = self.is_non_null(cticks);
            self.emit_if(nn, |ctx| {
                let off = ctx.builder.ins().imul_imm_s(row_idx, 4);
                let tp = ctx.builder.ins().iadd(cticks, off);
                ctx.store(this_run, tp, 0);
            });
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
                    let v = self.eval_expr(expr)?;
                    self.bind_local_val(name, ty, v, *mutable);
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
            MirStmt::Assign { target, op, expr } => self.emit_assign(target, *op, expr)?,
            MirStmt::Spawn(sp) => self.emit_cmd_spawn(sp)?,
            MirStmt::SpawnBatch {
                var,
                start,
                end,
                inclusive,
                item,
            } => self.emit_cmd_spawn_batch(var, start, end, *inclusive, item)?,
            MirStmt::Insert { entity, comps } => self.emit_cmd_insert(entity, comps)?,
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
                self.emit_if(failed, |ctx| {
                    ctx.emit_log_static(LOG_LEVEL_ERROR, &target, msg);
                });
            }
            MirStmt::DebugGizmo { kind, args } => self.emit_cmd_debug_gizmo(*kind, args)?,
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.eval_expr(cond)?;
                let saved_dirty = self.straight_line_dirty;
                let (then_b, else_b, merge_b) = (
                    self.builder.create_block(),
                    self.builder.create_block(),
                    self.builder.create_block(),
                );
                self.builder.ins().brif(c, then_b, &[], else_b, &[]);
                let mut emit_arm = |blk, body| -> Result<bool, KratuError> {
                    self.builder.switch_to_block(blk);
                    self.builder.seal_block(blk);
                    self.straight_line_dirty = saved_dirty;
                    let term = self.emit_stmts(body)?;
                    if !term {
                        self.builder.ins().jump(merge_b, &[]);
                    }
                    Ok(term)
                };
                let t = emit_arm(then_b, then_body)?;
                let e = emit_arm(else_b, else_body)?;
                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                self.straight_line_dirty = saved_dirty;
                return Ok(t && e);
            }
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => {
                let sv = self.eval_expr(scrutinee)?;
                let saved_dirty = self.straight_line_dirty;
                let merge_b = self.builder.create_block();
                let mut all_term = !arms.is_empty();
                for (pat, body) in arms {
                    let (arm_b, next_arm) =
                        (self.builder.create_block(), self.builder.create_block());
                    let (matched, opt_bind) = self.test_pattern(sv, scrutinee_ty, pat)?;
                    self.builder.ins().brif(matched, arm_b, &[], next_arm, &[]);

                    self.builder.switch_to_block(arm_b);
                    self.builder.seal_block(arm_b);
                    self.straight_line_dirty = saved_dirty;
                    let saved = opt_bind
                        .as_ref()
                        .and_then(|(n, b)| self.locals.insert(n.clone(), b.clone()));
                    let term = self.emit_stmts(body)?;
                    if let Some((n, _)) = opt_bind {
                        self.restore_local(&n, saved);
                    }
                    if !term {
                        self.builder.ins().jump(merge_b, &[]);
                        all_term = false;
                    }
                    self.builder.switch_to_block(next_arm);
                    self.builder.seal_block(next_arm);
                }
                if !all_term {
                    self.builder.ins().jump(merge_b, &[]);
                }
                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                self.straight_line_dirty = saved_dirty;
                return Ok(all_term);
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => self.emit_for_range(var, start, end, *inclusive, body)?,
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

    fn emit_return(&mut self, expr: Option<&MirExpr>) -> Result<(), KratuError> {
        if self.is_chunk_cb {
            self.flush_chunk_count();
            let dm = self
                .dirty_mask_var
                .map(|v| self.builder.use_var(v))
                .unwrap_or_else(|| self.i64(0));
            self.builder.ins().return_(&[dm]);
        } else if let Some((out_ptr, ret_ty)) = self.helper_ret_out.clone() {
            if let Some(e) = expr {
                self.eval_into_mem(e, out_ptr, Some(&ret_ty))?;
            }
            self.builder.ins().return_(&[]);
        } else if let Some(e) = expr {
            let v = self.eval_expr(e)?;
            if e.ty() == MirType::Unit {
                self.builder.ins().return_(&[]);
            } else {
                self.builder.ins().return_(&[v]);
            }
        } else {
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
                    let rv = self.eval_expr(expr)?;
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
                    let rv = self.eval_expr(expr)?;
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

        let guaranteed_nn = self.lvalue_guaranteed_non_null(target);
        let (addr, qinfo) = self.eval_lvalue_addr(target)?;
        if guaranteed_nn {
            self.emit_assign_into_addr(addr, qinfo, op, &lhs_ty, &rhs_ty, expr)
        } else {
            let non_null = self.is_non_null(addr);
            self.emit_if_res(non_null, |ctx| {
                ctx.emit_assign_into_addr(addr, qinfo, op, &lhs_ty, &rhs_ty, expr)
            })
        }
    }

    fn lvalue_guaranteed_non_null(&self, target: &MirLValue) -> bool {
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

    fn emit_assign_into_addr(
        &mut self,
        addr: Value,
        qinfo: Option<(u32, u32, u32)>,
        op: AssignOp,
        lhs_ty: &MirType,
        rhs_ty: &MirType,
        expr: &MirExpr,
    ) -> Result<(), KratuError> {
        if op == AssignOp::Assign {
            self.eval_into_mem(expr, addr, Some(lhs_ty))?;
        } else if vec_lanes(lhs_ty).is_some() {
            let lv_simd = self.load_f32x4(addr, lhs_ty);
            let res_simd =
                self.apply_vec_binary_rhs_simd(assign_to_binop(op), lv_simd, rhs_ty, expr)?;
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
        body: &[MirStmt],
    ) -> Result<(), KratuError> {
        let var_ty = start.ty();
        let cty = clif_scalar_type(&var_ty).unwrap_or(clif_types::I32);
        let signed = var_ty.is_signed_int();

        let (s_val, e_val) = (self.eval_expr(start)?, self.eval_expr(end)?);
        let idx_var = self.builder.declare_var(cty);
        self.builder.def_var(idx_var, s_val);
        let saved = self.locals.insert(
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
        self.emit_fuel_tick(exit_b);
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
        self.restore_local(var_name, saved);
        Ok(())
    }

    pub(crate) fn test_pattern(
        &mut self,
        sv: Value,
        sty: &MirType,
        pat: &MirPattern,
    ) -> Result<(Value, Option<(String, LocalBinding)>), KratuError> {
        match pat {
            MirPattern::Wildcard => Ok((self.i8(1), None)),
            MirPattern::Int(imm) => {
                Ok((self.builder.ins().icmp_imm_s(IntCC::Equal, sv, *imm), None))
            }
            MirPattern::Bool(b) => {
                let nz = self.builder.ins().icmp_imm_u(IntCC::NotEqual, sv, 0);
                Ok((if *b { nz } else { self.bool_not(nz) }, None))
            }
            MirPattern::EnumVariant(d) => Ok((
                self.builder
                    .ins()
                    .icmp_imm_u(IntCC::Equal, sv, i64::from(*d)),
                None,
            )),
            MirPattern::None => {
                let MirType::Option(inner) = sty else {
                    return Ok((self.i8(0), None));
                };
                let is_some = self.option_is_some_val(inner, sv);
                Ok((self.bool_not(is_some), None))
            }
            MirPattern::Some { binding, inner } => {
                let MirType::Option(inner_ty) = sty else {
                    return Ok((self.i8(0), None));
                };
                let is_some = self.option_is_some_val(inner_ty, sv);
                let unwrapped = self.option_unwrap_val(inner_ty, sv);
                let (inner_ok, inner_bind) = self.test_pattern(unwrapped, inner_ty, inner)?;
                let both = self.builder.ins().band(is_some, inner_ok);
                let out_bind = binding
                    .as_ref()
                    .map(|bname| {
                        (
                            bname.clone(),
                            self.make_ref_binding(inner_ty, unwrapped, false),
                        )
                    })
                    .or(inner_bind);
                Ok((both, out_bind))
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
            if !self.emit_stmts(body)? {
                self.jump_merge_tail(merge_b, tail, ty)?;
            }
        }
        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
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
        let sv = self.eval_expr(scrutinee)?;
        let merge_b = self.builder.create_block();
        if *ty != MirType::Unit {
            self.builder
                .append_block_param(merge_b, clif_scalar_type(ty).unwrap_or(self.ptr_ty));
        }
        for (pat, body, tail) in arms {
            let (arm_b, next_arm) = (self.builder.create_block(), self.builder.create_block());
            let (matched, opt_bind) = self.test_pattern(sv, scrutinee_ty, pat)?;
            self.builder.ins().brif(matched, arm_b, &[], next_arm, &[]);

            self.builder.switch_to_block(arm_b);
            self.builder.seal_block(arm_b);
            let saved = opt_bind
                .as_ref()
                .and_then(|(n, b)| self.locals.insert(n.clone(), b.clone()));
            if !self.emit_stmts(body)? {
                self.jump_merge_tail(merge_b, tail.as_deref(), ty)?;
            }
            if let Some((n, _)) = opt_bind {
                self.restore_local(&n, saved);
            }
            self.builder.switch_to_block(next_arm);
            self.builder.seal_block(next_arm);
        }
        self.jump_merge_tail(merge_b, None, ty)?;
        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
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
        let cursor = self.builder.declare_var(self.ptr_ty);
        let z = self.ptr_const(0);
        self.builder.def_var(cursor, z);

        for (i, part) in fmt.split("{}").enumerate() {
            if !part.is_empty() {
                let (sp, sl) = self.intern_str_ptr_len(part);
                self.append_log_utf8_bytes(buf, cursor, sp, sl);
            }
            if let Some(arg) = args.get(i) {
                let val = self.eval_expr(arg)?;
                self.append_log_arg(buf, cursor, val, &arg.ty());
            }
        }
        let total_len = self.builder.use_var(cursor);
        let tgt = self.mir.name.clone();
        self.call_slot12_log(u32::from(level), &tgt, buf, total_len);
        Ok(())
    }

    /// Appends UTF-8 bytes into `buf[cursor..512]`, backing up past any split UTF-8
    /// continuation byte (`(byte & 0xC0) == 0x80`) when truncated.
    fn append_log_utf8_bytes(&mut self, buf: Value, cursor: Variable, src: Value, src_len: Value) {
        let cur = self.builder.use_var(cursor);
        let cap = self.ptr_const(JIT_STACK_LOG_CAP as i64);
        let avail = self.builder.ins().isub(cap, cur);
        let truncated = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, src_len, avail);
        let copy_len_v = self.builder.declare_var(self.ptr_ty);
        let raw_copy = self.builder.ins().umin(src_len, avail);
        self.builder.def_var(copy_len_v, raw_copy);

        let (adj_hdr, do_copy) = (self.builder.create_block(), self.builder.create_block());
        self.builder
            .ins()
            .brif(truncated, adj_hdr, &[], do_copy, &[]);

        self.builder.switch_to_block(adj_hdr);
        let cl = self.builder.use_var(copy_len_v);
        let gt0 = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, cl, 0);
        self.guard_or_jump(gt0, do_copy);
        let p = self.builder.ins().iadd(src, cl);
        let b = self.load(clif_types::I8, p, 0);
        let masked = self.builder.ins().band_imm_s(b, 0xC0);
        let is_cont = self.builder.ins().icmp_imm_u(IntCC::Equal, masked, 0x80);
        self.guard_or_jump(is_cont, do_copy);
        let cl_dec = self.builder.ins().iadd_imm_s(cl, -1);
        self.builder.def_var(copy_len_v, cl_dec);
        self.builder.ins().jump(adj_hdr, &[]);
        self.builder.seal_block(adj_hdr);

        self.builder.switch_to_block(do_copy);
        self.builder.seal_block(do_copy);
        let final_len = self.builder.use_var(copy_len_v);
        let zero = self.ptr_const(0);
        let flags = MemFlagsData::new();
        emit_counted_loop(&mut self.builder, self.ptr_ty, zero, final_len, |b, i| {
            let sp = b.ins().iadd(src, i);
            let cur_plus = b.ins().iadd(cur, i);
            let dp = b.ins().iadd(buf, cur_plus);
            let ch = b.ins().load(clif_types::I8, flags, sp, 0);
            b.ins().store(flags, ch, dp, 0);
        });
        let new_cur = self.builder.ins().iadd(cur, final_len);
        self.builder.def_var(cursor, new_cur);
    }

    fn append_log_ascii_byte(&mut self, buf: Value, cursor: Variable, byte_val: Value) {
        let cur = self.builder.use_var(cursor);
        let ok =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, cur, JIT_STACK_LOG_CAP as i64);
        self.emit_if(ok, |ctx| {
            let dp = ctx.builder.ins().iadd(buf, cur);
            ctx.store(byte_val, dp, 0);
            let next = ctx.builder.ins().iadd_imm_s(cur, 1);
            ctx.builder.def_var(cursor, next);
        });
    }

    fn append_log_char(&mut self, buf: Value, cursor: Variable, ch: u8) {
        let v = self.i8(i64::from(ch));
        self.append_log_ascii_byte(buf, cursor, v);
    }

    fn append_log_lit(&mut self, buf: Value, cursor: Variable, s: &str) {
        let (sp, sl) = self.intern_str_ptr_len(s);
        self.append_log_utf8_bytes(buf, cursor, sp, sl);
    }

    /// Formats a `u64` in base 10 via reciprocal multiplication ([`emit_div_rem_10`]).
    fn append_log_u64(&mut self, buf: Value, cursor: Variable, val: Value) {
        let tmp_ptr = self.alloc_stack_buf(24, 1);
        let len_v = self.builder.declare_var(self.ptr_ty);
        let cur_v = self.builder.declare_var(clif_types::I64);
        let z = self.ptr_const(0);
        self.builder.def_var(len_v, z);
        self.builder.def_var(cur_v, val);

        let (hdr, rev_hdr, done) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        self.builder.ins().jump(hdr, &[]);

        self.builder.switch_to_block(hdr);
        let v = self.builder.use_var(cur_v);
        let (q, rem) = emit_div_rem_10(&mut self.builder, v);
        let digit = self.builder.ins().iadd_imm_s(rem, i64::from(b'0'));
        let digit8 = self.builder.ins().ireduce(clif_types::I8, digit);
        let l = self.builder.use_var(len_v);
        let tp = self.builder.ins().iadd(tmp_ptr, l);
        self.store(digit8, tp, 0);
        let l1 = self.builder.ins().iadd_imm_s(l, 1);
        self.builder.def_var(len_v, l1);
        self.builder.def_var(cur_v, q);
        let nz = self.builder.ins().icmp_imm_u(IntCC::NotEqual, q, 0);
        self.builder.ins().brif(nz, hdr, &[], rev_hdr, &[]);
        self.builder.seal_block(hdr);

        self.builder.switch_to_block(rev_hdr);
        let rem_len = self.builder.use_var(len_v);
        let gt0 = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, rem_len, 0);
        self.guard_or_jump(gt0, done);
        let r1 = self.builder.ins().iadd_imm_s(rem_len, -1);
        self.builder.def_var(len_v, r1);
        let sp = self.builder.ins().iadd(tmp_ptr, r1);
        let ch = self.load(clif_types::I8, sp, 0);
        self.append_log_ascii_byte(buf, cursor, ch);
        self.builder.ins().jump(rev_hdr, &[]);
        self.builder.seal_block(rev_hdr);

        self.builder.switch_to_block(done);
        self.builder.seal_block(done);
    }

    /// Formats an `f64` with 3 decimal places (`NaN`, `[-]inf`, `[-]<large>` for `>= 1e15`),
    /// handling rounding carry (`1.9999 -> 2.000`) with zero hardware division.
    fn append_log_f64(&mut self, buf: Value, cursor: Variable, val: Value) {
        let done_b = self.builder.create_block();

        let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, val, val);
        let not_nan = self.builder.create_block();
        let nan_b = self.builder.create_block();
        self.builder.ins().brif(is_nan, nan_b, &[], not_nan, &[]);
        self.builder.switch_to_block(nan_b);
        self.builder.seal_block(nan_b);
        self.append_log_lit(buf, cursor, "NaN");
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(not_nan);
        self.builder.seal_block(not_nan);
        let zero = self.builder.ins().f64const(0.0);
        let is_neg = self.builder.ins().fcmp(FloatCC::LessThan, val, zero);
        let av = self.emit_branch(
            is_neg,
            clif_types::F64,
            |ctx| {
                ctx.append_log_char(buf, cursor, b'-');
                ctx.builder.ins().fneg(val)
            },
            |_| val,
        );

        let max_f = self.builder.ins().f64const(f64::MAX);
        let is_inf = self.builder.ins().fcmp(FloatCC::GreaterThan, av, max_f);
        let (inf_b, fin_chk) = (self.builder.create_block(), self.builder.create_block());
        self.builder.ins().brif(is_inf, inf_b, &[], fin_chk, &[]);
        self.builder.switch_to_block(inf_b);
        self.builder.seal_block(inf_b);
        self.append_log_lit(buf, cursor, "inf");
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(fin_chk);
        self.builder.seal_block(fin_chk);
        let lim = self.builder.ins().f64const(1e15);
        let too_big = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, av, lim);
        let (big_b, fin_b) = (self.builder.create_block(), self.builder.create_block());
        self.builder.ins().brif(too_big, big_b, &[], fin_b, &[]);
        self.builder.switch_to_block(big_b);
        self.builder.seal_block(big_b);
        self.append_log_lit(buf, cursor, "<large>");
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(fin_b);
        self.builder.seal_block(fin_b);
        let ip = self.builder.ins().fcvt_to_uint_sat(clif_types::I64, av);
        let ipf = self.builder.ins().fcvt_from_uint(clif_types::F64, ip);
        let frac = self.builder.ins().fsub(av, ipf);
        let k1000 = self.builder.ins().f64const(1000.0);
        let half = self.builder.ins().f64const(0.5);
        let scaled = self.builder.ins().fmul(frac, k1000);
        let rounded = self.builder.ins().fadd(scaled, half);
        let f_int_raw = self
            .builder
            .ins()
            .fcvt_to_uint_sat(clif_types::I64, rounded);
        // Carry handling (e.g. `1.9999` -> `f_int_raw == 1000` -> `2.000`).
        let carry =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, f_int_raw, 1000);
        let ip_plus_1 = self.builder.ins().iadd_imm_s(ip, 1);
        let ip_adj = self.builder.ins().select(carry, ip_plus_1, ip);
        let f_sub = self.builder.ins().iadd_imm_s(f_int_raw, -1000);
        let f_int = self.builder.ins().select(carry, f_sub, f_int_raw);

        self.append_log_u64(buf, cursor, ip_adj);
        self.append_log_char(buf, cursor, b'.');
        let (q1, d0) = emit_div_rem_10(&mut self.builder, f_int);
        let (q2, d1) = emit_div_rem_10(&mut self.builder, q1);
        let (_, d2) = emit_div_rem_10(&mut self.builder, q2);
        for d in [d2, d1, d0] {
            let dc = self.builder.ins().iadd_imm_s(d, i64::from(b'0'));
            let dc8 = self.builder.ins().ireduce(clif_types::I8, dc);
            self.append_log_ascii_byte(buf, cursor, dc8);
        }
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(done_b);
        self.builder.seal_block(done_b);
    }

    fn append_log_arg(&mut self, buf: Value, cursor: Variable, val: Value, ty: &MirType) {
        match ty {
            MirType::Bool => {
                let (tb, fb, mb) = (
                    self.builder.create_block(),
                    self.builder.create_block(),
                    self.builder.create_block(),
                );
                self.builder.ins().brif(val, tb, &[], fb, &[]);
                for (blk, text) in [(tb, "true"), (fb, "false")] {
                    self.builder.switch_to_block(blk);
                    self.builder.seal_block(blk);
                    self.append_log_lit(buf, cursor, text);
                    self.builder.ins().jump(mb, &[]);
                }
                self.builder.switch_to_block(mb);
                self.builder.seal_block(mb);
            }
            MirType::U8
            | MirType::U16
            | MirType::U32
            | MirType::U64
            | MirType::Usize
            | MirType::Enum { .. } => {
                let u = self.extend_to_i64(val, false);
                self.append_log_u64(buf, cursor, u);
            }
            MirType::I8 | MirType::I16 | MirType::I32 | MirType::I64 => {
                let s = self.extend_to_i64(val, true);
                let is_neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, s, 0);
                let mag = self.emit_branch(
                    is_neg,
                    clif_types::I64,
                    |ctx| {
                        ctx.append_log_char(buf, cursor, b'-');
                        ctx.builder.ins().ineg(s)
                    },
                    |_| s,
                );
                self.append_log_u64(buf, cursor, mag);
            }
            MirType::F32 => {
                let f64v = self.builder.ins().fpromote(clif_types::F64, val);
                self.append_log_f64(buf, cursor, f64v);
            }
            MirType::F64 => self.append_log_f64(buf, cursor, val),
            MirType::Entity => {
                self.append_log_lit(buf, cursor, "Entity(");
                self.append_log_u64(buf, cursor, val);
                self.append_log_char(buf, cursor, b')');
            }
            MirType::InlineStr(cap) => {
                let raw_len = self.load(clif_types::I32, val, 0);
                let cap_v = self.i32(i64::from(*cap));
                let clen = self.builder.ins().umin(raw_len, cap_v);
                let clen_ptr = self.builder.ins().uextend(self.ptr_ty, clen);
                let sp = self.ptr_add(val, 4);
                self.append_log_utf8_bytes(buf, cursor, sp, clen_ptr);
            }
            _ if vec_lanes(ty).is_some() => {
                let lanes = vec_lanes(ty).unwrap_or(0);
                self.append_log_char(buf, cursor, b'(');
                for i in 0..lanes {
                    if i > 0 {
                        self.append_log_lit(buf, cursor, ", ");
                    }
                    let fv = self.load_f32_lane(val, i);
                    let f64v = self.builder.ins().fpromote(clif_types::F64, fv);
                    self.append_log_f64(buf, cursor, f64v);
                }
                self.append_log_char(buf, cursor, b')');
            }
            _ => self.append_log_lit(buf, cursor, "<pod>"),
        }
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
        if let MirSink::Reduce { init, .. } = &chain.sink {
            let iv = self.eval_expr(init)?;
            self.builder.ins().jump(merge_b, &[iv.into()]);
        } else {
            self.jump_merge_tail(merge_b, None, &res_ty)?;
        }

        self.builder.switch_to_block(match_b);
        self.builder.seal_block(match_b);
        let one64 = self.i64(1);
        let (out_val, sink_term) = match &chain.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                (one64, self.emit_stmts(body)?)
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
        let cb_name = format!("__kalpa_cb_{}_{}", self.mir.name.replace("::", "_"), cb_id);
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
            _ => (force_result || chain.bind_result.is_some()).then_some(MirType::Usize),
        };
        let sink_offset = sink_ty.as_ref().map(|st| {
            let (sz, al) = st.layout();
            alloc_ud(sz.max(8), al.max(8))
        });

        let mut local_names: Vec<String> = self.locals.keys().cloned().collect();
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
                | LocalBinding::UserDataPtr { .. } => (MirType::Usize, false, false),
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
        let evt_target_offset = self.event_target.is_some().then(|| alloc_ud(8, 8));
        let evt_payload_offset = self
            .event_payload
            .as_ref()
            .map(|(_, ety)| (alloc_ud(8, 8), ety.clone()));

        let ud_alloc = ud_size.max(8);
        let ud_ptr = self.alloc_stack_buf(ud_alloc, 8);
        emit_mem_zero(&mut self.builder, self.ptr_ty, ud_ptr, ud_alloc);

        if let (Some(soff), MirSink::Reduce { init, .. }) = (sink_offset, &chain.sink) {
            let dst = self.ptr_add(ud_ptr, i64::from(soff));
            self.eval_into_mem(init, dst, Some(&init.ty()))?;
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
        let s2_sig = AbiSlot::ForEachChunk.signature(self.module);
        let s2_sig_ref = self.builder.import_signature(s2_sig);
        self.builder.ins().call_indirect(
            s2_sig_ref,
            slot2,
            &[sys_ctx, qidx_v, fl_v, cb_addr, ud_ptr],
        );

        if !chain.parallel {
            for cap in &captures {
                if cap.is_scalar
                    && cap.mutable
                    && let Some(LocalBinding::Scalar { var, ty, .. }) =
                        self.locals.get(&cap.name).cloned()
                {
                    let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                    let nv = self.load(cty, ud_ptr, cap.offset);
                    self.builder.def_var(var, nv);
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
            self.emit_log_static(LOG_LEVEL_TRACE, &target, &format!("probe:{label}"));
        }

        self.chunk_cb_queue.push(PendingChunkCb {
            cb_id,
            func_id: cb_func_id,
            chain: chain.clone(),
            captures,
            sink_offset,
            sink_ty,
            named_offset,
            evt_target_offset,
            evt_payload_offset,
            in_state_map: self.in_state_map.clone(),
        });
        Ok(ret_val)
    }
}

// --- Top-Level Function Emitters ---

/// Shared prologue/epilogue harness that builds, verifies, defines, and clears a Cranelift function.
#[allow(clippy::too_many_arguments)]
fn emit_jit_fn<F>(
    module: &mut JITModule,
    data: &mut ModuleData,
    mir: &MirModule,
    func_id: FuncId,
    label: &str,
    sig: ir::Signature,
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
        helper_funcs,
        host_syms,
        leaf_funcs,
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
            b,
            in_state_map,
            helper_funcs,
            leaf_funcs,
            host_syms,
            chunk_cb_queue,
            next_cb_id,
        );
        let entry = ectx.builder.create_block();
        ectx.builder.append_block_params_for_function_params(entry);
        ectx.builder.switch_to_block(entry);
        ectx.builder.seal_block(entry);
        ectx.init_fuel();
        let params = ectx.builder.block_params(entry).to_vec();
        build_body(&mut ectx, params)?;
        ectx.builder.finalize(target_cfg);
    }
    verify_and_define(module, func_id, label, cranelift_ctx, clif_out)
}

/// Emits `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx) -> KalpaResult`.
///
/// Validates `api` header (`struct_size == 112`, `ABI_VERSION`), populates `__kalpa_rt`,
/// runs pre-registration patches -> type/state `register_module` -> Slot 1 handle resolution ->
/// post-registration descriptor patches -> system/observer `register_module`.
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
        let strs_gv = module.declare_data_in_func(data.strs_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);
        let strs_ptr = b.ins().symbol_value(ptr_ty, strs_gv);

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

        let check_ok = |b: &mut FunctionBuilder<'_>, res: Value| {
            let ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
            let nxt = b.create_block();
            b.ins().brif(ok, nxt, &[], fail_ret, &[res.into()]);
            b.switch_to_block(nxt);
            b.seal_block(nxt);
        };
        let resolve_one = |b: &mut FunctionBuilder<'_>, h_idx: u32| {
            let (ref hkey, (soff, slen)) = data.handles[h_idx as usize];
            let k_v = b.ins().iconst(clif_types::I32, i64::from(hkey.kind));
            let s_p = b.ins().iadd_imm_s(strs_ptr, i64::from(soff));
            let s_l = b.ins().iconst(ptr_ty, i64::from(slen));
            let h_v = b.ins().iconst(clif_types::I64, hkey.expected_hash as i64);
            let out_p = b
                .ins()
                .iadd_imm_s(rt_ptr, i64::from(RT_HANDLES_OFFSET) + i64::from(h_idx) * 4);
            let call = b
                .ins()
                .call_indirect(s1_ref, slot1, &[host_ctx, k_v, s_p, s_l, h_v, out_p]);
            let res = b.inst_results(call)[0];
            check_ok(b, res);
        };
        let apply_patch = |b: &mut FunctionBuilder<'_>, module: &mut JITModule, p: &HandlePatch| {
            if let Some(tid) = data.patch_target_data(p.target) {
                let tgv = module.declare_data_in_func(tid, b.func);
                let tp = b.ins().symbol_value(ptr_ty, tgv);
                let hv = b.ins().load(
                    clif_types::I32,
                    flags,
                    rt_ptr,
                    RT_HANDLES_OFFSET + (p.handle_idx as i32) * 4,
                );
                b.ins().store(flags, hv, tp, p.byte_offset as i32);
            }
        };

        for p in &data.pre_type_reg_patches {
            resolve_one(&mut b, p.handle_idx);
            apply_patch(&mut b, module, p);
        }
        if let Some(md_types) = data.types_desc_data {
            let md1_gv = module.declare_data_in_func(md_types, b.func);
            let md1_p = b.ins().symbol_value(ptr_ty, md1_gv);
            let call = b.ins().call_indirect(s0_ref, slot0, &[load_ctx, md1_p]);
            let res = b.inst_results(call)[0];
            check_ok(&mut b, res);
        }
        for h_idx in 0..data.handles.len() as u32 {
            resolve_one(&mut b, h_idx);
        }
        for p in &data.post_type_reg_patches {
            apply_patch(&mut b, module, p);
        }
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
    verify_and_define(module, init_func_id, "kalpa_module_init", ctx, clif_out)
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
        &empty_states,
        env,
        clif_out,
        |ectx, params| {
            ectx.sys_ctx = Some(params[0]);
            for (i, (pname, pty)) in hfn.params.iter().enumerate() {
                let b = ectx.make_ref_binding(pty, params[1 + i], false);
                ectx.locals.insert(pname.clone(), b);
            }
            if agg_ret {
                ectx.helper_ret_out = Some((params[1 + hfn.params.len()], hfn.ret.clone()));
            }
            if !ectx.emit_stmts(&hfn.body)? {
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
    emit_jit_fn(
        module,
        data,
        mir,
        func_id,
        &sys.name,
        sig,
        in_state_map,
        env,
        clif_out,
        |ectx, params| {
            ectx.sys_ctx = Some(params[0]);
            if !ectx.emit_stmts(&sys.body)? {
                ectx.builder.ins().return_(&[]);
            }
            Ok(())
        },
    )
}

/// Emits a Bevy observer entry point (`ObserverEntryFn`). Event payloads (`params[2]`) are
/// null-checked via `safe_load_or_zero` before loading so lifecycle / empty observers are safe.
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
    emit_jit_fn(
        module,
        data,
        mir,
        func_id,
        &obs.name,
        sig,
        in_state_map,
        env,
        clif_out,
        |ectx, params| {
            ectx.sys_ctx = Some(params[0]);
            ectx.event_target = Some(params[1]);
            ectx.event_payload = Some((params[2], obs.event_ty.clone()));
            if let Some(tb) = &obs.target_binding {
                ectx.bind_local_val(tb, &MirType::Entity, params[1], false);
            }
            if let Some(eb) = &obs.event_binding
                && obs.event_ty != MirType::Unit
            {
                let safe_ev = ectx.safe_load_or_zero(params[2], &obs.event_ty)?;
                let b = ectx.make_ref_binding(&obs.event_ty, safe_ev, false);
                ectx.locals.insert(eb.clone(), b);
            }
            if !ectx.emit_stmts(&obs.body)? {
                ectx.builder.ins().return_(&[]);
            }
            Ok(())
        },
    )
}

/// Hoisted per-column metadata loaded once per chunk outside the inner row loop.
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
        &pcb.in_state_map,
        env,
        clif_out,
        |ectx, params| {
            ectx.is_chunk_cb = true;
            let ptr_ty = ectx.ptr_ty;
            let (chunk_ptr, ud_ptr) = (params[0], params[1]);

            let dm_var = ectx.builder.declare_var(clif_types::I64);
            let z64 = ectx.i64(0);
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
                && !matches!(pcb.chain.sink, MirSink::Reduce { .. } | MirSink::Any { .. })
            {
                let cnt_var = ectx.builder.declare_var(clif_types::I64);
                ectx.builder.def_var(cnt_var, z64);
                ectx.chunk_count_flush = Some((cnt_var, ud_ptr, soff, pcb.chain.parallel));
            }

            for cap in &pcb.captures {
                let b = if cap.is_scalar {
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

            let early_ret = ectx.builder.create_block();
            let len_ok = ectx
                .builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThan, chunk_len, 0);
            ectx.guard_or_jump(len_ok, early_ret);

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
                    ectx.guard_or_jump(nn, early_ret);
                }
                col_metas.push(ColMeta {
                    col_idx: cidx,
                    access: t.access,
                    sparse: t.sparse,
                    comp_name: t.comp_name.clone(),
                    ptr: col_ptr,
                    added_ticks,
                    changed_ticks,
                    stride,
                });
            }

            // Inner row loop over `0..chunk_len`.
            let ent_nn = entities_ptr.map(|ep| ectx.is_non_null(ep));
            let row_var = ectx.builder.declare_var(ptr_ty);
            ectx.builder.def_var(row_var, z64);
            let (row_hdr, row_body, row_step) = (
                ectx.builder.create_block(),
                ectx.builder.create_block(),
                ectx.builder.create_block(),
            );
            ectx.builder.ins().jump(row_hdr, &[]);

            ectx.builder.switch_to_block(row_hdr);
            let row = ectx.builder.use_var(row_var);
            let rcond = ectx
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, row, chunk_len);
            ectx.builder
                .ins()
                .brif(rcond, row_body, &[], early_ret, &[]);

            ectx.builder.switch_to_block(row_body);
            ectx.builder.seal_block(row_body);
            ectx.straight_line_dirty = None;

            let row_entity = match (entities_ptr, ent_nn) {
                (Some(ep_base), Some(enn)) => ectx.emit_branch(
                    enn,
                    clif_types::I64,
                    |ctx| {
                        let eoff = ctx.builder.ins().imul_imm_s(row, 8);
                        let ep = ctx.builder.ins().iadd(ep_base, eoff);
                        ctx.load(clif_types::I64, ep, 0)
                    },
                    |_| z64,
                ),
                _ => z64,
            };

            let mut runtime_cols = Vec::with_capacity(col_metas.len());
            let mut entity_name_ptr = None;
            for cm in &col_metas {
                let is_opt = matches!(
                    cm.access,
                    MirQueryAccess::OptRead | MirQueryAccess::OptWrite
                );
                let (rptr, is_some) = if cm.sparse {
                    let cp_nn = ectx.is_non_null(cm.ptr);
                    let rp = ectx.emit_branch(
                        cp_nn,
                        ptr_ty,
                        |ctx| {
                            let off8 = ctx.builder.ins().imul_imm_s(row, 8);
                            let gp = ctx.builder.ins().iadd(cm.ptr, off8);
                            ctx.load(ptr_ty, gp, 0)
                        },
                        |_| z64,
                    );
                    (rp, ectx.is_non_null(rp))
                } else {
                    let off = ectx.builder.ins().imul(row, cm.stride);
                    let shifted = ectx.builder.ins().iadd(cm.ptr, off);
                    if is_opt {
                        let cp_nn = ectx.is_non_null(cm.ptr);
                        (ectx.builder.ins().select(cp_nn, shifted, z64), cp_nn)
                    } else {
                        // Non-optional dense column pointers are already guarded non-null above.
                        (shifted, ectx.i8(1))
                    }
                };

                let ticks_ptr = match cm.access {
                    MirQueryAccess::Changed => Some(cm.changed_ticks),
                    MirQueryAccess::Added => Some(cm.added_ticks),
                    _ => None,
                };
                if let Some(tp_base) = ticks_ptr {
                    let t_nn = ectx.is_non_null(tp_base);
                    let (chk_b, pass_b) =
                        (ectx.builder.create_block(), ectx.builder.create_block());
                    ectx.builder.ins().brif(t_nn, chk_b, &[], pass_b, &[]);
                    ectx.builder.switch_to_block(chk_b);
                    ectx.builder.seal_block(chk_b);
                    let toff = ectx.builder.ins().imul_imm_s(row, 4);
                    let tp = ectx.builder.ins().iadd(tp_base, toff);
                    let tick = ectx.load(clif_types::I32, tp, 0);
                    let newer = emit_is_newer_than(&mut ectx.builder, tick, last_run, this_run);
                    ectx.builder.ins().brif(newer, pass_b, &[], row_step, &[]);
                    ectx.builder.switch_to_block(pass_b);
                    ectx.builder.seal_block(pass_b);
                }

                if cm.comp_name == "EntityName" {
                    entity_name_ptr = Some(rptr);
                }
                runtime_cols.push(ChunkColRuntime {
                    col_idx: cm.col_idx,
                    row_ptr: Some(rptr),
                    opt_is_some: Some(is_some),
                    changed_ticks_base: Some(cm.changed_ticks),
                    row_idx: Some(row),
                    non_null: !is_opt && !cm.sparse,
                });
            }

            ectx.queries.insert(
                pcb.chain.query_idx,
                ActiveQuery::Chunk {
                    entity: row_entity,
                    cols: runtime_cols,
                },
            );

            if let (Some((noff, ncap)), Some(en_ptr)) = (pcb.named_offset, entity_name_ptr) {
                let has_name = ectx.is_non_null(en_ptr);
                ectx.guard_or_jump(has_name, row_step);
                let tgt_ptr = ectx.ptr_add(ud_ptr, i64::from(noff));
                let eq = ectx.emit_inline_str_eq(en_ptr, 64, tgt_ptr, ncap);
                ectx.guard_or_jump(eq, row_step);
            }
            if let Some(filt) = &pcb.chain.filter {
                let ok = ectx.eval_expr(filt)?;
                ectx.guard_or_jump(ok, row_step);
            }

            let mut inc_count = false;
            let sink_term = match &pcb.chain.sink {
                MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                    let term = ectx.emit_stmts(body)?;
                    inc_count = !term;
                    term
                }
                MirSink::SpawnBatch { item, .. } => {
                    ectx.emit_spawn_in_chunk(item)?;
                    inc_count = true;
                    false
                }
                MirSink::Despawn => {
                    ectx.emit_cmd_despawn_val(row_entity)?;
                    inc_count = true;
                    false
                }
                MirSink::Trigger {
                    event,
                    payload,
                    target,
                } => {
                    let tv = target.as_ref().map(|te| ectx.eval_expr(te)).transpose()?;
                    ectx.emit_cmd_trigger_val(tv, event, payload)?;
                    inc_count = true;
                    false
                }
                MirSink::SendMsg { message, payload } => {
                    ectx.emit_cmd_send_msg(message, payload)?;
                    inc_count = true;
                    false
                }
                MirSink::Count => {
                    inc_count = true;
                    false
                }
                MirSink::Reduce { acc_name, expr, .. } => {
                    if pcb.chain.parallel {
                        return Err(KratuError::Codegen(
                            "parallel Reduce sink cannot run safely across worker threads".into(),
                        ));
                    }
                    if let (Some(soff), Some(sty)) = (pcb.sink_offset, &pcb.sink_ty) {
                        let acc_ptr = ectx.ptr_add(ud_ptr, i64::from(soff));
                        let b = if clif_scalar_type(sty).is_some() {
                            LocalBinding::UserDataScalar {
                                ud_ptr,
                                offset: soff,
                                ty: sty.clone(),
                                mutable: false,
                            }
                        } else {
                            LocalBinding::Ptr {
                                addr: acc_ptr,
                                ty: sty.clone(),
                            }
                        };
                        let prev = ectx.locals.insert(acc_name.clone(), b);
                        let nv = ectx.eval_expr_for_type(expr, sty)?;
                        store_val_to_mem(&mut ectx.builder, ptr_ty, acc_ptr, sty, nv);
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
                    let dm = ectx.builder.use_var(dm_var);
                    let stop = ectx.i64(CHUNK_STOP as i64);
                    let ret_mask = ectx.builder.ins().bor(dm, stop);
                    ectx.builder.ins().return_(&[ret_mask]);
                    true
                }
            };

            if inc_count && let Some((cnt_var, _, _, _)) = ectx.chunk_count_flush {
                let cur = ectx.builder.use_var(cnt_var);
                let next = ectx.builder.ins().iadd_imm_s(cur, 1);
                ectx.builder.def_var(cnt_var, next);
            }
            if !sink_term {
                ectx.builder.ins().jump(row_step, &[]);
            }

            ectx.builder.switch_to_block(row_step);
            ectx.builder.seal_block(row_step);
            let cur_r = ectx.builder.use_var(row_var);
            let next_r = ectx.builder.ins().iadd_imm_s(cur_r, 1);
            ectx.builder.def_var(row_var, next_r);
            ectx.builder.ins().jump(row_hdr, &[]);
            ectx.builder.seal_block(row_hdr);

            ectx.builder.switch_to_block(early_ret);
            ectx.builder.seal_block(early_ret);
            ectx.flush_chunk_count();
            let final_dm = ectx.builder.use_var(dm_var);
            ectx.builder.ins().return_(&[final_dm]);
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

/// Runs Cranelift's IR verifier, optionally appends formatted CLIF text, compiles the
/// function into `module`, and immediately clears `ctx` to keep peak compile memory tiny.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn verify_and_define(
    module: &mut JITModule,
    func_id: FuncId,
    label: &str,
    ctx: &mut cranelift_codegen::Context,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    if let Err(errs) = cranelift_codegen::verifier::verify_function(&ctx.func, module.isa()) {
        return Err(KratuError::Codegen(format!(
            "CLIF verification failed: {errs}"
        )));
    }
    if let Some(out) = clif_out {
        out.push_str(&format!("; fn {label}\n{}\n", ctx.func.display()));
    }
    module.define_function(func_id, ctx)?;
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
