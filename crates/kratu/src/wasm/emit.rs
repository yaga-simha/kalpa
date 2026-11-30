//! MIR -> WebAssembly 2.0 bytecode emitter (`#![forbid(unsafe_code)]`, zero traps).
//!
//! Translates every Kratu MIR helper function, system, observer, chunk callback, expression,
//! command-buffer mutation, and stack-formatted log call into pure WebAssembly 2.0 bytecode using
//! shared `env.memory`, `env.__indirect_function_table`, `env.__memory_base`, `env.__table_base`,
//! and `env.__stack_pointer`.

use std::collections::HashMap;

use kalpa_abi::{
    CmdOpcode, ENTITY_REF_EXISTING, ENTITY_REF_ROOT, ENTITY_REF_TEMP, GIZMO_KIND_SPHERE,
    LOG_LEVEL_ERROR, LOG_LEVEL_FAULT, OBS_CTX_STOP_PROPAGATE, RESOLVE_KIND_COMP,
    RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_STATE,
};

use crate::backend_types::{
    HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, JIT_LOOP_FUEL, JIT_STACK_LOG_CAP,
    KratuError,
};
use crate::mir::{
    AssignOp, BinOp, GlobalTransformMethodKind, InlineStrMethodKind, InputMethodKind,
    IntrinsicKind, MirConst, MirExpr, MirLValue, MirModule, MirObserverKind, MirPattern,
    MirQueryAccess, MirQueryChain, MirQueryTerm, MirSink, MirSpawn, MirSpawnComp, MirStmt, MirType,
    OptionLayout, OptionMethodKind, UnaryOp, align_up,
};

use super::data::{
    RT_HANDLES_OFFSET, RT_HOST_CTX_OFFSET, RT_MOD_CTX_OFFSET, WASM_HOST_API_SIZE, WasmModuleData,
};
use super::encode::{FuncBody, ValType, WasmModuleBuilder};

/// Imported globals / functions indices.
pub(crate) const GLOBAL_MEMORY_BASE: u32 = 0;
pub(crate) const GLOBAL_TABLE_BASE: u32 = 1;
pub(crate) const GLOBAL_STACK_POINTER: u32 = 2;

pub(crate) const FN_HOST_SINF: u32 = 0;
pub(crate) const FN_HOST_COSF: u32 = 1;
pub(crate) const FN_HOST_QUAT_FROM_EULER: u32 = 2;
pub(crate) const NUM_IMPORT_FUNCS: u32 = 3;

/// Pre-interned WASM type indices shared across reloc, init, host ABI calls, and runnables.
pub(crate) struct CommonTypes {
    pub(crate) ty_void: u32,
    pub(crate) ty_init: u32,
    pub(crate) ty_sys: u32,
    pub(crate) ty_obs: u32,
    pub(crate) ty_cb: u32,
    pub(crate) ty_slot0: u32,
    pub(crate) ty_slot1: u32,
    pub(crate) ty_slot2: u32,
    pub(crate) ty_slot4: u32,
    pub(crate) ty_slot5: u32,
    pub(crate) ty_slot6: u32,
    pub(crate) ty_slot12: u32,
    pub(crate) ty_sin_cos: u32,
    pub(crate) ty_quat_euler: u32,
}

impl CommonTypes {
    pub(crate) fn new(b: &mut WasmModuleBuilder) -> Self {
        Self {
            ty_void: b.intern_type(&[], &[]),
            ty_init: b.intern_type(
                &[ValType::I32, ValType::I32, ValType::I32, ValType::I32],
                &[ValType::I32],
            ),
            ty_sys: b.intern_type(&[ValType::I32], &[]),
            ty_obs: b.intern_type(
                &[ValType::I32, ValType::I64, ValType::I32, ValType::I32],
                &[],
            ),
            ty_cb: b.intern_type(&[ValType::I32, ValType::I32], &[ValType::I64]),
            ty_slot0: b.intern_type(&[ValType::I32, ValType::I32], &[ValType::I32]),
            ty_slot1: b.intern_type(
                &[
                    ValType::I32,
                    ValType::I32,
                    ValType::I32,
                    ValType::I64,
                    ValType::I32,
                ],
                &[ValType::I32],
            ),
            ty_slot2: b.intern_type(
                &[
                    ValType::I32,
                    ValType::I32,
                    ValType::I32,
                    ValType::I32,
                    ValType::I32,
                ],
                &[ValType::I32],
            ),
            ty_slot4: b.intern_type(&[ValType::I32, ValType::I32, ValType::I32], &[ValType::I32]),
            ty_slot5: b.intern_type(
                &[
                    ValType::I32,
                    ValType::I32,
                    ValType::I64,
                    ValType::I32,
                    ValType::I32,
                ],
                &[ValType::I32],
            ),
            ty_slot6: b.intern_type(&[ValType::I32, ValType::I32, ValType::I32], &[ValType::I32]),
            ty_slot12: b.intern_type(
                &[ValType::I32, ValType::I32, ValType::I32, ValType::I32],
                &[],
            ),
            ty_sin_cos: b.intern_type(&[ValType::F32], &[ValType::F32]),
            ty_quat_euler: b.intern_type(
                &[ValType::F32, ValType::F32, ValType::F32, ValType::I32],
                &[],
            ),
        }
    }
}

/// Maps a scalar [`MirType`] to its WASM stack value type (`None` for aggregates stored via `i32` ptr).
pub(crate) fn wasm_scalar_type(ty: &MirType) -> Option<ValType> {
    match ty {
        MirType::Bool
        | MirType::U8
        | MirType::I8
        | MirType::U16
        | MirType::I16
        | MirType::U32
        | MirType::I32
        | MirType::Enum { .. } => Some(ValType::I32),
        MirType::U64
        | MirType::I64
        | MirType::Usize
        | MirType::Entity
        | MirType::OpaqueResource(_) => Some(ValType::I64),
        MirType::F32 => Some(ValType::F32),
        MirType::F64 => Some(ValType::F64),
        MirType::Option(inner) => match MirType::option_niche_layout(inner) {
            OptionLayout::EntityNiche => Some(ValType::I64),
            OptionLayout::BoolNiche | OptionLayout::EnumNiche => Some(ValType::I32),
            OptionLayout::PodTag { .. } | OptionLayout::TaggedEnumNiche { .. } => None,
        },
        MirType::Unit
        | MirType::Vec2
        | MirType::Vec3
        | MirType::Vec4
        | MirType::Quat
        | MirType::Mat4
        | MirType::InlineStr(_)
        | MirType::Array(..)
        | MirType::Tuple(..)
        | MirType::Struct { .. }
        | MirType::TaggedEnum { .. } => None,
    }
}

pub(crate) fn wasm_val_type(ty: &MirType) -> ValType {
    wasm_scalar_type(ty).unwrap_or(ValType::I32)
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

type MatchArmExpr = (MirPattern, Vec<MirStmt>, Option<Box<MirExpr>>);

#[derive(Clone, Debug)]
pub(crate) enum LocalBinding {
    Scalar {
        local_idx: u32,
        ty: MirType,
    },
    /// Captured outer scalar read/written directly through `[ud_local + offset]`.
    UserDataScalar {
        ud_local: u32,
        offset: u32,
        ty: MirType,
    },
    /// Aggregate stored at `[sp_local + stack_off]` (address passed around as `i32`).
    StackBuf {
        stack_off: u32,
    },
    /// Pointer-backed value stored in an `i32` local.
    PtrLocal {
        local_idx: u32,
    },
}

#[derive(Clone, Copy)]
enum ActiveQuery {
    Chunk {
        chunk_local: u32,
        row_local: u32,
        dirty_local: u32,
    },
    Entity {
        query_idx: u32,
        target_local: u32,
    },
}

#[derive(Clone, Copy)]
struct LoopFrame {
    block_depth_at_entry: u32,
}

#[derive(Clone, Copy)]
struct StackFrameInfo {
    sp_local: u32,
    orig_sp_local: u32,
    has_stack: bool,
    scratch_off: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum FuelMode {
    /// Entry function (`sys`, `obs`, or `@par` `chunk_cb`): owns a 4-byte stack slot
    /// at `[sp + slot_off]`. If `par_ud` is `Some((ud_arg, ud_off))`, initializes from
    /// that snapshot capped to `JIT_LOOP_FUEL`; otherwise initializes to `JIT_LOOP_FUEL`.
    OwnedStack {
        slot_off: u32,
        par_ud: Option<(u32, u32)>,
    },
    /// Helper function: receives `fuel_ptr: *mut u32` in `param_idx`.
    PtrParam { param_idx: u32 },
    /// Sequential `chunk_cb`: reads `fuel_ptr: *mut u32` from `[ud_arg + ud_off]`.
    SeqUserData { ud_arg: u32, ud_off: u32 },
}

/// Flat scope-stacked local binding table avoiding `HashMap` cloning at every control-flow block.
#[derive(Default)]
pub(crate) struct WasmLocals {
    entries: Vec<(String, LocalBinding)>,
}

impl WasmLocals {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
        }
    }

    pub(crate) fn mark(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn restore(&mut self, mark: usize) {
        self.entries.truncate(mark);
    }

    pub(crate) fn insert(&mut self, name: String, binding: LocalBinding) {
        self.entries.push((name, binding));
    }

    pub(crate) fn get(&self, name: &str) -> Option<&LocalBinding> {
        self.entries
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }

    pub(crate) fn unique_names(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.entries.len());
        for (k, _) in &self.entries {
            if !out.contains(k) {
                out.push(k.clone());
            }
        }
        out
    }
}

pub(crate) struct FuncEmit<'a> {
    pub(crate) builder: &'a mut WasmModuleBuilder,
    pub(crate) data: &'a mut WasmModuleData,
    pub(crate) mir: &'a MirModule,
    pub(crate) types: &'a CommonTypes,
    pub(crate) helper_func_indices: &'a [u32],
    pub(crate) fb: FuncBody,
    unit_idx: i32,
    unit_ctx_local: Option<u32>,
    in_state_map: HashMap<String, u32>,
    pub(crate) locals: WasmLocals,
    queries: HashMap<u32, ActiveQuery>,
    event_payload: Option<(u32, MirType)>,
    event_target_local: Option<u32>,
    cmd_buf_local: Option<u32>,
    ret_ty: Option<MirType>,
    pub(crate) helper_ret_out: Option<(u32, MirType)>,
    chunk_dirty_local: Option<u32>,
    chunk_row_exit_depth: Option<u32>,
    fuel_mode: FuelMode,
    fuel_limit: u32,
    fuel_local: u32,
    fuel_ptr_local: u32,
    stack: StackFrameInfo,
    next_stack_off: u32,
    ctrl_depth: u32,
    loop_stack: Vec<LoopFrame>,
}

impl<'a> FuncEmit<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        builder: &'a mut WasmModuleBuilder,
        data: &'a mut WasmModuleData,
        mir: &'a MirModule,
        types: &'a CommonTypes,
        helper_func_indices: &'a [u32],
        param_count: u32,
        unit_idx: i32,
        unit_ctx_local: Option<u32>,
        in_state_map: HashMap<String, u32>,
        ret_ty: Option<MirType>,
        fuel_mode: FuelMode,
    ) -> Self {
        let mut fb = FuncBody::new(param_count);
        let fuel_local = fb.local(ValType::I32);
        let fuel_ptr_local = fb.local(ValType::I32);
        let orig_sp_local = fb.local(ValType::I32);
        let sp_local = fb.local(ValType::I32);
        Self {
            builder,
            data,
            mir,
            types,
            helper_func_indices,
            fb,
            unit_idx,
            unit_ctx_local,
            in_state_map,
            locals: WasmLocals::new(),
            queries: HashMap::new(),
            event_payload: None,
            event_target_local: None,
            cmd_buf_local: None,
            ret_ty,
            helper_ret_out: None,
            chunk_dirty_local: None,
            chunk_row_exit_depth: None,
            fuel_mode,
            fuel_limit: JIT_LOOP_FUEL,
            fuel_local,
            fuel_ptr_local,
            stack: StackFrameInfo {
                sp_local,
                orig_sp_local,
                has_stack: true,
                scratch_off: 0,
            },
            next_stack_off: 128,
            ctrl_depth: 0,
            loop_stack: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_owned_fuel(
        builder: &'a mut WasmModuleBuilder,
        data: &'a mut WasmModuleData,
        mir: &'a MirModule,
        types: &'a CommonTypes,
        helper_func_indices: &'a [u32],
        param_count: u32,
        unit_idx: i32,
        unit_ctx_local: Option<u32>,
        in_state_map: HashMap<String, u32>,
        ret_ty: Option<MirType>,
        par_ud: Option<(u32, u32)>,
        fuel_limit: u32,
    ) -> Self {
        let mut fe = Self::new(
            builder,
            data,
            mir,
            types,
            helper_func_indices,
            param_count,
            unit_idx,
            unit_ctx_local,
            in_state_map,
            ret_ty,
            FuelMode::OwnedStack {
                slot_off: 0,
                par_ud,
            },
        );
        let slot_off = fe.alloc_stack(4, 4);
        fe.fuel_mode = FuelMode::OwnedStack { slot_off, par_ud };
        fe.fuel_limit = fuel_limit;
        fe
    }

    pub(crate) fn alloc_stack(&mut self, size: u32, align: u32) -> u32 {
        let al = align.max(4);
        self.next_stack_off = align_up(self.next_stack_off, al);
        let off = self.next_stack_off;
        self.next_stack_off += size.max(4);
        off
    }

    pub(crate) fn finalize_body(mut self) -> Vec<u8> {
        let frame_size = align_up(self.next_stack_off, 16);
        let raw_par_local = matches!(
            self.fuel_mode,
            FuelMode::OwnedStack {
                par_ud: Some(_),
                ..
            }
        )
        .then(|| self.fb.local(ValType::I32));
        let mut pre = FuncBody::new(0);
        pre.global_get(GLOBAL_STACK_POINTER);
        pre.local_set(self.stack.orig_sp_local);
        pre.local_get(self.stack.orig_sp_local);
        pre.i32_const(frame_size as i32);
        pre.op(0x6B);
        pre.local_tee(self.stack.sp_local);
        pre.global_set(GLOBAL_STACK_POINTER);

        match self.fuel_mode {
            FuelMode::OwnedStack { slot_off, par_ud } => {
                pre.local_get(self.stack.sp_local);
                pre.i32_const(slot_off as i32);
                pre.op(0x6A);
                pre.local_set(self.fuel_ptr_local);
                if let (Some((ud_arg, ud_off)), Some(raw_f)) = (par_ud, raw_par_local) {
                    pre.local_get(ud_arg);
                    pre.i32_load(ud_off);
                    pre.local_tee(raw_f);
                    pre.i32_const(self.fuel_limit as i32);
                    pre.op(0x4B); // i32.gt_u
                    pre.if_val(ValType::I32);
                    pre.i32_const(self.fuel_limit as i32);
                    pre.else_();
                    pre.local_get(raw_f);
                    pre.end();
                    pre.local_set(self.fuel_local);
                } else {
                    pre.i32_const(self.fuel_limit as i32);
                    pre.local_set(self.fuel_local);
                }
                pre.local_get(self.fuel_ptr_local);
                pre.local_get(self.fuel_local);
                pre.i32_store(0);
            }
            FuelMode::PtrParam { param_idx } => {
                pre.local_get(param_idx);
                pre.local_tee(self.fuel_ptr_local);
                pre.i32_load(0);
                pre.local_set(self.fuel_local);
            }
            FuelMode::SeqUserData { ud_arg, ud_off } => {
                pre.local_get(ud_arg);
                pre.i32_load(ud_off);
                pre.local_tee(self.fuel_ptr_local);
                pre.i32_load(0);
                pre.local_set(self.fuel_local);
            }
        }

        let mut combined = pre.code;
        combined.append(&mut self.fb.code);
        self.fb.code = combined;
        self.emit_sync_fuel_out();
        self.emit_epilogue_restore();
        self.fb.finish()
    }

    fn emit_sync_fuel_out(&mut self) {
        if matches!(
            self.fuel_mode,
            FuelMode::PtrParam { .. } | FuelMode::SeqUserData { .. }
        ) {
            self.emit_sync_fuel_to_slot();
        }
    }

    fn emit_sync_fuel_to_slot(&mut self) {
        self.fb.local_get(self.fuel_ptr_local);
        self.fb.local_get(self.fuel_local);
        self.fb.i32_store(0);
    }

    fn emit_reload_fuel_from_slot(&mut self) {
        self.fb.local_get(self.fuel_ptr_local);
        self.fb.i32_load(0);
        self.fb.local_set(self.fuel_local);
    }

    fn emit_epilogue_restore(&mut self) {
        if self.stack.has_stack {
            self.fb.local_get(self.stack.orig_sp_local);
            self.fb.global_set(GLOBAL_STACK_POINTER);
        }
    }

    fn emit_return_now(&mut self) {
        self.emit_sync_fuel_out();
        self.emit_epilogue_restore();
        self.fb.ret();
    }

    fn push_block_void(&mut self) {
        self.fb.block_void();
        self.ctrl_depth += 1;
    }

    fn push_loop_void(&mut self) {
        self.fb.loop_void();
        self.ctrl_depth += 1;
    }

    pub(crate) fn push_if_void(&mut self) {
        self.fb.if_void();
        self.ctrl_depth += 1;
    }

    fn push_if_val(&mut self, ty: ValType) {
        self.fb.if_val(ty);
        self.ctrl_depth += 1;
    }

    pub(crate) fn pop_end(&mut self) {
        self.fb.end();
        self.ctrl_depth = self.ctrl_depth.saturating_sub(1);
    }

    // --- Runtime / Data Segment Addressing ---

    fn emit_rt_addr(&mut self, offset_from_rt: u32) {
        self.fb.global_get(GLOBAL_MEMORY_BASE);
        self.fb
            .i32_const((self.data.rt_off + offset_from_rt) as i32);
        self.fb.op(0x6A);
    }

    fn emit_slot_idx(&mut self, slot: u32) {
        // `KalpaHostApi` header is `(struct_size: u32, abi_version: u32)` = 8 B before slot 0.
        self.emit_rt_addr(8 + slot * 4);
        self.fb.i32_load(0);
    }

    fn emit_host_ctx(&mut self) {
        self.emit_rt_addr(RT_HOST_CTX_OFFSET);
        self.fb.i32_load(0);
    }

    fn emit_load_handle(&mut self, h_idx: u32) {
        self.emit_rt_addr(RT_HANDLES_OFFSET + h_idx * 4);
        self.fb.i32_load(0);
    }

    fn emit_str_addr(&mut self, str_off: u32) {
        let base = self.data.strs_base_off() + str_off;
        self.fb.global_get(GLOBAL_MEMORY_BASE);
        self.fb.i32_const(base as i32);
        self.fb.op(0x6A);
    }

    fn emit_scratch_addr(&mut self, off: u32) {
        self.fb.local_get(self.stack.sp_local);
        if off > 0 {
            self.fb.i32_const(off as i32);
            self.fb.op(0x6A);
        }
    }

    fn emit_log_static(&mut self, level: u32, target: &str, msg: &str) {
        let (toff, tlen) = self.data.str_pool.intern(target);
        let (moff, mlen) = self.data.str_pool.intern(msg);
        let sv0 = self.stack.scratch_off;
        let sv1 = self.stack.scratch_off + 8;
        self.fb.local_get(self.stack.sp_local);
        self.emit_str_addr(toff);
        self.fb.i32_store(sv0);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(tlen as i32);
        self.fb.i32_store(sv0 + 4);
        self.fb.local_get(self.stack.sp_local);
        self.emit_str_addr(moff);
        self.fb.i32_store(sv1);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(mlen as i32);
        self.fb.i32_store(sv1 + 4);

        self.emit_host_ctx();
        self.fb.i32_const(level as i32);
        self.emit_scratch_addr(sv0);
        self.emit_scratch_addr(sv1);
        self.emit_slot_idx(12);
        self.fb.call_indirect(self.types.ty_slot12);
    }

    pub(crate) fn emit_zero_mem(&mut self, dst_local: u32, size: u32) {
        if size > 64 {
            let len_loc = self.fb.local(ValType::I32);
            self.fb.i32_const(size as i32);
            self.fb.local_set(len_loc);
            self.emit_zero_mem_dyn(dst_local, len_loc);
            return;
        }
        for off in 0..size {
            self.fb.local_get(dst_local);
            self.fb.i32_const(0);
            self.fb.i32_store8(off);
        }
    }

    fn emit_copy_mem(&mut self, dst_local: u32, src_local: u32, size: u32) {
        if size > 64 {
            let off_loc = self.fb.local(ValType::I32);
            self.fb.i32_const(0);
            self.fb.local_set(off_loc);
            let word_limit = size & !3;
            if word_limit > 0 {
                self.push_block_void();
                self.push_loop_void();
                self.fb.local_get(off_loc);
                self.fb.i32_const(word_limit as i32);
                self.fb.op(0x4F); // i32.ge_u
                self.fb.br_if(1);
                self.fb.local_get(dst_local);
                self.fb.local_get(off_loc);
                self.fb.op(0x6A);
                self.fb.local_get(src_local);
                self.fb.local_get(off_loc);
                self.fb.op(0x6A);
                self.fb.i32_load(0);
                self.fb.i32_store(0);
                self.fb.local_get(off_loc);
                self.fb.i32_const(4);
                self.fb.op(0x6A);
                self.fb.local_set(off_loc);
                self.fb.br(0);
                self.pop_end();
                self.pop_end();
            }
            for tail in word_limit..size {
                self.fb.local_get(dst_local);
                self.fb.local_get(src_local);
                self.fb.i32_load8_u(tail);
                self.fb.i32_store8(tail);
            }
            return;
        }
        let mut off = 0u32;
        while off + 4 <= size {
            self.fb.local_get(dst_local);
            self.fb.local_get(src_local);
            self.fb.i32_load(off);
            self.fb.i32_store(off);
            off += 4;
        }
        while off < size {
            self.fb.local_get(dst_local);
            self.fb.local_get(src_local);
            self.fb.i32_load8_u(off);
            self.fb.i32_store8(off);
            off += 1;
        }
    }

    fn emit_zero_mem_dyn(&mut self, dst_local: u32, len_local: u32) {
        let idx = self.fb.local(ValType::I32);
        self.fb.i32_const(0);
        self.fb.local_set(idx);
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(idx);
        self.fb.local_get(len_local);
        self.fb.op(0x4F);
        self.fb.br_if(1);
        self.fb.local_get(dst_local);
        self.fb.local_get(idx);
        self.fb.op(0x6A);
        self.fb.i32_const(0);
        self.fb.i32_store8(0);
        self.fb.local_get(idx);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(idx);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();
    }

    fn emit_zero_val(&mut self, ty: &MirType) {
        match wasm_scalar_type(ty) {
            Some(ValType::I32) => self.fb.i32_const(0),
            Some(ValType::I64) => self.fb.i64_const(0),
            Some(ValType::F32) => self.fb.f32_const(0.0),
            Some(ValType::F64) => self.fb.f64_const(0.0),
            None => {
                if *ty == MirType::Unit {
                    self.fb.i32_const(0);
                } else {
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dl = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dl);
                    self.emit_zero_mem(dl, sz);
                    self.fb.local_get(dl);
                }
            }
        }
    }

    fn emit_load_from_addr(&mut self, addr_local: u32, offset: u32, ty: &MirType) {
        match ty {
            MirType::Bool | MirType::U8 | MirType::Enum { .. } => {
                self.fb.local_get(addr_local);
                self.fb.i32_load8_u(offset);
            }
            MirType::I8 => {
                self.fb.local_get(addr_local);
                self.fb.i32_load8_s(offset);
            }
            MirType::U16 => {
                self.fb.local_get(addr_local);
                self.fb.i32_load16_u(offset);
            }
            MirType::I16 => {
                self.fb.local_get(addr_local);
                self.fb.i32_load16_s(offset);
            }
            MirType::U32 | MirType::I32 => {
                self.fb.local_get(addr_local);
                self.fb.i32_load(offset);
            }
            MirType::U64
            | MirType::I64
            | MirType::Usize
            | MirType::Entity
            | MirType::OpaqueResource(_) => {
                self.fb.local_get(addr_local);
                self.fb.i64_load(offset);
            }
            MirType::F32 => {
                self.fb.local_get(addr_local);
                self.fb.f32_load(offset);
            }
            MirType::F64 => {
                self.fb.local_get(addr_local);
                self.fb.f64_load(offset);
            }
            MirType::Option(inner) => match MirType::option_niche_layout(inner) {
                OptionLayout::EntityNiche => {
                    self.fb.local_get(addr_local);
                    self.fb.i64_load(offset);
                }
                OptionLayout::BoolNiche | OptionLayout::EnumNiche => {
                    self.fb.local_get(addr_local);
                    self.fb.i32_load8_u(offset);
                }
                OptionLayout::PodTag { .. } | OptionLayout::TaggedEnumNiche { .. } => {
                    self.fb.local_get(addr_local);
                    if offset > 0 {
                        self.fb.i32_const(offset as i32);
                        self.fb.op(0x6A);
                    }
                }
            },
            _ => {
                self.fb.local_get(addr_local);
                if offset > 0 {
                    self.fb.i32_const(offset as i32);
                    self.fb.op(0x6A);
                }
            }
        }
    }

    fn emit_store_val(&mut self, dst_local: u32, offset: u32, ty: &MirType, val_local: u32) {
        match ty {
            MirType::Bool | MirType::U8 | MirType::I8 | MirType::Enum { .. } => {
                self.fb.local_get(dst_local);
                self.fb.local_get(val_local);
                self.fb.i32_store8(offset);
            }
            MirType::U16 | MirType::I16 => {
                self.fb.local_get(dst_local);
                self.fb.local_get(val_local);
                self.fb.i32_store16(offset);
            }
            MirType::U32 | MirType::I32 => {
                self.fb.local_get(dst_local);
                self.fb.local_get(val_local);
                self.fb.i32_store(offset);
            }
            MirType::U64
            | MirType::I64
            | MirType::Usize
            | MirType::Entity
            | MirType::OpaqueResource(_) => {
                self.fb.local_get(dst_local);
                self.fb.local_get(val_local);
                self.fb.i64_store(offset);
            }
            MirType::F32 => {
                self.fb.local_get(dst_local);
                self.fb.local_get(val_local);
                self.fb.f32_store(offset);
            }
            MirType::F64 => {
                self.fb.local_get(dst_local);
                self.fb.local_get(val_local);
                self.fb.f64_store(offset);
            }
            MirType::Option(inner) => match MirType::option_niche_layout(inner) {
                OptionLayout::EntityNiche => {
                    self.fb.local_get(dst_local);
                    self.fb.local_get(val_local);
                    self.fb.i64_store(offset);
                }
                OptionLayout::BoolNiche | OptionLayout::EnumNiche => {
                    self.fb.local_get(dst_local);
                    self.fb.local_get(val_local);
                    self.fb.i32_store8(offset);
                }
                OptionLayout::PodTag { size, .. } | OptionLayout::TaggedEnumNiche { size, .. } => {
                    let dl = self.fb.local(ValType::I32);
                    self.fb.local_get(dst_local);
                    if offset > 0 {
                        self.fb.i32_const(offset as i32);
                        self.fb.op(0x6A);
                    }
                    self.fb.local_set(dl);
                    self.emit_copy_mem(dl, val_local, size);
                }
            },
            MirType::Unit => {}
            _ => {
                let sz = ty.size();
                if sz > 0 {
                    let dl = self.fb.local(ValType::I32);
                    self.fb.local_get(dst_local);
                    if offset > 0 {
                        self.fb.i32_const(offset as i32);
                        self.fb.op(0x6A);
                    }
                    self.fb.local_set(dl);
                    self.emit_copy_mem(dl, val_local, sz);
                }
            }
        }
    }

    fn emit_eval_to_local(&mut self, expr: &MirExpr, ty: &MirType) -> Result<u32, KratuError> {
        let loc = self.fb.local(wasm_val_type(ty));
        self.eval_expr(expr)?;
        self.fb.local_set(loc);
        Ok(loc)
    }

    /// Evaluates `expr`, widening/clamping `InlineStr` literals and cross-capacity strings to `expected_ty`.
    fn emit_eval_for_type(
        &mut self,
        expr: &MirExpr,
        expected_ty: &MirType,
    ) -> Result<(), KratuError> {
        if let MirType::InlineStr(dst_cap) = expected_ty {
            if let MirExpr::Literal(MirConst::Str(s)) = expr {
                let off = self.alloc_stack(4 + *dst_cap, 4);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.emit_write_str_literal(dst, s, *dst_cap);
                self.fb.local_get(dst);
                return Ok(());
            }
            let src_loc = self.emit_eval_to_local(expr, &expr.ty())?;
            if let MirType::InlineStr(src_cap) = expr.ty() {
                let off = self.alloc_stack(4 + *dst_cap, 4);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.emit_copy_inline_str(dst, *dst_cap, src_loc, src_cap);
                self.fb.local_get(dst);
                return Ok(());
            }
            self.fb.local_get(src_loc);
            return Ok(());
        }
        if let MirType::Option(inner_ty) = expected_ty
            && let MirExpr::QueryColRead {
                query_idx,
                term_idx,
                col_idx,
                is_opt: true,
                sparse,
                ..
            } = expr
        {
            let ptr = self.emit_query_elem_ptr(*query_idx, *term_idx, *col_idx, *sparse, false)?;
            match MirType::option_niche_layout(inner_ty) {
                OptionLayout::EntityNiche | OptionLayout::EnumNiche => {
                    self.fb.local_get(ptr);
                    self.fb.i32_const(0);
                    self.fb.op(0x47);
                    self.push_if_val(wasm_val_type(inner_ty));
                    self.emit_load_from_addr(ptr, 0, inner_ty);
                    self.fb.else_();
                    self.eval_option_none(inner_ty);
                    self.pop_end();
                }
                OptionLayout::BoolNiche => {
                    self.fb.local_get(ptr);
                    self.fb.i32_const(0);
                    self.fb.op(0x47);
                    self.push_if_val(ValType::I32);
                    self.emit_load_from_addr(ptr, 0, inner_ty);
                    self.fb.i32_const(1);
                    self.fb.op(0x71);
                    self.fb.else_();
                    self.eval_option_none(inner_ty);
                    self.pop_end();
                }
                OptionLayout::PodTag {
                    size,
                    align,
                    value_offset,
                } => {
                    let off = self.alloc_stack(size, align);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    self.emit_zero_mem(dst, size);
                    self.fb.local_get(ptr);
                    self.fb.i32_const(0);
                    self.fb.op(0x47);
                    self.push_if_void();
                    self.fb.local_get(dst);
                    self.fb.i32_const(1);
                    self.fb.i32_store8(0);
                    let val = self.fb.local(wasm_val_type(inner_ty));
                    self.emit_load_from_addr(ptr, 0, inner_ty);
                    self.fb.local_set(val);
                    self.emit_store_val(dst, value_offset, inner_ty, val);
                    self.pop_end();
                    self.fb.local_get(dst);
                }
                OptionLayout::TaggedEnumNiche { size, align } => {
                    let off = self.alloc_stack(size, align);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    self.emit_zero_mem(dst, size);
                    self.fb.local_get(dst);
                    self.fb.i32_const(255);
                    self.fb.i32_store8(0);
                    self.fb.local_get(dst);
                }
            }
            return Ok(());
        }
        self.eval_expr(expr)
    }

    fn emit_eval_for_type_to_local(
        &mut self,
        expr: &MirExpr,
        expected_ty: &MirType,
    ) -> Result<u32, KratuError> {
        let loc = self.fb.local(wasm_val_type(expected_ty));
        self.emit_eval_for_type(expr, expected_ty)?;
        self.fb.local_set(loc);
        Ok(loc)
    }

    fn emit_copy_inline_str(&mut self, dst: u32, dst_cap: u32, src: u32, src_cap: u32) {
        self.emit_zero_mem(dst, 4 + dst_cap);
        let raw_len = self.fb.local(ValType::I32);
        self.fb.local_get(src);
        self.fb.i32_load(0);
        self.fb.local_set(raw_len);
        let max_cap = dst_cap.min(src_cap);
        let clen = self.fb.local(ValType::I32);
        self.fb.local_get(raw_len);
        self.fb.i32_const(max_cap as i32);
        self.fb.op(0x4B); // i32.gt_u
        self.push_if_val(ValType::I32);
        self.fb.i32_const(max_cap as i32);
        self.fb.else_();
        self.fb.local_get(raw_len);
        self.pop_end();
        self.fb.local_set(clen);
        self.fb.local_get(dst);
        self.fb.local_get(clen);
        self.fb.i32_store(0);

        let i = self.fb.local(ValType::I32);
        self.fb.i32_const(0);
        self.fb.local_set(i);
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(i);
        self.fb.local_get(clen);
        self.fb.op(0x4F); // i32.ge_u
        self.fb.br_if(1);
        self.fb.local_get(dst);
        self.fb.local_get(i);
        self.fb.op(0x6A);
        self.fb.local_get(src);
        self.fb.local_get(i);
        self.fb.op(0x6A);
        self.fb.i32_load8_u(4);
        self.fb.i32_store8(4);
        self.fb.local_get(i);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(i);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();
    }

    fn emit_call_res_ptr(&mut self, res_idx: u32) -> Result<u32, KratuError> {
        let ctx_loc = self.unit_ctx_local.ok_or_else(|| {
            KratuError::Codegen("resource access outside runnable unit context".into())
        })?;
        let out = self.fb.local(ValType::I32);
        self.fb.local_get(ctx_loc);
        self.fb.i32_const(res_idx as i32);
        self.fb.i32_const(0); // is_mut = 0
        self.emit_slot_idx(4);
        self.fb.call_indirect(self.types.ty_slot4);
        self.fb.local_set(out);
        Ok(out)
    }

    fn emit_call_entity_get(
        &mut self,
        query_idx: u32,
        target_local: u32,
        term_idx: u32,
        is_mut: bool,
    ) -> Result<u32, KratuError> {
        let ctx_loc = self.unit_ctx_local.ok_or_else(|| {
            KratuError::Codegen("entity query access outside runnable unit context".into())
        })?;
        let out = self.fb.local(ValType::I32);
        self.fb.local_get(ctx_loc);
        self.fb.i32_const(query_idx as i32);
        self.fb.local_get(target_local);
        self.fb.i32_const(term_idx as i32);
        self.fb.i32_const(i32::from(is_mut));
        self.emit_slot_idx(5);
        self.fb.call_indirect(self.types.ty_slot5);
        self.fb.local_set(out);
        Ok(out)
    }

    fn emit_query_elem_ptr(
        &mut self,
        query_idx: u32,
        term_idx: u32,
        col_idx: u32,
        sparse: bool,
        write: bool,
    ) -> Result<u32, KratuError> {
        let aq = *self.queries.get(&query_idx).ok_or_else(|| {
            KratuError::Codegen(format!("query `{query_idx}` not active in current scope"))
        })?;
        match aq {
            ActiveQuery::Chunk {
                chunk_local,
                row_local,
                dirty_local: _,
            } => {
                let col_ptr = self.fb.local(ValType::I32);
                self.fb.local_get(chunk_local);
                self.fb.i32_load(8);
                if col_idx > 0 {
                    self.fb.i32_const((col_idx * 20) as i32);
                    self.fb.op(0x6A);
                }
                self.fb.local_set(col_ptr);

                let base_ptr = self.fb.local(ValType::I32);
                self.fb.local_get(col_ptr);
                self.fb.i32_load(0);
                self.fb.local_set(base_ptr);

                let elem_ptr = self.fb.local(ValType::I32);
                self.fb.local_get(base_ptr);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::I32);
                self.fb.i32_const(0);
                self.fb.else_();
                if sparse {
                    self.fb.local_get(base_ptr);
                    self.fb.local_get(row_local);
                    self.fb.i32_const(4);
                    self.fb.op(0x6C);
                    self.fb.op(0x6A);
                    self.fb.i32_load(0);
                } else {
                    self.fb.local_get(base_ptr);
                    self.fb.local_get(row_local);
                    self.fb.local_get(col_ptr);
                    self.fb.i32_load(12);
                    self.fb.op(0x6C);
                    self.fb.op(0x6A);
                }
                self.pop_end();
                self.fb.local_set(elem_ptr);
                Ok(elem_ptr)
            }
            ActiveQuery::Entity {
                query_idx: eq_idx,
                target_local,
            } => self.emit_call_entity_get(eq_idx, target_local, term_idx, write),
        }
    }

    fn mark_query_col_dirty(&mut self, query_idx: u32, col_idx: u32) {
        let Some(&ActiveQuery::Chunk {
            chunk_local,
            row_local,
            dirty_local,
        }) = self.queries.get(&query_idx)
        else {
            return;
        };
        if col_idx < 63 {
            self.fb.local_get(dirty_local);
            self.fb.i64_const(1i64 << col_idx);
            self.fb.op(0x84);
            self.fb.local_set(dirty_local);
        }
        let col_ptr = self.fb.local(ValType::I32);
        self.fb.local_get(chunk_local);
        self.fb.i32_load(8);
        if col_idx > 0 {
            self.fb.i32_const((col_idx * 20) as i32);
            self.fb.op(0x6A);
        }
        self.fb.local_set(col_ptr);

        let cticks = self.fb.local(ValType::I32);
        self.fb.local_get(col_ptr);
        self.fb.i32_load(8);
        self.fb.local_tee(cticks);
        self.fb.i32_const(0);
        self.fb.op(0x47);
        self.push_if_void();
        self.fb.local_get(cticks);
        self.fb.local_get(row_local);
        self.fb.i32_const(4);
        self.fb.op(0x6C);
        self.fb.op(0x6A);
        self.fb.local_get(chunk_local);
        self.fb.i32_load(28);
        self.fb.i32_store(0);
        self.pop_end();
    }

    // --- Statement Lowering ---

    pub(crate) fn emit_stmts(&mut self, stmts: &[MirStmt]) -> Result<bool, KratuError> {
        for s in stmts {
            if self.emit_stmt(s)? {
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
                mutable: _,
                expr,
            } => {
                if *ty == MirType::Unit {
                    self.eval_expr(expr)?;
                    self.fb.drop_();
                } else if let Some(vty) = wasm_scalar_type(ty) {
                    let loc = self.fb.local(vty);
                    self.emit_eval_for_type(expr, ty)?;
                    self.fb.local_set(loc);
                    self.locals.insert(
                        name.clone(),
                        LocalBinding::Scalar {
                            local_idx: loc,
                            ty: ty.clone(),
                        },
                    );
                } else {
                    let (sz, al) = ty.layout();
                    let stack_off = self.alloc_stack(sz, al);
                    let src_loc = self.emit_eval_for_type_to_local(expr, ty)?;
                    let dst_loc = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(stack_off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst_loc);
                    self.emit_copy_mem(dst_loc, src_loc, sz);
                    self.locals
                        .insert(name.clone(), LocalBinding::StackBuf { stack_off });
                }
            }
            MirStmt::LetPat {
                pat,
                ty,
                mutable: _,
                expr,
                else_body,
            } => {
                let sv = self.emit_eval_for_type_to_local(expr, ty)?;
                let binds = self.emit_test_pattern(sv, ty, pat)?;
                if let Some(eb) = else_body {
                    self.fb.op(0x45); // i32.eqz
                    self.push_if_void();
                    let mark = self.locals.mark();
                    let _ = self.emit_stmts(eb)?;
                    self.locals.restore(mark);
                    self.pop_end();
                } else {
                    self.fb.drop_();
                }
                for (bname, bty, lb) in binds {
                    self.bind_pattern_local_owned(bname, bty, lb);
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
                let ent = self.emit_eval_to_local(entity, &MirType::Entity)?;
                self.emit_cmd_despawn_local(ent)?;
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
                if let Some(ctx_loc) = self.unit_ctx_local {
                    let next = self.fb.local(ValType::I32);
                    self.fb.local_get(ctx_loc);
                    self.fb.i32_load(0);
                    self.fb.i32_const(OBS_CTX_STOP_PROPAGATE as i32);
                    self.fb.op(0x72); // i32.or
                    self.fb.local_set(next);
                    self.fb.local_get(ctx_loc);
                    self.fb.local_get(next);
                    self.fb.i32_store(0);
                }
            }
            MirStmt::QueryChain(q) => {
                self.emit_query_chain(q, q.bind_result.is_some())?;
                if let Some(bname) = &q.bind_result {
                    let rty = q.sink.result_type();
                    if let Some(vty) = wasm_scalar_type(&rty) {
                        let loc = self.fb.local(vty);
                        self.fb.local_set(loc);
                        self.locals.insert(
                            bname.clone(),
                            LocalBinding::Scalar {
                                local_idx: loc,
                                ty: rty,
                            },
                        );
                    } else {
                        let (sz, al) = rty.layout();
                        let soff = self.alloc_stack(sz, al);
                        let sl = self.fb.local(ValType::I32);
                        self.fb.local_set(sl);
                        let dl = self.fb.local(ValType::I32);
                        self.fb.local_get(self.stack.sp_local);
                        self.fb.i32_const(soff as i32);
                        self.fb.op(0x6A);
                        self.fb.local_set(dl);
                        self.emit_copy_mem(dl, sl, sz);
                        self.locals
                            .insert(bname.clone(), LocalBinding::StackBuf { stack_off: soff });
                    }
                } else {
                    self.fb.drop_();
                }
            }
            MirStmt::Log { level, fmt, args } => {
                self.emit_stack_log(u32::from(*level), fmt, args)?;
            }
            MirStmt::Assert { cond, msg } => {
                self.eval_expr(cond)?;
                self.fb.op(0x45);
                self.push_if_void();
                let tgt = self.mir.name.clone();
                self.emit_log_static(LOG_LEVEL_ERROR, &tgt, msg);
                self.pop_end();
            }
            MirStmt::DebugGizmo { kind, args } => self.emit_cmd_debug_gizmo(*kind, args)?,
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                self.eval_expr(cond)?;
                self.push_if_void();
                let mark = self.locals.mark();
                let t = self.emit_stmts(then_body)?;
                self.locals.restore(mark);
                if !else_body.is_empty() {
                    self.fb.else_();
                    let mark = self.locals.mark();
                    let e = self.emit_stmts(else_body)?;
                    self.locals.restore(mark);
                    self.pop_end();
                    if t && e {
                        self.fb.op(0x00); // unreachable: both branches diverged
                        return Ok(true);
                    }
                    return Ok(false);
                }
                self.pop_end();
            }
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => {
                let sv = self.emit_eval_for_type_to_local(scrutinee, scrutinee_ty)?;
                self.emit_match_stmt(sv, scrutinee_ty, arms)?;
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                static_trip_count,
                body,
            } => self.emit_for_loop(var, start, end, *inclusive, *static_trip_count, body)?,
            MirStmt::Break => {
                if let Some(lf) = self.loop_stack.last().copied() {
                    let rel = self.ctrl_depth - (lf.block_depth_at_entry + 1);
                    self.fb.br(rel);
                    return Ok(true);
                }
            }
            MirStmt::Continue => {
                if let Some(lf) = self.loop_stack.last().copied() {
                    let rel = self.ctrl_depth - (lf.block_depth_at_entry + 3);
                    self.fb.br(rel);
                    return Ok(true);
                }
            }
            MirStmt::Return(opt_expr) => {
                if let Some(row_exit_depth) = self.chunk_row_exit_depth {
                    let rel = self.ctrl_depth - row_exit_depth;
                    self.fb.br(rel);
                    return Ok(true);
                } else if let Some(dirty_loc) = self.chunk_dirty_local {
                    self.fb.local_get(dirty_loc);
                } else if let Some((out_ptr, ret_ty)) = self.helper_ret_out.clone() {
                    if let Some(e) = opt_expr {
                        let val_loc = self.emit_eval_for_type_to_local(e, &ret_ty)?;
                        self.emit_store_val(out_ptr, 0, &ret_ty, val_loc);
                    }
                } else if let Some(e) = opt_expr {
                    self.eval_expr(e)?;
                    if matches!(self.ret_ty, Some(MirType::Unit) | None) {
                        self.fb.drop_();
                    }
                }
                self.emit_return_now();
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn emit_match_stmt(
        &mut self,
        sv: u32,
        sty: &MirType,
        arms: &[(MirPattern, Vec<MirStmt>)],
    ) -> Result<(), KratuError> {
        let outer_depth = self.ctrl_depth;
        self.push_block_void();
        for (pat, body) in arms {
            let binds = self.emit_test_pattern(sv, sty, pat)?;
            self.push_if_void();
            let mark = self.locals.mark();
            for (n, _, b) in binds {
                self.locals.insert(n, b);
            }
            let term = self.emit_stmts(body)?;
            self.locals.restore(mark);
            if !term {
                let rel = self.ctrl_depth - (outer_depth + 1);
                self.fb.br(rel);
            }
            self.pop_end();
        }
        self.pop_end();
        Ok(())
    }

    fn bind_pattern_local_owned(&mut self, name: String, ty: MirType, lb: LocalBinding) {
        if ty == MirType::Unit {
            return;
        }
        if let Some(vty) = wasm_scalar_type(&ty) {
            let loc = self.fb.local(vty);
            match lb {
                LocalBinding::Scalar { local_idx, .. } | LocalBinding::PtrLocal { local_idx } => {
                    self.fb.local_get(local_idx);
                }
                LocalBinding::UserDataScalar {
                    ud_local,
                    offset,
                    ty: u_ty,
                } => {
                    self.emit_load_from_addr(ud_local, offset, &u_ty);
                }
                LocalBinding::StackBuf { .. } => return,
            }
            self.fb.local_set(loc);
            self.locals
                .insert(name, LocalBinding::Scalar { local_idx: loc, ty });
        } else if let LocalBinding::PtrLocal { local_idx } = lb {
            let (sz, al) = ty.layout();
            let stack_off = self.alloc_stack(sz, al);
            let dst_loc = self.fb.local(ValType::I32);
            self.fb.local_get(self.stack.sp_local);
            self.fb.i32_const(stack_off as i32);
            self.fb.op(0x6A);
            self.fb.local_set(dst_loc);
            self.emit_copy_mem(dst_loc, local_idx, sz);
            self.locals
                .insert(name, LocalBinding::StackBuf { stack_off });
        }
    }

    fn emit_for_loop(
        &mut self,
        var_name: &str,
        start: &MirExpr,
        end: &MirExpr,
        inclusive: bool,
        static_trip_count: Option<u32>,
        body: &[MirStmt],
    ) -> Result<(), KratuError> {
        let var_ty = start.ty();
        let vty = wasm_val_type(&var_ty);
        let signed = var_ty.is_signed_int();
        let s_loc = self.emit_eval_to_local(start, &var_ty)?;
        let e_loc = self.emit_eval_to_local(end, &var_ty)?;
        let idx_loc = self.fb.local(vty);
        self.fb.local_get(s_loc);
        self.fb.local_set(idx_loc);
        let mark = self.locals.mark();
        self.locals.insert(
            var_name.to_owned(),
            LocalBinding::Scalar {
                local_idx: idx_loc,
                ty: var_ty.clone(),
            },
        );

        let block_depth_at_entry = self.ctrl_depth;
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(idx_loc);
        self.fb.local_get(e_loc);
        let exit_cmp = match (vty, signed, inclusive) {
            (ValType::I64, true, true) => 0x55,
            (ValType::I64, true, false) => 0x59,
            (ValType::I64, false, true) => 0x56,
            (ValType::I64, false, false) => 0x5A,
            (_, true, true) => 0x4A,
            (_, true, false) => 0x4E,
            (_, false, true) => 0x4B,
            (_, false, false) => 0x4F,
        };
        self.fb.op(exit_cmp);
        self.fb.br_if(1);

        // Check `fuel_local == 0` before decrementing so shared fuel never wraps below 0.
        if static_trip_count.is_none() {
            self.fb.local_get(self.fuel_local);
            self.fb.op(0x45); // i32.eqz
            self.push_if_void();
            let mod_name = self.mir.name.clone();
            self.emit_log_static(LOG_LEVEL_FAULT, &mod_name, "loop fuel exhausted");
            self.fb.br(2);
            self.pop_end();

            self.fb.local_get(self.fuel_local);
            self.fb.i32_const(1);
            self.fb.op(0x6B);
            self.fb.local_set(self.fuel_local);
        }

        self.push_block_void();
        self.loop_stack.push(LoopFrame {
            block_depth_at_entry,
        });
        let _ = self.emit_stmts(body)?;
        self.loop_stack.pop();
        self.pop_end();

        if inclusive {
            self.fb.local_get(idx_loc);
            self.fb.local_get(e_loc);
            self.fb.op(if vty == ValType::I64 { 0x51 } else { 0x46 });
            self.fb.br_if(1);
        }
        self.fb.local_get(idx_loc);
        if vty == ValType::I64 {
            self.fb.i64_const(1);
            self.fb.op(0x7C);
        } else {
            self.fb.i32_const(1);
            self.fb.op(0x6A);
        }
        self.fb.local_set(idx_loc);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();

        self.locals.restore(mark);
        Ok(())
    }

    fn emit_assign(
        &mut self,
        target: &MirLValue,
        op: AssignOp,
        expr: &MirExpr,
    ) -> Result<(), KratuError> {
        let lty = lvalue_ty(target);
        let rhs_loc = self.emit_eval_for_type_to_local(expr, &lty)?;
        let ptr_and_off: Option<(u32, u32)> = match target {
            MirLValue::Local { name, .. } => match self.locals.get(name).cloned() {
                Some(LocalBinding::Scalar { local_idx, .. }) => {
                    if op == AssignOp::Assign {
                        self.fb.local_get(rhs_loc);
                        self.fb.local_set(local_idx);
                    } else {
                        self.emit_compound_binop(op, &lty, local_idx, &expr.ty(), rhs_loc)?;
                        self.fb.local_set(local_idx);
                    }
                    return Ok(());
                }
                Some(LocalBinding::UserDataScalar {
                    ud_local,
                    offset,
                    ty,
                }) => {
                    if op == AssignOp::Assign {
                        self.emit_store_val(ud_local, offset, &ty, rhs_loc);
                    } else {
                        let cur_val = self.fb.local(wasm_val_type(&ty));
                        self.emit_load_from_addr(ud_local, offset, &ty);
                        self.fb.local_set(cur_val);
                        let new_val = self.fb.local(wasm_val_type(&ty));
                        self.emit_compound_binop(op, &ty, cur_val, &expr.ty(), rhs_loc)?;
                        self.fb.local_set(new_val);
                        self.emit_store_val(ud_local, offset, &ty, new_val);
                    }
                    return Ok(());
                }
                Some(LocalBinding::StackBuf { stack_off }) => {
                    let dl = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(stack_off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dl);
                    Some((dl, 0))
                }
                Some(LocalBinding::PtrLocal { local_idx }) => Some((local_idx, 0)),
                None => return Err(KratuError::Codegen(format!("unbound assign `{name}`"))),
            },
            MirLValue::QueryCol {
                query_idx,
                term_idx,
                col_idx,
                sparse,
                ..
            } => {
                let p = self.emit_query_elem_ptr(*query_idx, *term_idx, *col_idx, *sparse, true)?;
                Some((p, 0))
            }
            MirLValue::Res { .. } => {
                return Err(KratuError::Codegen(
                    "direct resource write requires Query/Command".into(),
                ));
            }
            MirLValue::Field { base, offset, .. } => {
                let p = self.resolve_lvalue_ptr(base, true)?;
                Some((p, *offset))
            }
            MirLValue::Index {
                base,
                index,
                elem_size,
                len,
                ..
            } => {
                let p = self.resolve_lvalue_ptr(base, true)?;
                let idx_loc = self.emit_eval_to_local(index, &index.ty())?;
                let clamped = self.emit_bounds_guard(idx_loc, &index.ty(), *len)?;
                if *len == 0 {
                    return Ok(());
                }
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(p);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::I32);
                self.fb.i32_const(0);
                self.fb.else_();
                self.fb.local_get(p);
                self.fb.local_get(clamped);
                self.fb.i32_const(*elem_size as i32);
                self.fb.op(0x6C);
                self.fb.op(0x6A);
                self.pop_end();
                self.fb.local_set(dst);
                Some((dst, 0))
            }
        };

        if let Some((ptr_loc, off)) = ptr_and_off {
            self.fb.local_get(ptr_loc);
            self.fb.i32_const(0);
            self.fb.op(0x47);
            self.push_if_void();
            if op == AssignOp::Assign {
                self.emit_store_val(ptr_loc, off, &lty, rhs_loc);
            } else if matches!(lty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4) {
                let cur_ptr = self.fb.local(ValType::I32);
                self.fb.local_get(ptr_loc);
                if off > 0 {
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                }
                self.fb.local_set(cur_ptr);
                let res_buf = self.emit_vec_binop_mem(
                    assign_to_binop(op),
                    &lty,
                    cur_ptr,
                    &expr.ty(),
                    rhs_loc,
                )?;
                let sz = lty.size();
                self.emit_copy_mem(cur_ptr, res_buf, sz);
            } else {
                let cur_val = self.fb.local(wasm_val_type(&lty));
                self.emit_load_from_addr(ptr_loc, off, &lty);
                self.fb.local_set(cur_val);
                let new_val = self.fb.local(wasm_val_type(&lty));
                self.emit_compound_binop(op, &lty, cur_val, &expr.ty(), rhs_loc)?;
                self.fb.local_set(new_val);
                self.emit_store_val(ptr_loc, off, &lty, new_val);
            }
            if let Some((q_idx, col_idx)) = lvalue_query_col(target) {
                self.mark_query_col_dirty(q_idx, col_idx);
            }
            self.pop_end();
        }
        Ok(())
    }

    fn resolve_lvalue_ptr(&mut self, lv: &MirLValue, write: bool) -> Result<u32, KratuError> {
        match lv {
            MirLValue::Local { name, .. } => match self.locals.get(name).cloned() {
                Some(LocalBinding::StackBuf { stack_off }) => {
                    let dl = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(stack_off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dl);
                    Ok(dl)
                }
                Some(LocalBinding::PtrLocal { local_idx }) => Ok(local_idx),
                Some(LocalBinding::UserDataScalar {
                    ud_local, offset, ..
                }) => {
                    let dl = self.fb.local(ValType::I32);
                    self.fb.local_get(ud_local);
                    if offset > 0 {
                        self.fb.i32_const(offset as i32);
                        self.fb.op(0x6A);
                    }
                    self.fb.local_set(dl);
                    Ok(dl)
                }
                _ => Err(KratuError::Codegen(format!(
                    "expected pointer-backed lvalue for `{name}`"
                ))),
            },
            MirLValue::QueryCol {
                query_idx,
                term_idx,
                col_idx,
                sparse,
                ..
            } => self.emit_query_elem_ptr(*query_idx, *term_idx, *col_idx, *sparse, write),
            MirLValue::Res { res_idx, .. } => self.emit_call_res_ptr(*res_idx),
            MirLValue::Field { base, offset, .. } => {
                let bp = self.resolve_lvalue_ptr(base, write)?;
                let out = self.fb.local(ValType::I32);
                self.fb.local_get(bp);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::I32);
                self.fb.i32_const(0);
                self.fb.else_();
                self.fb.local_get(bp);
                if *offset > 0 {
                    self.fb.i32_const(*offset as i32);
                    self.fb.op(0x6A);
                }
                self.pop_end();
                self.fb.local_set(out);
                Ok(out)
            }
            MirLValue::Index {
                base,
                index,
                elem_size,
                len,
                ..
            } => {
                let bp = self.resolve_lvalue_ptr(base, write)?;
                let idx = self.emit_eval_to_local(index, &index.ty())?;
                let clamped = self.emit_bounds_guard(idx, &index.ty(), *len)?;
                let out = self.fb.local(ValType::I32);
                if *len == 0 {
                    self.fb.i32_const(0);
                    self.fb.local_set(out);
                    return Ok(out);
                }
                self.fb.local_get(bp);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::I32);
                self.fb.i32_const(0);
                self.fb.else_();
                self.fb.local_get(bp);
                self.fb.local_get(clamped);
                self.fb.i32_const(*elem_size as i32);
                self.fb.op(0x6C);
                self.fb.op(0x6A);
                self.pop_end();
                self.fb.local_set(out);
                Ok(out)
            }
        }
    }

    fn emit_bounds_guard(
        &mut self,
        idx_loc: u32,
        idx_ty: &MirType,
        len: u32,
    ) -> Result<u32, KratuError> {
        let res = self.fb.local(ValType::I32);
        if len == 0 {
            let mod_name = self.mir.name.clone();
            self.emit_log_static(LOG_LEVEL_FAULT, &mod_name, "array index out of bounds");
            self.fb.i32_const(0);
            self.fb.local_set(res);
            return Ok(res);
        }

        let signed = idx_ty.is_signed_int();
        let idx64 = self.fb.local(ValType::I64);
        self.fb.local_get(idx_loc);
        if wasm_val_type(idx_ty) != ValType::I64 {
            self.fb.op(if signed { 0xAC } else { 0xAD });
        }
        self.fb.local_set(idx64);

        self.fb.local_get(idx64);
        self.fb.i64_const(i64::from(len));
        self.fb.op(0x56); // i64.ge_u
        self.push_if_val(ValType::I32);
        let mod_name = self.mir.name.clone();
        self.emit_log_static(LOG_LEVEL_FAULT, &mod_name, "array index out of bounds");
        if signed {
            self.fb.local_get(idx64);
            self.fb.i64_const(0);
            self.fb.op(0x53); // i64.lt_s
            self.push_if_val(ValType::I32);
            self.fb.i32_const(0);
            self.fb.else_();
            self.fb.i32_const((len - 1) as i32);
            self.pop_end();
        } else {
            self.fb.i32_const((len - 1) as i32);
        }
        self.fb.else_();
        self.fb.local_get(idx64);
        self.fb.op(0xA7); // i32.wrap_i64
        self.pop_end();
        self.fb.local_set(res);
        Ok(res)
    }

    // --- Queries & Callbacks ---

    fn emit_query_chain(
        &mut self,
        chain: &MirQueryChain,
        force_result: bool,
    ) -> Result<(), KratuError> {
        if let Some(ent_expr) = &chain.entity_target {
            return self.emit_entity_query_chain(chain, ent_expr);
        }
        self.emit_slot2_query_chain(chain, force_result)
    }

    fn emit_entity_query_chain(
        &mut self,
        chain: &MirQueryChain,
        ent_expr: &MirExpr,
    ) -> Result<(), KratuError> {
        let target_loc = self.emit_eval_to_local(ent_expr, &MirType::Entity)?;
        let res_ty = chain.sink.result_type();
        let has_res = res_ty != MirType::Unit;
        let out_loc = if has_res {
            Some(self.fb.local(wasm_val_type(&res_ty)))
        } else {
            None
        };

        if let Some(ol) = out_loc {
            match &chain.sink {
                MirSink::Reduce { init, .. } => {
                    self.eval_expr(init)?;
                    self.fb.local_set(ol);
                }
                _ => {
                    self.emit_zero_val(&res_ty);
                    self.fb.local_set(ol);
                }
            }
        }

        let matched = self.fb.local(ValType::I32);
        self.fb.local_get(target_loc);
        self.fb.i64_const(0);
        self.fb.op(0x52);
        self.fb.local_set(matched);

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
            self.fb.local_get(matched);
            self.push_if_void();
            let p = self.emit_call_entity_get(chain.query_idx, target_loc, tidx, false)?;
            self.fb.local_get(p);
            self.fb.i32_const(0);
            self.fb.op(if expect_present { 0x47 } else { 0x46 });
            self.fb.local_set(matched);
            self.pop_end();
        }

        let prev_q = self.queries.insert(
            chain.query_idx,
            ActiveQuery::Entity {
                query_idx: chain.query_idx,
                target_local: target_loc,
            },
        );

        if let Some(named_expr) = &chain.named_target
            && let Some(tidx) = chain
                .terms
                .iter()
                .find(|t| t.comp_name == "EntityName")
                .and_then(|t| t.term_idx)
        {
            self.fb.local_get(matched);
            self.push_if_void();
            let np = self.emit_call_entity_get(chain.query_idx, target_loc, tidx, false)?;
            self.fb.local_get(np);
            self.fb.i32_const(0);
            self.fb.op(0x47);
            self.push_if_void();
            let tgt_loc = self.emit_eval_to_local(named_expr, &named_expr.ty())?;
            let tcap = match named_expr.ty() {
                MirType::InlineStr(c) => c,
                _ => 64,
            };
            self.emit_inline_str_eq(np, 64, tgt_loc, tcap);
            self.fb.local_set(matched);
            self.fb.else_();
            self.fb.i32_const(0);
            self.fb.local_set(matched);
            self.pop_end();
            self.pop_end();
        }

        if let Some(filt) = &chain.filter {
            self.fb.local_get(matched);
            self.push_if_void();
            self.eval_expr(filt)?;
            self.fb.local_set(matched);
            self.pop_end();
        }

        self.fb.local_get(matched);
        self.push_if_void();
        match &chain.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                let prev_exit = self.chunk_row_exit_depth;
                self.push_block_void();
                self.chunk_row_exit_depth = Some(self.ctrl_depth);
                let mark = self.locals.mark();
                let _ = self.emit_stmts(body)?;
                self.locals.restore(mark);
                self.chunk_row_exit_depth = prev_exit;
                self.pop_end();
                if let Some(ol) = out_loc {
                    self.fb.i64_const(1);
                    self.fb.local_set(ol);
                }
            }
            MirSink::SpawnBatch { item, .. } => {
                self.emit_cmd_spawn(item)?;
                if let Some(ol) = out_loc {
                    self.fb.i64_const(1);
                    self.fb.local_set(ol);
                }
            }
            MirSink::Despawn => {
                self.emit_cmd_despawn_local(target_loc)?;
                if let Some(ol) = out_loc {
                    self.fb.i64_const(1);
                    self.fb.local_set(ol);
                }
            }
            MirSink::Trigger {
                event,
                payload,
                target,
            } => {
                let tv = target
                    .as_ref()
                    .map(|te| self.emit_eval_to_local(te, &MirType::Entity))
                    .transpose()?;
                self.emit_cmd_trigger_local(tv, event, payload)?;
                if let Some(ol) = out_loc {
                    self.fb.i64_const(1);
                    self.fb.local_set(ol);
                }
            }
            MirSink::SendMsg { message, payload } => {
                self.emit_cmd_send_msg(message, payload)?;
                if let Some(ol) = out_loc {
                    self.fb.i64_const(1);
                    self.fb.local_set(ol);
                }
            }
            MirSink::Reduce {
                init: _,
                acc_name,
                expr,
            } => {
                if let Some(ol) = out_loc {
                    let ity = res_ty;
                    let bind = if wasm_scalar_type(&ity).is_some() {
                        LocalBinding::Scalar {
                            local_idx: ol,
                            ty: ity.clone(),
                        }
                    } else {
                        LocalBinding::PtrLocal { local_idx: ol }
                    };
                    let mark = self.locals.mark();
                    self.locals.insert(acc_name.clone(), bind);
                    self.emit_eval_for_type(expr, &ity)?;
                    self.fb.local_set(ol);
                    self.locals.restore(mark);
                }
            }
            MirSink::Count => {
                if let Some(ol) = out_loc {
                    self.fb.i64_const(1);
                    self.fb.local_set(ol);
                }
            }
            MirSink::Any { expr } => {
                if let Some(ol) = out_loc {
                    self.eval_expr(expr)?;
                    self.fb.local_set(ol);
                }
            }
            MirSink::Single { .. } => {}
        }
        self.pop_end();

        if let Some(prev) = prev_q {
            self.queries.insert(chain.query_idx, prev);
        } else {
            self.queries.remove(&chain.query_idx);
        }

        if let Some(ol) = out_loc {
            self.fb.local_get(ol);
        } else {
            self.fb.i32_const(0);
        }
        Ok(())
    }

    fn emit_slot2_query_chain(
        &mut self,
        chain: &MirQueryChain,
        force_result: bool,
    ) -> Result<(), KratuError> {
        let mut ud_size = 0u32;
        let mut alloc_ud = |size: u32, align: u32| -> u32 {
            ud_size = align_up(ud_size, align);
            let off = ud_size;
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
        let single_count_off = matches!(chain.sink, MirSink::Single { .. }).then(|| alloc_ud(8, 8));
        // Fuel slot in user_data: sequential queries share caller's `*mut u32` `fuel_ptr`;
        // parallel `@par` queries receive a per-worker `u32` fuel snapshot capped at `JIT_LOOP_FUEL`.
        let fuel_ud_off = alloc_ud(4, 4);

        let mut local_names: Vec<String> = self.locals.unique_names();
        local_names.sort();
        let mut captures = Vec::new();
        for lname in local_names {
            let Some(binding) = self.locals.get(&lname) else {
                continue;
            };
            match binding {
                LocalBinding::Scalar { local_idx, ty } => {
                    if *ty == MirType::Unit {
                        continue;
                    }
                    let (sz, al) = ty.layout();
                    let off = alloc_ud(sz.max(4), al.max(4));
                    captures.push((lname, *local_idx, ty.clone(), true, off));
                }
                LocalBinding::UserDataScalar { ty, .. } => {
                    if *ty == MirType::Unit {
                        continue;
                    }
                    let (sz, al) = ty.layout();
                    let off = alloc_ud(sz.max(4), al.max(4));
                    captures.push((lname, 0, ty.clone(), true, off));
                }
                LocalBinding::StackBuf { stack_off } => {
                    let off = alloc_ud(4, 4);
                    captures.push((lname, *stack_off, MirType::U32, false, off));
                }
                LocalBinding::PtrLocal { local_idx } => {
                    let off = alloc_ud(4, 4);
                    captures.push((lname, *local_idx, MirType::U32, false, off));
                }
            }
        }
        let ud_stack_off = self.alloc_stack(ud_size.max(8), 8);
        let ud_ptr = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(ud_stack_off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(ud_ptr);

        if let Some(soff) = sink_offset {
            match &chain.sink {
                MirSink::Reduce { init, .. } => {
                    let ity = init.ty();
                    let il = self.emit_eval_for_type_to_local(init, &ity)?;
                    self.emit_store_val(ud_ptr, soff, &ity, il);
                }
                MirSink::Any { .. } => {
                    self.fb.local_get(ud_ptr);
                    self.fb.i32_const(0);
                    self.fb.i32_store8(soff);
                }
                MirSink::Single { result_ty } => {
                    if let MirType::Option(inner) = result_ty {
                        self.emit_store_option_none(ud_ptr, soff, inner);
                    }
                    if let Some(sc_off) = single_count_off {
                        self.fb.local_get(ud_ptr);
                        self.fb.i64_const(0);
                        self.fb.i64_store(sc_off);
                    }
                }
                _ => {
                    self.fb.local_get(ud_ptr);
                    self.fb.i64_const(0);
                    self.fb.i64_store(soff);
                }
            }
        }

        for (lname, src, cty, is_scalar, uoff) in &captures {
            if *is_scalar {
                match self.locals.get(lname).cloned() {
                    Some(LocalBinding::UserDataScalar {
                        ud_local, offset, ..
                    }) => {
                        let tmp = self.fb.local(wasm_val_type(cty));
                        self.emit_load_from_addr(ud_local, offset, cty);
                        self.fb.local_set(tmp);
                        self.emit_store_val(ud_ptr, *uoff, cty, tmp);
                    }
                    _ => {
                        self.emit_store_val(ud_ptr, *uoff, cty, *src);
                    }
                }
            } else {
                match self.locals.get(lname).cloned() {
                    Some(LocalBinding::StackBuf { stack_off }) => {
                        self.fb.local_get(ud_ptr);
                        self.fb.local_get(self.stack.sp_local);
                        self.fb.i32_const(stack_off as i32);
                        self.fb.op(0x6A);
                        self.fb.i32_store(*uoff);
                    }
                    Some(LocalBinding::PtrLocal { local_idx }) => {
                        self.fb.local_get(ud_ptr);
                        self.fb.local_get(local_idx);
                        self.fb.i32_store(*uoff);
                    }
                    _ => {}
                }
            }
        }

        let chunk_arg = 0u32;
        let ud_arg = 1u32;
        let mut cb_ctx = if chain.parallel {
            FuncEmit::new_owned_fuel(
                self.builder,
                self.data,
                self.mir,
                self.types,
                self.helper_func_indices,
                2,
                self.unit_idx,
                None,
                HashMap::new(),
                None,
                Some((ud_arg, fuel_ud_off)),
                self.fuel_limit,
            )
        } else {
            let mut ctx = FuncEmit::new(
                self.builder,
                self.data,
                self.mir,
                self.types,
                self.helper_func_indices,
                2,
                self.unit_idx,
                None,
                HashMap::new(),
                None,
                FuelMode::SeqUserData {
                    ud_arg,
                    ud_off: fuel_ud_off,
                },
            );
            ctx.fuel_limit = self.fuel_limit;
            ctx
        };
        let sys_ctx_loc = cb_ctx.fb.local(ValType::I32);
        cb_ctx.fb.local_get(chunk_arg);
        cb_ctx.fb.i32_load(0);
        cb_ctx.fb.local_set(sys_ctx_loc);
        cb_ctx.unit_ctx_local = Some(sys_ctx_loc);

        let cb_loc = cb_ctx.fb.local(ValType::I32);
        cb_ctx.fb.local_get(chunk_arg);
        cb_ctx.fb.i32_load(12);
        cb_ctx.fb.local_set(cb_loc);
        cb_ctx.cmd_buf_local = Some(cb_loc);

        for (lname, _, cty, is_scalar, uoff) in &captures {
            if *is_scalar {
                cb_ctx.locals.insert(
                    lname.clone(),
                    LocalBinding::UserDataScalar {
                        ud_local: ud_arg,
                        offset: *uoff,
                        ty: cty.clone(),
                    },
                );
            } else {
                let loc = cb_ctx.fb.local(ValType::I32);
                cb_ctx.fb.local_get(ud_arg);
                cb_ctx.fb.i32_load(*uoff);
                cb_ctx.fb.local_set(loc);
                cb_ctx
                    .locals
                    .insert(lname.clone(), LocalBinding::PtrLocal { local_idx: loc });
            }
        }

        cb_ctx.emit_chunk_callback_body(chain, chunk_arg, ud_arg, sink_offset, single_count_off)?;
        let cb_code = cb_ctx.finalize_body();

        let cb_func_idx = NUM_IMPORT_FUNCS + self.builder.func_type_indices.len() as u32;
        self.builder.func_type_indices.push(self.types.ty_cb);
        self.builder.codes.push(cb_code);
        let cb_rel_table_idx = self.builder.elem_func_indices.len() as u32;
        self.builder.elem_func_indices.push(cb_func_idx);

        if chain.parallel {
            self.fb.local_get(ud_ptr);
            self.fb.local_get(self.fuel_local);
            self.fb.i32_const(self.fuel_limit as i32);
            self.fb.op(0x4B); // i32.gt_u
            self.push_if_val(ValType::I32);
            self.fb.i32_const(self.fuel_limit as i32);
            self.fb.else_();
            self.fb.local_get(self.fuel_local);
            self.pop_end();
            self.fb.i32_store(fuel_ud_off);
        } else {
            self.emit_sync_fuel_to_slot();
            self.fb.local_get(ud_ptr);
            self.fb.local_get(self.fuel_ptr_local);
            self.fb.i32_store(fuel_ud_off);
        }

        let pass_ud_ptr = if let Some(rt) = &chain.relation_target {
            let tgt_loc = self.emit_eval_to_local(&rt.target_expr, &MirType::Entity)?;
            let env_off = self.alloc_stack(16, 8);
            let env_ptr = self.fb.local(ValType::I32);
            self.fb.local_get(self.stack.sp_local);
            self.fb.i32_const(env_off as i32);
            self.fb.op(0x6A);
            self.fb.local_set(env_ptr);
            self.fb.local_get(env_ptr);
            self.fb.local_get(tgt_loc);
            self.fb.i64_store(0);
            self.fb.local_get(env_ptr);
            self.fb.local_get(ud_ptr);
            self.fb.i32_store(8);
            self.fb.local_get(env_ptr);
            self.fb.i32_const(0);
            self.fb.i32_store(12);
            env_ptr
        } else {
            ud_ptr
        };

        let ctx_loc = self.unit_ctx_local.ok_or_else(|| {
            KratuError::Codegen("Slot 2 query outside runnable unit context".into())
        })?;
        self.fb.local_get(ctx_loc);
        self.fb.i32_const(chain.query_idx as i32);
        self.fb.i32_const(0); // FOR_EACH_SEQ (single-threaded wasm32)
        self.fb.global_get(GLOBAL_TABLE_BASE);
        if cb_rel_table_idx > 0 {
            self.fb.i32_const(cb_rel_table_idx as i32);
            self.fb.op(0x6A);
        }
        self.fb.local_get(pass_ud_ptr);
        self.emit_slot_idx(2);
        self.fb.call_indirect(self.types.ty_slot2);
        self.fb.drop_();
        if !chain.parallel {
            self.emit_reload_fuel_from_slot();
        }
        // Wasm executes Slot 2 sequentially (`FOR_EACH_SEQ`), so always reload
        // captured scalars from `ud_ptr + uoff` back into outer bindings.
        for (lname, _, cty, is_scalar, uoff) in &captures {
            if !*is_scalar {
                continue;
            }
            match self.locals.get(lname).cloned() {
                Some(LocalBinding::Scalar { local_idx, .. }) => {
                    self.emit_load_from_addr(ud_ptr, *uoff, cty);
                    self.fb.local_set(local_idx);
                }
                Some(LocalBinding::UserDataScalar {
                    ud_local, offset, ..
                }) => {
                    let tmp = self.fb.local(wasm_val_type(cty));
                    self.emit_load_from_addr(ud_ptr, *uoff, cty);
                    self.fb.local_set(tmp);
                    self.emit_store_val(ud_local, offset, cty, tmp);
                }
                _ => {}
            }
        }

        if let (Some(soff), Some(st)) = (sink_offset, &sink_ty) {
            self.emit_load_from_addr(ud_ptr, soff, st);
        } else {
            self.fb.i32_const(0);
        }
        Ok(())
    }

    fn emit_chunk_callback_body(
        &mut self,
        chain: &MirQueryChain,
        chunk_arg: u32,
        ud_arg: u32,
        sink_offset: Option<u32>,
        single_count_off: Option<u32>,
    ) -> Result<(), KratuError> {
        let len_loc = self.fb.local(ValType::I32);
        self.fb.local_get(chunk_arg);
        self.fb.i32_load(16);
        self.fb.local_set(len_loc);

        let dirty_loc = self.fb.local(ValType::I64);
        self.fb.i64_const(0);
        self.fb.local_set(dirty_loc);
        self.chunk_dirty_local = Some(dirty_loc);

        let row_loc = self.fb.local(ValType::I32);
        self.fb.i32_const(0);
        self.fb.local_set(row_loc);

        self.queries.insert(
            chain.query_idx,
            ActiveQuery::Chunk {
                chunk_local: chunk_arg,
                row_local: row_loc,
                dirty_local: dirty_loc,
            },
        );

        let changed_added_terms: Vec<(u32, bool)> = chain
            .terms
            .iter()
            .filter_map(|t| {
                let cidx = t.col_idx?;
                let is_ch = t.access == MirQueryAccess::Changed;
                let is_ad = t.access == MirQueryAccess::Added;
                (is_ch || is_ad).then_some((cidx, is_ch))
            })
            .collect();

        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(row_loc);
        self.fb.local_get(len_loc);
        self.fb.op(0x4F);
        self.fb.br_if(1);

        let row_pass = self.fb.local(ValType::I32);
        self.fb.i32_const(1);
        self.fb.local_set(row_pass);

        for &(cidx, is_ch) in &changed_added_terms {
            let col_ptr = self.fb.local(ValType::I32);
            self.fb.local_get(chunk_arg);
            self.fb.i32_load(8);
            if cidx > 0 {
                self.fb.i32_const((cidx * 20) as i32);
                self.fb.op(0x6A);
            }
            self.fb.local_set(col_ptr);
            let tick_off = if is_ch { 8 } else { 4 };
            let ticks_arr = self.fb.local(ValType::I32);
            self.fb.local_get(col_ptr);
            self.fb.i32_load(tick_off);
            self.fb.local_tee(ticks_arr);
            self.fb.i32_const(0);
            self.fb.op(0x47);
            self.push_if_void();
            let row_tick = self.fb.local(ValType::I32);
            self.fb.local_get(ticks_arr);
            self.fb.local_get(row_loc);
            self.fb.i32_const(4);
            self.fb.op(0x6C);
            self.fb.op(0x6A);
            self.fb.i32_load(0);
            self.fb.local_set(row_tick);

            let this_tick = self.fb.local(ValType::I32);
            self.fb.local_get(chunk_arg);
            self.fb.i32_load(28);
            self.fb.local_set(this_tick);

            self.fb.local_get(row_pass);
            self.fb.local_get(this_tick);
            self.fb.local_get(row_tick);
            self.fb.op(0x6B);
            self.fb.local_get(this_tick);
            self.fb.local_get(chunk_arg);
            self.fb.i32_load(24);
            self.fb.op(0x6B);
            self.fb.op(0x49);
            self.fb.op(0x71);
            self.fb.local_set(row_pass);
            self.pop_end();
        }

        if let Some(named_expr) = &chain.named_target
            && let Some(t) = chain.terms.iter().find(|t| t.comp_name == "EntityName")
            && let Some(cidx) = t.col_idx
        {
            self.fb.local_get(row_pass);
            self.push_if_void();
            let np = self.emit_query_elem_ptr(
                chain.query_idx,
                t.term_idx.unwrap_or(0),
                cidx,
                t.sparse || chain.relation_target.is_some(),
                false,
            )?;
            self.fb.local_get(np);
            self.fb.i32_const(0);
            self.fb.op(0x47);
            self.push_if_void();
            let tgt_loc = self.emit_eval_to_local(named_expr, &named_expr.ty())?;
            let tcap = match named_expr.ty() {
                MirType::InlineStr(c) => c,
                _ => 64,
            };
            self.emit_inline_str_eq(np, 64, tgt_loc, tcap);
            self.fb.local_set(row_pass);
            self.fb.else_();
            self.fb.i32_const(0);
            self.fb.local_set(row_pass);
            self.pop_end();
            self.pop_end();
        }

        if let Some(filt) = &chain.filter {
            self.fb.local_get(row_pass);
            self.push_if_void();
            self.eval_expr(filt)?;
            self.fb.local_set(row_pass);
            self.pop_end();
        }

        self.fb.local_get(row_pass);
        self.push_if_void();
        match &chain.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                // `return;` inside `.update`/`.for_each` exits only the current row's closure
                // body so match counting and remaining rows in the chunk still execute.
                let prev_exit = self.chunk_row_exit_depth;
                self.push_block_void();
                self.chunk_row_exit_depth = Some(self.ctrl_depth);
                let mark = self.locals.mark();
                let _ = self.emit_stmts(body)?;
                self.locals.restore(mark);
                self.chunk_row_exit_depth = prev_exit;
                self.pop_end();
                if let Some(soff) = sink_offset {
                    self.fb.local_get(ud_arg);
                    self.fb.local_get(ud_arg);
                    self.fb.i64_load(soff);
                    self.fb.i64_const(1);
                    self.fb.op(0x7C);
                    self.fb.i64_store(soff);
                }
            }
            MirSink::SpawnBatch { item, .. } => {
                self.emit_cmd_spawn(item)?;
            }
            MirSink::Despawn => {
                let ent = self.fb.local(ValType::I64);
                self.emit_read_query_entity(chain.query_idx)?;
                self.fb.local_set(ent);
                self.emit_cmd_despawn_local(ent)?;
            }
            MirSink::Trigger {
                event,
                payload,
                target,
            } => {
                let tv = target
                    .as_ref()
                    .map(|te| self.emit_eval_to_local(te, &MirType::Entity))
                    .transpose()?;
                self.emit_cmd_trigger_local(tv, event, payload)?;
            }
            MirSink::SendMsg { message, payload } => {
                self.emit_cmd_send_msg(message, payload)?;
            }
            MirSink::Reduce {
                init,
                acc_name,
                expr,
            } => {
                if let Some(soff) = sink_offset {
                    let ity = init.ty();
                    let cur_acc = self.fb.local(wasm_val_type(&ity));
                    self.emit_load_from_addr(ud_arg, soff, &ity);
                    self.fb.local_set(cur_acc);
                    let bind = if wasm_scalar_type(&ity).is_some() {
                        LocalBinding::Scalar {
                            local_idx: cur_acc,
                            ty: ity.clone(),
                        }
                    } else {
                        LocalBinding::PtrLocal { local_idx: cur_acc }
                    };
                    let mark = self.locals.mark();
                    self.locals.insert(acc_name.clone(), bind);
                    let next_l = self.emit_eval_for_type_to_local(expr, &ity)?;
                    self.emit_store_val(ud_arg, soff, &ity, next_l);
                    self.locals.restore(mark);
                }
            }
            MirSink::Count => {
                if let Some(soff) = sink_offset {
                    self.fb.local_get(ud_arg);
                    self.fb.local_get(ud_arg);
                    self.fb.i64_load(soff);
                    self.fb.i64_const(1);
                    self.fb.op(0x7C);
                    self.fb.i64_store(soff);
                }
            }
            MirSink::Any { expr } => {
                if let Some(soff) = sink_offset {
                    self.eval_expr(expr)?;
                    self.push_if_void();
                    self.fb.local_get(ud_arg);
                    self.fb.i32_const(1);
                    self.fb.i32_store8(soff);
                    self.fb.local_get(dirty_loc);
                    self.fb.i64_const(i64::MIN);
                    self.fb.op(0x84);
                    self.emit_return_now();
                    self.pop_end();
                }
            }
            MirSink::Single { result_ty } => {
                if let (Some(sc_off), Some(soff)) = (single_count_off, sink_offset)
                    && let MirType::Option(inner_ty) = result_ty
                {
                    let next_cnt = self.fb.local(ValType::I64);
                    self.fb.local_get(ud_arg);
                    self.fb.local_get(ud_arg);
                    self.fb.i64_load(sc_off);
                    self.fb.i64_const(1);
                    self.fb.op(0x7C); // i64.add
                    self.fb.local_tee(next_cnt);
                    self.fb.i64_store(sc_off);

                    self.fb.local_get(next_cnt);
                    self.fb.i64_const(1);
                    self.fb.op(0x51); // i64.eq
                    self.push_if_void();
                    self.emit_store_single_some(ud_arg, soff, inner_ty, chain)?;
                    self.fb.else_();
                    self.emit_store_option_none(ud_arg, soff, inner_ty);
                    self.fb.local_get(dirty_loc);
                    self.fb.i64_const(i64::MIN);
                    self.fb.op(0x84); // i64.or
                    self.emit_return_now();
                    self.pop_end();
                }
            }
        }
        self.pop_end();

        self.fb.local_get(row_loc);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(row_loc);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();

        self.fb.local_get(dirty_loc);
        Ok(())
    }

    fn emit_read_query_entity(&mut self, query_idx: u32) -> Result<(), KratuError> {
        let aq = *self
            .queries
            .get(&query_idx)
            .ok_or_else(|| KratuError::Codegen(format!("query `{query_idx}` not active")))?;
        match aq {
            ActiveQuery::Chunk {
                chunk_local,
                row_local,
                ..
            } => {
                let ents = self.fb.local(ValType::I32);
                self.fb.local_get(chunk_local);
                self.fb.i32_load(4);
                self.fb.local_tee(ents);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::I64);
                self.fb.i64_const(0);
                self.fb.else_();
                self.fb.local_get(ents);
                self.fb.local_get(row_local);
                self.fb.i32_const(8);
                self.fb.op(0x6C);
                self.fb.op(0x6A);
                self.fb.i64_load(0);
                self.pop_end();
            }
            ActiveQuery::Entity { target_local, .. } => {
                self.fb.local_get(target_local);
            }
        }
        Ok(())
    }

    // --- Expression Evaluation ---

    pub(crate) fn eval_expr(&mut self, expr: &MirExpr) -> Result<(), KratuError> {
        match expr {
            MirExpr::Literal(c) => self.eval_const(c, None),
            MirExpr::Local { name, ty } => {
                if *ty == MirType::Unit {
                    self.fb.i32_const(0);
                    return Ok(());
                }
                match self.locals.get(name).cloned() {
                    Some(LocalBinding::Scalar { local_idx, .. }) => self.fb.local_get(local_idx),
                    Some(LocalBinding::UserDataScalar {
                        ud_local,
                        offset,
                        ty: u_ty,
                    }) => self.emit_load_from_addr(ud_local, offset, &u_ty),
                    Some(LocalBinding::StackBuf { stack_off }) => {
                        self.fb.local_get(self.stack.sp_local);
                        self.fb.i32_const(stack_off as i32);
                        self.fb.op(0x6A);
                    }
                    Some(LocalBinding::PtrLocal { local_idx }) => self.fb.local_get(local_idx),
                    None => return Err(KratuError::Codegen(format!("unbound local `{name}`"))),
                }
            }
            MirExpr::StateHandle(state_name) => {
                let h_idx = self.data.handle_index(RESOLVE_KIND_STATE, state_name)?;
                self.emit_load_handle(h_idx);
            }
            MirExpr::QueryEntity(q_idx) => {
                self.emit_read_query_entity(*q_idx)?;
            }
            MirExpr::QueryColRead {
                query_idx,
                term_idx,
                col_idx,
                is_opt: _,
                sparse,
                ty,
            } => {
                let p =
                    self.emit_query_elem_ptr(*query_idx, *term_idx, *col_idx, *sparse, false)?;
                self.emit_safe_load_or_zero(p, ty);
            }
            MirExpr::QueryOptIsSome {
                query_idx,
                term_idx,
                col_idx,
                sparse,
            } => {
                let p =
                    self.emit_query_elem_ptr(*query_idx, *term_idx, *col_idx, *sparse, false)?;
                self.fb.local_get(p);
                self.fb.i32_const(0);
                self.fb.op(0x47);
            }
            MirExpr::ResRead { res_idx, ty } => {
                let p = self.emit_call_res_ptr(*res_idx)?;
                if matches!(ty, MirType::OpaqueResource(_)) {
                    self.fb.local_get(p);
                    self.fb.op(0xAD); // i64.extend_i32_u
                } else {
                    self.emit_safe_load_or_zero(p, ty);
                }
            }
            MirExpr::EventPayload(ty) => match self.event_payload.clone() {
                Some((ploc, _)) => self.emit_safe_load_or_zero(ploc, ty),
                None => self.emit_zero_val(ty),
            },
            MirExpr::EventTarget => match self.event_target_local {
                Some(tloc) => self.fb.local_get(tloc),
                None => self.fb.i64_const(0),
            },
            MirExpr::InState { state, variant } => {
                let ridx = self.in_state_map.get(state).copied().ok_or_else(|| {
                    KratuError::Codegen(format!("missing InState resource for `{state}`"))
                })?;
                let p = self.emit_call_res_ptr(ridx)?;
                self.fb.local_get(p);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::I32);
                self.fb.i32_const(0);
                self.fb.else_();
                self.fb.local_get(p);
                self.fb.i32_load(0);
                self.fb.i32_const(*variant as i32);
                self.fb.op(0x46);
                self.pop_end();
            }
            MirExpr::Field { base, offset, ty } => {
                let bp = self.emit_eval_to_local(base, &base.ty())?;
                self.emit_load_from_addr(bp, *offset, ty);
            }
            MirExpr::TaggedEnumLit {
                ty,
                size,
                discriminant,
                default_bytes,
                field_writes,
                ..
            } => {
                let (sz, al) = ty.layout();
                let sz = sz.max(*size);
                let off = self.alloc_stack(sz, al);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                if default_bytes.is_empty() {
                    self.emit_zero_mem(dst, sz);
                    self.fb.local_get(dst);
                    self.fb.i32_const(i32::from(*discriminant));
                    self.fb.i32_store8(0);
                } else {
                    self.emit_init_bytes_into(dst, sz, default_bytes);
                }
                for (foff, ex) in field_writes {
                    let fty = ex.ty();
                    let val_loc = self.emit_eval_for_type_to_local(ex, &fty)?;
                    self.emit_store_val(dst, *foff, &fty, val_loc);
                }
                self.fb.local_get(dst);
            }
            MirExpr::FrameTimeWrappedSecs { res_idx, period } => {
                let p_loc = self.fb.local(ValType::F32);
                self.eval_expr(period)?;
                self.fb.local_set(p_loc);
                let ptr_loc = self.emit_call_res_ptr(*res_idx)?;
                self.fb.local_get(ptr_loc);
                self.fb.op(0x45); // i32.eqz
                self.push_if_val(ValType::F32);
                self.fb.f32_const(0.0);
                self.fb.else_();
                let p64 = self.fb.local(ValType::F64);
                self.fb.local_get(p_loc);
                self.fb.op(0xBB); // f64.promote_f32
                self.fb.local_tee(p64);
                self.fb.f64_const(0.0);
                self.fb.op(0x64); // f64.gt
                self.fb.local_get(p64);
                self.fb.f64_const(f64::INFINITY);
                self.fb.op(0x63); // f64.lt
                self.fb.op(0x71); // i32.and
                self.push_if_val(ValType::F32);
                let el_loc = self.fb.local(ValType::F64);
                self.fb.local_get(ptr_loc);
                self.fb.f64_load(8);
                self.fb.local_tee(el_loc);
                self.fb.local_get(el_loc);
                self.fb.local_get(p64);
                self.fb.op(0xA3); // f64.div
                self.fb.op(0x9C); // f64.floor
                self.fb.local_get(p64);
                self.fb.op(0xA2); // f64.mul
                self.fb.op(0xA1); // f64.sub
                self.fb.op(0xB6); // f32.demote_f64
                self.fb.else_();
                self.fb.f32_const(0.0);
                self.pop_end();
                self.pop_end();
            }
            MirExpr::Index {
                base,
                index,
                elem_size,
                len,
                elem_ty,
            } => {
                let bp = self.emit_eval_to_local(base, &base.ty())?;
                let idx_loc = self.emit_eval_to_local(index, &index.ty())?;
                let clamped = self.emit_bounds_guard(idx_loc, &index.ty(), *len)?;
                if *len == 0 {
                    self.emit_zero_val(elem_ty);
                    return Ok(());
                }
                let addr = self.fb.local(ValType::I32);
                self.fb.local_get(bp);
                self.fb.local_get(clamped);
                self.fb.i32_const(*elem_size as i32);
                self.fb.op(0x6C);
                self.fb.op(0x6A);
                self.fb.local_set(addr);
                self.emit_load_from_addr(addr, 0, elem_ty);
            }
            MirExpr::Swizzle {
                base,
                indices,
                ty,
                src_lanes: _,
            } => {
                let bp = self.emit_eval_to_local(base, &base.ty())?;
                if indices.len() == 1 {
                    self.fb.local_get(bp);
                    self.fb.f32_load(u32::from(indices[0]) * 4);
                } else {
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    for (dst_i, &src_i) in indices.iter().enumerate() {
                        self.fb.local_get(dst);
                        self.fb.local_get(bp);
                        self.fb.f32_load(u32::from(src_i) * 4);
                        self.fb.f32_store((dst_i as u32) * 4);
                    }
                    self.fb.local_get(dst);
                }
            }
            MirExpr::Unary { op, expr, ty } => self.eval_unary(*op, expr, ty)?,
            MirExpr::Binary { op, lhs, rhs, ty } => self.eval_binary(*op, lhs, rhs, ty)?,
            MirExpr::Cast { expr, from, to } => self.eval_cast(expr, from, to)?,
            MirExpr::ConstructVec { elems, ty } => self.eval_construct_vec(ty, elems)?,
            MirExpr::ConstructMat { elems } => {
                let off = self.alloc_stack(64, 16);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                for (i, ex) in elems.iter().enumerate() {
                    let fl = self.emit_eval_to_local(ex, &MirType::F32)?;
                    self.fb.local_get(dst);
                    self.fb.local_get(fl);
                    self.fb.f32_store((i as u32) * 4);
                }
                self.fb.local_get(dst);
            }
            MirExpr::ConstructArray {
                elem_ty,
                elems,
                repeat,
            } => {
                let len = repeat.unwrap_or(elems.len() as u32);
                let (sz, al) = MirType::Array(Box::new(elem_ty.clone()), len).layout();
                let off = self.alloc_stack(sz.max(4), al);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                let esz = elem_ty.size();
                if let Some(rep) = repeat {
                    if let Some(first) = elems.first() {
                        let v = self.emit_eval_for_type_to_local(first, elem_ty)?;
                        if esz > 0 && *rep > 0 {
                            if *rep <= 8 {
                                for i in 0..*rep {
                                    self.emit_store_val(dst, i * esz, elem_ty, v);
                                }
                            } else {
                                let i_loc = self.fb.local(ValType::I32);
                                self.fb.i32_const(0);
                                self.fb.local_set(i_loc);
                                self.push_block_void();
                                self.push_loop_void();
                                self.fb.local_get(i_loc);
                                self.fb.i32_const(*rep as i32);
                                self.fb.op(0x4F); // i32.ge_u
                                self.fb.br_if(1);
                                let edst = self.fb.local(ValType::I32);
                                self.fb.local_get(dst);
                                self.fb.local_get(i_loc);
                                self.fb.i32_const(esz as i32);
                                self.fb.op(0x6C);
                                self.fb.op(0x6A);
                                self.fb.local_set(edst);
                                self.emit_store_val(edst, 0, elem_ty, v);
                                self.fb.local_get(i_loc);
                                self.fb.i32_const(1);
                                self.fb.op(0x6A);
                                self.fb.local_set(i_loc);
                                self.fb.br(0);
                                self.pop_end();
                                self.pop_end();
                            }
                        }
                    } else if sz > 0 {
                        self.emit_zero_mem(dst, sz);
                    }
                } else {
                    for (i, el) in elems.iter().enumerate() {
                        if esz == 0 {
                            self.eval_expr(el)?;
                            self.fb.drop_();
                        } else {
                            let v = self.emit_eval_for_type_to_local(el, elem_ty)?;
                            self.emit_store_val(dst, (i as u32) * esz, elem_ty, v);
                        }
                    }
                }
                self.fb.local_get(dst);
            }
            MirExpr::ConstructStruct {
                ty,
                default_bytes,
                field_writes,
            } => {
                let (size, align) = ty.layout();
                let off = self.alloc_stack(size.max(4), align);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.emit_init_bytes_into(dst, size, default_bytes);
                for (foff, fexpr) in field_writes {
                    let fty = field_type_at_offset(ty, *foff).unwrap_or_else(|| fexpr.ty());
                    let fv = self.emit_eval_for_type_to_local(fexpr, &fty)?;
                    self.emit_store_val(dst, *foff, &fty, fv);
                }
                self.fb.local_get(dst);
            }
            MirExpr::ConstructTuple { elems, ty } => {
                if let MirType::Tuple(elem_tys) = ty {
                    let (size, align, offsets) = MirType::tuple_layout(elem_tys);
                    let off = self.alloc_stack(size.max(4), align);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    self.emit_zero_mem(dst, size);
                    for (i, el) in elems.iter().enumerate() {
                        let ety = elem_tys.get(i).cloned().unwrap_or_else(|| el.ty());
                        if ety == MirType::Unit {
                            self.eval_expr(el)?;
                            self.fb.drop_();
                        } else if let Some(&eoff) = offsets.get(i) {
                            let v = self.emit_eval_for_type_to_local(el, &ety)?;
                            self.emit_store_val(dst, eoff, &ety, v);
                        }
                    }
                    self.fb.local_get(dst);
                } else {
                    self.fb.i32_const(0);
                }
            }
            MirExpr::OptionNone { inner_ty } => self.eval_option_none(inner_ty),
            MirExpr::OptionSome { inner_ty, expr } => {
                let inner_loc = self.emit_eval_for_type_to_local(expr, inner_ty)?;
                match MirType::option_niche_layout(inner_ty) {
                    OptionLayout::EntityNiche
                    | OptionLayout::BoolNiche
                    | OptionLayout::EnumNiche
                    | OptionLayout::TaggedEnumNiche { .. } => self.fb.local_get(inner_loc),
                    OptionLayout::PodTag {
                        size,
                        align,
                        value_offset,
                    } => {
                        let off = self.alloc_stack(size, align);
                        let dst = self.fb.local(ValType::I32);
                        self.fb.local_get(self.stack.sp_local);
                        self.fb.i32_const(off as i32);
                        self.fb.op(0x6A);
                        self.fb.local_set(dst);
                        self.emit_zero_mem(dst, size);
                        self.fb.local_get(dst);
                        self.fb.i32_const(1);
                        self.fb.i32_store8(0);
                        self.emit_store_val(dst, value_offset, inner_ty, inner_loc);
                        self.fb.local_get(dst);
                    }
                }
            }
            MirExpr::OptionMethod {
                kind,
                expr,
                default,
                inner_ty,
            } => self.eval_option_method(*kind, expr, default.as_deref(), inner_ty)?,
            MirExpr::InlineStrMethod { kind, expr, cap } => {
                let sp = self.emit_eval_to_local(expr, &expr.ty())?;
                let raw_len = self.fb.local(ValType::I32);
                self.fb.local_get(sp);
                self.fb.i32_load(0);
                self.fb.local_tee(raw_len);
                self.fb.i32_const(*cap as i32);
                self.fb.op(0x4B); // i32.gt_u
                self.push_if_val(ValType::I32);
                self.fb.i32_const(*cap as i32);
                self.fb.else_();
                self.fb.local_get(raw_len);
                self.pop_end();
                if *kind == InlineStrMethodKind::IsEmpty {
                    self.fb.i32_const(0);
                    self.fb.op(0x46);
                }
            }
            MirExpr::InputMethod {
                res_idx,
                kind,
                code,
            } => self.eval_input_method(*res_idx, *kind, *code)?,
            MirExpr::GlobalTransformMethod { kind, expr } => {
                self.eval_global_transform_method(*kind, expr)?;
            }
            MirExpr::MathIntrinsic { kind, args, ty } => {
                self.eval_math_intrinsic(*kind, args, ty)?;
            }
            MirExpr::ExternFnCall {
                path: _,
                symbol,
                params: _,
                ret,
                args,
                ..
            } => self.eval_extern_fn_call(symbol, args, ret)?,
            MirExpr::HelperFnCall { name, args, ret } => {
                let fn_idx = self
                    .mir
                    .helper_fns
                    .iter()
                    .position(|h| h.name == *name)
                    .ok_or_else(|| KratuError::Codegen(format!("unknown helper `{name}`")))?;
                let target_fn = self.helper_func_indices[fn_idx];
                let uses_out_ptr = *ret != MirType::Unit && wasm_scalar_type(ret).is_none();
                let out_ptr = if uses_out_ptr {
                    let (sz, al) = ret.layout();
                    let off = self.alloc_stack(sz.max(4), al);
                    let p = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(p);
                    Some(p)
                } else {
                    None
                };
                let param_tys: Vec<MirType> = self.mir.helper_fns[fn_idx]
                    .params
                    .iter()
                    .map(|(_, t)| t.clone())
                    .collect();
                let mut arg_locs = Vec::with_capacity(args.len());
                for (ai, a) in args.iter().enumerate() {
                    let expected = param_tys.get(ai).cloned().unwrap_or_else(|| a.ty());
                    arg_locs.push(self.emit_eval_for_type_to_local(a, &expected)?);
                }
                for al in arg_locs {
                    self.fb.local_get(al);
                }
                if let Some(p) = out_ptr {
                    self.fb.local_get(p);
                }
                self.emit_sync_fuel_to_slot();
                self.fb.local_get(self.fuel_ptr_local);
                self.fb.call(target_fn);
                self.emit_reload_fuel_from_slot();
                if let Some(p) = out_ptr {
                    self.fb.local_get(p);
                } else if *ret == MirType::Unit {
                    self.fb.i32_const(0);
                }
            }
            MirExpr::QueryExpr(q) => self.emit_query_chain(q, true)?,
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ty,
            } => self.eval_if_expr(
                cond,
                then_body,
                then_val.as_deref(),
                else_body,
                else_val.as_deref(),
                ty,
            )?,
            MirExpr::MatchExpr {
                scrutinee,
                scrutinee_ty,
                arms,
                ty,
            } => self.eval_match_expr(scrutinee, scrutinee_ty, arms, ty)?,
        }
        Ok(())
    }

    fn eval_input_method(
        &mut self,
        res_idx: u32,
        kind: InputMethodKind,
        code: u32,
    ) -> Result<(), KratuError> {
        let p = self.emit_call_res_ptr(res_idx)?;
        match kind {
            InputMethodKind::GamepadLeftStick | InputMethodKind::GamepadRightStick => {
                let off = if kind == InputMethodKind::GamepadLeftStick {
                    96u32
                } else {
                    104u32
                };
                let dst_off = self.alloc_stack(8, 4);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(dst_off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.fb.local_get(p);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_void();
                self.emit_zero_mem(dst, 8);
                self.fb.else_();
                self.fb.local_get(dst);
                self.fb.local_get(p);
                self.fb.i64_load(off);
                self.fb.i64_store(0);
                self.pop_end();
                self.fb.local_get(dst);
                return Ok(());
            }
            InputMethodKind::GamepadLeftTrigger | InputMethodKind::GamepadRightTrigger => {
                let off = if kind == InputMethodKind::GamepadLeftTrigger {
                    112u32
                } else {
                    116u32
                };
                self.fb.local_get(p);
                self.fb.i32_const(0);
                self.fb.op(0x46);
                self.push_if_val(ValType::F32);
                self.fb.f32_const(0.0);
                self.fb.else_();
                self.fb.local_get(p);
                self.fb.f32_load(off);
                self.pop_end();
                return Ok(());
            }
            _ => {}
        }
        self.fb.local_get(p);
        self.fb.i32_const(0);
        self.fb.op(0x46);
        self.push_if_val(ValType::I32);
        self.fb.i32_const(0);
        self.fb.else_();
        match kind {
            InputMethodKind::IsPressed | InputMethodKind::JustPressed => {
                let base_off = if kind == InputMethodKind::IsPressed {
                    0u32
                } else {
                    32
                };
                self.fb.local_get(p);
                self.fb.i64_load(base_off + (code / 64).min(3) * 8);
                self.fb.i64_const(i64::from(code % 64));
                self.fb.op(0x88); // i64.shr_u
                self.fb.i64_const(1);
                self.fb.op(0x83); // i64.and
                self.fb.i64_const(0);
                self.fb.op(0x52); // i64.ne
            }
            InputMethodKind::MousePressed => {
                self.fb.local_get(p);
                self.fb.i32_load(64);
                self.fb.i32_const((code & 31) as i32);
                self.fb.op(0x76); // i32.shr_u
                self.fb.i32_const(1);
                self.fb.op(0x71);
                self.fb.i32_const(0);
                self.fb.op(0x47);
            }
            InputMethodKind::GamepadPressed | InputMethodKind::GamepadJustPressed => {
                let off = if kind == InputMethodKind::GamepadPressed {
                    120u32
                } else {
                    124u32
                };
                self.fb.local_get(p);
                self.fb.i32_load(off);
                self.fb.i32_const((code & 31) as i32);
                self.fb.op(0x76); // i32.shr_u
                self.fb.i32_const(1);
                self.fb.op(0x71);
                self.fb.i32_const(0);
                self.fb.op(0x47);
            }
            _ => {
                self.fb.i32_const(0);
            }
        }
        self.pop_end();
        Ok(())
    }

    fn eval_extern_fn_call(
        &mut self,
        symbol: &str,
        args: &[MirExpr],
        ret: &MirType,
    ) -> Result<(), KratuError> {
        if symbol == HOST_SINF_SYM && args.len() == 1 {
            self.eval_expr(&args[0])?;
            self.fb.call(FN_HOST_SINF);
        } else if symbol == HOST_COSF_SYM && args.len() == 1 {
            self.eval_expr(&args[0])?;
            self.fb.call(FN_HOST_COSF);
        } else if symbol == HOST_QUAT_FROM_EULER_SYM && (args.len() == 1 || args.len() == 3) {
            let off = self.alloc_stack(16, 16);
            let dst = self.fb.local(ValType::I32);
            self.fb.local_get(self.stack.sp_local);
            self.fb.i32_const(off as i32);
            self.fb.op(0x6A);
            self.fb.local_set(dst);
            if args.len() == 1 {
                let vp = self.emit_eval_to_local(&args[0], &MirType::Vec3)?;
                for lane in 0..3u32 {
                    self.fb.local_get(vp);
                    self.fb.f32_load(lane * 4);
                }
            } else {
                let x = self.emit_eval_to_local(&args[0], &MirType::F32)?;
                let y = self.emit_eval_to_local(&args[1], &MirType::F32)?;
                let z = self.emit_eval_to_local(&args[2], &MirType::F32)?;
                self.fb.local_get(x);
                self.fb.local_get(y);
                self.fb.local_get(z);
            }
            self.fb.local_get(dst);
            self.fb.call(FN_HOST_QUAT_FROM_EULER);
            self.fb.local_get(dst);
        } else {
            let mod_name = self.mir.name.clone();
            let msg = format!("extern fn `{symbol}` unavailable on wasm32 without host table");
            self.emit_log_static(LOG_LEVEL_ERROR, &mod_name, &msg);
            self.emit_zero_val(ret);
        }
        Ok(())
    }

    fn emit_safe_load_or_zero(&mut self, ptr_local: u32, ty: &MirType) {
        if *ty == MirType::Unit {
            self.fb.i32_const(0);
            return;
        }
        self.fb.local_get(ptr_local);
        self.fb.i32_const(0);
        self.fb.op(0x46);
        self.push_if_val(wasm_val_type(ty));
        self.emit_zero_val(ty);
        self.fb.else_();
        self.emit_load_from_addr(ptr_local, 0, ty);
        self.pop_end();
    }

    fn eval_const(&mut self, c: &MirConst, target_str_cap: Option<u32>) {
        match c {
            MirConst::Unit => self.fb.i32_const(0),
            MirConst::Bool(b) => self.fb.i32_const(i32::from(*b)),
            MirConst::U8(v) => self.fb.i32_const(i32::from(*v)),
            MirConst::I8(v) => self.fb.i32_const(i32::from(*v)),
            MirConst::U16(v) => self.fb.i32_const(i32::from(*v)),
            MirConst::I16(v) => self.fb.i32_const(i32::from(*v)),
            MirConst::U32(v) => self.fb.i32_const(*v as i32),
            MirConst::I32(v) => self.fb.i32_const(*v),
            MirConst::U64(v) => self.fb.i64_const(*v as i64),
            MirConst::I64(v) => self.fb.i64_const(*v),
            MirConst::Usize(v) => self.fb.i64_const(*v as i64),
            MirConst::EntityPlaceholder => self.fb.i64_const(0),
            MirConst::F32(v) => self.fb.f32_const(*v),
            MirConst::F64(v) => self.fb.f64_const(*v),
            MirConst::EnumVariant { discriminant, .. } => {
                self.fb.i32_const(i32::from(*discriminant))
            }
            MirConst::Vec2(arr) => self.alloc_const_floats(arr, 4),
            MirConst::Vec3(arr) => self.alloc_const_floats(arr, 4),
            MirConst::Vec4(arr) | MirConst::Quat(arr) => self.alloc_const_floats(arr, 16),
            MirConst::Mat4(arr) => self.alloc_const_floats(arr, 16),
            MirConst::Str(s) => {
                let cap = target_str_cap.unwrap_or_else(|| align_up(s.len().max(4) as u32, 4));
                let off = self.alloc_stack(4 + cap, 4);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.emit_write_str_literal(dst, s, cap);
                self.fb.local_get(dst);
            }
        }
    }

    fn alloc_const_floats(&mut self, arr: &[f32], align: u32) {
        let off = self.alloc_stack((arr.len() * 4) as u32, align);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);
        for (i, &f) in arr.iter().enumerate() {
            self.fb.local_get(dst);
            self.fb.f32_const(f);
            self.fb.f32_store((i as u32) * 4);
        }
        self.fb.local_get(dst);
    }

    fn emit_write_str_literal(&mut self, dst: u32, s: &str, cap: u32) {
        let end = truncate_utf8_len(s.as_bytes(), cap as usize);
        self.emit_zero_mem(dst, 4 + cap);
        self.fb.local_get(dst);
        self.fb.i32_const(end as i32);
        self.fb.i32_store(0);
        if end > 0 {
            let (soff, _) = self.data.str_pool.intern(&s[..end]);
            let src = self.fb.local(ValType::I32);
            self.emit_str_addr(soff);
            self.fb.local_set(src);
            let dpay = self.fb.local(ValType::I32);
            self.fb.local_get(dst);
            self.fb.i32_const(4);
            self.fb.op(0x6A);
            self.fb.local_set(dpay);
            self.emit_copy_mem(dpay, src, end as u32);
        }
    }

    fn emit_init_bytes_into(&mut self, dst_local: u32, size: u32, default_bytes: &[u8]) {
        if size == 0 {
            return;
        }
        if default_bytes.is_empty() {
            self.emit_zero_mem(dst_local, size);
            return;
        }
        self.emit_zero_mem(dst_local, size);
        let copy_len = (default_bytes.len() as u32).min(size);
        if let (Some(defaults_off), Some(&slice_off)) = (
            self.data.defaults_off,
            self.data.default_slices.get(default_bytes),
        ) {
            let src = self.fb.local(ValType::I32);
            self.fb.global_get(GLOBAL_MEMORY_BASE);
            self.fb.i32_const((defaults_off + slice_off) as i32);
            self.fb.op(0x6A);
            self.fb.local_set(src);
            self.emit_copy_mem(dst_local, src, copy_len);
        } else {
            for (i, &b) in default_bytes[..copy_len as usize].iter().enumerate() {
                self.fb.local_get(dst_local);
                self.fb.i32_const(i32::from(b));
                self.fb.i32_store8(i as u32);
            }
        }
    }

    // --- Vector, Quat, Mat4 & Arithmetic ---

    fn eval_construct_vec(&mut self, ty: &MirType, elems: &[MirExpr]) -> Result<(), KratuError> {
        let (sz, al) = ty.layout();
        let off = self.alloc_stack(sz, al);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);
        for (i, ex) in elems.iter().enumerate() {
            let fl = self.emit_eval_to_local(ex, &MirType::F32)?;
            self.fb.local_get(dst);
            self.fb.local_get(fl);
            self.fb.f32_store((i as u32) * 4);
        }
        self.fb.local_get(dst);
        Ok(())
    }

    fn emit_canonicalize_int(&mut self, ty: &MirType) {
        match ty {
            MirType::I8 => {
                self.fb.i32_const(24);
                self.fb.op(0x74); // i32.shl
                self.fb.i32_const(24);
                self.fb.op(0x75); // i32.shr_s
            }
            MirType::U8 | MirType::Enum { .. } => {
                self.fb.i32_const(0xFF);
                self.fb.op(0x71); // i32.and
            }
            MirType::I16 => {
                self.fb.i32_const(16);
                self.fb.op(0x74); // i32.shl
                self.fb.i32_const(16);
                self.fb.op(0x75); // i32.shr_s
            }
            MirType::U16 => {
                self.fb.i32_const(0xFFFF);
                self.fb.op(0x71); // i32.and
            }
            _ => {}
        }
    }

    fn emit_clamp_i32_range(&mut self, lo: i32, hi: i32, signed: bool) {
        let v = self.fb.local(ValType::I32);
        self.fb.local_set(v);
        if signed {
            self.fb.local_get(v);
            self.fb.i32_const(lo);
            self.fb.op(0x48); // i32.lt_s
            self.push_if_val(ValType::I32);
            self.fb.i32_const(lo);
            self.fb.else_();
            self.fb.local_get(v);
            self.fb.i32_const(hi);
            self.fb.op(0x4A); // i32.gt_s
            self.push_if_val(ValType::I32);
            self.fb.i32_const(hi);
            self.fb.else_();
            self.fb.local_get(v);
            self.pop_end();
            self.pop_end();
        } else {
            self.fb.local_get(v);
            self.fb.i32_const(hi);
            self.fb.op(0x4B); // i32.gt_u
            self.push_if_val(ValType::I32);
            self.fb.i32_const(hi);
            self.fb.else_();
            self.fb.local_get(v);
            self.pop_end();
        }
    }

    fn eval_unary(&mut self, op: UnaryOp, expr: &MirExpr, ty: &MirType) -> Result<(), KratuError> {
        match op {
            UnaryOp::Neg => {
                if ty.is_float() {
                    self.eval_expr(expr)?;
                    self.fb.op(if *ty == MirType::F64 { 0x9A } else { 0x8C });
                } else if ty.is_int() {
                    let v = self.emit_eval_to_local(expr, ty)?;
                    if wasm_val_type(ty) == ValType::I64 {
                        self.fb.i64_const(0);
                        self.fb.local_get(v);
                        self.fb.op(0x7D);
                    } else {
                        self.fb.i32_const(0);
                        self.fb.local_get(v);
                        self.fb.op(0x6B);
                        self.emit_canonicalize_int(ty);
                    }
                } else if let Some(lanes) = vec_lanes(ty) {
                    let vp = self.emit_eval_to_local(expr, ty)?;
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    for i in 0..lanes {
                        self.fb.local_get(dst);
                        self.fb.local_get(vp);
                        self.fb.f32_load(i * 4);
                        self.fb.op(0x8C);
                        self.fb.f32_store(i * 4);
                    }
                    self.fb.local_get(dst);
                } else {
                    return Err(KratuError::Codegen(format!("unsupported Neg on {ty:?}")));
                }
            }
            UnaryOp::Not => {
                self.eval_expr(expr)?;
                self.fb.op(0x45);
            }
            UnaryOp::BitNot => {
                let v = self.emit_eval_to_local(expr, ty)?;
                if wasm_val_type(ty) == ValType::I64 {
                    self.fb.local_get(v);
                    self.fb.i64_const(-1);
                    self.fb.op(0x85);
                } else {
                    self.fb.local_get(v);
                    self.fb.i32_const(-1);
                    self.fb.op(0x73);
                    self.emit_canonicalize_int(ty);
                }
            }
        }
        Ok(())
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        lhs: &MirExpr,
        rhs: &MirExpr,
        ty: &MirType,
    ) -> Result<(), KratuError> {
        if op == BinOp::And {
            self.eval_expr(lhs)?;
            self.push_if_val(ValType::I32);
            self.eval_expr(rhs)?;
            self.fb.else_();
            self.fb.i32_const(0);
            self.pop_end();
            return Ok(());
        }
        if op == BinOp::Or {
            self.eval_expr(lhs)?;
            self.push_if_val(ValType::I32);
            self.fb.i32_const(1);
            self.fb.else_();
            self.eval_expr(rhs)?;
            self.pop_end();
            return Ok(());
        }

        let (mut lty, mut rty) = (lhs.ty(), rhs.ty());
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            let l_opt_col = matches!(lhs, MirExpr::QueryColRead { is_opt: true, .. });
            let r_opt_col = matches!(rhs, MirExpr::QueryColRead { is_opt: true, .. });
            if l_opt_col && (r_opt_col || matches!(rty, MirType::Option(_))) {
                lty = MirType::Option(Box::new(lty));
            }
            if r_opt_col && (l_opt_col || matches!(lty, MirType::Option(_))) {
                rty = MirType::Option(Box::new(rty));
            }
        }
        if vec_lanes(ty).is_some() {
            if op == BinOp::Mul {
                match (&lty, &rty) {
                    (MirType::Quat, MirType::Quat) => {
                        let q1 = self.emit_eval_to_local(lhs, &lty)?;
                        let q2 = self.emit_eval_to_local(rhs, &rty)?;
                        self.emit_quat_mul(q1, q2);
                        return Ok(());
                    }
                    (MirType::Quat, MirType::Vec3) => {
                        let q = self.emit_eval_to_local(lhs, &lty)?;
                        let v = self.emit_eval_to_local(rhs, &rty)?;
                        self.emit_quat_mul_vec3(q, v);
                        return Ok(());
                    }
                    (MirType::Mat4, MirType::Vec4) => {
                        let m = self.emit_eval_to_local(lhs, &lty)?;
                        let v = self.emit_eval_to_local(rhs, &rty)?;
                        self.emit_mat4_mul_vec4(m, v);
                        return Ok(());
                    }
                    _ => {}
                }
            }
            let lv = self.emit_eval_to_local(lhs, &lty)?;
            let rv = self.emit_eval_to_local(rhs, &rty)?;
            let dst = self.emit_vec_binop_mem(op, &lty, lv, &rty, rv)?;
            self.fb.local_get(dst);
            return Ok(());
        }
        if matches!(op, BinOp::Eq | BinOp::Ne)
            && let Some(lanes) = vec_lanes(&lty).or_else(|| vec_lanes(&rty))
        {
            let lv = self.emit_eval_to_local(lhs, &lty)?;
            let rv = self.emit_eval_to_local(rhs, &rty)?;
            let acc = self.fb.local(ValType::I32);
            self.fb.i32_const(1);
            self.fb.local_set(acc);
            for i in 0..lanes {
                self.fb.local_get(acc);
                self.fb.local_get(lv);
                self.fb.f32_load(i * 4);
                self.fb.local_get(rv);
                self.fb.f32_load(i * 4);
                self.fb.op(0x5B);
                self.fb.op(0x71);
                self.fb.local_set(acc);
            }
            self.fb.local_get(acc);
            if op == BinOp::Ne {
                self.fb.op(0x45);
            }
            return Ok(());
        }
        let lv = self.emit_eval_for_type_to_local(lhs, &lty)?;
        let rv = self.emit_eval_for_type_to_local(rhs, &rty)?;
        self.apply_binary_locals(op, &lty, lv, &rty, rv, ty)
    }

    fn emit_compound_binop(
        &mut self,
        op: AssignOp,
        lty: &MirType,
        lv: u32,
        rty: &MirType,
        rv: u32,
    ) -> Result<(), KratuError> {
        self.apply_binary_locals(assign_to_binop(op), lty, lv, rty, rv, lty)
    }

    fn apply_binary_locals(
        &mut self,
        op: BinOp,
        lty: &MirType,
        lv: u32,
        rty: &MirType,
        rv: u32,
        _out_ty: &MirType,
    ) -> Result<(), KratuError> {
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            if let Some(lanes) = vec_lanes(lty).or_else(|| vec_lanes(rty)) {
                let acc = self.fb.local(ValType::I32);
                self.fb.i32_const(1);
                self.fb.local_set(acc);
                for i in 0..lanes {
                    self.fb.local_get(acc);
                    self.fb.local_get(lv);
                    self.fb.f32_load(i * 4);
                    self.fb.local_get(rv);
                    self.fb.f32_load(i * 4);
                    self.fb.op(0x5B);
                    self.fb.op(0x71);
                    self.fb.local_set(acc);
                }
                self.fb.local_get(acc);
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
            if let MirType::InlineStr(a_cap) = lty {
                let b_cap = match rty {
                    MirType::InlineStr(c) => *c,
                    _ => *a_cap,
                };
                self.emit_inline_str_eq(lv, *a_cap, rv, b_cap);
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
            if let MirType::Option(inner) = lty
                && let OptionLayout::PodTag {
                    size, value_offset, ..
                } = MirType::option_niche_layout(inner)
            {
                self.emit_pod_bytes_eq(lv, rv, size, Some(value_offset));
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
            if let (MirType::Tuple(ltys), MirType::Tuple(rtys)) = (lty, rty) {
                let (_, _, loffs) = MirType::tuple_layout(ltys);
                let (_, _, roffs) = MirType::tuple_layout(rtys);
                let eq_loc = self.fb.local(ValType::I32);
                self.fb.i32_const(1);
                self.fb.local_set(eq_loc);
                for (i, (et_l, et_r)) in ltys.iter().zip(rtys.iter()).enumerate() {
                    if *et_l == MirType::Unit {
                        continue;
                    }
                    let lv_e = self.fb.local(wasm_val_type(et_l));
                    self.emit_load_from_addr(lv, loffs[i], et_l);
                    self.fb.local_set(lv_e);
                    let rv_e = self.fb.local(wasm_val_type(et_r));
                    self.emit_load_from_addr(rv, roffs[i], et_r);
                    self.fb.local_set(rv_e);
                    self.apply_binary_locals(BinOp::Eq, et_l, lv_e, et_r, rv_e, &MirType::Bool)?;
                    self.fb.local_get(eq_loc);
                    self.fb.op(0x71);
                    self.fb.local_set(eq_loc);
                }
                self.fb.local_get(eq_loc);
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
            if let MirType::TaggedEnum { variants, .. } = lty {
                self.emit_tagged_enum_eq(lv, rv, variants)?;
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
            if let MirType::Option(inner) = lty
                && matches!(
                    MirType::option_niche_layout(inner),
                    OptionLayout::TaggedEnumNiche { .. }
                )
                && let MirType::TaggedEnum { variants, .. } = inner.as_ref()
            {
                self.emit_tagged_enum_eq(lv, rv, variants)?;
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
            if matches!(lty, MirType::Struct { .. } | MirType::Array(_, _)) {
                self.emit_pod_bytes_eq(lv, rv, lty.size(), None);
                if op == BinOp::Ne {
                    self.fb.op(0x45);
                }
                return Ok(());
            }
        }
        let vty = wasm_val_type(lty);
        if lty.is_float() {
            let is_f64 = vty == ValType::F64;
            if op == BinOp::Rem {
                self.fb.local_get(rv);
                self.fb.f64_const(0.0);
                if !is_f64 {
                    self.fb.op(0xB6);
                }
                self.fb.op(if is_f64 { 0x61 } else { 0x5B });
                self.push_if_val(vty);
                if is_f64 {
                    self.fb.f64_const(0.0);
                } else {
                    self.fb.f32_const(0.0);
                }
                self.fb.else_();
                self.fb.local_get(lv);
                self.fb.local_get(lv);
                self.fb.local_get(rv);
                self.fb.op(if is_f64 { 0xA3 } else { 0x95 }); // div
                self.fb.op_fc(if is_f64 { 6 } else { 4 }); // i64.trunc_sat
                self.fb.op(if is_f64 { 0xB9 } else { 0xB4 }); // convert_i64_s
                self.fb.local_get(rv);
                self.fb.op(if is_f64 { 0xA2 } else { 0x94 }); // mul
                self.fb.op(if is_f64 { 0xA1 } else { 0x93 }); // sub
                self.pop_end();
                return Ok(());
            }
            self.fb.local_get(lv);
            self.fb.local_get(rv);
            let code = match (op, is_f64) {
                (BinOp::Add, false) => 0x92,
                (BinOp::Sub, false) => 0x93,
                (BinOp::Mul, false) => 0x94,
                (BinOp::Div, false) => 0x95,
                (BinOp::Eq, false) => 0x5B,
                (BinOp::Ne, false) => 0x5C,
                (BinOp::Lt, false) => 0x5D,
                (BinOp::Gt, false) => 0x5E,
                (BinOp::Le, false) => 0x5F,
                (BinOp::Ge, false) => 0x60,
                (BinOp::Add, true) => 0xA0,
                (BinOp::Sub, true) => 0xA1,
                (BinOp::Mul, true) => 0xA2,
                (BinOp::Div, true) => 0xA3,
                (BinOp::Eq, true) => 0x61,
                (BinOp::Ne, true) => 0x62,
                (BinOp::Lt, true) => 0x63,
                (BinOp::Gt, true) => 0x64,
                (BinOp::Le, true) => 0x65,
                (BinOp::Ge, true) => 0x66,
                _ => return Err(KratuError::Codegen(format!("invalid float binop {op:?}"))),
            };
            self.fb.op(code);
            return Ok(());
        }

        let is64 = vty == ValType::I64;
        let signed = lty.is_signed_int();
        if matches!(op, BinOp::Div | BinOp::Rem) {
            self.fb.local_get(rv);
            self.fb.op(if is64 { 0x50 } else { 0x45 });
            self.push_if_val(vty);
            let mod_name = self.mir.name.clone();
            let msg = if op == BinOp::Div {
                "integer division by zero"
            } else {
                "integer remainder by zero"
            };
            self.emit_log_static(LOG_LEVEL_FAULT, &mod_name, msg);
            if is64 {
                self.fb.i64_const(0);
            } else {
                self.fb.i32_const(0);
            }
            self.fb.else_();
            if signed {
                // Guard T::MIN / -1 overflow across i8/i16/i32/i64.
                let min_val = match lty {
                    MirType::I8 => i64::from(i8::MIN),
                    MirType::I16 => i64::from(i16::MIN),
                    MirType::I32 => i64::from(i32::MIN),
                    _ => i64::MIN,
                };
                let min_cmp = self.fb.local(ValType::I32);
                self.fb.local_get(lv);
                if is64 {
                    self.fb.i64_const(min_val);
                    self.fb.op(0x51);
                    self.fb.local_get(rv);
                    self.fb.i64_const(-1);
                    self.fb.op(0x51);
                } else {
                    self.fb.i32_const(min_val as i32);
                    self.fb.op(0x46);
                    self.fb.local_get(rv);
                    self.fb.i32_const(-1);
                    self.fb.op(0x46);
                }
                self.fb.op(0x71);
                self.fb.local_tee(min_cmp);
                self.push_if_val(vty);
                if op == BinOp::Div {
                    if is64 {
                        self.fb.i64_const(min_val);
                    } else {
                        self.fb.i32_const(min_val as i32);
                    }
                } else if is64 {
                    self.fb.i64_const(0);
                } else {
                    self.fb.i32_const(0);
                }
                self.fb.else_();
                self.fb.local_get(lv);
                self.fb.local_get(rv);
                self.fb.op(match (op, is64) {
                    (BinOp::Div, false) => 0x6D,
                    (BinOp::Div, true) => 0x7F,
                    (BinOp::Rem, false) => 0x6F,
                    _ => 0x81,
                });
                self.pop_end();
            } else {
                self.fb.local_get(lv);
                self.fb.local_get(rv);
                self.fb.op(match (op, is64) {
                    (BinOp::Div, false) => 0x6E,
                    (BinOp::Div, true) => 0x80,
                    (BinOp::Rem, false) => 0x70,
                    _ => 0x82,
                });
            }
            self.pop_end();
            return Ok(());
        }

        if matches!(op, BinOp::Shl | BinOp::Shr) {
            let mask = match lty {
                MirType::I8 | MirType::U8 => 7i64,
                MirType::I16 | MirType::U16 => 15,
                MirType::I32 | MirType::U32 => 31,
                MirType::I64 | MirType::U64 | MirType::Usize => 63,
                _ => 31,
            };
            let r_vty = wasm_val_type(rty);
            self.fb.local_get(lv);
            self.fb.local_get(rv);
            if is64 {
                if r_vty != ValType::I64 {
                    self.fb.op(0xAD); // i64.extend_i32_u
                }
                self.fb.i64_const(mask);
                self.fb.op(0x83); // i64.and
                self.fb.op(match (op, signed) {
                    (BinOp::Shl, _) => 0x86,
                    (BinOp::Shr, true) => 0x87,
                    (BinOp::Shr, false) => 0x88,
                    _ => 0x86,
                });
            } else {
                if r_vty == ValType::I64 {
                    self.fb.op(0xA7); // i32.wrap_i64
                }
                self.fb.i32_const(mask as i32);
                self.fb.op(0x71); // i32.and
                self.fb.op(match (op, signed) {
                    (BinOp::Shl, _) => 0x74,
                    (BinOp::Shr, true) => 0x75,
                    (BinOp::Shr, false) => 0x76,
                    _ => 0x74,
                });
                if op == BinOp::Shl {
                    self.emit_canonicalize_int(lty);
                }
            }
            return Ok(());
        }

        self.fb.local_get(lv);
        self.fb.local_get(rv);
        let code = match (op, is64, signed) {
            (BinOp::Add, false, _) => 0x6A,
            (BinOp::Sub, false, _) => 0x6B,
            (BinOp::Mul, false, _) => 0x6C,
            (BinOp::BitAnd, false, _) => 0x71,
            (BinOp::BitOr, false, _) => 0x72,
            (BinOp::BitXor, false, _) => 0x73,
            (BinOp::Eq, false, _) => 0x46,
            (BinOp::Ne, false, _) => 0x47,
            (BinOp::Lt, false, true) => 0x48,
            (BinOp::Lt, false, false) => 0x49,
            (BinOp::Gt, false, true) => 0x4A,
            (BinOp::Gt, false, false) => 0x4B,
            (BinOp::Le, false, true) => 0x4C,
            (BinOp::Le, false, false) => 0x4D,
            (BinOp::Ge, false, true) => 0x4E,
            (BinOp::Ge, false, false) => 0x4F,
            (BinOp::Add, true, _) => 0x7C,
            (BinOp::Sub, true, _) => 0x7D,
            (BinOp::Mul, true, _) => 0x7E,
            (BinOp::BitAnd, true, _) => 0x83,
            (BinOp::BitOr, true, _) => 0x84,
            (BinOp::BitXor, true, _) => 0x85,
            (BinOp::Eq, true, _) => 0x51,
            (BinOp::Ne, true, _) => 0x52,
            (BinOp::Lt, true, true) => 0x53,
            (BinOp::Lt, true, false) => 0x54,
            (BinOp::Gt, true, true) => 0x55,
            (BinOp::Gt, true, false) => 0x56,
            (BinOp::Le, true, true) => 0x57,
            (BinOp::Le, true, false) => 0x58,
            (BinOp::Ge, true, true) => 0x59,
            (BinOp::Ge, true, false) => 0x5A,
            _ => return Err(KratuError::Codegen(format!("unsupported int op {op:?}"))),
        };
        self.fb.op(code);
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) {
            self.emit_canonicalize_int(lty);
        }
        Ok(())
    }

    fn emit_vec_binop_mem(
        &mut self,
        op: BinOp,
        lty: &MirType,
        lv: u32,
        rty: &MirType,
        rv: u32,
    ) -> Result<u32, KratuError> {
        let out_ty = if vec_lanes(lty).is_some() { lty } else { rty };
        let lanes = vec_lanes(out_ty).unwrap_or(4);
        let (sz, al) = out_ty.layout();
        let off = self.alloc_stack(sz, al);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);

        let opcode = match op {
            BinOp::Add => 0x92,
            BinOp::Sub => 0x93,
            BinOp::Mul => 0x94,
            BinOp::Div => 0x95,
            _ => return Err(KratuError::Codegen(format!("invalid vec op {op:?}"))),
        };
        for i in 0..lanes {
            self.fb.local_get(dst);
            if vec_lanes(lty).is_some() {
                self.fb.local_get(lv);
                self.fb.f32_load(i * 4);
            } else {
                self.fb.local_get(lv);
            }
            if vec_lanes(rty).is_some() {
                self.fb.local_get(rv);
                self.fb.f32_load(i * 4);
            } else {
                self.fb.local_get(rv);
            }
            self.fb.op(opcode);
            self.fb.f32_store(i * 4);
        }
        Ok(dst)
    }

    fn emit_quat_mul(&mut self, q1: u32, q2: u32) {
        let off = self.alloc_stack(16, 16);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);
        let load = |s: &mut Self, p: u32, lane: u32| {
            s.fb.local_get(p);
            s.fb.f32_load(lane * 4);
        };
        self.fb.local_get(dst);
        load(self, q1, 3);
        load(self, q2, 0);
        self.fb.op(0x94);
        load(self, q1, 0);
        load(self, q2, 3);
        self.fb.op(0x94);
        self.fb.op(0x92);
        load(self, q1, 1);
        load(self, q2, 2);
        self.fb.op(0x94);
        self.fb.op(0x92);
        load(self, q1, 2);
        load(self, q2, 1);
        self.fb.op(0x94);
        self.fb.op(0x93);
        self.fb.f32_store(0);

        self.fb.local_get(dst);
        load(self, q1, 3);
        load(self, q2, 1);
        self.fb.op(0x94);
        load(self, q1, 0);
        load(self, q2, 2);
        self.fb.op(0x94);
        self.fb.op(0x93);
        load(self, q1, 1);
        load(self, q2, 3);
        self.fb.op(0x94);
        self.fb.op(0x92);
        load(self, q1, 2);
        load(self, q2, 0);
        self.fb.op(0x94);
        self.fb.op(0x92);
        self.fb.f32_store(4);

        self.fb.local_get(dst);
        load(self, q1, 3);
        load(self, q2, 2);
        self.fb.op(0x94);
        load(self, q1, 0);
        load(self, q2, 1);
        self.fb.op(0x94);
        self.fb.op(0x92);
        load(self, q1, 1);
        load(self, q2, 0);
        self.fb.op(0x94);
        self.fb.op(0x93);
        load(self, q1, 2);
        load(self, q2, 3);
        self.fb.op(0x94);
        self.fb.op(0x92);
        self.fb.f32_store(8);

        self.fb.local_get(dst);
        load(self, q1, 3);
        load(self, q2, 3);
        self.fb.op(0x94);
        load(self, q1, 0);
        load(self, q2, 0);
        self.fb.op(0x94);
        self.fb.op(0x93);
        load(self, q1, 1);
        load(self, q2, 1);
        self.fb.op(0x94);
        self.fb.op(0x93);
        load(self, q1, 2);
        load(self, q2, 2);
        self.fb.op(0x94);
        self.fb.op(0x93);
        self.fb.f32_store(12);
        self.fb.local_get(dst);
    }

    fn emit_quat_mul_vec3(&mut self, q: u32, v: u32) {
        let t_off = self.alloc_stack(12, 4);
        let t_loc = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(t_off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(t_loc);
        self.emit_cross3_into(t_loc, q, v);
        for i in 0..3 {
            self.fb.local_get(t_loc);
            self.fb.local_get(t_loc);
            self.fb.f32_load(i * 4);
            self.fb.f32_const(2.0);
            self.fb.op(0x94);
            self.fb.f32_store(i * 4);
        }
        let c2_off = self.alloc_stack(12, 4);
        let c2_loc = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(c2_off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(c2_loc);
        self.emit_cross3_into(c2_loc, q, t_loc);

        let dst_off = self.alloc_stack(12, 4);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(dst_off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);
        for i in 0..3 {
            self.fb.local_get(dst);
            self.fb.local_get(v);
            self.fb.f32_load(i * 4);
            self.fb.local_get(q);
            self.fb.f32_load(12);
            self.fb.local_get(t_loc);
            self.fb.f32_load(i * 4);
            self.fb.op(0x94);
            self.fb.op(0x92);
            self.fb.local_get(c2_loc);
            self.fb.f32_load(i * 4);
            self.fb.op(0x92);
            self.fb.f32_store(i * 4);
        }
        self.fb.local_get(dst);
    }

    fn emit_cross3_into(&mut self, dst: u32, a: u32, b: u32) {
        let triples = [(1u32, 2u32, 0u32), (2, 0, 1), (0, 1, 2)];
        for (i0, i1, out_i) in triples {
            self.fb.local_get(dst);
            self.fb.local_get(a);
            self.fb.f32_load(i0 * 4);
            self.fb.local_get(b);
            self.fb.f32_load(i1 * 4);
            self.fb.op(0x94);
            self.fb.local_get(a);
            self.fb.f32_load(i1 * 4);
            self.fb.local_get(b);
            self.fb.f32_load(i0 * 4);
            self.fb.op(0x94);
            self.fb.op(0x93);
            self.fb.f32_store(out_i * 4);
        }
    }

    fn emit_mat4_mul_vec4(&mut self, m: u32, v: u32) {
        let off = self.alloc_stack(16, 16);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);
        for row in 0..4u32 {
            self.fb.local_get(dst);
            for col in 0..4u32 {
                self.fb.local_get(m);
                self.fb.f32_load((col * 4 + row) * 4);
                self.fb.local_get(v);
                self.fb.f32_load(col * 4);
                self.fb.op(0x94);
                if col > 0 {
                    self.fb.op(0x92);
                }
            }
            self.fb.f32_store(row * 4);
        }
        self.fb.local_get(dst);
    }

    fn eval_cast(
        &mut self,
        expr: &MirExpr,
        from: &MirType,
        to: &MirType,
    ) -> Result<(), KratuError> {
        self.eval_expr(expr)?;
        if from == to {
            return Ok(());
        }
        let fv = wasm_val_type(from);
        let tv = wasm_val_type(to);
        if *to == MirType::Bool {
            if from.is_float() {
                if *from == MirType::F64 {
                    self.fb.f64_const(0.0);
                    self.fb.op(0x62); // f64.ne
                } else {
                    self.fb.f32_const(0.0);
                    self.fb.op(0x5C); // f32.ne
                }
            } else if fv == ValType::I64 {
                self.fb.i64_const(0);
                self.fb.op(0x52); // i64.ne
            } else {
                self.fb.i32_const(0);
                self.fb.op(0x47); // i32.ne
            }
            return Ok(());
        }
        if from.is_float() && to.is_int() {
            match (fv, tv, to.is_signed_int()) {
                (ValType::F32, ValType::I32, true) => self.fb.op_fc(0),
                (ValType::F32, ValType::I32, false) => self.fb.op_fc(1),
                (ValType::F64, ValType::I32, true) => self.fb.op_fc(2),
                (ValType::F64, ValType::I32, false) => self.fb.op_fc(3),
                (ValType::F32, ValType::I64, true) => self.fb.op_fc(4),
                (ValType::F32, ValType::I64, false) => self.fb.op_fc(5),
                (ValType::F64, ValType::I64, true) => self.fb.op_fc(6),
                (ValType::F64, ValType::I64, false) => self.fb.op_fc(7),
                _ => {}
            }
            match to {
                MirType::I8 => {
                    self.emit_clamp_i32_range(i32::from(i8::MIN), i32::from(i8::MAX), true)
                }
                MirType::I16 => {
                    self.emit_clamp_i32_range(i32::from(i16::MIN), i32::from(i16::MAX), true);
                }
                MirType::U8 => self.emit_clamp_i32_range(0, i32::from(u8::MAX), false),
                MirType::U16 => self.emit_clamp_i32_range(0, i32::from(u16::MAX), false),
                _ => {}
            }
            return Ok(());
        }
        if fv != tv {
            match (fv, tv, from.is_signed_int()) {
                (ValType::I32, ValType::I64, true) => self.fb.op(0xAC),
                (ValType::I32, ValType::I64, false) => self.fb.op(0xAD),
                (ValType::I64, ValType::I32, _) => self.fb.op(0xA7),
                (ValType::I32, ValType::F32, true) => self.fb.op(0xB2),
                (ValType::I32, ValType::F32, false) => self.fb.op(0xB3),
                (ValType::I64, ValType::F32, true) => self.fb.op(0xB4),
                (ValType::I64, ValType::F32, false) => self.fb.op(0xB5),
                (ValType::I32, ValType::F64, true) => self.fb.op(0xB7),
                (ValType::I32, ValType::F64, false) => self.fb.op(0xB8),
                (ValType::I64, ValType::F64, true) => self.fb.op(0xB9),
                (ValType::I64, ValType::F64, false) => self.fb.op(0xBA),
                (ValType::F32, ValType::F64, _) => self.fb.op(0xBB),
                (ValType::F64, ValType::F32, _) => self.fb.op(0xB6),
                _ => {}
            }
        }
        if to.is_int() || matches!(to, MirType::Enum { .. }) {
            self.emit_canonicalize_int(to);
        }
        Ok(())
    }

    fn eval_global_transform_method(
        &mut self,
        kind: GlobalTransformMethodKind,
        expr: &MirExpr,
    ) -> Result<(), KratuError> {
        let gp = self.emit_eval_to_local(expr, &expr.ty())?;
        let (base_off, neg) = match kind {
            GlobalTransformMethodKind::Right => (0u32, false),
            GlobalTransformMethodKind::Up => (16, false),
            GlobalTransformMethodKind::Forward => (32, true),
            GlobalTransformMethodKind::Translation => (48, false),
        };
        let off = self.alloc_stack(12, 4);
        let dst = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dst);
        for row in 0..3u32 {
            self.fb.local_get(dst);
            self.fb.local_get(gp);
            self.fb.f32_load(base_off + row * 4);
            if neg {
                self.fb.op(0x8C);
            }
            self.fb.f32_store(row * 4);
        }
        self.fb.local_get(dst);
        Ok(())
    }

    fn eval_math_intrinsic(
        &mut self,
        kind: IntrinsicKind,
        args: &[MirExpr],
        ty: &MirType,
    ) -> Result<(), KratuError> {
        match kind {
            IntrinsicKind::Sin | IntrinsicKind::Cos => {
                self.eval_expr(&args[0])?;
                self.fb.call(if kind == IntrinsicKind::Sin {
                    FN_HOST_SINF
                } else {
                    FN_HOST_COSF
                });
            }
            IntrinsicKind::Sqrt => {
                self.eval_expr(&args[0])?;
                self.fb.op(if *ty == MirType::F64 { 0x9F } else { 0x91 });
            }
            IntrinsicKind::Abs => {
                if ty.is_float() {
                    self.eval_expr(&args[0])?;
                    self.fb.op(if *ty == MirType::F64 { 0x99 } else { 0x8B });
                } else if let Some(lanes) = vec_lanes(ty) {
                    let vp = self.emit_eval_to_local(&args[0], ty)?;
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    for i in 0..lanes {
                        self.fb.local_get(dst);
                        self.fb.local_get(vp);
                        self.fb.f32_load(i * 4);
                        self.fb.op(0x8B);
                        self.fb.f32_store(i * 4);
                    }
                    self.fb.local_get(dst);
                } else {
                    let v = self.emit_eval_to_local(&args[0], ty)?;
                    let is64 = wasm_val_type(ty) == ValType::I64;
                    self.fb.local_get(v);
                    if is64 {
                        self.fb.i64_const(0);
                        self.fb.op(0x53);
                    } else {
                        self.fb.i32_const(0);
                        self.fb.op(0x48);
                    }
                    self.push_if_val(wasm_val_type(ty));
                    if is64 {
                        self.fb.i64_const(0);
                        self.fb.local_get(v);
                        self.fb.op(0x7D);
                    } else {
                        self.fb.i32_const(0);
                        self.fb.local_get(v);
                        self.fb.op(0x6B);
                    }
                    self.fb.else_();
                    self.fb.local_get(v);
                    self.pop_end();
                }
            }
            IntrinsicKind::Min | IntrinsicKind::Max => {
                if let Some(lanes) = vec_lanes(ty) {
                    let a = self.emit_eval_to_local(&args[0], ty)?;
                    let b = self.emit_eval_to_local(&args[1], ty)?;
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    let code = if kind == IntrinsicKind::Min {
                        0x96
                    } else {
                        0x97
                    };
                    for i in 0..lanes {
                        self.fb.local_get(dst);
                        self.fb.local_get(a);
                        self.fb.f32_load(i * 4);
                        self.fb.local_get(b);
                        self.fb.f32_load(i * 4);
                        self.fb.op(code);
                        self.fb.f32_store(i * 4);
                    }
                    self.fb.local_get(dst);
                } else {
                    let a = self.emit_eval_to_local(&args[0], ty)?;
                    let b = self.emit_eval_to_local(&args[1], ty)?;
                    self.fb.local_get(a);
                    self.fb.local_get(b);
                    if ty.is_float() {
                        let code = match (kind, *ty == MirType::F64) {
                            (IntrinsicKind::Min, false) => 0x96,
                            (IntrinsicKind::Max, false) => 0x97,
                            (IntrinsicKind::Min, true) => 0xA4,
                            _ => 0xA5,
                        };
                        self.fb.op(code);
                    } else {
                        let is64 = wasm_val_type(ty) == ValType::I64;
                        let signed = ty.is_signed_int();
                        let cmp = match (kind, is64, signed) {
                            (IntrinsicKind::Min, false, true) => 0x48,
                            (IntrinsicKind::Min, false, false) => 0x49,
                            (IntrinsicKind::Max, false, true) => 0x4A,
                            (IntrinsicKind::Max, false, false) => 0x4B,
                            (IntrinsicKind::Min, true, true) => 0x53,
                            (IntrinsicKind::Min, true, false) => 0x54,
                            (IntrinsicKind::Max, true, true) => 0x55,
                            _ => 0x56,
                        };
                        self.fb.op(cmp);
                        self.push_if_val(wasm_val_type(ty));
                        self.fb.local_get(a);
                        self.fb.else_();
                        self.fb.local_get(b);
                        self.pop_end();
                    }
                }
            }
            IntrinsicKind::Clamp => {
                if let Some(lanes) = vec_lanes(ty) {
                    let x = self.emit_eval_to_local(&args[0], ty)?;
                    let lo = self.emit_eval_to_local(&args[1], ty)?;
                    let hi = self.emit_eval_to_local(&args[2], ty)?;
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    for i in 0..lanes {
                        self.fb.local_get(dst);
                        self.fb.local_get(x);
                        self.fb.f32_load(i * 4);
                        self.fb.local_get(lo);
                        self.fb.f32_load(i * 4);
                        self.fb.op(0x97);
                        self.fb.local_get(hi);
                        self.fb.f32_load(i * 4);
                        self.fb.op(0x96);
                        self.fb.f32_store(i * 4);
                    }
                    self.fb.local_get(dst);
                } else {
                    let x = self.emit_eval_to_local(&args[0], ty)?;
                    let lo = self.emit_eval_to_local(&args[1], ty)?;
                    let hi = self.emit_eval_to_local(&args[2], ty)?;
                    if ty.is_float() {
                        let is64 = *ty == MirType::F64;
                        self.fb.local_get(x);
                        self.fb.local_get(lo);
                        self.fb.op(if is64 { 0xA5 } else { 0x97 });
                        self.fb.local_get(hi);
                        self.fb.op(if is64 { 0xA4 } else { 0x96 });
                    } else {
                        let vty = wasm_val_type(ty);
                        let is64 = vty == ValType::I64;
                        let lt = if is64 {
                            if ty.is_signed_int() { 0x53 } else { 0x54 }
                        } else if ty.is_signed_int() {
                            0x48
                        } else {
                            0x49
                        };
                        let gt = if is64 {
                            if ty.is_signed_int() { 0x55 } else { 0x56 }
                        } else if ty.is_signed_int() {
                            0x4A
                        } else {
                            0x4B
                        };
                        self.fb.local_get(x);
                        self.fb.local_get(lo);
                        self.fb.op(lt);
                        self.push_if_val(vty);
                        self.fb.local_get(lo);
                        self.fb.else_();
                        self.fb.local_get(x);
                        self.fb.local_get(hi);
                        self.fb.op(gt);
                        self.push_if_val(vty);
                        self.fb.local_get(hi);
                        self.fb.else_();
                        self.fb.local_get(x);
                        self.pop_end();
                        self.pop_end();
                    }
                }
            }
            IntrinsicKind::Mix => {
                if let Some(lanes) = vec_lanes(ty) {
                    let a = self.emit_eval_to_local(&args[0], ty)?;
                    let b = self.emit_eval_to_local(&args[1], ty)?;
                    let tty = args[2].ty();
                    let t = self.emit_eval_to_local(&args[2], &tty)?;
                    let t_is_vec = vec_lanes(&tty).is_some();
                    let (sz, al) = ty.layout();
                    let off = self.alloc_stack(sz, al);
                    let dst = self.fb.local(ValType::I32);
                    self.fb.local_get(self.stack.sp_local);
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                    self.fb.local_set(dst);
                    for i in 0..lanes {
                        self.fb.local_get(dst);
                        self.fb.local_get(a);
                        self.fb.f32_load(i * 4);
                        self.fb.local_get(b);
                        self.fb.f32_load(i * 4);
                        self.fb.local_get(a);
                        self.fb.f32_load(i * 4);
                        self.fb.op(0x93);
                        if t_is_vec {
                            self.fb.local_get(t);
                            self.fb.f32_load(i * 4);
                        } else {
                            self.fb.local_get(t);
                        }
                        self.fb.op(0x94);
                        self.fb.op(0x92);
                        self.fb.f32_store(i * 4);
                    }
                    self.fb.local_get(dst);
                } else {
                    let is64 = *ty == MirType::F64;
                    let a = self.emit_eval_to_local(&args[0], ty)?;
                    let b = self.emit_eval_to_local(&args[1], ty)?;
                    let t = self.emit_eval_to_local(&args[2], ty)?;
                    self.fb.local_get(a);
                    self.fb.local_get(b);
                    self.fb.local_get(a);
                    self.fb.op(if is64 { 0xA1 } else { 0x93 });
                    self.fb.local_get(t);
                    self.fb.op(if is64 { 0xA2 } else { 0x94 });
                    self.fb.op(if is64 { 0xA0 } else { 0x92 });
                }
            }
            IntrinsicKind::Dot | IntrinsicKind::Length => {
                let vty = args[0].ty();
                let lanes = vec_lanes(&vty).unwrap_or(3);
                let a = self.emit_eval_to_local(&args[0], &vty)?;
                let b = if kind == IntrinsicKind::Length {
                    a
                } else {
                    self.emit_eval_to_local(&args[1], &vty)?
                };
                for i in 0..lanes {
                    self.fb.local_get(a);
                    self.fb.f32_load(i * 4);
                    self.fb.local_get(b);
                    self.fb.f32_load(i * 4);
                    self.fb.op(0x94);
                    if i > 0 {
                        self.fb.op(0x92);
                    }
                }
                if kind == IntrinsicKind::Length {
                    self.fb.op(0x91);
                }
            }
            IntrinsicKind::Normalize => {
                let lanes = vec_lanes(ty).unwrap_or(3);
                let v = self.emit_eval_to_local(&args[0], ty)?;
                let (sz, al) = ty.layout();
                let off = self.alloc_stack(sz, al);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);

                let len = self.fb.local(ValType::F32);
                for i in 0..lanes {
                    self.fb.local_get(v);
                    self.fb.f32_load(i * 4);
                    self.fb.local_get(v);
                    self.fb.f32_load(i * 4);
                    self.fb.op(0x94);
                    if i > 0 {
                        self.fb.op(0x92);
                    }
                }
                self.fb.op(0x91);
                self.fb.local_tee(len);
                self.fb.f32_const(1.0e-12);
                self.fb.op(0x5E);
                self.push_if_void();
                for i in 0..lanes {
                    self.fb.local_get(dst);
                    self.fb.local_get(v);
                    self.fb.f32_load(i * 4);
                    self.fb.local_get(len);
                    self.fb.op(0x95);
                    self.fb.f32_store(i * 4);
                }
                self.fb.else_();
                self.emit_zero_mem(dst, sz);
                self.pop_end();
                self.fb.local_get(dst);
            }
            IntrinsicKind::Cross => {
                let a = self.emit_eval_to_local(&args[0], &MirType::Vec3)?;
                let b = self.emit_eval_to_local(&args[1], &MirType::Vec3)?;
                let off = self.alloc_stack(12, 4);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.emit_cross3_into(dst, a, b);
                self.fb.local_get(dst);
            }
        }
        Ok(())
    }

    // --- Option / Pattern / Branch Expressions ---

    fn emit_store_option_none(&mut self, dst_ptr: u32, off: u32, inner: &MirType) {
        match MirType::option_niche_layout(inner) {
            OptionLayout::EntityNiche => {
                self.fb.local_get(dst_ptr);
                self.fb.i64_const(0);
                self.fb.i64_store(off);
            }
            OptionLayout::BoolNiche => {
                self.fb.local_get(dst_ptr);
                self.fb.i32_const(2);
                self.fb.i32_store8(off);
            }
            OptionLayout::EnumNiche => {
                self.fb.local_get(dst_ptr);
                self.fb.i32_const(255);
                self.fb.i32_store8(off);
            }
            OptionLayout::PodTag { size, .. } => {
                let dp = self.fb.local(ValType::I32);
                self.fb.local_get(dst_ptr);
                if off > 0 {
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                }
                self.fb.local_set(dp);
                self.emit_zero_mem(dp, size);
            }
            OptionLayout::TaggedEnumNiche { size, .. } => {
                let dp = self.fb.local(ValType::I32);
                self.fb.local_get(dst_ptr);
                if off > 0 {
                    self.fb.i32_const(off as i32);
                    self.fb.op(0x6A);
                }
                self.fb.local_set(dp);
                self.emit_zero_mem(dp, size);
                self.fb.local_get(dp);
                self.fb.i32_const(255);
                self.fb.i32_store8(0);
            }
        }
    }

    fn emit_store_single_some(
        &mut self,
        ud_arg: u32,
        soff: u32,
        inner_ty: &MirType,
        chain: &MirQueryChain,
    ) -> Result<(), KratuError> {
        let src_terms: Vec<&MirQueryTerm> =
            chain.terms.iter().filter(|t| t.binding.is_some()).collect();
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche
            | OptionLayout::BoolNiche
            | OptionLayout::EnumNiche
            | OptionLayout::TaggedEnumNiche { .. } => {
                if let Some(term) = src_terms.first() {
                    let v = self.emit_eval_single_term_to_local(chain.query_idx, term)?;
                    self.emit_store_val(ud_arg, soff, inner_ty, v);
                }
            }
            OptionLayout::PodTag {
                size, value_offset, ..
            } => {
                let dp = self.fb.local(ValType::I32);
                self.fb.local_get(ud_arg);
                if soff > 0 {
                    self.fb.i32_const(soff as i32);
                    self.fb.op(0x6A);
                }
                self.fb.local_set(dp);
                self.emit_zero_mem(dp, size);
                self.fb.local_get(dp);
                self.fb.i32_const(1);
                self.fb.i32_store8(0);
                if let MirType::Tuple(elem_tys) = inner_ty {
                    let (_, _, offsets) = MirType::tuple_layout(elem_tys);
                    for (i, term) in src_terms.iter().enumerate() {
                        if let (Some(ety), Some(&eoff)) = (elem_tys.get(i), offsets.get(i))
                            && *ety != MirType::Unit
                        {
                            let v = self.emit_eval_single_term_to_local(chain.query_idx, term)?;
                            self.emit_store_val(dp, value_offset + eoff, ety, v);
                        }
                    }
                } else if let Some(term) = src_terms.first() {
                    let v = self.emit_eval_single_term_to_local(chain.query_idx, term)?;
                    self.emit_store_val(dp, value_offset, inner_ty, v);
                }
            }
        }
        Ok(())
    }

    fn emit_eval_single_term_to_local(
        &mut self,
        query_idx: u32,
        term: &MirQueryTerm,
    ) -> Result<u32, KratuError> {
        if term.access == MirQueryAccess::Entity {
            return self.emit_eval_to_local(&MirExpr::QueryEntity(query_idx), &MirType::Entity);
        }
        let tidx = term.term_idx.unwrap_or(0);
        let cidx = term.col_idx.unwrap_or(0);
        let is_opt = matches!(
            term.access,
            MirQueryAccess::OptRead | MirQueryAccess::OptWrite
        );
        let expr = MirExpr::QueryColRead {
            query_idx,
            term_idx: tidx,
            col_idx: cidx,
            is_opt,
            sparse: term.sparse,
            ty: term.ty.clone(),
        };
        let target_ty = if is_opt {
            MirType::Option(Box::new(term.ty.clone()))
        } else {
            term.ty.clone()
        };
        self.emit_eval_for_type_to_local(&expr, &target_ty)
    }

    fn eval_option_none(&mut self, inner: &MirType) {
        match MirType::option_niche_layout(inner) {
            OptionLayout::EntityNiche => self.fb.i64_const(0),
            OptionLayout::BoolNiche => self.fb.i32_const(2),
            OptionLayout::EnumNiche => self.fb.i32_const(255),
            OptionLayout::PodTag { size, align, .. } => {
                let off = self.alloc_stack(size, align);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_tee(dst);
                self.emit_zero_mem(dst, size);
            }
            OptionLayout::TaggedEnumNiche { size, align } => {
                let off = self.alloc_stack(size, align);
                let dst = self.fb.local(ValType::I32);
                self.fb.local_get(self.stack.sp_local);
                self.fb.i32_const(off as i32);
                self.fb.op(0x6A);
                self.fb.local_set(dst);
                self.emit_zero_mem(dst, size);
                self.fb.local_get(dst);
                self.fb.i32_const(255);
                self.fb.i32_store8(0);
                self.fb.local_get(dst);
            }
        }
    }

    fn emit_option_is_some(&mut self, inner: &MirType, opt_loc: u32) {
        match MirType::option_niche_layout(inner) {
            OptionLayout::EntityNiche => {
                self.fb.local_get(opt_loc);
                self.fb.i64_const(0);
                self.fb.op(0x52);
            }
            OptionLayout::BoolNiche => {
                self.fb.local_get(opt_loc);
                self.fb.i32_const(2);
                self.fb.op(0x47);
            }
            OptionLayout::EnumNiche => {
                self.fb.local_get(opt_loc);
                self.fb.i32_const(255);
                self.fb.op(0x47);
            }
            OptionLayout::PodTag { .. } => {
                self.fb.local_get(opt_loc);
                self.fb.i32_load8_u(0);
                self.fb.i32_const(0);
                self.fb.op(0x47);
            }
            OptionLayout::TaggedEnumNiche { .. } => {
                self.fb.local_get(opt_loc);
                self.fb.i32_load8_u(0);
                self.fb.i32_const(255);
                self.fb.op(0x47);
            }
        }
    }

    fn emit_option_unwrap(&mut self, inner: &MirType, opt_loc: u32) {
        match MirType::option_niche_layout(inner) {
            OptionLayout::EntityNiche
            | OptionLayout::BoolNiche
            | OptionLayout::EnumNiche
            | OptionLayout::TaggedEnumNiche { .. } => {
                self.fb.local_get(opt_loc);
            }
            OptionLayout::PodTag { value_offset, .. } => {
                self.emit_load_from_addr(opt_loc, value_offset, inner);
            }
        }
    }

    fn eval_option_method(
        &mut self,
        kind: OptionMethodKind,
        expr: &MirExpr,
        default: Option<&MirExpr>,
        inner: &MirType,
    ) -> Result<(), KratuError> {
        if let MirExpr::QueryColRead {
            query_idx,
            term_idx,
            col_idx,
            is_opt: true,
            sparse,
            ty,
        } = expr
        {
            let ptr = self.emit_query_elem_ptr(*query_idx, *term_idx, *col_idx, *sparse, false)?;
            match kind {
                OptionMethodKind::IsSome => {
                    self.fb.local_get(ptr);
                    self.fb.i32_const(0);
                    self.fb.op(0x47);
                }
                OptionMethodKind::IsNone => {
                    self.fb.local_get(ptr);
                    self.fb.i32_const(0);
                    self.fb.op(0x46);
                }
                OptionMethodKind::UnwrapOr => {
                    let def = default.ok_or_else(|| {
                        KratuError::Codegen("OptionMethod::UnwrapOr missing default".into())
                    })?;
                    self.fb.local_get(ptr);
                    self.fb.i32_const(0);
                    self.fb.op(0x47);
                    self.push_if_val(wasm_val_type(inner));
                    self.emit_load_from_addr(ptr, 0, ty);
                    self.fb.else_();
                    self.emit_eval_for_type(def, inner)?;
                    self.pop_end();
                }
            }
            return Ok(());
        }
        let opt_loc = self.emit_eval_to_local(expr, &expr.ty())?;
        self.emit_option_is_some(inner, opt_loc);
        match kind {
            OptionMethodKind::IsSome => {}
            OptionMethodKind::IsNone => self.fb.op(0x45),
            OptionMethodKind::UnwrapOr => {
                let def = default.ok_or_else(|| {
                    KratuError::Codegen("OptionMethod::UnwrapOr missing default".into())
                })?;
                self.push_if_val(wasm_val_type(inner));
                self.emit_option_unwrap(inner, opt_loc);
                self.fb.else_();
                self.emit_eval_for_type(def, inner)?;
                self.pop_end();
            }
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn emit_test_pattern(
        &mut self,
        sv: u32,
        sty: &MirType,
        pat: &MirPattern,
    ) -> Result<Vec<(String, MirType, LocalBinding)>, KratuError> {
        match pat {
            MirPattern::Wildcard => {
                self.fb.i32_const(1);
                Ok(Vec::new())
            }
            MirPattern::Binding(bname) => {
                self.fb.i32_const(1);
                let lb = if wasm_scalar_type(sty).is_some() {
                    LocalBinding::Scalar {
                        local_idx: sv,
                        ty: sty.clone(),
                    }
                } else {
                    LocalBinding::PtrLocal { local_idx: sv }
                };
                Ok(vec![(bname.clone(), sty.clone(), lb)])
            }
            MirPattern::Int(imm) => {
                self.fb.local_get(sv);
                if wasm_val_type(sty) == ValType::I64 {
                    self.fb.i64_const(*imm);
                    self.fb.op(0x51);
                } else {
                    self.fb.i32_const(*imm as i32);
                    self.fb.op(0x46);
                }
                Ok(Vec::new())
            }
            MirPattern::VariantStruct {
                discriminant,
                bindings,
            } => {
                self.fb.local_get(sv);
                self.fb.i32_load8_u(0);
                self.fb.i32_const(i32::from(*discriminant));
                self.fb.op(0x46);
                let mut out = Vec::with_capacity(bindings.len());
                for (_, bname, offset, fty) in bindings {
                    if bname == "_" || *fty == MirType::Unit {
                        continue;
                    }
                    let bloc = self.fb.local(wasm_val_type(fty));
                    self.emit_load_from_addr(sv, *offset, fty);
                    self.fb.local_set(bloc);
                    let lb = if wasm_scalar_type(fty).is_some() {
                        LocalBinding::Scalar {
                            local_idx: bloc,
                            ty: fty.clone(),
                        }
                    } else {
                        LocalBinding::PtrLocal { local_idx: bloc }
                    };
                    out.push((bname.clone(), fty.clone(), lb));
                }
                Ok(out)
            }
            MirPattern::Bool(b) => {
                self.fb.local_get(sv);
                self.fb.i32_const(0);
                self.fb.op(if *b { 0x47 } else { 0x46 });
                Ok(Vec::new())
            }
            MirPattern::EnumVariant(d) => {
                self.fb.local_get(sv);
                self.fb.i32_const(*d as i32);
                self.fb.op(0x46);
                Ok(Vec::new())
            }
            MirPattern::None => {
                if let MirType::Option(inner) = sty {
                    self.emit_option_is_some(inner, sv);
                    self.fb.op(0x45);
                } else {
                    self.fb.i32_const(0);
                }
                Ok(Vec::new())
            }
            MirPattern::Some { binding, inner } => {
                let MirType::Option(inner_ty) = sty else {
                    self.fb.i32_const(0);
                    return Ok(Vec::new());
                };
                self.emit_option_is_some(inner_ty, sv);
                let out_bind = self.fb.local(wasm_val_type(inner_ty));
                let inner_ok = self.fb.local(ValType::I32);
                self.push_if_val(ValType::I32);
                self.emit_option_unwrap(inner_ty, sv);
                self.fb.local_set(out_bind);
                let inner_binds = self.emit_test_pattern(out_bind, inner_ty, inner)?;
                self.fb.else_();
                self.fb.i32_const(0);
                self.pop_end();
                self.fb.local_set(inner_ok);
                self.fb.local_get(inner_ok);
                let mut binds = Vec::new();
                if let Some(bname) = binding {
                    let lb = if wasm_scalar_type(inner_ty).is_some() {
                        LocalBinding::Scalar {
                            local_idx: out_bind,
                            ty: (**inner_ty).clone(),
                        }
                    } else {
                        LocalBinding::PtrLocal {
                            local_idx: out_bind,
                        }
                    };
                    binds.push((bname.clone(), (**inner_ty).clone(), lb));
                }
                binds.extend(inner_binds);
                Ok(binds)
            }
            MirPattern::Tuple(pats) => {
                if pats.is_empty() && *sty == MirType::Unit {
                    self.fb.i32_const(1);
                    return Ok(Vec::new());
                }
                let MirType::Tuple(elem_tys) = sty else {
                    self.fb.i32_const(0);
                    return Ok(Vec::new());
                };
                let (_, _, offsets) = MirType::tuple_layout(elem_tys);
                let ok_loc = self.fb.local(ValType::I32);
                self.fb.i32_const(1);
                self.fb.local_set(ok_loc);
                let mut binds = Vec::new();
                for (i, sub_pat) in pats.iter().enumerate() {
                    let Some(ety) = elem_tys.get(i) else {
                        self.fb.i32_const(0);
                        return Ok(Vec::new());
                    };
                    let elem_loc = self.fb.local(wasm_val_type(ety));
                    if *ety == MirType::Unit {
                        self.fb.i32_const(0);
                    } else {
                        self.emit_load_from_addr(sv, offsets[i], ety);
                    }
                    self.fb.local_set(elem_loc);
                    let sub_binds = self.emit_test_pattern(elem_loc, ety, sub_pat)?;
                    self.fb.local_get(ok_loc);
                    self.fb.op(0x71);
                    self.fb.local_set(ok_loc);
                    binds.extend(sub_binds);
                }
                self.fb.local_get(ok_loc);
                Ok(binds)
            }
        }
    }

    fn eval_if_expr(
        &mut self,
        cond: &MirExpr,
        then_body: &[MirStmt],
        then_val: Option<&MirExpr>,
        else_body: &[MirStmt],
        else_val: Option<&MirExpr>,
        ty: &MirType,
    ) -> Result<(), KratuError> {
        self.eval_expr(cond)?;
        let res_vty = wasm_val_type(ty);
        self.push_if_val(res_vty);
        let mark = self.locals.mark();
        let t = self.emit_stmts(then_body)?;
        if !t {
            if let Some(tv) = then_val {
                self.emit_eval_for_type(tv, ty)?;
            } else {
                self.emit_zero_val(ty);
            }
        }
        self.locals.restore(mark);
        self.fb.else_();
        let mark = self.locals.mark();
        let e = self.emit_stmts(else_body)?;
        if !e {
            if let Some(ev) = else_val {
                self.emit_eval_for_type(ev, ty)?;
            } else {
                self.emit_zero_val(ty);
            }
        }
        self.locals.restore(mark);
        self.pop_end();
        Ok(())
    }

    fn eval_match_expr(
        &mut self,
        scrutinee: &MirExpr,
        scrutinee_ty: &MirType,
        arms: &[MatchArmExpr],
        ty: &MirType,
    ) -> Result<(), KratuError> {
        let sv = self.emit_eval_for_type_to_local(scrutinee, scrutinee_ty)?;
        let res_loc = self.fb.local(wasm_val_type(ty));
        self.emit_zero_val(ty);
        self.fb.local_set(res_loc);

        let outer = self.ctrl_depth;
        self.push_block_void();
        for (pat, body, tail) in arms {
            let binds = self.emit_test_pattern(sv, scrutinee_ty, pat)?;
            self.push_if_void();
            let mark = self.locals.mark();
            for (n, _, b) in binds {
                self.locals.insert(n, b);
            }
            let term = self.emit_stmts(body)?;
            if !term {
                if let Some(te) = tail {
                    self.emit_eval_for_type(te, ty)?;
                    self.fb.local_set(res_loc);
                }
                let rel = self.ctrl_depth - (outer + 1);
                self.fb.br(rel);
            }
            self.locals.restore(mark);
            self.pop_end();
        }
        self.pop_end();
        self.fb.local_get(res_loc);
        Ok(())
    }

    fn emit_inline_str_eq(&mut self, a: u32, a_cap: u32, b: u32, b_cap: u32) {
        let raw_a = self.fb.local(ValType::I32);
        let raw_b = self.fb.local(ValType::I32);
        let alen = self.fb.local(ValType::I32);
        let blen = self.fb.local(ValType::I32);

        self.fb.local_get(a);
        self.fb.i32_load(0);
        self.fb.local_tee(raw_a);
        self.fb.i32_const(a_cap as i32);
        self.fb.op(0x4B); // i32.gt_u
        self.push_if_val(ValType::I32);
        self.fb.i32_const(a_cap as i32);
        self.fb.else_();
        self.fb.local_get(raw_a);
        self.pop_end();
        self.fb.local_set(alen);

        self.fb.local_get(b);
        self.fb.i32_load(0);
        self.fb.local_tee(raw_b);
        self.fb.i32_const(b_cap as i32);
        self.fb.op(0x4B); // i32.gt_u
        self.push_if_val(ValType::I32);
        self.fb.i32_const(b_cap as i32);
        self.fb.else_();
        self.fb.local_get(raw_b);
        self.pop_end();
        self.fb.local_set(blen);

        let ok = self.fb.local(ValType::I32);
        self.fb.local_get(alen);
        self.fb.local_get(blen);
        self.fb.op(0x46);
        self.fb.local_tee(ok);

        self.push_if_void();
        let i = self.fb.local(ValType::I32);
        self.fb.i32_const(0);
        self.fb.local_set(i);
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(i);
        self.fb.local_get(alen);
        self.fb.op(0x4F);
        self.fb.br_if(1);
        self.fb.local_get(a);
        self.fb.local_get(i);
        self.fb.op(0x6A);
        self.fb.i32_load8_u(4);
        self.fb.local_get(b);
        self.fb.local_get(i);
        self.fb.op(0x6A);
        self.fb.i32_load8_u(4);
        self.fb.op(0x47);
        self.push_if_void();
        self.fb.i32_const(0);
        self.fb.local_set(ok);
        self.fb.br(2);
        self.pop_end();
        self.fb.local_get(i);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(i);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();
        self.pop_end();
        self.fb.local_get(ok);
    }

    fn emit_tagged_enum_eq(
        &mut self,
        lv: u32,
        rv: u32,
        variants: &[crate::mir::MirEnumVariant],
    ) -> Result<(), KratuError> {
        let da = self.fb.local(ValType::I32);
        let eq_loc = self.fb.local(ValType::I32);
        self.fb.local_get(lv);
        self.fb.i32_load8_u(0);
        self.fb.local_tee(da);
        self.fb.local_get(rv);
        self.fb.i32_load8_u(0);
        self.fb.op(0x46); // i32.eq
        self.fb.local_tee(eq_loc);
        let has_payload = variants
            .iter()
            .any(|v| v.fields.iter().any(|f| !f.is_padding));
        if !has_payload {
            return Ok(());
        }
        self.push_if_void();
        for v in variants {
            let fields: Vec<_> = v.fields.iter().filter(|f| !f.is_padding).collect();
            if fields.is_empty() {
                continue;
            }
            self.fb.local_get(da);
            self.fb.i32_const(i32::from(v.discriminant));
            self.fb.op(0x46); // i32.eq
            self.push_if_void();
            for f in fields {
                let fl = self.fb.local(wasm_val_type(&f.ty));
                self.emit_load_from_addr(lv, f.offset, &f.ty);
                self.fb.local_set(fl);
                let fr = self.fb.local(wasm_val_type(&f.ty));
                self.emit_load_from_addr(rv, f.offset, &f.ty);
                self.fb.local_set(fr);
                self.apply_binary_locals(BinOp::Eq, &f.ty, fl, &f.ty, fr, &MirType::Bool)?;
                self.fb.local_get(eq_loc);
                self.fb.op(0x71); // i32.and
                self.fb.local_set(eq_loc);
            }
            self.pop_end();
        }
        self.pop_end();
        self.fb.local_get(eq_loc);
        Ok(())
    }

    fn emit_pod_bytes_eq(&mut self, a: u32, b: u32, size: u32, pod_opt_val_off: Option<u32>) {
        if size == 0 {
            self.fb.i32_const(1);
            return;
        }
        let start = pod_opt_val_off.unwrap_or(0);
        let acc = self.fb.local(ValType::I32);
        let both_none = self.fb.local(ValType::I32);
        if pod_opt_val_off.is_some() {
            let tag_a = self.fb.local(ValType::I32);
            let tag_b = self.fb.local(ValType::I32);
            self.fb.local_get(a);
            self.fb.i32_load8_u(0);
            self.fb.local_set(tag_a);
            self.fb.local_get(b);
            self.fb.i32_load8_u(0);
            self.fb.local_set(tag_b);
            self.fb.local_get(tag_a);
            self.fb.i32_const(0);
            self.fb.op(0x47);
            self.fb.local_get(tag_b);
            self.fb.i32_const(0);
            self.fb.op(0x47);
            self.fb.op(0x46);
            self.fb.local_set(acc);
            self.fb.local_get(tag_a);
            self.fb.i32_const(0);
            self.fb.op(0x46);
            self.fb.local_get(tag_b);
            self.fb.i32_const(0);
            self.fb.op(0x46);
            self.fb.op(0x71);
            self.fb.local_set(both_none);
        } else {
            self.fb.i32_const(1);
            self.fb.local_set(acc);
            self.fb.i32_const(0);
            self.fb.local_set(both_none);
        }
        if start < size {
            let i = self.fb.local(ValType::I32);
            self.fb.i32_const(start as i32);
            self.fb.local_set(i);
            self.push_block_void();
            self.push_loop_void();
            self.fb.local_get(acc);
            self.fb.op(0x45);
            self.fb.local_get(i);
            self.fb.i32_const(size as i32);
            self.fb.op(0x4F);
            self.fb.op(0x72);
            self.fb.br_if(1);
            self.fb.local_get(a);
            self.fb.local_get(i);
            self.fb.op(0x6A);
            self.fb.i32_load8_u(0);
            self.fb.local_get(b);
            self.fb.local_get(i);
            self.fb.op(0x6A);
            self.fb.i32_load8_u(0);
            self.fb.op(0x47);
            self.push_if_void();
            self.fb.i32_const(0);
            self.fb.local_set(acc);
            self.fb.br(2);
            self.pop_end();
            self.fb.local_get(i);
            self.fb.i32_const(1);
            self.fb.op(0x6A);
            self.fb.local_set(i);
            self.fb.br(0);
            self.pop_end();
            self.pop_end();
        }
        self.fb.local_get(both_none);
        self.fb.local_get(acc);
        self.fb.op(0x72);
    }

    // --- Commands (`CmdBuf` 12 B on `wasm32`: `+0 ptr`, `+4 cursor`, `+8 cap`) ---

    fn emit_with_cmd_buf<F>(&mut self, f: F) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, u32) -> Result<(), KratuError>,
    {
        if let Some(cb) = self.cmd_buf_local {
            return f(self, cb);
        }
        let off = self.alloc_stack(16, 8);
        let cb = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(cb);
        self.emit_zero_mem(cb, 12);
        f(self, cb)?;
        let ctx_loc = self.unit_ctx_local.ok_or_else(|| {
            KratuError::Codegen("Slot 6 cmd_flush_or_grow outside unit context".into())
        })?;
        self.fb.local_get(ctx_loc);
        self.fb.local_get(cb);
        self.fb.i32_const(0);
        self.emit_slot_idx(6);
        self.fb.call_indirect(self.types.ty_slot6);
        self.fb.drop_();
        Ok(())
    }

    fn emit_cmd_reserve(&mut self, cb: u32, needed_loc: u32) -> Result<u32, KratuError> {
        self.fb.local_get(cb);
        self.fb.i32_load(8);
        self.fb.local_get(cb);
        self.fb.i32_load(4);
        self.fb.op(0x6B);
        self.fb.local_get(needed_loc);
        self.fb.op(0x49);
        self.push_if_void();
        let ctx_loc = self.unit_ctx_local.ok_or_else(|| {
            KratuError::Codegen("Slot 6 cmd_flush_or_grow outside unit context".into())
        })?;
        self.fb.local_get(ctx_loc);
        self.fb.local_get(cb);
        self.fb.local_get(needed_loc);
        self.emit_slot_idx(6);
        self.fb.call_indirect(self.types.ty_slot6);
        self.fb.drop_();
        self.pop_end();

        let rec = self.fb.local(ValType::I32);
        self.fb.local_get(cb);
        self.fb.i32_load(0);
        self.fb.local_get(cb);
        self.fb.i32_load(4);
        self.fb.op(0x6A);
        self.fb.local_set(rec);
        Ok(rec)
    }

    fn emit_cmd_advance(&mut self, cb: u32, total_loc: u32) {
        self.fb.local_get(cb);
        self.fb.i32_load(0);
        self.fb.i32_const(0);
        self.fb.op(0x47);
        self.push_if_void();
        self.fb.local_get(cb);
        self.fb.local_get(cb);
        self.fb.i32_load(4);
        self.fb.local_get(total_loc);
        self.fb.op(0x6A);
        self.fb.i32_store(4);
        self.pop_end();
    }

    fn emit_cmd_header(&mut self, rec: u32, op: CmdOpcode, flags: u8, payload_len: u32, aux: u64) {
        self.fb.local_get(rec);
        self.fb.i32_const(i32::from(op as u8));
        self.fb.i32_store8(0);
        self.fb.local_get(rec);
        self.fb.i32_const(i32::from(flags));
        self.fb.i32_store8(1);
        self.fb.local_get(rec);
        self.fb.i32_const(0);
        self.fb.i32_store16(2);
        self.fb.local_get(rec);
        self.fb.i32_const(payload_len as i32);
        self.fb.i32_store(4);
        self.fb.local_get(rec);
        self.fb.i64_const(aux as i64);
        self.fb.i64_store(8);
    }

    fn emit_cmd_static_record<F>(
        &mut self,
        cb: u32,
        op: CmdOpcode,
        flags: u8,
        payload_len: u32,
        write_body: F,
    ) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, u32) -> Result<(), KratuError>,
    {
        let total = 16 + align_up(payload_len, 16);
        let tot_loc = self.fb.local(ValType::I32);
        self.fb.i32_const(total as i32);
        self.fb.local_set(tot_loc);
        let rec = self.emit_cmd_reserve(cb, tot_loc)?;
        self.fb.local_get(cb);
        self.fb.i32_load(0);
        self.fb.i32_const(0);
        self.fb.op(0x47);
        self.push_if_void();
        self.emit_zero_mem(rec, total);
        self.emit_cmd_header(rec, op, flags, payload_len, 0);
        write_body(self, rec)?;
        self.emit_cmd_advance(cb, tot_loc);
        self.pop_end();
        Ok(())
    }

    fn emit_comp_entries(
        &mut self,
        rec: u32,
        mut off: u32,
        comps: &[MirSpawnComp],
    ) -> Result<(), KratuError> {
        for c in comps {
            let h_idx = self.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
            self.fb.local_get(rec);
            self.emit_load_handle(h_idx);
            self.fb.i32_store(off);
            self.fb.local_get(rec);
            self.fb.i32_const(c.size as i32);
            self.fb.i32_store(off + 4);
            self.fb.local_get(rec);
            self.fb.i32_const(c.align.max(1) as i32);
            self.fb.i32_store(off + 8);
            self.fb.local_get(rec);
            self.fb.i32_const(0);
            self.fb.i32_store(off + 12);

            let dst = self.fb.local(ValType::I32);
            self.fb.local_get(rec);
            self.fb.i32_const((off + 16) as i32);
            self.fb.op(0x6A);
            self.fb.local_set(dst);
            self.emit_materialize_spawn_comp(c, dst)?;
            off += 16 + align_up(c.size, 16);
        }
        Ok(())
    }

    fn emit_materialize_spawn_comp(
        &mut self,
        c: &MirSpawnComp,
        dst: u32,
    ) -> Result<(), KratuError> {
        self.emit_init_bytes_into(dst, c.size, &c.default_bytes);
        let comp_fields = self
            .mir
            .components
            .iter()
            .find(|mc| mc.name == c.comp_name)
            .map(|mc| mc.fields.as_slice());
        for (foff, fexpr) in &c.field_writes {
            let fty = comp_fields
                .and_then(|fs| fs.iter().find(|f| !f.is_padding && f.offset == *foff))
                .map(|f| f.ty.clone())
                .unwrap_or_else(|| fexpr.ty());
            let v = self.emit_eval_for_type_to_local(fexpr, &fty)?;
            self.emit_store_val(dst, *foff, &fty, v);
        }
        Ok(())
    }

    fn emit_cmd_spawn(&mut self, sp: &MirSpawn) -> Result<(), KratuError> {
        let mut temp_ids = Vec::new();
        self.emit_with_cmd_buf(|ctx, cb| ctx.emit_spawn_tree(cb, sp, None, &mut temp_ids))
    }

    fn emit_spawn_tree(
        &mut self,
        cb: u32,
        sp: &MirSpawn,
        parent_temp: Option<u32>,
        temp_ids: &mut Vec<u32>,
    ) -> Result<(), KratuError> {
        let temp_slot = (temp_ids.len() + 1) as u32;
        temp_ids.push(temp_slot);
        let plen = comps_payload_len(&sp.comps);
        self.emit_cmd_static_record(
            cb,
            CmdOpcode::Spawn,
            if parent_temp.is_some() {
                ENTITY_REF_TEMP
            } else {
                ENTITY_REF_ROOT
            },
            plen,
            |ctx, rec| {
                ctx.fb.local_get(rec);
                ctx.fb.i64_const(parent_temp.map_or(0, i64::from));
                ctx.fb.i64_store(16);
                ctx.fb.local_get(rec);
                ctx.fb.i32_const(temp_slot as i32);
                ctx.fb.i32_store(24);
                ctx.fb.local_get(rec);
                ctx.fb.i32_const(sp.comps.len() as i32);
                ctx.fb.i32_store(28);
                ctx.emit_comp_entries(rec, 32, &sp.comps)
            },
        )?;
        for &obs_idx in &sp.observers {
            self.emit_cmd_static_record(cb, CmdOpcode::Observe, 0, 16, |ctx, rec| {
                ctx.fb.local_get(rec);
                ctx.fb.i64_const(i64::from(temp_slot));
                ctx.fb.i64_store(16);
                ctx.fb.local_get(rec);
                ctx.fb.i32_const(obs_idx as i32);
                ctx.fb.i32_store(24);
                ctx.fb.local_get(rec);
                ctx.fb.i32_const(i32::from(ENTITY_REF_TEMP));
                ctx.fb.i32_store(28);
                Ok(())
            })?;
        }
        for ch in &sp.children {
            self.emit_spawn_tree(cb, ch, Some(temp_slot), temp_ids)?;
        }
        Ok(())
    }

    fn emit_cmd_spawn_batch(
        &mut self,
        var_name: &str,
        start: &MirExpr,
        end: &MirExpr,
        inclusive: bool,
        item: &MirSpawn,
    ) -> Result<(), KratuError> {
        let var_ty = start.ty();
        let signed = var_ty.is_signed_int();
        let s_loc = self.emit_eval_to_local(start, &var_ty)?;
        let e_loc = self.emit_eval_to_local(end, &var_ty)?;
        let vty = wasm_val_type(&var_ty);
        let s64 = self.fb.local(ValType::I64);
        let e64 = self.fb.local(ValType::I64);
        for (src, dst) in [(s_loc, s64), (e_loc, e64)] {
            self.fb.local_get(src);
            if vty != ValType::I64 {
                self.fb.op(if signed { 0xAC } else { 0xAD });
            }
            self.fb.local_set(dst);
        }

        let empty = self.fb.local(ValType::I32);
        self.fb.local_get(e64);
        self.fb.local_get(s64);
        let cc_empty = match (signed, inclusive) {
            (true, true) => 0x53,   // i64.lt_s
            (true, false) => 0x57,  // i64.le_s
            (false, true) => 0x54,  // i64.lt_u
            (false, false) => 0x58, // i64.le_u
        };
        self.fb.op(cc_empty);
        self.fb.local_set(empty);

        self.fb.local_get(empty);
        self.fb.op(0x45);
        self.push_if_void();
        let req64 = self.fb.local(ValType::I64);
        let diff64 = self.fb.local(ValType::I64);
        self.fb.local_get(e64);
        self.fb.local_get(s64);
        self.fb.op(0x7D); // i64.sub
        self.fb.local_set(diff64);
        if inclusive {
            // Guard full-width inclusive wraparound (`i64::MIN..=i64::MAX` / `0..=u64::MAX`).
            self.fb.local_get(diff64);
            self.fb.i64_const(-1);
            self.fb.op(0x51); // i64.eq
            self.push_if_val(ValType::I64);
            self.fb.local_get(diff64);
            self.fb.else_();
            self.fb.local_get(diff64);
            self.fb.i64_const(1);
            self.fb.op(0x7C); // i64.add
            self.pop_end();
        } else {
            self.fb.local_get(diff64);
        }
        self.fb.local_set(req64);

        let sum_comp_sizes: u64 = item.comps.iter().map(|c| u64::from(c.size)).sum();
        let fixed_overhead: u64 = 32 + (item.comps.len() as u64) * 32 + 16;
        if let Some(max_safe_count) = (u64::from(u32::MAX / 2))
            .saturating_sub(fixed_overhead)
            .checked_div(sum_comp_sizes)
        {
            self.fb.local_get(req64);
            self.fb.i64_const(max_safe_count as i64);
            self.fb.op(0x56); // i64.gt_u
            self.push_if_void();
            let mod_name = self.mir.name.clone();
            self.emit_log_static(LOG_LEVEL_FAULT, &mod_name, "spawn_batch byte size overflow");
            self.fb.i64_const(max_safe_count as i64);
            self.fb.local_set(req64);
            self.pop_end();
        }

        let fuel64 = self.fb.local(ValType::I64);
        self.fb.local_get(self.fuel_local);
        self.fb.op(0xAD); // i64.extend_i32_u
        self.fb.local_set(fuel64);

        let count64 = self.fb.local(ValType::I64);
        self.fb.local_get(req64);
        self.fb.local_get(fuel64);
        self.fb.op(0x56); // i64.gt_u
        self.push_if_val(ValType::I64);
        let mod_name = self.mir.name.clone();
        self.emit_log_static(LOG_LEVEL_FAULT, &mod_name, "loop fuel exhausted");
        self.fb.local_get(fuel64);
        self.fb.else_();
        self.fb.local_get(req64);
        self.pop_end();
        self.fb.local_set(count64);

        let count32 = self.fb.local(ValType::I32);
        self.fb.local_get(count64);
        self.fb.op(0xA7);
        self.fb.local_set(count32);

        self.fb.local_get(self.fuel_local);
        self.fb.local_get(count32);
        self.fb.op(0x6B); // i32.sub
        self.fb.local_set(self.fuel_local);

        self.fb.local_get(count32);
        self.fb.i32_const(0);
        self.fb.op(0x47); // i32.ne
        self.push_if_void();

        let plen_loc = self.fb.local(ValType::I32);
        self.fb.i32_const(16);
        self.fb.local_set(plen_loc);
        for c in &item.comps {
            let blen = self.fb.local(ValType::I32);
            self.fb.local_get(count32);
            self.fb.i32_const(c.size as i32);
            self.fb.op(0x6C);
            self.fb.i32_const(15);
            self.fb.op(0x6A);
            self.fb.i32_const(!15);
            self.fb.op(0x71);
            self.fb.i32_const(16);
            self.fb.op(0x6A);
            self.fb.local_set(blen);
            self.fb.local_get(plen_loc);
            self.fb.local_get(blen);
            self.fb.op(0x6A);
            self.fb.local_set(plen_loc);
        }
        let tot_loc = self.fb.local(ValType::I32);
        self.fb.local_get(plen_loc);
        self.fb.i32_const(15);
        self.fb.op(0x6A);
        self.fb.i32_const(!15);
        self.fb.op(0x71);
        self.fb.i32_const(16);
        self.fb.op(0x6A);
        self.fb.local_set(tot_loc);

        let mark = self.locals.mark();
        self.emit_with_cmd_buf(|ctx, cb| {
            let rec = ctx.emit_cmd_reserve(cb, tot_loc)?;
            ctx.fb.local_get(cb);
            ctx.fb.i32_load(0);
            ctx.fb.i32_const(0);
            ctx.fb.op(0x47);
            ctx.push_if_void();
            ctx.emit_zero_mem(rec, 32);
            ctx.fb.local_get(rec);
            ctx.fb.i32_const(i32::from(CmdOpcode::SpawnBatch as u8));
            ctx.fb.i32_store8(0);
            ctx.fb.local_get(rec);
            ctx.fb.local_get(plen_loc);
            ctx.fb.i32_store(4);
            ctx.fb.local_get(rec);
            ctx.fb.local_get(count32);
            ctx.fb.i32_store(16);
            ctx.fb.local_get(rec);
            ctx.fb.i32_const(item.comps.len() as i32);
            ctx.fb.i32_store(20);

            let cur_off = ctx.fb.local(ValType::I32);
            ctx.fb.i32_const(32);
            ctx.fb.local_set(cur_off);

            let ind_loc = ctx.fb.local(vty);
            ctx.locals.insert(
                var_name.to_owned(),
                LocalBinding::Scalar {
                    local_idx: ind_loc,
                    ty: var_ty.clone(),
                },
            );

            for c in &item.comps {
                let hdr_ptr = ctx.fb.local(ValType::I32);
                ctx.fb.local_get(rec);
                ctx.fb.local_get(cur_off);
                ctx.fb.op(0x6A);
                ctx.fb.local_set(hdr_ptr);
                let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
                let blen32 = ctx.fb.local(ValType::I32);
                ctx.fb.local_get(count32);
                ctx.fb.i32_const(c.size as i32);
                ctx.fb.op(0x6C);
                ctx.fb.local_set(blen32);

                ctx.fb.local_get(hdr_ptr);
                ctx.emit_load_handle(h_idx);
                ctx.fb.i32_store(0);
                ctx.fb.local_get(hdr_ptr);
                ctx.fb.local_get(blen32);
                ctx.fb.i32_store(4);
                ctx.fb.local_get(hdr_ptr);
                ctx.fb.i32_const(c.align.max(1) as i32);
                ctx.fb.i32_store(8);
                ctx.fb.local_get(hdr_ptr);
                ctx.fb.i32_const(0);
                ctx.fb.i32_store(12);

                let data_base = ctx.fb.local(ValType::I32);
                ctx.fb.local_get(hdr_ptr);
                ctx.fb.i32_const(16);
                ctx.fb.op(0x6A);
                ctx.fb.local_set(data_base);

                let aligned_blen = ctx.fb.local(ValType::I32);
                ctx.fb.local_get(blen32);
                ctx.fb.i32_const(15);
                ctx.fb.op(0x6A);
                ctx.fb.i32_const(!15);
                ctx.fb.op(0x71);
                ctx.fb.local_set(aligned_blen);
                if c.size > 0 {
                    ctx.emit_zero_mem_dyn(data_base, aligned_blen);

                    let iv = ctx.fb.local(ValType::I32);
                    ctx.fb.i32_const(0);
                    ctx.fb.local_set(iv);
                    ctx.push_block_void();
                    ctx.push_loop_void();
                    ctx.fb.local_get(iv);
                    ctx.fb.local_get(count32);
                    ctx.fb.op(0x4F);
                    ctx.fb.br_if(1);

                    ctx.fb.local_get(s64);
                    ctx.fb.local_get(iv);
                    ctx.fb.op(0xAD);
                    ctx.fb.op(0x7C);
                    if vty != ValType::I64 {
                        ctx.fb.op(0xA7);
                        ctx.emit_canonicalize_int(&var_ty);
                    }
                    ctx.fb.local_set(ind_loc);

                    let edst = ctx.fb.local(ValType::I32);
                    ctx.fb.local_get(data_base);
                    ctx.fb.local_get(iv);
                    ctx.fb.i32_const(c.size as i32);
                    ctx.fb.op(0x6C);
                    ctx.fb.op(0x6A);
                    ctx.fb.local_set(edst);
                    ctx.emit_materialize_spawn_comp(c, edst)?;

                    ctx.fb.local_get(iv);
                    ctx.fb.i32_const(1);
                    ctx.fb.op(0x6A);
                    ctx.fb.local_set(iv);
                    ctx.fb.br(0);
                    ctx.pop_end();
                    ctx.pop_end();
                }

                ctx.fb.local_get(cur_off);
                ctx.fb.local_get(aligned_blen);
                ctx.fb.i32_const(16);
                ctx.fb.op(0x6A);
                ctx.fb.op(0x6A);
                ctx.fb.local_set(cur_off);
            }
            ctx.emit_cmd_advance(cb, tot_loc);
            ctx.pop_end();
            Ok(())
        })?;

        self.locals.restore(mark);
        self.pop_end();
        self.pop_end();
        Ok(())
    }

    fn emit_cmd_insert(
        &mut self,
        entity: &MirExpr,
        comps: &[MirSpawnComp],
        observers: &[u32],
    ) -> Result<(), KratuError> {
        let ent = self.emit_eval_to_local(entity, &MirType::Entity)?;
        self.emit_with_cmd_buf(|ctx, cb| {
            if !comps.is_empty() {
                let plen = comps_payload_len(comps);
                ctx.emit_cmd_static_record(
                    cb,
                    CmdOpcode::Insert,
                    ENTITY_REF_EXISTING,
                    plen,
                    |c, rec| {
                        c.fb.local_get(rec);
                        c.fb.local_get(ent);
                        c.fb.i64_store(16);
                        c.fb.local_get(rec);
                        c.fb.i32_const(comps.len() as i32);
                        c.fb.i32_store(24);
                        c.emit_comp_entries(rec, 32, comps)
                    },
                )?;
            }
            for &obs_idx in observers {
                ctx.emit_cmd_static_record(cb, CmdOpcode::Observe, 0, 16, |c, rec| {
                    c.fb.local_get(rec);
                    c.fb.local_get(ent);
                    c.fb.i64_store(16);
                    c.fb.local_get(rec);
                    c.fb.i32_const(obs_idx as i32);
                    c.fb.i32_store(24);
                    c.fb.local_get(rec);
                    c.fb.i32_const(i32::from(ENTITY_REF_EXISTING));
                    c.fb.i32_store(28);
                    Ok(())
                })?;
            }
            Ok(())
        })
    }

    fn emit_cmd_remove(&mut self, entity: &MirExpr, comps: &[String]) -> Result<(), KratuError> {
        let ent = self.emit_eval_to_local(entity, &MirType::Entity)?;
        self.emit_with_cmd_buf(|ctx, cb| {
            for comp_name in comps {
                let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, comp_name)?;
                ctx.emit_cmd_static_record(
                    cb,
                    CmdOpcode::Remove,
                    ENTITY_REF_EXISTING,
                    16,
                    |c, rec| {
                        c.fb.local_get(rec);
                        c.fb.local_get(ent);
                        c.fb.i64_store(16);
                        c.fb.local_get(rec);
                        c.emit_load_handle(h_idx);
                        c.fb.i32_store(24);
                        Ok(())
                    },
                )?;
            }
            Ok(())
        })
    }

    fn emit_cmd_despawn_local(&mut self, ent: u32) -> Result<(), KratuError> {
        self.emit_with_cmd_buf(|ctx, cb| {
            ctx.emit_cmd_static_record(cb, CmdOpcode::Despawn, ENTITY_REF_EXISTING, 16, |c, rec| {
                c.fb.local_get(rec);
                c.fb.local_get(ent);
                c.fb.i64_store(16);
                Ok(())
            })
        })
    }

    fn emit_cmd_set_state(&mut self, state: &str, variant: u32) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_STATE, state)?;
        self.emit_with_cmd_buf(|ctx, cb| {
            ctx.emit_cmd_static_record(cb, CmdOpcode::SetState, 0, 16, |c, rec| {
                c.fb.local_get(rec);
                c.emit_load_handle(h_idx);
                c.fb.i32_store(16);
                c.fb.local_get(rec);
                c.fb.i32_const(variant as i32);
                c.fb.i32_store(20);
                Ok(())
            })
        })
    }

    fn emit_cmd_relation(
        &mut self,
        add: bool,
        rel: &str,
        src: &MirExpr,
        dst: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_REL, rel)?;
        let src_v = self.emit_eval_to_local(src, &MirType::Entity)?;
        let dst_v = self.emit_eval_to_local(dst, &MirType::Entity)?;
        let op = if add {
            CmdOpcode::AddRelation
        } else {
            CmdOpcode::RemoveRelation
        };
        self.emit_with_cmd_buf(|ctx, cb| {
            ctx.emit_cmd_static_record(cb, op, 0, 32, |c, rec| {
                c.fb.local_get(rec);
                c.fb.local_get(src_v);
                c.fb.i64_store(16);
                c.fb.local_get(rec);
                c.fb.local_get(dst_v);
                c.fb.i64_store(24);
                c.fb.local_get(rec);
                c.emit_load_handle(h_idx);
                c.fb.i32_store(32);
                c.fb.local_get(rec);
                c.fb.i32_const(i32::from(ENTITY_REF_EXISTING));
                c.fb.i32_store8(36);
                c.fb.local_get(rec);
                c.fb.i32_const(i32::from(ENTITY_REF_EXISTING));
                c.fb.i32_store8(37);
                Ok(())
            })
        })
    }

    fn emit_cmd_trigger(
        &mut self,
        target: Option<&MirExpr>,
        event: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let tv = target
            .map(|t| self.emit_eval_to_local(t, &MirType::Entity))
            .transpose()?;
        self.emit_cmd_trigger_local(tv, event, payload)
    }

    fn emit_cmd_trigger_local(
        &mut self,
        target_local: Option<u32>,
        event: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_EVENT, event)?;
        let flags = if target_local.is_some() {
            ENTITY_REF_EXISTING
        } else {
            ENTITY_REF_ROOT
        };
        let p_ty = payload.ty();
        let blen = p_ty.size();
        let pv = self.emit_eval_to_local(payload, &p_ty)?;
        self.emit_with_cmd_buf(|ctx, cb| {
            ctx.emit_cmd_static_record(cb, CmdOpcode::Trigger, flags, 16 + blen, |c, rec| {
                c.fb.local_get(rec);
                match target_local {
                    Some(tl) => c.fb.local_get(tl),
                    None => c.fb.i64_const(0),
                }
                c.fb.i64_store(16);
                c.fb.local_get(rec);
                c.emit_load_handle(h_idx);
                c.fb.i32_store(24);
                c.fb.local_get(rec);
                c.fb.i32_const(blen as i32);
                c.fb.i32_store(28);
                if blen > 0 {
                    c.emit_store_val(rec, 32, &p_ty, pv);
                }
                Ok(())
            })
        })
    }

    fn emit_cmd_send_msg(&mut self, message: &str, payload: &MirExpr) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_MSG, message)?;
        let p_ty = payload.ty();
        let blen = p_ty.size();
        let pv = self.emit_eval_to_local(payload, &p_ty)?;
        self.emit_with_cmd_buf(|ctx, cb| {
            ctx.emit_cmd_static_record(cb, CmdOpcode::SendMsg, 0, 16 + blen, |c, rec| {
                c.fb.local_get(rec);
                c.emit_load_handle(h_idx);
                c.fb.i32_store(16);
                c.fb.local_get(rec);
                c.fb.i32_const(blen as i32);
                c.fb.i32_store(20);
                if blen > 0 {
                    c.emit_store_val(rec, 32, &p_ty, pv);
                }
                Ok(())
            })
        })
    }

    fn emit_cmd_debug_gizmo(&mut self, kind: u8, args: &[MirExpr]) -> Result<(), KratuError> {
        let (p0, p1, rad, col) = match (kind, args.len()) {
            (GIZMO_KIND_SPHERE, 3..) => (
                self.emit_eval_to_local(&args[0], &args[0].ty())?,
                None,
                Some(self.emit_eval_to_local(&args[1], &MirType::F32)?),
                self.emit_eval_to_local(&args[2], &args[2].ty())?,
            ),
            (_, 3..) => (
                self.emit_eval_to_local(&args[0], &args[0].ty())?,
                Some(self.emit_eval_to_local(&args[1], &args[1].ty())?),
                None,
                self.emit_eval_to_local(&args[2], &args[2].ty())?,
            ),
            _ => return Ok(()),
        };
        self.emit_with_cmd_buf(|ctx, cb| {
            ctx.emit_cmd_static_record(cb, CmdOpcode::DebugGizmo, 0, 48, |c, rec| {
                c.fb.local_get(rec);
                c.fb.i32_const(i32::from(kind));
                c.fb.i32_store8(16);
                if let Some(rv) = rad {
                    c.fb.local_get(rec);
                    c.fb.local_get(rv);
                    c.fb.f32_store(20);
                }
                for i in 0..3u32 {
                    c.fb.local_get(rec);
                    c.fb.local_get(p0);
                    c.fb.f32_load(i * 4);
                    c.fb.f32_store(24 + i * 4);
                }
                if let Some(p1v) = p1 {
                    for i in 0..3u32 {
                        c.fb.local_get(rec);
                        c.fb.local_get(p1v);
                        c.fb.f32_load(i * 4);
                        c.fb.f32_store(36 + i * 4);
                    }
                }
                for i in 0..4u32 {
                    c.fb.local_get(rec);
                    c.fb.local_get(col);
                    c.fb.f32_load(i * 4);
                    c.fb.f32_store(48 + i * 4);
                }
                Ok(())
            })
        })
    }

    // --- Stack-Formatted Logging (`Slot 12`) ---

    fn emit_stack_log(
        &mut self,
        level: u32,
        fmt: &str,
        args: &[MirExpr],
    ) -> Result<(), KratuError> {
        if args.is_empty() {
            let mod_name = self.mir.name.clone();
            self.emit_log_static(level, &mod_name, fmt);
            return Ok(());
        }
        let parts: Vec<&str> = fmt.split("{}").collect();
        let buf_off = self.alloc_stack(JIT_STACK_LOG_CAP as u32, 4);
        let buf = self.fb.local(ValType::I32);
        let cur = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(buf_off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(buf);
        self.fb.i32_const(0);
        self.fb.local_set(cur);

        for (i, part) in parts.iter().enumerate() {
            self.emit_log_append_str(buf, cur, part);
            if let Some(arg) = args.get(i) {
                self.emit_log_append_arg(buf, cur, arg)?;
            }
        }

        let mod_name = self.mir.name.clone();
        let (toff, tlen) = self.data.str_pool.intern(&mod_name);
        let sv0 = self.stack.scratch_off;
        let sv1 = self.stack.scratch_off + 8;
        self.fb.local_get(self.stack.sp_local);
        self.emit_str_addr(toff);
        self.fb.i32_store(sv0);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(tlen as i32);
        self.fb.i32_store(sv0 + 4);
        self.fb.local_get(self.stack.sp_local);
        self.fb.local_get(buf);
        self.fb.i32_store(sv1);
        self.fb.local_get(self.stack.sp_local);
        self.fb.local_get(cur);
        self.fb.i32_store(sv1 + 4);

        self.emit_host_ctx();
        self.fb.i32_const(level as i32);
        self.emit_scratch_addr(sv0);
        self.emit_scratch_addr(sv1);
        self.emit_slot_idx(12);
        self.fb.call_indirect(self.types.ty_slot12);
        Ok(())
    }

    fn emit_log_append_byte(&mut self, buf: u32, cur: u32, byte_expr: impl FnOnce(&mut FuncBody)) {
        self.fb.local_get(cur);
        self.fb.i32_const(JIT_STACK_LOG_CAP as i32);
        self.fb.op(0x49);
        self.push_if_void();
        self.fb.local_get(buf);
        self.fb.local_get(cur);
        self.fb.op(0x6A);
        byte_expr(&mut self.fb);
        self.fb.i32_store8(0);
        self.fb.local_get(cur);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(cur);
        self.pop_end();
    }

    /// Appends UTF-8 bytes from `src[0..src_len]` into `buf[cur..JIT_STACK_LOG_CAP]`,
    /// backing up past split UTF-8 continuation bytes (`0x80..=0xBF`) when truncated.
    fn emit_log_append_bytes(&mut self, buf: u32, cur: u32, src: u32, src_len: u32) {
        let avail = self.fb.local(ValType::I32);
        self.fb.local_get(cur);
        self.fb.i32_const(JIT_STACK_LOG_CAP as i32);
        self.fb.op(0x4F); // i32.ge_u
        self.push_if_val(ValType::I32);
        self.fb.i32_const(0);
        self.fb.else_();
        self.fb.i32_const(JIT_STACK_LOG_CAP as i32);
        self.fb.local_get(cur);
        self.fb.op(0x6B); // i32.sub
        self.pop_end();
        self.fb.local_set(avail);

        let truncated = self.fb.local(ValType::I32);
        self.fb.local_get(src_len);
        self.fb.local_get(avail);
        self.fb.op(0x4B); // i32.gt_u
        self.fb.local_set(truncated);

        let copy_len = self.fb.local(ValType::I32);
        self.fb.local_get(truncated);
        self.push_if_val(ValType::I32);
        self.fb.local_get(avail);
        self.fb.else_();
        self.fb.local_get(src_len);
        self.pop_end();
        self.fb.local_set(copy_len);

        self.fb.local_get(truncated);
        self.push_if_void();
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(copy_len);
        self.fb.op(0x45); // i32.eqz
        self.fb.br_if(1);
        self.fb.local_get(src);
        self.fb.local_get(copy_len);
        self.fb.op(0x6A);
        self.fb.i32_load8_u(0);
        self.fb.i32_const(0xC0);
        self.fb.op(0x71); // i32.and
        self.fb.i32_const(0x80);
        self.fb.op(0x47); // i32.ne
        self.fb.br_if(1);
        self.fb.local_get(copy_len);
        self.fb.i32_const(1);
        self.fb.op(0x6B); // i32.sub
        self.fb.local_set(copy_len);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();
        self.pop_end();

        let i = self.fb.local(ValType::I32);
        self.fb.i32_const(0);
        self.fb.local_set(i);
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(i);
        self.fb.local_get(copy_len);
        self.fb.op(0x4F); // i32.ge_u
        self.fb.br_if(1);
        self.fb.local_get(buf);
        self.fb.local_get(cur);
        self.fb.op(0x6A);
        self.fb.local_get(i);
        self.fb.op(0x6A);
        self.fb.local_get(src);
        self.fb.local_get(i);
        self.fb.op(0x6A);
        self.fb.i32_load8_u(0);
        self.fb.i32_store8(0);
        self.fb.local_get(i);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(i);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();

        self.fb.local_get(cur);
        self.fb.local_get(copy_len);
        self.fb.op(0x6A);
        self.fb.local_set(cur);
    }

    fn emit_log_append_str(&mut self, buf: u32, cur: u32, s: &str) {
        if s.is_empty() {
            return;
        }
        let (off, len) = self.data.str_pool.intern(s);
        let src = self.fb.local(ValType::I32);
        self.emit_str_addr(off);
        self.fb.local_set(src);
        let len_loc = self.fb.local(ValType::I32);
        self.fb.i32_const(len as i32);
        self.fb.local_set(len_loc);
        self.emit_log_append_bytes(buf, cur, src, len_loc);
    }

    fn emit_log_append_f64(&mut self, buf: u32, cur: u32, f64_l: u32) {
        self.fb.local_get(f64_l);
        self.fb.local_get(f64_l);
        self.fb.op(0x62); // f64.ne (NaN check)
        self.push_if_void();
        self.emit_log_append_str(buf, cur, "NaN");
        self.fb.else_();
        self.fb.local_get(f64_l);
        self.fb.f64_const(0.0);
        self.fb.op(0x63); // f64.lt
        self.push_if_void();
        self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b'-')));
        self.fb.local_get(f64_l);
        self.fb.op(0x9A); // f64.neg
        self.fb.local_set(f64_l);
        self.pop_end();

        self.fb.local_get(f64_l);
        self.fb.f64_const(f64::MAX);
        self.fb.op(0x64); // f64.gt
        self.push_if_void();
        self.emit_log_append_str(buf, cur, "inf");
        self.fb.else_();

        self.fb.local_get(f64_l);
        self.fb.f64_const(1e15);
        self.fb.op(0x66); // f64.ge
        self.push_if_void();
        self.emit_log_append_str(buf, cur, "<large>");
        self.fb.else_();

        let int_p = self.fb.local(ValType::I64);
        self.fb.local_get(f64_l);
        self.fb.op_fc(7); // i64.trunc_sat_f64_u
        self.fb.local_set(int_p);

        let f_raw = self.fb.local(ValType::I64);
        self.fb.local_get(f64_l);
        self.fb.local_get(int_p);
        self.fb.op(0xBA); // f64.convert_i64_u
        self.fb.op(0xA1); // f64.sub
        self.fb.f64_const(1000.0);
        self.fb.op(0xA2); // f64.mul
        self.fb.f64_const(0.5);
        self.fb.op(0xA0); // f64.add
        self.fb.op_fc(7); // i64.trunc_sat_f64_u
        self.fb.local_set(f_raw);

        // Carry handling (e.g. `1.9999` -> `f_raw == 1000` -> `2.000`).
        let carry = self.fb.local(ValType::I32);
        self.fb.local_get(f_raw);
        self.fb.i64_const(1000);
        self.fb.op(0x5A); // i64.ge_u
        self.fb.local_tee(carry);
        self.push_if_void();
        self.fb.local_get(int_p);
        self.fb.i64_const(1);
        self.fb.op(0x7C);
        self.fb.local_set(int_p);
        self.fb.local_get(f_raw);
        self.fb.i64_const(1000);
        self.fb.op(0x7D);
        self.fb.local_set(f_raw);
        self.pop_end();

        self.emit_log_append_u64(buf, cur, int_p);
        self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b'.')));
        for div in [100i64, 10, 1] {
            self.emit_log_append_byte(buf, cur, |fb| {
                fb.local_get(f_raw);
                fb.i64_const(div);
                fb.op(0x80); // i64.div_u
                fb.i64_const(10);
                fb.op(0x82); // i64.rem_u
                fb.op(0xA7); // i32.wrap_i64
                fb.i32_const(i32::from(b'0'));
                fb.op(0x6A);
            });
        }
        self.pop_end();
        self.pop_end();
        self.pop_end();
    }

    fn emit_log_append_arg(&mut self, buf: u32, cur: u32, arg: &MirExpr) -> Result<(), KratuError> {
        let ty = arg.ty();
        let val = self.emit_eval_to_local(arg, &ty)?;
        match ty {
            MirType::Bool => {
                self.fb.local_get(val);
                self.push_if_void();
                self.emit_log_append_str(buf, cur, "true");
                self.fb.else_();
                self.emit_log_append_str(buf, cur, "false");
                self.pop_end();
            }
            MirType::InlineStr(cap) => {
                let raw_len = self.fb.local(ValType::I32);
                let slen = self.fb.local(ValType::I32);
                self.fb.local_get(val);
                self.fb.i32_load(0);
                self.fb.local_tee(raw_len);
                self.fb.i32_const(cap as i32);
                self.fb.op(0x4B); // i32.gt_u
                self.push_if_val(ValType::I32);
                self.fb.i32_const(cap as i32);
                self.fb.else_();
                self.fb.local_get(raw_len);
                self.pop_end();
                self.fb.local_set(slen);

                let spay = self.fb.local(ValType::I32);
                self.fb.local_get(val);
                self.fb.i32_const(4);
                self.fb.op(0x6A);
                self.fb.local_set(spay);
                self.emit_log_append_bytes(buf, cur, spay, slen);
            }
            MirType::F32 | MirType::F64 => {
                let f64_l = self.fb.local(ValType::F64);
                self.fb.local_get(val);
                if ty == MirType::F32 {
                    self.fb.op(0xBB);
                }
                self.fb.local_set(f64_l);
                self.emit_log_append_f64(buf, cur, f64_l);
            }
            MirType::Entity => {
                self.emit_log_append_str(buf, cur, "Entity(");
                self.emit_log_append_u64(buf, cur, val);
                self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b')')));
            }
            MirType::Enum { .. } => {
                let uval = self.fb.local(ValType::I64);
                self.fb.local_get(val);
                self.fb.op(0xAD); // i64.extend_i32_u
                self.fb.local_set(uval);
                self.emit_log_append_u64(buf, cur, uval);
            }
            _ if ty.is_int() => {
                let uval = self.fb.local(ValType::I64);
                let is64 = wasm_val_type(&ty) == ValType::I64;
                if ty.is_signed_int() {
                    let s64 = self.fb.local(ValType::I64);
                    self.fb.local_get(val);
                    if !is64 {
                        self.fb.op(0xAC);
                    }
                    self.fb.local_tee(s64);
                    self.fb.i64_const(0);
                    self.fb.op(0x53);
                    self.push_if_void();
                    self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b'-')));
                    self.fb.i64_const(0);
                    self.fb.local_get(s64);
                    self.fb.op(0x7D);
                    self.fb.local_set(uval);
                    self.fb.else_();
                    self.fb.local_get(s64);
                    self.fb.local_set(uval);
                    self.pop_end();
                } else {
                    self.fb.local_get(val);
                    if !is64 {
                        self.fb.op(0xAD);
                    }
                    self.fb.local_set(uval);
                }
                self.emit_log_append_u64(buf, cur, uval);
            }
            _ if vec_lanes(&ty).is_some() => {
                let lanes = vec_lanes(&ty).unwrap_or(0);
                self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b'(')));
                let lane_f64 = self.fb.local(ValType::F64);
                for i in 0..lanes {
                    if i > 0 {
                        self.emit_log_append_str(buf, cur, ", ");
                    }
                    self.fb.local_get(val);
                    self.fb.f32_load(i * 4);
                    self.fb.op(0xBB); // f64.promote_f32
                    self.fb.local_set(lane_f64);
                    self.emit_log_append_f64(buf, cur, lane_f64);
                }
                self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b')')));
            }
            _ => self.emit_log_append_str(buf, cur, "<pod>"),
        }
        Ok(())
    }

    fn emit_log_append_u64(&mut self, buf: u32, cur: u32, val: u32) {
        let dig_off = self.alloc_stack(24, 4);
        let dptr = self.fb.local(ValType::I32);
        self.fb.local_get(self.stack.sp_local);
        self.fb.i32_const(dig_off as i32);
        self.fb.op(0x6A);
        self.fb.local_set(dptr);

        let n = self.fb.local(ValType::I64);
        let cnt = self.fb.local(ValType::I32);
        self.fb.local_get(val);
        self.fb.local_set(n);
        self.fb.i32_const(0);
        self.fb.local_set(cnt);

        self.fb.local_get(n);
        self.fb.i64_const(0);
        self.fb.op(0x51);
        self.push_if_void();
        self.emit_log_append_byte(buf, cur, |fb| fb.i32_const(i32::from(b'0')));
        self.fb.else_();
        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(n);
        self.fb.i64_const(0);
        self.fb.op(0x51);
        self.fb.br_if(1);
        self.fb.local_get(dptr);
        self.fb.local_get(cnt);
        self.fb.op(0x6A);
        self.fb.local_get(n);
        self.fb.i64_const(10);
        self.fb.op(0x82);
        self.fb.op(0xA7);
        self.fb.i32_const(i32::from(b'0'));
        self.fb.op(0x6A);
        self.fb.i32_store8(0);
        self.fb.local_get(cnt);
        self.fb.i32_const(1);
        self.fb.op(0x6A);
        self.fb.local_set(cnt);
        self.fb.local_get(n);
        self.fb.i64_const(10);
        self.fb.op(0x80);
        self.fb.local_set(n);
        self.fb.br(0);
        self.pop_end();
        self.pop_end();

        self.push_block_void();
        self.push_loop_void();
        self.fb.local_get(cnt);
        self.fb.i32_const(0);
        self.fb.op(0x4C);
        self.fb.br_if(1);
        self.fb.local_get(cnt);
        self.fb.i32_const(1);
        self.fb.op(0x6B);
        self.fb.local_set(cnt);
        self.emit_log_append_byte(buf, cur, |fb| {
            fb.local_get(dptr);
            fb.local_get(cnt);
            fb.op(0x6A);
            fb.i32_load8_u(0);
        });
        self.fb.br(0);
        self.pop_end();
        self.pop_end();
        self.pop_end();
    }

    // --- Observer Body Wrapper ---

    pub(crate) fn emit_observer_body(
        &mut self,
        obs_kind: MirObserverKind,
        event_ty: &MirType,
        body: &[MirStmt],
    ) -> Result<(), KratuError> {
        let _ = obs_kind;
        let tgt_local = 1u32;
        let payload_local = 2u32;
        let cmd_buf_local = 3u32;
        self.event_target_local = Some(tgt_local);
        if *event_ty != MirType::Unit {
            self.event_payload = Some((payload_local, event_ty.clone()));
        }
        self.cmd_buf_local = Some(cmd_buf_local);
        let _ = self.emit_stmts(body)?;
        Ok(())
    }
}

fn assign_to_binop(op: AssignOp) -> BinOp {
    match op {
        AssignOp::Assign => BinOp::Add,
        AssignOp::AddAssign => BinOp::Add,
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

fn lvalue_query_col(lv: &MirLValue) -> Option<(u32, u32)> {
    match lv {
        MirLValue::QueryCol {
            query_idx, col_idx, ..
        } => Some((*query_idx, *col_idx)),
        MirLValue::Field { base, .. } | MirLValue::Index { base, .. } => lvalue_query_col(base),
        _ => None,
    }
}

fn field_type_at_offset(ty: &MirType, offset: u32) -> Option<MirType> {
    match ty {
        MirType::Struct { fields, .. } => fields
            .iter()
            .find(|f| !f.is_padding && f.offset == offset)
            .map(|f| f.ty.clone()),
        _ => None,
    }
}

fn vec_lanes(ty: &MirType) -> Option<u32> {
    match ty {
        MirType::Vec2 => Some(2),
        MirType::Vec3 => Some(3),
        MirType::Vec4 | MirType::Quat => Some(4),
        _ => None,
    }
}

fn comps_payload_len(comps: &[MirSpawnComp]) -> u32 {
    let mut len = 16u32;
    for c in comps {
        len += 16 + align_up(c.size, 16);
    }
    len
}

fn truncate_utf8_len(bytes: &[u8], cap: usize) -> usize {
    let mut end = bytes.len().min(cap);
    while end > 0 && (bytes[end - 1] & 0b1100_0000) == 0b1000_0000 {
        let mut start = end - 1;
        while start > 0 && (bytes[start] & 0b1100_0000) == 0b1000_0000 {
            start -= 1;
        }
        let width = match bytes[start] {
            b if b < 0x80 => 1,
            b if (b & 0xE0) == 0xC0 => 2,
            b if (b & 0xF0) == 0xE0 => 3,
            b if (b & 0xF8) == 0xF0 => 4,
            _ => 1,
        };
        if start + width <= end {
            break;
        }
        end = start;
    }
    end
}

/// Emits `__wasm_apply_data_relocs` (applied idempotently once at load using `__memory_base` / `__table_base`).
pub(crate) fn build_reloc_func(
    reloc_flag_off: u32,
    data_relocs: &[u32],
    table_relocs: &[u32],
) -> Vec<u8> {
    let mut fb = FuncBody::new(0);
    let flag_ptr = fb.local(ValType::I32);
    fb.global_get(GLOBAL_MEMORY_BASE);
    if reloc_flag_off > 0 {
        fb.i32_const(reloc_flag_off as i32);
        fb.op(0x6A);
    }
    fb.local_tee(flag_ptr);
    fb.i32_load(0);
    fb.i32_const(0);
    fb.op(0x46);
    fb.if_void();
    fb.local_get(flag_ptr);
    fb.i32_const(1);
    fb.i32_store(0);

    for &off in data_relocs {
        fb.global_get(GLOBAL_MEMORY_BASE);
        if off > 0 {
            fb.i32_const(off as i32);
            fb.op(0x6A);
        }
        fb.global_get(GLOBAL_MEMORY_BASE);
        if off > 0 {
            fb.i32_const(off as i32);
            fb.op(0x6A);
        }
        fb.i32_load(0);
        fb.global_get(GLOBAL_MEMORY_BASE);
        fb.op(0x6A);
        fb.i32_store(0);
    }
    for &off in table_relocs {
        fb.global_get(GLOBAL_MEMORY_BASE);
        if off > 0 {
            fb.i32_const(off as i32);
            fb.op(0x6A);
        }
        fb.global_get(GLOBAL_MEMORY_BASE);
        if off > 0 {
            fb.i32_const(off as i32);
            fb.op(0x6A);
        }
        fb.i32_load(0);
        fb.global_get(GLOBAL_TABLE_BASE);
        fb.op(0x6A);
        fb.i32_store(0);
    }
    fb.end();
    fb.finish()
}

/// Emits `kalpa_module_init(host_api_ptr: i32, load_ctx: i32, host_ctx: i32, mod_ctx: i32) -> i32`.
pub(crate) fn build_module_init_func(data: &WasmModuleData, types: &CommonTypes) -> Vec<u8> {
    let mut fb = FuncBody::new(4);
    let orig_sp = fb.local(ValType::I32);
    let sp = fb.local(ValType::I32);
    fb.global_get(GLOBAL_STACK_POINTER);
    fb.local_set(orig_sp);
    fb.local_get(orig_sp);
    fb.i32_const(32);
    fb.op(0x6B);
    fb.local_tee(sp);
    fb.global_set(GLOBAL_STACK_POINTER);

    let rt_ptr = fb.local(ValType::I32);
    fb.global_get(GLOBAL_MEMORY_BASE);
    if data.rt_off > 0 {
        fb.i32_const(data.rt_off as i32);
        fb.op(0x6A);
    }
    fb.local_set(rt_ptr);

    for word in 0..(WASM_HOST_API_SIZE / 4) {
        let off = word * 4;
        fb.local_get(rt_ptr);
        fb.local_get(0);
        fb.i32_load(off);
        fb.i32_store(off);
    }
    fb.local_get(rt_ptr);
    fb.local_get(2); // host_ctx
    fb.i32_store(RT_HOST_CTX_OFFSET);
    fb.local_get(rt_ptr);
    fb.local_get(3); // mod_ctx
    fb.i32_store(RT_MOD_CTX_OFFSET);

    let status = fb.local(ValType::I32);
    fb.i32_const(0);
    fb.local_set(status);

    let emit_resolve =
        |fb: &mut FuncBody, idx: usize, hkey_kind: u32, str_off: u32, str_len: u32, hash: u64| {
            fb.local_get(sp);
            fb.global_get(GLOBAL_MEMORY_BASE);
            fb.i32_const((data.strs_base_off() + str_off) as i32);
            fb.op(0x6A);
            fb.i32_store(0);
            fb.local_get(sp);
            fb.i32_const(str_len as i32);
            fb.i32_store(4);

            fb.local_get(2); // host_ctx
            fb.i32_const(hkey_kind as i32);
            fb.local_get(sp);
            fb.i64_const(hash as i64);
            fb.local_get(rt_ptr);
            fb.i32_const((RT_HANDLES_OFFSET + (idx as u32) * 4) as i32);
            fb.op(0x6A);
            fb.local_get(rt_ptr);
            fb.i32_load(12); // Slot 1 (8 + 1 * 4)
            fb.call_indirect(types.ty_slot1);
            fb.local_set(status);
        };

    let check_ok = |fb: &mut FuncBody, status_local: u32| {
        fb.local_get(status_local);
        fb.i32_const(0);
        fb.op(0x47);
        fb.if_void();
        fb.local_get(orig_sp);
        fb.global_set(GLOBAL_STACK_POINTER);
        fb.local_get(status_local);
        fb.ret();
        fb.end();
    };
    let apply_patch = |fb: &mut FuncBody, patch: &super::data::WasmHandlePatch| {
        if let Some(abs_off) = data.patch_abs_offset(patch) {
            fb.global_get(GLOBAL_MEMORY_BASE);
            if abs_off > 0 {
                fb.i32_const(abs_off as i32);
                fb.op(0x6A);
            }
            fb.local_get(rt_ptr);
            fb.i32_load(RT_HANDLES_OFFSET + patch.handle_idx * 4);
            fb.i32_store(0);
        }
    };

    for patch in &data.pre_type_reg_patches {
        let idx = patch.handle_idx as usize;
        let (hk, (soff, slen)) = &data.handles[idx];
        emit_resolve(&mut fb, idx, hk.kind, *soff, *slen, hk.expected_hash);
        check_ok(&mut fb, status);
        apply_patch(&mut fb, patch);
    }

    if let (true, Some(p1_off)) = (data.has_locals, data.md_p1_off) {
        fb.local_get(1); // load_ctx
        fb.global_get(GLOBAL_MEMORY_BASE);
        if p1_off > 0 {
            fb.i32_const(p1_off as i32);
            fb.op(0x6A);
        }
        fb.local_get(rt_ptr);
        fb.i32_load(8); // Slot 0 (8 + 0 * 4)
        fb.call_indirect(types.ty_slot0);
        fb.local_set(status);
        check_ok(&mut fb, status);
    }

    for (idx, (hk, (soff, slen))) in data.handles.iter().enumerate() {
        emit_resolve(&mut fb, idx, hk.kind, *soff, *slen, hk.expected_hash);
        check_ok(&mut fb, status);
    }
    for patch in &data.post_type_reg_patches {
        apply_patch(&mut fb, patch);
    }

    if data.has_runnables || !data.has_locals {
        fb.local_get(1); // load_ctx
        fb.global_get(GLOBAL_MEMORY_BASE);
        if data.md_p2_off > 0 {
            fb.i32_const(data.md_p2_off as i32);
            fb.op(0x6A);
        }
        fb.local_get(rt_ptr);
        fb.i32_load(8); // Slot 0 (8 + 0 * 4)
        fb.call_indirect(types.ty_slot0);
        fb.local_set(status);
    }

    fb.local_get(orig_sp);
    fb.global_set(GLOBAL_STACK_POINTER);
    fb.local_get(status);
    fb.finish()
}
