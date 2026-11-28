//! Cranelift IR emission for `init_func`, systems, observers, helpers, queries, statements, and stack logs.

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types as clif_types;
use cranelift_codegen::ir::{self, AtomicRmwOp, InstBuilder, MemFlagsData, StackSlot, Value};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, FOR_EACH_PAR, FOR_EACH_SEQ, LOG_LEVEL_ERROR, LOG_LEVEL_TRACE,
};

use super::data::{ModuleData, RT_HANDLES_OFFSET, RT_HOST_CTX_OFFSET, RT_MOD_CTX_OFFSET};
use super::expr::{
    alloc_stack_slot, clif_scalar_type, emit_mem_zero, load_val_from_mem, store_val_to_mem,
    vec_lanes,
};
use super::types::{JIT_LOOP_FUEL, JIT_STACK_LOG_CAP, KratuError};
use crate::mir::{
    AssignOp, BinOp, MirExpr, MirHelperFn, MirLValue, MirModule, MirObserver, MirPattern,
    MirQueryAccess, MirQueryChain, MirSink, MirStmt, MirSystem, MirType,
};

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
    pub(crate) fn read(&self, ctx: &mut FnEmitCtx<'_, '_>) -> Value {
        match self {
            Self::Scalar { var, .. } => ctx.builder.use_var(*var),
            Self::Stack { slot, ptr_ty } => ctx.builder.ins().stack_addr(*ptr_ty, *slot, 0),
            Self::Ptr { addr, ty } => load_val_from_mem(&mut ctx.builder, *addr, ty),
            Self::UserDataScalar {
                ud_ptr, offset, ty, ..
            } => {
                let cty = clif_scalar_type(ty).unwrap_or(ctx.ptr_ty);
                ctx.builder
                    .ins()
                    .load(cty, MemFlagsData::new(), *ud_ptr, *offset)
            }
            Self::UserDataPtr { ud_ptr, offset } => {
                ctx.builder
                    .ins()
                    .load(ctx.ptr_ty, MemFlagsData::new(), *ud_ptr, *offset)
            }
        }
    }

    pub(crate) fn ensure_addr(&self, ctx: &mut FnEmitCtx<'_, '_>, ty: &MirType) -> Value {
        match self {
            Self::Stack { slot, ptr_ty } => ctx.builder.ins().stack_addr(*ptr_ty, *slot, 0),
            Self::Ptr { addr, .. } => *addr,
            Self::UserDataPtr { ud_ptr, offset } => {
                ctx.builder
                    .ins()
                    .load(ctx.ptr_ty, MemFlagsData::new(), *ud_ptr, *offset)
            }
            Self::UserDataScalar { ud_ptr, offset, .. } => {
                ctx.builder.ins().iadd_imm_s(*ud_ptr, i64::from(*offset))
            }
            Self::Scalar { var, .. } => {
                let (sz, al) = ty.layout();
                let ss = alloc_stack_slot(&mut ctx.builder, sz, al);
                let p = ctx.builder.ins().stack_addr(ctx.ptr_ty, ss, 0);
                let v = ctx.builder.use_var(*var);
                store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, p, ty, v);
                p
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct ChunkColRuntime {
    pub(crate) col_idx: u32,
    pub(crate) row_ptr: Option<Value>,
    pub(crate) opt_is_some: Option<Value>,
    pub(crate) changed_ticks_base: Option<Value>,
    pub(crate) row_idx: Option<Value>,
}

pub(crate) type MatchExprArm = (MirPattern, Vec<MirStmt>, Option<Box<MirExpr>>);

pub(crate) struct SharedEmitEnv<'a> {
    pub(crate) mir: &'a MirModule,
    pub(crate) helper_funcs: &'a HashMap<String, FuncId>,
    pub(crate) host_syms: &'a HashMap<&'a str, *const u8>,
    pub(crate) leaf_funcs: HashMap<String, FuncId>,
    pub(crate) chunk_cb_queue: Vec<PendingChunkCb>,
    pub(crate) next_cb_id: u32,
}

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

#[derive(Clone)]
pub(crate) struct CaptureItem {
    pub(crate) name: String,
    pub(crate) ty: MirType,
    pub(crate) offset: i32,
    pub(crate) is_scalar: bool,
    pub(crate) mutable: bool,
}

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

#[derive(Clone, Copy)]
pub(crate) struct LoopTargets {
    pub(crate) step_block: ir::Block,
    pub(crate) exit_block: ir::Block,
}

pub(crate) struct FnEmitCtx<'a, 'b> {
    pub(crate) module: &'a mut JITModule,
    pub(crate) data: &'a mut ModuleData,
    pub(crate) mir: &'a MirModule,
    pub(crate) builder: FunctionBuilder<'b>,
    pub(crate) ptr_ty: ir::Type,
    pub(crate) call_conv: CallConv,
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
}

impl<'a, 'b> FnEmitCtx<'a, 'b> {
    pub(crate) fn new<'e>(
        module: &'a mut JITModule,
        data: &'a mut ModuleData,
        mir: &'a MirModule,
        mut builder: FunctionBuilder<'b>,
        in_state_map: &'a HashMap<String, u32>,
        env: &'a mut SharedEmitEnv<'e>,
    ) -> Self
    where
        'e: 'a,
    {
        let ptr_ty = module.target_config().pointer_type();
        let call_conv = module.target_config().default_call_conv;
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
            call_conv,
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
            helper_funcs: env.helper_funcs,
            leaf_funcs: &mut env.leaf_funcs,
            host_syms: env.host_syms,
            chunk_cb_queue: &mut env.chunk_cb_queue,
            next_cb_id: &mut env.next_cb_id,
            helper_ret_out: None,
            is_chunk_cb: false,
        }
    }

    pub(crate) fn init_fuel(&mut self) {
        let f = self
            .builder
            .ins()
            .iconst(clif_types::I32, i64::from(JIT_LOOP_FUEL));
        self.builder.def_var(self.loop_fuel_var, f);
    }

    pub(crate) fn rt_ptr(&mut self) -> Value {
        self.builder.ins().symbol_value(self.ptr_ty, self.rt_gv)
    }

    pub(crate) fn load_slot(&mut self, slot: usize) -> Value {
        let rt = self.rt_ptr();
        self.builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), rt, (slot * 8) as i32)
    }

    pub(crate) fn load_host_ctx(&mut self) -> Value {
        let rt = self.rt_ptr();
        self.builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::new(), rt, RT_HOST_CTX_OFFSET)
    }

    pub(crate) fn load_handle(&mut self, h_idx: u32) -> Value {
        let rt = self.rt_ptr();
        let off = RT_HANDLES_OFFSET + (h_idx as i32) * 4;
        self.builder
            .ins()
            .load(clif_types::I32, MemFlagsData::new(), rt, off)
    }

    pub(crate) fn call_res_ptr(&mut self, res_idx: u32, is_mut: bool) -> Result<Value, KratuError> {
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(self.builder.ins().iconst(self.ptr_ty, 0));
        };
        let fn_ptr = self.load_slot(4);
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, fn_ptr, 0);
        let call_b = self.builder.create_block();
        let null_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, self.ptr_ty);
        self.builder.ins().brif(is_null, null_b, &[], call_b, &[]);

        self.builder.switch_to_block(null_b);
        self.builder.seal_block(null_b);
        let z = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.ins().jump(merge_b, &[z.into()]);

        self.builder.switch_to_block(call_b);
        self.builder.seal_block(call_b);
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(clif_types::I32));
        sig.params.push(ir::AbiParam::new(clif_types::I8));
        sig.returns.push(ir::AbiParam::new(self.ptr_ty));
        let sig_ref = self.builder.import_signature(sig);
        let ridx_v = self
            .builder
            .ins()
            .iconst(clif_types::I32, i64::from(res_idx));
        let mut_v = self.builder.ins().iconst(clif_types::I8, i64::from(is_mut));
        let call = self
            .builder
            .ins()
            .call_indirect(sig_ref, fn_ptr, &[sys_ctx, ridx_v, mut_v]);
        let res = self.builder.inst_results(call)[0];
        self.builder.ins().jump(merge_b, &[res.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    pub(crate) fn call_slot5_entity_get(
        &mut self,
        query_idx: u32,
        entity: Value,
        term_idx: u32,
        is_mut: bool,
    ) -> Result<Value, KratuError> {
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(self.builder.ins().iconst(self.ptr_ty, 0));
        };
        let fn_ptr = self.load_slot(5);
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, fn_ptr, 0);
        let call_b = self.builder.create_block();
        let null_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, self.ptr_ty);
        self.builder.ins().brif(is_null, null_b, &[], call_b, &[]);

        self.builder.switch_to_block(null_b);
        self.builder.seal_block(null_b);
        let z = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.ins().jump(merge_b, &[z.into()]);

        self.builder.switch_to_block(call_b);
        self.builder.seal_block(call_b);
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(clif_types::I32));
        sig.params.push(ir::AbiParam::new(clif_types::I64));
        sig.params.push(ir::AbiParam::new(clif_types::I32));
        sig.params.push(ir::AbiParam::new(clif_types::I8));
        sig.returns.push(ir::AbiParam::new(self.ptr_ty));
        let sig_ref = self.builder.import_signature(sig);
        let qv = self
            .builder
            .ins()
            .iconst(clif_types::I32, i64::from(query_idx));
        let tv = self
            .builder
            .ins()
            .iconst(clif_types::I32, i64::from(term_idx));
        let mv = self.builder.ins().iconst(clif_types::I8, i64::from(is_mut));
        let call =
            self.builder
                .ins()
                .call_indirect(sig_ref, fn_ptr, &[sys_ctx, qv, entity, tv, mv]);
        let res = self.builder.inst_results(call)[0];
        self.builder.ins().jump(merge_b, &[res.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    pub(crate) fn call_slot6_cmd_grow(
        &mut self,
        cmd_buf_ptr: Value,
        min_bytes: Value,
    ) -> Result<Value, KratuError> {
        let Some(sys_ctx) = self.sys_ctx else {
            return Ok(self.builder.ins().iconst(clif_types::I32, 2));
        };
        let fn_ptr = self.load_slot(6);
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, fn_ptr, 0);
        let call_b = self.builder.create_block();
        let null_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, clif_types::I32);
        self.builder.ins().brif(is_null, null_b, &[], call_b, &[]);

        self.builder.switch_to_block(null_b);
        self.builder.seal_block(null_b);
        let err = self.builder.ins().iconst(clif_types::I32, 2);
        self.builder.ins().jump(merge_b, &[err.into()]);

        self.builder.switch_to_block(call_b);
        self.builder.seal_block(call_b);
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.returns.push(ir::AbiParam::new(clif_types::I32));
        let sig_ref = self.builder.import_signature(sig);
        let call =
            self.builder
                .ins()
                .call_indirect(sig_ref, fn_ptr, &[sys_ctx, cmd_buf_ptr, min_bytes]);
        let res = self.builder.inst_results(call)[0];
        self.builder.ins().jump(merge_b, &[res.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    pub(crate) fn call_slot12_log(
        &mut self,
        level: u32,
        target: &str,
        msg_ptr: Value,
        msg_len: Value,
    ) {
        let fn_ptr = self.load_slot(12);
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, fn_ptr, 0);
        let call_b = self.builder.create_block();
        let done_b = self.builder.create_block();
        self.builder.ins().brif(is_null, done_b, &[], call_b, &[]);

        self.builder.switch_to_block(call_b);
        self.builder.seal_block(call_b);
        let host_ctx = self.load_host_ctx();
        let (toff, tlen) = self.data.str_pool.intern(target);
        let sbase = self.builder.ins().symbol_value(self.ptr_ty, self.strs_gv);
        let tptr = self.builder.ins().iadd_imm_s(sbase, i64::from(toff));
        let tlen_v = self.builder.ins().iconst(self.ptr_ty, i64::from(tlen));
        let lvl_v = self.builder.ins().iconst(clif_types::I32, i64::from(level));

        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(clif_types::I32));
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        sig.params.push(ir::AbiParam::new(self.ptr_ty));
        let sig_ref = self.builder.import_signature(sig);
        self.builder.ins().call_indirect(
            sig_ref,
            fn_ptr,
            &[host_ctx, lvl_v, tptr, tlen_v, msg_ptr, msg_len],
        );
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(done_b);
        self.builder.seal_block(done_b);
    }

    pub(crate) fn emit_log_static(&mut self, level: u32, target: &str, msg: &str) {
        let (moff, mlen) = self.data.str_pool.intern(msg);
        let sbase = self.builder.ins().symbol_value(self.ptr_ty, self.strs_gv);
        let mptr = self.builder.ins().iadd_imm_s(sbase, i64::from(moff));
        let mlen_v = self.builder.ins().iconst(self.ptr_ty, i64::from(mlen));
        self.call_slot12_log(level, target, mptr, mlen_v);
    }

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
                Ok(col
                    .opt_is_some
                    .unwrap_or_else(|| self.builder.ins().iconst(clif_types::I8, 1)))
            }
            Some(ActiveQuery::Entity { target_bits }) => {
                let p = self.call_slot5_entity_get(q_idx, target_bits, term_idx, false)?;
                Ok(self.builder.ins().icmp_imm_s(IntCC::NotEqual, p, 0))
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
                let ptr = col
                    .row_ptr
                    .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0));
                Ok(load_val_from_mem(&mut self.builder, ptr, ty))
            }
            Some(ActiveQuery::Entity { target_bits }) => {
                if *ty == MirType::Unit {
                    return Ok(self.builder.ins().iconst(clif_types::I8, 0));
                }
                let ptr = self.call_slot5_entity_get(q_idx, target_bits, term_idx, false)?;
                Ok(if let Some(cty) = clif_scalar_type(ty) {
                    let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
                    let ok_b = self.builder.create_block();
                    let null_b = self.builder.create_block();
                    let merge_b = self.builder.create_block();
                    self.builder.append_block_param(merge_b, cty);
                    self.builder.ins().brif(is_null, null_b, &[], ok_b, &[]);
                    self.builder.switch_to_block(null_b);
                    self.builder.seal_block(null_b);
                    let z = self.zero_val(ty);
                    self.builder.ins().jump(merge_b, &[z.into()]);
                    self.builder.switch_to_block(ok_b);
                    self.builder.seal_block(ok_b);
                    let v = self.builder.ins().load(cty, MemFlagsData::new(), ptr, 0);
                    self.builder.ins().jump(merge_b, &[v.into()]);
                    self.builder.switch_to_block(merge_b);
                    self.builder.seal_block(merge_b);
                    self.builder.block_params(merge_b)[0]
                } else {
                    let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
                    let ok_b = self.builder.create_block();
                    let null_b = self.builder.create_block();
                    let merge_b = self.builder.create_block();
                    self.builder.append_block_param(merge_b, self.ptr_ty);
                    self.builder.ins().brif(is_null, null_b, &[], ok_b, &[]);
                    self.builder.switch_to_block(null_b);
                    self.builder.seal_block(null_b);
                    let z = self.zero_val(ty);
                    self.builder.ins().jump(merge_b, &[z.into()]);
                    self.builder.switch_to_block(ok_b);
                    self.builder.seal_block(ok_b);
                    self.builder.ins().jump(merge_b, &[ptr.into()]);
                    self.builder.switch_to_block(merge_b);
                    self.builder.seal_block(merge_b);
                    self.builder.block_params(merge_b)[0]
                })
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
                Ok(col
                    .row_ptr
                    .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0)))
            }
            Some(ActiveQuery::Entity { target_bits }) => {
                // Lazy `is_mut = 1` Slot 5 call inside write branch!
                self.call_slot5_entity_get(q_idx, target_bits, term_idx, true)
            }
            None => Err(KratuError::Codegen(format!("inactive mut query {q_idx}"))),
        }
    }

    fn mark_query_col_dirty(&mut self, q_idx: u32, col_idx: u32) {
        let Some(ActiveQuery::Chunk { cols, .. }) = self.queries.get(&q_idx).cloned() else {
            return;
        };
        if let Some(dm_var) = self.dirty_mask_var
            && col_idx < 63
        {
            let cur = self.builder.use_var(dm_var);
            let bit = self.builder.ins().iconst(clif_types::I64, 1i64 << col_idx);
            let next = self.builder.ins().bor(cur, bit);
            self.builder.def_var(dm_var, next);
        }
        if let Some(col) = cols.iter().find(|c| c.col_idx == col_idx)
            && let (Some(cticks), Some(row_idx), Some(this_run)) = (
                col.changed_ticks_base,
                col.row_idx,
                self.chunk_this_run_tick,
            )
        {
            let non_null = self.builder.ins().icmp_imm_s(IntCC::NotEqual, cticks, 0);
            let stamp_b = self.builder.create_block();
            let done_b = self.builder.create_block();
            self.builder.ins().brif(non_null, stamp_b, &[], done_b, &[]);
            self.builder.switch_to_block(stamp_b);
            self.builder.seal_block(stamp_b);
            let off = self.builder.ins().imul_imm_s(row_idx, 4);
            let tp = self.builder.ins().iadd(cticks, off);
            self.builder
                .ins()
                .store(MemFlagsData::new(), this_run, tp, 0);
            self.builder.ins().jump(done_b, &[]);
            self.builder.switch_to_block(done_b);
            self.builder.seal_block(done_b);
        }
    }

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
                    return Ok(false);
                }
                if let Some(cty) = clif_scalar_type(ty) {
                    let v = self.eval_expr(expr)?;
                    let var = self.builder.declare_var(cty);
                    self.builder.def_var(var, v);
                    self.locals.insert(
                        name.clone(),
                        LocalBinding::Scalar {
                            var,
                            ty: ty.clone(),
                            mutable: *mutable,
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
                Ok(false)
            }
            MirStmt::Assign { target, op, expr } => {
                self.emit_assign(target, *op, expr)?;
                Ok(false)
            }
            MirStmt::Spawn(sp) => {
                self.emit_cmd_spawn(sp)?;
                Ok(false)
            }
            MirStmt::SpawnBatch {
                var,
                start,
                end,
                inclusive,
                item,
            } => {
                self.emit_cmd_spawn_batch(var, start, end, *inclusive, item)?;
                Ok(false)
            }
            MirStmt::Insert { entity, comps } => {
                self.emit_cmd_insert(entity, comps)?;
                Ok(false)
            }
            MirStmt::Remove { entity, comps } => {
                self.emit_cmd_remove(entity, comps)?;
                Ok(false)
            }
            MirStmt::Despawn { entity } => {
                let ent = self.eval_expr(entity)?;
                self.emit_cmd_despawn_val(ent)?;
                Ok(false)
            }
            MirStmt::SetState { state, variant } => {
                self.emit_cmd_set_state(state, *variant)?;
                Ok(false)
            }
            MirStmt::AddRelation { rel, src, dst } => {
                self.emit_cmd_relation(true, rel, src, dst)?;
                Ok(false)
            }
            MirStmt::RemoveRelation { rel, src, dst } => {
                self.emit_cmd_relation(false, rel, src, dst)?;
                Ok(false)
            }
            MirStmt::Trigger {
                target,
                event,
                payload,
            } => {
                self.emit_cmd_trigger(target.as_ref(), event, payload)?;
                Ok(false)
            }
            MirStmt::SendMsg { message, payload } => {
                self.emit_cmd_send_msg(message, payload)?;
                Ok(false)
            }
            MirStmt::QueryChain(q) => {
                let res = self.emit_query_chain(q, false)?;
                if let Some(bname) = &q.bind_result {
                    let ty = q.sink.result_type();
                    if let Some(cty) = clif_scalar_type(&ty) {
                        let var = self.builder.declare_var(cty);
                        self.builder.def_var(var, res);
                        self.locals.insert(
                            bname.clone(),
                            LocalBinding::Scalar {
                                var,
                                ty,
                                mutable: false,
                            },
                        );
                    } else {
                        let (sz, al) = ty.layout();
                        let ss = alloc_stack_slot(&mut self.builder, sz, al);
                        let addr = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                        store_val_to_mem(&mut self.builder, self.ptr_ty, addr, &ty, res);
                        self.locals.insert(
                            bname.clone(),
                            LocalBinding::Stack {
                                slot: ss,
                                ptr_ty: self.ptr_ty,
                            },
                        );
                    }
                }
                Ok(false)
            }
            MirStmt::Log { level, fmt, args } => {
                self.emit_stack_log(*level, fmt, args)?;
                Ok(false)
            }
            MirStmt::Assert { cond, msg } => {
                let c = self.eval_expr(cond)?;
                let fail_b = self.builder.create_block();
                let ok_b = self.builder.create_block();
                self.builder.ins().brif(c, ok_b, &[], fail_b, &[]);
                self.builder.switch_to_block(fail_b);
                self.builder.seal_block(fail_b);
                self.emit_log_static(LOG_LEVEL_ERROR, &self.mir.name.clone(), msg);
                self.builder.ins().jump(ok_b, &[]);
                self.builder.switch_to_block(ok_b);
                self.builder.seal_block(ok_b);
                Ok(false)
            }
            MirStmt::DebugGizmo { kind, args } => {
                self.emit_cmd_debug_gizmo(*kind, args)?;
                Ok(false)
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.eval_expr(cond)?;
                let then_b = self.builder.create_block();
                let else_b = self.builder.create_block();
                let merge_b = self.builder.create_block();
                self.builder.ins().brif(c, then_b, &[], else_b, &[]);

                self.builder.switch_to_block(then_b);
                self.builder.seal_block(then_b);
                let then_term = self.emit_stmts(then_body)?;
                if !then_term {
                    self.builder.ins().jump(merge_b, &[]);
                }

                self.builder.switch_to_block(else_b);
                self.builder.seal_block(else_b);
                let else_term = self.emit_stmts(else_body)?;
                if !else_term {
                    self.builder.ins().jump(merge_b, &[]);
                }

                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                Ok(then_term && else_term)
            }
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => {
                let sv = self.eval_expr(scrutinee)?;
                let merge_b = self.builder.create_block();
                let mut all_term = !arms.is_empty();
                for (pat, body) in arms {
                    let next_arm = self.builder.create_block();
                    let arm_b = self.builder.create_block();
                    let (matched, opt_bind) = self.test_pattern(sv, scrutinee_ty, pat)?;
                    self.builder.ins().brif(matched, arm_b, &[], next_arm, &[]);

                    self.builder.switch_to_block(arm_b);
                    self.builder.seal_block(arm_b);
                    let saved = opt_bind.as_ref().and_then(|(n, b)| {
                        self.locals
                            .insert(n.clone(), b.clone())
                            .map(|p| (n.clone(), p))
                    });
                    let term = self.emit_stmts(body)?;
                    if let Some((n, _)) = opt_bind {
                        if let Some((_, prev)) = saved {
                            self.locals.insert(n, prev);
                        } else {
                            self.locals.remove(&n);
                        }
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
                Ok(all_term)
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                self.emit_for_range(var, start, end, *inclusive, body)?;
                Ok(false)
            }
            MirStmt::Break => {
                if let Some(t) = self.loop_stack.last().copied() {
                    self.builder.ins().jump(t.exit_block, &[]);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            MirStmt::Continue => {
                if let Some(t) = self.loop_stack.last().copied() {
                    self.builder.ins().jump(t.step_block, &[]);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            MirStmt::Return(expr) => {
                self.emit_return(expr.as_ref())?;
                Ok(true)
            }
        }
    }

    fn emit_return(&mut self, expr: Option<&MirExpr>) -> Result<(), KratuError> {
        if self.is_chunk_cb {
            let dm = self
                .dirty_mask_var
                .map(|v| self.builder.use_var(v))
                .unwrap_or_else(|| self.builder.ins().iconst(clif_types::I64, 0));
            self.builder.ins().return_(&[dm]);
            return Ok(());
        }
        if let Some((out_ptr, ret_ty)) = self.helper_ret_out.clone() {
            if let Some(e) = expr {
                self.eval_into_mem(e, out_ptr, Some(&ret_ty))?;
            }
            self.builder.ins().return_(&[]);
        } else if let Some(e) = expr {
            let ty = e.ty();
            if ty == MirType::Unit {
                let _ = self.eval_expr(e)?;
                self.builder.ins().return_(&[]);
            } else {
                let v = self.eval_expr(e)?;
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
        let lhs_ty = lvalue_ty(target);
        let rhs_ty = expr.ty();
        // Fast SSA path for local scalar variables.
        if let MirLValue::Local { name, .. } = target
            && let Some(binding) = self.locals.get(name).cloned()
        {
            match binding {
                LocalBinding::Scalar { var, ty, .. } => {
                    let rv = self.eval_expr(expr)?;
                    let new_v = if op == AssignOp::Assign {
                        rv
                    } else {
                        let lv = self.builder.use_var(var);
                        self.apply_binary_vals(assign_to_binop(op), &ty, lv, &rhs_ty, rv, &ty)?
                    };
                    self.builder.def_var(var, new_v);
                    return Ok(());
                }
                LocalBinding::UserDataScalar {
                    ud_ptr, offset, ty, ..
                } => {
                    let rv = self.eval_expr(expr)?;
                    let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                    let new_v = if op == AssignOp::Assign {
                        rv
                    } else {
                        let lv = self
                            .builder
                            .ins()
                            .load(cty, MemFlagsData::new(), ud_ptr, offset);
                        self.apply_binary_vals(assign_to_binop(op), &ty, lv, &rhs_ty, rv, &ty)?
                    };
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), new_v, ud_ptr, offset);
                    return Ok(());
                }
                _ => {}
            }
        }

        let (addr, qinfo) = self.eval_lvalue_addr(target)?;
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, addr, 0);
        let write_b = self.builder.create_block();
        let done_b = self.builder.create_block();
        self.builder.ins().brif(is_null, done_b, &[], write_b, &[]);

        self.builder.switch_to_block(write_b);
        self.builder.seal_block(write_b);
        if op == AssignOp::Assign {
            self.eval_into_mem(expr, addr, Some(&lhs_ty))?;
        } else {
            let rv = self.eval_expr(expr)?;
            let lv = load_val_from_mem(&mut self.builder, addr, &lhs_ty);
            let res =
                self.apply_binary_vals(assign_to_binop(op), &lhs_ty, lv, &rhs_ty, rv, &lhs_ty)?;
            store_val_to_mem(&mut self.builder, self.ptr_ty, addr, &lhs_ty, res);
        }
        if let Some((q_idx, _term_idx, col_idx)) = qinfo {
            self.mark_query_col_dirty(q_idx, col_idx);
        }
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(done_b);
        self.builder.seal_block(done_b);
        Ok(())
    }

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

        let s_val = self.eval_expr(start)?;
        let e_val = self.eval_expr(end)?;
        let idx_var = self.builder.declare_var(cty);
        self.builder.def_var(idx_var, s_val);

        let saved_local = self.locals.insert(
            var_name.to_owned(),
            LocalBinding::Scalar {
                var: idx_var,
                ty: var_ty,
                mutable: false,
            },
        );

        let hdr = self.builder.create_block();
        let body_b = self.builder.create_block();
        let step_b = self.builder.create_block();
        let inc_b = self.builder.create_block();
        let fuel_exhaust_b = self.builder.create_block();
        let exit_b = self.builder.create_block();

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
        let fuel = self.builder.use_var(self.loop_fuel_var);
        let out_of_fuel = self.builder.ins().icmp_imm_u(IntCC::Equal, fuel, 0);
        self.builder
            .ins()
            .brif(out_of_fuel, fuel_exhaust_b, &[], inc_b, &[]);

        self.builder.switch_to_block(fuel_exhaust_b);
        self.builder.seal_block(fuel_exhaust_b);
        self.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "loop fuel exhausted");
        self.builder.ins().jump(exit_b, &[]);

        self.builder.switch_to_block(inc_b);
        self.builder.seal_block(inc_b);
        let new_fuel = self.builder.ins().iadd_imm_s(fuel, -1);
        self.builder.def_var(self.loop_fuel_var, new_fuel);
        let cur2 = self.builder.use_var(idx_var);
        if inclusive {
            let at_end = self.builder.ins().icmp(IntCC::Equal, cur2, e_val);
            let do_inc = self.builder.create_block();
            self.builder.ins().brif(at_end, exit_b, &[], do_inc, &[]);
            self.builder.switch_to_block(do_inc);
            self.builder.seal_block(do_inc);
            let next = self.builder.ins().iadd_imm_s(cur2, 1);
            self.builder.def_var(idx_var, next);
            self.builder.ins().jump(hdr, &[]);
        } else {
            let next = self.builder.ins().iadd_imm_s(cur2, 1);
            self.builder.def_var(idx_var, next);
            self.builder.ins().jump(hdr, &[]);
        }
        self.builder.seal_block(hdr);

        self.builder.switch_to_block(exit_b);
        self.builder.seal_block(exit_b);

        if let Some(prev) = saved_local {
            self.locals.insert(var_name.to_owned(), prev);
        } else {
            self.locals.remove(var_name);
        }
        Ok(())
    }

    pub(crate) fn test_pattern(
        &mut self,
        sv: Value,
        sty: &MirType,
        pat: &MirPattern,
    ) -> Result<(Value, Option<(String, LocalBinding)>), KratuError> {
        match pat {
            MirPattern::Wildcard => Ok((self.builder.ins().iconst(clif_types::I8, 1), None)),
            MirPattern::Int(imm) => {
                let eq = self.builder.ins().icmp_imm_s(IntCC::Equal, sv, *imm);
                Ok((eq, None))
            }
            MirPattern::Bool(b) => {
                let nonzero = self.builder.ins().icmp_imm_u(IntCC::NotEqual, sv, 0);
                let res = if *b {
                    nonzero
                } else {
                    let one = self.builder.ins().iconst(clif_types::I8, 1);
                    self.builder.ins().bxor(nonzero, one)
                };
                Ok((res, None))
            }
            MirPattern::EnumVariant(d) => {
                let eq = self
                    .builder
                    .ins()
                    .icmp_imm_u(IntCC::Equal, sv, i64::from(*d));
                Ok((eq, None))
            }
            MirPattern::None => {
                let MirType::Option(inner) = sty else {
                    return Ok((self.builder.ins().iconst(clif_types::I8, 0), None));
                };
                let is_some = self.option_is_some_val(inner, sv);
                let one = self.builder.ins().iconst(clif_types::I8, 1);
                Ok((self.builder.ins().bxor(is_some, one), None))
            }
            MirPattern::Some { binding, inner } => {
                let MirType::Option(inner_ty) = sty else {
                    return Ok((self.builder.ins().iconst(clif_types::I8, 0), None));
                };
                let is_some = self.option_is_some_val(inner_ty, sv);
                let unwrapped = self.option_unwrap_val(inner_ty, sv);
                let (inner_ok, inner_bind) = self.test_pattern(unwrapped, inner_ty, inner)?;
                let both = self.builder.ins().band(is_some, inner_ok);
                let out_bind = if let Some(bname) = binding {
                    if let Some(cty) = clif_scalar_type(inner_ty) {
                        let var = self.builder.declare_var(cty);
                        self.builder.def_var(var, unwrapped);
                        Some((
                            bname.clone(),
                            LocalBinding::Scalar {
                                var,
                                ty: inner_ty.as_ref().clone(),
                                mutable: false,
                            },
                        ))
                    } else {
                        Some((
                            bname.clone(),
                            LocalBinding::Ptr {
                                addr: unwrapped,
                                ty: inner_ty.as_ref().clone(),
                            },
                        ))
                    }
                } else {
                    inner_bind
                };
                Ok((both, out_bind))
            }
        }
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
        let res_clif = clif_scalar_type(ty).unwrap_or(self.ptr_ty);
        let then_b = self.builder.create_block();
        let else_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        if *ty != MirType::Unit {
            self.builder.append_block_param(merge_b, res_clif);
        }
        self.builder.ins().brif(c, then_b, &[], else_b, &[]);

        self.builder.switch_to_block(then_b);
        self.builder.seal_block(then_b);
        let t_term = self.emit_stmts(then_body)?;
        if !t_term {
            if *ty == MirType::Unit {
                self.builder.ins().jump(merge_b, &[]);
            } else if let Some(tv) = then_val {
                let v = self.eval_expr_for_type(tv, ty)?;
                self.builder.ins().jump(merge_b, &[v.into()]);
            } else {
                let z = self.zero_val(ty);
                self.builder.ins().jump(merge_b, &[z.into()]);
            }
        }

        self.builder.switch_to_block(else_b);
        self.builder.seal_block(else_b);
        let e_term = self.emit_stmts(else_body)?;
        if !e_term {
            if *ty == MirType::Unit {
                self.builder.ins().jump(merge_b, &[]);
            } else if let Some(ev) = else_val {
                let v = self.eval_expr_for_type(ev, ty)?;
                self.builder.ins().jump(merge_b, &[v.into()]);
            } else {
                let z = self.zero_val(ty);
                self.builder.ins().jump(merge_b, &[z.into()]);
            }
        }

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        if *ty == MirType::Unit {
            Ok(self.builder.ins().iconst(clif_types::I8, 0))
        } else {
            Ok(self.builder.block_params(merge_b)[0])
        }
    }

    pub(crate) fn eval_match_expr(
        &mut self,
        scrutinee: &MirExpr,
        scrutinee_ty: &MirType,
        arms: &[MatchExprArm],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let sv = self.eval_expr(scrutinee)?;
        let res_clif = clif_scalar_type(ty).unwrap_or(self.ptr_ty);
        let merge_b = self.builder.create_block();
        if *ty != MirType::Unit {
            self.builder.append_block_param(merge_b, res_clif);
        }
        for (pat, body, tail) in arms {
            let next_arm = self.builder.create_block();
            let arm_b = self.builder.create_block();
            let (matched, opt_bind) = self.test_pattern(sv, scrutinee_ty, pat)?;
            self.builder.ins().brif(matched, arm_b, &[], next_arm, &[]);

            self.builder.switch_to_block(arm_b);
            self.builder.seal_block(arm_b);
            let saved = opt_bind.as_ref().and_then(|(n, b)| {
                self.locals
                    .insert(n.clone(), b.clone())
                    .map(|p| (n.clone(), p))
            });
            let term = self.emit_stmts(body)?;
            if !term {
                if *ty == MirType::Unit {
                    self.builder.ins().jump(merge_b, &[]);
                } else if let Some(t) = tail {
                    let v = self.eval_expr_for_type(t, ty)?;
                    self.builder.ins().jump(merge_b, &[v.into()]);
                } else {
                    let z = self.zero_val(ty);
                    self.builder.ins().jump(merge_b, &[z.into()]);
                }
            }
            if let Some((n, _)) = opt_bind {
                if let Some((_, prev)) = saved {
                    self.locals.insert(n, prev);
                } else {
                    self.locals.remove(&n);
                }
            }

            self.builder.switch_to_block(next_arm);
            self.builder.seal_block(next_arm);
        }
        if *ty == MirType::Unit {
            self.builder.ins().jump(merge_b, &[]);
        } else {
            let z = self.zero_val(ty);
            self.builder.ins().jump(merge_b, &[z.into()]);
        }
        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        if *ty == MirType::Unit {
            Ok(self.builder.ins().iconst(clif_types::I8, 0))
        } else {
            Ok(self.builder.block_params(merge_b)[0])
        }
    }

    // --- 512 B Stack Log Scratch (zero-heap, UTF-8 boundary truncation, zero udiv/urem) ---

    fn emit_stack_log(&mut self, level: u8, fmt: &str, args: &[MirExpr]) -> Result<(), KratuError> {
        let ss = alloc_stack_slot(&mut self.builder, JIT_STACK_LOG_CAP as u32, 16);
        let buf = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        let cursor = self.builder.declare_var(self.ptr_ty);
        let z = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.def_var(cursor, z);

        let parts: Vec<&str> = fmt.split("{}").collect();
        for (i, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                let (soff, slen) = self.data.str_pool.intern(part);
                let sbase = self.builder.ins().symbol_value(self.ptr_ty, self.strs_gv);
                let sp = self.builder.ins().iadd_imm_s(sbase, i64::from(soff));
                let sl = self.builder.ins().iconst(self.ptr_ty, i64::from(slen));
                self.append_log_utf8_bytes(buf, cursor, sp, sl);
            }
            if let Some(arg) = args.get(i) {
                let ty = arg.ty();
                let val = self.eval_expr(arg)?;
                self.append_log_arg(buf, cursor, val, &ty);
            }
        }
        let total_len = self.builder.use_var(cursor);
        let tgt = self.mir.name.clone();
        self.call_slot12_log(u32::from(level), &tgt, buf, total_len);
        Ok(())
    }

    fn append_log_utf8_bytes(&mut self, buf: Value, cursor: Variable, src: Value, src_len: Value) {
        let cur = self.builder.use_var(cursor);
        let cap = self
            .builder
            .ins()
            .iconst(self.ptr_ty, JIT_STACK_LOG_CAP as i64);
        let avail = self.builder.ins().isub(cap, cur);
        let truncated = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, src_len, avail);
        let raw_copy = self.builder.ins().umin(src_len, avail);

        // If truncated inside a UTF-8 multi-byte sequence, backtrack while (src[copy_len] & 0xC0) == 0x80.
        let copy_len_v = self.builder.declare_var(self.ptr_ty);
        self.builder.def_var(copy_len_v, raw_copy);
        let adj_hdr = self.builder.create_block();
        let adj_chk = self.builder.create_block();
        let adj_step = self.builder.create_block();
        let do_copy = self.builder.create_block();
        self.builder
            .ins()
            .brif(truncated, adj_hdr, &[], do_copy, &[]);

        self.builder.switch_to_block(adj_hdr);
        let cl = self.builder.use_var(copy_len_v);
        let gt0 = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, cl, 0);
        self.builder.ins().brif(gt0, adj_chk, &[], do_copy, &[]);

        self.builder.switch_to_block(adj_chk);
        self.builder.seal_block(adj_chk);
        let p = self.builder.ins().iadd(src, cl);
        let b = self
            .builder
            .ins()
            .load(clif_types::I8, MemFlagsData::new(), p, 0);
        let masked = self.builder.ins().band_imm_s(b, 0xC0);
        let is_cont = self.builder.ins().icmp_imm_u(IntCC::Equal, masked, 0x80);
        self.builder
            .ins()
            .brif(is_cont, adj_step, &[], do_copy, &[]);

        self.builder.switch_to_block(adj_step);
        self.builder.seal_block(adj_step);
        let cl_dec = self.builder.ins().iadd_imm_s(cl, -1);
        self.builder.def_var(copy_len_v, cl_dec);
        self.builder.ins().jump(adj_hdr, &[]);
        self.builder.seal_block(adj_hdr);

        self.builder.switch_to_block(do_copy);
        self.builder.seal_block(do_copy);
        let final_len = self.builder.use_var(copy_len_v);
        let idx_v = self.builder.declare_var(self.ptr_ty);
        let z = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.def_var(idx_v, z);
        let cp_hdr = self.builder.create_block();
        let cp_body = self.builder.create_block();
        let cp_done = self.builder.create_block();
        self.builder.ins().jump(cp_hdr, &[]);

        self.builder.switch_to_block(cp_hdr);
        let i = self.builder.use_var(idx_v);
        let cond = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, i, final_len);
        self.builder.ins().brif(cond, cp_body, &[], cp_done, &[]);

        self.builder.switch_to_block(cp_body);
        self.builder.seal_block(cp_body);
        let sp = self.builder.ins().iadd(src, i);
        let cur_plus = self.builder.ins().iadd(cur, i);
        let dp = self.builder.ins().iadd(buf, cur_plus);
        let ch = self
            .builder
            .ins()
            .load(clif_types::I8, MemFlagsData::new(), sp, 0);
        self.builder.ins().store(MemFlagsData::new(), ch, dp, 0);
        let inext = self.builder.ins().iadd_imm_s(i, 1);
        self.builder.def_var(idx_v, inext);
        self.builder.ins().jump(cp_hdr, &[]);
        self.builder.seal_block(cp_hdr);

        self.builder.switch_to_block(cp_done);
        self.builder.seal_block(cp_done);
        let new_cur = self.builder.ins().iadd(cur, final_len);
        self.builder.def_var(cursor, new_cur);
    }

    fn append_log_ascii_byte(&mut self, buf: Value, cursor: Variable, byte_val: Value) {
        let cur = self.builder.use_var(cursor);
        let ok =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, cur, JIT_STACK_LOG_CAP as i64);
        let w_b = self.builder.create_block();
        let d_b = self.builder.create_block();
        self.builder.ins().brif(ok, w_b, &[], d_b, &[]);
        self.builder.switch_to_block(w_b);
        self.builder.seal_block(w_b);
        let dp = self.builder.ins().iadd(buf, cur);
        self.builder
            .ins()
            .store(MemFlagsData::new(), byte_val, dp, 0);
        let next = self.builder.ins().iadd_imm_s(cur, 1);
        self.builder.def_var(cursor, next);
        self.builder.ins().jump(d_b, &[]);
        self.builder.switch_to_block(d_b);
        self.builder.seal_block(d_b);
    }

    fn append_log_lit(&mut self, buf: Value, cursor: Variable, s: &str) {
        let (off, len) = self.data.str_pool.intern(s);
        let sbase = self.builder.ins().symbol_value(self.ptr_ty, self.strs_gv);
        let sp = self.builder.ins().iadd_imm_s(sbase, i64::from(off));
        let sl = self.builder.ins().iconst(self.ptr_ty, i64::from(len));
        self.append_log_utf8_bytes(buf, cursor, sp, sl);
    }

    fn append_log_u64(&mut self, buf: Value, cursor: Variable, val: Value) {
        // Zero-div decimal formatting via `umulhi(v, 0xCCCC_CCCC_CCCC_CCCD) >> 3`.
        let tmp_ss = alloc_stack_slot(&mut self.builder, 24, 1);
        let tmp_ptr = self.builder.ins().stack_addr(self.ptr_ty, tmp_ss, 0);
        let len_v = self.builder.declare_var(self.ptr_ty);
        let cur_v = self.builder.declare_var(clif_types::I64);
        let z = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.def_var(len_v, z);
        self.builder.def_var(cur_v, val);

        let magic = self
            .builder
            .ins()
            .iconst(clif_types::I64, 0xCCCC_CCCC_CCCC_CCCD_u64 as i64);
        let hdr = self.builder.create_block();
        let body = self.builder.create_block();
        let rev_hdr = self.builder.create_block();
        let rev_body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().jump(hdr, &[]);

        self.builder.switch_to_block(hdr);
        let v = self.builder.use_var(cur_v);
        let hi = self.builder.ins().umulhi(v, magic);
        let q = self.builder.ins().ushr_imm_u(hi, 3);
        let q10 = self.builder.ins().imul_imm_s(q, 10);
        let rem = self.builder.ins().isub(v, q10);
        let digit = self.builder.ins().iadd_imm_s(rem, i64::from(b'0'));
        let digit8 = self.builder.ins().ireduce(clif_types::I8, digit);
        let l = self.builder.use_var(len_v);
        let tp = self.builder.ins().iadd(tmp_ptr, l);
        self.builder.ins().store(MemFlagsData::new(), digit8, tp, 0);
        let l1 = self.builder.ins().iadd_imm_s(l, 1);
        self.builder.def_var(len_v, l1);
        self.builder.def_var(cur_v, q);
        let nz = self.builder.ins().icmp_imm_u(IntCC::NotEqual, q, 0);
        self.builder.ins().brif(nz, hdr, &[], rev_hdr, &[]);
        self.builder.seal_block(hdr);
        let _ = body;

        self.builder.switch_to_block(rev_hdr);
        let rem_len = self.builder.use_var(len_v);
        let gt0 = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, rem_len, 0);
        self.builder.ins().brif(gt0, rev_body, &[], done, &[]);

        self.builder.switch_to_block(rev_body);
        self.builder.seal_block(rev_body);
        let r1 = self.builder.ins().iadd_imm_s(rem_len, -1);
        self.builder.def_var(len_v, r1);
        let sp = self.builder.ins().iadd(tmp_ptr, r1);
        let ch = self
            .builder
            .ins()
            .load(clif_types::I8, MemFlagsData::new(), sp, 0);
        self.append_log_ascii_byte(buf, cursor, ch);
        self.builder.ins().jump(rev_hdr, &[]);
        self.builder.seal_block(rev_hdr);

        self.builder.switch_to_block(done);
        self.builder.seal_block(done);
    }

    fn append_log_f64(&mut self, buf: Value, cursor: Variable, val: Value) {
        use cranelift_codegen::ir::condcodes::FloatCC;
        let nan_b = self.builder.create_block();
        let non_nan_b = self.builder.create_block();
        let neg_b = self.builder.create_block();
        let pos_b = self.builder.create_block();
        let inf_b = self.builder.create_block();
        let large_b = self.builder.create_block();
        let fin_b = self.builder.create_block();
        let done_b = self.builder.create_block();

        let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, val, val);
        self.builder.ins().brif(is_nan, nan_b, &[], non_nan_b, &[]);

        self.builder.switch_to_block(nan_b);
        self.builder.seal_block(nan_b);
        self.append_log_lit(buf, cursor, "NaN");
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(non_nan_b);
        self.builder.seal_block(non_nan_b);
        let zero = self.builder.ins().f64const(0.0);
        let is_neg = self.builder.ins().fcmp(FloatCC::LessThan, val, zero);
        self.builder
            .ins()
            .brif(is_neg, neg_b, &[], pos_b, &[val.into()]);

        self.builder.switch_to_block(neg_b);
        self.builder.seal_block(neg_b);
        let minus = self.builder.ins().iconst(clif_types::I8, i64::from(b'-'));
        self.append_log_ascii_byte(buf, cursor, minus);
        let abs_v = self.builder.ins().fneg(val);
        self.builder.ins().jump(pos_b, &[abs_v.into()]);

        self.builder.switch_to_block(pos_b);
        self.builder.append_block_param(pos_b, clif_types::F64);
        self.builder.seal_block(pos_b);
        let av = self.builder.block_params(pos_b)[0];
        let max_f = self.builder.ins().f64const(f64::MAX);
        let is_inf = self.builder.ins().fcmp(FloatCC::GreaterThan, av, max_f);
        self.builder.ins().brif(is_inf, inf_b, &[], large_b, &[]);

        self.builder.switch_to_block(inf_b);
        self.builder.seal_block(inf_b);
        self.append_log_lit(buf, cursor, "inf");
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(large_b);
        self.builder.seal_block(large_b);
        let lim = self.builder.ins().f64const(1e15);
        let too_big = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, av, lim);
        let big_b = self.builder.create_block();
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
        let carry =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, f_int_raw, 1000);
        let ip_plus_1 = self.builder.ins().iadd_imm_s(ip, 1);
        let ip_adj = self.builder.ins().select(carry, ip_plus_1, ip);
        let f_sub = self.builder.ins().iadd_imm_s(f_int_raw, -1000);
        let f_int = self.builder.ins().select(carry, f_sub, f_int_raw);
        self.append_log_u64(buf, cursor, ip_adj);
        let dot = self.builder.ins().iconst(clif_types::I8, i64::from(b'.'));
        self.append_log_ascii_byte(buf, cursor, dot);
        let magic = self
            .builder
            .ins()
            .iconst(clif_types::I64, 0xCCCC_CCCC_CCCC_CCCD_u64 as i64);
        // 3 digits: d2 = f_int / 100 % 10, d1 = f_int / 10 % 10, d0 = f_int % 10
        let h1 = self.builder.ins().umulhi(f_int, magic);
        let q1 = self.builder.ins().ushr_imm_u(h1, 3);
        let q1_10 = self.builder.ins().imul_imm_s(q1, 10);
        let d0 = self.builder.ins().isub(f_int, q1_10);
        let h2 = self.builder.ins().umulhi(q1, magic);
        let q2 = self.builder.ins().ushr_imm_u(h2, 3);
        let q2_10 = self.builder.ins().imul_imm_s(q2, 10);
        let d1 = self.builder.ins().isub(q1, q2_10);
        let h3 = self.builder.ins().umulhi(q2, magic);
        let q3 = self.builder.ins().ushr_imm_u(h3, 3);
        let q3_10 = self.builder.ins().imul_imm_s(q3, 10);
        let d2 = self.builder.ins().isub(q2, q3_10);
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
                let tb = self.builder.create_block();
                let fb = self.builder.create_block();
                let mb = self.builder.create_block();
                self.builder.ins().brif(val, tb, &[], fb, &[]);
                self.builder.switch_to_block(tb);
                self.builder.seal_block(tb);
                self.append_log_lit(buf, cursor, "true");
                self.builder.ins().jump(mb, &[]);
                self.builder.switch_to_block(fb);
                self.builder.seal_block(fb);
                self.append_log_lit(buf, cursor, "false");
                self.builder.ins().jump(mb, &[]);
                self.builder.switch_to_block(mb);
                self.builder.seal_block(mb);
            }
            MirType::U8
            | MirType::U16
            | MirType::U32
            | MirType::U64
            | MirType::Usize
            | MirType::Enum { .. } => {
                let u = if clif_scalar_type(ty) == Some(clif_types::I64) {
                    val
                } else {
                    self.builder.ins().uextend(clif_types::I64, val)
                };
                self.append_log_u64(buf, cursor, u);
            }
            MirType::I8 | MirType::I16 | MirType::I32 | MirType::I64 => {
                let s = if clif_scalar_type(ty) == Some(clif_types::I64) {
                    val
                } else {
                    self.builder.ins().sextend(clif_types::I64, val)
                };
                let is_neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, s, 0);
                let nb = self.builder.create_block();
                let pb = self.builder.create_block();
                self.builder.ins().brif(is_neg, nb, &[], pb, &[s.into()]);
                self.builder.switch_to_block(nb);
                self.builder.seal_block(nb);
                let minus = self.builder.ins().iconst(clif_types::I8, i64::from(b'-'));
                self.append_log_ascii_byte(buf, cursor, minus);
                let neg_s = self.builder.ins().ineg(s);
                self.builder.ins().jump(pb, &[neg_s.into()]);
                self.builder.switch_to_block(pb);
                self.builder.append_block_param(pb, clif_types::I64);
                self.builder.seal_block(pb);
                let mag = self.builder.block_params(pb)[0];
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
                let rp = self.builder.ins().iconst(clif_types::I8, i64::from(b')'));
                self.append_log_ascii_byte(buf, cursor, rp);
            }
            MirType::InlineStr(cap) => {
                let raw_len = self
                    .builder
                    .ins()
                    .load(clif_types::I32, MemFlagsData::new(), val, 0);
                let cap_v = self.builder.ins().iconst(clif_types::I32, i64::from(*cap));
                let clen = self.builder.ins().umin(raw_len, cap_v);
                let clen_ptr = self.builder.ins().uextend(self.ptr_ty, clen);
                let sp = self.builder.ins().iadd_imm_s(val, 4);
                self.append_log_utf8_bytes(buf, cursor, sp, clen_ptr);
            }
            _ if vec_lanes(ty).is_some() => {
                let lanes = vec_lanes(ty).unwrap_or(0);
                let lp = self.builder.ins().iconst(clif_types::I8, i64::from(b'('));
                self.append_log_ascii_byte(buf, cursor, lp);
                for i in 0..lanes {
                    if i > 0 {
                        self.append_log_lit(buf, cursor, ", ");
                    }
                    let fv =
                        self.builder
                            .ins()
                            .load(clif_types::F32, MemFlagsData::new(), val, i * 4);
                    let f64v = self.builder.ins().fpromote(clif_types::F64, fv);
                    self.append_log_f64(buf, cursor, f64v);
                }
                let rp = self.builder.ins().iconst(clif_types::I8, i64::from(b')'));
                self.append_log_ascii_byte(buf, cursor, rp);
            }
            _ => self.append_log_lit(buf, cursor, "<pod>"),
        }
    }

    // --- Query Chain Lowering (Slot 5 `.entity()` & Slot 2 `for_each_chunk`) ---

    pub(crate) fn emit_query_chain(
        &mut self,
        chain: &MirQueryChain,
        force_result: bool,
    ) -> Result<Value, KratuError> {
        if let Some(ent_expr) = &chain.entity_target {
            return self.emit_entity_query_chain(chain, ent_expr);
        }
        self.emit_slot2_query_chain(chain, force_result)
    }

    fn emit_entity_query_chain(
        &mut self,
        chain: &MirQueryChain,
        ent_expr: &MirExpr,
    ) -> Result<Value, KratuError> {
        let target_bits = self.eval_expr(ent_expr)?;
        let res_ty = chain.sink.result_type();
        let res_clif = clif_scalar_type(&res_ty).unwrap_or(self.ptr_ty);

        let match_b = self.builder.create_block();
        let miss_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        if res_ty != MirType::Unit {
            self.builder.append_block_param(merge_b, res_clif);
        }

        // Check required component presence / Without absence via Slot 5 `is_mut = 0`.
        let is_valid_ent = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::NotEqual, target_bits, 0);
        let check_b = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_valid_ent, check_b, &[], miss_b, &[]);
        self.builder.switch_to_block(check_b);
        self.builder.seal_block(check_b);

        for t in &chain.terms {
            let Some(tidx) = t.term_idx else { continue };
            match t.access {
                MirQueryAccess::Read
                | MirQueryAccess::Write
                | MirQueryAccess::With
                | MirQueryAccess::Changed
                | MirQueryAccess::Added => {
                    let p =
                        self.call_slot5_entity_get(chain.query_idx, target_bits, tidx, false)?;
                    let ok = self.builder.ins().icmp_imm_s(IntCC::NotEqual, p, 0);
                    let nxt = self.builder.create_block();
                    self.builder.ins().brif(ok, nxt, &[], miss_b, &[]);
                    self.builder.switch_to_block(nxt);
                    self.builder.seal_block(nxt);
                }
                MirQueryAccess::Without => {
                    let p =
                        self.call_slot5_entity_get(chain.query_idx, target_bits, tidx, false)?;
                    let absent = self.builder.ins().icmp_imm_s(IntCC::Equal, p, 0);
                    let nxt = self.builder.create_block();
                    self.builder.ins().brif(absent, nxt, &[], miss_b, &[]);
                    self.builder.switch_to_block(nxt);
                    self.builder.seal_block(nxt);
                }
                MirQueryAccess::Entity | MirQueryAccess::OptRead | MirQueryAccess::OptWrite => {}
            }
        }

        let prev_q = self
            .queries
            .insert(chain.query_idx, ActiveQuery::Entity { target_bits });

        // Optional `.named(...)` filter
        if let Some(named_expr) = &chain.named_target
            && let Some(nt) = chain.terms.iter().find(|t| t.comp_name == "EntityName")
            && let Some(tidx) = nt.term_idx
        {
            let np = self.call_slot5_entity_get(chain.query_idx, target_bits, tidx, false)?;
            let has_name = self.builder.ins().icmp_imm_s(IntCC::NotEqual, np, 0);
            let cmp_b = self.builder.create_block();
            self.builder.ins().brif(has_name, cmp_b, &[], miss_b, &[]);
            self.builder.switch_to_block(cmp_b);
            self.builder.seal_block(cmp_b);
            let tgt_str = self.eval_expr(named_expr)?;
            let tcap = match named_expr.ty() {
                MirType::InlineStr(c) => c,
                _ => 64,
            };
            let eq = self.emit_inline_str_eq(np, 64, tgt_str, tcap);
            let nxt = self.builder.create_block();
            self.builder.ins().brif(eq, nxt, &[], miss_b, &[]);
            self.builder.switch_to_block(nxt);
            self.builder.seal_block(nxt);
        }

        // Optional `.filter(...)`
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
        } else if res_ty == MirType::Unit {
            self.builder.ins().jump(merge_b, &[]);
        } else {
            let z = self.zero_val(&res_ty);
            self.builder.ins().jump(merge_b, &[z.into()]);
        }

        self.builder.switch_to_block(match_b);
        self.builder.seal_block(match_b);
        let (out_val, sink_term) = match &chain.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                let term = self.emit_stmts(body)?;
                (self.builder.ins().iconst(clif_types::I64, 1), term)
            }
            MirSink::SpawnBatch { item, .. } => {
                self.emit_cmd_spawn(item)?;
                (self.builder.ins().iconst(clif_types::I64, 1), false)
            }
            MirSink::Despawn => {
                self.emit_cmd_despawn_val(target_bits)?;
                (self.builder.ins().iconst(clif_types::I64, 1), false)
            }
            MirSink::Trigger {
                event,
                payload,
                target,
            } => {
                let tv = match target {
                    Some(te) => Some(self.eval_expr(te)?),
                    None => None,
                };
                self.emit_cmd_trigger_val(tv, event, payload)?;
                (self.builder.ins().iconst(clif_types::I64, 1), false)
            }
            MirSink::SendMsg { message, payload } => {
                self.emit_cmd_send_msg(message, payload)?;
                (self.builder.ins().iconst(clif_types::I64, 1), false)
            }
            MirSink::Reduce {
                init,
                acc_name,
                expr,
            } => {
                let iv = self.eval_expr(init)?;
                let ity = init.ty();
                let saved = if let Some(cty) = clif_scalar_type(&ity) {
                    let v = self.builder.declare_var(cty);
                    self.builder.def_var(v, iv);
                    self.locals.insert(
                        acc_name.clone(),
                        LocalBinding::Scalar {
                            var: v,
                            ty: ity.clone(),
                            mutable: false,
                        },
                    )
                } else {
                    self.locals.insert(
                        acc_name.clone(),
                        LocalBinding::Ptr {
                            addr: iv,
                            ty: ity.clone(),
                        },
                    )
                };
                let next_v = self.eval_expr_for_type(expr, &ity)?;
                if let Some(p) = saved {
                    self.locals.insert(acc_name.clone(), p);
                } else {
                    self.locals.remove(acc_name);
                }
                (next_v, false)
            }
            MirSink::Count => (self.builder.ins().iconst(clif_types::I64, 1), false),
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
            self.builder.ins().iconst(clif_types::I8, 0)
        } else {
            self.builder.block_params(merge_b)[0]
        })
    }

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

        let mut cb_sig = self.module.make_signature();
        cb_sig.call_conv = self.call_conv;
        cb_sig.params.push(ir::AbiParam::new(self.ptr_ty));
        cb_sig.params.push(ir::AbiParam::new(self.ptr_ty));
        cb_sig.returns.push(ir::AbiParam::new(clif_types::I64));
        let cb_id = *self.next_cb_id;
        *self.next_cb_id += 1;
        let cb_name = format!("__kalpa_cb_{}_{}", self.mir.name.replace("::", "_"), cb_id);
        let cb_func_id = self
            .module
            .declare_function(&cb_name, Linkage::Local, &cb_sig)?;

        // Pack user_data struct on caller stack:
        // [sink_state (when bound/required)] + [captured locals] + [named_target] + [event ctx]
        let mut ud_size: u32 = 0;
        let sink_ty = match &chain.sink {
            MirSink::Any { .. } => Some(MirType::Bool),
            MirSink::Reduce { init, .. } => Some(init.ty()),
            MirSink::Count => Some(MirType::Usize),
            MirSink::Update { .. }
            | MirSink::ForEach { .. }
            | MirSink::SpawnBatch { .. }
            | MirSink::Despawn
            | MirSink::Trigger { .. }
            | MirSink::SendMsg { .. } => {
                if force_result || chain.bind_result.is_some() {
                    Some(MirType::Usize)
                } else {
                    None
                }
            }
        };
        let sink_offset = if let Some(st) = &sink_ty {
            let (sz, al) = st.layout();
            ud_size = crate::mir::align_up(ud_size, al.max(8));
            let off = ud_size as i32;
            ud_size += sz.max(8);
            Some(off)
        } else {
            None
        };

        let mut local_names: Vec<String> = self.locals.keys().cloned().collect();
        local_names.sort();
        let mut captures = Vec::new();
        for lname in local_names {
            if let Some(binding) = self.locals.get(&lname) {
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
                let align = if is_scalar { ty.align().max(4) } else { 8 };
                let size = if is_scalar { ty.size().max(4) } else { 8 };
                ud_size = crate::mir::align_up(ud_size, align);
                captures.push(CaptureItem {
                    name: lname,
                    ty,
                    offset: ud_size as i32,
                    is_scalar,
                    mutable,
                });
                ud_size += size;
            }
        }

        let named_offset = if let Some(ne) = &chain.named_target {
            let nty = ne.ty();
            let cap = match nty {
                MirType::InlineStr(c) => c,
                _ => 64,
            };
            ud_size = crate::mir::align_up(ud_size, 4);
            let off = ud_size as i32;
            ud_size += 4 + cap;
            Some((off, cap))
        } else {
            None
        };

        let evt_target_offset = if self.event_target.is_some() {
            ud_size = crate::mir::align_up(ud_size, 8);
            let off = ud_size as i32;
            ud_size += 8;
            Some(off)
        } else {
            None
        };
        let evt_payload_offset = if let Some((_, ety)) = &self.event_payload {
            ud_size = crate::mir::align_up(ud_size, 8);
            let off = ud_size as i32;
            ud_size += 8;
            Some((off, ety.clone()))
        } else {
            None
        };

        let ud_ss = alloc_stack_slot(&mut self.builder, ud_size.max(8), 8);
        let ud_ptr = self.builder.ins().stack_addr(self.ptr_ty, ud_ss, 0);
        emit_mem_zero(&mut self.builder, self.ptr_ty, ud_ptr, ud_size.max(8));

        if let (Some(soff), MirSink::Reduce { init, .. }) = (sink_offset, &chain.sink) {
            let dst = self.builder.ins().iadd_imm_s(ud_ptr, i64::from(soff));
            self.eval_into_mem(init, dst, Some(&init.ty()))?;
        }
        for cap in &captures {
            let binding = self.locals[&cap.name].clone();
            let val = binding.read(self);
            let dst = self.builder.ins().iadd_imm_s(ud_ptr, i64::from(cap.offset));
            if cap.is_scalar {
                store_val_to_mem(&mut self.builder, self.ptr_ty, dst, &cap.ty, val);
            } else {
                self.builder.ins().store(MemFlagsData::new(), val, dst, 0);
            }
        }
        if let (Some((noff, ncap)), Some(ne)) = (named_offset, &chain.named_target) {
            let dst = self.builder.ins().iadd_imm_s(ud_ptr, i64::from(noff));
            self.eval_into_mem(ne, dst, Some(&MirType::InlineStr(ncap)))?;
        }
        if let (Some(toff), Some(tv)) = (evt_target_offset, self.event_target) {
            self.builder
                .ins()
                .store(MemFlagsData::new(), tv, ud_ptr, toff);
        }
        if let (Some((poff, _)), Some((pv, _))) = (&evt_payload_offset, &self.event_payload) {
            self.builder
                .ins()
                .store(MemFlagsData::new(), *pv, ud_ptr, *poff);
        }

        // Call Slot 2 `for_each_chunk(sys_ctx, query_idx, flags, cb_ptr, ud_ptr)`.
        let sys_ctx = self
            .sys_ctx
            .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0));
        let slot2 = self.load_slot(2);
        let cb_ref = self
            .module
            .declare_func_in_func(cb_func_id, self.builder.func);
        let cb_addr = self.builder.ins().func_addr(self.ptr_ty, cb_ref);
        let qidx_v = self
            .builder
            .ins()
            .iconst(clif_types::I32, i64::from(chain.query_idx));
        let par_flag = if chain.parallel {
            FOR_EACH_PAR
        } else {
            FOR_EACH_SEQ
        };
        let fl_v = self
            .builder
            .ins()
            .iconst(clif_types::I32, i64::from(par_flag));

        let mut s2_sig = self.module.make_signature();
        s2_sig.call_conv = self.call_conv;
        s2_sig.params.push(ir::AbiParam::new(self.ptr_ty));
        s2_sig.params.push(ir::AbiParam::new(clif_types::I32));
        s2_sig.params.push(ir::AbiParam::new(clif_types::I32));
        s2_sig.params.push(ir::AbiParam::new(self.ptr_ty));
        s2_sig.params.push(ir::AbiParam::new(self.ptr_ty));
        s2_sig.returns.push(ir::AbiParam::new(clif_types::I32));
        let s2_sig_ref = self.builder.import_signature(s2_sig);
        self.builder.ins().call_indirect(
            s2_sig_ref,
            slot2,
            &[sys_ctx, qidx_v, fl_v, cb_addr, ud_ptr],
        );

        // Reload mutable outer scalar captures if sequential.
        if !chain.parallel {
            for cap in &captures {
                if cap.is_scalar
                    && cap.mutable
                    && let Some(LocalBinding::Scalar { var, ty, .. }) =
                        self.locals.get(&cap.name).cloned()
                {
                    let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                    let nv = self
                        .builder
                        .ins()
                        .load(cty, MemFlagsData::new(), ud_ptr, cap.offset);
                    self.builder.def_var(var, nv);
                }
            }
        }

        let res_ty = chain.sink.result_type();
        let ret_val = if let Some(soff) = sink_offset {
            let sp = self.builder.ins().iadd_imm_s(ud_ptr, i64::from(soff));
            load_val_from_mem(&mut self.builder, sp, &res_ty)
        } else {
            self.zero_val(&res_ty)
        };

        if let Some(label) = &chain.probe_label {
            let msg = format!("probe:{label}");
            self.emit_log_static(LOG_LEVEL_TRACE, &self.mir.name.clone(), &msg);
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

pub(crate) fn emit_init_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    init_func_id: FuncId,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    let call_conv = target_cfg.default_call_conv;
    let mut ctx = module.make_context();
    ctx.func.signature.call_conv = call_conv;
    for _ in 0..4 {
        ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty));
    }
    ctx.func
        .signature
        .returns
        .push(ir::AbiParam::new(clif_types::I32));

    let mut fb_ctx = cranelift_frontend::FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let params = b.block_params(entry).to_vec();
        let (api_ptr, load_ctx, host_ctx, mod_ctx) = (params[0], params[1], params[2], params[3]);

        let err_null = b.create_block();
        let chk_abi = b.create_block();
        let err_abi = b.create_block();
        let body = b.create_block();
        let fail_ret = b.create_block();
        b.append_block_param(fail_ret, clif_types::I32);

        let api_null = b.ins().icmp_imm_s(IntCC::Equal, api_ptr, 0);
        b.ins().brif(api_null, err_null, &[], chk_abi, &[]);

        b.switch_to_block(err_null);
        let r_null = b.ins().iconst(clif_types::I32, 2);
        b.ins().return_(&[r_null]);

        b.switch_to_block(chk_abi);
        b.seal_block(chk_abi);
        let flags = MemFlagsData::new();
        let sz = b.ins().load(clif_types::I32, flags, api_ptr, 0);
        let ver = b.ins().load(clif_types::I32, flags, api_ptr, 4);
        let sz_ok = b.ins().icmp_imm_u(IntCC::Equal, sz, 112);
        let ver_ok = b
            .ins()
            .icmp_imm_u(IntCC::Equal, ver, i64::from(ABI_VERSION));
        let both_ok = b.ins().band(sz_ok, ver_ok);
        b.ins().brif(both_ok, body, &[], err_abi, &[]);

        b.switch_to_block(err_abi);
        b.seal_block(err_abi);
        let r_abi = b.ins().iconst(clif_types::I32, 5);
        b.ins().return_(&[r_abi]);

        b.switch_to_block(body);
        b.seal_block(body);
        let rt_gv = module.declare_data_in_func(data.rt_data, b.func);
        let strs_gv = module.declare_data_in_func(data.strs_data, b.func);
        let rt_ptr = b.ins().symbol_value(ptr_ty, rt_gv);
        let strs_ptr = b.ins().symbol_value(ptr_ty, strs_gv);

        for slot in 0..13i32 {
            let fn_p = b.ins().load(ptr_ty, flags, api_ptr, 8 + slot * 8);
            b.ins().store(flags, fn_p, rt_ptr, slot * 8);
        }
        b.ins().store(flags, host_ctx, rt_ptr, RT_HOST_CTX_OFFSET);
        b.ins().store(flags, mod_ctx, rt_ptr, RT_MOD_CTX_OFFSET);

        let slot0 = b.ins().load(ptr_ty, flags, rt_ptr, 0);
        let slot1 = b.ins().load(ptr_ty, flags, rt_ptr, 8);
        let s0_null = b.ins().icmp_imm_s(IntCC::Equal, slot0, 0);
        let s1_null = b.ins().icmp_imm_s(IntCC::Equal, slot1, 0);
        let slots_bad = b.ins().bor(s0_null, s1_null);
        let cont_b = b.create_block();
        b.ins().brif(slots_bad, err_null, &[], cont_b, &[]);
        b.seal_block(err_null);
        b.switch_to_block(cont_b);
        b.seal_block(cont_b);

        let mut s0_sig = module.make_signature();
        s0_sig.call_conv = call_conv;
        s0_sig.params.push(ir::AbiParam::new(ptr_ty));
        s0_sig.params.push(ir::AbiParam::new(ptr_ty));
        s0_sig.returns.push(ir::AbiParam::new(clif_types::I32));
        let s0_ref = b.import_signature(s0_sig);

        let mut s1_sig = module.make_signature();
        s1_sig.call_conv = call_conv;
        s1_sig.params.push(ir::AbiParam::new(ptr_ty));
        s1_sig.params.push(ir::AbiParam::new(clif_types::I32));
        s1_sig.params.push(ir::AbiParam::new(ptr_ty));
        s1_sig.params.push(ir::AbiParam::new(ptr_ty));
        s1_sig.params.push(ir::AbiParam::new(clif_types::I64));
        s1_sig.params.push(ir::AbiParam::new(ptr_ty));
        s1_sig.returns.push(ir::AbiParam::new(clif_types::I32));
        let s1_ref = b.import_signature(s1_sig);

        // Pre-Phase-1: resolve extern required_comps if any.
        for p in &data.pre_p1_patches {
            let (ref hkey, (soff, slen)) = data.handles[p.handle_idx as usize];
            let k_v = b.ins().iconst(clif_types::I32, i64::from(hkey.kind));
            let s_p = b.ins().iadd_imm_s(strs_ptr, i64::from(soff));
            let s_l = b.ins().iconst(ptr_ty, i64::from(slen));
            let h_v = b.ins().iconst(clif_types::I64, hkey.expected_hash as i64);
            let out_p = b.ins().iadd_imm_s(
                rt_ptr,
                i64::from(RT_HANDLES_OFFSET) + i64::from(p.handle_idx) * 4,
            );
            let call = b
                .ins()
                .call_indirect(s1_ref, slot1, &[host_ctx, k_v, s_p, s_l, h_v, out_p]);
            let res = b.inst_results(call)[0];
            let ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
            let nxt = b.create_block();
            b.ins().brif(ok, nxt, &[], fail_ret, &[res.into()]);
            b.switch_to_block(nxt);
            b.seal_block(nxt);
            if let Some(tid) = data.patch_target_data(p.target) {
                let tgv = module.declare_data_in_func(tid, b.func);
                let tp = b.ins().symbol_value(ptr_ty, tgv);
                let hv = b.ins().load(clif_types::I32, flags, out_p, 0);
                b.ins().store(flags, hv, tp, p.byte_offset as i32);
            }
        }

        // Phase 1 `register_module` (if local components/resources/events/messages/relations/states exist).
        if let Some(md1) = data.md_p1_data {
            let md1_gv = module.declare_data_in_func(md1, b.func);
            let md1_p = b.ins().symbol_value(ptr_ty, md1_gv);
            let call = b.ins().call_indirect(s0_ref, slot0, &[load_ctx, md1_p]);
            let res = b.inst_results(call)[0];
            let ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
            let nxt = b.create_block();
            b.ins().brif(ok, nxt, &[], fail_ret, &[res.into()]);
            b.switch_to_block(nxt);
            b.seal_block(nxt);
        }

        // Resolve all handles (local + extern) into `__kalpa_rt.handles`.
        for (h_idx, (hkey, (soff, slen))) in data.handles.iter().enumerate() {
            let k_v = b.ins().iconst(clif_types::I32, i64::from(hkey.kind));
            let s_p = b.ins().iadd_imm_s(strs_ptr, i64::from(*soff));
            let s_l = b.ins().iconst(ptr_ty, i64::from(*slen));
            let h_v = b.ins().iconst(clif_types::I64, hkey.expected_hash as i64);
            let out_p = b
                .ins()
                .iadd_imm_s(rt_ptr, i64::from(RT_HANDLES_OFFSET) + (h_idx as i64) * 4);
            let call = b
                .ins()
                .call_indirect(s1_ref, slot1, &[host_ctx, k_v, s_p, s_l, h_v, out_p]);
            let res = b.inst_results(call)[0];
            let ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
            let nxt = b.create_block();
            b.ins().brif(ok, nxt, &[], fail_ret, &[res.into()]);
            b.switch_to_block(nxt);
            b.seal_block(nxt);
        }

        // Patch QueryTermDesc, ResourceAccessDesc, SystemDesc, ObserverDesc.
        for p in &data.post_p1_patches {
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
        }

        // Phase 2 `register_module` (if runnables exist OR no locals existed).
        if data.has_runnables || !data.has_locals {
            let md2_gv = module.declare_data_in_func(data.md_p2_data, b.func);
            let md2_p = b.ins().symbol_value(ptr_ty, md2_gv);
            let call = b.ins().call_indirect(s0_ref, slot0, &[load_ctx, md2_p]);
            let res = b.inst_results(call)[0];
            let ok = b.ins().icmp_imm_u(IntCC::Equal, res, 0);
            let nxt = b.create_block();
            b.ins().brif(ok, nxt, &[], fail_ret, &[res.into()]);
            b.switch_to_block(nxt);
            b.seal_block(nxt);
        }

        let ok_ret = b.ins().iconst(clif_types::I32, 0);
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
        &mut ctx,
        clif_out,
    )
}

pub(crate) fn emit_helper_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    mir: &MirModule,
    hfn: &MirHelperFn,
    func_id: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    let call_conv = target_cfg.default_call_conv;
    let mut ctx = module.make_context();
    ctx.func.signature.call_conv = call_conv;
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty)); // sys_ctx
    for (_, pty) in &hfn.params {
        let ct = if *pty == MirType::Unit {
            clif_types::I8
        } else {
            clif_scalar_type(pty).unwrap_or(ptr_ty)
        };
        ctx.func.signature.params.push(ir::AbiParam::new(ct));
    }
    let agg_ret = hfn.ret != MirType::Unit && clif_scalar_type(&hfn.ret).is_none();
    if agg_ret {
        ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty));
    } else if let Some(rt) = clif_scalar_type(&hfn.ret) {
        ctx.func.signature.returns.push(ir::AbiParam::new(rt));
    }

    let empty_states = HashMap::new();
    let mut fb_ctx = cranelift_frontend::FunctionBuilderContext::new();
    {
        let b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let mut ectx = FnEmitCtx::new(module, data, mir, b, &empty_states, env);
        let entry = ectx.builder.create_block();
        ectx.builder.append_block_params_for_function_params(entry);
        ectx.builder.switch_to_block(entry);
        ectx.builder.seal_block(entry);
        ectx.init_fuel();

        let params = ectx.builder.block_params(entry).to_vec();
        ectx.sys_ctx = Some(params[0]);
        for (i, (pname, pty)) in hfn.params.iter().enumerate() {
            let pval = params[1 + i];
            if *pty == MirType::Unit {
                let var = ectx.builder.declare_var(clif_types::I8);
                ectx.builder.def_var(var, pval);
                ectx.locals.insert(
                    pname.clone(),
                    LocalBinding::Scalar {
                        var,
                        ty: MirType::Unit,
                        mutable: false,
                    },
                );
            } else if let Some(cty) = clif_scalar_type(pty) {
                let var = ectx.builder.declare_var(cty);
                ectx.builder.def_var(var, pval);
                ectx.locals.insert(
                    pname.clone(),
                    LocalBinding::Scalar {
                        var,
                        ty: pty.clone(),
                        mutable: false,
                    },
                );
            } else {
                ectx.locals.insert(
                    pname.clone(),
                    LocalBinding::Ptr {
                        addr: pval,
                        ty: pty.clone(),
                    },
                );
            }
        }
        if agg_ret {
            let out_p = params[1 + hfn.params.len()];
            ectx.helper_ret_out = Some((out_p, hfn.ret.clone()));
        }

        let term = ectx.emit_stmts(&hfn.body)?;
        if !term {
            if agg_ret || hfn.ret == MirType::Unit {
                ectx.builder.ins().return_(&[]);
            } else {
                let z = ectx.zero_val(&hfn.ret);
                ectx.builder.ins().return_(&[z]);
            }
        }
        ectx.builder.finalize(target_cfg);
    }
    verify_and_define(module, func_id, &hfn.name, &mut ctx, clif_out)
}

pub(crate) fn emit_system_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    sys: &MirSystem,
    in_state_map: &HashMap<String, u32>,
    func_id: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    let call_conv = target_cfg.default_call_conv;
    let mut ctx = module.make_context();
    ctx.func.signature.call_conv = call_conv;
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty));

    let mut fb_ctx = cranelift_frontend::FunctionBuilderContext::new();
    {
        let b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let mir = env.mir;
        let mut ectx = FnEmitCtx::new(module, data, mir, b, in_state_map, env);
        let entry = ectx.builder.create_block();
        ectx.builder.append_block_params_for_function_params(entry);
        ectx.builder.switch_to_block(entry);
        ectx.builder.seal_block(entry);
        ectx.init_fuel();
        ectx.sys_ctx = Some(ectx.builder.block_params(entry)[0]);

        let term = ectx.emit_stmts(&sys.body)?;
        if !term {
            ectx.builder.ins().return_(&[]);
        }
        ectx.builder.finalize(target_cfg);
    }
    verify_and_define(module, func_id, &sys.name, &mut ctx, clif_out)
}

pub(crate) fn emit_observer_fn(
    module: &mut JITModule,
    data: &mut ModuleData,
    obs: &MirObserver,
    in_state_map: &HashMap<String, u32>,
    func_id: FuncId,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    let call_conv = target_cfg.default_call_conv;
    let mut ctx = module.make_context();
    ctx.func.signature.call_conv = call_conv;
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty)); // sys_ctx
    ctx.func
        .signature
        .params
        .push(ir::AbiParam::new(clif_types::I64)); // target
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty)); // event_ptr
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty)); // event_len

    let mut fb_ctx = cranelift_frontend::FunctionBuilderContext::new();
    {
        let b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let mir = env.mir;
        let mut ectx = FnEmitCtx::new(module, data, mir, b, in_state_map, env);
        let entry = ectx.builder.create_block();
        ectx.builder.append_block_params_for_function_params(entry);
        ectx.builder.switch_to_block(entry);
        ectx.builder.seal_block(entry);
        ectx.init_fuel();
        let params = ectx.builder.block_params(entry).to_vec();
        ectx.sys_ctx = Some(params[0]);
        ectx.event_target = Some(params[1]);
        ectx.event_payload = Some((params[2], obs.event_ty.clone()));
        if let Some(tb) = &obs.target_binding {
            let tv = ectx.builder.declare_var(clif_types::I64);
            ectx.builder.def_var(tv, params[1]);
            ectx.locals.insert(
                tb.clone(),
                LocalBinding::Scalar {
                    var: tv,
                    ty: MirType::Entity,
                    mutable: false,
                },
            );
        }
        if let Some(eb) = &obs.event_binding
            && obs.event_ty != MirType::Unit
        {
            let safe_ev = ectx.safe_load_or_zero(params[2], &obs.event_ty)?;
            if let Some(cty) = clif_scalar_type(&obs.event_ty) {
                let ev_var = ectx.builder.declare_var(cty);
                ectx.builder.def_var(ev_var, safe_ev);
                ectx.locals.insert(
                    eb.clone(),
                    LocalBinding::Scalar {
                        var: ev_var,
                        ty: obs.event_ty.clone(),
                        mutable: false,
                    },
                );
            } else {
                ectx.locals.insert(
                    eb.clone(),
                    LocalBinding::Ptr {
                        addr: safe_ev,
                        ty: obs.event_ty.clone(),
                    },
                );
            }
        }

        let term = ectx.emit_stmts(&obs.body)?;
        if !term {
            ectx.builder.ins().return_(&[]);
        }
        ectx.builder.finalize(target_cfg);
    }
    verify_and_define(module, func_id, &obs.name, &mut ctx, clif_out)
}

pub(crate) fn emit_chunk_cb(
    module: &mut JITModule,
    data: &mut ModuleData,
    mir: &MirModule,
    pcb: PendingChunkCb,
    env: &mut SharedEmitEnv<'_>,
    clif_out: Option<&mut String>,
) -> Result<(), KratuError> {
    let target_cfg = module.target_config();
    let ptr_ty = target_cfg.pointer_type();
    let call_conv = target_cfg.default_call_conv;
    let mut ctx = module.make_context();
    ctx.func.signature.call_conv = call_conv;
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty)); // chunk
    ctx.func.signature.params.push(ir::AbiParam::new(ptr_ty)); // user_data
    ctx.func
        .signature
        .returns
        .push(ir::AbiParam::new(clif_types::I64));

    let mut fb_ctx = cranelift_frontend::FunctionBuilderContext::new();
    {
        let b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let mut ectx = FnEmitCtx::new(module, data, mir, b, &pcb.in_state_map, env);
        ectx.is_chunk_cb = true;
        let entry = ectx.builder.create_block();
        ectx.builder.append_block_params_for_function_params(entry);
        ectx.builder.switch_to_block(entry);
        ectx.builder.seal_block(entry);
        ectx.init_fuel();

        let params = ectx.builder.block_params(entry).to_vec();
        let (chunk_ptr, ud_ptr) = (params[0], params[1]);
        let flags = MemFlagsData::new();

        let dm_var = ectx.builder.declare_var(clif_types::I64);
        let z64 = ectx.builder.ins().iconst(clif_types::I64, 0);
        ectx.builder.def_var(dm_var, z64);
        ectx.dirty_mask_var = Some(dm_var);

        let sys_ctx = ectx.builder.ins().load(ptr_ty, flags, chunk_ptr, 0);
        let entities_ptr = ectx.builder.ins().load(ptr_ty, flags, chunk_ptr, 8);
        let cols_ptr = ectx.builder.ins().load(ptr_ty, flags, chunk_ptr, 16);
        let cmd_buf_ptr = ectx.builder.ins().load(ptr_ty, flags, chunk_ptr, 24);
        let chunk_len = ectx.builder.ins().load(ptr_ty, flags, chunk_ptr, 32);
        let last_run = ectx
            .builder
            .ins()
            .load(clif_types::I32, flags, chunk_ptr, 44);
        let this_run = ectx
            .builder
            .ins()
            .load(clif_types::I32, flags, chunk_ptr, 48);

        ectx.sys_ctx = Some(sys_ctx);
        ectx.chunk_cmd_buf = Some(cmd_buf_ptr);
        ectx.chunk_this_run_tick = Some(this_run);

        for cap in &pcb.captures {
            if cap.is_scalar {
                ectx.locals.insert(
                    cap.name.clone(),
                    LocalBinding::UserDataScalar {
                        ud_ptr,
                        offset: cap.offset,
                        ty: cap.ty.clone(),
                        mutable: cap.mutable,
                    },
                );
            } else {
                ectx.locals.insert(
                    cap.name.clone(),
                    LocalBinding::UserDataPtr {
                        ud_ptr,
                        offset: cap.offset,
                    },
                );
            }
        }
        if let Some(toff) = pcb.evt_target_offset {
            ectx.event_target = Some(
                ectx.builder
                    .ins()
                    .load(clif_types::I64, flags, ud_ptr, toff),
            );
        }
        if let Some((poff, ety)) = &pcb.evt_payload_offset {
            let ep = ectx.builder.ins().load(ptr_ty, flags, ud_ptr, *poff);
            ectx.event_payload = Some((ep, ety.clone()));
        }

        let early_ret = ectx.builder.create_block();
        let len_ok = ectx
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, chunk_len, 0);
        let pre_b = ectx.builder.create_block();
        ectx.builder.ins().brif(len_ok, pre_b, &[], early_ret, &[]);

        ectx.builder.switch_to_block(pre_b);
        ectx.builder.seal_block(pre_b);

        // Pre-load ColView fields & hoist dense optional/required null guards outside row loop.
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
            let cv_off = i64::from(cidx) * 32;
            let cv_ptr = ectx.builder.ins().iadd_imm_s(cols_ptr, cv_off);
            let col_ptr = ectx.builder.ins().load(ptr_ty, flags, cv_ptr, 0);
            let added_ticks = ectx.builder.ins().load(ptr_ty, flags, cv_ptr, 8);
            let changed_ticks = ectx.builder.ins().load(ptr_ty, flags, cv_ptr, 16);
            let stride32 = ectx.builder.ins().load(clif_types::I32, flags, cv_ptr, 24);
            let stride = ectx.builder.ins().uextend(ptr_ty, stride32);

            let is_opt = matches!(t.access, MirQueryAccess::OptRead | MirQueryAccess::OptWrite);
            if !is_opt {
                // Guard against null column pointer on required columns.
                let nn = ectx.builder.ins().icmp_imm_s(IntCC::NotEqual, col_ptr, 0);
                let nxt = ectx.builder.create_block();
                ectx.builder.ins().brif(nn, nxt, &[], early_ret, &[]);
                ectx.builder.switch_to_block(nxt);
                ectx.builder.seal_block(nxt);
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

        // Row loop
        let row_var = ectx.builder.declare_var(ptr_ty);
        ectx.builder.def_var(row_var, z64);
        let row_hdr = ectx.builder.create_block();
        let row_body = ectx.builder.create_block();
        let row_step = ectx.builder.create_block();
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

        // Entity handle for this row (0 if message query where entities == null).
        let ent_nn = ectx
            .builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, entities_ptr, 0);
        let ent_load_b = ectx.builder.create_block();
        let ent_null_b = ectx.builder.create_block();
        let ent_merge_b = ectx.builder.create_block();
        ectx.builder
            .append_block_param(ent_merge_b, clif_types::I64);
        ectx.builder
            .ins()
            .brif(ent_nn, ent_load_b, &[], ent_null_b, &[]);
        ectx.builder.switch_to_block(ent_null_b);
        ectx.builder.seal_block(ent_null_b);
        ectx.builder.ins().jump(ent_merge_b, &[z64.into()]);
        ectx.builder.switch_to_block(ent_load_b);
        ectx.builder.seal_block(ent_load_b);
        let eoff = ectx.builder.ins().imul_imm_s(row, 8);
        let ep = ectx.builder.ins().iadd(entities_ptr, eoff);
        let row_entity = ectx.builder.ins().load(clif_types::I64, flags, ep, 0);
        ectx.builder.ins().jump(ent_merge_b, &[row_entity.into()]);
        ectx.builder.switch_to_block(ent_merge_b);
        ectx.builder.seal_block(ent_merge_b);
        let row_entity = ectx.builder.block_params(ent_merge_b)[0];

        // Resolve per-row column pointers & optional presence.
        let mut runtime_cols = Vec::with_capacity(col_metas.len());
        let mut entity_name_ptr = None;
        for cm in &col_metas {
            let (rptr, is_some) = if cm.sparse {
                let cp_nn = ectx.builder.ins().icmp_imm_s(IntCC::NotEqual, cm.ptr, 0);
                let lb = ectx.builder.create_block();
                let nb = ectx.builder.create_block();
                let mb = ectx.builder.create_block();
                ectx.builder.append_block_param(mb, ptr_ty);
                ectx.builder.ins().brif(cp_nn, lb, &[], nb, &[]);
                ectx.builder.switch_to_block(nb);
                ectx.builder.seal_block(nb);
                ectx.builder.ins().jump(mb, &[z64.into()]);
                ectx.builder.switch_to_block(lb);
                ectx.builder.seal_block(lb);
                let off8 = ectx.builder.ins().imul_imm_s(row, 8);
                let gp = ectx.builder.ins().iadd(cm.ptr, off8);
                let target_p = ectx.builder.ins().load(ptr_ty, flags, gp, 0);
                ectx.builder.ins().jump(mb, &[target_p.into()]);
                ectx.builder.switch_to_block(mb);
                ectx.builder.seal_block(mb);
                let rp = ectx.builder.block_params(mb)[0];
                let some = ectx.builder.ins().icmp_imm_s(IntCC::NotEqual, rp, 0);
                (rp, some)
            } else {
                let cp_nn = ectx.builder.ins().icmp_imm_s(IntCC::NotEqual, cm.ptr, 0);
                let off = ectx.builder.ins().imul(row, cm.stride);
                let shifted = ectx.builder.ins().iadd(cm.ptr, off);
                let rp = ectx.builder.ins().select(cp_nn, shifted, z64);
                (rp, cp_nn)
            };

            // Per-row Changed / Added tick filter
            if cm.access == MirQueryAccess::Changed {
                let t_nn = ectx
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, cm.changed_ticks, 0);
                let chk_b = ectx.builder.create_block();
                let pass_b = ectx.builder.create_block();
                ectx.builder.ins().brif(t_nn, chk_b, &[], pass_b, &[]);
                ectx.builder.switch_to_block(chk_b);
                ectx.builder.seal_block(chk_b);
                let toff = ectx.builder.ins().imul_imm_s(row, 4);
                let tp = ectx.builder.ins().iadd(cm.changed_ticks, toff);
                let ctick = ectx.builder.ins().load(clif_types::I32, flags, tp, 0);
                let newer = emit_is_newer_than(&mut ectx.builder, ctick, last_run, this_run);
                ectx.builder.ins().brif(newer, pass_b, &[], row_step, &[]);
                ectx.builder.switch_to_block(pass_b);
                ectx.builder.seal_block(pass_b);
            } else if cm.access == MirQueryAccess::Added {
                let t_nn = ectx
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, cm.added_ticks, 0);
                let chk_b = ectx.builder.create_block();
                let pass_b = ectx.builder.create_block();
                ectx.builder.ins().brif(t_nn, chk_b, &[], pass_b, &[]);
                ectx.builder.switch_to_block(chk_b);
                ectx.builder.seal_block(chk_b);
                let toff = ectx.builder.ins().imul_imm_s(row, 4);
                let tp = ectx.builder.ins().iadd(cm.added_ticks, toff);
                let atick = ectx.builder.ins().load(clif_types::I32, flags, tp, 0);
                let newer = emit_is_newer_than(&mut ectx.builder, atick, last_run, this_run);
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
            });
        }

        ectx.queries.insert(
            pcb.chain.query_idx,
            ActiveQuery::Chunk {
                entity: row_entity,
                cols: runtime_cols,
            },
        );

        // `.named(...)` filter
        if let (Some((noff, ncap)), Some(en_ptr)) = (pcb.named_offset, entity_name_ptr) {
            let has_name = ectx.builder.ins().icmp_imm_s(IntCC::NotEqual, en_ptr, 0);
            let cmp_b = ectx.builder.create_block();
            ectx.builder.ins().brif(has_name, cmp_b, &[], row_step, &[]);
            ectx.builder.switch_to_block(cmp_b);
            ectx.builder.seal_block(cmp_b);
            let tgt_ptr = ectx.builder.ins().iadd_imm_s(ud_ptr, i64::from(noff));
            let eq = ectx.emit_inline_str_eq(en_ptr, 64, tgt_ptr, ncap);
            let pass_b = ectx.builder.create_block();
            ectx.builder.ins().brif(eq, pass_b, &[], row_step, &[]);
            ectx.builder.switch_to_block(pass_b);
            ectx.builder.seal_block(pass_b);
        }

        // `.filter(...)`
        if let Some(filt) = &pcb.chain.filter {
            let ok = ectx.eval_expr(filt)?;
            let pass_b = ectx.builder.create_block();
            ectx.builder.ins().brif(ok, pass_b, &[], row_step, &[]);
            ectx.builder.switch_to_block(pass_b);
            ectx.builder.seal_block(pass_b);
        }

        // Sink body
        let sink_term = match &pcb.chain.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                let term = ectx.emit_stmts(body)?;
                if !term && let Some(soff) = pcb.sink_offset {
                    emit_sink_count_inc(&mut ectx.builder, ud_ptr, soff, pcb.chain.parallel);
                }
                term
            }
            MirSink::SpawnBatch { item, .. } => {
                ectx.emit_spawn_in_chunk(item)?;
                if let Some(soff) = pcb.sink_offset {
                    emit_sink_count_inc(&mut ectx.builder, ud_ptr, soff, pcb.chain.parallel);
                }
                false
            }
            MirSink::Despawn => {
                ectx.emit_cmd_despawn_val(row_entity)?;
                if let Some(soff) = pcb.sink_offset {
                    emit_sink_count_inc(&mut ectx.builder, ud_ptr, soff, pcb.chain.parallel);
                }
                false
            }
            MirSink::Trigger {
                event,
                payload,
                target,
            } => {
                let tv = match target {
                    Some(te) => Some(ectx.eval_expr(te)?),
                    None => None,
                };
                ectx.emit_cmd_trigger_val(tv, event, payload)?;
                if let Some(soff) = pcb.sink_offset {
                    emit_sink_count_inc(&mut ectx.builder, ud_ptr, soff, pcb.chain.parallel);
                }
                false
            }
            MirSink::SendMsg { message, payload } => {
                ectx.emit_cmd_send_msg(message, payload)?;
                if let Some(soff) = pcb.sink_offset {
                    emit_sink_count_inc(&mut ectx.builder, ud_ptr, soff, pcb.chain.parallel);
                }
                false
            }
            MirSink::Reduce { acc_name, expr, .. } => {
                if pcb.chain.parallel {
                    return Err(KratuError::Codegen(
                        "parallel Reduce sink cannot run safely across worker threads".into(),
                    ));
                }
                if let (Some(soff), Some(sty)) = (pcb.sink_offset, &pcb.sink_ty) {
                    let acc_ptr = ectx.builder.ins().iadd_imm_s(ud_ptr, i64::from(soff));
                    let prev = if clif_scalar_type(sty).is_some() {
                        ectx.locals.insert(
                            acc_name.clone(),
                            LocalBinding::UserDataScalar {
                                ud_ptr,
                                offset: soff,
                                ty: sty.clone(),
                                mutable: false,
                            },
                        )
                    } else {
                        ectx.locals.insert(
                            acc_name.clone(),
                            LocalBinding::Ptr {
                                addr: acc_ptr,
                                ty: sty.clone(),
                            },
                        )
                    };
                    let nv = ectx.eval_expr_for_type(expr, sty)?;
                    store_val_to_mem(&mut ectx.builder, ptr_ty, acc_ptr, sty, nv);
                    if let Some(p) = prev {
                        ectx.locals.insert(acc_name.clone(), p);
                    } else {
                        ectx.locals.remove(acc_name);
                    }
                }
                false
            }
            MirSink::Count => {
                if let Some(soff) = pcb.sink_offset {
                    emit_sink_count_inc(&mut ectx.builder, ud_ptr, soff, pcb.chain.parallel);
                }
                false
            }
            MirSink::Any { expr } => {
                let hit = ectx.eval_expr(expr)?;
                let hit_b = ectx.builder.create_block();
                ectx.builder.ins().brif(hit, hit_b, &[], row_step, &[]);
                ectx.builder.switch_to_block(hit_b);
                ectx.builder.seal_block(hit_b);
                if let Some(soff) = pcb.sink_offset {
                    let one = ectx.builder.ins().iconst(clif_types::I8, 1);
                    if pcb.chain.parallel {
                        let sp = ectx.builder.ins().iadd_imm_s(ud_ptr, i64::from(soff));
                        ectx.builder.ins().atomic_store(flags, one, sp);
                    } else {
                        ectx.builder.ins().store(flags, one, ud_ptr, soff);
                    }
                }
                let dm = ectx.builder.use_var(dm_var);
                let stop = ectx
                    .builder
                    .ins()
                    .iconst(clif_types::I64, CHUNK_STOP as i64);
                let ret_mask = ectx.builder.ins().bor(dm, stop);
                ectx.builder.ins().return_(&[ret_mask]);
                true
            }
        };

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
        let final_dm = ectx.builder.use_var(dm_var);
        ectx.builder.ins().return_(&[final_dm]);
        ectx.builder.finalize(target_cfg);
    }
    let cb_name = format!("chunk_cb_{}", pcb.cb_id);
    verify_and_define(module, pcb.func_id, &cb_name, &mut ctx, clif_out)
}

fn emit_sink_count_inc(
    builder: &mut FunctionBuilder<'_>,
    ud_ptr: Value,
    soff: i32,
    parallel: bool,
) {
    let flags = MemFlagsData::new();
    if parallel {
        let sp = builder.ins().iadd_imm_s(ud_ptr, i64::from(soff));
        let one = builder.ins().iconst(clif_types::I64, 1);
        builder
            .ins()
            .atomic_rmw(clif_types::I64, flags, AtomicRmwOp::Add, sp, one);
    } else {
        let cur_cnt = builder.ins().load(clif_types::I64, flags, ud_ptr, soff);
        let inc = builder.ins().iadd_imm_s(cur_cnt, 1);
        builder.ins().store(flags, inc, ud_ptr, soff);
    }
}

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
        out.push_str(&format!("; fn {label}\n"));
        out.push_str(&ctx.func.display().to_string());
        out.push('\n');
    }
    module.define_function(func_id, ctx)?;
    module.clear_context(ctx);
    Ok(())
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

fn lvalue_ty(lv: &MirLValue) -> MirType {
    match lv {
        MirLValue::Local { ty, .. }
        | MirLValue::QueryCol { ty, .. }
        | MirLValue::Res { ty, .. }
        | MirLValue::Field { ty, .. } => ty.clone(),
        MirLValue::Index { elem_ty, .. } => elem_ty.clone(),
    }
}
