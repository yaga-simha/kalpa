//! Scalar, vector, aggregate, and zero-trap expression & l-value lowering.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{self, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Linkage, Module};
use kalpa_abi::{LOG_LEVEL_ERROR, RESOLVE_KIND_STATE};

use super::emit::FnEmitCtx;
use super::types::{
    HOST_COSF_SYM, HOST_SINF_SYM, KratuError, LeafAbiScalar, LeafCallConv, LeafRetKind,
};
use crate::mir::{
    BinOp, GlobalTransformMethodKind, InlineStrMethodKind, InputMethodKind, IntrinsicKind,
    MirConst, MirExpr, MirLValue, MirType, OptionLayout, OptionMethodKind, UnaryOp, align_up,
};

/// `(query_idx, term_idx, col_idx)` returned from l-value address resolution.
pub(crate) type QueryColRef = (u32, u32, u32);

/// Maps a scalar [`MirType`] to its Cranelift IR type, or `None` for `Unit` / aggregates.
pub(crate) fn clif_scalar_type(ty: &MirType) -> Option<ir::Type> {
    Some(match ty {
        MirType::Bool | MirType::U8 | MirType::I8 | MirType::Enum { .. } => ir::types::I8,
        MirType::U16 | MirType::I16 => ir::types::I16,
        MirType::U32 | MirType::I32 => ir::types::I32,
        MirType::U64 | MirType::I64 | MirType::Entity | MirType::Usize => ir::types::I64,
        MirType::F32 => ir::types::F32,
        MirType::F64 => ir::types::F64,
        MirType::Option(inner) => match MirType::option_niche_layout(inner) {
            OptionLayout::EntityNiche => ir::types::I64,
            OptionLayout::BoolNiche | OptionLayout::EnumNiche => ir::types::I8,
            OptionLayout::PodTag { .. } => return None,
        },
        MirType::Unit
        | MirType::Vec2
        | MirType::Vec3
        | MirType::Vec4
        | MirType::Quat
        | MirType::Mat4
        | MirType::InlineStr(_)
        | MirType::Array(_, _)
        | MirType::Struct { .. } => return None,
    })
}

pub(crate) fn alloc_stack_slot(
    builder: &mut FunctionBuilder<'_>,
    size: u32,
    align: u32,
) -> ir::StackSlot {
    let shift = align.max(1).trailing_zeros().min(4) as u8;
    builder.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        size.max(1),
        shift,
    ))
}

pub(crate) fn emit_mem_zero(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    dst: Value,
    size: u32,
) {
    if size == 0 {
        return;
    }
    let flags = MemFlagsData::new();
    let zero64 = builder.ins().iconst(ir::types::I64, 0);
    if size <= 64 {
        let mut off = 0i32;
        let mut rem = size;
        while rem >= 8 {
            builder.ins().store(flags, zero64, dst, off);
            off += 8;
            rem -= 8;
        }
        if rem >= 4 {
            let z32 = builder.ins().iconst(ir::types::I32, 0);
            builder.ins().store(flags, z32, dst, off);
            off += 4;
            rem -= 4;
        }
        if rem >= 2 {
            let z16 = builder.ins().iconst(ir::types::I16, 0);
            builder.ins().store(flags, z16, dst, off);
            off += 2;
            rem -= 2;
        }
        if rem >= 1 {
            let z8 = builder.ins().iconst(ir::types::I8, 0);
            builder.ins().store(flags, z8, dst, off);
        }
        return;
    }

    let chunks = i64::from(size / 8);
    let idx_var = builder.declare_var(ptr_ty);
    let z = builder.ins().iconst(ptr_ty, 0);
    builder.def_var(idx_var, z);
    let hdr = builder.create_block();
    let body = builder.create_block();
    let done = builder.create_block();
    builder.ins().jump(hdr, &[]);
    builder.switch_to_block(hdr);
    let cur = builder.use_var(idx_var);
    let cond = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, cur, chunks);
    builder.ins().brif(cond, body, &[], done, &[]);
    builder.switch_to_block(body);
    let byte_off = builder.ins().imul_imm_s(cur, 8);
    let p = builder.ins().iadd(dst, byte_off);
    builder.ins().store(flags, zero64, p, 0);
    let next = builder.ins().iadd_imm_s(cur, 1);
    builder.def_var(idx_var, next);
    builder.ins().jump(hdr, &[]);
    builder.seal_block(body);
    builder.seal_block(hdr);
    builder.switch_to_block(done);
    builder.seal_block(done);

    let mut off = (size / 8 * 8) as i32;
    let mut rem = size % 8;
    if rem >= 4 {
        let z32 = builder.ins().iconst(ir::types::I32, 0);
        builder.ins().store(flags, z32, dst, off);
        off += 4;
        rem -= 4;
    }
    if rem >= 2 {
        let z16 = builder.ins().iconst(ir::types::I16, 0);
        builder.ins().store(flags, z16, dst, off);
        off += 2;
        rem -= 2;
    }
    if rem >= 1 {
        let z8 = builder.ins().iconst(ir::types::I8, 0);
        builder.ins().store(flags, z8, dst, off);
    }
}

pub(crate) fn emit_mem_copy(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    dst: Value,
    src: Value,
    size: u32,
) {
    if size == 0 {
        return;
    }
    let flags = MemFlagsData::new();
    if size <= 64 {
        let mut off = 0i32;
        let mut rem = size;
        while rem >= 8 {
            let v = builder.ins().load(ir::types::I64, flags, src, off);
            builder.ins().store(flags, v, dst, off);
            off += 8;
            rem -= 8;
        }
        if rem >= 4 {
            let v = builder.ins().load(ir::types::I32, flags, src, off);
            builder.ins().store(flags, v, dst, off);
            off += 4;
            rem -= 4;
        }
        if rem >= 2 {
            let v = builder.ins().load(ir::types::I16, flags, src, off);
            builder.ins().store(flags, v, dst, off);
            off += 2;
            rem -= 2;
        }
        if rem >= 1 {
            let v = builder.ins().load(ir::types::I8, flags, src, off);
            builder.ins().store(flags, v, dst, off);
        }
        return;
    }

    let chunks = i64::from(size / 8);
    let idx_var = builder.declare_var(ptr_ty);
    let z = builder.ins().iconst(ptr_ty, 0);
    builder.def_var(idx_var, z);
    let hdr = builder.create_block();
    let body = builder.create_block();
    let done = builder.create_block();
    builder.ins().jump(hdr, &[]);
    builder.switch_to_block(hdr);
    let cur = builder.use_var(idx_var);
    let cond = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, cur, chunks);
    builder.ins().brif(cond, body, &[], done, &[]);
    builder.switch_to_block(body);
    let byte_off = builder.ins().imul_imm_s(cur, 8);
    let sp = builder.ins().iadd(src, byte_off);
    let dp = builder.ins().iadd(dst, byte_off);
    let v = builder.ins().load(ir::types::I64, flags, sp, 0);
    builder.ins().store(flags, v, dp, 0);
    let next = builder.ins().iadd_imm_s(cur, 1);
    builder.def_var(idx_var, next);
    builder.ins().jump(hdr, &[]);
    builder.seal_block(body);
    builder.seal_block(hdr);
    builder.switch_to_block(done);
    builder.seal_block(done);

    let mut off = (size / 8 * 8) as i32;
    let mut rem = size % 8;
    if rem >= 4 {
        let v = builder.ins().load(ir::types::I32, flags, src, off);
        builder.ins().store(flags, v, dst, off);
        off += 4;
        rem -= 4;
    }
    if rem >= 2 {
        let v = builder.ins().load(ir::types::I16, flags, src, off);
        builder.ins().store(flags, v, dst, off);
        off += 2;
        rem -= 2;
    }
    if rem >= 1 {
        let v = builder.ins().load(ir::types::I8, flags, src, off);
        builder.ins().store(flags, v, dst, off);
    }
}

pub(crate) fn store_val_to_mem(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    dst: Value,
    ty: &MirType,
    val: Value,
) {
    if let Some(cty) = clif_scalar_type(ty) {
        let _ = cty;
        builder.ins().store(MemFlagsData::new(), val, dst, 0);
    } else {
        let sz = ty.size();
        if sz > 0 {
            emit_mem_copy(builder, ptr_ty, dst, val, sz);
        }
    }
}

pub(crate) fn load_val_from_mem(
    builder: &mut FunctionBuilder<'_>,
    src: Value,
    ty: &MirType,
) -> Value {
    if let Some(cty) = clif_scalar_type(ty) {
        builder.ins().load(cty, MemFlagsData::new(), src, 0)
    } else {
        src
    }
}

impl FnEmitCtx<'_, '_> {
    pub(crate) fn eval_expr(&mut self, expr: &MirExpr) -> Result<Value, KratuError> {
        match expr {
            MirExpr::Literal(c) => self.eval_const(c, None),
            MirExpr::Local { name, ty } => {
                if let Some(b) = self.locals.get(name).cloned() {
                    Ok(b.read(self))
                } else if *ty == MirType::Unit {
                    Ok(self.builder.ins().iconst(ir::types::I8, 0))
                } else {
                    Err(KratuError::Codegen(format!("unbound local `{name}`")))
                }
            }
            MirExpr::StateHandle(state_name) => {
                let h_idx = self.data.handle_index(RESOLVE_KIND_STATE, state_name)?;
                Ok(self.load_handle(h_idx))
            }
            MirExpr::QueryEntity(q_idx) => self.read_query_entity(*q_idx),
            MirExpr::QueryColRead {
                query_idx,
                term_idx,
                col_idx,
                is_opt,
                sparse,
                ty,
            } => self.read_query_col(*query_idx, *term_idx, *col_idx, *is_opt, *sparse, ty),
            MirExpr::QueryOptIsSome {
                query_idx,
                term_idx,
                col_idx,
                sparse,
            } => self.read_query_opt_is_some(*query_idx, *term_idx, *col_idx, *sparse),
            MirExpr::ResRead { res_idx, ty } => {
                let ptr = self.call_res_ptr(*res_idx, false)?;
                self.safe_load_or_zero(ptr, ty)
            }
            MirExpr::EventPayload(ty) => {
                if let Some((ptr, _)) = &self.event_payload {
                    let p = *ptr;
                    self.safe_load_or_zero(p, ty)
                } else {
                    Ok(self.zero_val(ty))
                }
            }
            MirExpr::EventTarget => Ok(self
                .event_target
                .unwrap_or_else(|| self.builder.ins().iconst(ir::types::I64, 0))),
            MirExpr::InState { state, variant } => {
                let res_idx = self.in_state_map.get(state).copied().ok_or_else(|| {
                    KratuError::Codegen(format!("missing InState resource for `{state}`"))
                })?;
                let ptr = self.call_res_ptr(res_idx, false)?;
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
                let nonnull_b = self.builder.create_block();
                let null_b = self.builder.create_block();
                let merge_b = self.builder.create_block();
                self.builder.append_block_param(merge_b, ir::types::I8);
                self.builder
                    .ins()
                    .brif(is_null, null_b, &[], nonnull_b, &[]);

                self.builder.switch_to_block(null_b);
                self.builder.seal_block(null_b);
                let f = self.builder.ins().iconst(ir::types::I8, 0);
                self.builder.ins().jump(merge_b, &[f.into()]);

                self.builder.switch_to_block(nonnull_b);
                self.builder.seal_block(nonnull_b);
                let cur = self
                    .builder
                    .ins()
                    .load(ir::types::I32, MemFlagsData::new(), ptr, 0);
                let eq = self
                    .builder
                    .ins()
                    .icmp_imm_u(IntCC::Equal, cur, i64::from(*variant));
                self.builder.ins().jump(merge_b, &[eq.into()]);

                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                Ok(self.builder.block_params(merge_b)[0])
            }
            MirExpr::Field { base, offset, ty } => {
                let base_ptr = self.eval_expr(base)?;
                let p = if *offset == 0 {
                    base_ptr
                } else {
                    self.builder.ins().iadd_imm_s(base_ptr, i64::from(*offset))
                };
                Ok(load_val_from_mem(&mut self.builder, p, ty))
            }
            MirExpr::Index {
                base,
                index,
                elem_size,
                len,
                elem_ty,
            } => {
                let base_ptr = self.eval_expr(base)?;
                let idx_val = self.eval_expr(index)?;
                let idx_ty = index.ty();
                let clamped = self.emit_bounds_guard(idx_val, &idx_ty, *len)?;
                if *len == 0 {
                    return Ok(self.zero_val(elem_ty));
                }
                let off = self
                    .builder
                    .ins()
                    .imul_imm_s(clamped, i64::from(*elem_size));
                let p = self.builder.ins().iadd(base_ptr, off);
                Ok(load_val_from_mem(&mut self.builder, p, elem_ty))
            }
            MirExpr::Swizzle {
                base,
                src_lanes: _,
                indices,
                ty,
            } => {
                let bp = self.eval_expr(base)?;
                if indices.len() == 1 {
                    let off = i32::from(indices[0]) * 4;
                    Ok(self
                        .builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), bp, off))
                } else {
                    let (sz, al) = ty.layout();
                    let ss = alloc_stack_slot(&mut self.builder, sz, al);
                    let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                    for (dst_i, &src_i) in indices.iter().enumerate() {
                        let v = self.builder.ins().load(
                            ir::types::F32,
                            MemFlagsData::new(),
                            bp,
                            i32::from(src_i) * 4,
                        );
                        self.builder
                            .ins()
                            .store(MemFlagsData::new(), v, dst, (dst_i as i32) * 4);
                    }
                    Ok(dst)
                }
            }
            MirExpr::Unary { op, expr, ty } => self.eval_unary(*op, expr, ty),
            MirExpr::Binary { op, lhs, rhs, ty } => self.eval_binary(*op, lhs, rhs, ty),
            MirExpr::Cast { expr, from, to } => self.eval_cast(expr, from, to),
            MirExpr::ConstructVec { ty, elems } => {
                let (sz, al) = ty.layout();
                let ss = alloc_stack_slot(&mut self.builder, sz, al);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                for (i, e) in elems.iter().enumerate() {
                    let v = self.eval_expr(e)?;
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), v, dst, (i as i32) * 4);
                }
                Ok(dst)
            }
            MirExpr::ConstructMat { elems } => {
                let ss = alloc_stack_slot(&mut self.builder, 64, 16);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                for (i, e) in elems.iter().enumerate() {
                    let v = self.eval_expr(e)?;
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), v, dst, (i as i32) * 4);
                }
                Ok(dst)
            }
            MirExpr::ConstructArray {
                elem_ty,
                elems,
                repeat,
            } => {
                let count = repeat.unwrap_or(elems.len() as u32);
                let (esz, eal) = elem_ty.layout();
                let total = esz.saturating_mul(count);
                let ss = alloc_stack_slot(&mut self.builder, total, eal);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                if let Some(rep) = repeat {
                    if let Some(first) = elems.first() {
                        let v = self.eval_expr_for_type(first, elem_ty)?;
                        if esz > 0 && *rep > 0 {
                            if *rep <= 8 {
                                for i in 0..*rep {
                                    let p = self
                                        .builder
                                        .ins()
                                        .iadd_imm_s(dst, i64::from(i.saturating_mul(esz)));
                                    store_val_to_mem(&mut self.builder, self.ptr_ty, p, elem_ty, v);
                                }
                            } else {
                                let idx_var = self.builder.declare_var(self.ptr_ty);
                                let zero = self.builder.ins().iconst(self.ptr_ty, 0);
                                self.builder.def_var(idx_var, zero);
                                let hdr = self.builder.create_block();
                                let body = self.builder.create_block();
                                let done = self.builder.create_block();
                                self.builder.ins().jump(hdr, &[]);
                                self.builder.switch_to_block(hdr);
                                let cur = self.builder.use_var(idx_var);
                                let cond = self.builder.ins().icmp_imm_u(
                                    IntCC::UnsignedLessThan,
                                    cur,
                                    i64::from(*rep),
                                );
                                self.builder.ins().brif(cond, body, &[], done, &[]);
                                self.builder.switch_to_block(body);
                                self.builder.seal_block(body);
                                let byte_off = self.builder.ins().imul_imm_s(cur, i64::from(esz));
                                let p = self.builder.ins().iadd(dst, byte_off);
                                store_val_to_mem(&mut self.builder, self.ptr_ty, p, elem_ty, v);
                                let next = self.builder.ins().iadd_imm_s(cur, 1);
                                self.builder.def_var(idx_var, next);
                                self.builder.ins().jump(hdr, &[]);
                                self.builder.seal_block(hdr);
                                self.builder.switch_to_block(done);
                                self.builder.seal_block(done);
                            }
                        }
                    } else if total > 0 {
                        emit_mem_zero(&mut self.builder, self.ptr_ty, dst, total);
                    }
                } else {
                    for (i, e) in elems.iter().enumerate() {
                        if esz == 0 {
                            let _ = self.eval_expr_for_type(e, elem_ty)?;
                        } else {
                            let p = self
                                .builder
                                .ins()
                                .iadd_imm_s(dst, i64::from((i as u32).saturating_mul(esz)));
                            self.eval_into_mem(e, p, Some(elem_ty))?;
                        }
                    }
                }
                Ok(dst)
            }
            MirExpr::ConstructStruct {
                ty,
                default_bytes,
                field_writes,
            } => {
                let (sz, al) = ty.layout();
                let ss = alloc_stack_slot(&mut self.builder, sz, al);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                self.init_bytes_into(dst, sz, default_bytes);
                for (off, ex) in field_writes {
                    let target_ty = field_type_at_offset(ty, *off);
                    let fptr = self.builder.ins().iadd_imm_s(dst, i64::from(*off));
                    self.eval_into_mem(ex, fptr, target_ty.as_ref())?;
                }
                Ok(dst)
            }
            MirExpr::OptionSome { expr, inner_ty } => {
                match MirType::option_niche_layout(inner_ty) {
                    OptionLayout::EntityNiche | OptionLayout::EnumNiche => self.eval_expr(expr),
                    OptionLayout::BoolNiche => {
                        let val = self.eval_expr(expr)?;
                        let one = self.builder.ins().iconst(ir::types::I8, 1);
                        Ok(self.builder.ins().band(val, one))
                    }
                    OptionLayout::PodTag {
                        size,
                        align,
                        value_offset,
                    } => {
                        let ss = alloc_stack_slot(&mut self.builder, size, align);
                        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                        emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                        let one = self.builder.ins().iconst(ir::types::I8, 1);
                        self.builder.ins().store(MemFlagsData::new(), one, dst, 0);
                        let vp = self.builder.ins().iadd_imm_s(dst, i64::from(value_offset));
                        self.eval_into_mem(expr, vp, Some(inner_ty))?;
                        Ok(dst)
                    }
                }
            }
            MirExpr::OptionNone { inner_ty } => self.eval_option_none(inner_ty),
            MirExpr::OptionMethod {
                kind,
                expr,
                default,
                inner_ty,
            } => self.eval_option_method(*kind, expr, default.as_deref(), inner_ty),
            MirExpr::InlineStrMethod { kind, expr, cap } => {
                let ptr = self.eval_expr(expr)?;
                let raw_len = self
                    .builder
                    .ins()
                    .load(ir::types::I32, MemFlagsData::new(), ptr, 0);
                let cap_c = self.builder.ins().iconst(ir::types::I32, i64::from(*cap));
                let len = self.builder.ins().umin(raw_len, cap_c);
                match kind {
                    InlineStrMethodKind::Len => Ok(len),
                    InlineStrMethodKind::IsEmpty => {
                        Ok(self.builder.ins().icmp_imm_u(IntCC::Equal, len, 0))
                    }
                }
            }
            MirExpr::MathIntrinsic { kind, args, ty } => self.eval_intrinsic(*kind, args, ty),
            MirExpr::ExternFnCall {
                symbol,
                params,
                ret,
                args,
                ..
            } => self.eval_extern_call(symbol, params, ret, args),
            MirExpr::HelperFnCall { name, args, ret } => self.eval_helper_call(name, args, ret),
            MirExpr::InputMethod {
                res_idx,
                kind,
                code,
            } => self.eval_input_method(*res_idx, *kind, *code),
            MirExpr::GlobalTransformMethod { expr, kind } => {
                let gt_ptr = self.eval_expr(expr)?;
                let ss = alloc_stack_slot(&mut self.builder, 12, 4);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                let off = match kind {
                    GlobalTransformMethodKind::Right => 0,
                    GlobalTransformMethodKind::Up => 16,
                    GlobalTransformMethodKind::Forward => 32,
                    GlobalTransformMethodKind::Translation => 48,
                };
                if *kind == GlobalTransformMethodKind::Forward {
                    for i in 0..3 {
                        let f = self.builder.ins().load(
                            ir::types::F32,
                            MemFlagsData::new(),
                            gt_ptr,
                            off + i * 4,
                        );
                        let neg = self.builder.ins().fneg(f);
                        self.builder
                            .ins()
                            .store(MemFlagsData::new(), neg, dst, i * 4);
                    }
                } else {
                    let src = self.builder.ins().iadd_imm_s(gt_ptr, i64::from(off));
                    emit_mem_copy(&mut self.builder, self.ptr_ty, dst, src, 12);
                }
                Ok(dst)
            }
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
            ),
            MirExpr::MatchExpr {
                scrutinee,
                scrutinee_ty,
                arms,
                ty,
            } => self.eval_match_expr(scrutinee, scrutinee_ty, arms, ty),
            MirExpr::QueryExpr(q) => self.emit_query_chain(q, true),
        }
    }

    pub(crate) fn eval_expr_for_type(
        &mut self,
        expr: &MirExpr,
        expected_ty: &MirType,
    ) -> Result<Value, KratuError> {
        if let MirType::InlineStr(dst_cap) = expected_ty {
            if let MirExpr::Literal(MirConst::Str(s)) = expr {
                let ss = alloc_stack_slot(&mut self.builder, 4 + *dst_cap, 4);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                self.write_str_literal_to_inline(dst, s, *dst_cap);
                return Ok(dst);
            }
            let val = self.eval_expr(expr)?;
            if let MirType::InlineStr(src_cap) = expr.ty()
                && src_cap != *dst_cap
            {
                let ss = alloc_stack_slot(&mut self.builder, 4 + *dst_cap, 4);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                self.copy_inline_str(dst, *dst_cap, val, src_cap);
                return Ok(dst);
            }
            return Ok(val);
        }
        self.eval_expr(expr)
    }

    pub(crate) fn eval_into_mem(
        &mut self,
        expr: &MirExpr,
        dst: Value,
        expected_ty: Option<&MirType>,
    ) -> Result<(), KratuError> {
        if let MirExpr::Literal(MirConst::Str(s)) = expr
            && let Some(MirType::InlineStr(cap)) = expected_ty
        {
            self.write_str_literal_to_inline(dst, s, *cap);
            return Ok(());
        }
        let val = self.eval_expr(expr)?;
        let ty = expr.ty();
        if let (Some(MirType::InlineStr(dst_cap)), MirType::InlineStr(src_cap)) = (expected_ty, &ty)
            && dst_cap != src_cap
        {
            self.copy_inline_str(dst, *dst_cap, val, *src_cap);
            return Ok(());
        }
        store_val_to_mem(&mut self.builder, self.ptr_ty, dst, &ty, val);
        Ok(())
    }

    pub(crate) fn copy_inline_str(&mut self, dst: Value, dst_cap: u32, src: Value, src_cap: u32) {
        emit_mem_zero(&mut self.builder, self.ptr_ty, dst, 4 + dst_cap);
        let raw_len = self
            .builder
            .ins()
            .load(ir::types::I32, MemFlagsData::new(), src, 0);
        let max_c = self
            .builder
            .ins()
            .iconst(ir::types::I32, i64::from(dst_cap.min(src_cap)));
        let clen = self.builder.ins().umin(raw_len, max_c);
        self.builder.ins().store(MemFlagsData::new(), clen, dst, 0);
        let clen_ptr = self.builder.ins().uextend(self.ptr_ty, clen);
        let idx_v = self.builder.declare_var(self.ptr_ty);
        let z = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.def_var(idx_v, z);
        let hdr = self.builder.create_block();
        let body = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().jump(hdr, &[]);
        self.builder.switch_to_block(hdr);
        let cur = self.builder.use_var(idx_v);
        let cond = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, cur, clen_ptr);
        self.builder.ins().brif(cond, body, &[], done, &[]);
        self.builder.switch_to_block(body);
        let sp = self.builder.ins().iadd(src, cur);
        let dp = self.builder.ins().iadd(dst, cur);
        let b = self
            .builder
            .ins()
            .load(ir::types::I8, MemFlagsData::new(), sp, 4);
        self.builder.ins().store(MemFlagsData::new(), b, dp, 4);
        let next = self.builder.ins().iadd_imm_s(cur, 1);
        self.builder.def_var(idx_v, next);
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(body);
        self.builder.seal_block(hdr);
        self.builder.switch_to_block(done);
        self.builder.seal_block(done);
    }

    pub(crate) fn write_str_literal_to_inline(&mut self, dst: Value, s: &str, cap: u32) {
        emit_mem_zero(&mut self.builder, self.ptr_ty, dst, 4 + cap);
        let mut end = s.len().min(cap as usize);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        let len_c = self.builder.ins().iconst(ir::types::I32, end as i64);
        self.builder.ins().store(MemFlagsData::new(), len_c, dst, 0);
        if end > 0 {
            let (soff, _) = self.data.str_pool.intern(&s[..end]);
            let sbase = self.builder.ins().symbol_value(self.ptr_ty, self.strs_gv);
            let src = self.builder.ins().iadd_imm_s(sbase, i64::from(soff));
            let dp = self.builder.ins().iadd_imm_s(dst, 4);
            emit_mem_copy(&mut self.builder, self.ptr_ty, dp, src, end as u32);
        }
    }

    pub(crate) fn init_bytes_into(&mut self, dst: Value, size: u32, default_bytes: &[u8]) {
        if size == 0 {
            return;
        }
        if default_bytes.is_empty() {
            emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
            return;
        }
        let copy_len = (default_bytes.len() as u32).min(size);
        if let (Some(dgv), Some(&doff)) = (
            self.defaults_gv,
            self.data.default_slices.get(default_bytes),
        ) {
            let dbase = self.builder.ins().symbol_value(self.ptr_ty, dgv);
            let src = self.builder.ins().iadd_imm_s(dbase, i64::from(doff));
            emit_mem_copy(&mut self.builder, self.ptr_ty, dst, src, copy_len);
        } else {
            for (i, &b) in default_bytes[..copy_len as usize].iter().enumerate() {
                let bv = self.builder.ins().iconst(ir::types::I8, i64::from(b));
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), bv, dst, i as i32);
            }
        }
        if copy_len < size {
            let tail = self.builder.ins().iadd_imm_s(dst, i64::from(copy_len));
            emit_mem_zero(&mut self.builder, self.ptr_ty, tail, size - copy_len);
        }
    }

    pub(crate) fn eval_const(
        &mut self,
        c: &MirConst,
        target_str_cap: Option<u32>,
    ) -> Result<Value, KratuError> {
        Ok(match c {
            MirConst::Unit => self.builder.ins().iconst(ir::types::I8, 0),
            MirConst::Bool(b) => self.builder.ins().iconst(ir::types::I8, i64::from(*b)),
            MirConst::U8(v) => self.builder.ins().iconst(ir::types::I8, i64::from(*v)),
            MirConst::I8(v) => self.builder.ins().iconst(ir::types::I8, i64::from(*v)),
            MirConst::U16(v) => self.builder.ins().iconst(ir::types::I16, i64::from(*v)),
            MirConst::I16(v) => self.builder.ins().iconst(ir::types::I16, i64::from(*v)),
            MirConst::U32(v) => self.builder.ins().iconst(ir::types::I32, i64::from(*v)),
            MirConst::I32(v) => self.builder.ins().iconst(ir::types::I32, i64::from(*v)),
            MirConst::U64(v) => self.builder.ins().iconst(ir::types::I64, *v as i64),
            MirConst::I64(v) => self.builder.ins().iconst(ir::types::I64, *v),
            MirConst::Usize(v) => self.builder.ins().iconst(ir::types::I64, *v as i64),
            MirConst::F32(v) => self.builder.ins().f32const(*v),
            MirConst::F64(v) => self.builder.ins().f64const(*v),
            MirConst::EnumVariant { discriminant, .. } => self
                .builder
                .ins()
                .iconst(ir::types::I8, i64::from(*discriminant)),
            MirConst::Vec2(arr) => self.alloc_f32_array(arr, 4),
            MirConst::Vec3(arr) => self.alloc_f32_array(arr, 4),
            MirConst::Vec4(arr) | MirConst::Quat(arr) => self.alloc_f32_array(arr, 16),
            MirConst::Mat4(arr) => self.alloc_f32_array(arr, 16),
            MirConst::Str(s) => {
                let cap = target_str_cap.unwrap_or_else(|| align_up(s.len().max(4) as u32, 4));
                let ss = alloc_stack_slot(&mut self.builder, 4 + cap, 4);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                self.write_str_literal_to_inline(dst, s, cap);
                dst
            }
        })
    }

    fn alloc_f32_array(&mut self, arr: &[f32], align: u32) -> Value {
        let ss = alloc_stack_slot(&mut self.builder, (arr.len() * 4) as u32, align);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        for (i, &f) in arr.iter().enumerate() {
            let fv = self.builder.ins().f32const(f);
            self.builder
                .ins()
                .store(MemFlagsData::new(), fv, dst, (i as i32) * 4);
        }
        dst
    }

    pub(crate) fn zero_val(&mut self, ty: &MirType) -> Value {
        if let Some(cty) = clif_scalar_type(ty) {
            if cty == ir::types::F32 {
                self.builder.ins().f32const(0.0)
            } else if cty == ir::types::F64 {
                self.builder.ins().f64const(0.0)
            } else {
                self.builder.ins().iconst(cty, 0)
            }
        } else if *ty == MirType::Unit {
            self.builder.ins().iconst(ir::types::I8, 0)
        } else {
            let (sz, al) = ty.layout();
            if sz == 0 {
                return self.builder.ins().iconst(self.ptr_ty, 0);
            }
            let ss = alloc_stack_slot(&mut self.builder, sz, al);
            let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            emit_mem_zero(&mut self.builder, self.ptr_ty, dst, sz);
            dst
        }
    }

    pub(crate) fn safe_load_or_zero(
        &mut self,
        ptr: Value,
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        if *ty == MirType::Unit {
            return Ok(self.builder.ins().iconst(ir::types::I8, 0));
        }
        if let Some(cty) = clif_scalar_type(ty) {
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
            Ok(self.builder.block_params(merge_b)[0])
        } else {
            let (sz, al) = ty.layout();
            let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
            let ok_b = self.builder.create_block();
            let null_b = self.builder.create_block();
            let merge_b = self.builder.create_block();
            self.builder.append_block_param(merge_b, self.ptr_ty);
            self.builder.ins().brif(is_null, null_b, &[], ok_b, &[]);

            self.builder.switch_to_block(null_b);
            self.builder.seal_block(null_b);
            let ss = alloc_stack_slot(&mut self.builder, sz, al);
            let zptr = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            emit_mem_zero(&mut self.builder, self.ptr_ty, zptr, sz);
            self.builder.ins().jump(merge_b, &[zptr.into()]);

            self.builder.switch_to_block(ok_b);
            self.builder.seal_block(ok_b);
            self.builder.ins().jump(merge_b, &[ptr.into()]);

            self.builder.switch_to_block(merge_b);
            self.builder.seal_block(merge_b);
            Ok(self.builder.block_params(merge_b)[0])
        }
    }

    fn eval_option_none(&mut self, inner_ty: &MirType) -> Result<Value, KratuError> {
        Ok(match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche => self.builder.ins().iconst(ir::types::I64, 0),
            OptionLayout::BoolNiche => self.builder.ins().iconst(ir::types::I8, 2),
            OptionLayout::EnumNiche => self.builder.ins().iconst(ir::types::I8, 255),
            OptionLayout::PodTag { size, align, .. } => {
                let ss = alloc_stack_slot(&mut self.builder, size, align);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                dst
            }
        })
    }

    pub(crate) fn option_is_some_val(&mut self, inner_ty: &MirType, opt_val: Value) -> Value {
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche => self.builder.ins().icmp_imm_u(IntCC::NotEqual, opt_val, 0),
            OptionLayout::BoolNiche => self.builder.ins().icmp_imm_u(IntCC::NotEqual, opt_val, 2),
            OptionLayout::EnumNiche => self.builder.ins().icmp_imm_u(IntCC::NotEqual, opt_val, 255),
            OptionLayout::PodTag { .. } => {
                let flag = self
                    .builder
                    .ins()
                    .load(ir::types::I8, MemFlagsData::new(), opt_val, 0);
                self.builder.ins().icmp_imm_u(IntCC::NotEqual, flag, 0)
            }
        }
    }

    pub(crate) fn option_unwrap_val(&mut self, inner_ty: &MirType, opt_val: Value) -> Value {
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche | OptionLayout::BoolNiche | OptionLayout::EnumNiche => {
                opt_val
            }
            OptionLayout::PodTag { value_offset, .. } => {
                let vp = self
                    .builder
                    .ins()
                    .iadd_imm_s(opt_val, i64::from(value_offset));
                load_val_from_mem(&mut self.builder, vp, inner_ty)
            }
        }
    }

    fn eval_option_method(
        &mut self,
        kind: OptionMethodKind,
        expr: &MirExpr,
        default: Option<&MirExpr>,
        inner_ty: &MirType,
    ) -> Result<Value, KratuError> {
        let opt_val = self.eval_expr(expr)?;
        let is_some = self.option_is_some_val(inner_ty, opt_val);
        match kind {
            OptionMethodKind::IsSome => Ok(is_some),
            OptionMethodKind::IsNone => {
                let one = self.builder.ins().iconst(ir::types::I8, 1);
                Ok(self.builder.ins().bxor(is_some, one))
            }
            OptionMethodKind::UnwrapOr => {
                let def_expr = default.ok_or_else(|| {
                    KratuError::Codegen("OptionMethod::UnwrapOr missing default".into())
                })?;
                let res_ty = clif_scalar_type(inner_ty).unwrap_or(self.ptr_ty);
                let some_b = self.builder.create_block();
                let none_b = self.builder.create_block();
                let merge_b = self.builder.create_block();
                self.builder.append_block_param(merge_b, res_ty);
                self.builder.ins().brif(is_some, some_b, &[], none_b, &[]);

                self.builder.switch_to_block(some_b);
                self.builder.seal_block(some_b);
                let some_v = self.option_unwrap_val(inner_ty, opt_val);
                self.builder.ins().jump(merge_b, &[some_v.into()]);

                self.builder.switch_to_block(none_b);
                self.builder.seal_block(none_b);
                let def_v = self.eval_expr_for_type(def_expr, inner_ty)?;
                self.builder.ins().jump(merge_b, &[def_v.into()]);

                self.builder.switch_to_block(merge_b);
                self.builder.seal_block(merge_b);
                Ok(self.builder.block_params(merge_b)[0])
            }
        }
    }

    fn eval_unary(
        &mut self,
        op: UnaryOp,
        expr: &MirExpr,
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let v = self.eval_expr(expr)?;
        match op {
            UnaryOp::Neg => {
                if ty.is_float() {
                    Ok(self.builder.ins().fneg(v))
                } else if ty.is_int() {
                    Ok(self.builder.ins().ineg(v))
                } else if let Some(lanes) = vec_lanes(ty) {
                    let (sz, al) = ty.layout();
                    let ss = alloc_stack_slot(&mut self.builder, sz, al);
                    let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                    for i in 0..lanes {
                        let f =
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), v, i * 4);
                        let nf = self.builder.ins().fneg(f);
                        self.builder
                            .ins()
                            .store(MemFlagsData::new(), nf, dst, i * 4);
                    }
                    Ok(dst)
                } else {
                    Err(KratuError::Codegen(format!("unsupported Neg on {ty:?}")))
                }
            }
            UnaryOp::Not => {
                let one = self.builder.ins().iconst(ir::types::I8, 1);
                Ok(self.builder.ins().bxor(v, one))
            }
            UnaryOp::BitNot => Ok(self.builder.ins().bnot(v)),
        }
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        lhs: &MirExpr,
        rhs: &MirExpr,
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        if op == BinOp::And {
            return self.eval_short_circuit(lhs, rhs, true);
        }
        if op == BinOp::Or {
            return self.eval_short_circuit(lhs, rhs, false);
        }

        let lty = lhs.ty();
        let rty = rhs.ty();
        let lv = self.eval_expr(lhs)?;
        let rv = self.eval_expr(rhs)?;
        self.apply_binary_vals(op, &lty, lv, &rty, rv, ty)
    }

    fn eval_short_circuit(
        &mut self,
        lhs: &MirExpr,
        rhs: &MirExpr,
        is_and: bool,
    ) -> Result<Value, KratuError> {
        let lv = self.eval_expr(lhs)?;
        let rhs_b = self.builder.create_block();
        let short_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, ir::types::I8);
        if is_and {
            self.builder.ins().brif(lv, rhs_b, &[], short_b, &[]);
        } else {
            self.builder.ins().brif(lv, short_b, &[], rhs_b, &[]);
        }

        self.builder.switch_to_block(short_b);
        self.builder.seal_block(short_b);
        let sv = self.builder.ins().iconst(ir::types::I8, i64::from(!is_and));
        self.builder.ins().jump(merge_b, &[sv.into()]);

        self.builder.switch_to_block(rhs_b);
        self.builder.seal_block(rhs_b);
        let rv = self.eval_expr(rhs)?;
        self.builder.ins().jump(merge_b, &[rv.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    pub(crate) fn apply_binary_vals(
        &mut self,
        op: BinOp,
        lty: &MirType,
        lv: Value,
        rty: &MirType,
        rv: Value,
        out_ty: &MirType,
    ) -> Result<Value, KratuError> {
        // Matrix & Quaternion operations
        if *lty == MirType::Quat && *rty == MirType::Quat && op == BinOp::Mul {
            return Ok(self.emit_quat_mul(lv, rv));
        }
        if *lty == MirType::Quat && *rty == MirType::Vec3 && op == BinOp::Mul {
            return Ok(self.emit_quat_mul_vec3(lv, rv));
        }
        if *lty == MirType::Mat4 && *rty == MirType::Vec4 && op == BinOp::Mul {
            return Ok(self.emit_mat4_mul_vec4(lv, rv));
        }
        if *lty == MirType::Mat4 && *rty == MirType::Mat4 && op == BinOp::Mul {
            return Ok(self.emit_mat4_mul_mat4(lv, rv));
        }

        // Vector / Quat lane-wise arithmetic & equality
        if vec_lanes(lty).is_some() || vec_lanes(rty).is_some() {
            return self.eval_vec_binary(op, lty, lv, rty, rv, out_ty);
        }

        // InlineStr equality
        if let MirType::InlineStr(cap) = lty
            && matches!(op, BinOp::Eq | BinOp::Ne)
        {
            let rcap = match rty {
                MirType::InlineStr(c) => *c,
                _ => *cap,
            };
            let eq = self.emit_inline_str_eq(lv, *cap, rv, rcap);
            return if op == BinOp::Eq {
                Ok(eq)
            } else {
                let one = self.builder.ins().iconst(ir::types::I8, 1);
                Ok(self.builder.ins().bxor(eq, one))
            };
        }

        // PodTag Option equality
        if let MirType::Option(inner) = lty
            && let OptionLayout::PodTag {
                size, value_offset, ..
            } = MirType::option_niche_layout(inner)
            && matches!(op, BinOp::Eq | BinOp::Ne)
        {
            let eq = self.emit_pod_bytes_eq(lv, rv, size, Some(value_offset));
            return if op == BinOp::Eq {
                Ok(eq)
            } else {
                let one = self.builder.ins().iconst(ir::types::I8, 1);
                Ok(self.builder.ins().bxor(eq, one))
            };
        }

        // Struct / Array equality
        if matches!(lty, MirType::Struct { .. } | MirType::Array(_, _))
            && matches!(op, BinOp::Eq | BinOp::Ne)
        {
            let eq = self.emit_pod_bytes_eq(lv, rv, lty.size(), None);
            return if op == BinOp::Eq {
                Ok(eq)
            } else {
                let one = self.builder.ins().iconst(ir::types::I8, 1);
                Ok(self.builder.ins().bxor(eq, one))
            };
        }

        // Scalar float
        if lty.is_float() {
            return Ok(match op {
                BinOp::Add => self.builder.ins().fadd(lv, rv),
                BinOp::Sub => self.builder.ins().fsub(lv, rv),
                BinOp::Mul => self.builder.ins().fmul(lv, rv),
                BinOp::Div => self.builder.ins().fdiv(lv, rv),
                BinOp::Rem => self.emit_float_rem(lv, rv, lty),
                BinOp::Eq => self.builder.ins().fcmp(FloatCC::Equal, lv, rv),
                BinOp::Ne => self.builder.ins().fcmp(FloatCC::NotEqual, lv, rv),
                BinOp::Lt => self.builder.ins().fcmp(FloatCC::LessThan, lv, rv),
                BinOp::Le => self.builder.ins().fcmp(FloatCC::LessThanOrEqual, lv, rv),
                BinOp::Gt => self.builder.ins().fcmp(FloatCC::GreaterThan, lv, rv),
                BinOp::Ge => self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, lv, rv),
                _ => return Err(KratuError::Codegen(format!("invalid float binop {op:?}"))),
            });
        }

        // Scalar integer / bool / Entity / Enum / niche Option
        let signed = lty.is_signed_int();
        Ok(match op {
            BinOp::Add => self.builder.ins().iadd(lv, rv),
            BinOp::Sub => self.builder.ins().isub(lv, rv),
            BinOp::Mul => self.builder.ins().imul(lv, rv),
            BinOp::Div => self.emit_int_div_rem(lv, rv, lty, false)?,
            BinOp::Rem => self.emit_int_div_rem(lv, rv, lty, true)?,
            BinOp::BitAnd => self.builder.ins().band(lv, rv),
            BinOp::BitOr => self.builder.ins().bor(lv, rv),
            BinOp::BitXor => self.builder.ins().bxor(lv, rv),
            BinOp::Shl => {
                let mask = self.shift_mask(lty);
                let sh = self.builder.ins().band(rv, mask);
                self.builder.ins().ishl(lv, sh)
            }
            BinOp::Shr => {
                let mask = self.shift_mask(lty);
                let sh = self.builder.ins().band(rv, mask);
                if signed {
                    self.builder.ins().sshr(lv, sh)
                } else {
                    self.builder.ins().ushr(lv, sh)
                }
            }
            BinOp::Eq => self.builder.ins().icmp(IntCC::Equal, lv, rv),
            BinOp::Ne => self.builder.ins().icmp(IntCC::NotEqual, lv, rv),
            BinOp::Lt => self.builder.ins().icmp(
                if signed {
                    IntCC::SignedLessThan
                } else {
                    IntCC::UnsignedLessThan
                },
                lv,
                rv,
            ),
            BinOp::Le => self.builder.ins().icmp(
                if signed {
                    IntCC::SignedLessThanOrEqual
                } else {
                    IntCC::UnsignedLessThanOrEqual
                },
                lv,
                rv,
            ),
            BinOp::Gt => self.builder.ins().icmp(
                if signed {
                    IntCC::SignedGreaterThan
                } else {
                    IntCC::UnsignedGreaterThan
                },
                lv,
                rv,
            ),
            BinOp::Ge => self.builder.ins().icmp(
                if signed {
                    IntCC::SignedGreaterThanOrEqual
                } else {
                    IntCC::UnsignedGreaterThanOrEqual
                },
                lv,
                rv,
            ),
            BinOp::And | BinOp::Or => {
                return Err(KratuError::Codegen("unreachable logical op".into()));
            }
        })
    }

    fn shift_mask(&mut self, ty: &MirType) -> Value {
        let cty = clif_scalar_type(ty).unwrap_or(ir::types::I32);
        let bits = cty.bits() as i64;
        self.builder.ins().iconst(cty, bits - 1)
    }

    fn emit_float_rem(&mut self, a: Value, b: Value, ty: &MirType) -> Value {
        let zero = if *ty == MirType::F64 {
            self.builder.ins().f64const(0.0)
        } else {
            self.builder.ins().f32const(0.0)
        };
        let is_z = self.builder.ins().fcmp(FloatCC::Equal, b, zero);
        let q = self.builder.ins().fdiv(a, b);
        let qi = self.builder.ins().fcvt_to_sint_sat(ir::types::I64, q);
        let cty = if *ty == MirType::F64 {
            ir::types::F64
        } else {
            ir::types::F32
        };
        let qf = self.builder.ins().fcvt_from_sint(cty, qi);
        let prod = self.builder.ins().fmul(qf, b);
        let rem = self.builder.ins().fsub(a, prod);
        self.builder.ins().select(is_z, zero, rem)
    }

    fn emit_int_div_rem(
        &mut self,
        lhs: Value,
        rhs: Value,
        ty: &MirType,
        is_rem: bool,
    ) -> Result<Value, KratuError> {
        let orig_ty = clif_scalar_type(ty)
            .ok_or_else(|| KratuError::Codegen(format!("non-integer div/rem type {ty:?}")))?;
        let signed = ty.is_signed_int();
        let work_ty = if orig_ty.bits() < 32 {
            ir::types::I32
        } else {
            orig_ty
        };
        let l = if work_ty == orig_ty {
            lhs
        } else if signed {
            self.builder.ins().sextend(work_ty, lhs)
        } else {
            self.builder.ins().uextend(work_ty, lhs)
        };
        let r = if work_ty == orig_ty {
            rhs
        } else if signed {
            self.builder.ins().sextend(work_ty, rhs)
        } else {
            self.builder.ins().uextend(work_ty, rhs)
        };

        let zero_b = self.builder.create_block();
        let nz_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, orig_ty);

        let is_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, r, 0);
        self.builder.ins().brif(is_zero, zero_b, &[], nz_b, &[]);

        self.builder.switch_to_block(zero_b);
        self.builder.seal_block(zero_b);
        let msg = if is_rem {
            "integer remainder by zero"
        } else {
            "integer division by zero"
        };
        self.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", msg);
        let zero_res = self.builder.ins().iconst(orig_ty, 0);
        self.builder.ins().jump(merge_b, &[zero_res.into()]);

        self.builder.switch_to_block(nz_b);
        self.builder.seal_block(nz_b);
        if signed {
            let min_val = match orig_ty.bits() {
                8 => i64::from(i8::MIN),
                16 => i64::from(i16::MIN),
                32 => i64::from(i32::MIN),
                _ => i64::MIN,
            };
            let is_min = self.builder.ins().icmp_imm_s(IntCC::Equal, l, min_val);
            let is_neg1 = self.builder.ins().icmp_imm_s(IntCC::Equal, r, -1);
            let is_ovf = self.builder.ins().band(is_min, is_neg1);
            let ovf_b = self.builder.create_block();
            let safe_b = self.builder.create_block();
            self.builder.ins().brif(is_ovf, ovf_b, &[], safe_b, &[]);

            self.builder.switch_to_block(ovf_b);
            self.builder.seal_block(ovf_b);
            let ovf_res = if is_rem {
                self.builder.ins().iconst(orig_ty, 0)
            } else {
                self.builder.ins().iconst(orig_ty, min_val)
            };
            self.builder.ins().jump(merge_b, &[ovf_res.into()]);

            self.builder.switch_to_block(safe_b);
            self.builder.seal_block(safe_b);
            let raw = if is_rem {
                self.builder.ins().srem(l, r)
            } else {
                self.builder.ins().sdiv(l, r)
            };
            let res = if work_ty == orig_ty {
                raw
            } else {
                self.builder.ins().ireduce(orig_ty, raw)
            };
            self.builder.ins().jump(merge_b, &[res.into()]);
        } else {
            let raw = if is_rem {
                self.builder.ins().urem(l, r)
            } else {
                self.builder.ins().udiv(l, r)
            };
            let res = if work_ty == orig_ty {
                raw
            } else {
                self.builder.ins().ireduce(orig_ty, raw)
            };
            self.builder.ins().jump(merge_b, &[res.into()]);
        }

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    fn eval_vec_binary(
        &mut self,
        op: BinOp,
        lty: &MirType,
        lv: Value,
        rty: &MirType,
        rv: Value,
        out_ty: &MirType,
    ) -> Result<Value, KratuError> {
        let lanes = vec_lanes(lty).or_else(|| vec_lanes(rty)).unwrap_or(4);
        let l_is_vec = vec_lanes(lty).is_some();
        let r_is_vec = vec_lanes(rty).is_some();
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            let mut acc = self.builder.ins().iconst(ir::types::I8, 1);
            for i in 0..lanes {
                let lf = self
                    .builder
                    .ins()
                    .load(ir::types::F32, MemFlagsData::new(), lv, i * 4);
                let rf = self
                    .builder
                    .ins()
                    .load(ir::types::F32, MemFlagsData::new(), rv, i * 4);
                let eq = self.builder.ins().fcmp(FloatCC::Equal, lf, rf);
                acc = self.builder.ins().band(acc, eq);
            }
            return if op == BinOp::Eq {
                Ok(acc)
            } else {
                let one = self.builder.ins().iconst(ir::types::I8, 1);
                Ok(self.builder.ins().bxor(acc, one))
            };
        }

        let (sz, al) = out_ty.layout();
        let ss = alloc_stack_slot(&mut self.builder, sz, al);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        for i in 0..lanes {
            let lf = if l_is_vec {
                self.builder
                    .ins()
                    .load(ir::types::F32, MemFlagsData::new(), lv, i * 4)
            } else {
                lv
            };
            let rf = if r_is_vec {
                self.builder
                    .ins()
                    .load(ir::types::F32, MemFlagsData::new(), rv, i * 4)
            } else {
                rv
            };
            let res = match op {
                BinOp::Add => self.builder.ins().fadd(lf, rf),
                BinOp::Sub => self.builder.ins().fsub(lf, rf),
                BinOp::Mul => self.builder.ins().fmul(lf, rf),
                BinOp::Div => self.builder.ins().fdiv(lf, rf),
                _ => return Err(KratuError::Codegen(format!("invalid vec binop {op:?}"))),
            };
            self.builder
                .ins()
                .store(MemFlagsData::new(), res, dst, i * 4);
        }
        Ok(dst)
    }

    fn emit_quat_mul(&mut self, q1: Value, q2: Value) -> Value {
        let [x1, y1, z1, w1] = self.load_4f32(q1);
        let [x2, y2, z2, w2] = self.load_4f32(q2);
        let x = {
            let a = self.builder.ins().fmul(w1, x2);
            let b = self.builder.ins().fmul(x1, w2);
            let c = self.builder.ins().fmul(y1, z2);
            let d = self.builder.ins().fmul(z1, y2);
            self.f_add_sub4(a, b, c, d, false)
        };
        let y = {
            let a = self.builder.ins().fmul(w1, y2);
            let b = self.builder.ins().fmul(x1, z2);
            let c = self.builder.ins().fmul(y1, w2);
            let d = self.builder.ins().fmul(z1, x2);
            let ab = self.builder.ins().fsub(a, b);
            let abc = self.builder.ins().fadd(ab, c);
            self.builder.ins().fadd(abc, d)
        };
        let z = {
            let a = self.builder.ins().fmul(w1, z2);
            let b = self.builder.ins().fmul(x1, y2);
            let c = self.builder.ins().fmul(y1, x2);
            let d = self.builder.ins().fmul(z1, w2);
            let ab = self.builder.ins().fadd(a, b);
            let abc = self.builder.ins().fsub(ab, c);
            self.builder.ins().fadd(abc, d)
        };
        let w = {
            let a = self.builder.ins().fmul(w1, w2);
            let b = self.builder.ins().fmul(x1, x2);
            let c = self.builder.ins().fmul(y1, y2);
            let d = self.builder.ins().fmul(z1, z2);
            let ab = self.builder.ins().fsub(a, b);
            let abc = self.builder.ins().fsub(ab, c);
            self.builder.ins().fsub(abc, d)
        };
        self.store_4f32(16, [x, y, z, w])
    }

    fn emit_quat_mul_vec3(&mut self, q: Value, v: Value) -> Value {
        let [qx, qy, qz, qw] = self.load_4f32(q);
        let vx = self
            .builder
            .ins()
            .load(ir::types::F32, MemFlagsData::new(), v, 0);
        let vy = self
            .builder
            .ins()
            .load(ir::types::F32, MemFlagsData::new(), v, 4);
        let vz = self
            .builder
            .ins()
            .load(ir::types::F32, MemFlagsData::new(), v, 8);
        let two = self.builder.ins().f32const(2.0);
        let [cx, cy, cz] = self.cross3([qx, qy, qz], [vx, vy, vz]);
        let tx = self.builder.ins().fmul(two, cx);
        let ty = self.builder.ins().fmul(two, cy);
        let tz = self.builder.ins().fmul(two, cz);
        let [c2x, c2y, c2z] = self.cross3([qx, qy, qz], [tx, ty, tz]);
        let wtx = self.builder.ins().fmul(qw, tx);
        let wty = self.builder.ins().fmul(qw, ty);
        let wtz = self.builder.ins().fmul(qw, tz);
        let ox = {
            let s = self.builder.ins().fadd(vx, wtx);
            self.builder.ins().fadd(s, c2x)
        };
        let oy = {
            let s = self.builder.ins().fadd(vy, wty);
            self.builder.ins().fadd(s, c2y)
        };
        let oz = {
            let s = self.builder.ins().fadd(vz, wtz);
            self.builder.ins().fadd(s, c2z)
        };
        let ss = alloc_stack_slot(&mut self.builder, 12, 4);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        self.builder.ins().store(MemFlagsData::new(), ox, dst, 0);
        self.builder.ins().store(MemFlagsData::new(), oy, dst, 4);
        self.builder.ins().store(MemFlagsData::new(), oz, dst, 8);
        dst
    }

    fn emit_mat4_mul_vec4(&mut self, m: Value, v: Value) -> Value {
        let [vx, vy, vz, vw] = self.load_4f32(v);
        let vs = [vx, vy, vz, vw];
        let mut out = [vx; 4];
        for (r, slot) in out.iter_mut().enumerate() {
            let mut sum = self.builder.ins().f32const(0.0);
            for (c, &vc) in vs.iter().enumerate() {
                let mc = self.builder.ins().load(
                    ir::types::F32,
                    MemFlagsData::new(),
                    m,
                    ((c * 4 + r) * 4) as i32,
                );
                let prod = self.builder.ins().fmul(mc, vc);
                sum = self.builder.ins().fadd(sum, prod);
            }
            *slot = sum;
        }
        self.store_4f32(16, out)
    }

    fn emit_mat4_mul_mat4(&mut self, a: Value, b: Value) -> Value {
        let ss = alloc_stack_slot(&mut self.builder, 64, 16);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        for c in 0..4 {
            for r in 0..4 {
                let mut sum = self.builder.ins().f32const(0.0);
                for k in 0..4 {
                    let av = self.builder.ins().load(
                        ir::types::F32,
                        MemFlagsData::new(),
                        a,
                        (k * 4 + r) * 4,
                    );
                    let bv = self.builder.ins().load(
                        ir::types::F32,
                        MemFlagsData::new(),
                        b,
                        (c * 4 + k) * 4,
                    );
                    let prod = self.builder.ins().fmul(av, bv);
                    sum = self.builder.ins().fadd(sum, prod);
                }
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), sum, dst, (c * 4 + r) * 4);
            }
        }
        dst
    }

    fn f_add_sub4(&mut self, a: Value, b: Value, c: Value, d: Value, all_sub: bool) -> Value {
        let ab = if all_sub {
            self.builder.ins().fsub(a, b)
        } else {
            self.builder.ins().fadd(a, b)
        };
        let abc = if all_sub {
            self.builder.ins().fsub(ab, c)
        } else {
            self.builder.ins().fadd(ab, c)
        };
        self.builder.ins().fsub(abc, d)
    }

    fn load_4f32(&mut self, p: Value) -> [Value; 4] {
        [
            self.builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), p, 0),
            self.builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), p, 4),
            self.builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), p, 8),
            self.builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), p, 12),
        ]
    }

    fn store_4f32(&mut self, align: u32, vals: [Value; 4]) -> Value {
        let ss = alloc_stack_slot(&mut self.builder, 16, align);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        for (i, v) in vals.into_iter().enumerate() {
            self.builder
                .ins()
                .store(MemFlagsData::new(), v, dst, (i as i32) * 4);
        }
        dst
    }

    fn cross3(&mut self, a: [Value; 3], b: [Value; 3]) -> [Value; 3] {
        let x0 = self.builder.ins().fmul(a[1], b[2]);
        let x1 = self.builder.ins().fmul(a[2], b[1]);
        let y0 = self.builder.ins().fmul(a[2], b[0]);
        let y1 = self.builder.ins().fmul(a[0], b[2]);
        let z0 = self.builder.ins().fmul(a[0], b[1]);
        let z1 = self.builder.ins().fmul(a[1], b[0]);
        [
            self.builder.ins().fsub(x0, x1),
            self.builder.ins().fsub(y0, y1),
            self.builder.ins().fsub(z0, z1),
        ]
    }

    fn eval_cast(
        &mut self,
        expr: &MirExpr,
        from: &MirType,
        to: &MirType,
    ) -> Result<Value, KratuError> {
        let v = self.eval_expr(expr)?;
        if from == to {
            return Ok(v);
        }
        let dst_cty = clif_scalar_type(to)
            .ok_or_else(|| KratuError::Codegen(format!("unsupported cast target {to:?}")))?;
        let src_cty = clif_scalar_type(from)
            .ok_or_else(|| KratuError::Codegen(format!("unsupported cast source {from:?}")))?;

        if from.is_float() && to.is_int() {
            let signed = to.is_signed_int();
            if dst_cty == ir::types::I32 || dst_cty == ir::types::I64 {
                return Ok(if signed {
                    self.builder.ins().fcvt_to_sint_sat(dst_cty, v)
                } else {
                    self.builder.ins().fcvt_to_uint_sat(dst_cty, v)
                });
            }
            let sat = if signed {
                self.builder.ins().fcvt_to_sint_sat(ir::types::I32, v)
            } else {
                self.builder.ins().fcvt_to_uint_sat(ir::types::I32, v)
            };
            let clamped = if signed {
                let (lo, hi) = if dst_cty == ir::types::I8 {
                    (i64::from(i8::MIN), i64::from(i8::MAX))
                } else {
                    (i64::from(i16::MIN), i64::from(i16::MAX))
                };
                let lo_c = self.builder.ins().iconst(ir::types::I32, lo);
                let hi_c = self.builder.ins().iconst(ir::types::I32, hi);
                let m = self.builder.ins().smax(sat, lo_c);
                self.builder.ins().smin(m, hi_c)
            } else {
                let hi = if dst_cty == ir::types::I8 {
                    i64::from(u8::MAX)
                } else {
                    i64::from(u16::MAX)
                };
                let hi_c = self.builder.ins().iconst(ir::types::I32, hi);
                self.builder.ins().umin(sat, hi_c)
            };
            return Ok(self.builder.ins().ireduce(dst_cty, clamped));
        }
        if from.is_int() && to.is_float() {
            return Ok(if from.is_signed_int() {
                self.builder.ins().fcvt_from_sint(dst_cty, v)
            } else {
                self.builder.ins().fcvt_from_uint(dst_cty, v)
            });
        }
        if *from == MirType::F32 && *to == MirType::F64 {
            return Ok(self.builder.ins().fpromote(ir::types::F64, v));
        }
        if *from == MirType::F64 && *to == MirType::F32 {
            return Ok(self.builder.ins().fdemote(ir::types::F32, v));
        }
        if *to == MirType::Bool {
            return Ok(self.builder.ins().icmp_imm_u(IntCC::NotEqual, v, 0));
        }
        if src_cty == dst_cty {
            return Ok(v);
        }
        if src_cty.bits() < dst_cty.bits() {
            return Ok(if from.is_signed_int() {
                self.builder.ins().sextend(dst_cty, v)
            } else {
                self.builder.ins().uextend(dst_cty, v)
            });
        }
        Ok(self.builder.ins().ireduce(dst_cty, v))
    }

    fn eval_intrinsic(
        &mut self,
        kind: IntrinsicKind,
        args: &[MirExpr],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let arg_vals: Vec<Value> = args
            .iter()
            .map(|a| self.eval_expr(a))
            .collect::<Result<_, _>>()?;
        match kind {
            IntrinsicKind::Sin | IntrinsicKind::Cos => {
                let sym = if kind == IntrinsicKind::Sin {
                    HOST_SINF_SYM
                } else {
                    HOST_COSF_SYM
                };
                let func_id = self.require_leaf_func(sym, &[MirType::F32], &MirType::F32)?;
                let fref = self.module.declare_func_in_func(func_id, self.builder.func);
                let call = self.builder.ins().call(fref, &[arg_vals[0]]);
                Ok(self.builder.inst_results(call)[0])
            }
            IntrinsicKind::Sqrt => Ok(self.builder.ins().sqrt(arg_vals[0])),
            IntrinsicKind::Abs => {
                if ty.is_float() {
                    Ok(self.builder.ins().fabs(arg_vals[0]))
                } else if let Some(lanes) = vec_lanes(ty) {
                    self.map_vec_lanes1(ty, lanes, arg_vals[0], |b, x| b.ins().fabs(x))
                } else if ty.is_signed_int() {
                    let zero = self
                        .builder
                        .ins()
                        .iconst(clif_scalar_type(ty).unwrap_or(ir::types::I32), 0);
                    let neg = self.builder.ins().ineg(arg_vals[0]);
                    let lt = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, arg_vals[0], zero);
                    Ok(self.builder.ins().select(lt, neg, arg_vals[0]))
                } else {
                    Ok(arg_vals[0])
                }
            }
            IntrinsicKind::Min | IntrinsicKind::Max => {
                let is_min = kind == IntrinsicKind::Min;
                if ty.is_float() {
                    Ok(if is_min {
                        self.builder.ins().fmin(arg_vals[0], arg_vals[1])
                    } else {
                        self.builder.ins().fmax(arg_vals[0], arg_vals[1])
                    })
                } else if let Some(lanes) = vec_lanes(ty) {
                    self.map_vec_lanes2(ty, lanes, arg_vals[0], arg_vals[1], |b, x, y| {
                        if is_min {
                            b.ins().fmin(x, y)
                        } else {
                            b.ins().fmax(x, y)
                        }
                    })
                } else if ty.is_signed_int() {
                    Ok(if is_min {
                        self.builder.ins().smin(arg_vals[0], arg_vals[1])
                    } else {
                        self.builder.ins().smax(arg_vals[0], arg_vals[1])
                    })
                } else {
                    Ok(if is_min {
                        self.builder.ins().umin(arg_vals[0], arg_vals[1])
                    } else {
                        self.builder.ins().umax(arg_vals[0], arg_vals[1])
                    })
                }
            }
            IntrinsicKind::Clamp => {
                let (x, lo, hi) = (arg_vals[0], arg_vals[1], arg_vals[2]);
                if ty.is_float() {
                    let m = self.builder.ins().fmax(x, lo);
                    Ok(self.builder.ins().fmin(m, hi))
                } else if let Some(lanes) = vec_lanes(ty) {
                    let (sz, al) = ty.layout();
                    let ss = alloc_stack_slot(&mut self.builder, sz, al);
                    let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                    for i in 0..lanes {
                        let xv =
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), x, i * 4);
                        let lv =
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), lo, i * 4);
                        let hv =
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), hi, i * 4);
                        let m = self.builder.ins().fmax(xv, lv);
                        let c = self.builder.ins().fmin(m, hv);
                        self.builder.ins().store(MemFlagsData::new(), c, dst, i * 4);
                    }
                    Ok(dst)
                } else if ty.is_signed_int() {
                    let m = self.builder.ins().smax(x, lo);
                    Ok(self.builder.ins().smin(m, hi))
                } else {
                    let m = self.builder.ins().umax(x, lo);
                    Ok(self.builder.ins().umin(m, hi))
                }
            }
            IntrinsicKind::Mix => {
                let (a, b, t) = (arg_vals[0], arg_vals[1], arg_vals[2]);
                if ty.is_float() {
                    let diff = self.builder.ins().fsub(b, a);
                    let scaled = self.builder.ins().fmul(diff, t);
                    Ok(self.builder.ins().fadd(a, scaled))
                } else if let Some(lanes) = vec_lanes(ty) {
                    let t_is_vec = vec_lanes(&args[2].ty()).is_some();
                    let (sz, al) = ty.layout();
                    let ss = alloc_stack_slot(&mut self.builder, sz, al);
                    let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                    for i in 0..lanes {
                        let av =
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), a, i * 4);
                        let bv =
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), b, i * 4);
                        let tv = if t_is_vec {
                            self.builder
                                .ins()
                                .load(ir::types::F32, MemFlagsData::new(), t, i * 4)
                        } else {
                            t
                        };
                        let d = self.builder.ins().fsub(bv, av);
                        let s = self.builder.ins().fmul(d, tv);
                        let res = self.builder.ins().fadd(av, s);
                        self.builder
                            .ins()
                            .store(MemFlagsData::new(), res, dst, i * 4);
                    }
                    Ok(dst)
                } else {
                    Err(KratuError::Codegen(format!("invalid Mix type {ty:?}")))
                }
            }
            IntrinsicKind::Dot => {
                let lanes = vec_lanes(&args[0].ty()).unwrap_or(3);
                Ok(self.emit_dot(arg_vals[0], arg_vals[1], lanes))
            }
            IntrinsicKind::Cross => {
                let a = [
                    self.builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), arg_vals[0], 0),
                    self.builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), arg_vals[0], 4),
                    self.builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), arg_vals[0], 8),
                ];
                let b = [
                    self.builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), arg_vals[1], 0),
                    self.builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), arg_vals[1], 4),
                    self.builder
                        .ins()
                        .load(ir::types::F32, MemFlagsData::new(), arg_vals[1], 8),
                ];
                let c = self.cross3(a, b);
                let ss = alloc_stack_slot(&mut self.builder, 12, 4);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                for (i, cv) in c.into_iter().enumerate() {
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), cv, dst, (i as i32) * 4);
                }
                Ok(dst)
            }
            IntrinsicKind::Length => {
                let lanes = vec_lanes(&args[0].ty()).unwrap_or(3);
                let d = self.emit_dot(arg_vals[0], arg_vals[0], lanes);
                Ok(self.builder.ins().sqrt(d))
            }
            IntrinsicKind::Normalize => {
                let lanes = vec_lanes(ty).unwrap_or(3);
                let d = self.emit_dot(arg_vals[0], arg_vals[0], lanes);
                let len = self.builder.ins().sqrt(d);
                let eps = self.builder.ins().f32const(1e-12);
                let zero = self.builder.ins().f32const(0.0);
                let ok = self.builder.ins().fcmp(FloatCC::GreaterThan, len, eps);
                let (sz, al) = ty.layout();
                let ss = alloc_stack_slot(&mut self.builder, sz, al);
                let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                for i in 0..lanes {
                    let c = self.builder.ins().load(
                        ir::types::F32,
                        MemFlagsData::new(),
                        arg_vals[0],
                        i * 4,
                    );
                    let div = self.builder.ins().fdiv(c, len);
                    let safe = self.builder.ins().select(ok, div, zero);
                    self.builder
                        .ins()
                        .store(MemFlagsData::new(), safe, dst, i * 4);
                }
                Ok(dst)
            }
        }
    }

    fn emit_dot(&mut self, a: Value, b: Value, lanes: i32) -> Value {
        let mut sum = self.builder.ins().f32const(0.0);
        for i in 0..lanes {
            let av = self
                .builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), a, i * 4);
            let bv = self
                .builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), b, i * 4);
            let prod = self.builder.ins().fmul(av, bv);
            sum = self.builder.ins().fadd(sum, prod);
        }
        sum
    }

    fn map_vec_lanes1<F>(
        &mut self,
        ty: &MirType,
        lanes: i32,
        v: Value,
        mut f: F,
    ) -> Result<Value, KratuError>
    where
        F: FnMut(&mut FunctionBuilder<'_>, Value) -> Value,
    {
        let (sz, al) = ty.layout();
        let ss = alloc_stack_slot(&mut self.builder, sz, al);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        for i in 0..lanes {
            let x = self
                .builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), v, i * 4);
            let r = f(&mut self.builder, x);
            self.builder.ins().store(MemFlagsData::new(), r, dst, i * 4);
        }
        Ok(dst)
    }

    fn map_vec_lanes2<F>(
        &mut self,
        ty: &MirType,
        lanes: i32,
        a: Value,
        b: Value,
        mut f: F,
    ) -> Result<Value, KratuError>
    where
        F: FnMut(&mut FunctionBuilder<'_>, Value, Value) -> Value,
    {
        let (sz, al) = ty.layout();
        let ss = alloc_stack_slot(&mut self.builder, sz, al);
        let dst = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
        for i in 0..lanes {
            let av = self
                .builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), a, i * 4);
            let bv = self
                .builder
                .ins()
                .load(ir::types::F32, MemFlagsData::new(), b, i * 4);
            let r = f(&mut self.builder, av, bv);
            self.builder.ins().store(MemFlagsData::new(), r, dst, i * 4);
        }
        Ok(dst)
    }

    fn eval_extern_call(
        &mut self,
        symbol: &str,
        params: &[MirType],
        ret: &MirType,
        args: &[MirExpr],
    ) -> Result<Value, KratuError> {
        let conv = LeafCallConv::plan(params, ret)?;
        let func_id = self.require_leaf_func(symbol, params, ret)?;
        let mut call_args = Vec::with_capacity(conv.abi_params.len());
        for (p_ty, arg_expr) in params.iter().zip(args.iter()) {
            let v = self.eval_expr_for_type(arg_expr, p_ty)?;
            match p_ty {
                MirType::Unit => {}
                MirType::Vec2 => {
                    for i in 0..2 {
                        call_args.push(self.builder.ins().load(
                            ir::types::F32,
                            MemFlagsData::new(),
                            v,
                            i * 4,
                        ));
                    }
                }
                MirType::Vec3 => {
                    for i in 0..3 {
                        call_args.push(self.builder.ins().load(
                            ir::types::F32,
                            MemFlagsData::new(),
                            v,
                            i * 4,
                        ));
                    }
                }
                MirType::Vec4 | MirType::Quat => {
                    for i in 0..4 {
                        call_args.push(self.builder.ins().load(
                            ir::types::F32,
                            MemFlagsData::new(),
                            v,
                            i * 4,
                        ));
                    }
                }
                _ => call_args.push(v),
            }
        }
        let out_ptr = match conv.ret {
            LeafRetKind::OutPtr { size, align } => {
                let ss = alloc_stack_slot(&mut self.builder, size, align);
                let p = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
                call_args.push(p);
                Some(p)
            }
            _ => None,
        };
        let fref = self.module.declare_func_in_func(func_id, self.builder.func);
        let call = self.builder.ins().call(fref, &call_args);
        if let Some(p) = out_ptr {
            Ok(p)
        } else if let Some(&res) = self.builder.inst_results(call).first() {
            Ok(res)
        } else {
            Ok(self.builder.ins().iconst(ir::types::I8, 0))
        }
    }

    fn eval_helper_call(
        &mut self,
        name: &str,
        args: &[MirExpr],
        ret: &MirType,
    ) -> Result<Value, KratuError> {
        let &func_id = self
            .helper_funcs
            .get(name)
            .ok_or_else(|| KratuError::Codegen(format!("unknown helper fn `{name}`")))?;
        let param_tys: Vec<MirType> = self
            .mir
            .helper_fns
            .iter()
            .find(|h| h.name == name)
            .map(|h| h.params.iter().map(|(_, ty)| ty.clone()).collect())
            .unwrap_or_default();
        let mut call_args = Vec::with_capacity(args.len() + 2);
        call_args.push(
            self.sys_ctx
                .unwrap_or_else(|| self.builder.ins().iconst(self.ptr_ty, 0)),
        );
        for (i, a) in args.iter().enumerate() {
            let val = if let Some(pty) = param_tys.get(i) {
                self.eval_expr_for_type(a, pty)?
            } else {
                self.eval_expr(a)?
            };
            call_args.push(val);
        }
        let out_ptr = if *ret != MirType::Unit && clif_scalar_type(ret).is_none() {
            let (sz, al) = ret.layout();
            let ss = alloc_stack_slot(&mut self.builder, sz, al);
            let p = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            call_args.push(p);
            Some(p)
        } else {
            None
        };
        let fref = self.module.declare_func_in_func(func_id, self.builder.func);
        let call = self.builder.ins().call(fref, &call_args);
        if let Some(p) = out_ptr {
            Ok(p)
        } else if let Some(&res) = self.builder.inst_results(call).first() {
            Ok(res)
        } else {
            Ok(self.builder.ins().iconst(ir::types::I8, 0))
        }
    }

    fn eval_input_method(
        &mut self,
        res_idx: u32,
        kind: InputMethodKind,
        code: u32,
    ) -> Result<Value, KratuError> {
        let ptr = self.call_res_ptr(res_idx, false)?;
        let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
        let ok_b = self.builder.create_block();
        let null_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, ir::types::I8);
        self.builder.ins().brif(is_null, null_b, &[], ok_b, &[]);

        self.builder.switch_to_block(null_b);
        self.builder.seal_block(null_b);
        let f = self.builder.ins().iconst(ir::types::I8, 0);
        self.builder.ins().jump(merge_b, &[f.into()]);

        self.builder.switch_to_block(ok_b);
        self.builder.seal_block(ok_b);
        let bit_val = match kind {
            InputMethodKind::IsPressed | InputMethodKind::JustPressed => {
                let base_off = if kind == InputMethodKind::IsPressed {
                    0
                } else {
                    32
                };
                let word_idx = (code / 64).min(3) as i32;
                let bit = (code % 64) as i64;
                let word = self.builder.ins().load(
                    ir::types::I64,
                    MemFlagsData::new(),
                    ptr,
                    base_off + word_idx * 8,
                );
                let shifted = self.builder.ins().ushr_imm_u(word, bit);
                let masked = self.builder.ins().band_imm_s(shifted, 1);
                self.builder.ins().icmp_imm_u(IntCC::NotEqual, masked, 0)
            }
            InputMethodKind::MousePressed => {
                let bits = self
                    .builder
                    .ins()
                    .load(ir::types::I32, MemFlagsData::new(), ptr, 64);
                let shifted = self.builder.ins().ushr_imm_u(bits, i64::from(code & 31));
                let masked = self.builder.ins().band_imm_s(shifted, 1);
                self.builder.ins().icmp_imm_u(IntCC::NotEqual, masked, 0)
            }
        };
        self.builder.ins().jump(merge_b, &[bit_val.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    pub(crate) fn emit_bounds_guard(
        &mut self,
        idx_val: Value,
        idx_ty: &MirType,
        len: u32,
    ) -> Result<Value, KratuError> {
        if len == 0 {
            self.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "array index out of bounds");
            return Ok(self.builder.ins().iconst(self.ptr_ty, 0));
        }
        let cty = clif_scalar_type(idx_ty).unwrap_or(ir::types::I64);
        let signed = idx_ty.is_signed_int();
        let idx64 = if cty == ir::types::I64 {
            idx_val
        } else if signed {
            self.builder.ins().sextend(ir::types::I64, idx_val)
        } else {
            self.builder.ins().uextend(ir::types::I64, idx_val)
        };
        let oob =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, idx64, i64::from(len));

        let oob_b = self.builder.create_block();
        let ok_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, ir::types::I64);
        self.builder.ins().brif(oob, oob_b, &[], ok_b, &[]);

        self.builder.switch_to_block(oob_b);
        self.builder.seal_block(oob_b);
        self.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "array index out of bounds");
        let clamped = if signed {
            let is_neg = self
                .builder
                .ins()
                .icmp_imm_s(IntCC::SignedLessThan, idx64, 0);
            let z = self.builder.ins().iconst(ir::types::I64, 0);
            let max_i = self
                .builder
                .ins()
                .iconst(ir::types::I64, i64::from(len - 1));
            self.builder.ins().select(is_neg, z, max_i)
        } else {
            self.builder
                .ins()
                .iconst(ir::types::I64, i64::from(len - 1))
        };
        self.builder.ins().jump(merge_b, &[clamped.into()]);

        self.builder.switch_to_block(ok_b);
        self.builder.seal_block(ok_b);
        self.builder.ins().jump(merge_b, &[idx64.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        Ok(self.builder.block_params(merge_b)[0])
    }

    pub(crate) fn eval_lvalue_addr(
        &mut self,
        lv: &MirLValue,
    ) -> Result<(Value, Option<QueryColRef>), KratuError> {
        match lv {
            MirLValue::Local { name, ty } => {
                let b = self
                    .locals
                    .get(name)
                    .cloned()
                    .ok_or_else(|| KratuError::Codegen(format!("unbound lvalue `{name}`")))?;
                Ok((b.ensure_addr(self, ty), None))
            }
            MirLValue::QueryCol {
                query_idx,
                term_idx,
                col_idx,
                ..
            } => {
                let ptr = self.resolve_query_col_mut_ptr(*query_idx, *term_idx, *col_idx)?;
                Ok((ptr, Some((*query_idx, *term_idx, *col_idx))))
            }
            MirLValue::Res { res_idx, .. } => {
                let ptr = self.call_res_ptr(*res_idx, true)?;
                Ok((ptr, None))
            }
            MirLValue::Field { base, offset, .. } => {
                let (bp, qinfo) = self.eval_lvalue_addr(base)?;
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, bp, 0);
                let shifted = if *offset == 0 {
                    bp
                } else {
                    self.builder.ins().iadd_imm_s(bp, i64::from(*offset))
                };
                let z = self.builder.ins().iconst(self.ptr_ty, 0);
                let safe = self.builder.ins().select(is_null, z, shifted);
                Ok((safe, qinfo))
            }
            MirLValue::Index {
                base,
                index,
                elem_size,
                len,
                ..
            } => {
                let (bp, qinfo) = self.eval_lvalue_addr(base)?;
                let idx_val = self.eval_expr(index)?;
                let idx_ty = index.ty();
                let clamped = self.emit_bounds_guard(idx_val, &idx_ty, *len)?;
                if *len == 0 {
                    return Ok((self.builder.ins().iconst(self.ptr_ty, 0), qinfo));
                }
                let off = self
                    .builder
                    .ins()
                    .imul_imm_s(clamped, i64::from(*elem_size));
                let p = self.builder.ins().iadd(bp, off);
                let is_null = self.builder.ins().icmp_imm_s(IntCC::Equal, bp, 0);
                let z = self.builder.ins().iconst(self.ptr_ty, 0);
                let safe = self.builder.ins().select(is_null, z, p);
                Ok((safe, qinfo))
            }
        }
    }

    pub(crate) fn emit_inline_str_eq(
        &mut self,
        a_ptr: Value,
        a_cap: u32,
        b_ptr: Value,
        b_cap: u32,
    ) -> Value {
        let a_raw = self
            .builder
            .ins()
            .load(ir::types::I32, MemFlagsData::new(), a_ptr, 0);
        let a_max = self.builder.ins().iconst(ir::types::I32, i64::from(a_cap));
        let a_len = self.builder.ins().umin(a_raw, a_max);

        let b_raw = self
            .builder
            .ins()
            .load(ir::types::I32, MemFlagsData::new(), b_ptr, 0);
        let b_max = self.builder.ins().iconst(ir::types::I32, i64::from(b_cap));
        let b_len = self.builder.ins().umin(b_raw, b_max);

        let len_eq = self.builder.ins().icmp(IntCC::Equal, a_len, b_len);
        let loop_b = self.builder.create_block();
        let neq_b = self.builder.create_block();
        let eq_b = self.builder.create_block();
        let merge_b = self.builder.create_block();
        self.builder.append_block_param(merge_b, ir::types::I8);
        self.builder.ins().brif(len_eq, loop_b, &[], neq_b, &[]);

        self.builder.switch_to_block(neq_b);
        let zero = self.builder.ins().iconst(ir::types::I8, 0);
        self.builder.ins().jump(merge_b, &[zero.into()]);

        self.builder.switch_to_block(loop_b);
        let len64 = self.builder.ins().uextend(self.ptr_ty, a_len);
        let idx_v = self.builder.declare_var(self.ptr_ty);
        let z64 = self.builder.ins().iconst(self.ptr_ty, 0);
        self.builder.def_var(idx_v, z64);
        let hdr = self.builder.create_block();
        let cmp_b = self.builder.create_block();
        let step_b = self.builder.create_block();
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(loop_b);

        self.builder.switch_to_block(hdr);
        let cur = self.builder.use_var(idx_v);
        let cond = self.builder.ins().icmp(IntCC::UnsignedLessThan, cur, len64);
        self.builder.ins().brif(cond, cmp_b, &[], eq_b, &[]);

        self.builder.switch_to_block(cmp_b);
        self.builder.seal_block(cmp_b);
        let ap = self.builder.ins().iadd(a_ptr, cur);
        let bp = self.builder.ins().iadd(b_ptr, cur);
        let ab = self
            .builder
            .ins()
            .load(ir::types::I8, MemFlagsData::new(), ap, 4);
        let bb = self
            .builder
            .ins()
            .load(ir::types::I8, MemFlagsData::new(), bp, 4);
        let beq = self.builder.ins().icmp(IntCC::Equal, ab, bb);
        self.builder.ins().brif(beq, step_b, &[], neq_b, &[]);

        self.builder.switch_to_block(step_b);
        self.builder.seal_block(step_b);
        let next = self.builder.ins().iadd_imm_s(cur, 1);
        self.builder.def_var(idx_v, next);
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(hdr);
        self.builder.seal_block(neq_b);

        self.builder.switch_to_block(eq_b);
        self.builder.seal_block(eq_b);
        let one = self.builder.ins().iconst(ir::types::I8, 1);
        self.builder.ins().jump(merge_b, &[one.into()]);

        self.builder.switch_to_block(merge_b);
        self.builder.seal_block(merge_b);
        self.builder.block_params(merge_b)[0]
    }

    fn emit_pod_bytes_eq(
        &mut self,
        a: Value,
        b: Value,
        size: u32,
        pod_opt_val_off: Option<u32>,
    ) -> Value {
        if size == 0 {
            return self.builder.ins().iconst(ir::types::I8, 1);
        }
        let start = pod_opt_val_off.unwrap_or(0);
        let mut acc = if pod_opt_val_off.is_some() {
            let fa = self
                .builder
                .ins()
                .load(ir::types::I8, MemFlagsData::new(), a, 0);
            let fb = self
                .builder
                .ins()
                .load(ir::types::I8, MemFlagsData::new(), b, 0);
            let a_s = self.builder.ins().icmp_imm_u(IntCC::NotEqual, fa, 0);
            let b_s = self.builder.ins().icmp_imm_u(IntCC::NotEqual, fb, 0);
            self.builder.ins().icmp(IntCC::Equal, a_s, b_s)
        } else {
            self.builder.ins().iconst(ir::types::I8, 1)
        };
        for i in start..size {
            let av = self
                .builder
                .ins()
                .load(ir::types::I8, MemFlagsData::new(), a, i as i32);
            let bv = self
                .builder
                .ins()
                .load(ir::types::I8, MemFlagsData::new(), b, i as i32);
            let eq = self.builder.ins().icmp(IntCC::Equal, av, bv);
            acc = self.builder.ins().band(acc, eq);
        }
        if pod_opt_val_off.is_some() {
            let fa = self
                .builder
                .ins()
                .load(ir::types::I8, MemFlagsData::new(), a, 0);
            let fb = self
                .builder
                .ins()
                .load(ir::types::I8, MemFlagsData::new(), b, 0);
            let a_z = self.builder.ins().icmp_imm_u(IntCC::Equal, fa, 0);
            let b_z = self.builder.ins().icmp_imm_u(IntCC::Equal, fb, 0);
            let both_none = self.builder.ins().band(a_z, b_z);
            acc = self.builder.ins().bor(both_none, acc);
        }
        acc
    }

    pub(crate) fn require_leaf_func(
        &mut self,
        symbol: &str,
        params: &[MirType],
        ret: &MirType,
    ) -> Result<FuncId, KratuError> {
        if let Some(&fid) = self.leaf_funcs.get(symbol) {
            return Ok(fid);
        }
        let Some(&ptr) = self.host_syms.get(symbol) else {
            return Err(KratuError::MissingHostSymbol(symbol.to_owned()));
        };
        if ptr.is_null() {
            return Err(KratuError::MissingHostSymbol(symbol.to_owned()));
        }
        let conv = LeafCallConv::plan(params, ret)?;
        let mut sig = self.module.make_signature();
        sig.call_conv = self.call_conv;
        for p in &conv.abi_params {
            sig.params.push(ir::AbiParam::new(match p {
                LeafAbiScalar::I8 => ir::types::I8,
                LeafAbiScalar::I16 => ir::types::I16,
                LeafAbiScalar::I32 => ir::types::I32,
                LeafAbiScalar::I64 => ir::types::I64,
                LeafAbiScalar::F32 => ir::types::F32,
                LeafAbiScalar::F64 => ir::types::F64,
                LeafAbiScalar::Ptr => self.ptr_ty,
            }));
        }
        if let LeafRetKind::Scalar(s) = conv.ret {
            sig.returns.push(ir::AbiParam::new(match s {
                LeafAbiScalar::I8 => ir::types::I8,
                LeafAbiScalar::I16 => ir::types::I16,
                LeafAbiScalar::I32 => ir::types::I32,
                LeafAbiScalar::I64 => ir::types::I64,
                LeafAbiScalar::F32 => ir::types::F32,
                LeafAbiScalar::F64 => ir::types::F64,
                LeafAbiScalar::Ptr => self.ptr_ty,
            }));
        }
        let fid = self
            .module
            .declare_function(symbol, Linkage::Import, &sig)?;
        self.leaf_funcs.insert(symbol.to_owned(), fid);
        Ok(fid)
    }
}

pub(crate) fn vec_lanes(ty: &MirType) -> Option<i32> {
    match ty {
        MirType::Vec2 => Some(2),
        MirType::Vec3 => Some(3),
        MirType::Vec4 | MirType::Quat => Some(4),
        _ => None,
    }
}

pub(crate) fn field_type_at_offset(ty: &MirType, offset: u32) -> Option<MirType> {
    match ty {
        MirType::Struct { fields, .. } => fields
            .iter()
            .find(|f| !f.is_padding && f.offset == offset)
            .map(|f| f.ty.clone()),
        _ => None,
    }
}
