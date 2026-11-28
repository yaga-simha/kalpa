//! Expression, l-value, vector/matrix/quaternion, POD memory, and zero-fault guard lowering.
//!
//! # Value Representation in Scalar Cranelift IR (Slice 2)
//!
//! | Kratu Type | Cranelift Representation | Notes |
//! |---|---|---|
//! | `bool`, `u8`, `i8`, `enum` | `I8` | `bool` is normalized `0` or `1` |
//! | `u16`, `i16` | `I16` | |
//! | `u32`, `i32` | `I32` | |
//! | `u64`, `i64`, `usize`, `Entity` | `I64` | `Entity` stores raw Bevy `EntityBits` |
//! | `f32`, `f64` | `F32`, `F64` | IEEE 754 scalar |
//! | `Option<Entity>` | `I64` | Niche sentinel `0 = None` (`EntityBits::INVALID`) |
//! | `Option<bool>` | `I8` | Niche sentinel `2 = None` (`0 = Some(false)`, `1 = Some(true)`) |
//! | `Option<Enum>` | `I8` | Niche sentinel `255 = None` |
//! | `Option<T>` (other POD) | `ptr_ty` (`PodTag`) | `[tag: u8 (0/1), pad..., value: T]` on stack |
//! | `vec2`/`vec3`/`vec4`/`quat`/`mat4` | `ptr_ty` | Contiguous scalar `f32` lanes on stack or in ECS |
//! | `InlineStr<N>` | `ptr_ty` | `[len: u32, bytes: [u8; N]]` (`4 + N` bytes, align 4) |
//! | `struct`, `[T; N]` | `ptr_ty` | Exact `#[repr(C)]` POD layout matching `kalpa_abi` |
//!
//! # Zero-Fault Safety Guards Implemented Here
//!
//! - **Guarded integer `/` and `%` ([`FnEmitCtx::emit_guarded_div_rem`]):**
//!   On x86_64, `IDIV`/`DIV` raises hardware `SIGFPE` on **two** inputs: (1) `divisor == 0`,
//!   and (2) signed `T::MIN / -1` (whose quotient `+2^(N-1)` overflows signed `N`-bit two's
//!   complement). Both are guarded *before* executing any divide instruction: division or
//!   remainder by zero logs a Slot 12 error and returns `0`; signed `MIN / -1` wraps cleanly
//!   to `MIN` (quotient) or `0` (remainder).
//! - **Guarded array indexing ([`FnEmitCtx::emit_bounds_guard`]):**
//!   A single unsigned compare `idx64 >= len` catches both high indices and negative signed
//!   indices (which sign-extend to `>= 2^63`). Out-of-bounds accesses log a Slot 12 error
//!   and clamp to `0` (negative) or `len - 1` (high).
//! - **Saturating float-to-int casts ([`FnEmitCtx::eval_cast`]):**
//!   Always uses `fcvt_to_sint_sat` / `fcvt_to_uint_sat`, clamping `I32` intermediates before
//!   `ireduce` for `i8`/`u8`/`i16`/`u16`.
//! - **Zero-libcall POD memory ops ([`emit_mem_zero`], [`emit_mem_copy`]):**
//!   Emits inline 8/4/2/1-byte operations (counted loop for `> 64 B`) instead of `libc`.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{self, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Linkage, Module};
use kalpa_abi::{LOG_LEVEL_ERROR, RESOLVE_KIND_STATE};

use super::emit::{FnEmitCtx, emit_counted_loop};
use super::make_sig;
use super::types::{
    HOST_COSF_SYM, HOST_SINF_SYM, KratuError, LeafAbiScalar, LeafCallConv, LeafRetKind,
};
use crate::mir::{
    BinOp, GlobalTransformMethodKind, InlineStrMethodKind, InputMethodKind, IntrinsicKind,
    MirConst, MirExpr, MirLValue, MirType, OptionLayout, OptionMethodKind, UnaryOp, align_up,
};

/// `(query_idx, term_idx, col_idx)` returned from l-value address resolution so assignments
/// mark the mutated ECS column dirty after writing.
pub(crate) type QueryColRef = (u32, u32, u32);

/// Maps a scalar [`MirType`] to its Cranelift register type, or `None` for `Unit` / aggregates.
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

/// Allocates a Cranelift explicit stack slot of `size.max(1)` bytes aligned to `align` (capped at 16 B).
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

/// Drives inline 8-byte blocks (unrolled for `<= 64 B`, counted loop for `> 64 B`) plus
/// 4/2/1-byte tail widths without referencing `libc` `memset`/`memcpy`.
fn emit_byte_blocks<FQ, FT>(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    size: u32,
    mut on_qword: FQ,
    mut on_tail: FT,
) where
    FQ: FnMut(&mut FunctionBuilder<'_>, Value),
    FT: FnMut(&mut FunctionBuilder<'_>, ir::Type, i32),
{
    if size == 0 {
        return;
    }
    let qwords = size / 8;
    if size <= 64 {
        for q in 0..qwords {
            let off = builder.ins().iconst(ptr_ty, i64::from(q * 8));
            on_qword(builder, off);
        }
    } else {
        let start = builder.ins().iconst(ptr_ty, 0);
        let limit = builder.ins().iconst(ptr_ty, i64::from(qwords));
        emit_counted_loop(builder, ptr_ty, start, limit, |b, cur| {
            let off = b.ins().imul_imm_s(cur, 8);
            on_qword(b, off);
        });
    }
    let mut off = (qwords * 8) as i32;
    let mut rem = size % 8;
    for (width, cty) in [
        (4u32, ir::types::I32),
        (2, ir::types::I16),
        (1, ir::types::I8),
    ] {
        if rem >= width {
            on_tail(builder, cty, off);
            off += width as i32;
            rem -= width;
        }
    }
}

/// Zero-fills `size` bytes at `dst` without invoking `memset`.
pub(crate) fn emit_mem_zero(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    dst: Value,
    size: u32,
) {
    let flags = MemFlagsData::new();
    let zero64 = builder.ins().iconst(ir::types::I64, 0);
    emit_byte_blocks(
        builder,
        ptr_ty,
        size,
        |b, off| {
            let p = b.ins().iadd(dst, off);
            b.ins().store(flags, zero64, p, 0);
        },
        |b, cty, off| {
            let z = b.ins().iconst(cty, 0);
            b.ins().store(flags, z, dst, off);
        },
    );
}

/// Copies `size` bytes from `src` to `dst` without invoking `memcpy`.
pub(crate) fn emit_mem_copy(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    dst: Value,
    src: Value,
    size: u32,
) {
    let flags = MemFlagsData::new();
    emit_byte_blocks(
        builder,
        ptr_ty,
        size,
        |b, off| {
            let sp = b.ins().iadd(src, off);
            let dp = b.ins().iadd(dst, off);
            let v = b.ins().load(ir::types::I64, flags, sp, 0);
            b.ins().store(flags, v, dp, 0);
        },
        |b, cty, off| {
            let v = b.ins().load(cty, flags, src, off);
            b.ins().store(flags, v, dst, off);
        },
    );
}

pub(crate) fn store_val_to_mem(
    builder: &mut FunctionBuilder<'_>,
    ptr_ty: ir::Type,
    dst: Value,
    ty: &MirType,
    val: Value,
) {
    if clif_scalar_type(ty).is_some() {
        builder.ins().store(MemFlagsData::new(), val, dst, 0);
    } else if ty.size() > 0 {
        emit_mem_copy(builder, ptr_ty, dst, val, ty.size());
    }
}

pub(crate) fn load_val_from_mem(
    builder: &mut FunctionBuilder<'_>,
    src: Value,
    ty: &MirType,
) -> Value {
    match clif_scalar_type(ty) {
        Some(cty) => builder.ins().load(cty, MemFlagsData::new(), src, 0),
        None => src,
    }
}

fn leaf_scalar_to_clif(s: LeafAbiScalar, ptr_ty: ir::Type) -> ir::Type {
    match s {
        LeafAbiScalar::I8 => ir::types::I8,
        LeafAbiScalar::I16 => ir::types::I16,
        LeafAbiScalar::I32 => ir::types::I32,
        LeafAbiScalar::I64 => ir::types::I64,
        LeafAbiScalar::F32 => ir::types::F32,
        LeafAbiScalar::F64 => ir::types::F64,
        LeafAbiScalar::Ptr => ptr_ty,
    }
}

impl FnEmitCtx<'_, '_> {
    // --- Shared Integer & Scalar-Vector Lane Primitives ---

    pub(crate) fn extend_to_i64(&mut self, val: Value, signed: bool) -> Value {
        if self.builder.func.dfg.value_type(val) == ir::types::I64 {
            val
        } else if signed {
            self.builder.ins().sextend(ir::types::I64, val)
        } else {
            self.builder.ins().uextend(ir::types::I64, val)
        }
    }

    pub(crate) fn load_f32_lane(&mut self, ptr: Value, lane: i32) -> Value {
        self.load(ir::types::F32, ptr, lane * 4)
    }

    pub(crate) fn store_f32_lane(&mut self, val: Value, ptr: Value, lane: i32) {
        self.store(val, ptr, lane * 4);
    }

    pub(crate) fn load_f32_lanes<const N: usize>(&mut self, ptr: Value) -> [Value; N] {
        std::array::from_fn(|i| self.load_f32_lane(ptr, i as i32))
    }

    pub(crate) fn store_f32_lanes<const N: usize>(
        &mut self,
        align: u32,
        vals: [Value; N],
    ) -> Value {
        let dst = self.alloc_stack_buf((N * 4) as u32, align);
        for (i, v) in vals.into_iter().enumerate() {
            self.store_f32_lane(v, dst, i as i32);
        }
        dst
    }

    fn build_vec_lanes<F>(&mut self, ty: &MirType, lanes: i32, mut lane_fn: F) -> Value
    where
        F: FnMut(&mut Self, i32) -> Value,
    {
        let (sz, al) = ty.layout();
        let dst = self.alloc_stack_buf(sz, al);
        for i in 0..lanes {
            let v = lane_fn(self, i);
            self.store_f32_lane(v, dst, i);
        }
        dst
    }

    fn maybe_negate_eq(&mut self, op: BinOp, eq: Value) -> Value {
        if op == BinOp::Eq {
            eq
        } else {
            self.bool_not(eq)
        }
    }

    // --- Core Expression Evaluation ---

    pub(crate) fn eval_expr(&mut self, expr: &MirExpr) -> Result<Value, KratuError> {
        match expr {
            MirExpr::Literal(c) => self.eval_const(c, None),
            MirExpr::Local { name, ty } => {
                if let Some(b) = self.locals.get(name).cloned() {
                    Ok(b.read(self))
                } else if *ty == MirType::Unit {
                    Ok(self.i8(0))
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
            MirExpr::EventPayload(ty) => match self.event_payload.as_ref().map(|(p, _)| *p) {
                Some(p) => self.safe_load_or_zero(p, ty),
                None => Ok(self.zero_val(ty)),
            },
            MirExpr::EventTarget => Ok(self.event_target.unwrap_or_else(|| self.i64(0))),
            MirExpr::InState { state, variant } => {
                let res_idx = self.in_state_map.get(state).copied().ok_or_else(|| {
                    KratuError::Codegen(format!("missing InState resource for `{state}`"))
                })?;
                let ptr = self.call_res_ptr(res_idx, false)?;
                let is_null = self.is_null(ptr);
                Ok(self.emit_branch(
                    is_null,
                    ir::types::I8,
                    |ctx| ctx.i8(0),
                    |ctx| {
                        let cur = ctx.load(ir::types::I32, ptr, 0);
                        ctx.builder
                            .ins()
                            .icmp_imm_u(IntCC::Equal, cur, i64::from(*variant))
                    },
                ))
            }
            MirExpr::Field { base, offset, ty } => {
                let bp = self.eval_expr(base)?;
                let p = self.ptr_add(bp, i64::from(*offset));
                Ok(load_val_from_mem(&mut self.builder, p, ty))
            }
            MirExpr::Index {
                base,
                index,
                elem_size,
                len,
                elem_ty,
            } => {
                let bp = self.eval_expr(base)?;
                let idx_val = self.eval_expr(index)?;
                let clamped = self.emit_bounds_guard(idx_val, &index.ty(), *len)?;
                if *len == 0 {
                    return Ok(self.zero_val(elem_ty));
                }
                let off = self
                    .builder
                    .ins()
                    .imul_imm_s(clamped, i64::from(*elem_size));
                let p = self.builder.ins().iadd(bp, off);
                Ok(load_val_from_mem(&mut self.builder, p, elem_ty))
            }
            MirExpr::Swizzle {
                base, indices, ty, ..
            } => {
                let bp = self.eval_expr(base)?;
                if indices.len() == 1 {
                    Ok(self.load_f32_lane(bp, i32::from(indices[0])))
                } else {
                    Ok(
                        self.build_vec_lanes(ty, indices.len() as i32, |ctx, dst_i| {
                            ctx.load_f32_lane(bp, i32::from(indices[dst_i as usize]))
                        }),
                    )
                }
            }
            MirExpr::Unary { op, expr, ty } => self.eval_unary(*op, expr, ty),
            MirExpr::Binary { op, lhs, rhs, ty } => self.eval_binary(*op, lhs, rhs, ty),
            MirExpr::Cast { expr, from, to } => self.eval_cast(expr, from, to),
            MirExpr::ConstructVec { ty, elems } => {
                let (sz, al) = ty.layout();
                self.eval_f32_construct(sz, al, elems)
            }
            MirExpr::ConstructMat { elems } => self.eval_f32_construct(64, 16, elems),
            MirExpr::ConstructArray {
                elem_ty,
                elems,
                repeat,
            } => self.eval_construct_array(elem_ty, elems, *repeat),
            MirExpr::ConstructStruct {
                ty,
                default_bytes,
                field_writes,
            } => {
                let (sz, al) = ty.layout();
                let dst = self.alloc_stack_buf(sz, al);
                self.init_bytes_into(dst, sz, default_bytes);
                for (off, ex) in field_writes {
                    let target_ty = field_type_at_offset(ty, *off);
                    let fptr = self.ptr_add(dst, i64::from(*off));
                    self.eval_into_mem(ex, fptr, target_ty.as_ref())?;
                }
                Ok(dst)
            }
            MirExpr::OptionSome { expr, inner_ty } => {
                match MirType::option_niche_layout(inner_ty) {
                    OptionLayout::EntityNiche | OptionLayout::EnumNiche => self.eval_expr(expr),
                    OptionLayout::BoolNiche => {
                        let val = self.eval_expr(expr)?;
                        let one = self.i8(1);
                        Ok(self.builder.ins().band(val, one))
                    }
                    OptionLayout::PodTag {
                        size,
                        align,
                        value_offset,
                    } => {
                        let dst = self.alloc_stack_buf(size, align);
                        emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                        let one = self.i8(1);
                        self.store(one, dst, 0);
                        let vp = self.ptr_add(dst, i64::from(value_offset));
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
                let raw_len = self.load(ir::types::I32, ptr, 0);
                let cap_c = self.i32(i64::from(*cap));
                let len = self.builder.ins().umin(raw_len, cap_c);
                Ok(match kind {
                    InlineStrMethodKind::Len => len,
                    InlineStrMethodKind::IsEmpty => {
                        self.builder.ins().icmp_imm_u(IntCC::Equal, len, 0)
                    }
                })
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
                // `glam::Affine3A` (64 B): Right (+0), Up (+16), Back (+32; Forward = -Back), Translation (+48).
                let gt_ptr = self.eval_expr(expr)?;
                let off = match kind {
                    GlobalTransformMethodKind::Right => 0,
                    GlobalTransformMethodKind::Up => 16,
                    GlobalTransformMethodKind::Forward => 32,
                    GlobalTransformMethodKind::Translation => 48,
                };
                if *kind == GlobalTransformMethodKind::Forward {
                    let base_lane = off / 4;
                    Ok(self.build_vec_lanes(&MirType::Vec3, 3, |ctx, i| {
                        let f = ctx.load_f32_lane(gt_ptr, base_lane + i);
                        ctx.builder.ins().fneg(f)
                    }))
                } else {
                    let dst = self.alloc_stack_buf(12, 4);
                    let src = self.ptr_add(gt_ptr, i64::from(off));
                    emit_mem_copy(&mut self.builder, self.ptr_ty, dst, src, 12);
                    Ok(dst)
                }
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

    fn eval_f32_construct(
        &mut self,
        size: u32,
        align: u32,
        elems: &[MirExpr],
    ) -> Result<Value, KratuError> {
        let dst = self.alloc_stack_buf(size, align);
        for (i, e) in elems.iter().enumerate() {
            let v = self.eval_expr(e)?;
            self.store_f32_lane(v, dst, i as i32);
        }
        Ok(dst)
    }

    /// Lowers `[e0, e1, ...]` or `[val; N]` (counted loop for `N > 8` so `[0_u8; 65536]` stays tiny).
    fn eval_construct_array(
        &mut self,
        elem_ty: &MirType,
        elems: &[MirExpr],
        repeat: Option<u32>,
    ) -> Result<Value, KratuError> {
        let count = repeat.unwrap_or(elems.len() as u32);
        let (esz, eal) = elem_ty.layout();
        let total = esz.saturating_mul(count);
        let dst = self.alloc_stack_buf(total, eal);
        if let Some(rep) = repeat {
            if let Some(first) = elems.first() {
                let v = self.eval_expr_for_type(first, elem_ty)?;
                if esz > 0 && rep > 0 {
                    if rep <= 8 {
                        for i in 0..rep {
                            let p = self.ptr_add(dst, i64::from(i.saturating_mul(esz)));
                            store_val_to_mem(&mut self.builder, self.ptr_ty, p, elem_ty, v);
                        }
                    } else {
                        let (start, limit, ptr_ty) = (
                            self.ptr_const(0),
                            self.ptr_const(i64::from(rep)),
                            self.ptr_ty,
                        );
                        emit_counted_loop(&mut self.builder, ptr_ty, start, limit, |b, cur| {
                            let byte_off = b.ins().imul_imm_s(cur, i64::from(esz));
                            let p = b.ins().iadd(dst, byte_off);
                            store_val_to_mem(b, ptr_ty, p, elem_ty, v);
                        });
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
                    let p = self.ptr_add(dst, i64::from((i as u32).saturating_mul(esz)));
                    self.eval_into_mem(e, p, Some(elem_ty))?;
                }
            }
        }
        Ok(dst)
    }

    pub(crate) fn eval_expr_for_type(
        &mut self,
        expr: &MirExpr,
        expected_ty: &MirType,
    ) -> Result<Value, KratuError> {
        if let MirType::InlineStr(dst_cap) = expected_ty {
            if let MirExpr::Literal(MirConst::Str(s)) = expr {
                let dst = self.alloc_stack_buf(4 + *dst_cap, 4);
                self.write_str_literal_to_inline(dst, s, *dst_cap);
                return Ok(dst);
            }
            let val = self.eval_expr(expr)?;
            if let MirType::InlineStr(src_cap) = expr.ty()
                && src_cap != *dst_cap
            {
                let dst = self.alloc_stack_buf(4 + *dst_cap, 4);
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
        let raw_len = self.load(ir::types::I32, src, 0);
        let max_c = self.i32(i64::from(dst_cap.min(src_cap)));
        let clen = self.builder.ins().umin(raw_len, max_c);
        self.store(clen, dst, 0);
        let clen_ptr = self.builder.ins().uextend(self.ptr_ty, clen);
        let zero = self.ptr_const(0);
        let flags = MemFlagsData::new();
        emit_counted_loop(&mut self.builder, self.ptr_ty, zero, clen_ptr, |b, cur| {
            let sp = b.ins().iadd(src, cur);
            let dp = b.ins().iadd(dst, cur);
            let byte = b.ins().load(ir::types::I8, flags, sp, 4);
            b.ins().store(flags, byte, dp, 4);
        });
    }

    pub(crate) fn write_str_literal_to_inline(&mut self, dst: Value, s: &str, cap: u32) {
        emit_mem_zero(&mut self.builder, self.ptr_ty, dst, 4 + cap);
        let mut end = s.len().min(cap as usize);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        let len_c = self.i32(end as i64);
        self.store(len_c, dst, 0);
        if end > 0 {
            let (src, _) = self.intern_str_ptr_len(&s[..end]);
            let dp = self.ptr_add(dst, 4);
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
            let src = self.ptr_add(dbase, i64::from(doff));
            emit_mem_copy(&mut self.builder, self.ptr_ty, dst, src, copy_len);
        } else {
            for (i, &b) in default_bytes[..copy_len as usize].iter().enumerate() {
                let bv = self.i8(i64::from(b));
                self.store(bv, dst, i as i32);
            }
        }
        if copy_len < size {
            let tail = self.ptr_add(dst, i64::from(copy_len));
            emit_mem_zero(&mut self.builder, self.ptr_ty, tail, size - copy_len);
        }
    }

    pub(crate) fn eval_const(
        &mut self,
        c: &MirConst,
        target_str_cap: Option<u32>,
    ) -> Result<Value, KratuError> {
        Ok(match c {
            MirConst::Unit => self.i8(0),
            MirConst::Bool(b) => self.i8(i64::from(*b)),
            MirConst::U8(v) => self.i8(i64::from(*v)),
            MirConst::I8(v) => self.i8(i64::from(*v)),
            MirConst::U16(v) => self.builder.ins().iconst(ir::types::I16, i64::from(*v)),
            MirConst::I16(v) => self.builder.ins().iconst(ir::types::I16, i64::from(*v)),
            MirConst::U32(v) => self.i32(i64::from(*v)),
            MirConst::I32(v) => self.i32(i64::from(*v)),
            MirConst::U64(v) => self.i64(*v as i64),
            MirConst::I64(v) => self.i64(*v),
            MirConst::Usize(v) => self.i64(*v as i64),
            MirConst::F32(v) => self.builder.ins().f32const(*v),
            MirConst::F64(v) => self.builder.ins().f64const(*v),
            MirConst::EnumVariant { discriminant, .. } => self.i8(i64::from(*discriminant)),
            MirConst::Vec2(arr) => self.alloc_f32_array(arr, 4),
            MirConst::Vec3(arr) => self.alloc_f32_array(arr, 4),
            MirConst::Vec4(arr) | MirConst::Quat(arr) => self.alloc_f32_array(arr, 16),
            MirConst::Mat4(arr) => self.alloc_f32_array(arr, 16),
            MirConst::Str(s) => {
                let cap = target_str_cap.unwrap_or_else(|| align_up(s.len().max(4) as u32, 4));
                let dst = self.alloc_stack_buf(4 + cap, 4);
                self.write_str_literal_to_inline(dst, s, cap);
                dst
            }
        })
    }

    fn alloc_f32_array(&mut self, arr: &[f32], align: u32) -> Value {
        let dst = self.alloc_stack_buf((arr.len() * 4) as u32, align);
        for (i, &f) in arr.iter().enumerate() {
            let fv = self.builder.ins().f32const(f);
            self.store_f32_lane(fv, dst, i as i32);
        }
        dst
    }

    pub(crate) fn zero_val(&mut self, ty: &MirType) -> Value {
        if let Some(cty) = clif_scalar_type(ty) {
            match cty {
                ir::types::F32 => self.builder.ins().f32const(0.0),
                ir::types::F64 => self.builder.ins().f64const(0.0),
                _ => self.builder.ins().iconst(cty, 0),
            }
        } else if *ty == MirType::Unit {
            self.i8(0)
        } else {
            let (sz, al) = ty.layout();
            if sz == 0 {
                return self.ptr_const(0);
            }
            let dst = self.alloc_stack_buf(sz, al);
            emit_mem_zero(&mut self.builder, self.ptr_ty, dst, sz);
            dst
        }
    }

    /// Null-guarded read: returns [`Self::zero_val`] if `ptr == 0`, else loads scalar or forwards `ptr`.
    pub(crate) fn safe_load_or_zero(
        &mut self,
        ptr: Value,
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        if *ty == MirType::Unit {
            return Ok(self.i8(0));
        }
        let merge_ty = clif_scalar_type(ty).unwrap_or(self.ptr_ty);
        let is_null = self.is_null(ptr);
        Ok(self.emit_branch(
            is_null,
            merge_ty,
            |ctx| ctx.zero_val(ty),
            |ctx| load_val_from_mem(&mut ctx.builder, ptr, ty),
        ))
    }

    // --- POD `Option<T>` Niche & Tag Helpers ---

    fn eval_option_none(&mut self, inner_ty: &MirType) -> Result<Value, KratuError> {
        Ok(match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche => self.i64(0),
            OptionLayout::BoolNiche => self.i8(2),
            OptionLayout::EnumNiche => self.i8(255),
            OptionLayout::PodTag { size, align, .. } => {
                let dst = self.alloc_stack_buf(size, align);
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
                let flag = self.load(ir::types::I8, opt_val, 0);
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
                let vp = self.ptr_add(opt_val, i64::from(value_offset));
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
            OptionMethodKind::IsNone => Ok(self.bool_not(is_some)),
            OptionMethodKind::UnwrapOr => {
                let def_expr = default.ok_or_else(|| {
                    KratuError::Codegen("OptionMethod::UnwrapOr missing default".into())
                })?;
                let res_ty = clif_scalar_type(inner_ty).unwrap_or(self.ptr_ty);
                self.emit_branch_res(
                    is_some,
                    res_ty,
                    |ctx| Ok(ctx.option_unwrap_val(inner_ty, opt_val)),
                    |ctx| ctx.eval_expr_for_type(def_expr, inner_ty),
                )
            }
        }
    }

    // --- Unary, Binary, Vector, Quaternion & Matrix Arithmetic ---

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
                    Ok(self.build_vec_lanes(ty, lanes, |ctx, i| {
                        let f = ctx.load_f32_lane(v, i);
                        ctx.builder.ins().fneg(f)
                    }))
                } else {
                    Err(KratuError::Codegen(format!("unsupported Neg on {ty:?}")))
                }
            }
            UnaryOp::Not => Ok(self.bool_not(v)),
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
        if matches!(op, BinOp::And | BinOp::Or) {
            let lv = self.eval_expr(lhs)?;
            return if op == BinOp::And {
                self.emit_branch_res(lv, ir::types::I8, |c| c.eval_expr(rhs), |c| Ok(c.i8(0)))
            } else {
                self.emit_branch_res(lv, ir::types::I8, |c| Ok(c.i8(1)), |c| c.eval_expr(rhs))
            };
        }
        let (lty, rty) = (lhs.ty(), rhs.ty());
        let (lv, rv) = (self.eval_expr(lhs)?, self.eval_expr(rhs)?);
        self.apply_binary_vals(op, &lty, lv, &rty, rv, ty)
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
        if op == BinOp::Mul {
            match (lty, rty) {
                (MirType::Quat, MirType::Quat) => return Ok(self.emit_quat_mul(lv, rv)),
                (MirType::Quat, MirType::Vec3) => return Ok(self.emit_quat_mul_vec3(lv, rv)),
                (MirType::Mat4, MirType::Vec4) => return Ok(self.emit_mat4_mul_vec4(lv, rv)),
                (MirType::Mat4, MirType::Mat4) => return Ok(self.emit_mat4_mul_mat4(lv, rv)),
                _ => {}
            }
        }
        if vec_lanes(lty).is_some() || vec_lanes(rty).is_some() {
            return self.eval_vec_binary(op, lty, lv, rty, rv, out_ty);
        }
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            if let MirType::InlineStr(cap) = lty {
                let rcap = match rty {
                    MirType::InlineStr(c) => *c,
                    _ => *cap,
                };
                let eq = self.emit_inline_str_eq(lv, *cap, rv, rcap);
                return Ok(self.maybe_negate_eq(op, eq));
            }
            if let MirType::Option(inner) = lty
                && let OptionLayout::PodTag {
                    size, value_offset, ..
                } = MirType::option_niche_layout(inner)
            {
                let eq = self.emit_pod_bytes_eq(lv, rv, size, Some(value_offset));
                return Ok(self.maybe_negate_eq(op, eq));
            }
            if matches!(lty, MirType::Struct { .. } | MirType::Array(_, _)) {
                let eq = self.emit_pod_bytes_eq(lv, rv, lty.size(), None);
                return Ok(self.maybe_negate_eq(op, eq));
            }
        }
        if lty.is_float() {
            return Ok(match op {
                BinOp::Add => self.builder.ins().fadd(lv, rv),
                BinOp::Sub => self.builder.ins().fsub(lv, rv),
                BinOp::Mul => self.builder.ins().fmul(lv, rv),
                BinOp::Div => self.builder.ins().fdiv(lv, rv),
                BinOp::Rem => self.emit_float_rem(lv, rv, lty),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    self.builder.ins().fcmp(float_cmp_cc(op), lv, rv)
                }
                _ => return Err(KratuError::Codegen(format!("invalid float binop {op:?}"))),
            });
        }

        let signed = lty.is_signed_int();
        Ok(match op {
            BinOp::Add => self.builder.ins().iadd(lv, rv),
            BinOp::Sub => self.builder.ins().isub(lv, rv),
            BinOp::Mul => self.builder.ins().imul(lv, rv),
            BinOp::Div => self.emit_guarded_div_rem(lv, rv, lty, false)?,
            BinOp::Rem => self.emit_guarded_div_rem(lv, rv, lty, true)?,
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
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                self.builder.ins().icmp(int_cmp_cc(op, signed), lv, rv)
            }
            BinOp::And | BinOp::Or => {
                return Err(KratuError::Codegen("unexpected logical op".into()));
            }
        })
    }

    fn shift_mask(&mut self, ty: &MirType) -> Value {
        let cty = clif_scalar_type(ty).unwrap_or(ir::types::I32);
        self.builder.ins().iconst(cty, (cty.bits() - 1) as i64)
    }

    fn emit_float_rem(&mut self, a: Value, b: Value, ty: &MirType) -> Value {
        let (cty, zero) = if *ty == MirType::F64 {
            (ir::types::F64, self.builder.ins().f64const(0.0))
        } else {
            (ir::types::F32, self.builder.ins().f32const(0.0))
        };
        let is_z = self.builder.ins().fcmp(FloatCC::Equal, b, zero);
        let q = self.builder.ins().fdiv(a, b);
        let qi = self.builder.ins().fcvt_to_sint_sat(ir::types::I64, q);
        let qf = self.builder.ins().fcvt_from_sint(cty, qi);
        let prod = self.builder.ins().fmul(qf, b);
        let rem = self.builder.ins().fsub(a, prod);
        self.builder.ins().select(is_z, zero, rem)
    }

    /// Emits zero-fault integer `/` or `%`.
    ///
    /// Guards both `rhs == 0` (logs Slot 12 error, returns `0`) and signed `T::MIN / -1`
    /// (wraps quotient to `T::MIN`, remainder to `0`) so x86_64 `IDIV` never raises `SIGFPE`.
    fn emit_guarded_div_rem(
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
        let widen = |b: &mut FunctionBuilder<'_>, v: Value| {
            if work_ty == orig_ty {
                v
            } else if signed {
                b.ins().sextend(work_ty, v)
            } else {
                b.ins().uextend(work_ty, v)
            }
        };
        let (l, r) = (widen(&mut self.builder, lhs), widen(&mut self.builder, rhs));
        let is_zero = self.is_null(r);
        let msg = if is_rem {
            "integer remainder by zero"
        } else {
            "integer division by zero"
        };
        Ok(self.emit_branch(
            is_zero,
            orig_ty,
            |ctx| {
                ctx.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", msg);
                ctx.builder.ins().iconst(orig_ty, 0)
            },
            |ctx| {
                let hw_div = |ctx: &mut Self| {
                    let raw = match (signed, is_rem) {
                        (true, true) => ctx.builder.ins().srem(l, r),
                        (true, false) => ctx.builder.ins().sdiv(l, r),
                        (false, true) => ctx.builder.ins().urem(l, r),
                        (false, false) => ctx.builder.ins().udiv(l, r),
                    };
                    if work_ty == orig_ty {
                        raw
                    } else {
                        ctx.builder.ins().ireduce(orig_ty, raw)
                    }
                };
                if !signed {
                    return hw_div(ctx);
                }
                let min_val = match orig_ty.bits() {
                    8 => i64::from(i8::MIN),
                    16 => i64::from(i16::MIN),
                    32 => i64::from(i32::MIN),
                    _ => i64::MIN,
                };
                let is_min = ctx.builder.ins().icmp_imm_s(IntCC::Equal, l, min_val);
                let is_neg1 = ctx.builder.ins().icmp_imm_s(IntCC::Equal, r, -1);
                let is_ovf = ctx.builder.ins().band(is_min, is_neg1);
                ctx.emit_branch(
                    is_ovf,
                    orig_ty,
                    |ctx| {
                        ctx.builder
                            .ins()
                            .iconst(orig_ty, if is_rem { 0 } else { min_val })
                    },
                    hw_div,
                )
            },
        ))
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
        let (l_vec, r_vec) = (vec_lanes(lty).is_some(), vec_lanes(rty).is_some());
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            let mut acc = self.i8(1);
            for i in 0..lanes {
                let (lf, rf) = (self.load_f32_lane(lv, i), self.load_f32_lane(rv, i));
                let eq = self.builder.ins().fcmp(FloatCC::Equal, lf, rf);
                acc = self.builder.ins().band(acc, eq);
            }
            return Ok(self.maybe_negate_eq(op, acc));
        }
        if !matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
            return Err(KratuError::Codegen(format!("invalid vec binop {op:?}")));
        }
        Ok(self.build_vec_lanes(out_ty, lanes, |ctx, i| {
            let lf = if l_vec { ctx.load_f32_lane(lv, i) } else { lv };
            let rf = if r_vec { ctx.load_f32_lane(rv, i) } else { rv };
            match op {
                BinOp::Add => ctx.builder.ins().fadd(lf, rf),
                BinOp::Sub => ctx.builder.ins().fsub(lf, rf),
                BinOp::Mul => ctx.builder.ins().fmul(lf, rf),
                _ => ctx.builder.ins().fdiv(lf, rf),
            }
        }))
    }

    /// Hamilton product of two `(x, y, z, w)` quaternions:
    /// `x = w1*x2 + x1*w2 + y1*z2 - z1*y2`, `y = w1*y2 - x1*z2 + y1*w2 + z1*x2`,
    /// `z = w1*z2 + x1*y2 - y1*x2 + z1*w2`, `w = w1*w2 - x1*x2 - y1*y2 - z1*z2`.
    fn emit_quat_mul(&mut self, q1: Value, q2: Value) -> Value {
        type QuatLaneSpec = ([(usize, usize); 4], [bool; 3]);
        const TERMS: [QuatLaneSpec; 4] = [
            ([(3, 0), (0, 3), (1, 2), (2, 1)], [true, true, false]), // x
            ([(3, 1), (0, 2), (1, 3), (2, 0)], [false, true, true]), // y
            ([(3, 2), (0, 1), (1, 0), (2, 3)], [true, false, true]), // z
            ([(3, 3), (0, 0), (1, 1), (2, 2)], [false, false, false]), // w
        ];
        let (a, b) = (self.load_f32_lanes::<4>(q1), self.load_f32_lanes::<4>(q2));
        let out: [Value; 4] = std::array::from_fn(|lane| {
            let (pairs, adds) = TERMS[lane];
            let p = pairs.map(|(i, j)| self.builder.ins().fmul(a[i], b[j]));
            let mut acc = p[0];
            for k in 0..3 {
                acc = if adds[k] {
                    self.builder.ins().fadd(acc, p[k + 1])
                } else {
                    self.builder.ins().fsub(acc, p[k + 1])
                };
            }
            acc
        });
        self.store_f32_lanes(16, out)
    }

    /// Rotates a `vec3` by a unit quaternion: `t = 2 * cross(q.xyz, v); v + q.w * t + cross(q.xyz, t)`.
    fn emit_quat_mul_vec3(&mut self, q: Value, v: Value) -> Value {
        let [qx, qy, qz, qw] = self.load_f32_lanes::<4>(q);
        let vv = self.load_f32_lanes::<3>(v);
        let two = self.builder.ins().f32const(2.0);
        let t = self
            .cross3([qx, qy, qz], vv)
            .map(|c| self.builder.ins().fmul(two, c));
        let c2 = self.cross3([qx, qy, qz], t);
        let out: [Value; 3] = std::array::from_fn(|i| {
            let wt = self.builder.ins().fmul(qw, t[i]);
            let s = self.builder.ins().fadd(vv[i], wt);
            self.builder.ins().fadd(s, c2[i])
        });
        self.store_f32_lanes(4, out)
    }

    fn emit_mat4_mul_vec4(&mut self, m: Value, v: Value) -> Value {
        let vs = self.load_f32_lanes::<4>(v);
        let out: [Value; 4] = std::array::from_fn(|r| {
            let mut sum = self.builder.ins().f32const(0.0);
            for (c, &vc) in vs.iter().enumerate() {
                let mc = self.load_f32_lane(m, (c * 4 + r) as i32);
                let prod = self.builder.ins().fmul(mc, vc);
                sum = self.builder.ins().fadd(sum, prod);
            }
            sum
        });
        self.store_f32_lanes(16, out)
    }

    fn emit_mat4_mul_mat4(&mut self, a: Value, b: Value) -> Value {
        let dst = self.alloc_stack_buf(64, 16);
        for c in 0..4 {
            for r in 0..4 {
                let mut sum = self.builder.ins().f32const(0.0);
                for k in 0..4 {
                    let av = self.load_f32_lane(a, k * 4 + r);
                    let bv = self.load_f32_lane(b, c * 4 + k);
                    let prod = self.builder.ins().fmul(av, bv);
                    sum = self.builder.ins().fadd(sum, prod);
                }
                self.store_f32_lane(sum, dst, c * 4 + r);
            }
        }
        dst
    }

    fn cross3(&mut self, a: [Value; 3], b: [Value; 3]) -> [Value; 3] {
        [(1, 2), (2, 0), (0, 1)].map(|(i, j)| {
            let p0 = self.builder.ins().fmul(a[i], b[j]);
            let p1 = self.builder.ins().fmul(a[j], b[i]);
            self.builder.ins().fsub(p0, p1)
        })
    }

    // --- Type Casts & Math Intrinsics ---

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
            let sat_ty = if dst_cty.bits() < 32 {
                ir::types::I32
            } else {
                dst_cty
            };
            let sat = if signed {
                self.builder.ins().fcvt_to_sint_sat(sat_ty, v)
            } else {
                self.builder.ins().fcvt_to_uint_sat(sat_ty, v)
            };
            if sat_ty == dst_cty {
                return Ok(sat);
            }
            let clamped = if signed {
                let (lo, hi) = if dst_cty == ir::types::I8 {
                    (i64::from(i8::MIN), i64::from(i8::MAX))
                } else {
                    (i64::from(i16::MIN), i64::from(i16::MAX))
                };
                let (lo_c, hi_c) = (self.i32(lo), self.i32(hi));
                let m = self.builder.ins().smax(sat, lo_c);
                self.builder.ins().smin(m, hi_c)
            } else {
                let hi = if dst_cty == ir::types::I8 {
                    i64::from(u8::MAX)
                } else {
                    i64::from(u16::MAX)
                };
                let hi_c = self.i32(hi);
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
        Ok(if src_cty == dst_cty {
            v
        } else if src_cty.bits() < dst_cty.bits() {
            if from.is_signed_int() {
                self.builder.ins().sextend(dst_cty, v)
            } else {
                self.builder.ins().uextend(dst_cty, v)
            }
        } else {
            self.builder.ins().ireduce(dst_cty, v)
        })
    }

    fn eval_intrinsic(
        &mut self,
        kind: IntrinsicKind,
        args: &[MirExpr],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let av: Vec<Value> = args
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
                let fid = self.require_leaf_func(sym, &[MirType::F32], &MirType::F32)?;
                let fref = self.module.declare_func_in_func(fid, self.builder.func);
                let call = self.builder.ins().call(fref, &[av[0]]);
                Ok(self.builder.inst_results(call)[0])
            }
            IntrinsicKind::Sqrt => Ok(self.builder.ins().sqrt(av[0])),
            IntrinsicKind::Abs => {
                if ty.is_float() {
                    Ok(self.builder.ins().fabs(av[0]))
                } else if let Some(lanes) = vec_lanes(ty) {
                    Ok(self.build_vec_lanes(ty, lanes, |ctx, i| {
                        let x = ctx.load_f32_lane(av[0], i);
                        ctx.builder.ins().fabs(x)
                    }))
                } else if ty.is_signed_int() {
                    let zero = self
                        .builder
                        .ins()
                        .iconst(clif_scalar_type(ty).unwrap_or(ir::types::I32), 0);
                    let neg = self.builder.ins().ineg(av[0]);
                    let lt = self.builder.ins().icmp(IntCC::SignedLessThan, av[0], zero);
                    Ok(self.builder.ins().select(lt, neg, av[0]))
                } else {
                    Ok(av[0])
                }
            }
            IntrinsicKind::Min | IntrinsicKind::Max => {
                let is_min = kind == IntrinsicKind::Min;
                if ty.is_float() {
                    Ok(if is_min {
                        self.builder.ins().fmin(av[0], av[1])
                    } else {
                        self.builder.ins().fmax(av[0], av[1])
                    })
                } else if let Some(lanes) = vec_lanes(ty) {
                    Ok(self.build_vec_lanes(ty, lanes, |ctx, i| {
                        let (a, b) = (ctx.load_f32_lane(av[0], i), ctx.load_f32_lane(av[1], i));
                        if is_min {
                            ctx.builder.ins().fmin(a, b)
                        } else {
                            ctx.builder.ins().fmax(a, b)
                        }
                    }))
                } else if ty.is_signed_int() {
                    Ok(if is_min {
                        self.builder.ins().smin(av[0], av[1])
                    } else {
                        self.builder.ins().smax(av[0], av[1])
                    })
                } else {
                    Ok(if is_min {
                        self.builder.ins().umin(av[0], av[1])
                    } else {
                        self.builder.ins().umax(av[0], av[1])
                    })
                }
            }
            IntrinsicKind::Clamp => {
                let (x, lo, hi) = (av[0], av[1], av[2]);
                if ty.is_float() {
                    let m = self.builder.ins().fmax(x, lo);
                    Ok(self.builder.ins().fmin(m, hi))
                } else if let Some(lanes) = vec_lanes(ty) {
                    Ok(self.build_vec_lanes(ty, lanes, |ctx, i| {
                        let (xv, lv, hv) = (
                            ctx.load_f32_lane(x, i),
                            ctx.load_f32_lane(lo, i),
                            ctx.load_f32_lane(hi, i),
                        );
                        let m = ctx.builder.ins().fmax(xv, lv);
                        ctx.builder.ins().fmin(m, hv)
                    }))
                } else if ty.is_signed_int() {
                    let m = self.builder.ins().smax(x, lo);
                    Ok(self.builder.ins().smin(m, hi))
                } else {
                    let m = self.builder.ins().umax(x, lo);
                    Ok(self.builder.ins().umin(m, hi))
                }
            }
            IntrinsicKind::Mix => {
                let (a, b, t) = (av[0], av[1], av[2]);
                if ty.is_float() {
                    let d = self.builder.ins().fsub(b, a);
                    let s = self.builder.ins().fmul(d, t);
                    Ok(self.builder.ins().fadd(a, s))
                } else if let Some(lanes) = vec_lanes(ty) {
                    let t_vec = vec_lanes(&args[2].ty()).is_some();
                    Ok(self.build_vec_lanes(ty, lanes, |ctx, i| {
                        let (al, bl) = (ctx.load_f32_lane(a, i), ctx.load_f32_lane(b, i));
                        let tl = if t_vec { ctx.load_f32_lane(t, i) } else { t };
                        let d = ctx.builder.ins().fsub(bl, al);
                        let s = ctx.builder.ins().fmul(d, tl);
                        ctx.builder.ins().fadd(al, s)
                    }))
                } else {
                    Err(KratuError::Codegen(format!("invalid Mix type {ty:?}")))
                }
            }
            IntrinsicKind::Dot => {
                let lanes = vec_lanes(&args[0].ty()).unwrap_or(3);
                Ok(self.emit_dot(av[0], av[1], lanes))
            }
            IntrinsicKind::Cross => {
                let (a, b) = (
                    self.load_f32_lanes::<3>(av[0]),
                    self.load_f32_lanes::<3>(av[1]),
                );
                let c = self.cross3(a, b);
                Ok(self.store_f32_lanes(4, c))
            }
            IntrinsicKind::Length => {
                let lanes = vec_lanes(&args[0].ty()).unwrap_or(3);
                let d = self.emit_dot(av[0], av[0], lanes);
                Ok(self.builder.ins().sqrt(d))
            }
            IntrinsicKind::Normalize => {
                let lanes = vec_lanes(ty).unwrap_or(3);
                let d = self.emit_dot(av[0], av[0], lanes);
                let len = self.builder.ins().sqrt(d);
                let (eps, zero) = (
                    self.builder.ins().f32const(1e-12),
                    self.builder.ins().f32const(0.0),
                );
                let ok = self.builder.ins().fcmp(FloatCC::GreaterThan, len, eps);
                Ok(self.build_vec_lanes(ty, lanes, |ctx, i| {
                    let c = ctx.load_f32_lane(av[0], i);
                    let div = ctx.builder.ins().fdiv(c, len);
                    ctx.builder.ins().select(ok, div, zero)
                }))
            }
        }
    }

    fn emit_dot(&mut self, a: Value, b: Value, lanes: i32) -> Value {
        let mut sum = self.builder.ins().f32const(0.0);
        for i in 0..lanes {
            let (al, bl) = (self.load_f32_lane(a, i), self.load_f32_lane(b, i));
            let prod = self.builder.ins().fmul(al, bl);
            sum = self.builder.ins().fadd(sum, prod);
        }
        sum
    }

    // --- Direct-Linked Pure Leaf Calls & Internal Helper Calls ---

    fn emit_direct_call(
        &mut self,
        func_id: FuncId,
        call_args: &[Value],
        out_ptr: Option<Value>,
    ) -> Value {
        let fref = self.module.declare_func_in_func(func_id, self.builder.func);
        let call = self.builder.ins().call(fref, call_args);
        match out_ptr {
            Some(p) => p,
            None => self
                .builder
                .inst_results(call)
                .first()
                .copied()
                .unwrap_or_else(|| self.i8(0)),
        }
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
            if *p_ty == MirType::Unit {
                continue;
            } else if let Some(lanes) = vec_lanes(p_ty) {
                for i in 0..lanes {
                    call_args.push(self.load_f32_lane(v, i));
                }
            } else {
                call_args.push(v);
            }
        }
        let out_ptr = match conv.ret {
            LeafRetKind::OutPtr { size, align } => {
                let p = self.alloc_stack_buf(size, align);
                call_args.push(p);
                Some(p)
            }
            _ => None,
        };
        Ok(self.emit_direct_call(func_id, &call_args, out_ptr))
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
        call_args.push(self.sys_ctx.unwrap_or_else(|| self.ptr_const(0)));
        for (i, a) in args.iter().enumerate() {
            let val = match param_tys.get(i) {
                Some(pty) => self.eval_expr_for_type(a, pty)?,
                None => self.eval_expr(a)?,
            };
            call_args.push(val);
        }
        let out_ptr = (*ret != MirType::Unit && clif_scalar_type(ret).is_none()).then(|| {
            let (sz, al) = ret.layout();
            let p = self.alloc_stack_buf(sz, al);
            call_args.push(p);
            p
        });
        Ok(self.emit_direct_call(func_id, &call_args, out_ptr))
    }

    /// Reads a key or mouse button bit from the read-only `InputSnapshot` POD resource:
    /// `+0..32` `keys_down: [u64; 4]`, `+32..64` `keys_just_pressed: [u64; 4]`, `+64..68` `mouse_buttons: u32`.
    fn eval_input_method(
        &mut self,
        res_idx: u32,
        kind: InputMethodKind,
        code: u32,
    ) -> Result<Value, KratuError> {
        let ptr = self.call_res_ptr(res_idx, false)?;
        let is_null = self.is_null(ptr);
        Ok(self.emit_branch(
            is_null,
            ir::types::I8,
            |ctx| ctx.i8(0),
            |ctx| {
                let (word, bit) = match kind {
                    InputMethodKind::IsPressed | InputMethodKind::JustPressed => {
                        let base_off = if kind == InputMethodKind::IsPressed {
                            0
                        } else {
                            32
                        };
                        let w = ctx.load(
                            ir::types::I64,
                            ptr,
                            base_off + (code / 64).min(3) as i32 * 8,
                        );
                        (w, (code % 64) as i64)
                    }
                    InputMethodKind::MousePressed => {
                        (ctx.load(ir::types::I32, ptr, 64), i64::from(code & 31))
                    }
                };
                let shifted = ctx.builder.ins().ushr_imm_u(word, bit);
                let masked = ctx.builder.ins().band_imm_s(shifted, 1);
                ctx.builder.ins().icmp_imm_u(IntCC::NotEqual, masked, 0)
            },
        ))
    }

    // --- Bounds Guard, L-Value Resolution & Aggregate Equality ---

    /// Clamps `idx_val` into `[0, len - 1]`, logging a Slot 12 error on out-of-bounds access.
    /// An unsigned compare `idx64 >= len` checks both negative signed and high indices at once.
    pub(crate) fn emit_bounds_guard(
        &mut self,
        idx_val: Value,
        idx_ty: &MirType,
        len: u32,
    ) -> Result<Value, KratuError> {
        if len == 0 {
            self.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "array index out of bounds");
            return Ok(self.ptr_const(0));
        }
        let signed = idx_ty.is_signed_int();
        let idx64 = self.extend_to_i64(idx_val, signed);
        let oob =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, idx64, i64::from(len));
        Ok(self.emit_branch(
            oob,
            ir::types::I64,
            |ctx| {
                ctx.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "array index out of bounds");
                let max_i = ctx.i64(i64::from(len - 1));
                if signed {
                    let is_neg = ctx
                        .builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedLessThan, idx64, 0);
                    let zero = ctx.i64(0);
                    ctx.builder.ins().select(is_neg, zero, max_i)
                } else {
                    max_i
                }
            },
            |_| idx64,
        ))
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
            MirLValue::Res { res_idx, .. } => Ok((self.call_res_ptr(*res_idx, true)?, None)),
            MirLValue::Field { base, offset, .. } => {
                let (bp, qinfo) = self.eval_lvalue_addr(base)?;
                let shifted = self.ptr_add(bp, i64::from(*offset));
                Ok((self.preserve_null_ptr(bp, shifted), qinfo))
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
                let clamped = self.emit_bounds_guard(idx_val, &index.ty(), *len)?;
                if *len == 0 {
                    return Ok((self.ptr_const(0), qinfo));
                }
                let off = self
                    .builder
                    .ins()
                    .imul_imm_s(clamped, i64::from(*elem_size));
                let p = self.builder.ins().iadd(bp, off);
                Ok((self.preserve_null_ptr(bp, p), qinfo))
            }
        }
    }

    fn preserve_null_ptr(&mut self, base: Value, shifted: Value) -> Value {
        let is_null = self.is_null(base);
        let zero = self.ptr_const(0);
        self.builder.ins().select(is_null, zero, shifted)
    }

    /// Compares two `InlineStr` values by clamped byte length and active UTF-8 prefix bytes.
    pub(crate) fn emit_inline_str_eq(
        &mut self,
        a_ptr: Value,
        a_cap: u32,
        b_ptr: Value,
        b_cap: u32,
    ) -> Value {
        let (a_raw, a_max) = (
            self.load(ir::types::I32, a_ptr, 0),
            self.i32(i64::from(a_cap)),
        );
        let a_len = self.builder.ins().umin(a_raw, a_max);
        let (b_raw, b_max) = (
            self.load(ir::types::I32, b_ptr, 0),
            self.i32(i64::from(b_cap)),
        );
        let b_len = self.builder.ins().umin(b_raw, b_max);
        let len_eq = self.builder.ins().icmp(IntCC::Equal, a_len, b_len);

        let (loop_b, neq_b, eq_b, merge_b) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        );
        self.builder.append_block_param(merge_b, ir::types::I8);
        self.builder.ins().brif(len_eq, loop_b, &[], neq_b, &[]);

        self.builder.switch_to_block(neq_b);
        let zero = self.i8(0);
        self.builder.ins().jump(merge_b, &[zero.into()]);

        self.builder.switch_to_block(loop_b);
        let len64 = self.builder.ins().uextend(self.ptr_ty, a_len);
        let idx_v = self.builder.declare_var(self.ptr_ty);
        let z64 = self.ptr_const(0);
        self.builder.def_var(idx_v, z64);
        let hdr = self.builder.create_block();
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(loop_b);

        self.builder.switch_to_block(hdr);
        let cur = self.builder.use_var(idx_v);
        let cond = self.builder.ins().icmp(IntCC::UnsignedLessThan, cur, len64);
        self.guard_or_jump(cond, eq_b);
        let ap = self.builder.ins().iadd(a_ptr, cur);
        let bp = self.builder.ins().iadd(b_ptr, cur);
        let (ab, bb) = (
            self.load(ir::types::I8, ap, 4),
            self.load(ir::types::I8, bp, 4),
        );
        let beq = self.builder.ins().icmp(IntCC::Equal, ab, bb);
        self.guard_or_jump(beq, neq_b);
        let next = self.builder.ins().iadd_imm_s(cur, 1);
        self.builder.def_var(idx_v, next);
        self.builder.ins().jump(hdr, &[]);
        self.builder.seal_block(hdr);
        self.builder.seal_block(neq_b);

        self.builder.switch_to_block(eq_b);
        self.builder.seal_block(eq_b);
        let one = self.i8(1);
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
            return self.i8(1);
        }
        let start = pod_opt_val_off.unwrap_or(0);
        let (mut acc, opt_tags) = if pod_opt_val_off.is_some() {
            let (fa, fb) = (
                self.load(ir::types::I8, a, 0),
                self.load(ir::types::I8, b, 0),
            );
            let a_s = self.builder.ins().icmp_imm_u(IntCC::NotEqual, fa, 0);
            let b_s = self.builder.ins().icmp_imm_u(IntCC::NotEqual, fb, 0);
            (
                self.builder.ins().icmp(IntCC::Equal, a_s, b_s),
                Some((fa, fb)),
            )
        } else {
            (self.i8(1), None)
        };
        for i in start..size {
            let (av, bv) = (
                self.load(ir::types::I8, a, i as i32),
                self.load(ir::types::I8, b, i as i32),
            );
            let eq = self.builder.ins().icmp(IntCC::Equal, av, bv);
            acc = self.builder.ins().band(acc, eq);
        }
        if let Some((fa, fb)) = opt_tags {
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
        let abi_params: Vec<ir::Type> = conv
            .abi_params
            .iter()
            .map(|&s| leaf_scalar_to_clif(s, self.ptr_ty))
            .collect();
        let abi_rets: Vec<ir::Type> = match conv.ret {
            LeafRetKind::Scalar(s) => vec![leaf_scalar_to_clif(s, self.ptr_ty)],
            LeafRetKind::Void | LeafRetKind::OutPtr { .. } => Vec::new(),
        };
        let sig = make_sig(self.module, &abi_params, &abi_rets);
        let fid = self
            .module
            .declare_function(symbol, Linkage::Import, &sig)?;
        self.leaf_funcs.insert(symbol.to_owned(), fid);
        Ok(fid)
    }
}

fn float_cmp_cc(op: BinOp) -> FloatCC {
    match op {
        BinOp::Eq => FloatCC::Equal,
        BinOp::Ne => FloatCC::NotEqual,
        BinOp::Lt => FloatCC::LessThan,
        BinOp::Le => FloatCC::LessThanOrEqual,
        BinOp::Gt => FloatCC::GreaterThan,
        _ => FloatCC::GreaterThanOrEqual,
    }
}

fn int_cmp_cc(op: BinOp, signed: bool) -> IntCC {
    match (op, signed) {
        (BinOp::Eq, _) => IntCC::Equal,
        (BinOp::Ne, _) => IntCC::NotEqual,
        (BinOp::Lt, true) => IntCC::SignedLessThan,
        (BinOp::Lt, false) => IntCC::UnsignedLessThan,
        (BinOp::Le, true) => IntCC::SignedLessThanOrEqual,
        (BinOp::Le, false) => IntCC::UnsignedLessThanOrEqual,
        (BinOp::Gt, true) => IntCC::SignedGreaterThan,
        (BinOp::Gt, false) => IntCC::UnsignedGreaterThan,
        (BinOp::Ge, true) => IntCC::SignedGreaterThanOrEqual,
        _ => IntCC::UnsignedGreaterThanOrEqual,
    }
}

/// Returns the number of `f32` lanes for scalar-vector/quaternion types (`2`, `3`, or `4`).
pub(crate) fn vec_lanes(ty: &MirType) -> Option<i32> {
    match ty {
        MirType::Vec2 => Some(2),
        MirType::Vec3 => Some(3),
        MirType::Vec4 | MirType::Quat => Some(4),
        _ => None,
    }
}

/// Looks up the non-padding field type at exact byte `offset` inside a `MirType::Struct`.
pub(crate) fn field_type_at_offset(ty: &MirType, offset: u32) -> Option<MirType> {
    match ty {
        MirType::Struct { fields, .. } => fields
            .iter()
            .find(|f| !f.is_padding && f.offset == offset)
            .map(|f| f.ty.clone()),
        _ => None,
    }
}
