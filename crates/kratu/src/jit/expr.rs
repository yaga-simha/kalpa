//! Expression, l-value, vector/matrix/quaternion, POD memory, and zero-fault guard lowering.
//!
//! # Intent
//!
//! Lower Kratu's expression AST/MIR (`MirExpr`, `MirLValue`, `MirConst`, `IntrinsicKind`,
//! `ExternFnCall`, `HelperFnCall`) into safe, zero-heap, zero-trap Cranelift IR (with `F32X4`
//! SIMD lowering for `vec*`/`quat`/`mat4` and strict `8 B + 4 B` loads/stores for `vec3`).
//!
//! # How It Delivers
//!
//! ## Value Representation in Scalar Cranelift IR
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
//! ## Zero-Fault Safety Guards & Zero-Libcall Memory Ops
//!
//! - **Guarded integer `/` and `%` (`FnEmitCtx::emit_guarded_div_rem`):**
//!   On x86_64, `IDIV`/`DIV` raises hardware `SIGFPE` on **two** inputs: (1) `divisor == 0`,
//!   and (2) signed `T::MIN / -1` (whose quotient `+2^(N-1)` overflows signed `N`-bit two's
//!   complement). Both are guarded *before* executing any divide instruction: division or
//!   remainder by zero logs a Slot 12 error and returns `0`; signed `MIN / -1` wraps cleanly
//!   to `MIN` (quotient) or `0` (remainder).
//! - **Guarded array indexing (`FnEmitCtx::emit_bounds_guard`):**
//!   A single unsigned compare `idx64 >= len` catches both high indices and negative signed
//!   indices (which sign-extend to `>= 2^63`). Out-of-bounds accesses log a Slot 12 error
//!   and clamp to `0` (negative) or `len - 1` (high).
//! - **Saturating float-to-int casts (`FnEmitCtx::eval_cast`):**
//!   Always uses `fcvt_to_sint_sat` / `fcvt_to_uint_sat`, clamping `I32` intermediates before
//!   `ireduce` for `i8`/`u8`/`i16`/`u16`.
//! - **Zero-libcall POD memory ops (`emit_mem_zero`, `emit_mem_copy`):**
//!   Emits inline 8/4/2/1-byte operations (counted loop for `> 64 B`) instead of `libc`.
//!
//! # Constraints & Order of Operations
//!
//! - **Short-circuit logical ops:** `BinOp::And` / `BinOp::Or` branch on `lhs` before
//!   evaluating `rhs`.
//! - **Destination-capacity `InlineStr<N>` widening:** `eval_expr_for_type` and
//!   `eval_into_mem` write string literals directly into full `(4 + N)`-byte zero-padded
//!   buffers so callees and `PodOption` fields never read short literals out of bounds.
//! - **Lazy `.entity(id)` write checks:** `eval_lvalue_addr` calls `entity_get(..., is_mut=1)`
//!   only on actual write targets, keeping filter/guard reads `is_mut=0`.
//!
//! # Outcomes
//!
//! Every Kratu expression lowers into verified, self-contained Cranelift SSA instructions with
//! deterministic C-ABI layout and zero dependency on `libc`.
//!
//! # Examples
//!
//! ```text
//! Before (Kratu expression):
//!   let q: quat = math::quat_from_euler(vec3(0.0, sin(t), 0.0));
//!   let safe_elem: f32 = arr[idx];
//!
//! After (lowered Cranelift IR pattern):
//!   1. `sin(t)` lowers inline via Cody-Waite range reduction + branchless minimax polynomial IR
//!   2. `math::quat_from_euler(...)` flattens `vec3` -> 3 `f32` args + stack `out_ptr`
//!   3. `arr[idx]` runs unsigned `idx64 >= len` check -> Slot 12 error + clamp before load
//! ```

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    self, Endianness, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind, Value,
};
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_module::{FuncId, Linkage, Module};
use kalpa_abi::RESOLVE_KIND_STATE;

use super::emit::{FnEmitCtx, LocalBinding, emit_counted_loop};
use super::make_sig;
use super::types::{
    HOST_QUAT_FROM_EULER_SYM, KratuError, LeafAbiScalar, LeafCallConv, LeafRetKind,
};
use crate::mir::{
    BinOp, ExternParamMode, GlobalTransformMethodKind, InlineStrMethodKind, InputMethodKind,
    IntrinsicKind, MirConst, MirExpr, MirLValue, MirType, OptionLayout, OptionMethodKind, UnaryOp,
    align_up,
};

/// Native byte-order flags required by Cranelift's `bitcast` across differing vector lane counts.
const BITCAST_FLAGS: MemFlagsData =
    MemFlagsData::new().with_endianness(if cfg!(target_endian = "big") {
        Endianness::Big
    } else {
        Endianness::Little
    });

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
            OptionLayout::PodTag { .. } | OptionLayout::TaggedEnumNiche { .. } => return None,
        },
        MirType::Unit
        | MirType::OpaqueResource(_)
        | MirType::Vec2
        | MirType::Vec3
        | MirType::Vec4
        | MirType::Quat
        | MirType::Mat4
        | MirType::InlineStr(_)
        | MirType::Array(_, _)
        | MirType::Struct { .. }
        | MirType::TaggedEnum { .. }
        | MirType::Tuple(_) => return None,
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
    if size == 0 {
        return;
    }
    let flags = MemFlagsData::new();
    if size <= 64 {
        let mut off = 0u32;
        if size >= 16 {
            let cid = builder
                .func
                .dfg
                .constants
                .insert(ir::ConstantData::from(&[0u8; 16][..]));
            let zero16 = builder.ins().vconst(ir::types::I8X16, cid);
            while size - off >= 16 {
                builder.ins().store(flags, zero16, dst, off as i32);
                off += 16;
            }
        }
        let mut rem = size - off;
        for (width, cty) in [
            (8u32, ir::types::I64),
            (4, ir::types::I32),
            (2, ir::types::I16),
            (1, ir::types::I8),
        ] {
            if rem >= width {
                let z = builder.ins().iconst(cty, 0);
                builder.ins().store(flags, z, dst, off as i32);
                off += width;
                rem -= width;
            }
        }
        return;
    }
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
    if size == 0 {
        return;
    }
    let flags = MemFlagsData::new();
    if size <= 64 {
        let mut off = 0u32;
        while size - off >= 16 {
            let v = builder.ins().load(ir::types::I8X16, flags, src, off as i32);
            builder.ins().store(flags, v, dst, off as i32);
            off += 16;
        }
        let mut rem = size - off;
        for (width, cty) in [
            (8u32, ir::types::I64),
            (4, ir::types::I32),
            (2, ir::types::I16),
            (1, ir::types::I8),
        ] {
            if rem >= width {
                let v = builder.ins().load(cty, flags, src, off as i32);
                builder.ins().store(flags, v, dst, off as i32);
                off += width;
                rem -= width;
            }
        }
        return;
    }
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

/// Stores either a register scalar or an aggregate byte copy into `dst` (no-op for ZSTs).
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

/// Loads a register scalar from `src`, or forwards `src` directly when `ty` is an aggregate/ZST.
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

/// Maps a [`LeafAbiScalar`] classification to its Cranelift IR [`ir::Type`].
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

    /// Sign- or zero-extends an integer SSA value to `I64`.
    pub(crate) fn extend_to_i64(&mut self, val: Value, signed: bool) -> Value {
        if self.builder.func.dfg.value_type(val) == ir::types::I64 {
            val
        } else if signed {
            self.builder.ins().sextend(ir::types::I64, val)
        } else {
            self.builder.ins().uextend(ir::types::I64, val)
        }
    }

    // --- `f32x4` SIMD Vector Primitives (16 B on `vec4`/`quat`/`mat4`, strict `8 B + 4 B` on `vec3`) ---

    /// Materializes a constant `[f32; 4]` as an `F32X4` SIMD register via `vconst`.
    pub(crate) fn f32x4_const(&mut self, lanes: [f32; 4]) -> Value {
        let mut bytes = [0u8; 16];
        for (i, f) in lanes.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
        }
        let cid = self
            .builder
            .func
            .dfg
            .constants
            .insert(ir::ConstantData::from(&bytes[..]));
        self.builder.ins().vconst(ir::types::F32X4, cid)
    }

    /// Materializes a constant `[i32; 4]` mask as an `I32X4` SIMD register via `vconst`.
    pub(crate) fn i32x4_const(&mut self, lanes: [i32; 4]) -> Value {
        let mut bytes = [0u8; 16];
        for (i, v) in lanes.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let cid = self
            .builder
            .func
            .dfg
            .constants
            .insert(ir::ConstantData::from(&bytes[..]));
        self.builder.ins().vconst(ir::types::I32X4, cid)
    }

    /// Materializes a constant `[u8; 16]` vector as an `I8X16` SIMD register via `vconst`.
    pub(crate) fn i8x16_const(&mut self, lanes: [u8; 16]) -> Value {
        let cid = self
            .builder
            .func
            .dfg
            .constants
            .insert(ir::ConstantData::from(&lanes[..]));
        self.builder.ins().vconst(ir::types::I8X16, cid)
    }

    /// Emits fused `a * b + c` (`fma`) on `aarch64` (hardware `FMADD`/`FMLA.4S`), or
    /// `fadd(fmul(a, b), c)` on targets without guaranteed hardware FMA.
    pub(crate) fn fma_or_mul_add(&mut self, a: Value, b: Value, c: Value) -> Value {
        #[cfg(target_arch = "aarch64")]
        {
            self.builder.ins().fma(a, b, c)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let p = self.builder.ins().fmul(a, b);
            self.builder.ins().fadd(p, c)
        }
    }

    /// Returns a zeroed `F32X4` register `[0.0, 0.0, 0.0, 0.0]`.
    pub(crate) fn zero_f32x4(&mut self) -> Value {
        self.f32x4_const([0.0; 4])
    }

    /// Broadcasts a scalar `F32` value across all 4 lanes of an `F32X4` register.
    pub(crate) fn splat_f32x4(&mut self, scalar: Value) -> Value {
        self.builder.ins().splat(ir::types::F32X4, scalar)
    }

    /// Permutes 32-bit lanes across `(a, b)` where `lane_indices[dst] in 0..=3` selects from `a`
    /// and `4..=7` selects from `b`.
    pub(crate) fn shuffle_f32x4(&mut self, a: Value, b: Value, lane_indices: [u8; 4]) -> Value {
        let mut mask = [0u8; 16];
        for (dst_lane, &src_lane) in lane_indices.iter().enumerate() {
            let base = src_lane.min(7) * 4;
            for byte_i in 0..4 {
                mask[dst_lane * 4 + byte_i] = base + byte_i as u8;
            }
        }
        let imm = self
            .builder
            .func
            .dfg
            .immediates
            .push(ir::ConstantData::from(&mask[..]));
        let ab = self
            .builder
            .ins()
            .bitcast(ir::types::I8X16, BITCAST_FLAGS, a);
        let bb = self
            .builder
            .ins()
            .bitcast(ir::types::I8X16, BITCAST_FLAGS, b);
        let shuf = self.builder.ins().shuffle(ab, bb, imm);
        self.builder
            .ins()
            .bitcast(ir::types::F32X4, BITCAST_FLAGS, shuf)
    }

    /// Loads a `vec2`/`vec3`/`vec4`/`quat` into an `F32X4` register with zero unused-lane garbage.
    ///
    /// - `vec4`/`quat`: full 16 B `F32X4` load.
    /// - `vec3`: strictly `8 B + 4 B` (`F64` + `F32`) — zero tail overread past 12 bytes.
    /// - `vec2`: strictly `8 B` (`F64`).
    pub(crate) fn load_f32x4(&mut self, ptr: Value, ty: &MirType) -> Value {
        match ty {
            MirType::Vec4 | MirType::Quat => self.load(ir::types::F32X4, ptr, 0),
            MirType::Vec3 => {
                let lo64 = self.load(ir::types::F64, ptr, 0);
                let z = self.load(ir::types::F32, ptr, 8);
                let v64 = self.builder.ins().scalar_to_vector(ir::types::F64X2, lo64);
                let v32 = self
                    .builder
                    .ins()
                    .bitcast(ir::types::F32X4, BITCAST_FLAGS, v64);
                self.builder.ins().insertlane(v32, z, 2)
            }
            MirType::Vec2 => {
                let lo64 = self.load(ir::types::F64, ptr, 0);
                let v64 = self.builder.ins().scalar_to_vector(ir::types::F64X2, lo64);
                self.builder
                    .ins()
                    .bitcast(ir::types::F32X4, BITCAST_FLAGS, v64)
            }
            _ => self.zero_f32x4(),
        }
    }

    /// Stores an `F32X4` register to `dst` honoring exact component byte widths.
    ///
    /// - `vec4`/`quat`: full 16 B `F32X4` store.
    /// - `vec3`: strictly `8 B + 4 B` (`F64` + `F32`) — zero adjacent-field clobbers past 12 bytes.
    /// - `vec2`: strictly `8 B` (`F64`).
    pub(crate) fn store_f32x4_to_mem(&mut self, dst: Value, ty: &MirType, vec_val: Value) {
        match ty {
            MirType::Vec4 | MirType::Quat => self.store(vec_val, dst, 0),
            MirType::Vec3 => {
                let as_f64x2 = self
                    .builder
                    .ins()
                    .bitcast(ir::types::F64X2, BITCAST_FLAGS, vec_val);
                let lo64 = self.builder.ins().extractlane(as_f64x2, 0);
                let z = self.builder.ins().extractlane(vec_val, 2);
                self.store(lo64, dst, 0);
                self.store(z, dst, 8);
            }
            MirType::Vec2 => {
                let as_f64x2 = self
                    .builder
                    .ins()
                    .bitcast(ir::types::F64X2, BITCAST_FLAGS, vec_val);
                let lo64 = self.builder.ins().extractlane(as_f64x2, 0);
                self.store(lo64, dst, 0);
            }
            _ => {}
        }
    }

    /// Allocates a stack vector/quaternion buffer matching `ty.layout()` and stores `vec_val`.
    pub(crate) fn alloc_and_store_f32x4(&mut self, ty: &MirType, vec_val: Value) -> Value {
        let (sz, al) = ty.layout();
        let dst = self.alloc_stack_buf(sz, al);
        self.store_f32x4_to_mem(dst, ty, vec_val);
        dst
    }

    /// Loads `f32` lane `lane` (`0..=15`) from a vector/quaternion/matrix pointer.
    pub(crate) fn load_f32_lane(&mut self, ptr: Value, lane: i32) -> Value {
        self.load(ir::types::F32, ptr, lane * 4)
    }

    /// Stores an `f32` value into lane `lane` at `ptr + lane * 4`.
    pub(crate) fn store_f32_lane(&mut self, val: Value, ptr: Value, lane: i32) {
        self.store(val, ptr, lane * 4);
    }

    /// Evaluates a `vec2`/`vec3`/`vec4`/`quat` expression directly into an `F32X4` SSA register
    /// without allocating intermediate stack slots for nested arithmetic or swizzles.
    pub(crate) fn eval_vec_simd(&mut self, expr: &MirExpr) -> Result<Value, KratuError> {
        match expr {
            MirExpr::Literal(MirConst::Vec2([x, y])) => Ok(self.f32x4_const([*x, *y, 0.0, 0.0])),
            MirExpr::Literal(MirConst::Vec3([x, y, z])) => Ok(self.f32x4_const([*x, *y, *z, 0.0])),
            MirExpr::Literal(MirConst::Vec4(a) | MirConst::Quat(a)) => Ok(self.f32x4_const(*a)),
            MirExpr::ConstructVec { elems, .. } => {
                if elems.len() <= 4
                    && elems
                        .iter()
                        .all(|e| matches!(e, MirExpr::Literal(MirConst::F32(_))))
                {
                    let mut vals = [0.0f32; 4];
                    for (i, e) in elems.iter().enumerate() {
                        if let MirExpr::Literal(MirConst::F32(f)) = e {
                            vals[i] = *f;
                        }
                    }
                    return Ok(self.f32x4_const(vals));
                }
                let mut acc = self.zero_f32x4();
                for (i, e) in elems.iter().take(4).enumerate() {
                    let v = self.eval_expr(e)?;
                    acc = self.builder.ins().insertlane(acc, v, i as u8);
                }
                Ok(acc)
            }
            MirExpr::Swizzle { base, indices, .. } => {
                let bv = self.eval_vec_simd(base)?;
                let zero = self.zero_f32x4();
                let mask = [
                    indices.first().copied().unwrap_or(4),
                    indices.get(1).copied().unwrap_or(4),
                    indices.get(2).copied().unwrap_or(4),
                    indices.get(3).copied().unwrap_or(4),
                ];
                Ok(self.shuffle_f32x4(bv, zero, mask))
            }
            MirExpr::Unary {
                op: UnaryOp::Neg,
                expr,
                ..
            } => {
                let v = self.eval_vec_simd(expr)?;
                Ok(self.builder.ins().fneg(v))
            }
            MirExpr::Binary { op, lhs, rhs, .. } => {
                let (lty, rty) = (lhs.ty(), rhs.ty());
                if *op == BinOp::Mul {
                    match (&lty, &rty) {
                        (MirType::Quat, MirType::Quat) => {
                            let (q1, q2) = (self.eval_vec_simd(lhs)?, self.eval_vec_simd(rhs)?);
                            return Ok(self.emit_quat_mul_simd(q1, q2));
                        }
                        (MirType::Quat, MirType::Vec3) => {
                            let (q, v) = (self.eval_vec_simd(lhs)?, self.eval_vec_simd(rhs)?);
                            return Ok(self.emit_quat_mul_vec3_simd(q, v));
                        }
                        (MirType::Mat4, MirType::Vec4) => {
                            let (m, v) = (self.eval_expr(lhs)?, self.eval_vec_simd(rhs)?);
                            return Ok(self.emit_mat4_mul_vec4_simd(m, v));
                        }
                        _ => {}
                    }
                }
                self.eval_vec_binary_simd(*op, lhs, rhs)
            }
            MirExpr::MathIntrinsic { kind, args, ty } => {
                self.eval_vec_intrinsic_simd(*kind, args, ty)
            }
            MirExpr::GlobalTransformMethod { expr, kind } => {
                let gt_ptr = self.eval_expr(expr)?;
                let off = match kind {
                    GlobalTransformMethodKind::Right => 0,
                    GlobalTransformMethodKind::Up => 16,
                    GlobalTransformMethodKind::Forward => 32,
                    GlobalTransformMethodKind::Translation => 48,
                };
                let src = self.ptr_add(gt_ptr, i64::from(off));
                let v = self.load_f32x4(src, &MirType::Vec3);
                Ok(if *kind == GlobalTransformMethodKind::Forward {
                    self.builder.ins().fneg(v)
                } else {
                    v
                })
            }
            MirExpr::Local { name, .. } => {
                if let Some(LocalBinding::SimdVec { var, .. }) = self.locals.get(name) {
                    Ok(self.builder.use_var(*var))
                } else {
                    let ptr = self.eval_expr(expr)?;
                    Ok(self.load_f32x4(ptr, &expr.ty()))
                }
            }
            MirExpr::ExternFnCall { symbol, args, .. }
                if symbol == HOST_QUAT_FROM_EULER_SYM && args.len() == 1 =>
            {
                let euler = self.eval_vec_simd(&args[0])?;
                Ok(self.emit_quat_from_euler_simd(euler))
            }
            _ => {
                let ptr = self.eval_expr(expr)?;
                Ok(self.load_f32x4(ptr, &expr.ty()))
            }
        }
    }

    /// Applies a binary operator (`+`, `-`, `*`, `/`) in `F32X4` given a preloaded `lv_simd`
    /// register and an unevaluated `rhs` expression (used by compound assignments `+=`, etc.).
    pub(crate) fn apply_vec_binary_rhs_simd(
        &mut self,
        op: BinOp,
        lv_simd: Value,
        rty: &MirType,
        rhs: &MirExpr,
    ) -> Result<Value, KratuError> {
        let rv_simd = if vec_lanes(rty).is_some() {
            self.eval_vec_simd(rhs)?
        } else {
            let rs = self.eval_expr(rhs)?;
            self.splat_f32x4(rs)
        };
        self.apply_f32x4_binop(op, lv_simd, rv_simd)
    }

    /// Evaluates a vector/scalar binary arithmetic op directly in `F32X4` registers.
    fn eval_vec_binary_simd(
        &mut self,
        op: BinOp,
        lhs: &MirExpr,
        rhs: &MirExpr,
    ) -> Result<Value, KratuError> {
        let (lty, rty) = (lhs.ty(), rhs.ty());
        let lv_simd = if vec_lanes(&lty).is_some() {
            self.eval_vec_simd(lhs)?
        } else {
            let ls = self.eval_expr(lhs)?;
            self.splat_f32x4(ls)
        };
        self.apply_vec_binary_rhs_simd(op, lv_simd, &rty, rhs)
    }

    fn apply_f32x4_binop(&mut self, op: BinOp, lv: Value, rv: Value) -> Result<Value, KratuError> {
        Ok(match op {
            BinOp::Add => self.builder.ins().fadd(lv, rv),
            BinOp::Sub => self.builder.ins().fsub(lv, rv),
            BinOp::Mul => self.builder.ins().fmul(lv, rv),
            BinOp::Div => self.builder.ins().fdiv(lv, rv),
            _ => return Err(KratuError::Codegen(format!("invalid vec binop {op:?}"))),
        })
    }

    fn eval_vec_intrinsic_simd(
        &mut self,
        kind: IntrinsicKind,
        args: &[MirExpr],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        match kind {
            IntrinsicKind::Abs => {
                let v = self.eval_vec_simd(&args[0])?;
                Ok(self.builder.ins().fabs(v))
            }
            IntrinsicKind::Min | IntrinsicKind::Max => {
                let (a, b) = (self.eval_vec_simd(&args[0])?, self.eval_vec_simd(&args[1])?);
                Ok(if kind == IntrinsicKind::Min {
                    self.builder.ins().fmin(a, b)
                } else {
                    self.builder.ins().fmax(a, b)
                })
            }
            IntrinsicKind::Clamp => {
                let (x, lo, hi) = (
                    self.eval_vec_simd(&args[0])?,
                    self.eval_vec_simd(&args[1])?,
                    self.eval_vec_simd(&args[2])?,
                );
                let m = self.builder.ins().fmax(x, lo);
                Ok(self.builder.ins().fmin(m, hi))
            }
            IntrinsicKind::Mix => {
                let (a, b) = (self.eval_vec_simd(&args[0])?, self.eval_vec_simd(&args[1])?);
                let t = if vec_lanes(&args[2].ty()).is_some() {
                    self.eval_vec_simd(&args[2])?
                } else {
                    let ts = self.eval_expr(&args[2])?;
                    self.splat_f32x4(ts)
                };
                let d = self.builder.ins().fsub(b, a);
                Ok(self.fma_or_mul_add(d, t, a))
            }
            IntrinsicKind::Cross => {
                let (a, b) = (self.eval_vec_simd(&args[0])?, self.eval_vec_simd(&args[1])?);
                Ok(self.cross3_simd(a, b))
            }
            IntrinsicKind::Normalize => {
                let lanes = vec_lanes(ty).unwrap_or(3);
                let v = self.eval_vec_simd(&args[0])?;
                Ok(self.emit_normalize_simd(v, lanes))
            }
            _ => Err(KratuError::Codegen(format!(
                "invalid vector intrinsic {kind:?}"
            ))),
        }
    }

    /// Returns `eq` unchanged for `BinOp::Eq`, or `!eq` for `BinOp::Ne`.
    fn maybe_negate_eq(&mut self, op: BinOp, eq: Value) -> Value {
        if op == BinOp::Eq {
            eq
        } else {
            self.bool_not(eq)
        }
    }

    // --- Core Expression Evaluation ---

    /// Evaluates a [`MirExpr`] into either a Cranelift scalar register `Value` or a stack/ECS
    /// memory address (`ptr_ty`) for aggregate types.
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
                if matches!(ty, MirType::OpaqueResource(_)) {
                    if let Some(&cached) = self.opaque_res_ptrs.get(res_idx) {
                        Ok(cached)
                    } else {
                        self.call_res_ptr(*res_idx, false)
                    }
                } else {
                    let ptr = self.call_res_ptr(*res_idx, false)?;
                    self.safe_load_or_zero(ptr, ty)
                }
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
                if indices.len() == 1 {
                    if let MirExpr::Local { name, .. } = base.as_ref()
                        && let Some(LocalBinding::SimdVec { var, .. }) = self.locals.get(name)
                    {
                        let bv = self.builder.use_var(*var);
                        return Ok(self.builder.ins().extractlane(bv, indices[0]));
                    }
                    if matches!(
                        base.as_ref(),
                        MirExpr::Local { .. }
                            | MirExpr::QueryColRead {
                                is_opt: false,
                                sparse: false,
                                ..
                            }
                            | MirExpr::Field { .. }
                            | MirExpr::Index { .. }
                            | MirExpr::ResRead { .. }
                            | MirExpr::EventPayload(_)
                    ) {
                        let bp = self.eval_expr(base)?;
                        Ok(self.load_f32_lane(bp, i32::from(indices[0])))
                    } else {
                        let bv = self.eval_vec_simd(base)?;
                        Ok(self.builder.ins().extractlane(bv, indices[0]))
                    }
                } else {
                    let v = self.eval_vec_simd(expr)?;
                    Ok(self.alloc_and_store_f32x4(ty, v))
                }
            }
            MirExpr::Unary { op, expr, ty } => self.eval_unary(*op, expr, ty),
            MirExpr::Binary { op, lhs, rhs, ty } => self.eval_binary(*op, lhs, rhs, ty),
            MirExpr::Cast { expr, from, to } => self.eval_cast(expr, from, to),
            MirExpr::ConstructVec { ty, .. } => {
                let v = self.eval_vec_simd(expr)?;
                Ok(self.alloc_and_store_f32x4(ty, v))
            }
            MirExpr::ConstructMat { elems } => self.eval_f32_construct(64, 16, elems),
            MirExpr::ConstructArray {
                elem_ty,
                elems,
                repeat,
            } => self.eval_construct_array(elem_ty, elems, *repeat),
            MirExpr::ConstructTuple { elems, ty } => self.eval_construct_tuple(elems, ty),
            MirExpr::ConstructStruct {
                ty,
                default_bytes,
                field_writes,
            } => {
                let (sz, al) = ty.layout();
                let dst = self.alloc_stack_buf(sz, al);
                self.init_bytes_into(dst, sz, default_bytes)?;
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
                    OptionLayout::TaggedEnumNiche { size, align } => {
                        let dst = self.alloc_stack_buf(size, align);
                        self.eval_into_mem(expr, dst, Some(inner_ty))?;
                        Ok(dst)
                    }
                }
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
                let dst = self.alloc_stack_buf(sz, al);
                if default_bytes.is_empty() {
                    self.mem_zero(dst, sz)?;
                    let disc = self.i8(i64::from(*discriminant));
                    self.store(disc, dst, 0);
                } else {
                    self.init_bytes_into(dst, sz, default_bytes)?;
                }
                for (off, ex) in field_writes {
                    let fptr = self.ptr_add(dst, i64::from(*off));
                    let fty = ex.ty();
                    self.eval_into_mem(ex, fptr, Some(&fty))?;
                }
                Ok(dst)
            }
            MirExpr::FrameTimeWrappedSecs { res_idx, period } => {
                let ptr = self.call_res_ptr(*res_idx, false)?;
                let p_f32 = self.eval_expr(period)?;
                let p_f64 = self.builder.ins().fpromote(ir::types::F64, p_f32);
                let non_null = self.is_non_null(ptr);
                let zero_f64 = self.builder.ins().f64const(0.0);
                let inf_f64 = self.builder.ins().f64const(f64::INFINITY);
                let gt_zero = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThan, p_f64, zero_f64);
                let lt_inf = self.builder.ins().fcmp(FloatCC::LessThan, p_f64, inf_f64);
                let valid_p = self.builder.ins().band(gt_zero, lt_inf);
                let ok = self.builder.ins().band(non_null, valid_p);
                Ok(self.emit_branch(
                    ok,
                    ir::types::F32,
                    |ctx| {
                        let elapsed = ctx.load(ir::types::F64, ptr, 8);
                        let q = ctx.builder.ins().fdiv(elapsed, p_f64);
                        let fl = ctx.builder.ins().floor(q);
                        let prod = ctx.builder.ins().fmul(fl, p_f64);
                        let rem = ctx.builder.ins().fsub(elapsed, prod);
                        ctx.builder.ins().fdemote(ir::types::F32, rem)
                    },
                    |ctx| ctx.builder.ins().f32const(0.0),
                ))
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
                param_modes,
                ret,
                args,
                ..
            } => self.eval_extern_call(symbol, params, param_modes, ret, args),
            MirExpr::HelperFnCall { name, args, ret } => self.eval_helper_call(name, args, ret),
            MirExpr::InputMethod {
                res_idx,
                kind,
                code,
            } => self.eval_input_method(*res_idx, *kind, *code),
            MirExpr::GlobalTransformMethod { .. } => {
                // `glam::Affine3A` (64 B): Right (+0), Up (+16), Back (+32; Forward = -Back), Translation (+48).
                let v = self.eval_vec_simd(expr)?;
                Ok(self.alloc_and_store_f32x4(&MirType::Vec3, v))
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

    /// Lowers `[e0, e1, ...]` or `[val; N]` directly into destination memory `dst`.
    fn eval_construct_array_into(
        &mut self,
        dst: Value,
        elem_ty: &MirType,
        elems: &[MirExpr],
        repeat: Option<u32>,
    ) -> Result<(), KratuError> {
        let count = repeat.unwrap_or(elems.len() as u32);
        let (esz, _) = elem_ty.layout();
        let total = esz.saturating_mul(count);
        if let Some(rep) = repeat {
            if let Some(first) = elems.first() {
                if esz > 0 && rep > 0 {
                    let v = self.eval_expr_for_type(first, elem_ty)?;
                    if rep <= 8 {
                        for i in 0..rep {
                            let p = self.ptr_add(dst, i64::from(i.saturating_mul(esz)));
                            self.store_val_into(p, elem_ty, v)?;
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
                } else {
                    let _ = self.eval_expr_for_type(first, elem_ty)?;
                }
            } else if total > 0 {
                self.mem_zero(dst, total)?;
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
        Ok(())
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
        self.eval_construct_array_into(dst, elem_ty, elems, repeat)?;
        Ok(dst)
    }

    fn eval_construct_tuple(
        &mut self,
        elems: &[MirExpr],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        let MirType::Tuple(elem_tys) = ty else {
            return Ok(self.i8(0));
        };
        let (sz, al, offsets) = MirType::tuple_layout(elem_tys);
        let dst = self.alloc_stack_buf(sz, al);
        if sz > 0 {
            emit_mem_zero(&mut self.builder, self.ptr_ty, dst, sz);
        }
        for (i, e) in elems.iter().enumerate() {
            let ety = elem_tys.get(i).cloned().unwrap_or_else(|| e.ty());
            if ety == MirType::Unit {
                let _ = self.eval_expr(e)?;
            } else if let Some(&off) = offsets.get(i) {
                let ep = self.ptr_add(dst, i64::from(off));
                self.eval_into_mem(e, ep, Some(&ety))?;
            }
        }
        Ok(dst)
    }

    /// Evaluates `expr`, widening/materializing string literals to `expected_ty`'s
    /// `InlineStr<cap>` capacity when `expected_ty` is `MirType::InlineStr(cap)`.
    pub(crate) fn eval_expr_for_type(
        &mut self,
        expr: &MirExpr,
        expected_ty: &MirType,
    ) -> Result<Value, KratuError> {
        if let MirType::InlineStr(dst_cap) = expected_ty {
            if let MirExpr::Literal(MirConst::Str(s)) = expr {
                let dst = self.alloc_stack_buf(4 + *dst_cap, 4);
                self.write_str_literal_to_inline(dst, s, *dst_cap)?;
                return Ok(dst);
            }
            let val = self.eval_expr(expr)?;
            if let MirType::InlineStr(src_cap) = expr.ty()
                && src_cap != *dst_cap
            {
                let dst = self.alloc_stack_buf(4 + *dst_cap, 4);
                self.copy_inline_str(dst, *dst_cap, val, src_cap)?;
                return Ok(dst);
            }
            return Ok(val);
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
            return self
                .eval_query_col_as_option(*query_idx, *term_idx, *col_idx, *sparse, inner_ty);
        }
        self.eval_expr(expr)
    }

    /// Evaluates `expr` directly into destination memory `dst`, widening `InlineStr` when needed
    /// and storing `vec2`/`vec3`/`vec4`/`quat` directly from `F32X4` without stack spills.
    pub(crate) fn eval_into_mem(
        &mut self,
        expr: &MirExpr,
        dst: Value,
        expected_ty: Option<&MirType>,
    ) -> Result<(), KratuError> {
        if let Some(MirType::Option(inner_ty)) = expected_ty
            && let MirExpr::QueryColRead {
                query_idx,
                term_idx,
                col_idx,
                is_opt: true,
                sparse,
                ..
            } = expr
        {
            let opt_val =
                self.eval_query_col_as_option(*query_idx, *term_idx, *col_idx, *sparse, inner_ty)?;
            store_val_to_mem(
                &mut self.builder,
                self.ptr_ty,
                dst,
                &MirType::Option(inner_ty.clone()),
                opt_val,
            );
            return Ok(());
        }
        if let MirExpr::Literal(MirConst::Str(s)) = expr
            && let Some(MirType::InlineStr(cap)) = expected_ty
        {
            self.write_str_literal_to_inline(dst, s, *cap)?;
            return Ok(());
        }
        match expr {
            MirExpr::ConstructArray {
                elem_ty,
                elems,
                repeat,
            } => {
                self.eval_construct_array_into(dst, elem_ty, elems, *repeat)?;
                return Ok(());
            }
            MirExpr::ConstructStruct {
                ty,
                default_bytes,
                field_writes,
            } => {
                let (sz, _) = ty.layout();
                self.init_bytes_into(dst, sz, default_bytes)?;
                for (off, ex) in field_writes {
                    let target_ty = field_type_at_offset(ty, *off);
                    let fptr = self.ptr_add(dst, i64::from(*off));
                    self.eval_into_mem(ex, fptr, target_ty.as_ref())?;
                }
                return Ok(());
            }
            MirExpr::TaggedEnumLit {
                ty,
                size,
                discriminant,
                default_bytes,
                field_writes,
                ..
            } => {
                let (sz, _) = ty.layout();
                let sz = sz.max(*size);
                if default_bytes.is_empty() {
                    self.mem_zero(dst, sz)?;
                    let disc = self.i8(i64::from(*discriminant));
                    self.store(disc, dst, 0);
                } else {
                    self.init_bytes_into(dst, sz, default_bytes)?;
                }
                for (off, ex) in field_writes {
                    let fptr = self.ptr_add(dst, i64::from(*off));
                    let fty = ex.ty();
                    self.eval_into_mem(ex, fptr, Some(&fty))?;
                }
                return Ok(());
            }
            _ => {}
        }
        let ty = expr.ty();
        if let MirExpr::ConstructVec { elems, .. } = expr
            && let Some(lanes) = vec_lanes(&ty)
            && !elems
                .iter()
                .all(|e| matches!(e, MirExpr::Literal(MirConst::F32(_))))
        {
            for (i, e) in elems.iter().take(lanes as usize).enumerate() {
                let v = self.eval_expr(e)?;
                self.store_f32_lane(v, dst, i as i32);
            }
            return Ok(());
        }
        if vec_lanes(&ty).is_some() {
            let v = self.eval_vec_simd(expr)?;
            self.store_f32x4_to_mem(dst, &ty, v);
            return Ok(());
        }
        let val = self.eval_expr(expr)?;
        if let (Some(MirType::InlineStr(dst_cap)), MirType::InlineStr(src_cap)) = (expected_ty, &ty)
            && dst_cap != src_cap
        {
            self.copy_inline_str(dst, *dst_cap, val, *src_cap)?;
            return Ok(());
        }
        self.store_val_into(dst, &ty, val)
    }

    /// Zero-pads `dst` (`4 + dst_cap` bytes) and copies `min(src.len, dst_cap, src_cap)` bytes.
    pub(crate) fn copy_inline_str(
        &mut self,
        dst: Value,
        dst_cap: u32,
        src: Value,
        src_cap: u32,
    ) -> Result<(), KratuError> {
        self.mem_zero(dst, 4 + dst_cap)?;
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
        Ok(())
    }

    /// Writes a UTF-8 literal into `InlineStr<cap>` at `dst`, clamping on a char boundary.
    pub(crate) fn write_str_literal_to_inline(
        &mut self,
        dst: Value,
        s: &str,
        cap: u32,
    ) -> Result<(), KratuError> {
        let mut end = s.len().min(cap as usize);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        if end == 0 {
            return self.mem_zero(dst, 4 + cap);
        }
        let len_c = self.i32(end as i64);
        self.store(len_c, dst, 0);
        let (src, _) = self.intern_str_ptr_len(&s[..end]);
        let dp = self.ptr_add(dst, 4);
        self.mem_copy(dp, src, end as u32)?;
        let tail_len = cap.saturating_sub(end as u32);
        if tail_len > 0 {
            let tail_p = self.ptr_add(dst, 4 + end as i64);
            self.mem_zero(tail_p, tail_len)?;
        }
        Ok(())
    }

    /// Copies a POD struct/component's `default_bytes` image from `__kalpa_defaults` into `dst`
    /// and zero-fills any remaining tail bytes up to `size`.
    pub(crate) fn init_bytes_into(
        &mut self,
        dst: Value,
        size: u32,
        default_bytes: &[u8],
    ) -> Result<(), KratuError> {
        if size == 0 {
            return Ok(());
        }
        if default_bytes.is_empty() || default_bytes.iter().all(|&b| b == 0) {
            return self.mem_zero(dst, size);
        }
        let copy_len = (default_bytes.len() as u32).min(size);
        if let (Some(dgv), Some(&doff)) = (
            self.defaults_gv,
            self.data.default_slices.get(default_bytes),
        ) {
            let dbase = self.builder.ins().symbol_value(self.ptr_ty, dgv);
            let src = self.ptr_add(dbase, i64::from(doff));
            self.mem_copy(dst, src, copy_len)?;
        } else {
            for (i, &b) in default_bytes[..copy_len as usize].iter().enumerate() {
                let bv = self.i8(i64::from(b));
                self.store(bv, dst, i as i32);
            }
        }
        if copy_len < size {
            let tail = self.ptr_add(dst, i64::from(copy_len));
            self.mem_zero(tail, size - copy_len)?;
        }
        Ok(())
    }

    /// Evaluates a constant [`MirConst`] (stack-allocating vector/matrix/string literals).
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
            MirConst::EntityPlaceholder => self.i64(0),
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
                self.write_str_literal_to_inline(dst, s, cap)?;
                dst
            }
        })
    }

    fn alloc_f32_array(&mut self, arr: &[f32], align: u32) -> Value {
        let dst = self.alloc_stack_buf((arr.len() * 4) as u32, align);
        match arr.len() {
            2 => {
                let v = self.f32x4_const([arr[0], arr[1], 0.0, 0.0]);
                self.store_f32x4_to_mem(dst, &MirType::Vec2, v);
            }
            3 => {
                let v = self.f32x4_const([arr[0], arr[1], arr[2], 0.0]);
                self.store_f32x4_to_mem(dst, &MirType::Vec3, v);
            }
            4 => {
                let v = self.f32x4_const([arr[0], arr[1], arr[2], arr[3]]);
                self.store(v, dst, 0);
            }
            16 => {
                for col in 0..4 {
                    let b = col * 4;
                    let v = self.f32x4_const([arr[b], arr[b + 1], arr[b + 2], arr[b + 3]]);
                    self.store(v, dst, (col * 16) as i32);
                }
            }
            _ => {
                for (i, &f) in arr.iter().enumerate() {
                    let fv = self.builder.ins().f32const(f);
                    self.store_f32_lane(fv, dst, i as i32);
                }
            }
        }
        dst
    }

    /// Produces a zero-initialized SSA scalar or stack buffer for fallback branches.
    pub(crate) fn zero_val(&mut self, ty: &MirType) -> Value {
        if let Some(cty) = clif_scalar_type(ty) {
            match cty {
                ir::types::F32 => self.builder.ins().f32const(0.0),
                ir::types::F64 => self.builder.ins().f64const(0.0),
                _ => self.builder.ins().iconst(cty, 0),
            }
        } else if *ty == MirType::Unit {
            self.i8(0)
        } else if matches!(ty, MirType::OpaqueResource(_)) {
            self.ptr_const(0)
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

    /// Materializes an optional query column (`QueryColRead { is_opt: true }`) as an `Option<T>` value.
    pub(crate) fn eval_query_col_as_option(
        &mut self,
        query_idx: u32,
        term_idx: u32,
        col_idx: u32,
        sparse: bool,
        inner_ty: &MirType,
    ) -> Result<Value, KratuError> {
        let is_some = self.read_query_opt_is_some(query_idx, term_idx, col_idx, sparse)?;
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche | OptionLayout::EnumNiche => {
                let res_ty = clif_scalar_type(inner_ty).unwrap_or(self.ptr_ty);
                self.emit_branch_res(
                    is_some,
                    res_ty,
                    |ctx| ctx.read_query_col(query_idx, term_idx, col_idx, true, sparse, inner_ty),
                    |ctx| ctx.eval_option_none(inner_ty),
                )
            }
            OptionLayout::BoolNiche => self.emit_branch_res(
                is_some,
                ir::types::I8,
                |ctx| {
                    let v =
                        ctx.read_query_col(query_idx, term_idx, col_idx, true, sparse, inner_ty)?;
                    let one = ctx.i8(1);
                    Ok(ctx.builder.ins().band(v, one))
                },
                |ctx| ctx.eval_option_none(inner_ty),
            ),
            OptionLayout::PodTag {
                size,
                align,
                value_offset,
            } => {
                let dst = self.alloc_stack_buf(size, align);
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                self.emit_if_res(is_some, |ctx| {
                    let one = ctx.i8(1);
                    ctx.store(one, dst, 0);
                    let val =
                        ctx.read_query_col(query_idx, term_idx, col_idx, true, sparse, inner_ty)?;
                    let vp = ctx.ptr_add(dst, i64::from(value_offset));
                    store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, vp, inner_ty, val);
                    Ok::<(), KratuError>(())
                })?;
                Ok(dst)
            }
            OptionLayout::TaggedEnumNiche { size, align } => {
                let dst = self.alloc_stack_buf(size, align);
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                let ff = self.i8(255);
                self.store(ff, dst, 0);
                self.emit_if_res(is_some, |ctx| {
                    let val =
                        ctx.read_query_col(query_idx, term_idx, col_idx, true, sparse, inner_ty)?;
                    store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, dst, inner_ty, val);
                    Ok::<(), KratuError>(())
                })?;
                Ok(dst)
            }
        }
    }

    /// Materializes `None` for any [`OptionLayout`] (`0` / `2` / `255` / zeroed `PodTag`).
    fn eval_option_none(&mut self, inner_ty: &MirType) -> Result<Value, KratuError> {
        Ok(match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche => self.i64(0),
            OptionLayout::BoolNiche => self.i8(2),
            OptionLayout::EnumNiche => self.i8(255),
            OptionLayout::TaggedEnumNiche { size, align } => {
                let dst = self.alloc_stack_buf(size, align);
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                let ff = self.i8(255);
                self.store(ff, dst, 0);
                dst
            }
            OptionLayout::PodTag { size, align, .. } => {
                let dst = self.alloc_stack_buf(size, align);
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                dst
            }
        })
    }

    /// Writes the explicit `None` representation (`0`, `2`, `255`, or zeroed `PodTag`) at `dst`.
    pub(crate) fn store_option_none(&mut self, dst: Value, inner_ty: &MirType) {
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche => {
                let z = self.i64(0);
                self.store(z, dst, 0);
            }
            OptionLayout::BoolNiche => {
                let two = self.i8(2);
                self.store(two, dst, 0);
            }
            OptionLayout::EnumNiche => {
                let ff = self.i8(255);
                self.store(ff, dst, 0);
            }
            OptionLayout::TaggedEnumNiche { size, .. } => {
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
                let ff = self.i8(255);
                self.store(ff, dst, 0);
            }
            OptionLayout::PodTag { size, .. } => {
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, size);
            }
        }
    }

    /// Returns a `bool` (`I8` `0`/`1`) indicating whether `opt_val` holds `Some(...)`.
    pub(crate) fn option_is_some_val(&mut self, inner_ty: &MirType, opt_val: Value) -> Value {
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche => self.builder.ins().icmp_imm_u(IntCC::NotEqual, opt_val, 0),
            OptionLayout::BoolNiche => self.builder.ins().icmp_imm_u(IntCC::NotEqual, opt_val, 2),
            OptionLayout::EnumNiche => self.builder.ins().icmp_imm_u(IntCC::NotEqual, opt_val, 255),
            OptionLayout::TaggedEnumNiche { .. } => {
                let flag = self.load(ir::types::I8, opt_val, 0);
                self.builder.ins().icmp_imm_u(IntCC::NotEqual, flag, 255)
            }
            OptionLayout::PodTag { .. } => {
                let flag = self.load(ir::types::I8, opt_val, 0);
                self.builder.ins().icmp_imm_u(IntCC::NotEqual, flag, 0)
            }
        }
    }

    /// Extracts the inner payload from an `Option<T>` known to be `Some(...)`.
    pub(crate) fn option_unwrap_val(&mut self, inner_ty: &MirType, opt_val: Value) -> Value {
        match MirType::option_niche_layout(inner_ty) {
            OptionLayout::EntityNiche
            | OptionLayout::BoolNiche
            | OptionLayout::EnumNiche
            | OptionLayout::TaggedEnumNiche { .. } => opt_val,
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
        if let MirExpr::QueryColRead {
            query_idx,
            term_idx,
            col_idx,
            is_opt: true,
            sparse,
            ty,
        } = expr
        {
            let is_some = self.read_query_opt_is_some(*query_idx, *term_idx, *col_idx, *sparse)?;
            return match kind {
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
                        |ctx| {
                            ctx.read_query_col(*query_idx, *term_idx, *col_idx, true, *sparse, ty)
                        },
                        |ctx| ctx.eval_expr_for_type(def_expr, inner_ty),
                    )
                }
            };
        }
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
        match op {
            UnaryOp::Neg => {
                if ty.is_float() {
                    let v = self.eval_expr(expr)?;
                    Ok(self.builder.ins().fneg(v))
                } else if ty.is_int() {
                    let v = self.eval_expr(expr)?;
                    Ok(self.builder.ins().ineg(v))
                } else if vec_lanes(ty).is_some() {
                    let v = self.eval_vec_simd(expr)?;
                    let neg = self.builder.ins().fneg(v);
                    Ok(self.alloc_and_store_f32x4(ty, neg))
                } else {
                    Err(KratuError::Codegen(format!("unsupported Neg on {ty:?}")))
                }
            }
            UnaryOp::Not => {
                let v = self.eval_expr(expr)?;
                Ok(self.bool_not(v))
            }
            UnaryOp::BitNot => {
                let v = self.eval_expr(expr)?;
                Ok(self.builder.ins().bnot(v))
            }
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
                        let (q1, q2) = (self.eval_vec_simd(lhs)?, self.eval_vec_simd(rhs)?);
                        let res = self.emit_quat_mul_simd(q1, q2);
                        return Ok(self.alloc_and_store_f32x4(ty, res));
                    }
                    (MirType::Quat, MirType::Vec3) => {
                        let (q, v) = (self.eval_vec_simd(lhs)?, self.eval_vec_simd(rhs)?);
                        let res = self.emit_quat_mul_vec3_simd(q, v);
                        return Ok(self.alloc_and_store_f32x4(ty, res));
                    }
                    (MirType::Mat4, MirType::Vec4) => {
                        let (m, v) = (self.eval_expr(lhs)?, self.eval_vec_simd(rhs)?);
                        let res = self.emit_mat4_mul_vec4_simd(m, v);
                        return Ok(self.alloc_and_store_f32x4(ty, res));
                    }
                    _ => {}
                }
            }
            let res = self.eval_vec_binary_simd(op, lhs, rhs)?;
            return Ok(self.alloc_and_store_f32x4(ty, res));
        }
        if matches!(op, BinOp::Eq | BinOp::Ne)
            && let Some(lanes) = vec_lanes(&lty).or_else(|| vec_lanes(&rty))
        {
            let (lv, rv) = (self.eval_vec_simd(lhs)?, self.eval_vec_simd(rhs)?);
            return Ok(self.emit_vec_eq_simd(op, lv, rv, lanes));
        }
        if op == BinOp::Mul && *ty == MirType::F32 {
            let pair = match (lhs, rhs) {
                (other, MirExpr::Literal(MirConst::F32(c)))
                | (MirExpr::Literal(MirConst::F32(c)), other) => Some((other, *c)),
                _ => None,
            };
            if let Some((other, c)) = pair {
                let ov = self.eval_expr_for_type(other, &MirType::F32)?;
                let bits = c.to_bits();
                if let Some(blk) = self.builder.current_block() {
                    if let Some(&(_, _, _, cached)) = self
                        .f32_mul_const_cache
                        .iter()
                        .find(|&&(b, v, k, _)| b == blk && v == ov && k == bits)
                    {
                        return Ok(cached);
                    }
                    let cv = self.builder.ins().f32const(c);
                    let prod = self.builder.ins().fmul(ov, cv);
                    self.f32_mul_const_cache.push((blk, ov, bits, prod));
                    return Ok(prod);
                }
            }
        }
        let (lv, rv) = (
            self.eval_expr_for_type(lhs, &lty)?,
            self.eval_expr_for_type(rhs, &rty)?,
        );
        self.apply_binary_vals(op, &lty, lv, &rty, rv, ty)
    }

    /// Applies a binary operator to already-evaluated operand `Value`s (shared by `eval_binary`
    /// and compound assignment `+=`, `-=`, etc.).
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
                (MirType::Quat, MirType::Quat) => {
                    let (q1, q2) = (self.load_f32x4(lv, lty), self.load_f32x4(rv, rty));
                    let res = self.emit_quat_mul_simd(q1, q2);
                    return Ok(self.alloc_and_store_f32x4(out_ty, res));
                }
                (MirType::Quat, MirType::Vec3) => {
                    let (q, v) = (self.load_f32x4(lv, lty), self.load_f32x4(rv, rty));
                    let res = self.emit_quat_mul_vec3_simd(q, v);
                    return Ok(self.alloc_and_store_f32x4(out_ty, res));
                }
                (MirType::Mat4, MirType::Vec4) => {
                    let v = self.load_f32x4(rv, rty);
                    let res = self.emit_mat4_mul_vec4_simd(lv, v);
                    return Ok(self.alloc_and_store_f32x4(out_ty, res));
                }
                (MirType::Mat4, MirType::Mat4) => return Ok(self.emit_mat4_mul_mat4_simd(lv, rv)),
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
            if let (MirType::Tuple(ltys), MirType::Tuple(rtys)) = (lty, rty) {
                let (_, _, loffs) = MirType::tuple_layout(ltys);
                let (_, _, roffs) = MirType::tuple_layout(rtys);
                let mut eq = self.i8(1);
                for (i, (et_l, et_r)) in ltys.iter().zip(rtys.iter()).enumerate() {
                    if *et_l == MirType::Unit {
                        continue;
                    }
                    let lp = self.ptr_add(lv, i64::from(loffs[i]));
                    let rp = self.ptr_add(rv, i64::from(roffs[i]));
                    let lval = load_val_from_mem(&mut self.builder, lp, et_l);
                    let rval = load_val_from_mem(&mut self.builder, rp, et_r);
                    let elem_eq =
                        self.apply_binary_vals(BinOp::Eq, et_l, lval, et_r, rval, &MirType::Bool)?;
                    eq = self.builder.ins().band(eq, elem_eq);
                }
                return Ok(self.maybe_negate_eq(op, eq));
            }
            if matches!(lty, MirType::Struct { .. } | MirType::Array(_, _)) {
                let eq = self.emit_pod_bytes_eq(lv, rv, lty.size(), None);
                return Ok(self.maybe_negate_eq(op, eq));
            }
            if let MirType::TaggedEnum { variants, .. } = lty {
                let eq = self.emit_tagged_enum_eq(lv, rv, variants)?;
                return Ok(self.maybe_negate_eq(op, eq));
            }
            if let MirType::Option(inner) = lty
                && let OptionLayout::TaggedEnumNiche { .. } = MirType::option_niche_layout(inner)
                && let MirType::TaggedEnum { variants, .. } = &**inner
            {
                let eq = self.emit_tagged_enum_eq(lv, rv, variants)?;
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
        self.emit_branch_res(
            is_zero,
            orig_ty,
            |ctx| {
                ctx.emit_fault_log(msg)?;
                Ok(ctx.builder.ins().iconst(orig_ty, 0))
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
                    return Ok(hw_div(ctx));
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
                Ok(ctx.emit_branch(
                    is_ovf,
                    orig_ty,
                    |ctx| {
                        ctx.builder
                            .ins()
                            .iconst(orig_ty, if is_rem { 0 } else { min_val })
                    },
                    hw_div,
                ))
            },
        )
    }

    fn emit_vec_eq_simd(&mut self, op: BinOp, lv: Value, rv: Value, lanes: i32) -> Value {
        let cmp = self.builder.ins().fcmp(FloatCC::Equal, lv, rv);
        let masked = match lanes {
            2 => {
                let m = self.i32x4_const([0, 0, -1, -1]);
                self.builder.ins().bor(cmp, m)
            }
            3 => {
                let m = self.i32x4_const([0, 0, 0, -1]);
                self.builder.ins().bor(cmp, m)
            }
            _ => cmp,
        };
        let eq = self.builder.ins().vall_true(masked);
        self.maybe_negate_eq(op, eq)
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
        let lv_simd = if vec_lanes(lty).is_some() {
            self.load_f32x4(lv, lty)
        } else {
            self.splat_f32x4(lv)
        };
        let rv_simd = if vec_lanes(rty).is_some() {
            self.load_f32x4(rv, rty)
        } else {
            self.splat_f32x4(rv)
        };
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            return Ok(self.emit_vec_eq_simd(op, lv_simd, rv_simd, lanes));
        }
        let res = self.apply_f32x4_binop(op, lv_simd, rv_simd)?;
        Ok(self.alloc_and_store_f32x4(out_ty, res))
    }

    /// Hamilton product of two `(x, y, z, w)` quaternions in `F32X4`:
    /// `x = w1*x2 + x1*w2 + y1*z2 - z1*y2`, `y = w1*y2 - x1*z2 + y1*w2 + z1*x2`,
    /// `z = w1*z2 + x1*y2 - y1*x2 + z1*w2`, `w = w1*w2 - x1*x2 - y1*y2 - z1*z2`.
    fn emit_quat_mul_simd(&mut self, q1: Value, q2: Value) -> Value {
        let (x1, y1, z1, w1) = (
            self.builder.ins().extractlane(q1, 0),
            self.builder.ins().extractlane(q1, 1),
            self.builder.ins().extractlane(q1, 2),
            self.builder.ins().extractlane(q1, 3),
        );
        let (x1s, y1s, z1s, w1s) = (
            self.splat_f32x4(x1),
            self.splat_f32x4(y1),
            self.splat_f32x4(z1),
            self.splat_f32x4(w1),
        );
        let q2_wzyx = self.shuffle_f32x4(q2, q2, [3, 2, 1, 0]);
        let q2_zwxy = self.shuffle_f32x4(q2, q2, [2, 3, 0, 1]);
        let q2_yxwz = self.shuffle_f32x4(q2, q2, [1, 0, 3, 2]);
        let s1 = self.f32x4_const([1.0, -1.0, 1.0, -1.0]);
        let s2 = self.f32x4_const([1.0, 1.0, -1.0, -1.0]);
        let s3 = self.f32x4_const([-1.0, 1.0, 1.0, -1.0]);

        let (x1_s, y1_s, z1_s) = (
            self.builder.ins().fmul(x1s, s1),
            self.builder.ins().fmul(y1s, s2),
            self.builder.ins().fmul(z1s, s3),
        );
        let p0 = self.builder.ins().fmul(w1s, q2);
        let p1 = self.builder.ins().fmul(x1_s, q2_wzyx);
        let p2 = self.builder.ins().fmul(y1_s, q2_zwxy);
        let p3 = self.builder.ins().fmul(z1_s, q2_yxwz);

        let sum01 = self.builder.ins().fadd(p0, p1);
        let sum012 = self.builder.ins().fadd(sum01, p2);
        self.builder.ins().fadd(sum012, p3)
    }

    /// Rotates a `vec3` by a unit quaternion in `F32X4`:
    /// `t = 2 * cross(q.xyz, v); v + q.w * t + cross(q.xyz, t)`.
    fn emit_quat_mul_vec3_simd(&mut self, q: Value, v: Value) -> Value {
        let q_yzx = self.shuffle_f32x4(q, q, [1, 2, 0, 3]);
        let q_zxy = self.shuffle_f32x4(q, q, [2, 0, 1, 3]);
        let neg_q_zxy = self.builder.ins().fneg(q_zxy);
        let v_zxy = self.shuffle_f32x4(v, v, [2, 0, 1, 3]);
        let v_yzx = self.shuffle_f32x4(v, v, [1, 2, 0, 3]);
        let c1_p0 = self.builder.ins().fmul(q_yzx, v_zxy);
        let c1 = self.fma_or_mul_add(neg_q_zxy, v_yzx, c1_p0);
        let t = self.builder.ins().fadd(c1, c1);
        let t_zxy = self.shuffle_f32x4(t, t, [2, 0, 1, 3]);
        let t_yzx = self.shuffle_f32x4(t, t, [1, 2, 0, 3]);
        let c2_p0 = self.builder.ins().fmul(q_yzx, t_zxy);
        let c2 = self.fma_or_mul_add(neg_q_zxy, t_yzx, c2_p0);
        let qw = self.builder.ins().extractlane(q, 3);
        let qw_s = self.splat_f32x4(qw);
        let s = self.fma_or_mul_add(qw_s, t, v);
        self.builder.ins().fadd(s, c2)
    }

    fn emit_mat4_mul_vec4_simd(&mut self, m: Value, v: Value) -> Value {
        let col0 = self.load(ir::types::F32X4, m, 0);
        let v0 = self.builder.ins().extractlane(v, 0);
        let v0s = self.splat_f32x4(v0);
        let mut acc = self.builder.ins().fmul(col0, v0s);
        for c in 1..4i32 {
            let col = self.load(ir::types::F32X4, m, c * 16);
            let vc = self.builder.ins().extractlane(v, c as u8);
            let vs = self.splat_f32x4(vc);
            acc = self.fma_or_mul_add(col, vs, acc);
        }
        acc
    }

    fn emit_mat4_mul_mat4_simd(&mut self, a: Value, b: Value) -> Value {
        let dst = self.alloc_stack_buf(64, 16);
        let a_cols: [Value; 4] =
            std::array::from_fn(|k| self.load(ir::types::F32X4, a, (k * 16) as i32));
        for c in 0..4i32 {
            let b_col = self.load(ir::types::F32X4, b, c * 16);
            let b0 = self.builder.ins().extractlane(b_col, 0);
            let b0s = self.splat_f32x4(b0);
            let mut sum = self.builder.ins().fmul(a_cols[0], b0s);
            for (k, &a_col) in a_cols.iter().enumerate().skip(1) {
                let bk = self.builder.ins().extractlane(b_col, k as u8);
                let bks = self.splat_f32x4(bk);
                sum = self.fma_or_mul_add(a_col, bks, sum);
            }
            self.store(sum, dst, c * 16);
        }
        dst
    }

    fn cross3_simd(&mut self, a: Value, b: Value) -> Value {
        let a_yzx = self.shuffle_f32x4(a, a, [1, 2, 0, 3]);
        let b_zxy = self.shuffle_f32x4(b, b, [2, 0, 1, 3]);
        let a_zxy = self.shuffle_f32x4(a, a, [2, 0, 1, 3]);
        let b_yzx = self.shuffle_f32x4(b, b, [1, 2, 0, 3]);
        let p0 = self.builder.ins().fmul(a_yzx, b_zxy);
        let p1 = self.builder.ins().fmul(a_zxy, b_yzx);
        self.builder.ins().fsub(p0, p1)
    }

    fn emit_normalize_simd(&mut self, v: Value, lanes: i32) -> Value {
        let d = self.emit_dot_simd(v, v, lanes);
        let len = self.builder.ins().sqrt(d);
        let eps = self.builder.ins().f32const(1e-12);
        let ok = self.builder.ins().fcmp(FloatCC::GreaterThan, len, eps);
        let len_s = self.splat_f32x4(len);
        let norm = self.builder.ins().fdiv(v, len_s);
        let zero = self.zero_f32x4();
        self.builder.ins().select(ok, norm, zero)
    }

    // --- Type Casts & Math Intrinsics ---

    /// Lowers a Kratu `as` cast; float-to-int casts always use Cranelift saturating ops.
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

    /// Lowers built-in scalar/vector math intrinsics (`sin`/`cos` via inline Cody-Waite +
    /// minimax polynomial IR, vector intrinsics in `F32X4` SIMD, others inline with zero `libc`).
    fn eval_intrinsic(
        &mut self,
        kind: IntrinsicKind,
        args: &[MirExpr],
        ty: &MirType,
    ) -> Result<Value, KratuError> {
        if vec_lanes(ty).is_some()
            && matches!(
                kind,
                IntrinsicKind::Abs
                    | IntrinsicKind::Min
                    | IntrinsicKind::Max
                    | IntrinsicKind::Clamp
                    | IntrinsicKind::Mix
                    | IntrinsicKind::Cross
                    | IntrinsicKind::Normalize
            )
        {
            let v = self.eval_vec_intrinsic_simd(kind, args, ty)?;
            return Ok(self.alloc_and_store_f32x4(ty, v));
        }
        match kind {
            IntrinsicKind::Dot => {
                let lanes = vec_lanes(&args[0].ty()).unwrap_or(3);
                let (a, b) = (self.eval_vec_simd(&args[0])?, self.eval_vec_simd(&args[1])?);
                return Ok(self.emit_dot_simd(a, b, lanes));
            }
            IntrinsicKind::Length => {
                let lanes = vec_lanes(&args[0].ty()).unwrap_or(3);
                let a = self.eval_vec_simd(&args[0])?;
                let d = self.emit_dot_simd(a, a, lanes);
                return Ok(self.builder.ins().sqrt(d));
            }
            _ => {}
        }

        let av: Vec<Value> = args
            .iter()
            .map(|a| self.eval_expr(a))
            .collect::<Result<_, _>>()?;
        match kind {
            IntrinsicKind::Sin | IntrinsicKind::Cos => {
                Ok(self.emit_sin_cos_minimax(av[0], kind == IntrinsicKind::Cos))
            }
            IntrinsicKind::Sqrt => Ok(self.builder.ins().sqrt(av[0])),
            IntrinsicKind::Abs => {
                if ty.is_float() {
                    Ok(self.builder.ins().fabs(av[0]))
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
                    Ok(self.fma_or_mul_add(d, t, a))
                } else {
                    Err(KratuError::Codegen(format!("invalid Mix type {ty:?}")))
                }
            }
            IntrinsicKind::Dot
            | IntrinsicKind::Cross
            | IntrinsicKind::Length
            | IntrinsicKind::Normalize => Err(KratuError::Codegen(format!(
                "unexpected vector intrinsic {kind:?} on {ty:?}"
            ))),
        }
    }

    /// Branchless, trap-free inline minimax polynomial `sin(x)` / `cos(x)` (`f32`) with
    /// 3-step Cody-Waite `pi/2` range reduction to `[-pi/4, pi/4]` (`max abs err < 2e-7`).
    /// Caches `(sin(x), cos(x))` per `(block, x)` so paired `sin(x)`/`cos(x)` share one evaluation.
    fn emit_sin_cos_minimax(&mut self, x: Value, is_cos: bool) -> Value {
        let cur_blk = self.builder.current_block();
        if let Some(blk) = cur_blk
            && let Some(&(_, _, cached_sin, cached_cos)) = self
                .sincos_cache
                .iter()
                .find(|&&(b, v, _, _)| b == blk && v == x)
        {
            return if is_cos { cached_cos } else { cached_sin };
        }

        let inv_pi_2 = self.builder.ins().f32const(core::f32::consts::FRAC_2_PI);
        let scaled = self.builder.ins().fmul(x, inv_pi_2);
        let q_f = self.builder.ins().nearest(scaled);

        // 3-step Cody-Waite split of -PI/2 (12-bit masked mantissas for exact integer products).
        let neg_p1 = self.builder.ins().f32const(-f32::from_bits(0x3fc9_0000));
        let neg_p2 = self.builder.ins().f32const(-f32::from_bits(0x39fd_a000));
        let neg_p3 = self.builder.ins().f32const(-f32::from_bits(0x33a2_2169));

        let r1 = self.fma_or_mul_add(q_f, neg_p1, x);
        let r2_rem = self.fma_or_mul_add(q_f, neg_p2, r1);
        let r = self.fma_or_mul_add(q_f, neg_p3, r2_rem);

        let r2 = self.builder.ins().fmul(r, r);
        let r3 = self.builder.ins().fmul(r, r2);
        let r4 = self.builder.ins().fmul(r2, r2);

        // Odd minimax polynomial for sin(r) on [-pi/4, pi/4]: r + r^3 * (S1 + r^2 * (S2 + r^2 * S3)).
        let s1 = self.builder.ins().f32const(-1.666_665_5e-1);
        let s2 = self.builder.ins().f32const(8.332_161e-3);
        let s3 = self.builder.ins().f32const(-1.951_529_6e-4);
        let s_hi = self.fma_or_mul_add(r2, s3, s2);
        let s_p = self.fma_or_mul_add(r2, s_hi, s1);
        let sin_r = self.fma_or_mul_add(r3, s_p, r);

        // Even minimax polynomial for cos(r) on [-pi/4, pi/4]: 1 - 0.5*r^2 + r^4 * (C1 + r^2 * (C2 + r^2 * C3)).
        let one = self.builder.ins().f32const(1.0);
        let neg_half = self.builder.ins().f32const(-0.5);
        let c1 = self.builder.ins().f32const(4.166_664_6e-2);
        let c2 = self.builder.ins().f32const(-1.388_731_6e-3);
        let c3 = self.builder.ins().f32const(2.443_315_7e-5);
        let c_hi = self.fma_or_mul_add(r2, c3, c2);
        let c_p = self.fma_or_mul_add(r2, c_hi, c1);
        let cos_base = self.fma_or_mul_add(neg_half, r2, one);
        let cos_r = self.fma_or_mul_add(r4, c_p, cos_base);

        // Quadrant selection for both `sin` and `cos` (unused result is eliminated by Cranelift DCE).
        let q_i = self.builder.ins().fcvt_to_sint_sat(ir::types::I32, q_f);
        let q_bit0 = self.builder.ins().band_imm_s(q_i, 1);
        let use_cos = self.builder.ins().icmp_imm_u(IntCC::NotEqual, q_bit0, 0);

        let sin_mag = self.builder.ins().select(use_cos, cos_r, sin_r);
        let q_sin_bit1 = self.builder.ins().band_imm_s(q_i, 2);
        let sign_sin = self.builder.ins().ishl_imm_u(q_sin_bit1, 30);
        let sin_mag_bits = self
            .builder
            .ins()
            .bitcast(ir::types::I32, BITCAST_FLAGS, sin_mag);
        let sin_res_bits = self.builder.ins().bxor(sin_mag_bits, sign_sin);
        let sin_res = self
            .builder
            .ins()
            .bitcast(ir::types::F32, BITCAST_FLAGS, sin_res_bits);

        let cos_mag = self.builder.ins().select(use_cos, sin_r, cos_r);
        let q_cos = self.builder.ins().iadd_imm_s(q_i, 1);
        let q_cos_bit1 = self.builder.ins().band_imm_s(q_cos, 2);
        let sign_cos = self.builder.ins().ishl_imm_u(q_cos_bit1, 30);
        let cos_mag_bits = self
            .builder
            .ins()
            .bitcast(ir::types::I32, BITCAST_FLAGS, cos_mag);
        let cos_res_bits = self.builder.ins().bxor(cos_mag_bits, sign_cos);
        let cos_res = self
            .builder
            .ins()
            .bitcast(ir::types::F32, BITCAST_FLAGS, cos_res_bits);

        if let Some(blk) = cur_blk {
            self.sincos_cache.push((blk, x, sin_res, cos_res));
        }
        if is_cos { cos_res } else { sin_res }
    }

    /// Branchless, trap-free `F32X4` SIMD `(sin(v), cos(v))` pair with 3-step Cody-Waite
    /// `pi/2` range reduction and degree-7 minimax polynomials across all 4 lanes at once.
    fn emit_sin_cos_pair_f32x4(&mut self, x: Value) -> (Value, Value) {
        let inv_pi_2 = self.f32x4_const([core::f32::consts::FRAC_2_PI; 4]);
        let scaled = self.builder.ins().fmul(x, inv_pi_2);
        let q_f = self.builder.ins().nearest(scaled);

        let neg_p1 = self.f32x4_const([-f32::from_bits(0x3fc9_0000); 4]);
        let neg_p2 = self.f32x4_const([-f32::from_bits(0x39fd_a000); 4]);
        let neg_p3 = self.f32x4_const([-f32::from_bits(0x33a2_2169); 4]);

        let r1 = self.fma_or_mul_add(q_f, neg_p1, x);
        let r2_rem = self.fma_or_mul_add(q_f, neg_p2, r1);
        let r = self.fma_or_mul_add(q_f, neg_p3, r2_rem);

        let r2 = self.builder.ins().fmul(r, r);
        let r3 = self.builder.ins().fmul(r, r2);
        let r4 = self.builder.ins().fmul(r2, r2);

        let s1 = self.f32x4_const([-1.666_665_5e-1; 4]);
        let s2 = self.f32x4_const([8.332_161e-3; 4]);
        let s3 = self.f32x4_const([-1.951_529_6e-4; 4]);
        let s_hi = self.fma_or_mul_add(r2, s3, s2);
        let s_p = self.fma_or_mul_add(r2, s_hi, s1);
        let sin_r = self.fma_or_mul_add(r3, s_p, r);

        let one = self.f32x4_const([1.0; 4]);
        let neg_half = self.f32x4_const([-0.5; 4]);
        let c1 = self.f32x4_const([4.166_664_6e-2; 4]);
        let c2 = self.f32x4_const([-1.388_731_6e-3; 4]);
        let c3 = self.f32x4_const([2.443_315_7e-5; 4]);
        let c_hi = self.fma_or_mul_add(r2, c3, c2);
        let c_p = self.fma_or_mul_add(r2, c_hi, c1);
        let cos_base = self.fma_or_mul_add(neg_half, r2, one);
        let cos_r = self.fma_or_mul_add(r4, c_p, cos_base);

        let sin_bits_raw = self
            .builder
            .ins()
            .bitcast(ir::types::I32X4, BITCAST_FLAGS, sin_r);
        let cos_bits_raw = self
            .builder
            .ins()
            .bitcast(ir::types::I32X4, BITCAST_FLAGS, cos_r);

        let q_i = self.builder.ins().fcvt_to_sint_sat(ir::types::I32X4, q_f);
        let zero_i = self.i32x4_const([0; 4]);
        let one_i = self.i32x4_const([1; 4]);
        let two_i = self.i32x4_const([2; 4]);

        let q_bit0 = self.builder.ins().band(q_i, one_i);
        let use_cos_mask = self.builder.ins().icmp(IntCC::NotEqual, q_bit0, zero_i);
        let sin_mag_bits = self
            .builder
            .ins()
            .bitselect(use_cos_mask, cos_bits_raw, sin_bits_raw);
        let cos_mag_bits = self
            .builder
            .ins()
            .bitselect(use_cos_mask, sin_bits_raw, cos_bits_raw);

        let q_sin_bit1 = self.builder.ins().band(q_i, two_i);
        let sign_sin = self.builder.ins().ishl_imm_u(q_sin_bit1, 30);
        let sin_res_bits = self.builder.ins().bxor(sin_mag_bits, sign_sin);
        let sin_res = self
            .builder
            .ins()
            .bitcast(ir::types::F32X4, BITCAST_FLAGS, sin_res_bits);

        let q_cos = self.builder.ins().iadd(q_i, one_i);
        let q_cos_bit1 = self.builder.ins().band(q_cos, two_i);
        let sign_cos = self.builder.ins().ishl_imm_u(q_cos_bit1, 30);
        let cos_res_bits = self.builder.ins().bxor(cos_mag_bits, sign_cos);
        let cos_res = self
            .builder
            .ins()
            .bitcast(ir::types::F32X4, BITCAST_FLAGS, cos_res_bits);

        (sin_res, cos_res)
    }

    /// Computes `glam::Quat::from_euler(EulerRot::XYZ, x, y, z)` (`qx * qy * qz`) completely in
    /// `F32X4` registers using lane `DUP`/`INS` + `FMLA` with zero `TBL` shuffles or external calls.
    fn emit_quat_from_euler_simd(&mut self, euler: Value) -> Value {
        let half = self.f32x4_const([0.5; 4]);
        let half_euler = self.builder.ins().fmul(euler, half);
        let (s, c) = self.emit_sin_cos_pair_f32x4(half_euler);

        let sx = self.builder.ins().extractlane(s, 0);
        let sy = self.builder.ins().extractlane(s, 1);
        let sz = self.builder.ins().extractlane(s, 2);
        let cx = self.builder.ins().extractlane(c, 0);
        let cy = self.builder.ins().extractlane(c, 1);
        let cz = self.builder.ins().extractlane(c, 2);
        let nsz = self.builder.ins().fneg(sz);

        let cx_s = self.splat_f32x4(cx);
        let cy_s = self.splat_f32x4(cy);
        let cz_s = self.splat_f32x4(cz);
        let sx_s = self.splat_f32x4(sx);
        let sy_s = self.splat_f32x4(sy);
        let nsz_s = self.splat_f32x4(nsz);

        let a0 = self.builder.ins().insertlane(cx_s, sx, 0); // [sx, cx, cx, cx]
        let a1 = self.builder.ins().insertlane(cy_s, sy, 1); // [cy, sy, cy, cy]
        let a2 = self.builder.ins().insertlane(cz_s, sz, 2); // [cz, cz, sz, cz]
        let b0 = self.builder.ins().insertlane(sx_s, cx, 0); // [cx, sx, sx, sx]
        let b1 = self.builder.ins().insertlane(sy_s, cy, 1); // [sy, cy, sy, sy]
        let b2_0 = self.builder.ins().insertlane(nsz_s, sz, 0); // [sz, -sz, -sz, -sz]
        let b2 = self.builder.ins().insertlane(b2_0, cz, 2); // [sz, -sz, cz, -sz]

        let a01 = self.builder.ins().fmul(a0, a1);
        let term_a = self.builder.ins().fmul(a01, a2);
        let b01 = self.builder.ins().fmul(b0, b1);
        self.fma_or_mul_add(b01, b2, term_a)
    }

    fn emit_dot_simd(&mut self, a: Value, b: Value, lanes: i32) -> Value {
        let prod = self.builder.ins().fmul(a, b);
        let mut sum = self.builder.ins().extractlane(prod, 0);
        for i in 1..lanes {
            let lane = self.builder.ins().extractlane(prod, i as u8);
            sum = self.builder.ins().fadd(sum, lane);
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

    /// Lowers an `extern fn` call according to the C ABI leaf convention ([`LeafCallConv::plan`]).
    fn eval_extern_call(
        &mut self,
        symbol: &str,
        params: &[MirType],
        param_modes: &[ExternParamMode],
        ret: &MirType,
        args: &[MirExpr],
    ) -> Result<Value, KratuError> {
        if symbol == HOST_QUAT_FROM_EULER_SYM && args.len() == 1 && *ret == MirType::Quat {
            let euler = self.eval_vec_simd(&args[0])?;
            let q = self.emit_quat_from_euler_simd(euler);
            return Ok(self.alloc_and_store_f32x4(&MirType::Quat, q));
        }
        let conv = LeafCallConv::plan(params, ret)?;
        let func_id = self.require_leaf_func(symbol, params, param_modes, ret)?;
        let mut call_args = Vec::with_capacity(conv.abi_params.len());
        let mut scalar_writebacks: Vec<(Value, Variable, ir::Type)> = Vec::new();
        let mut dirty_marks: Vec<(u32, u32, Option<Value>)> = Vec::new();
        for (i, (p_ty, arg_expr)) in params.iter().zip(args.iter()).enumerate() {
            let mode = param_modes
                .get(i)
                .copied()
                .unwrap_or(ExternParamMode::Value);
            if matches!(p_ty, MirType::OpaqueResource(_)) {
                let ptr = self.eval_expr(arg_expr)?;
                let arg64 = if self.ptr_ty == ir::types::I64 {
                    ptr
                } else {
                    self.builder.ins().uextend(ir::types::I64, ptr)
                };
                call_args.push(arg64);
            } else if mode == ExternParamMode::RefMut {
                if *p_ty == MirType::Unit {
                    let _ = self.eval_expr_for_type(arg_expr, p_ty)?;
                    call_args.push(self.ptr_const(0));
                } else if let Some(lv) = expr_to_lvalue(arg_expr) {
                    if let MirLValue::Local { name, .. } = &lv
                        && let Some(binding) = self.locals.get(name).cloned()
                    {
                        match binding {
                            LocalBinding::Scalar { var, ty, .. } => {
                                let (sz, al) = p_ty.layout();
                                let slot = self.alloc_stack_buf(sz, al);
                                let cur = self.builder.use_var(var);
                                self.store(cur, slot, 0);
                                let cty = clif_scalar_type(&ty).unwrap_or(self.ptr_ty);
                                scalar_writebacks.push((slot, var, cty));
                                call_args.push(slot);
                            }
                            LocalBinding::UserDataScalar { ud_ptr, offset, .. } => {
                                call_args.push(self.ptr_add(ud_ptr, i64::from(offset)));
                            }
                            _ => {
                                let (addr, _) = self.eval_lvalue_addr(&lv)?;
                                call_args.push(addr);
                            }
                        }
                    } else {
                        let guaranteed_nn = self.lvalue_guaranteed_non_null(&lv);
                        let (addr, qinfo) = self.eval_lvalue_addr(&lv)?;
                        if guaranteed_nn {
                            if let Some((q_idx, _, col_idx)) = qinfo {
                                dirty_marks.push((q_idx, col_idx, None));
                            }
                            call_args.push(addr);
                        } else {
                            let (sz, al) = p_ty.layout();
                            let scratch = self.alloc_stack_buf(sz, al);
                            emit_mem_zero(&mut self.builder, self.ptr_ty, scratch, sz);
                            let is_null = self.is_null(addr);
                            let safe_ptr = self.builder.ins().select(is_null, scratch, addr);
                            if let Some((q_idx, _, col_idx)) = qinfo {
                                let nn = self.is_non_null(addr);
                                dirty_marks.push((q_idx, col_idx, Some(nn)));
                            }
                            call_args.push(safe_ptr);
                        }
                    }
                } else if clif_scalar_type(p_ty).is_some() {
                    let (sz, al) = p_ty.layout();
                    let slot = self.alloc_stack_buf(sz, al);
                    self.eval_into_mem(arg_expr, slot, Some(p_ty))?;
                    call_args.push(slot);
                } else {
                    call_args.push(self.eval_expr_for_type(arg_expr, p_ty)?);
                }
            } else if mode == ExternParamMode::Ref {
                if *p_ty == MirType::Unit {
                    let _ = self.eval_expr_for_type(arg_expr, p_ty)?;
                    call_args.push(self.ptr_const(0));
                } else if clif_scalar_type(p_ty).is_some() {
                    let (sz, al) = p_ty.layout();
                    let slot = self.alloc_stack_buf(sz, al);
                    self.eval_into_mem(arg_expr, slot, Some(p_ty))?;
                    call_args.push(slot);
                } else {
                    call_args.push(self.eval_expr_for_type(arg_expr, p_ty)?);
                }
            } else if *p_ty == MirType::Unit {
                let _ = self.eval_expr_for_type(arg_expr, p_ty)?;
                continue;
            } else if let Some(lanes) = vec_lanes(p_ty) {
                let v_simd = self.eval_vec_simd(arg_expr)?;
                for lane in 0..lanes {
                    call_args.push(self.builder.ins().extractlane(v_simd, lane as u8));
                }
            } else {
                call_args.push(self.eval_expr_for_type(arg_expr, p_ty)?);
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
        let res = self.emit_direct_call(func_id, &call_args, out_ptr);
        for (slot, var, cty) in scalar_writebacks {
            let updated = self.load(cty, slot, 0);
            self.builder.def_var(var, updated);
        }
        for (q_idx, col_idx, nn_cond) in dirty_marks {
            if let Some(nn) = nn_cond {
                self.emit_if(nn, |ctx| ctx.mark_query_col_dirty(q_idx, col_idx));
            } else {
                self.mark_query_col_dirty(q_idx, col_idx);
            }
        }
        Ok(res)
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
        let mut call_args = Vec::with_capacity(args.len() + 3);
        call_args.push(self.sys_ctx.unwrap_or_else(|| self.ptr_const(0)));
        call_args.push(self.fuel_ptr.unwrap_or_else(|| self.ptr_const(0)));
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
        self.flush_fuel_to_ptr();
        let res = self.emit_direct_call(func_id, &call_args, out_ptr);
        self.reload_fuel_from_ptr();
        Ok(res)
    }

    /// Reads a key, mouse button, or gamepad stick/trigger/button from the read-only `InputSnapshot` POD resource:
    /// `+0..32` `keys_down: [u64; 4]`, `+32..64` `keys_just_pressed: [u64; 4]`, `+64..68` `mouse_buttons: u32`,
    /// `+96..104` `gamepad_left_stick: vec2`, `+104..112` `gamepad_right_stick: vec2`,
    /// `+112..116` `gamepad_left_trigger: f32`, `+116..120` `gamepad_right_trigger: f32`,
    /// `+120..124` `gamepad_buttons: u32`, `+124..128` `gamepad_just_pressed: u32`.
    fn eval_input_method(
        &mut self,
        res_idx: u32,
        kind: InputMethodKind,
        code: u32,
    ) -> Result<Value, KratuError> {
        let ptr = self.call_res_ptr(res_idx, false)?;
        let is_null = self.is_null(ptr);
        match kind {
            InputMethodKind::GamepadLeftStick | InputMethodKind::GamepadRightStick => {
                let off = if kind == InputMethodKind::GamepadLeftStick {
                    96
                } else {
                    104
                };
                let dst = self.alloc_stack_buf(8, 4);
                emit_mem_zero(&mut self.builder, self.ptr_ty, dst, 8);
                let nn = self.is_non_null(ptr);
                self.emit_if(nn, |ctx| {
                    let v = ctx.load(ir::types::I64, ptr, off);
                    ctx.store(v, dst, 0);
                });
                Ok(dst)
            }
            InputMethodKind::GamepadLeftTrigger | InputMethodKind::GamepadRightTrigger => {
                let off = if kind == InputMethodKind::GamepadLeftTrigger {
                    112
                } else {
                    116
                };
                Ok(self.emit_branch(
                    is_null,
                    ir::types::F32,
                    |ctx| ctx.builder.ins().f32const(0.0),
                    |ctx| ctx.load(ir::types::F32, ptr, off),
                ))
            }
            _ => Ok(self.emit_branch(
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
                        InputMethodKind::GamepadPressed | InputMethodKind::GamepadJustPressed => {
                            let off = if kind == InputMethodKind::GamepadPressed {
                                120
                            } else {
                                124
                            };
                            (ctx.load(ir::types::I32, ptr, off), i64::from(code & 31))
                        }
                        _ => (ctx.i32(0), 0),
                    };
                    let shifted = ctx.builder.ins().ushr_imm_u(word, bit);
                    let masked = ctx.builder.ins().band_imm_s(shifted, 1);
                    ctx.builder.ins().icmp_imm_u(IntCC::NotEqual, masked, 0)
                },
            )),
        }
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
            self.emit_fault_log("array index out of bounds")?;
            return Ok(self.ptr_const(0));
        }
        let signed = idx_ty.is_signed_int();
        let idx64 = self.extend_to_i64(idx_val, signed);
        let oob =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, idx64, i64::from(len));
        self.emit_branch_res(
            oob,
            ir::types::I64,
            |ctx| {
                ctx.emit_fault_log("array index out of bounds")?;
                let max_i = ctx.i64(i64::from(len - 1));
                Ok(if signed {
                    let is_neg = ctx
                        .builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedLessThan, idx64, 0);
                    let zero = ctx.i64(0);
                    ctx.builder.ins().select(is_neg, zero, max_i)
                } else {
                    max_i
                })
            },
            |_| Ok(idx64),
        )
    }

    /// Resolves the writable memory address of a [`MirLValue`] plus an optional `QueryColRef`
    /// so assignments can stamp selective `changed_ticks` and set the `dirty_mask` bit.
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
                if *offset == 0 {
                    return Ok((bp, qinfo));
                }
                let shifted = self.ptr_add(bp, i64::from(*offset));
                let addr = if self.lvalue_guaranteed_non_null(base) {
                    shifted
                } else {
                    self.preserve_null_ptr(bp, shifted)
                };
                Ok((addr, qinfo))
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
                let addr = if self.lvalue_guaranteed_non_null(base) {
                    p
                } else {
                    self.preserve_null_ptr(bp, p)
                };
                Ok((addr, qinfo))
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
        if size.saturating_sub(start) <= 64 {
            for i in start..size {
                let (av, bv) = (
                    self.load(ir::types::I8, a, i as i32),
                    self.load(ir::types::I8, b, i as i32),
                );
                let eq = self.builder.ins().icmp(IntCC::Equal, av, bv);
                acc = self.builder.ins().band(acc, eq);
            }
        } else {
            let acc_var = self.builder.declare_var(ir::types::I8);
            self.builder.def_var(acc_var, acc);
            let start_v = self.ptr_const(i64::from(start));
            let limit_v = self.ptr_const(i64::from(size));
            let ptr_ty = self.ptr_ty;
            let flags = MemFlagsData::new();
            emit_counted_loop(&mut self.builder, ptr_ty, start_v, limit_v, |bld, cur| {
                let ap = bld.ins().iadd(a, cur);
                let bp = bld.ins().iadd(b, cur);
                let av = bld.ins().load(ir::types::I8, flags, ap, 0);
                let bv = bld.ins().load(ir::types::I8, flags, bp, 0);
                let eq = bld.ins().icmp(IntCC::Equal, av, bv);
                let prev = bld.use_var(acc_var);
                let next = bld.ins().band(prev, eq);
                bld.def_var(acc_var, next);
            });
            acc = self.builder.use_var(acc_var);
        }
        if let Some((fa, fb)) = opt_tags {
            let a_z = self.builder.ins().icmp_imm_u(IntCC::Equal, fa, 0);
            let b_z = self.builder.ins().icmp_imm_u(IntCC::Equal, fb, 0);
            let both_none = self.builder.ins().band(a_z, b_z);
            acc = self.builder.ins().bor(both_none, acc);
        }
        acc
    }

    fn emit_tagged_enum_eq(
        &mut self,
        lv: Value,
        rv: Value,
        variants: &[crate::mir::MirEnumVariant],
    ) -> Result<Value, KratuError> {
        let (da, db) = (
            self.load(ir::types::I8, lv, 0),
            self.load(ir::types::I8, rv, 0),
        );
        let tags_eq = self.builder.ins().icmp(IntCC::Equal, da, db);
        let has_payload = variants
            .iter()
            .any(|v| v.fields.iter().any(|f| !f.is_padding));
        if !has_payload {
            return Ok(tags_eq);
        }
        self.emit_branch_res(
            tags_eq,
            ir::types::I8,
            |ctx| {
                let merge_b = ctx.builder.create_block();
                ctx.builder.append_block_param(merge_b, ir::types::I8);
                for v in variants {
                    let (arm_b, next_b) = (ctx.builder.create_block(), ctx.builder.create_block());
                    let hit =
                        ctx.builder
                            .ins()
                            .icmp_imm_u(IntCC::Equal, da, i64::from(v.discriminant));
                    ctx.builder.ins().brif(hit, arm_b, &[], next_b, &[]);
                    ctx.builder.switch_to_block(arm_b);
                    ctx.builder.seal_block(arm_b);
                    let mut eq = ctx.i8(1);
                    for f in v.fields.iter().filter(|f| !f.is_padding) {
                        let lp = ctx.ptr_add(lv, i64::from(f.offset));
                        let rp = ctx.ptr_add(rv, i64::from(f.offset));
                        let lval = load_val_from_mem(&mut ctx.builder, lp, &f.ty);
                        let rval = load_val_from_mem(&mut ctx.builder, rp, &f.ty);
                        let feq = ctx.apply_binary_vals(
                            BinOp::Eq,
                            &f.ty,
                            lval,
                            &f.ty,
                            rval,
                            &MirType::Bool,
                        )?;
                        eq = ctx.builder.ins().band(eq, feq);
                    }
                    ctx.builder.ins().jump(merge_b, &[eq.into()]);
                    ctx.builder.switch_to_block(next_b);
                    ctx.builder.seal_block(next_b);
                }
                let ok_one = ctx.i8(1);
                ctx.builder.ins().jump(merge_b, &[ok_one.into()]);
                ctx.builder.switch_to_block(merge_b);
                ctx.builder.seal_block(merge_b);
                Ok(ctx.builder.block_params(merge_b)[0])
            },
            |ctx| Ok(ctx.i8(0)),
        )
    }

    /// Imports a direct-linked host pure leaf symbol on first use using [`LeafCallConv::plan`],
    /// returning `Err(KratuError::MissingHostSymbol)` if absent or null.
    pub(crate) fn require_leaf_func(
        &mut self,
        symbol: &str,
        params: &[MirType],
        param_modes: &[ExternParamMode],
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
        let mut abi_params = Vec::with_capacity(conv.abi_params.len());
        let has_custom_ref = params.iter().zip(param_modes.iter()).any(|(p, m)| {
            !matches!(p, MirType::OpaqueResource(_))
                && matches!(m, ExternParamMode::Ref | ExternParamMode::RefMut)
        });
        if has_custom_ref {
            for (i, p) in params.iter().enumerate() {
                let mode = param_modes
                    .get(i)
                    .copied()
                    .unwrap_or(ExternParamMode::Value);
                if matches!(p, MirType::OpaqueResource(_)) {
                    abi_params.push(ir::types::I64);
                } else if matches!(mode, ExternParamMode::Ref | ExternParamMode::RefMut) {
                    abi_params.push(self.ptr_ty);
                } else {
                    let sub = LeafCallConv::plan(core::slice::from_ref(p), &MirType::Unit)?;
                    for &s in &sub.abi_params {
                        abi_params.push(leaf_scalar_to_clif(s, self.ptr_ty));
                    }
                }
            }
            if matches!(conv.ret, LeafRetKind::OutPtr { .. }) {
                abi_params.push(self.ptr_ty);
            }
        } else {
            abi_params.extend(
                conv.abi_params
                    .iter()
                    .map(|&s| leaf_scalar_to_clif(s, self.ptr_ty)),
            );
        }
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

/// Converts a place-like [`MirExpr`] (`Local`, `ResRead`, `QueryColRead`, `Field`, `Index`) into
/// a writable [`MirLValue`] for `extern fn` `&mut T` arguments.
fn expr_to_lvalue(expr: &MirExpr) -> Option<MirLValue> {
    match expr {
        MirExpr::Local { name, ty } => Some(MirLValue::Local {
            name: name.clone(),
            ty: ty.clone(),
        }),
        MirExpr::ResRead { res_idx, ty } => Some(MirLValue::Res {
            res_idx: *res_idx,
            ty: ty.clone(),
        }),
        MirExpr::QueryColRead {
            query_idx,
            term_idx,
            col_idx,
            is_opt,
            sparse,
            ty,
        } => Some(MirLValue::QueryCol {
            query_idx: *query_idx,
            term_idx: *term_idx,
            col_idx: *col_idx,
            is_opt: *is_opt,
            sparse: *sparse,
            ty: ty.clone(),
        }),
        MirExpr::Field { base, offset, ty } => Some(MirLValue::Field {
            base: Box::new(expr_to_lvalue(base)?),
            offset: *offset,
            ty: ty.clone(),
        }),
        MirExpr::Index {
            base,
            index,
            elem_size,
            len,
            elem_ty,
        } => Some(MirLValue::Index {
            base: Box::new(expr_to_lvalue(base)?),
            index: index.clone(),
            elem_size: *elem_size,
            len: *len,
            elem_ty: elem_ty.clone(),
        }),
        MirExpr::Swizzle {
            base, indices, ty, ..
        } if indices.len() == 1 => Some(MirLValue::Field {
            base: Box::new(expr_to_lvalue(base)?),
            offset: u32::from(indices[0]) * 4,
            ty: ty.clone(),
        }),
        _ => None,
    }
}
