//! Compile-time constant evaluator, array repeat-count solver, and POD byte serializer.
//!
//! # Intent
//! Evaluate compile-time constants (`const`, field defaults, and `[elem; N]` repeat counts)
//! deterministically and pack them into exact little-endian `#[repr(C)]` byte buffers so
//! partial struct/component literals and `spawn` commands start from complete, valid memory.
//!
//! # How It Delivers
//! - **Top-level `const` & field defaults:** Evaluates scalars, strings (`InlineStr<N>` capacity
//!   checked via `E0111`), `Option<T>`, arrays, `[elem; N]` (`ConstVal::Repeat`), vectors/quats,
//!   enums, and POD struct literals (with bidirectional unsuffixed literal inference).
//! - **Signed `i128` repeat-count solver (`eval_repeat_count_expr`):** Evaluates `[elem; N]`
//!   counts in `i128` so arithmetic overflow (e.g. `65536 * 65536`, `1 << 64`) is cleanly
//!   distinguished (`RepeatCountEval::Overflow` -> `E0104`) from non-const, negative, or
//!   divide-by-zero counts (`RepeatCountEval::Invalid` -> `E0102`), while respecting local
//!   variable shadowing (`is_local`).
//! - **`O(log N)` byte serialization (`write_const_val_bytes`):** Packs `ConstVal`s into
//!   `default_bytes`; for `ConstVal::Repeat`, writes the first element once and doubles via
//!   `slice::copy_within` so 1 MiB default arrays serialize in microseconds.
//!
//! # Constraints & Order of Operations
//! - **Identity defaults for transforms:** `default_const_for_type` sets `quat` to `[0, 0, 0, 1]`
//!   and `mat4` to the identity matrix so omitted fields never yield degenerate zero quaternions.
//! - **Shadowing safety:** Inside `sys`/`fn` bodies, a local `let N = 5;` shadows a module
//!   `const N: u32 = 4;` in `[elem; N]`, causing `eval_repeat_count_expr` to reject `N` as non-const.
//!
//! # Outcomes
//! Populates `SemaCtx::consts` / `SemaCtx::const_vals` for `mir::lower` and fills every byte of
//! `ComponentDesc::default_bytes` / `struct_defaults` before Pass 4 runs.
//!
//! # Example
//! ```text
//! component Rich {
//!     arr: [f32; 4] = [2.5; 4],    // ConstVal::Repeat -> 16 B via O(log N) copy_within
//!     ob:  Option<bool> = Some(true), // byte 0 = 1 (None would be 2)
//! }
//! ```

use std::collections::HashSet;

use super::SemaCtx;
use super::builtins::{
    binary_lhs_hint, binary_op_class, float_suffix_type, int_suffix_type, lookup_vec_const,
};
use super::cst::{
    ExprRef, binary_op_kind, expr_children, find_field, first_ident, is_unsuffixed_num_expr,
    key_of, parse_float_f64, parse_int_u64, token_key, token_span, unescape_str,
};
use super::layout::{MAX_ARRAY_LEN, MAX_POD_BYTES, check_array_pod_budget};
use crate::mir::types::{MirConst, MirType};
use crate::syntax::{
    SyntaxKind, SyntaxNode, SyntaxToken, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

/// A fully evaluated compile-time constant value (scalar, `Option`, array, repeat, or POD struct).
///
/// Consumed directly by `mir::lower` when lowering `const` references and by `layout.rs` when
/// packing `default_bytes`.
#[derive(Clone, Debug)]
pub(crate) enum ConstVal {
    /// Primitive scalar, vector, matrix, string, or enum discriminant.
    Scalar(MirConst),
    /// `Some(inner_val)` carrying its inner [`MirType`].
    OptionSome(MirType, Box<ConstVal>),
    /// `None` carrying its inner [`MirType`].
    OptionNone(MirType),
    /// Explicit array literal `[e0, e1, ...]` with element type.
    Array(MirType, Vec<ConstVal>),
    /// Compact `[elem; len]` repeat array (avoids cloning `len` elements in memory).
    Repeat(MirType, Box<ConstVal>, u32),
    /// Sparse fixed-array `[idx: val, ..]` with precomputed default element and overridden indices.
    SparseArray {
        elem_ty: MirType,
        len: u32,
        default: Box<ConstVal>,
        entries: Vec<(u32, ConstVal)>,
    },
    /// Evaluated POD struct literal with its packed `default_bytes` image and overridden fields.
    Struct {
        ty: MirType,
        bytes: Vec<u8>,
        field_writes: Vec<(u32, ConstVal)>,
    },
}

impl ConstVal {
    /// Returns the Kratu [`MirType`] of this evaluated constant.
    pub(crate) fn ty(&self) -> MirType {
        match self {
            Self::Scalar(c) => c.ty(),
            Self::OptionSome(inner, _) | Self::OptionNone(inner) => {
                MirType::Option(Box::new(inner.clone()))
            }
            Self::Array(elem, elems) => MirType::Array(Box::new(elem.clone()), elems.len() as u32),
            Self::Repeat(elem, _, len)
            | Self::SparseArray {
                elem_ty: elem, len, ..
            } => MirType::Array(Box::new(elem.clone()), *len),
            Self::Struct { ty, .. } => ty.clone(),
        }
    }
}

/// Result of evaluating the `N` expression in `[elem; N]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RepeatCountEval {
    /// Valid non-negative compile-time integer count.
    Count(u64),
    /// Constant integer arithmetic or literal overflowed (`E0104`).
    Overflow,
    /// Not a valid non-negative compile-time integer constant (`E0102`).
    Invalid,
}

/// Internal error distinguishing constant-expression overflow from non-constant/invalid syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RepeatCountErr {
    /// Intermediate `i128` or shift result overflowed bounds (`E0104`).
    Overflow,
    /// Expression is runtime-dependent, negative, non-integer, or divides by zero (`E0102`).
    Invalid,
}

/// Dispatches over all 9 Kratu integer types (`u8`..`usize`) to eliminate repetitive 10-arm matches.
macro_rules! for_int_type {
    ($ty:expr, |$T:ident, $Variant:ident| $body:expr) => {
        match $ty {
            MirType::U8 => {
                type $T = u8;
                Some(MirConst::U8($body))
            }
            MirType::I8 => {
                type $T = i8;
                Some(MirConst::I8($body))
            }
            MirType::U16 => {
                type $T = u16;
                Some(MirConst::U16($body))
            }
            MirType::I16 => {
                type $T = i16;
                Some(MirConst::I16($body))
            }
            MirType::U32 => {
                type $T = u32;
                Some(MirConst::U32($body))
            }
            MirType::I32 => {
                type $T = i32;
                Some(MirConst::I32($body))
            }
            MirType::U64 => {
                type $T = u64;
                Some(MirConst::U64($body))
            }
            MirType::I64 => {
                type $T = i64;
                Some(MirConst::I64($body))
            }
            MirType::Usize => {
                type $T = usize;
                Some(MirConst::Usize($body))
            }
            _ => None,
        }
    };
}

/// Evaluates arithmetic & comparison binary operators uniformly for `f32` and `f64`.
macro_rules! eval_float_binop {
    ($op:expr, $a:expr, $b:expr, $Variant:ident) => {
        Some(match $op {
            SyntaxKind::Plus => MirConst::$Variant($a + $b),
            SyntaxKind::Minus => MirConst::$Variant($a - $b),
            SyntaxKind::Star => MirConst::$Variant($a * $b),
            SyntaxKind::Slash => MirConst::$Variant($a / $b),
            SyntaxKind::Percent => MirConst::$Variant($a % $b),
            SyntaxKind::EqEq => MirConst::Bool($a == $b),
            SyntaxKind::Ne => MirConst::Bool($a != $b),
            SyntaxKind::Lt => MirConst::Bool($a < $b),
            SyntaxKind::Le => MirConst::Bool($a <= $b),
            SyntaxKind::Gt => MirConst::Bool($a > $b),
            SyntaxKind::Ge => MirConst::Bool($a >= $b),
            _ => return None,
        })
    };
}

impl SemaCtx<'_> {
    /// Evaluates a bare literal CST token against `expected` (`MirType::Unit` = unconstrained).
    pub(crate) fn eval_const_token(
        &mut self,
        tok: &SyntaxToken,
        expected: &MirType,
    ) -> Option<MirConst> {
        let mc = match tok.kind() {
            SyntaxKind::KwTrue | SyntaxKind::KwFalse => {
                if *expected != MirType::Bool && *expected != MirType::Unit {
                    return None;
                }
                MirConst::Bool(tok.kind() == SyntaxKind::KwTrue)
            }
            SyntaxKind::StringLit => {
                if !matches!(expected, MirType::InlineStr(_) | MirType::Unit) {
                    return None;
                }
                let s = unescape_str(tok.text());
                if let MirType::InlineStr(cap) = expected
                    && s.len() > *cap as usize
                {
                    let msg = format!(
                        "string literal ({} bytes) exceeds `InlineStr<{cap}>` capacity",
                        s.len()
                    );
                    self.err("E0111", token_span(tok), msg, "string exceeds capacity");
                }
                MirConst::Str(s)
            }
            SyntaxKind::IntLit => {
                let Some((v, suf)) = parse_int_u64(tok.text()) else {
                    self.err(
                        "E0102",
                        token_span(tok),
                        "integer literal overflows `u64`",
                        "integer literal out of range",
                    );
                    return None;
                };
                let target_ty = match suf.and_then(int_suffix_type) {
                    Some(ty) => ty,
                    None if *expected == MirType::Unit => {
                        if v > u64::from(u32::MAX) {
                            MirType::I64
                        } else {
                            MirType::I32
                        }
                    }
                    None if expected.is_int() => expected.clone(),
                    None => return None,
                };
                if *expected != MirType::Unit && target_ty != *expected {
                    return None;
                }
                if !int_fits_nonneg(v, &target_ty) {
                    self.err(
                        "E0102",
                        token_span(tok),
                        format!(
                            "integer literal `{v}` out of range for `{}`",
                            target_ty.canonical_name()
                        ),
                        "integer literal out of range",
                    );
                    return None;
                }
                match target_ty {
                    MirType::F32 => MirConst::F32(v as f32),
                    MirType::F64 => MirConst::F64(v as f64),
                    _ => for_int_type!(&target_ty, |T, _V| v as T)?,
                }
            }
            SyntaxKind::FloatLit => {
                let (v, suf) = parse_float_f64(tok.text())?;
                let target_ty = match suf.and_then(float_suffix_type) {
                    Some(ty) => ty,
                    None if *expected == MirType::F64 => MirType::F64,
                    None if matches!(expected, MirType::F32 | MirType::Unit) => MirType::F32,
                    None => return None,
                };
                if *expected != MirType::Unit && target_ty != *expected {
                    return None;
                }
                if target_ty == MirType::F64 {
                    MirConst::F64(v)
                } else {
                    MirConst::F32(v as f32)
                }
            }
            _ => return None,
        };
        let recorded = if matches!(expected, MirType::InlineStr(_)) {
            expected.clone()
        } else {
            mc.ty()
        };
        self.token_types.insert(token_key(tok), recorded);
        Some(mc)
    }

    /// Dispatches constant evaluation across composite CST nodes and bare literal tokens.
    fn eval_const_ref(&mut self, ex: &ExprRef, expected: &MirType) -> Option<ConstVal> {
        match ex {
            ExprRef::Node(n) => self.eval_const_val(n, expected),
            ExprRef::Tok(t) => self.eval_const_token(t, expected).map(ConstVal::Scalar),
        }
    }

    /// Evaluates `[elem; N]` repeat counts in `i128` while respecting local shadowing via `is_local`.
    pub(crate) fn eval_repeat_count_expr(
        &mut self,
        ex: &ExprRef,
        is_local: &dyn Fn(&str) -> bool,
    ) -> RepeatCountEval {
        match self.eval_repeat_count_i128(ex, is_local) {
            Ok(v) if v >= 0 => {
                u64::try_from(v).map_or(RepeatCountEval::Overflow, RepeatCountEval::Count)
            }
            Ok(_) | Err(RepeatCountErr::Invalid) => RepeatCountEval::Invalid,
            Err(RepeatCountErr::Overflow) => RepeatCountEval::Overflow,
        }
    }

    /// Evaluates a compile-time integer constant expression in `i128` while respecting local shadowing.
    pub(crate) fn eval_const_i128(
        &mut self,
        ex: &ExprRef,
        is_local: &dyn Fn(&str) -> bool,
    ) -> Option<i128> {
        self.eval_repeat_count_i128(ex, is_local).ok()
    }

    /// Recursively evaluates a repeat-count expression in signed `i128` (`Overflow` vs `Invalid`).
    fn eval_repeat_count_i128(
        &mut self,
        ex: &ExprRef,
        is_local: &dyn Fn(&str) -> bool,
    ) -> Result<i128, RepeatCountErr> {
        match ex {
            ExprRef::Tok(t) => {
                if t.kind() != SyntaxKind::IntLit {
                    return Err(RepeatCountErr::Invalid);
                }
                let (v, suf) = parse_int_u64(t.text()).ok_or(RepeatCountErr::Overflow)?;
                if matches!(suf, Some("_f32" | "_f64")) {
                    return Err(RepeatCountErr::Invalid);
                }
                Ok(i128::from(v))
            }
            ExprRef::Node(node) => match node.kind() {
                SyntaxKind::ParenExpr => {
                    let inner = expr_children(node)
                        .into_iter()
                        .next()
                        .ok_or(RepeatCountErr::Invalid)?;
                    self.eval_repeat_count_i128(&inner, is_local)
                }
                SyntaxKind::Path => {
                    let name = path_text(node);
                    if is_local(&name) {
                        return Err(RepeatCountErr::Invalid);
                    }
                    let (_, cval, _) = self
                        .consts
                        .get(&name)
                        .cloned()
                        .ok_or(RepeatCountErr::Invalid)?;
                    self.used_items.insert(name);
                    const_as_i128(&cval).ok_or(RepeatCountErr::Invalid)
                }
                SyntaxKind::UnaryExpr => {
                    let op = tokens_non_trivia(node).first().map(|t| t.kind());
                    let inner = expr_children(node)
                        .into_iter()
                        .next()
                        .ok_or(RepeatCountErr::Invalid)?;
                    let v = self.eval_repeat_count_i128(&inner, is_local)?;
                    match op {
                        Some(SyntaxKind::Minus) => v.checked_neg().ok_or(RepeatCountErr::Overflow),
                        Some(SyntaxKind::Tilde) => Ok(!v),
                        _ => Err(RepeatCountErr::Invalid),
                    }
                }
                SyntaxKind::BinaryExpr => {
                    let ch = expr_children(node);
                    let op = binary_op_kind(node).ok_or(RepeatCountErr::Invalid)?;
                    if ch.len() < 2 {
                        return Err(RepeatCountErr::Invalid);
                    }
                    // Preserve `Invalid` priority over `Overflow` when combining both operands.
                    let (l, r) = match (
                        self.eval_repeat_count_i128(&ch[0], is_local),
                        self.eval_repeat_count_i128(&ch[1], is_local),
                    ) {
                        (Ok(l), Ok(r)) => (l, r),
                        (Err(RepeatCountErr::Invalid), _) | (_, Err(RepeatCountErr::Invalid)) => {
                            return Err(RepeatCountErr::Invalid);
                        }
                        _ => return Err(RepeatCountErr::Overflow),
                    };
                    eval_repeat_binop(op, l, r)
                }
                SyntaxKind::CastExpr => {
                    let target = self
                        .expr_types
                        .get(&key_of(node))
                        .cloned()
                        .or_else(|| {
                            first_child(node, SyntaxKind::Type)
                                .map(|t| self.resolve_type_node(&t, false))
                        })
                        .ok_or(RepeatCountErr::Invalid)?;
                    if !target.is_int() {
                        return Err(RepeatCountErr::Invalid);
                    }
                    let inner = expr_children(node)
                        .into_iter()
                        .next()
                        .ok_or(RepeatCountErr::Invalid)?;
                    let v = self.eval_repeat_count_i128(&inner, is_local)?;
                    match target {
                        MirType::U8 if v < 0 => Ok(i128::from((v as i64) as u8)),
                        MirType::U16 if v < 0 => Ok(i128::from((v as i64) as u16)),
                        MirType::U32 | MirType::Usize if v < 0 => Ok(i128::from((v as i64) as u32)),
                        MirType::U64 if v < 0 => Ok(i128::from((v as i64) as u64)),
                        _ if v < 0 || int_fits_type(v, &target) => Ok(v),
                        _ => Err(RepeatCountErr::Overflow),
                    }
                }
                _ => Err(RepeatCountErr::Invalid),
            },
        }
    }

    /// Evaluates a composite CST expression into a [`ConstVal`] matching `expected`.
    pub(crate) fn eval_const_val(
        &mut self,
        node: &SyntaxNode,
        expected: &MirType,
    ) -> Option<ConstVal> {
        match node.kind() {
            SyntaxKind::ParenExpr => {
                self.eval_const_ref(&expr_children(node).into_iter().next()?, expected)
            }
            SyntaxKind::SomeExpr => {
                let inner_exp = match expected {
                    MirType::Option(i) => (**i).clone(),
                    _ => MirType::Unit,
                };
                let val =
                    self.eval_const_ref(&expr_children(node).into_iter().next()?, &inner_exp)?;
                let inner_ty = if inner_exp == MirType::Unit {
                    val.ty()
                } else {
                    inner_exp
                };
                if !self.check_option_inner(&inner_ty, span_of(node)) {
                    return None;
                }
                self.expr_types
                    .insert(key_of(node), MirType::Option(Box::new(inner_ty.clone())));
                Some(ConstVal::OptionSome(inner_ty, Box::new(val)))
            }
            SyntaxKind::ArrayExpr => self.eval_const_array(node, expected),
            SyntaxKind::StructLitExpr => self.eval_const_struct(node, expected),
            SyntaxKind::CallExpr => self.eval_const_vec_ctor(node, expected),
            SyntaxKind::Path => self.eval_const_path(node, expected),
            SyntaxKind::UnaryExpr => {
                let op = tokens_non_trivia(node).first()?.kind();
                let child = expr_children(node).into_iter().next()?;
                if op == SyntaxKind::Minus
                    && let ExprRef::Tok(ref tok) = child
                    && tok.kind() == SyntaxKind::IntLit
                {
                    return self.eval_neg_int_token(tok, expected).map(ConstVal::Scalar);
                }
                let ConstVal::Scalar(c) = self.eval_const_ref(&child, expected)? else {
                    return None;
                };
                eval_scalar_unary(op, c).map(ConstVal::Scalar)
            }
            SyntaxKind::BinaryExpr => self.eval_const_binary(node, expected),
            SyntaxKind::CastExpr => {
                let target = first_child(node, SyntaxKind::Type)
                    .map(|t| self.resolve_type_node(&t, false))?;
                if *expected != MirType::Unit && *expected != target {
                    return None;
                }
                let ConstVal::Scalar(src) =
                    self.eval_const_ref(&expr_children(node).into_iter().next()?, &MirType::Unit)?
                else {
                    return None;
                };
                eval_const_cast(src, &target).map(ConstVal::Scalar)
            }
            _ => None,
        }
    }

    /// Checks an explicit `[T; exp_len]` annotation against the actual evaluated element count (`E0111`).
    fn check_const_array_len(
        &mut self,
        node: &SyntaxNode,
        exp_len: Option<u32>,
        actual: usize,
    ) -> bool {
        if let Some(el) = exp_len
            && actual as u32 != el
        {
            let msg = format!("array length mismatch: expected {el}, found {actual}");
            self.err("E0111", span_of(node), msg, "length mismatch");
            return false;
        }
        true
    }

    /// Evaluates constant `[elem; N]` repeat expressions, `[idx: val, ..]` sparse arrays, and `[e0, e1, ...]` list literals.
    fn eval_const_array(&mut self, node: &SyntaxNode, expected: &MirType) -> Option<ConstVal> {
        let inits = children_of(node, SyntaxKind::ArrayIndexInit);
        if has_token(node, SyntaxKind::DotDot) || !inits.is_empty() {
            let MirType::Array(ref exp_elem_box, exp_len) = *expected else {
                self.err(
                    "E0102",
                    span_of(node),
                    "sparse array literal requires a known `[T; N]` target type",
                    "type annotation needed",
                );
                return None;
            };
            let exp_elem = (**exp_elem_box).clone();
            if check_array_pod_budget(&exp_elem, u64::from(exp_len)).is_err() {
                let msg = format!(
                    "array length ({exp_len}) exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"
                );
                self.err(
                    "E0104",
                    span_of(node),
                    msg,
                    "array exceeds compile-time limit",
                );
                return None;
            }
            let mut seen = HashSet::new();
            let mut entries = Vec::with_capacity(inits.len());
            for init in &inits {
                let ch = expr_children(init);
                if ch.len() < 2 {
                    return None;
                }
                let idx_u32 = match self.eval_repeat_count_expr(&ch[0], &|_| false) {
                    RepeatCountEval::Count(v) => {
                        if v >= u64::from(exp_len) {
                            self.err(
                                "E0102",
                                ch[0].span(),
                                format!(
                                    "sparse array index `{v}` out of bounds for length `{exp_len}`"
                                ),
                                "index out of bounds",
                            );
                            return None;
                        }
                        let idx = v as u32;
                        if !seen.insert(idx) {
                            self.err(
                                "E0102",
                                ch[0].span(),
                                format!("duplicate index `{idx}` in sparse array literal"),
                                "duplicate sparse array index",
                            );
                            return None;
                        }
                        idx
                    }
                    RepeatCountEval::Overflow => {
                        self.err(
                            "E0104",
                            ch[0].span(),
                            format!("sparse array index exceeds maximum of {MAX_ARRAY_LEN}"),
                            "index exceeds compile-time limit",
                        );
                        return None;
                    }
                    RepeatCountEval::Invalid => {
                        self.err(
                            "E0102",
                            ch[0].span(),
                            "sparse array index must be a non-negative integer constant",
                            "expected non-negative integer constant",
                        );
                        return None;
                    }
                };
                let val = self.eval_const_ref(&ch[1], &exp_elem)?;
                if val.ty() != exp_elem
                    && !(matches!(exp_elem, MirType::InlineStr(_))
                        && matches!(val.ty(), MirType::InlineStr(_)))
                {
                    self.err_mismatch(
                        ch[1].span(),
                        "sparse array element",
                        &exp_elem,
                        &val.ty(),
                        "mismatched element type",
                    );
                    return None;
                }
                entries.push((idx_u32, val));
            }
            self.expr_types.insert(
                key_of(node),
                MirType::Array(Box::new(exp_elem.clone()), exp_len),
            );
            let def = self.default_const_val_for_type(&exp_elem);
            return Some(if entries.is_empty() {
                ConstVal::Repeat(exp_elem, Box::new(def), exp_len)
            } else {
                ConstVal::SparseArray {
                    elem_ty: exp_elem,
                    len: exp_len,
                    default: Box::new(def),
                    entries,
                }
            });
        }

        let elems_raw = expr_children(node);
        let (exp_elem, exp_len) = match expected {
            MirType::Array(e, n) => ((**e).clone(), Some(*n)),
            _ => (MirType::Unit, None),
        };

        if has_token(node, SyntaxKind::Semi) && elems_raw.len() == 2 {
            let val = self.eval_const_ref(&elems_raw[0], &exp_elem)?;
            let count_u64 = match self.eval_repeat_count_expr(&elems_raw[1], &|_| false) {
                RepeatCountEval::Count(v) => v,
                RepeatCountEval::Overflow => {
                    let msg = format!(
                        "constant array repeat count exceeds maximum of {MAX_ARRAY_LEN} elements"
                    );
                    self.err(
                        "E0104",
                        span_of(node),
                        msg,
                        "array exceeds compile-time limit",
                    );
                    return None;
                }
                RepeatCountEval::Invalid => return None,
            };
            let elem_ty = if exp_elem == MirType::Unit {
                val.ty()
            } else {
                exp_elem
            };
            let Ok(count) = check_array_pod_budget(&elem_ty, count_u64) else {
                let msg = format!(
                    "constant array repeat count ({count_u64}) exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"
                );
                self.err(
                    "E0104",
                    span_of(node),
                    msg,
                    "array exceeds compile-time limit",
                );
                return None;
            };
            if !self.check_const_array_len(node, exp_len, count as usize) {
                return None;
            }
            self.expr_types.insert(
                key_of(node),
                MirType::Array(Box::new(elem_ty.clone()), count),
            );
            return Some(ConstVal::Repeat(elem_ty, Box::new(val), count));
        }

        if elems_raw.len() as u64 > u64::from(MAX_ARRAY_LEN) {
            let msg = format!(
                "array length ({}) exceeds maximum of {MAX_ARRAY_LEN} elements",
                elems_raw.len()
            );
            self.err(
                "E0104",
                span_of(node),
                msg,
                "array exceeds compile-time element limit",
            );
            return None;
        }
        if !self.check_const_array_len(node, exp_len, elems_raw.len()) {
            return None;
        }
        if elems_raw.is_empty() && exp_elem == MirType::Unit {
            return None;
        }
        let mut elem_ty = exp_elem;
        let mut out = Vec::with_capacity(elems_raw.len());
        for e in &elems_raw {
            let v = self.eval_const_ref(e, &elem_ty)?;
            if elem_ty == MirType::Unit {
                elem_ty = v.ty();
            } else if v.ty() != elem_ty && !matches!(elem_ty, MirType::InlineStr(_)) {
                return None;
            }
            out.push(v);
        }
        if check_array_pod_budget(&elem_ty, out.len() as u64).is_err() {
            let msg = format!("array byte size exceeds maximum of {MAX_POD_BYTES} bytes");
            self.err(
                "E0104",
                span_of(node),
                msg,
                "array exceeds compile-time POD size limit",
            );
            return None;
        }
        self.expr_types.insert(
            key_of(node),
            MirType::Array(Box::new(elem_ty.clone()), out.len() as u32),
        );
        Some(ConstVal::Array(elem_ty, out))
    }

    /// Evaluates a constant `Struct { field: val, ... }` or `Enum::Variant { ... }` literal.
    fn eval_const_struct(&mut self, node: &SyntaxNode, expected: &MirType) -> Option<ConstVal> {
        let name = path_text(&first_child(node, SyntaxKind::Path)?);
        if let Some((ename, vname)) = name.split_once("::")
            && let Some(et) = self.enums.get(ename).cloned()
            && let MirType::TaggedEnum {
                size,
                ref variants,
                ..
            } = et
        {
            if *expected != MirType::Unit && *expected != et {
                return None;
            }
            let var = variants.iter().find(|v| v.name == vname)?.clone();
            self.used_items.insert(ename.to_owned());
            let mut bytes = vec![0u8; size as usize];
            if !bytes.is_empty() {
                bytes[0] = var.discriminant;
            }
            if let Some(pdefs) = self
                .tagged_variant_defaults
                .get(&(ename.to_owned(), var.discriminant))
            {
                let start = var.payload_offset as usize;
                let end = start.saturating_add(pdefs.len()).min(bytes.len());
                if end > start {
                    bytes[start..end].copy_from_slice(&pdefs[..end - start]);
                }
            }
            let mut field_writes = Vec::new();
            if let Some(fil) = first_child(node, SyntaxKind::FieldInitList) {
                for fi in children_of(&fil, SyntaxKind::FieldInit) {
                    let Some(ftok) = first_ident(&fi) else {
                        continue;
                    };
                    let fname = ftok.text();
                    let Some(f) = find_field(&var.fields, fname) else {
                        self.err_field(span_of(&fi), &name, fname);
                        return None;
                    };
                    let fval =
                        self.eval_const_ref(&expr_children(&fi).into_iter().next()?, &f.ty)?;
                    self.write_const_val_bytes(&mut bytes, f.offset as usize, &f.ty, &fval);
                    field_writes.push((f.offset, fval));
                }
            }
            self.expr_types.insert(key_of(node), et.clone());
            return Some(ConstVal::Struct {
                ty: et,
                bytes,
                field_writes,
            });
        }
        let st_ty = self.structs.get(&name)?.clone();
        if *expected != MirType::Unit && *expected != st_ty {
            return None;
        }
        self.used_items.insert(name.clone());
        let MirType::Struct { ref fields, .. } = st_ty else {
            return None;
        };
        let fields = fields.clone();
        let mut bytes = self.struct_default_bytes(&name, st_ty.size());
        let mut field_writes = Vec::new();
        if let Some(fil) = first_child(node, SyntaxKind::FieldInitList) {
            for fi in children_of(&fil, SyntaxKind::FieldInit) {
                let Some(ftok) = first_ident(&fi) else {
                    continue;
                };
                let fname = ftok.text();
                let Some(f) = find_field(&fields, fname) else {
                    self.err_field(span_of(&fi), &name, fname);
                    return None;
                };
                let fval = self.eval_const_ref(&expr_children(&fi).into_iter().next()?, &f.ty)?;
                self.write_const_val_bytes(&mut bytes, f.offset as usize, &f.ty, &fval);
                field_writes.push((f.offset, fval));
            }
        }
        self.expr_types.insert(key_of(node), st_ty.clone());
        Some(ConstVal::Struct {
            ty: st_ty,
            bytes,
            field_writes,
        })
    }

    /// Evaluates a constant `vec2`/`vec3`/`vec4`/`quat` constructor call (including splat/sub-vector forms).
    fn eval_const_vec_ctor(&mut self, node: &SyntaxNode, expected: &MirType) -> Option<ConstVal> {
        let name = path_text(&first_child(node, SyntaxKind::Path)?);
        if !matches!(name.as_str(), "vec2" | "vec3" | "vec4" | "quat") {
            return None;
        }
        let mut floats = Vec::new();
        for ch in expr_children(&first_child(node, SyntaxKind::ArgList)?) {
            match self.eval_const_ref(&ch, &MirType::F32)? {
                ConstVal::Scalar(MirConst::F32(f)) => floats.push(f),
                ConstVal::Scalar(MirConst::Vec2(v)) => floats.extend(v),
                ConstVal::Scalar(MirConst::Vec3(v)) => floats.extend(v),
                ConstVal::Scalar(MirConst::Vec4(v)) => floats.extend(v),
                _ => return None,
            }
        }
        let mc = match (name.as_str(), floats.as_slice()) {
            ("vec2", [s]) => MirConst::Vec2([*s, *s]),
            ("vec2", [x, y]) => MirConst::Vec2([*x, *y]),
            ("vec3", [s]) => MirConst::Vec3([*s, *s, *s]),
            ("vec3", [x, y, z]) => MirConst::Vec3([*x, *y, *z]),
            ("vec4", [s]) => MirConst::Vec4([*s, *s, *s, *s]),
            ("vec4", [x, y, z, w]) => MirConst::Vec4([*x, *y, *z, *w]),
            ("quat", [x, y, z, w]) => MirConst::Quat([*x, *y, *z, *w]),
            _ => return None,
        };
        (*expected == MirType::Unit || mc.ty() == *expected).then_some(ConstVal::Scalar(mc))
    }

    /// Evaluates a constant path (`None`, module `const`, built-in `vec3::UP`, or `Enum::Variant`).
    fn eval_const_path(&mut self, node: &SyntaxNode, expected: &MirType) -> Option<ConstVal> {
        let txt = path_text(node);
        if txt == "None" {
            return match expected {
                MirType::Option(inner) => Some(ConstVal::OptionNone((**inner).clone())),
                _ => None,
            };
        }
        if let Some((cty, cval, _)) = self.const_vals.get(&txt).cloned() {
            self.used_items.insert(txt);
            return (*expected == MirType::Unit || cty == *expected).then_some(cval);
        }
        if let Some(c) = self.eval_builtin_vec_const(&txt, expected) {
            return (*expected == MirType::Unit || c.ty() == *expected)
                .then_some(ConstVal::Scalar(c));
        }
        if let Some((ename, vname)) = txt.split_once("::") {
            match self.enums.get(ename).cloned() {
                Some(ref ety @ MirType::Enum { ref variants, .. }) => {
                    if let Some((_, d)) = variants.iter().find(|(vn, _)| vn == vname)
                        && (*expected == MirType::Unit || *ety == *expected)
                    {
                        self.used_items.insert(ename.to_owned());
                        return Some(ConstVal::Scalar(MirConst::EnumVariant {
                            enum_name: ename.to_owned(),
                            discriminant: *d,
                            ty: ety.clone(),
                        }));
                    }
                }
                Some(
                    ref ety @ MirType::TaggedEnum {
                        size,
                        ref variants,
                        ..
                    },
                ) => {
                    if let Some(v) = variants.iter().find(|v| v.name == vname)
                        && v.fields.is_empty()
                        && (*expected == MirType::Unit || *ety == *expected)
                    {
                        self.used_items.insert(ename.to_owned());
                        let mut bytes = vec![0u8; size as usize];
                        if !bytes.is_empty() {
                            bytes[0] = v.discriminant;
                        }
                        return Some(ConstVal::Struct {
                            ty: ety.clone(),
                            bytes,
                            field_writes: Vec::new(),
                        });
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Evaluates a constant binary expression, promoting an unsuffixed numeric LHS when the RHS is typed.
    fn eval_const_binary(&mut self, node: &SyntaxNode, expected: &MirType) -> Option<ConstVal> {
        let ch = expr_children(node);
        let op = binary_op_kind(node)?;
        if ch.len() < 2 {
            return None;
        }
        let class = binary_op_class(Some(op));
        let hint = binary_lhs_hint(class, expected);
        let mut lval = self.eval_const_ref(&ch[0], &hint)?;
        let lty = lval.ty();
        let r_hint = if matches!(op, SyntaxKind::Star | SyntaxKind::Slash)
            && matches!(lty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
        {
            MirType::F32
        } else if class == super::builtins::BinOpClass::Cmp
            && is_unsuffixed_num_expr(&ch[0])
            && (lty == MirType::I32 || lty == MirType::F32)
        {
            MirType::Unit
        } else {
            lty.clone()
        };
        let rval = self.eval_const_ref(&ch[1], &r_hint)?;
        let rty = rval.ty();
        if is_unsuffixed_num_expr(&ch[0])
            && lty != rty
            && ((lty == MirType::I32 && rty.is_int())
                || (lty == MirType::F32 && rty == MirType::F64))
        {
            lval = self.eval_const_ref(&ch[0], &rty)?;
        }
        let (ConstVal::Scalar(lc), ConstVal::Scalar(rc)) = (lval, rval) else {
            return None;
        };
        let out = eval_scalar_binary(op, lc, rc)?;
        (*expected == MirType::Unit || out.ty() == *expected).then_some(ConstVal::Scalar(out))
    }

    /// Evaluates a negated integer literal `-tok` directly in `i128` range (so `-128_i8` succeeds).
    fn eval_neg_int_token(&mut self, tok: &SyntaxToken, expected: &MirType) -> Option<MirConst> {
        let Some((v, suf)) = parse_int_u64(tok.text()) else {
            self.err(
                "E0102",
                token_span(tok),
                "integer literal overflows `u64`",
                "integer literal out of range",
            );
            return None;
        };
        let target_ty = match suf.and_then(int_suffix_type) {
            Some(ty) => ty,
            None if *expected == MirType::Unit => {
                if v > (i32::MAX as u64) + 1 {
                    MirType::I64
                } else {
                    MirType::I32
                }
            }
            None if expected.is_int() => expected.clone(),
            None => return None,
        };
        if *expected != MirType::Unit && target_ty != *expected {
            return None;
        }
        if !int_fits_negated(v, &target_ty) {
            self.err(
                "E0102",
                token_span(tok),
                format!(
                    "negated integer literal `-{v}` out of range for `{}`",
                    target_ty.canonical_name()
                ),
                "integer literal out of range",
            );
            return None;
        }
        let mc = match target_ty {
            MirType::I8 => MirConst::I8(0i8.wrapping_sub(v as i8)),
            MirType::I16 => MirConst::I16(0i16.wrapping_sub(v as i16)),
            MirType::I32 => MirConst::I32(0i32.wrapping_sub(v as i32)),
            MirType::I64 => MirConst::I64(0i64.wrapping_sub(v as i64)),
            MirType::F32 => MirConst::F32(-(v as f32)),
            MirType::F64 => MirConst::F64(-(v as f64)),
            _ => return None,
        };
        self.token_types.insert(token_key(tok), mc.ty());
        Some(mc)
    }

    /// Resolves built-in vector/quaternion/matrix constants (`vec3::UP`, `quat::IDENTITY`, ...).
    pub(crate) fn eval_builtin_vec_const(
        &self,
        path: &str,
        _expected: &MirType,
    ) -> Option<MirConst> {
        lookup_vec_const(path)
    }

    /// Returns the deterministic zero/identity default [`MirConst`] for a scalar/vector/enum type.
    ///
    /// `quat` defaults to `[0, 0, 0, 1]` and `mat4` defaults to the identity matrix so omitted
    /// transform fields are always valid orientations.
    pub(crate) fn default_const_for_type(&self, ty: &MirType) -> MirConst {
        match ty {
            MirType::Unit => MirConst::Unit,
            MirType::Bool => MirConst::Bool(false),
            MirType::U8 => MirConst::U8(0),
            MirType::I8 => MirConst::I8(0),
            MirType::U16 => MirConst::U16(0),
            MirType::I16 => MirConst::I16(0),
            MirType::U32 => MirConst::U32(0),
            MirType::I32 => MirConst::I32(0),
            MirType::U64 => MirConst::U64(0),
            MirType::I64 => MirConst::I64(0),
            MirType::Usize => MirConst::Usize(0),
            MirType::F32 => MirConst::F32(0.0),
            MirType::F64 => MirConst::F64(0.0),
            MirType::Vec2 => MirConst::Vec2([0.0; 2]),
            MirType::Vec3 => MirConst::Vec3([0.0; 3]),
            MirType::Vec4 => MirConst::Vec4([0.0; 4]),
            MirType::Quat => MirConst::Quat([0.0, 0.0, 0.0, 1.0]),
            MirType::Mat4 => MirConst::Mat4([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            MirType::InlineStr(_) => MirConst::Str(String::new()),
            MirType::Entity => MirConst::EntityPlaceholder,
            MirType::Enum { name, variants } => MirConst::EnumVariant {
                enum_name: name.clone(),
                discriminant: variants.first().map_or(0, |v| v.1),
                ty: ty.clone(),
            },
            _ => MirConst::Unit,
        }
    }

    /// Synthesizes the default [`ConstVal`] for any POD type (`Option`, `[T; N]`, struct, scalar).
    pub(crate) fn default_const_val_for_type(&self, ty: &MirType) -> ConstVal {
        match ty {
            MirType::Option(inner) => ConstVal::OptionNone((**inner).clone()),
            MirType::Array(elem, len) if check_array_pod_budget(elem, u64::from(*len)).is_ok() => {
                ConstVal::Repeat(
                    (**elem).clone(),
                    Box::new(self.default_const_val_for_type(elem)),
                    *len,
                )
            }
            MirType::Array(elem, _) => ConstVal::Array((**elem).clone(), Vec::new()),
            MirType::Struct { name, .. } | MirType::TaggedEnum { name, .. } => ConstVal::Struct {
                ty: ty.clone(),
                bytes: self.struct_default_bytes(name, ty.size()),
                field_writes: Vec::new(),
            },
            _ => ConstVal::Scalar(self.default_const_for_type(ty)),
        }
    }

    /// Returns the pre-baked default byte buffer for struct `name`, or zero-filled `size` bytes.
    fn struct_default_bytes(&self, name: &str, size: u32) -> Vec<u8> {
        self.struct_defaults.get(name).cloned().unwrap_or_else(|| {
            if size <= MAX_POD_BYTES {
                vec![0u8; size as usize]
            } else {
                Vec::new()
            }
        })
    }

    /// Serializes a [`ConstVal`] into `buf[off..]` using Kratu's little-endian `#[repr(C)]` ABI.
    ///
    /// For `ConstVal::Repeat`, writes the first element once and doubles it via `copy_within` in
    /// `O(log N)` copies so 1 MiB default arrays serialize in microseconds.
    pub(super) fn write_const_val_bytes(
        &self,
        buf: &mut [u8],
        off: usize,
        ty: &MirType,
        val: &ConstVal,
    ) {
        match val {
            ConstVal::Scalar(mc) => self.write_const_bytes(buf, off, ty, mc),
            ConstVal::OptionNone(inner) if off < buf.len() => match inner {
                MirType::Bool => buf[off] = 2,
                MirType::Enum { .. } | MirType::TaggedEnum { .. } => buf[off] = 255,
                MirType::Entity if off + 8 <= buf.len() => buf[off..off + 8].fill(0),
                _ => buf[off] = 0,
            },
            ConstVal::OptionSome(inner, inner_val) if off < buf.len() => match inner {
                MirType::Bool => {
                    if let ConstVal::Scalar(MirConst::Bool(b)) = inner_val.as_ref() {
                        buf[off] = u8::from(*b);
                    }
                }
                MirType::Enum { .. } => {
                    if let ConstVal::Scalar(MirConst::EnumVariant { discriminant, .. }) =
                        inner_val.as_ref()
                    {
                        buf[off] = *discriminant;
                    }
                }
                MirType::TaggedEnum { .. } | MirType::Entity => {
                    self.write_const_val_bytes(buf, off, inner, inner_val);
                }
                _ => {
                    let (_, _, value_offset) = MirType::pod_option_layout(inner);
                    buf[off] = 1;
                    self.write_const_val_bytes(buf, off + value_offset as usize, inner, inner_val);
                }
            },
            ConstVal::Array(elem_ty, elems) => {
                let stride = elem_ty.size() as usize;
                for (idx, elem) in elems.iter().enumerate() {
                    self.write_const_val_bytes(buf, off + idx * stride, elem_ty, elem);
                }
            }
            ConstVal::Repeat(elem_ty, elem, count) => {
                let (count, stride) = (*count as usize, elem_ty.size() as usize);
                if let Some(total) = count.checked_mul(stride)
                    && count > 0
                    && stride > 0
                    && off.checked_add(total).is_some_and(|end| end <= buf.len())
                {
                    self.write_const_val_bytes(buf, off, elem_ty, elem);
                    let mut filled = stride;
                    while filled < total {
                        let chunk = filled.min(total - filled);
                        buf.copy_within(off..off + chunk, off + filled);
                        filled += chunk;
                    }
                }
            }
            ConstVal::SparseArray {
                elem_ty,
                len,
                default,
                entries,
            } => {
                let (count, stride) = (*len as usize, elem_ty.size() as usize);
                if let Some(total) = count.checked_mul(stride)
                    && count > 0
                    && stride > 0
                    && off.checked_add(total).is_some_and(|end| end <= buf.len())
                {
                    self.write_const_val_bytes(buf, off, elem_ty, default);
                    let mut filled = stride;
                    while filled < total {
                        let chunk = filled.min(total - filled);
                        buf.copy_within(off..off + chunk, off + filled);
                        filled += chunk;
                    }
                    for (idx, val) in entries {
                        let idx = *idx as usize;
                        if idx < count {
                            self.write_const_val_bytes(buf, off + idx * stride, elem_ty, val);
                        }
                    }
                }
            }
            ConstVal::Struct { bytes, .. } if off + bytes.len() <= buf.len() => {
                buf[off..off + bytes.len()].copy_from_slice(bytes);
            }
            _ => {}
        }
    }

    /// Serializes a scalar, vector, `mat4`, `InlineStr<N>`, or nested `struct` constant at `buf[off..]`.
    fn write_const_bytes(&self, buf: &mut [u8], off: usize, ty: &MirType, val: &MirConst) {
        if let MirType::Option(inner) = ty {
            if off < buf.len() {
                match inner.as_ref() {
                    MirType::Bool => buf[off] = 2,
                    MirType::Enum { .. } | MirType::TaggedEnum { .. } => buf[off] = 255,
                    _ => {}
                }
            }
            return;
        }
        if let MirType::Struct { name, .. } | MirType::TaggedEnum { name, .. } = ty {
            if let Some(def) = self.struct_defaults.get(name)
                && off + def.len() <= buf.len()
            {
                buf[off..off + def.len()].copy_from_slice(def);
            }
            return;
        }
        let slice: &[u8] = match val {
            MirConst::Bool(b) => &[u8::from(*b)],
            MirConst::U8(v) => &[*v],
            MirConst::I8(v) => &v.to_le_bytes(),
            MirConst::U16(v) => &v.to_le_bytes(),
            MirConst::I16(v) => &v.to_le_bytes(),
            MirConst::U32(v) => &v.to_le_bytes(),
            MirConst::I32(v) => &v.to_le_bytes(),
            MirConst::U64(v) => &v.to_le_bytes(),
            MirConst::I64(v) => &v.to_le_bytes(),
            MirConst::EntityPlaceholder => &0u64.to_le_bytes(),
            MirConst::F32(v) => &v.to_le_bytes(),
            MirConst::F64(v) => &v.to_le_bytes(),
            MirConst::EnumVariant { discriminant, .. } => &[*discriminant],
            MirConst::Vec2(v) => return write_f32_lanes(buf, off, v),
            MirConst::Vec3(v) => return write_f32_lanes(buf, off, v),
            MirConst::Vec4(v) | MirConst::Quat(v) => return write_f32_lanes(buf, off, v),
            MirConst::Mat4(v) => return write_f32_lanes(buf, off, v),
            MirConst::Str(s) => {
                if let MirType::InlineStr(cap) = ty
                    && off + 4 + (*cap as usize) <= buf.len()
                {
                    let n = s.len().min(*cap as usize);
                    buf[off..off + 4].copy_from_slice(&(n as u32).to_le_bytes());
                    buf[off + 4..off + 4 + n].copy_from_slice(&s.as_bytes()[..n]);
                }
                return;
            }
            _ => return,
        };
        if off + slice.len() <= buf.len() {
            buf[off..off + slice.len()].copy_from_slice(slice);
        }
    }
}

/// Writes a slice of `f32` vector/matrix lanes in little-endian order into `buf[off..]`.
fn write_f32_lanes(buf: &mut [u8], off: usize, lanes: &[f32]) {
    for (i, f) in lanes.iter().enumerate() {
        let p = off + i * 4;
        if p + 4 <= buf.len() {
            buf[p..p + 4].copy_from_slice(&f.to_le_bytes());
        }
    }
}

/// Checks whether non-negated magnitude `v` fits in `ty` (`P1 #15`).
pub(super) fn int_fits_nonneg(v: u64, ty: &MirType) -> bool {
    match ty {
        MirType::U8 => v <= u64::from(u8::MAX),
        MirType::I8 => v <= i8::MAX as u64,
        MirType::U16 => v <= u64::from(u16::MAX),
        MirType::I16 => v <= i16::MAX as u64,
        MirType::U32 | MirType::Usize => v <= u64::from(u32::MAX),
        MirType::I32 => v <= i32::MAX as u64,
        MirType::U64 => true,
        MirType::I64 => v <= i64::MAX as u64,
        MirType::F32 | MirType::F64 => true,
        _ => false,
    }
}

/// Checks whether negated magnitude `-mag` fits in signed/float `ty` (rejecting unary `-` on unsigned).
pub(super) fn int_fits_negated(mag: u64, ty: &MirType) -> bool {
    match ty {
        MirType::I8 => mag <= (i8::MAX as u64) + 1,
        MirType::I16 => mag <= (i16::MAX as u64) + 1,
        MirType::I32 => mag <= (i32::MAX as u64) + 1,
        MirType::I64 => mag <= (i64::MAX as u64) + 1,
        MirType::F32 | MirType::F64 => true,
        _ => false,
    }
}

/// Evaluates checked `i128` arithmetic and bit-shifts for `[elem; N]` repeat counts.
fn eval_repeat_binop(op: SyntaxKind, l: i128, r: i128) -> Result<i128, RepeatCountErr> {
    match op {
        SyntaxKind::Plus => l.checked_add(r).ok_or(RepeatCountErr::Overflow),
        SyntaxKind::Minus => l.checked_sub(r).ok_or(RepeatCountErr::Overflow),
        SyntaxKind::Star => l.checked_mul(r).ok_or(RepeatCountErr::Overflow),
        SyntaxKind::Slash if r != 0 => l.checked_div(r).ok_or(RepeatCountErr::Overflow),
        SyntaxKind::Percent if r != 0 => l.checked_rem(r).ok_or(RepeatCountErr::Overflow),
        SyntaxKind::Amp => Ok(l & r),
        SyntaxKind::Pipe => Ok(l | r),
        SyntaxKind::Caret => Ok(l ^ r),
        SyntaxKind::Shl if r >= 0 => {
            if r >= 64 {
                if l == 0 {
                    Ok(0)
                } else {
                    Err(RepeatCountErr::Overflow)
                }
            } else {
                l.checked_mul(1i128 << (r as u32))
                    .ok_or(RepeatCountErr::Overflow)
            }
        }
        SyntaxKind::Shr if r >= 0 => Ok(if r >= 128 {
            if l < 0 { -1 } else { 0 }
        } else {
            l >> (r as u32)
        }),
        _ => Err(RepeatCountErr::Invalid),
    }
}

/// Evaluates unary `-`, `!`, and `~` on scalar and vector constants.
fn eval_scalar_unary(op: SyntaxKind, c: MirConst) -> Option<MirConst> {
    Some(match (op, c) {
        (SyntaxKind::Minus, MirConst::F32(v)) => MirConst::F32(-v),
        (SyntaxKind::Minus, MirConst::F64(v)) => MirConst::F64(-v),
        (SyntaxKind::Minus, MirConst::I8(v)) => MirConst::I8(v.wrapping_neg()),
        (SyntaxKind::Minus, MirConst::I16(v)) => MirConst::I16(v.wrapping_neg()),
        (SyntaxKind::Minus, MirConst::I32(v)) => MirConst::I32(v.wrapping_neg()),
        (SyntaxKind::Minus, MirConst::I64(v)) => MirConst::I64(v.wrapping_neg()),
        (SyntaxKind::Minus, MirConst::Vec2(v)) => MirConst::Vec2(v.map(|x| -x)),
        (SyntaxKind::Minus, MirConst::Vec3(v)) => MirConst::Vec3(v.map(|x| -x)),
        (SyntaxKind::Minus, MirConst::Vec4(v)) => MirConst::Vec4(v.map(|x| -x)),
        (SyntaxKind::Bang, MirConst::Bool(b)) => MirConst::Bool(!b),
        (SyntaxKind::Tilde, MirConst::U8(v)) => MirConst::U8(!v),
        (SyntaxKind::Tilde, MirConst::I8(v)) => MirConst::I8(!v),
        (SyntaxKind::Tilde, MirConst::U16(v)) => MirConst::U16(!v),
        (SyntaxKind::Tilde, MirConst::I16(v)) => MirConst::I16(!v),
        (SyntaxKind::Tilde, MirConst::U32(v)) => MirConst::U32(!v),
        (SyntaxKind::Tilde, MirConst::I32(v)) => MirConst::I32(!v),
        (SyntaxKind::Tilde, MirConst::U64(v)) => MirConst::U64(!v),
        (SyntaxKind::Tilde, MirConst::I64(v)) => MirConst::I64(!v),
        _ => return None,
    })
}

/// Evaluates explicit compile-time `src as target` casts across `bool`, integers, and floats.
fn eval_const_cast(src: MirConst, target: &MirType) -> Option<MirConst> {
    match (src, target) {
        (MirConst::Bool(b), MirType::U8) => Some(MirConst::U8(u8::from(b))),
        (MirConst::Bool(b), MirType::I32) => Some(MirConst::I32(i32::from(b))),
        (MirConst::Bool(b), MirType::U32) => Some(MirConst::U32(u32::from(b))),
        (MirConst::F32(v), MirType::F32) => Some(MirConst::F32(v)),
        (MirConst::F32(v), MirType::F64) => Some(MirConst::F64(f64::from(v))),
        (MirConst::F64(v), MirType::F32) => Some(MirConst::F32(v as f32)),
        (MirConst::F64(v), MirType::F64) => Some(MirConst::F64(v)),
        (MirConst::F32(v), t) if t.is_int() => for_int_type!(t, |T, _V| f64::from(v) as T),
        (MirConst::F64(v), t) if t.is_int() => for_int_type!(t, |T, _V| v as T),
        (c, MirType::F32) if c.ty().is_int() => Some(MirConst::F32(const_as_i128(&c)? as f32)),
        (c, MirType::F64) if c.ty().is_int() => Some(MirConst::F64(const_as_i128(&c)? as f64)),
        (c, t) if c.ty().is_int() && t.is_int() => int_from_i128(const_as_i128(&c)?, t),
        _ => None,
    }
}

/// Widens any integer `MirConst` to `i128` for uniform constant arithmetic.
fn const_as_i128(c: &MirConst) -> Option<i128> {
    Some(match c {
        MirConst::U8(v) => i128::from(*v),
        MirConst::I8(v) => i128::from(*v),
        MirConst::U16(v) => i128::from(*v),
        MirConst::I16(v) => i128::from(*v),
        MirConst::U32(v) => i128::from(*v),
        MirConst::I32(v) => i128::from(*v),
        MirConst::U64(v) => i128::from(*v),
        MirConst::I64(v) => i128::from(*v),
        MirConst::Usize(v) => *v as i128,
        _ => return None,
    })
}

/// Truncates/wraps an `i128` value into a concrete integer `MirConst` variant.
fn int_from_i128(v: i128, target: &MirType) -> Option<MirConst> {
    for_int_type!(target, |T, _V| v as T)
}

/// Returns `true` if `v` fits without loss in integer type `target`.
fn int_fits_type(v: i128, target: &MirType) -> bool {
    match target {
        MirType::U8 => u8::try_from(v).is_ok(),
        MirType::I8 => i8::try_from(v).is_ok(),
        MirType::U16 => u16::try_from(v).is_ok(),
        MirType::I16 => i16::try_from(v).is_ok(),
        MirType::U32 => u32::try_from(v).is_ok(),
        MirType::I32 => i32::try_from(v).is_ok(),
        MirType::U64 => u64::try_from(v).is_ok(),
        MirType::I64 => i64::try_from(v).is_ok(),
        MirType::Usize => usize::try_from(v).is_ok(),
        _ => false,
    }
}

/// Evaluates component-wise vector `+`, `-`, `==`, and `!=` on constant `f32` vectors.
fn eval_vec_pair<const N: usize>(
    op: SyntaxKind,
    a: [f32; N],
    b: [f32; N],
    wrap: fn([f32; N]) -> MirConst,
) -> Option<MirConst> {
    match op {
        SyntaxKind::Plus => Some(wrap(core::array::from_fn(|i| a[i] + b[i]))),
        SyntaxKind::Minus => Some(wrap(core::array::from_fn(|i| a[i] - b[i]))),
        SyntaxKind::EqEq => Some(MirConst::Bool(a == b)),
        SyntaxKind::Ne => Some(MirConst::Bool(a != b)),
        _ => None,
    }
}

/// Evaluates constant vector-scalar `*` and `/`.
fn eval_vec_scale<const N: usize>(
    op: SyntaxKind,
    a: [f32; N],
    s: f32,
    wrap: fn([f32; N]) -> MirConst,
) -> Option<MirConst> {
    match op {
        SyntaxKind::Star => Some(wrap(a.map(|x| x * s))),
        SyntaxKind::Slash => Some(wrap(a.map(|x| x / s))),
        _ => None,
    }
}

/// Evaluates constant binary operators across booleans, floats, vectors, and integers.
fn eval_scalar_binary(op: SyntaxKind, lhs: MirConst, rhs: MirConst) -> Option<MirConst> {
    match (lhs, rhs) {
        (MirConst::Bool(a), MirConst::Bool(b)) => Some(MirConst::Bool(match op {
            SyntaxKind::AndAnd => a && b,
            SyntaxKind::OrOr => a || b,
            SyntaxKind::EqEq => a == b,
            SyntaxKind::Ne => a != b,
            _ => return None,
        })),
        (MirConst::F32(a), MirConst::F32(b)) => eval_float_binop!(op, a, b, F32),
        (MirConst::F64(a), MirConst::F64(b)) => eval_float_binop!(op, a, b, F64),
        (MirConst::Vec2(a), MirConst::Vec2(b)) => eval_vec_pair(op, a, b, MirConst::Vec2),
        (MirConst::Vec2(a), MirConst::F32(s)) => eval_vec_scale(op, a, s, MirConst::Vec2),
        (MirConst::Vec3(a), MirConst::Vec3(b)) => eval_vec_pair(op, a, b, MirConst::Vec3),
        (MirConst::Vec3(a), MirConst::F32(s)) => eval_vec_scale(op, a, s, MirConst::Vec3),
        (MirConst::Vec4(a), MirConst::Vec4(b)) => eval_vec_pair(op, a, b, MirConst::Vec4),
        (MirConst::Vec4(a), MirConst::F32(s)) => eval_vec_scale(op, a, s, MirConst::Vec4),
        (l, r) if l.ty() == r.ty() && l.ty().is_int() => {
            let ty = l.ty();
            let (a, b) = (const_as_i128(&l)?, const_as_i128(&r)?);
            let bits = ty.size().saturating_mul(8).max(1);
            match op {
                SyntaxKind::EqEq => Some(MirConst::Bool(a == b)),
                SyntaxKind::Ne => Some(MirConst::Bool(a != b)),
                SyntaxKind::Lt => Some(MirConst::Bool(a < b)),
                SyntaxKind::Le => Some(MirConst::Bool(a <= b)),
                SyntaxKind::Gt => Some(MirConst::Bool(a > b)),
                SyntaxKind::Ge => Some(MirConst::Bool(a >= b)),
                SyntaxKind::Plus => int_from_i128(a.wrapping_add(b), &ty),
                SyntaxKind::Minus => int_from_i128(a.wrapping_sub(b), &ty),
                SyntaxKind::Star => int_from_i128(a.wrapping_mul(b), &ty),
                SyntaxKind::Slash if b != 0 => int_from_i128(a.wrapping_div(b), &ty),
                SyntaxKind::Percent if b != 0 => int_from_i128(a.wrapping_rem(b), &ty),
                SyntaxKind::Amp => int_from_i128(a & b, &ty),
                SyntaxKind::Pipe => int_from_i128(a | b, &ty),
                SyntaxKind::Caret => int_from_i128(a ^ b, &ty),
                SyntaxKind::Shl => int_from_i128(a.wrapping_shl((b as u32) % bits), &ty),
                SyntaxKind::Shr => int_from_i128(a.wrapping_shr((b as u32) % bits), &ty),
                _ => None,
            }
        }
        _ => None,
    }
}
