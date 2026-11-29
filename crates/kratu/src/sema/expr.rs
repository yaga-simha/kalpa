//! Expression typing, l-value mutability checking, method/call dispatch, `if let` optional-column
//! aliasing, and `match` exhaustiveness checking.
//!
//! # Intent
//! Type-check every Kratu expression and assignment target while keeping script authoring
//! ergonomic (e.g., inferring unsuffixed `1` or `2.5` from context) and caching every resolved
//! type, call target, method target, and optional-column alias in `SemaCtx` for MIR lowering.
//!
//! # How It Delivers
//! All methods here extend `BodyChecker` (defined in `check.rs`):
//! - **Bidirectional literal inference:** `check_expr_token` propagates `expected` into unsuffixed
//!   integer (`42`) and float (`1.5`) literals, and `check_binary_expr` / `check_math_intrinsic`
//!   re-check an unsuffixed numeric LHS when the RHS has a concrete width (e.g. `1 + count_u32`).
//! - **Single-lane swizzle writes:** `v.x = 1.0` records the node in `swizzle_lvalues` so MIR
//!   lowers it to an in-place lane store; multi-lane l-values like `v.xy = ...` fail with `E0106`.
//! - **`if let Some(x) = c.opt_col` aliasing:** When the scrutinee is an optional query column
//!   (`?&T` / `?&mut T`), `resolve_opt_col_ref` records `x` in `query_opt_aliases` so writes to `x`
//!   mutate the archetype column in place rather than a stack copy.
//! - **Exhaustive `match` (`E0112`):** Without a `_` wildcard arm, `match` must cover every variant
//!   of `bool`, `Option<T>`, or `#[repr(u8)] enum`.
//!
//! # Constraints & Order of Operations
//! - Every checked composite expression inserts its [`MirType`] into `SemaCtx::expr_types` at
//!   the end of `check_expr_node`; every literal token inserts into `SemaCtx::token_types`.
//! - `InputSnapshot` methods (`is_pressed`, `just_pressed`, `mouse_pressed`) resolve `Key::*` and
//!   `MouseButton::*` bit indices at compile time so JIT reads a single bitboard word with zero
//!   string lookups.
//!
//! # Outcomes
//! Populates `expr_types`, `token_types`, `call_targets`, `method_targets`, `query_opt_aliases`,
//! and `swizzle_lvalues` on `SemaCtx`.
//!
//! # Example
//! ```text
//! // `if let Some(sh) = c.shield` over `sh: ?&mut Shield`:
//! //   1. `resolve_opt_col_ref` sees `c.shield` is `OptWrite`.
//! //   2. `query_opt_aliases` records `IfExpr -> "sh"`.
//! //   3. `sh.hp -= 10.0;` mutates the ECS column directly rather than a temporary copy!
//! ```

use std::ops::Range;

use super::builtins::{
    BinOpClass, binary_op_class, float_suffix_type, int_suffix_type, lookup_gizmo_args,
    lookup_global_transform_method, lookup_input_method, lookup_math_intrinsic, lookup_vec_ctor,
    swizzle_lane, vec_lanes,
};
use super::check::{BodyChecker, OptColInfo, validate_state_variant_path};
use super::const_eval::{int_fits_negated, int_fits_nonneg};
use super::cst::{
    ExprRef, binary_op_kind, expr_children, find_field, is_unsuffixed_num_expr, key_of,
    last_member_ident, non_trivia_tokens, nth_expr_child, parse_float_f64, parse_int_u64,
    token_key, token_span, two_expr_children, unescape_str,
};
use super::layout::{MAX_ARRAY_LEN, MAX_POD_BYTES, check_array_pod_budget};
use super::query::QueryScope;
use super::{CallTarget, MethodTarget, RepeatCountEval, SemaTy};
use crate::mir::types::{
    InlineStrMethodKind, InputMethodKind, IntrinsicKind, MirField, MirType, OptionMethodKind,
    kratu_key_bit, kratu_mouse_button_bit,
};
use crate::syntax::{
    SyntaxKind, SyntaxNode, SyntaxToken, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

impl BodyChecker<'_, '_> {
    // --- L-Values (Assignment Targets) ---

    /// Validates that `ex` is a mutable assignment target (`let mut`, `&mut` resource/query column,
    /// single-lane vector swizzle, struct field, or array element) and returns its [`SemaTy`].
    pub(super) fn check_lvalue(&mut self, ex: &ExprRef) -> SemaTy {
        let ExprRef::Node(node) = ex else {
            self.ctx.err(
                "E0302",
                ex.span(),
                "cannot assign to literal",
                "immutable literal",
            );
            return SemaTy::Error;
        };
        match node.kind() {
            SyntaxKind::Path => {
                let name = path_text(node);
                if let Some(v) = self.lookup_var_mut(&name) {
                    v.used = true;
                    let (ty, mutable, is_opt) = (v.ty.clone(), v.mutable, v.opt_col.is_some());
                    if !mutable {
                        let label = if is_opt {
                            "borrowed via `?&T` (use `?&mut T`)"
                        } else {
                            "declare with `let mut`"
                        };
                        self.ctx.err(
                            "E0302",
                            span_of(node),
                            format!("cannot assign to immutable variable `{name}`"),
                            label,
                        );
                    }
                    self.ctx.expr_types.insert(key_of(node), ty.clone());
                    SemaTy::Known(ty)
                } else if let Some((_, rname, rmut, _)) = self
                    .res_params
                    .iter()
                    .find(|(b, _, _, _)| b == &name)
                    .cloned()
                {
                    if !rmut {
                        self.ctx.err(
                            "E0302",
                            span_of(node),
                            format!("cannot mutate immutable resource `{rname}`"),
                            "declared `&` (not `&mut`)",
                        );
                    } else if self.in_par_chain {
                        // Mutating a singleton `&mut Res` inside a `@par` worker chunk would race.
                        self.ctx.err(
                            "E0202",
                            span_of(node),
                            format!("cannot mutate `&mut {rname}` inside `@par` query chain"),
                            "mutable resource write in parallel loop",
                        );
                    }
                    self.resolve_type_of_res(&rname)
                } else {
                    self.ctx.err(
                        "E0301",
                        span_of(node),
                        format!("unresolved assignment target `{name}`"),
                        "not in scope",
                    );
                    SemaTy::Error
                }
            }
            SyntaxKind::FieldExpr => self.check_lvalue_field(node),
            SyntaxKind::IndexExpr => {
                let exprs = expr_children(node);
                if exprs.len() == 2 {
                    let arr_ty = self.check_lvalue(&exprs[0]);
                    let idx_ty = self.check_expr_ref(&exprs[1], Some(&MirType::U32));
                    if !idx_ty.is_error() && !idx_ty.is_int() {
                        self.ctx.err(
                            "E0102",
                            exprs[1].span(),
                            "array index must be an integer",
                            "expected integer index",
                        );
                    }
                    if let Some(arr_mir) = arr_ty.as_known() {
                        if let MirType::Array(elem, len) = arr_mir {
                            if *len == 0 {
                                self.ctx.err(
                                    "E0102",
                                    exprs[0].span(),
                                    format!(
                                        "cannot index into zero-length array `[{}; 0]`",
                                        elem.canonical_name()
                                    ),
                                    "zero-length array",
                                );
                                return SemaTy::Error;
                            }
                            self.ctx.expr_types.insert(key_of(node), (**elem).clone());
                            return SemaTy::Known((**elem).clone());
                        }
                        self.ctx.err(
                            "E0102",
                            exprs[0].span(),
                            format!("cannot index into `{}`", arr_mir.canonical_name()),
                            "not an array",
                        );
                    }
                }
                SemaTy::Error
            }
            _ => {
                self.ctx.err(
                    "E0302",
                    span_of(node),
                    "invalid assignment target",
                    "not an assignable l-value",
                );
                SemaTy::Error
            }
        }
    }

    /// Validates field-level assignment targets: cursor columns (`c.pos`), single-lane vector
    /// swizzles (`v.x`, recording `swizzle_lvalues`), and mutable struct fields.
    fn check_lvalue_field(&mut self, node: &SyntaxNode) -> SemaTy {
        let (Some(base), Some(ftok)) = (nth_expr_child(node, 0), last_member_ident(node)) else {
            return SemaTy::Error;
        };
        let fname = ftok.text();

        // Direct query cursor column write (`c.pos = ...`)
        if let ExprRef::Node(ref bn) = base
            && bn.kind() == SyntaxKind::Path
            && let Some(qs) = self.find_query_scope(&path_text(bn))
        {
            if let Some(term) = qs.terms.iter().find(|t| t.binding == fname) {
                let is_narrowed = self
                    .narrowed_opt_cols
                    .iter()
                    .any(|(c, b)| c == &qs.cursor_name && b == fname);
                if term.optional && !is_narrowed {
                    self.ctx.err_help(
                        "E0201",
                        span_of(node),
                        format!("cannot directly mutate optional query column `c.{fname}`"),
                        "optional column may be absent",
                        &format!(
                            "unwrap with `if let Some(val) = c.{fname} {{ ... }}` before mutating"
                        ),
                    );
                    return SemaTy::Error;
                }
                if !term.mutable {
                    self.ctx.err(
                        "E0302",
                        span_of(node),
                        format!("cannot mutate immutable query term `c.{fname}`"),
                        "term declared `&T`, not `&mut T`",
                    );
                }
                self.ctx.expr_types.insert(key_of(node), term.ty.clone());
                return SemaTy::Known(term.ty.clone());
            }
            self.ctx.err(
                "E0301",
                span_of(node),
                format!("unknown query column `{fname}` on `{}`", qs.cursor_name),
                "no such binding",
            );
            return SemaTy::Error;
        }

        let base_sema = self.check_lvalue(&base);
        let Some(base_ty) = base_sema.as_known() else {
            return SemaTy::Error;
        };
        match base_ty {
            MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                if fname.len() == 1
                    && swizzle_lane(fname.as_bytes()[0]).is_some_and(|l| l < vec_lanes(base_ty))
                {
                    self.ctx.swizzle_lvalues.insert(key_of(node));
                    self.ctx.expr_types.insert(key_of(node), MirType::F32);
                    return SemaTy::Known(MirType::F32);
                }
                self.ctx.err(
                    "E0106",
                    span_of(node),
                    format!(
                        "invalid swizzle l-value `.{fname}` on `{}`",
                        base_ty.canonical_name()
                    ),
                    "only single-lane writes like `.x`/`.y`/`.z`/`.w` are allowed",
                );
                SemaTy::Error
            }
            MirType::Struct { name, fields, .. } => {
                let ty = self.lookup_struct_field(name, fields, fname, span_of(node));
                if let Some(k) = ty.as_known() {
                    self.ctx.expr_types.insert(key_of(node), k.clone());
                }
                ty
            }
            _ => {
                self.ctx.err(
                    "E0106",
                    span_of(node),
                    format!(
                        "cannot assign to field `.{fname}` on `{}`",
                        base_ty.canonical_name()
                    ),
                    "not a struct or vector",
                );
                SemaTy::Error
            }
        }
    }

    // --- Core Expression Dispatch ---

    /// Type-checks either a composite expression CST node or a bare literal token.
    pub(super) fn check_expr_ref(&mut self, ex: &ExprRef, expected: Option<&MirType>) -> SemaTy {
        match ex {
            ExprRef::Node(n) => self.check_expr_node(n, expected),
            ExprRef::Tok(t) => self.check_expr_token(t, expected),
        }
    }

    /// Resolves a bare literal token (`true`, `"str"`, `42`, `1.5`) and records its type in `token_types`.
    pub(super) fn check_expr_token(
        &mut self,
        tok: &SyntaxToken,
        expected: Option<&MirType>,
    ) -> SemaTy {
        let ty = match tok.kind() {
            SyntaxKind::KwTrue | SyntaxKind::KwFalse => MirType::Bool,
            SyntaxKind::StringLit => {
                let s = unescape_str(tok.text());
                if let Some(MirType::InlineStr(cap)) = expected {
                    if s.len() > *cap as usize {
                        self.ctx.err(
                            "E0111",
                            token_span(tok),
                            format!(
                                "string literal ({} bytes) exceeds `InlineStr<{cap}>`",
                                s.len()
                            ),
                            "exceeds capacity",
                        );
                    }
                    MirType::InlineStr(*cap)
                } else {
                    MirType::InlineStr(crate::mir::align_up(s.len().max(4) as u32, 4))
                }
            }
            SyntaxKind::IntLit => {
                let Some((val, suf)) = parse_int_u64(tok.text()) else {
                    self.ctx.err(
                        "E0102",
                        token_span(tok),
                        "integer literal overflows `u64`",
                        "integer literal out of range",
                    );
                    return SemaTy::Error;
                };
                let target_ty = suf.and_then(int_suffix_type).unwrap_or_else(|| {
                    if let Some(exp) = expected
                        && exp.is_int()
                    {
                        exp.clone()
                    } else if val > u64::from(u32::MAX) {
                        MirType::I64
                    } else {
                        MirType::I32
                    }
                });
                if !int_fits_nonneg(val, &target_ty) {
                    self.ctx.err(
                        "E0102",
                        token_span(tok),
                        format!(
                            "integer literal `{val}` out of range for `{}`",
                            target_ty.canonical_name()
                        ),
                        "integer literal out of range",
                    );
                    return SemaTy::Error;
                }
                target_ty
            }
            SyntaxKind::FloatLit => parse_float_f64(tok.text())
                .and_then(|(_, suf)| suf.and_then(float_suffix_type))
                .unwrap_or_else(|| {
                    if expected == Some(&MirType::F64) {
                        MirType::F64
                    } else {
                        MirType::F32
                    }
                }),
            _ => return SemaTy::Error,
        };
        self.ctx.token_types.insert(token_key(tok), ty.clone());
        SemaTy::Known(ty)
    }

    /// Type-checks any composite expression CST node and caches the result in `SemaCtx::expr_types`.
    pub(super) fn check_expr_node(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
    ) -> SemaTy {
        let ty = match node.kind() {
            SyntaxKind::ParenExpr => nth_expr_child(node, 0)
                .map_or_else(SemaTy::unit, |i| self.check_expr_ref(&i, expected)),
            SyntaxKind::Block => self.check_block(node, expected),
            SyntaxKind::UnaryExpr => self.check_unary_expr(node, expected),
            SyntaxKind::BinaryExpr => self.check_binary_expr(node, expected),
            SyntaxKind::CastExpr => {
                let src_ty = nth_expr_child(node, 0)
                    .map_or(SemaTy::Error, |ex| self.check_expr_ref(&ex, None));
                let tgt_ty = first_child(node, SyntaxKind::Type).map_or(SemaTy::Error, |t| {
                    self.ctx.resolve_type_node_sema(&t, false)
                });
                if let (Some(src), Some(tgt)) = (src_ty.as_known(), tgt_ty.as_known()) {
                    let valid = ((src.is_int() || src.is_float())
                        && (tgt.is_int() || tgt.is_float()))
                        || (*src == MirType::Bool && tgt.is_int());
                    if !valid {
                        self.ctx.err(
                            "E0102",
                            span_of(node),
                            format!(
                                "cannot cast `{}` as `{}`",
                                src.canonical_name(),
                                tgt.canonical_name()
                            ),
                            "unsupported `as` cast",
                        );
                    }
                }
                tgt_ty
            }
            SyntaxKind::ArrayExpr => self.check_array_expr(node, expected),
            SyntaxKind::IndexExpr => self.check_index_expr(node),
            SyntaxKind::StructLitExpr => self.check_struct_lit_expr(node),
            SyntaxKind::SomeExpr => {
                let inner_exp = match expected {
                    Some(MirType::Option(i)) => Some(&**i),
                    _ => None,
                };
                let inner_sema = nth_expr_child(node, 0)
                    .map_or(SemaTy::Error, |ex| self.check_expr_ref(&ex, inner_exp));
                let Some(inner_ty) = inner_sema.as_known().cloned() else {
                    return SemaTy::Error;
                };
                if !self.ctx.check_option_inner(&inner_ty, span_of(node)) {
                    return SemaTy::Error;
                }
                SemaTy::Known(MirType::Option(Box::new(inner_ty)))
            }
            SyntaxKind::InStateExpr => {
                self.forbid_in_pure_fn("in_state", span_of(node));
                if let Some(p) = first_child(node, SyntaxKind::Path) {
                    validate_state_variant_path(self.ctx, &path_text(&p), span_of(&p));
                }
                SemaTy::Known(MirType::Bool)
            }
            SyntaxKind::IfExpr => self.check_if_expr(node, expected),
            SyntaxKind::MatchExpr => self.check_match_expr(node, expected),
            SyntaxKind::ChainExpr => self.check_chain_expr(node, expected),
            SyntaxKind::CallExpr => self.check_call_expr(node, expected),
            SyntaxKind::FieldExpr => self.check_field_expr(node),
            SyntaxKind::Path => self.check_path_expr(node, expected),
            _ => SemaTy::Error,
        };
        if let Some(mir) = ty.as_known() {
            self.ctx.expr_types.insert(key_of(node), mir.clone());
        }
        ty
    }

    /// Type-checks unary `-`, `!` (`bool`), and `~` (integer) prefix operators.
    fn check_unary_expr(&mut self, node: &SyntaxNode, expected: Option<&MirType>) -> SemaTy {
        let op = non_trivia_tokens(node).next().map(|t| t.kind());
        let Some(inner) = nth_expr_child(node, 0) else {
            return SemaTy::Error;
        };
        if op == Some(SyntaxKind::Minus)
            && let ExprRef::Tok(ref tok) = inner
            && tok.kind() == SyntaxKind::IntLit
        {
            let Some((val, suf)) = parse_int_u64(tok.text()) else {
                self.ctx.err(
                    "E0102",
                    token_span(tok),
                    "integer literal overflows `u64`",
                    "integer literal out of range",
                );
                return SemaTy::Error;
            };
            let target_ty = suf.and_then(int_suffix_type).unwrap_or_else(|| {
                if let Some(exp) = expected
                    && exp.is_int()
                {
                    exp.clone()
                } else if val > (i32::MAX as u64) + 1 {
                    MirType::I64
                } else {
                    MirType::I32
                }
            });
            if !int_fits_negated(val, &target_ty) {
                self.ctx.err(
                    "E0102",
                    token_span(tok),
                    format!(
                        "negated integer literal `-{val}` out of range for `{}`",
                        target_ty.canonical_name()
                    ),
                    "integer literal out of range",
                );
                return SemaTy::Error;
            }
            self.ctx
                .token_types
                .insert(token_key(tok), target_ty.clone());
            return SemaTy::Known(target_ty);
        }
        let it = self.check_expr_ref(&inner, expected);
        let Some(k) = it.as_known() else {
            return it;
        };
        match op {
            Some(SyntaxKind::Bang) => {
                if *k != MirType::Bool {
                    self.ctx.err(
                        "E0102",
                        inner.span(),
                        format!("`!` requires `bool`, found `{}`", k.canonical_name()),
                        "expected `bool`",
                    );
                }
                SemaTy::Known(MirType::Bool)
            }
            Some(SyntaxKind::Tilde) => {
                if !k.is_int() {
                    self.ctx.err(
                        "E0102",
                        inner.span(),
                        format!("`~` requires integer, found `{}`", k.canonical_name()),
                        "expected integer",
                    );
                    return SemaTy::Error;
                }
                it
            }
            Some(SyntaxKind::Minus) => {
                if !matches!(
                    k,
                    MirType::I8
                        | MirType::I16
                        | MirType::I32
                        | MirType::I64
                        | MirType::F32
                        | MirType::F64
                        | MirType::Vec2
                        | MirType::Vec3
                        | MirType::Vec4
                ) {
                    self.ctx.err(
                        "E0102",
                        inner.span(),
                        format!("cannot apply unary `-` to `{}`", k.canonical_name()),
                        "expected signed numeric or vector type",
                    );
                    return SemaTy::Error;
                }
                it
            }
            _ => it,
        }
    }

    /// Emits `E0111` when an explicit `[T; exp_len]` annotation disagrees with `actual`.
    fn check_array_len_match(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
        actual: u32,
    ) {
        if let Some(MirType::Array(_, exp_len)) = expected
            && actual != *exp_len
        {
            self.ctx.err(
                "E0111",
                span_of(node),
                format!("array length mismatch: expected {exp_len}, found {actual}"),
                "length mismatch",
            );
        }
    }

    /// Type-checks `[elem; N]` repeat expressions (enforcing constant non-negative `N` and DoS
    /// POD bounds) and `[e0, e1, ...]` list literals.
    fn check_array_expr(&mut self, node: &SyntaxNode, expected: Option<&MirType>) -> SemaTy {
        let elems = expr_children(node);
        let exp_elem = match expected {
            Some(MirType::Array(e, _)) => Some((**e).clone()),
            _ => None,
        };
        if has_token(node, SyntaxKind::Semi) && elems.len() == 2 {
            let elem_sema = self.check_expr_ref(&elems[0], exp_elem.as_ref());
            let cnt_ty = self.check_expr_ref(&elems[1], None);
            let eval = if cnt_ty.is_int() {
                self.eval_repeat_count(&elems[1])
            } else if cnt_ty.is_error() {
                return SemaTy::Error;
            } else {
                RepeatCountEval::Invalid
            };
            let elem_ty = elem_sema.into_mir();
            return match eval {
                RepeatCountEval::Invalid => {
                    self.ctx.err(
                        "E0102",
                        elems[1].span(),
                        "array repeat count must be a non-negative integer constant",
                        "expected non-negative integer constant",
                    );
                    SemaTy::Error
                }
                RepeatCountEval::Overflow => {
                    self.ctx.err(
                        "E0104",
                        span_of(node),
                        format!("array repeat count exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"),
                        "array exceeds compile-time limit",
                    );
                    SemaTy::Error
                }
                RepeatCountEval::Count(raw_count) => {
                    match check_array_pod_budget(&elem_ty, raw_count) {
                        Ok(count) => {
                            self.check_array_len_match(node, expected, count);
                            SemaTy::Known(MirType::Array(Box::new(elem_ty), count))
                        }
                        Err(_) => {
                            self.ctx.err(
                                "E0104",
                                span_of(node),
                                format!("array repeat count ({raw_count}) exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"),
                                "array exceeds compile-time limit",
                            );
                            SemaTy::Error
                        }
                    }
                }
            };
        }

        if elems.is_empty() {
            if let Some(elem_ty) = exp_elem {
                self.check_array_len_match(node, expected, 0);
                return SemaTy::Known(MirType::Array(Box::new(elem_ty), 0));
            }
            self.ctx.err(
                "E0102",
                span_of(node),
                "cannot infer element type for empty array literal `[]`",
                "type annotation needed",
            );
            return SemaTy::Error;
        }

        let mut elem_ty: Option<MirType> = exp_elem;
        for e in &elems {
            let got = self.check_expr_ref(e, elem_ty.as_ref());
            if let Some(ref et) = elem_ty {
                self.expect_ty(
                    &got,
                    &SemaTy::Known(et.clone()),
                    e.span(),
                    "array element type mismatch",
                    "mismatched element type",
                );
            } else if let Some(k) = got.as_known() {
                elem_ty = Some(k.clone());
            }
        }
        let Some(final_elem) = elem_ty else {
            return SemaTy::Error;
        };
        if check_array_pod_budget(&final_elem, elems.len() as u64).is_err() {
            self.ctx.err(
                "E0104",
                span_of(node),
                format!("array literal exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"),
                "array exceeds compile-time limit",
            );
        }
        self.check_array_len_match(node, expected, elems.len() as u32);
        SemaTy::Known(MirType::Array(Box::new(final_elem), elems.len() as u32))
    }

    /// Type-checks `arr[idx]` array indexing, requiring integer indices and `[T; N]` base types.
    fn check_index_expr(&mut self, node: &SyntaxNode) -> SemaTy {
        let (Some(arr_ex), Some(idx_ex)) = two_expr_children(node) else {
            return SemaTy::Error;
        };
        let arr_ty = self.check_expr_ref(&arr_ex, None);
        let idx_ty = self.check_expr_ref(&idx_ex, Some(&MirType::U32));
        if !idx_ty.is_error() && !idx_ty.is_int() {
            self.ctx.err(
                "E0102",
                idx_ex.span(),
                "array index must be an integer",
                "expected integer",
            );
        }
        let Some(arr_mir) = arr_ty.as_known() else {
            return SemaTy::Error;
        };
        if let MirType::Array(elem, len) = arr_mir {
            if *len == 0 {
                self.ctx.err(
                    "E0102",
                    arr_ex.span(),
                    format!(
                        "cannot index into zero-length array `[{}; 0]`",
                        elem.canonical_name()
                    ),
                    "zero-length array",
                );
                return SemaTy::Error;
            }
            SemaTy::Known((**elem).clone())
        } else {
            self.ctx.err(
                "E0102",
                arr_ex.span(),
                format!("cannot index into `{}`", arr_mir.canonical_name()),
                "not an array",
            );
            SemaTy::Error
        }
    }

    /// Type-checks `Struct { ... }`, `Event { ... }`, or `Message { ... }` literal expressions.
    fn check_struct_lit_expr(&mut self, node: &SyntaxNode) -> SemaTy {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return SemaTy::Error;
        };
        let name = path_text(&p);
        let resolved = self
            .ctx
            .structs
            .get(&name)
            .cloned()
            .or_else(|| self.ctx.events.get(&name).map(|e| e.to_struct_type()))
            .or_else(|| self.ctx.messages.get(&name).map(|m| m.to_struct_type()));
        let Some(st_ty) = resolved else {
            self.ctx.err(
                "E0101",
                span_of(&p),
                format!("unknown struct, event, or message `{name}`"),
                "undeclared type",
            );
            return SemaTy::Error;
        };
        self.ctx.used_items.insert(name.clone());
        if let MirType::Struct { ref fields, .. } = st_ty
            && let Some(fil) = first_child(node, SyntaxKind::FieldInitList)
        {
            self.check_field_init_list(&fil, fields, &name);
        }
        SemaTy::Known(st_ty)
    }

    /// Type-checks binary operators, including unsuffixed LHS promotion (`1 + x_u32`) and
    /// vector/quaternion/matrix linear algebra products (`vec3 * f32`, `quat * vec3`, `mat4 * vec4`).
    fn check_binary_expr(&mut self, node: &SyntaxNode, expected: Option<&MirType>) -> SemaTy {
        let (Some(lhs), Some(rhs)) = two_expr_children(node) else {
            return SemaTy::Error;
        };
        let op = binary_op_kind(node);
        let class = binary_op_class(op);
        let lhs_hint = match class {
            BinOpClass::Logic => Some(MirType::Bool),
            BinOpClass::Cmp => None,
            BinOpClass::Arith => expected.cloned(),
        };
        let mut lty = self.check_expr_ref(&lhs, lhs_hint.as_ref());
        let rty = self.check_expr_ref(&rhs, lty.as_known());
        if is_unsuffixed_num_expr(&lhs)
            && let (Some(lt), Some(rt)) = (lty.as_known(), rty.as_known())
            && lt != rt
            && ((*lt == MirType::I32 && rt.is_int())
                || (*lt == MirType::F32 && *rt == MirType::F64))
        {
            lty = self.check_expr_ref(&lhs, Some(rt));
        }

        let (Some(lt), Some(rt)) = (lty.as_known(), rty.as_known()) else {
            return match class {
                BinOpClass::Logic | BinOpClass::Cmp => SemaTy::Known(MirType::Bool),
                BinOpClass::Arith => SemaTy::Error,
            };
        };

        match class {
            BinOpClass::Logic => {
                if *lt != MirType::Bool || *rt != MirType::Bool {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        "logical `&&`/`||` operands must be `bool`",
                        "expected `bool`",
                    );
                }
                return SemaTy::Known(MirType::Bool);
            }
            BinOpClass::Cmp => {
                if lt != rt {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        format!(
                            "cannot compare `{}` with `{}`",
                            lt.canonical_name(),
                            rt.canonical_name()
                        ),
                        "type mismatch",
                    );
                    return SemaTy::Known(MirType::Bool);
                }
                let is_order = matches!(
                    op,
                    Some(SyntaxKind::Lt | SyntaxKind::Le | SyntaxKind::Gt | SyntaxKind::Ge)
                );
                let valid_cmp = if is_order {
                    lt.is_int() || lt.is_float()
                } else {
                    lt.is_int()
                        || lt.is_float()
                        || matches!(
                            lt,
                            MirType::Bool
                                | MirType::Vec2
                                | MirType::Vec3
                                | MirType::Vec4
                                | MirType::Quat
                                | MirType::Entity
                                | MirType::Enum { .. }
                                | MirType::InlineStr(_)
                                | MirType::Option(_)
                                | MirType::Struct { .. }
                                | MirType::Array(..)
                        )
                };
                if !valid_cmp {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        format!(
                            "cannot apply comparison operator to `{}`",
                            lt.canonical_name()
                        ),
                        "unsupported comparison type",
                    );
                }
                return SemaTy::Known(MirType::Bool);
            }
            BinOpClass::Arith => {}
        }

        if op == Some(SyntaxKind::Star) {
            match (lt, rt) {
                (MirType::Vec2 | MirType::Vec3 | MirType::Vec4, MirType::F32) => return lty,
                (MirType::F32, MirType::Vec2 | MirType::Vec3 | MirType::Vec4) => return rty,
                (MirType::Quat, MirType::Quat) => return SemaTy::Known(MirType::Quat),
                (MirType::Quat, MirType::Vec3) => return SemaTy::Known(MirType::Vec3),
                (MirType::Mat4, MirType::Vec4) => return SemaTy::Known(MirType::Vec4),
                (MirType::Mat4, MirType::Mat4) => return SemaTy::Known(MirType::Mat4),
                _ => {}
            }
        }
        if op == Some(SyntaxKind::Slash)
            && matches!(lt, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
            && *rt == MirType::F32
        {
            return lty;
        }
        if lt != rt {
            self.ctx.err(
                "E0102",
                span_of(node),
                format!(
                    "mismatched binary operand types `{}` and `{}`",
                    lt.canonical_name(),
                    rt.canonical_name()
                ),
                "type mismatch",
            );
            return SemaTy::Error;
        }
        let valid_op = match op {
            Some(SyntaxKind::Plus | SyntaxKind::Minus | SyntaxKind::Star | SyntaxKind::Slash) => {
                lt.is_int()
                    || lt.is_float()
                    || matches!(lt, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
            }
            Some(SyntaxKind::Percent) => lt.is_int() || lt.is_float(),
            Some(
                SyntaxKind::Amp
                | SyntaxKind::Pipe
                | SyntaxKind::Caret
                | SyntaxKind::Shl
                | SyntaxKind::Shr,
            ) => lt.is_int(),
            _ => false,
        };
        if !valid_op {
            self.ctx.err(
                "E0102",
                span_of(node),
                format!("unsupported binary operator for `{}`", lt.canonical_name()),
                "invalid operand type",
            );
            return SemaTy::Error;
        }
        lty
    }

    /// Resolves `None`, locals, `const`s, observer event/target bindings, resources, vector
    /// constants (`vec3::UP`), and `Enum::Variant` paths.
    fn check_path_expr(&mut self, node: &SyntaxNode, expected: Option<&MirType>) -> SemaTy {
        let txt = path_text(node);
        if txt == "None" {
            return match expected {
                Some(MirType::Option(inner)) => SemaTy::Known(MirType::Option(inner.clone())),
                _ => {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        "cannot infer type for `None`",
                        "add an `Option<T>` type annotation",
                    );
                    SemaTy::Error
                }
            };
        }
        if let Some(v) = self.lookup_var_mut(&txt) {
            v.used = true;
            return SemaTy::Known(v.ty.clone());
        }
        if let Some((cty, _, _)) = self.ctx.const_vals.get(&txt).cloned() {
            self.ctx.used_items.insert(txt);
            return SemaTy::Known(cty);
        }
        if let Some((ev_name, ev_ty)) = &self.event_payload
            && ev_name == &txt
        {
            return SemaTy::Known(ev_ty.clone());
        }
        if self.event_target.as_deref() == Some(txt.as_str()) {
            return SemaTy::Known(MirType::Entity);
        }
        if let Some((_, rname, _, _)) = self
            .res_params
            .iter()
            .find(|(b, _, _, _)| b == &txt)
            .cloned()
        {
            return self.resolve_type_of_res(&rname);
        }
        if let Some(c) = self
            .ctx
            .eval_builtin_vec_const(&txt, expected.unwrap_or(&MirType::Unit))
        {
            return SemaTy::Known(c.ty());
        }
        if let Some((ename, vname)) = txt.split_once("::")
            && let Some(ref en @ MirType::Enum { ref variants, .. }) =
                self.ctx.enums.get(ename).cloned()
        {
            self.ctx.used_items.insert(ename.to_owned());
            if !variants.iter().any(|(vn, _)| vn == vname) {
                self.ctx.err(
                    "E0101",
                    span_of(node),
                    format!("unknown variant `{vname}` on enum `{ename}`"),
                    "undeclared variant",
                );
            }
            return SemaTy::Known(en.clone());
        }
        if self.query_scopes.iter().any(|q| q.cursor_name == txt) {
            self.ctx.err(
                "E0106",
                span_of(node),
                format!("query cursor `{txt}` cannot be used as a first-class value"),
                "access a column via `.binding` instead",
            );
            return SemaTy::Error;
        }
        self.ctx.err(
            "E0301",
            span_of(node),
            format!("unresolved identifier `{txt}`"),
            "not found in this scope",
        );
        SemaTy::Error
    }

    // --- Field Access, Swizzles, Methods & Function Calls ---

    /// Type-checks method calls, query/message cursor column reads (`c.pos`, `msg.dmg`), vector
    /// swizzles (`.xy`, `.rgb`), and struct field reads.
    fn check_field_expr(&mut self, node: &SyntaxNode) -> SemaTy {
        let (Some(base), Some(ftok)) = (nth_expr_child(node, 0), last_member_ident(node)) else {
            return SemaTy::Error;
        };
        let fname = ftok.text();

        if let Some(al) = first_child(node, SyntaxKind::ArgList) {
            return self.check_method_call(node, &base, fname, &expr_children(&al));
        }

        // Query / message cursor column access (`c.pos`, `c.entity`, `msg.damage`)
        if let ExprRef::Node(ref bn) = base
            && bn.kind() == SyntaxKind::Path
            && let Some(qs) = self.find_query_scope(&path_text(bn))
        {
            if qs.is_message {
                return if let Some(f) = find_field(&qs.msg_fields, fname) {
                    SemaTy::Known(f.ty.clone())
                } else {
                    self.ctx.err(
                        "E0106",
                        span_of(node),
                        format!("unknown field `{fname}` on message `{}`", qs.msg_name),
                        "no such field",
                    );
                    SemaTy::Error
                };
            }
            if fname == "entity" && qs.allow_implicit_entity {
                return SemaTy::Known(MirType::Entity);
            }
            if let Some(term) = qs.terms.iter().find(|t| t.binding == fname) {
                return if term.optional {
                    SemaTy::Known(MirType::Option(Box::new(term.ty.clone())))
                } else {
                    SemaTy::Known(term.ty.clone())
                };
            }
            self.ctx.err(
                "E0301",
                span_of(node),
                format!(
                    "unknown query column `{fname}` on cursor `{}`",
                    qs.cursor_name
                ),
                "no such binding in `query(...)`",
            );
            return SemaTy::Error;
        }

        let base_sema = self.check_expr_ref(&base, None);
        let Some(base_ty) = base_sema.as_known() else {
            return SemaTy::Error;
        };
        match base_ty {
            MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                let lanes = vec_lanes(base_ty);
                if fname.is_empty()
                    || fname.len() > 4
                    || !fname
                        .bytes()
                        .all(|b| swizzle_lane(b).is_some_and(|l| l < lanes))
                {
                    self.ctx.err(
                        "E0106",
                        span_of(node),
                        format!(
                            "invalid swizzle `.{fname}` on `{}`",
                            base_ty.canonical_name()
                        ),
                        "invalid vector lane",
                    );
                    return SemaTy::Error;
                }
                SemaTy::Known(match fname.len() {
                    1 => MirType::F32,
                    2 => MirType::Vec2,
                    3 => MirType::Vec3,
                    _ => MirType::Vec4,
                })
            }
            MirType::Struct { name, fields, .. } => {
                self.lookup_struct_field(name, fields, fname, span_of(node))
            }
            _ => {
                self.ctx.err(
                    "E0106",
                    span_of(node),
                    format!(
                        "cannot access field `.{fname}` on `{}`",
                        base_ty.canonical_name()
                    ),
                    "not a struct or vector",
                );
                SemaTy::Error
            }
        }
    }

    /// Looks up a non-padding field on a POD struct or emits `E0106`.
    fn lookup_struct_field(
        &mut self,
        owner: &str,
        fields: &[MirField],
        fname: &str,
        sp: Range<usize>,
    ) -> SemaTy {
        if let Some(f) = find_field(fields, fname) {
            SemaTy::Known(f.ty.clone())
        } else {
            self.ctx.err_field(sp, owner, fname);
            SemaTy::Error
        }
    }

    /// Resolves built-in methods on `InputSnapshot`, `Option<T>`, `InlineStr<N>`, and `GlobalTransform`.
    fn check_method_call(
        &mut self,
        node: &SyntaxNode,
        base: &ExprRef,
        fname: &str,
        args: &[ExprRef],
    ) -> SemaTy {
        if let ExprRef::Node(ref bn) = *base
            && bn.kind() == SyntaxKind::Path
            && let Some((res_idx, (_, rname, _, _))) = self
                .res_params
                .iter()
                .enumerate()
                .find(|(_, (b, _, _, _))| b == &path_text(bn))
                .map(|(i, r)| (i as u32, r.clone()))
            && rname == "InputSnapshot"
            && let Some(mk) = lookup_input_method(fname)
        {
            let code = match args.first() {
                Some(ExprRef::Node(kp)) => {
                    let ktxt = path_text(kp);
                    let bit = if mk == InputMethodKind::MousePressed {
                        ktxt.strip_prefix("MouseButton::")
                            .and_then(kratu_mouse_button_bit)
                    } else {
                        ktxt.strip_prefix("Key::").and_then(kratu_key_bit)
                    };
                    bit.unwrap_or_else(|| {
                        self.ctx.err(
                            "E0101",
                            span_of(kp),
                            format!("unknown input key/button `{ktxt}`"),
                            "invalid `Key::*` or `MouseButton::*`",
                        );
                        0
                    })
                }
                _ => {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        format!("`.{fname}(...)` expects 1 key or mouse button argument"),
                        "missing input key/button",
                    );
                    0
                }
            };
            self.ctx
                .method_targets
                .insert(key_of(node), MethodTarget::Input(res_idx, mk, code));
            return SemaTy::Known(MirType::Bool);
        }

        let base_sema = self.check_expr_ref(base, None);
        let Some(base_ty) = base_sema.as_known() else {
            return SemaTy::Error;
        };
        let resolved = match base_ty {
            MirType::Option(inner) => {
                let inner_ty = (**inner).clone();
                match fname {
                    "is_some" => Some((
                        MethodTarget::Option(OptionMethodKind::IsSome, inner_ty),
                        MirType::Bool,
                    )),
                    "is_none" => Some((
                        MethodTarget::Option(OptionMethodKind::IsNone, inner_ty),
                        MirType::Bool,
                    )),
                    "unwrap_or" => {
                        if let Some(def) = args.first() {
                            let dt = self.check_expr_ref(def, Some(&inner_ty));
                            self.expect_ty(
                                &dt,
                                &SemaTy::Known(inner_ty.clone()),
                                def.span(),
                                "`unwrap_or` default type mismatch",
                                "mismatched type",
                            );
                        } else {
                            self.ctx.err(
                                "E0102",
                                span_of(node),
                                "`.unwrap_or(default)` expects 1 argument",
                                "missing default value",
                            );
                        }
                        Some((
                            MethodTarget::Option(OptionMethodKind::UnwrapOr, inner_ty.clone()),
                            inner_ty,
                        ))
                    }
                    _ => None,
                }
            }
            MirType::InlineStr(cap) => match fname {
                "len" => Some((
                    MethodTarget::InlineStr(InlineStrMethodKind::Len, *cap),
                    MirType::U32,
                )),
                "is_empty" => Some((
                    MethodTarget::InlineStr(InlineStrMethodKind::IsEmpty, *cap),
                    MirType::Bool,
                )),
                _ => None,
            },
            MirType::Struct { name, .. } if name == "GlobalTransform" => {
                lookup_global_transform_method(fname)
                    .map(|gk| (MethodTarget::GlobalTransform(gk), MirType::Vec3))
            }
            _ => None,
        };
        if let Some((mt, ret)) = resolved {
            self.ctx.method_targets.insert(key_of(node), mt);
            return SemaTy::Known(ret);
        }
        self.ctx.err(
            "E0106",
            span_of(node),
            format!(
                "unknown method `.{fname}()` on `{}`",
                base_ty.canonical_name()
            ),
            "no such method",
        );
        SemaTy::Error
    }

    /// Validates argument count and pairwise argument types against `expected_tys`.
    fn check_call_args(
        &mut self,
        args: &[ExprRef],
        expected_tys: &[MirType],
        call_span: Range<usize>,
        callee: &str,
        code: &'static str,
        labels: (&str, &str),
    ) {
        if args.len() != expected_tys.len() {
            self.ctx.err(
                code,
                call_span,
                format!(
                    "{callee} expects {} argument(s), found {}",
                    expected_tys.len(),
                    args.len()
                ),
                labels.0,
            );
        }
        for (a, pt) in args.iter().zip(expected_tys.iter()) {
            let got = self.check_expr_ref(a, Some(pt));
            if let Some(k) = got.as_known()
                && k != pt
            {
                self.ctx.err(
                    code,
                    a.span(),
                    format!(
                        "argument type mismatch: expected `{}`, found `{}`",
                        pt.canonical_name(),
                        k.canonical_name()
                    ),
                    labels.1,
                );
            }
        }
    }

    /// Resolves vector constructors, `debug::gizmo_*`, the 12 math intrinsics, `extern fn`, and
    /// local helper `fn` calls, recording dispatch targets in `SemaCtx::call_targets`.
    fn check_call_expr(&mut self, node: &SyntaxNode, expected: Option<&MirType>) -> SemaTy {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return SemaTy::Error;
        };
        let cname = path_text(&p);
        let args = first_child(node, SyntaxKind::ArgList)
            .map(|al| expr_children(&al))
            .unwrap_or_default();

        if let Some(target) = lookup_vec_ctor(&cname) {
            let arg_tys: Vec<SemaTy> = args
                .iter()
                .map(|a| self.check_expr_ref(a, Some(&MirType::F32)))
                .collect();
            let lanes: usize = arg_tys
                .iter()
                .map(|t| match t.as_known() {
                    Some(MirType::F32) => 1,
                    Some(MirType::Vec2) => 2,
                    Some(MirType::Vec3) => 3,
                    Some(MirType::Vec4 | MirType::Quat) => 4,
                    _ => 99,
                })
                .sum();
            let valid = !arg_tys.iter().any(SemaTy::is_error)
                && ((args.len() == 1
                    && arg_tys[0].as_known() == Some(&MirType::F32)
                    && target != MirType::Quat)
                    || lanes == vec_lanes(&target) as usize);
            if !valid && !arg_tys.iter().any(SemaTy::is_error) {
                self.ctx.err(
                    "E0102",
                    span_of(node),
                    format!("invalid arguments to `{cname}(...)`"),
                    "expected scalar `f32` or matching vector components",
                );
            }
            self.ctx
                .call_targets
                .insert(key_of(node), CallTarget::VecCtor(target.clone()));
            return SemaTy::Known(target);
        }

        if let Some(gk) = cname.strip_prefix("debug::") {
            let Some(expected_args) = lookup_gizmo_args(gk) else {
                self.ctx.err(
                    "E0402",
                    span_of(&p),
                    format!("unknown debug gizmo `{cname}`"),
                    "expected `gizmo_line`, `gizmo_sphere`, or `gizmo_aabb`",
                );
                return SemaTy::Error;
            };
            self.check_call_args(
                &args,
                expected_args,
                span_of(node),
                &format!("`{cname}`"),
                "E0402",
                ("wrong gizmo argument count", "gizmo argument type mismatch"),
            );
            return SemaTy::unit();
        }

        if let Some(ik) = lookup_math_intrinsic(&cname) {
            self.ctx
                .call_targets
                .insert(key_of(node), CallTarget::MathIntrinsic(ik));
            return self.check_math_intrinsic(ik, &args, expected, span_of(node));
        }

        if let Some(sig) = self.ctx.extern_fns.get(&cname).cloned() {
            self.ctx.used_items.insert(cname.clone());
            self.check_call_args(
                &args,
                &sig.params,
                span_of(node),
                &format!("`{cname}`"),
                "E0102",
                ("argument count mismatch", "type mismatch"),
            );
            let ret = sig.ret.clone();
            self.ctx
                .call_targets
                .insert(key_of(node), CallTarget::ExternFn(sig));
            return SemaTy::Known(ret);
        }

        if let Some(sig) = self.ctx.helper_fns.get(&cname).cloned() {
            self.ctx.used_items.insert(cname.clone());
            let param_tys: Vec<MirType> = sig.params.iter().map(|(_, t)| t.clone()).collect();
            self.check_call_args(
                &args,
                &param_tys,
                span_of(node),
                &format!("`fn {cname}`"),
                "E0102",
                ("argument count mismatch", "type mismatch"),
            );
            self.ctx.call_targets.insert(
                key_of(node),
                CallTarget::HelperFn {
                    name: cname,
                    ret: sig.ret.clone(),
                },
            );
            return SemaTy::Known(sig.ret);
        }

        self.ctx.err_unknown(span_of(&p), "function", &cname);
        SemaTy::Error
    }

    /// Type-checks the 12 built-in math intrinsics, validating arity and operand types (`P0 #6`).
    fn check_math_intrinsic(
        &mut self,
        ik: IntrinsicKind,
        args: &[ExprRef],
        expected: Option<&MirType>,
        sp: Range<usize>,
    ) -> SemaTy {
        let hint = if matches!(ik, IntrinsicKind::Dot | IntrinsicKind::Length) {
            None
        } else {
            expected.cloned()
        };
        let mut tys = Vec::with_capacity(args.len());
        if let Some(first) = args.first() {
            let t0 = self.check_expr_ref(first, hint.as_ref());
            tys.push(t0.clone());
            for (idx, a) in args.iter().enumerate().skip(1) {
                let arg_hint = if expected.is_none()
                    && let Some(t0k) = t0.as_known()
                {
                    if ik == IntrinsicKind::Mix && idx == 2 {
                        if *t0k == MirType::F64 {
                            Some(MirType::F64)
                        } else {
                            Some(MirType::F32)
                        }
                    } else {
                        Some(t0k.clone())
                    }
                } else {
                    hint.clone()
                };
                tys.push(self.check_expr_ref(a, arg_hint.as_ref()));
            }
            if expected.is_none()
                && is_unsuffixed_num_expr(first)
                && let (Some(k0), Some(k1)) = (
                    tys[0].as_known().cloned(),
                    tys.get(1).and_then(SemaTy::as_known).cloned(),
                )
                && ((k0 == MirType::I32 && k1.is_int() && k1 != MirType::I32)
                    || (k0 == MirType::F32 && k1 == MirType::F64))
            {
                tys[0] = self.check_expr_ref(first, Some(&k1));
            }
        }

        let expected_arity = match ik {
            IntrinsicKind::Abs
            | IntrinsicKind::Sqrt
            | IntrinsicKind::Sin
            | IntrinsicKind::Cos
            | IntrinsicKind::Length
            | IntrinsicKind::Normalize => 1,
            IntrinsicKind::Min | IntrinsicKind::Max | IntrinsicKind::Dot | IntrinsicKind::Cross => {
                2
            }
            IntrinsicKind::Clamp | IntrinsicKind::Mix => 3,
        };
        if tys.len() != expected_arity {
            self.ctx.err(
                "E0102",
                sp,
                format!(
                    "math intrinsic expects {expected_arity} argument(s), found {}",
                    tys.len()
                ),
                "wrong argument count",
            );
            return match ik {
                IntrinsicKind::Dot | IntrinsicKind::Length => SemaTy::Known(MirType::F32),
                IntrinsicKind::Cross => SemaTy::Known(MirType::Vec3),
                _ => SemaTy::Error,
            };
        }
        if tys.iter().any(SemaTy::is_error) {
            return match ik {
                IntrinsicKind::Dot | IntrinsicKind::Length => SemaTy::Known(MirType::F32),
                IntrinsicKind::Cross => SemaTy::Known(MirType::Vec3),
                _ => SemaTy::Error,
            };
        }

        let is_vec = |t: &MirType| matches!(t, MirType::Vec2 | MirType::Vec3 | MirType::Vec4);
        let is_num = |t: &MirType| t.is_int() || t.is_float();
        let is_signed_num_or_vec = |t: &MirType| {
            matches!(
                t,
                MirType::I8
                    | MirType::I16
                    | MirType::I32
                    | MirType::I64
                    | MirType::F32
                    | MirType::F64
                    | MirType::Vec2
                    | MirType::Vec3
                    | MirType::Vec4
            )
        };

        let ks: Vec<&MirType> = tys.iter().filter_map(SemaTy::as_known).collect();
        if ks.len() == expected_arity {
            let valid = match ik {
                IntrinsicKind::Abs => is_signed_num_or_vec(ks[0]),
                IntrinsicKind::Sqrt | IntrinsicKind::Sin | IntrinsicKind::Cos => ks[0].is_float(),
                IntrinsicKind::Min | IntrinsicKind::Max => {
                    ks[0] == ks[1] && (is_num(ks[0]) || is_vec(ks[0]))
                }
                IntrinsicKind::Clamp => {
                    ks[0] == ks[1] && ks[1] == ks[2] && (is_num(ks[0]) || is_vec(ks[0]))
                }
                IntrinsicKind::Mix => {
                    ks[0] == ks[1]
                        && ((ks[0].is_float() && ks[2] == ks[0])
                            || (is_vec(ks[0]) && (ks[2] == ks[0] || *ks[2] == MirType::F32)))
                }
                IntrinsicKind::Dot => ks[0] == ks[1] && is_vec(ks[0]),
                IntrinsicKind::Cross => *ks[0] == MirType::Vec3 && *ks[1] == MirType::Vec3,
                IntrinsicKind::Length | IntrinsicKind::Normalize => is_vec(ks[0]),
            };
            if !valid {
                self.ctx.err(
                    "E0102",
                    sp,
                    format!(
                        "invalid argument type(s) `{}` for math intrinsic",
                        ks[0].canonical_name()
                    ),
                    "incompatible intrinsic argument types",
                );
                return match ik {
                    IntrinsicKind::Dot | IntrinsicKind::Length => SemaTy::Known(MirType::F32),
                    IntrinsicKind::Cross => SemaTy::Known(MirType::Vec3),
                    _ => SemaTy::Error,
                };
            }
        }

        match ik {
            IntrinsicKind::Dot | IntrinsicKind::Length => SemaTy::Known(MirType::F32),
            IntrinsicKind::Cross => SemaTy::Known(MirType::Vec3),
            _ => tys.into_iter().next().unwrap_or(SemaTy::Error),
        }
    }

    // --- Control-Flow Expressions (`if` / `if let` / `match`) ---

    /// Type-checks `if` / `if let Some(x) = ...` expressions and records optional query column
    /// aliases (`?&T` / `?&mut T`) in `SemaCtx::query_opt_aliases`.
    pub(super) fn check_if_expr(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
    ) -> SemaTy {
        self.check_if_expr_impl(node, expected, false)
    }

    /// Type-checks a statement-position `if` whose value is discarded.
    pub(super) fn check_if_stmt_expr(&mut self, node: &SyntaxNode) -> SemaTy {
        let ty = self.check_if_expr_impl(node, None, true);
        if let Some(mir) = ty.as_known() {
            self.ctx.expr_types.insert(key_of(node), mir.clone());
        }
        ty
    }

    fn check_if_expr_impl(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
        discard_result: bool,
    ) -> SemaTy {
        let blks = children_of(node, SyntaxKind::Block);
        let cond_ref = expr_children(node).into_iter().find(|e| match e {
            ExprRef::Node(n) => !matches!(n.kind(), SyntaxKind::Block | SyntaxKind::IfExpr),
            ExprRef::Tok(_) => true,
        });

        let mut opt_col_alias: Option<(String, MirType, Range<usize>, OptColInfo)> = None;
        let mut opt_col_narrow: Option<(String, String)> = None;
        let mut let_pat: Option<(SyntaxNode, MirType)> = None;
        if has_token(node, SyntaxKind::KwLet) {
            if let Some(cond) = cond_ref {
                let opt_info = match &cond {
                    ExprRef::Node(cn) if cn.kind() == SyntaxKind::FieldExpr => {
                        self.resolve_opt_col_ref(cn)
                    }
                    _ => None,
                };
                let scrut_ty = if let Some(ref info) = opt_info {
                    MirType::Option(Box::new(info.inner_ty.clone()))
                } else {
                    let cty = self.check_expr_ref(&cond, None);
                    match cty.as_known() {
                        Some(MirType::Option(i)) => MirType::Option(i.clone()),
                        Some(k) => {
                            self.ctx.err(
                                "E0102",
                                cond.span(),
                                format!(
                                    "`if let` requires `Option<T>`, found `{}`",
                                    k.canonical_name()
                                ),
                                "expected `Option<T>`",
                            );
                            MirType::Unit
                        }
                        None => MirType::Unit,
                    }
                };
                if let Some(pat) = first_child(node, SyntaxKind::Pattern) {
                    if let Some(info) = opt_info {
                        let (_, direct_var) =
                            self.check_pattern_node(&pat, Some(&scrut_ty), false, false);
                        let is_some_pat = non_trivia_tokens(&pat)
                            .next()
                            .is_some_and(|t| t.text() == "Some");
                        let is_none_pat = first_child(&pat, SyntaxKind::Path)
                            .is_some_and(|p| path_text(&p) == "None");
                        if is_some_pat {
                            opt_col_narrow =
                                Some((info.cursor_name.clone(), info.binding_name.clone()));
                        }
                        if let Some((bname, bsp)) = direct_var {
                            self.ctx
                                .query_opt_aliases
                                .insert(key_of(node), bname.clone());
                            opt_col_alias = Some((bname, info.inner_ty.clone(), bsp, info));
                        } else if is_some_pat {
                            let inner_is_wild = first_child(&pat, SyntaxKind::Pattern)
                                .and_then(|ip| first_child(&ip, SyntaxKind::Path))
                                .is_some_and(|p| {
                                    path_text(&p) == "_"
                                        && p.parent().is_some_and(|par| par.children().count() == 1)
                                });
                            if inner_is_wild {
                                self.ctx
                                    .query_opt_aliases
                                    .insert(key_of(node), "_".to_owned());
                            } else {
                                self.ctx.err(
                                    "E0201",
                                    span_of(&pat),
                                    "optional query column `if let` only supports `Some(binding)`, `Some(_)`, or `None`",
                                    "nested pattern not allowed on `?&T` column",
                                );
                            }
                        } else if is_none_pat {
                            self.ctx
                                .query_opt_aliases
                                .insert(key_of(node), "__none__".to_owned());
                        }
                    } else if scrut_ty != MirType::Unit {
                        let_pat = Some((pat, scrut_ty));
                    }
                }
            }
        } else if let Some(cond) = cond_ref {
            self.require_bool(&cond, "`if` condition");
        }

        let then_ty = if let Some(then_blk) = blks.first() {
            self.push_scope();
            if let Some(ref narrow) = opt_col_narrow {
                self.narrowed_opt_cols.push(narrow.clone());
            }
            if let Some((bname, bty, sp, opt_info)) = opt_col_alias {
                let is_mut = opt_info.mutable;
                self.insert_var(bname, bty, is_mut, sp, false, Some(opt_info));
            } else if let Some((pat, sty)) = let_pat {
                self.check_pattern_node(&pat, Some(&sty), false, true);
            }
            let t = self.check_block(then_blk, expected);
            if opt_col_narrow.is_some() {
                self.narrowed_opt_cols.pop();
            }
            self.pop_scope();
            t
        } else {
            SemaTy::unit()
        };

        let has_else = blks.len() >= 2 || first_child(node, SyntaxKind::IfExpr).is_some();
        let else_hint = if discard_result {
            None
        } else if has_else {
            then_ty.as_known().or(expected)
        } else {
            Some(&MirType::Unit)
        };
        let else_ty = if let Some(else_if) = first_child(node, SyntaxKind::IfExpr) {
            self.check_if_expr_impl(&else_if, else_hint, discard_result)
        } else if let Some(else_blk) = blks.get(1) {
            self.check_block(else_blk, else_hint)
        } else {
            SemaTy::unit()
        };

        if !has_else {
            if !discard_result
                && let Some(k) = then_ty.as_known()
                && *k != MirType::Unit
            {
                self.ctx.err(
                    "E0102",
                    span_of(node),
                    format!(
                        "`if` without `else` must have `()` body, found `{}`",
                        k.canonical_name()
                    ),
                    "expected `()` or add an `else` branch",
                );
            }
            return SemaTy::unit();
        }

        if discard_result {
            return if then_ty.is_never() && else_ty.is_never() {
                SemaTy::Never
            } else {
                SemaTy::unit()
            };
        }

        merge_branch_tys(&then_ty, &else_ty).unwrap_or_else(|| {
            self.ctx.err(
                "E0102",
                span_of(node),
                format!(
                    "`if` branches have incompatible types `{}` and `{}`",
                    then_ty.canonical_name(),
                    else_ty.canonical_name()
                ),
                "branch type mismatch",
            );
            SemaTy::Error
        })
    }

    /// Returns `OptColInfo` if `field_node` is `cursor.opt_col` targeting an optional query column.
    fn resolve_opt_col_ref(&self, field_node: &SyntaxNode) -> Option<OptColInfo> {
        let ExprRef::Node(bn) = expr_children(field_node).into_iter().next()? else {
            return None;
        };
        if bn.kind() != SyntaxKind::Path {
            return None;
        }
        let col_tok = last_member_ident(field_node)?;
        let qs = self
            .query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == path_text(&bn))?;
        let term = qs
            .terms
            .iter()
            .find(|t| t.binding == col_tok.text() && t.optional)?;
        Some(OptColInfo {
            mutable: term.mutable,
            inner_ty: term.ty.clone(),
            cursor_name: qs.cursor_name.clone(),
            binding_name: term.binding.clone(),
        })
    }

    /// Type-checks `match` arms and enforces exhaustiveness over `bool`, `Option<T>`, and enums (`E0112`).
    pub(super) fn check_match_expr(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
    ) -> SemaTy {
        self.check_match_expr_impl(node, expected, false)
    }

    /// Type-checks a statement-position `match` whose value is discarded.
    pub(super) fn check_match_stmt_expr(&mut self, node: &SyntaxNode) -> SemaTy {
        let ty = self.check_match_expr_impl(node, None, true);
        if let Some(mir) = ty.as_known() {
            self.ctx.expr_types.insert(key_of(node), mir.clone());
        }
        ty
    }

    fn check_match_expr_impl(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
        discard_result: bool,
    ) -> SemaTy {
        let scrut_sema = expr_children(node)
            .into_iter()
            .find(|e| !matches!(e, ExprRef::Node(n) if n.kind() == SyntaxKind::Block))
            .map_or(SemaTy::Error, |s| self.check_expr_ref(&s, None));

        let mut covers = Vec::new();
        let mut arm_ty: Option<SemaTy> = if discard_result {
            None
        } else {
            expected.cloned().map(SemaTy::Known)
        };
        let mut all_never = true;

        for arm in children_of(node, SyntaxKind::MatchArm) {
            self.push_scope();
            if let Some(pat) = first_child(&arm, SyntaxKind::Pattern) {
                let (cov, _) = self.check_pattern_node(&pat, scrut_sema.as_known(), false, true);
                covers.push(cov);
            }
            let arm_hint = if discard_result {
                None
            } else {
                arm_ty.as_ref().and_then(SemaTy::as_known).or(expected)
            };
            let got = self.check_closure_body(&arm, arm_hint);
            if !got.is_never() {
                all_never = false;
            }
            if !discard_result {
                arm_ty = Some(match arm_ty {
                    None => got,
                    Some(prev) => merge_branch_tys(&prev, &got).unwrap_or_else(|| {
                        self.ctx.err(
                            "E0102",
                            span_of(&arm),
                            format!(
                                "match arm type mismatch: expected `{}`, found `{}`",
                                prev.canonical_name(),
                                got.canonical_name()
                            ),
                            "incompatible arm type",
                        );
                        SemaTy::Error
                    }),
                });
            }
            self.pop_scope();
        }

        if let Some(scrut_ty) = scrut_sema.as_known() {
            let cov_refs: Vec<&PatCover> = covers.iter().collect();
            if !is_pattern_exhaustive(self.ctx, scrut_ty, &cov_refs) {
                self.ctx.err_help(
                    "E0112",
                    span_of(node),
                    format!("non-exhaustive `match` on `{}`", scrut_ty.canonical_name()),
                    "missing match patterns",
                    "cover all variants or add a `_ => ...` wildcard arm",
                );
            }
        }
        if discard_result {
            if all_never {
                SemaTy::Never
            } else {
                SemaTy::unit()
            }
        } else {
            arm_ty.unwrap_or_else(SemaTy::unit)
        }
    }

    /// Recursively validates a `Pattern` node against `expected`, optionally binding `Some(x)` locals.
    /// Returns `(coverage, direct_some_var_binding_if_flat)`.
    fn check_pattern_node(
        &mut self,
        pat: &SyntaxNode,
        expected: Option<&MirType>,
        allow_var_bind: bool,
        bind_in_scope: bool,
    ) -> (PatCover, Option<(String, Range<usize>)>) {
        let toks = tokens_non_trivia(pat);
        if toks.first().is_some_and(|t| t.kind() == SyntaxKind::Minus)
            && let Some(itok) = toks.get(1)
            && itok.kind() == SyntaxKind::IntLit
        {
            let valid_int =
                expected.is_none_or(|e| e.is_int() && int_fits_negated_pat(itok.text(), e));
            if !valid_int {
                self.ctx.err(
                    "E0102",
                    span_of(pat),
                    "integer pattern does not match scrutinee type",
                    "pattern type mismatch",
                );
            }
            return (PatCover::Int, None);
        }
        match toks.first().map(|t| (t.kind(), t.text())) {
            Some((SyntaxKind::IntLit, s)) => {
                let valid_int = expected.is_none_or(|e| {
                    e.is_int() && parse_int_u64(s).is_some_and(|(v, _)| int_fits_nonneg(v, e))
                });
                if !valid_int {
                    self.ctx.err(
                        "E0102",
                        span_of(pat),
                        "integer pattern does not match scrutinee type",
                        "pattern type mismatch",
                    );
                }
                return (PatCover::Int, None);
            }
            Some((SyntaxKind::KwTrue, _)) | Some((SyntaxKind::KwFalse, _)) => {
                if expected.is_some_and(|e| *e != MirType::Bool) {
                    self.ctx.err(
                        "E0102",
                        span_of(pat),
                        "boolean pattern does not match scrutinee type",
                        "pattern type mismatch",
                    );
                }
                let b = toks[0].kind() == SyntaxKind::KwTrue;
                return (PatCover::Bool(b), None);
            }
            Some((_, "Some")) => {
                let inner_ty = match expected {
                    Some(MirType::Option(i)) => Some(&**i),
                    Some(other) => {
                        self.ctx.err(
                            "E0102",
                            span_of(pat),
                            format!(
                                "`Some(...)` pattern requires `Option<T>`, found `{}`",
                                other.canonical_name()
                            ),
                            "pattern type mismatch",
                        );
                        None
                    }
                    None => None,
                };
                if let Some(inner_p) = first_child(pat, SyntaxKind::Pattern) {
                    let direct_var = extract_direct_var_pat(&inner_p);
                    let (inner_cov, _) =
                        self.check_pattern_node(&inner_p, inner_ty, true, bind_in_scope);
                    return (PatCover::Some(Box::new(inner_cov)), direct_var);
                }
                return (PatCover::Invalid, None);
            }
            _ => {}
        }

        let txt =
            first_child(pat, SyntaxKind::Path).map_or_else(|| path_text(pat), |p| path_text(&p));
        match txt.as_str() {
            "_" => (PatCover::Wildcard, None),
            "None" => {
                if expected.is_some_and(|e| !matches!(e, MirType::Option(_))) {
                    self.ctx.err(
                        "E0102",
                        span_of(pat),
                        "`None` pattern requires `Option<T>`",
                        "pattern type mismatch",
                    );
                }
                (PatCover::None, None)
            }
            _ if txt.contains("::") => {
                let Some((ename, vname)) = txt.split_once("::") else {
                    return (PatCover::Invalid, None);
                };
                let enum_spec = match expected {
                    Some(MirType::Enum { name, variants }) => {
                        Some((name.as_str(), variants.as_slice()))
                    }
                    Some(MirType::Struct { name, .. }) => self
                        .ctx
                        .fsms
                        .get(name)
                        .map(|f| (name.as_str(), f.variants.as_slice())),
                    _ => None,
                };
                match (expected, enum_spec) {
                    (_, Some((name, variants))) => {
                        if ename != name {
                            self.ctx.err(
                                "E0102",
                                span_of(pat),
                                format!("mismatched enum pattern `{txt}` for `{name}`"),
                                "wrong enum type",
                            );
                            return (PatCover::Invalid, None);
                        }
                        self.ctx.used_items.insert(name.to_owned());
                        if !variants.iter().any(|(vn, _)| vn == vname) {
                            self.ctx.err(
                                "E0101",
                                span_of(pat),
                                format!("unknown variant `{vname}` on enum `{name}`"),
                                "undeclared variant",
                            );
                            return (PatCover::Invalid, None);
                        }
                        (PatCover::EnumVar(vname.to_owned()), None)
                    }
                    (Some(other), None) => {
                        self.ctx.err(
                            "E0102",
                            span_of(pat),
                            format!(
                                "enum pattern `{txt}` cannot match `{}`",
                                other.canonical_name()
                            ),
                            "pattern type mismatch",
                        );
                        (PatCover::Invalid, None)
                    }
                    (None, None) => (PatCover::Invalid, None),
                }
            }
            _ if allow_var_bind => {
                if bind_in_scope
                    && let Some(btok) = first_child(pat, SyntaxKind::Path)
                        .or_else(|| Some(pat.clone()))
                        .and_then(|n| tokens_non_trivia(&n).into_iter().next())
                {
                    let bty = expected.cloned().unwrap_or(MirType::Unit);
                    self.insert_var(txt.clone(), bty, false, token_span(&btok), false, None);
                }
                (PatCover::Wildcard, Some((txt, span_of(pat))))
            }
            _ => {
                self.ctx.err(
                    "E0102",
                    span_of(pat),
                    format!(
                        "unknown match pattern `{txt}` (use `_` for wildcard or `Enum::Variant`)"
                    ),
                    "invalid pattern",
                );
                (PatCover::Invalid, None)
            }
        }
    }

    /// Finds the innermost active query/message scope matching `cursor_name`.
    fn find_query_scope(&self, cursor_name: &str) -> Option<QueryScope> {
        self.query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == cursor_name)
            .cloned()
    }

    /// Looks up a declared resource by name and projects it as a [`SemaTy`].
    fn resolve_type_of_res(&self, rname: &str) -> SemaTy {
        self.ctx
            .resources
            .get(rname)
            .map_or(SemaTy::Error, |r| SemaTy::Known(r.to_struct_type()))
    }
}

/// Structural pattern coverage tree for recursive `match` exhaustiveness (`E0112`).
enum PatCover {
    Wildcard,
    Bool(bool),
    Int,
    None,
    Some(Box<PatCover>),
    EnumVar(String),
    Invalid,
}

fn is_pattern_exhaustive(ctx: &super::SemaCtx<'_>, ty: &MirType, covers: &[&PatCover]) -> bool {
    if covers.iter().any(|c| matches!(c, PatCover::Wildcard)) {
        return true;
    }
    match ty {
        MirType::Bool => {
            covers.iter().any(|c| matches!(c, PatCover::Bool(true)))
                && covers.iter().any(|c| matches!(c, PatCover::Bool(false)))
        }
        MirType::Option(inner) => {
            let has_none = covers.iter().any(|c| matches!(c, PatCover::None));
            let some_inners: Vec<&PatCover> = covers
                .iter()
                .filter_map(|c| match c {
                    PatCover::Some(i) => Some(&**i),
                    _ => None,
                })
                .collect();
            has_none && !some_inners.is_empty() && is_pattern_exhaustive(ctx, inner, &some_inners)
        }
        MirType::Enum { variants, .. } => variants.iter().all(|(v, _)| {
            covers
                .iter()
                .any(|c| matches!(c, PatCover::EnumVar(cv) if cv == v))
        }),
        MirType::Struct { name, .. } if ctx.fsms.contains_key(name) => {
            ctx.fsms[name].variants.iter().all(|(v, _)| {
                covers
                    .iter()
                    .any(|c| matches!(c, PatCover::EnumVar(cv) if cv == v))
            })
        }
        _ => false,
    }
}

fn extract_direct_var_pat(inner_p: &SyntaxNode) -> Option<(String, Range<usize>)> {
    let p = first_child(inner_p, SyntaxKind::Path)?;
    if inner_p.children().count() != 1
        || tokens_non_trivia(inner_p)
            .iter()
            .any(|t| t.kind() == SyntaxKind::Minus)
    {
        return None;
    }
    let txt = path_text(&p);
    if matches!(txt.as_str(), "_" | "None" | "true" | "false") || txt.contains("::") {
        return None;
    }
    Some((txt, span_of(&p)))
}

fn int_fits_negated_pat(text: &str, ty: &MirType) -> bool {
    parse_int_u64(text).is_some_and(|(v, _)| int_fits_negated(v, ty))
}

fn merge_branch_tys(a: &SemaTy, b: &SemaTy) -> Option<SemaTy> {
    match (a, b) {
        (SemaTy::Error, _) | (_, SemaTy::Error) => Some(SemaTy::Error),
        (SemaTy::Never, other) | (other, SemaTy::Never) => Some(other.clone()),
        (SemaTy::Known(ka), SemaTy::Known(kb)) => (ka == kb).then(|| SemaTy::Known(ka.clone())),
    }
}
