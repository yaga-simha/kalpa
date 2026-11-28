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

use std::collections::HashSet;
use std::ops::Range;

use super::builtins::{
    BinOpClass, binary_lhs_hint, binary_op_class, float_suffix_type, int_suffix_type,
    lookup_gizmo_args, lookup_global_transform_method, lookup_input_method, lookup_math_intrinsic,
    lookup_vec_ctor, swizzle_lane, vec_lanes,
};
use super::check::{BodyChecker, OptColInfo, validate_state_variant_path};
use super::cst::{
    ExprRef, binary_op_kind, expr_children, find_field, is_unsuffixed_num_expr, key_of, last_ident,
    parse_float_f64, parse_int_u64, pattern_binding_token, token_key, token_span, unescape_str,
};
use super::layout::{MAX_ARRAY_LEN, MAX_POD_BYTES, check_array_pod_budget};
use super::query::QueryScope;
use super::{CallTarget, MethodTarget, RepeatCountEval};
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
    /// single-lane vector swizzle, struct field, or array element) and returns its [`MirType`].
    pub(super) fn check_lvalue(&mut self, ex: &ExprRef) -> MirType {
        let ExprRef::Node(node) = ex else {
            self.ctx.err(
                "E0302",
                ex.span(),
                "cannot assign to literal",
                "immutable literal",
            );
            return MirType::Unit;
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
                    ty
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
                    MirType::Unit
                }
            }
            SyntaxKind::FieldExpr => self.check_lvalue_field(node),
            SyntaxKind::IndexExpr => {
                let exprs = expr_children(node);
                if exprs.len() == 2 {
                    let arr_ty = self.check_lvalue(&exprs[0]);
                    if !self.check_expr_ref(&exprs[1], &MirType::U32).is_int() {
                        self.ctx.err(
                            "E0102",
                            exprs[1].span(),
                            "array index must be an integer",
                            "expected integer index",
                        );
                    }
                    if let MirType::Array(elem, _) = arr_ty {
                        self.ctx.expr_types.insert(key_of(node), (*elem).clone());
                        return *elem;
                    } else if arr_ty != MirType::Unit {
                        self.ctx.err(
                            "E0102",
                            exprs[0].span(),
                            format!("cannot index into `{}`", arr_ty.canonical_name()),
                            "not an array",
                        );
                    }
                }
                MirType::Unit
            }
            _ => {
                self.ctx.err(
                    "E0302",
                    span_of(node),
                    "invalid assignment target",
                    "not an assignable l-value",
                );
                MirType::Unit
            }
        }
    }

    /// Validates field-level assignment targets: cursor columns (`c.pos`), single-lane vector
    /// swizzles (`v.x`, recording `swizzle_lvalues`), and mutable struct fields.
    fn check_lvalue_field(&mut self, node: &SyntaxNode) -> MirType {
        let (Some(base), Some(ftok)) = (expr_children(node).into_iter().next(), last_ident(node))
        else {
            return MirType::Unit;
        };
        let fname = ftok.text();

        // Direct query cursor column write (`c.pos = ...`)
        if let ExprRef::Node(ref bn) = base
            && bn.kind() == SyntaxKind::Path
            && let Some(qs) = self.find_query_scope(&path_text(bn))
        {
            if let Some(term) = qs.terms.iter().find(|t| t.binding == fname) {
                if !term.mutable {
                    self.ctx.err(
                        "E0302",
                        span_of(node),
                        format!("cannot mutate immutable query term `c.{fname}`"),
                        "term declared `&T`, not `&mut T`",
                    );
                }
                self.ctx.expr_types.insert(key_of(node), term.ty.clone());
                return term.ty.clone();
            }
            self.ctx.err(
                "E0301",
                span_of(node),
                format!("unknown query column `{fname}` on `{}`", qs.cursor_name),
                "no such binding",
            );
            return MirType::Unit;
        }

        let base_ty = self.check_lvalue(&base);
        match &base_ty {
            MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                if fname.len() == 1
                    && swizzle_lane(fname.as_bytes()[0]).is_some_and(|l| l < vec_lanes(&base_ty))
                {
                    self.ctx.swizzle_lvalues.insert(key_of(node));
                    self.ctx.expr_types.insert(key_of(node), MirType::F32);
                    return MirType::F32;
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
                MirType::Unit
            }
            MirType::Struct { name, fields, .. } => {
                let ty = self.lookup_struct_field(name, fields, fname, span_of(node));
                if ty != MirType::Unit {
                    self.ctx.expr_types.insert(key_of(node), ty.clone());
                }
                ty
            }
            MirType::Unit => MirType::Unit,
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
                MirType::Unit
            }
        }
    }

    // --- Core Expression Dispatch ---

    /// Type-checks either a composite expression CST node or a bare literal token.
    pub(super) fn check_expr_ref(&mut self, ex: &ExprRef, expected: &MirType) -> MirType {
        match ex {
            ExprRef::Node(n) => self.check_expr_node(n, expected),
            ExprRef::Tok(t) => self.check_expr_token(t, expected),
        }
    }

    /// Resolves a bare literal token (`true`, `"str"`, `42`, `1.5`) and records its type in `token_types`.
    pub(super) fn check_expr_token(&mut self, tok: &SyntaxToken, expected: &MirType) -> MirType {
        let ty = match tok.kind() {
            SyntaxKind::KwTrue | SyntaxKind::KwFalse => MirType::Bool,
            SyntaxKind::StringLit => {
                let s = unescape_str(tok.text());
                if let MirType::InlineStr(cap) = expected {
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
            SyntaxKind::IntLit => parse_int_u64(tok.text()).map_or(MirType::I32, |(val, suf)| {
                suf.and_then(int_suffix_type).unwrap_or_else(|| {
                    if expected.is_int() {
                        expected.clone()
                    } else if val > u64::from(u32::MAX) {
                        MirType::I64
                    } else {
                        MirType::I32
                    }
                })
            }),
            SyntaxKind::FloatLit => parse_float_f64(tok.text())
                .and_then(|(_, suf)| suf.and_then(float_suffix_type))
                .unwrap_or_else(|| {
                    if *expected == MirType::F64 {
                        MirType::F64
                    } else {
                        MirType::F32
                    }
                }),
            _ => MirType::Unit,
        };
        if ty != MirType::Unit {
            self.ctx.token_types.insert(token_key(tok), ty.clone());
        }
        ty
    }

    /// Type-checks any composite expression CST node and caches the result in `SemaCtx::expr_types`.
    pub(super) fn check_expr_node(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let ty = match node.kind() {
            SyntaxKind::ParenExpr => expr_children(node)
                .first()
                .map_or(MirType::Unit, |i| self.check_expr_ref(i, expected)),
            SyntaxKind::Block => self.check_block(node, expected),
            SyntaxKind::UnaryExpr => self.check_unary_expr(node, expected),
            SyntaxKind::BinaryExpr => self.check_binary_expr(node, expected),
            SyntaxKind::CastExpr => {
                if let Some(ex) = expr_children(node).first() {
                    self.check_expr_ref(ex, &MirType::Unit);
                }
                first_child(node, SyntaxKind::Type)
                    .map_or(MirType::Unit, |t| self.ctx.resolve_type_node(&t, false))
            }
            SyntaxKind::ArrayExpr => self.check_array_expr(node, expected),
            SyntaxKind::IndexExpr => self.check_index_expr(node),
            SyntaxKind::StructLitExpr => self.check_struct_lit_expr(node),
            SyntaxKind::SomeExpr => {
                let inner_exp = match expected {
                    MirType::Option(i) => (**i).clone(),
                    _ => MirType::Unit,
                };
                let inner_ty = expr_children(node)
                    .first()
                    .map_or(MirType::Unit, |ex| self.check_expr_ref(ex, &inner_exp));
                if !self.ctx.check_option_budget(&inner_ty, span_of(node)) {
                    return MirType::Option(Box::new(MirType::Unit));
                }
                MirType::Option(Box::new(inner_ty))
            }
            SyntaxKind::InStateExpr => {
                self.forbid_in_pure_fn("in_state", span_of(node));
                if let Some(p) = first_child(node, SyntaxKind::Path) {
                    validate_state_variant_path(self.ctx, &path_text(&p), span_of(&p));
                }
                MirType::Bool
            }
            SyntaxKind::IfExpr => self.check_if_expr(node, expected),
            SyntaxKind::MatchExpr => self.check_match_expr(node, expected),
            SyntaxKind::ChainExpr => self.check_chain_expr(node, expected),
            SyntaxKind::CallExpr => self.check_call_expr(node, expected),
            SyntaxKind::FieldExpr => self.check_field_expr(node),
            SyntaxKind::Path => self.check_path_expr(node, expected),
            _ => MirType::Unit,
        };
        self.ctx.expr_types.insert(key_of(node), ty.clone());
        ty
    }

    /// Type-checks unary `-`, `!` (`bool`), and `~` (integer) prefix operators.
    fn check_unary_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let op = tokens_non_trivia(node).first().map(|t| t.kind());
        let Some(inner) = expr_children(node).into_iter().next() else {
            return MirType::Unit;
        };
        let it = self.check_expr_ref(&inner, expected);
        match op {
            Some(SyntaxKind::Bang) => {
                if it != MirType::Bool {
                    self.ctx.err(
                        "E0102",
                        inner.span(),
                        format!("`!` requires `bool`, found `{}`", it.canonical_name()),
                        "expected `bool`",
                    );
                }
                MirType::Bool
            }
            Some(SyntaxKind::Tilde) => {
                if !it.is_int() {
                    self.ctx.err(
                        "E0102",
                        inner.span(),
                        format!("`~` requires integer, found `{}`", it.canonical_name()),
                        "expected integer",
                    );
                }
                it
            }
            _ => it,
        }
    }

    /// Emits `E0111` when an explicit `[T; exp_len]` annotation disagrees with `actual`.
    fn check_array_len_match(&mut self, node: &SyntaxNode, expected: &MirType, actual: u32) {
        if let MirType::Array(_, exp_len) = expected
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
    fn check_array_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let elems = expr_children(node);
        let exp_elem = match expected {
            MirType::Array(e, _) => (**e).clone(),
            _ => MirType::Unit,
        };
        if has_token(node, SyntaxKind::Semi) && elems.len() == 2 {
            let elem_ty = self.check_expr_ref(&elems[0], &exp_elem);
            let cnt_ty = self.check_expr_ref(&elems[1], &MirType::Unit);
            let eval = if cnt_ty.is_int() {
                self.eval_repeat_count(&elems[1])
            } else {
                RepeatCountEval::Invalid
            };
            return match eval {
                RepeatCountEval::Invalid => {
                    self.ctx.err(
                        "E0102",
                        elems[1].span(),
                        "array repeat count must be a non-negative integer constant",
                        "expected non-negative integer constant",
                    );
                    MirType::Unit
                }
                RepeatCountEval::Overflow => {
                    self.ctx.err(
                        "E0104",
                        span_of(node),
                        format!("array repeat count exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"),
                        "array exceeds compile-time limit",
                    );
                    MirType::Unit
                }
                RepeatCountEval::Count(raw_count) => {
                    match check_array_pod_budget(&elem_ty, raw_count) {
                        Ok(count) => {
                            self.check_array_len_match(node, expected, count);
                            MirType::Array(Box::new(elem_ty), count)
                        }
                        Err(_) => {
                            self.ctx.err(
                            "E0104",
                            span_of(node),
                            format!("array repeat count ({raw_count}) exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"),
                            "array exceeds compile-time limit",
                        );
                            MirType::Unit
                        }
                    }
                }
            };
        }

        let mut elem_ty = exp_elem;
        for e in &elems {
            let got = self.check_expr_ref(e, &elem_ty);
            if elem_ty == MirType::Unit {
                elem_ty = got;
            } else {
                self.expect_ty(
                    &got,
                    &elem_ty,
                    e.span(),
                    "array element type mismatch",
                    "mismatched element type",
                );
            }
        }
        if check_array_pod_budget(&elem_ty, elems.len() as u64).is_err() {
            self.ctx.err(
                "E0104",
                span_of(node),
                format!("array literal exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"),
                "array exceeds compile-time limit",
            );
        }
        self.check_array_len_match(node, expected, elems.len() as u32);
        MirType::Array(Box::new(elem_ty), elems.len() as u32)
    }

    /// Type-checks `arr[idx]` array indexing, requiring integer indices and `[T; N]` base types.
    fn check_index_expr(&mut self, node: &SyntaxNode) -> MirType {
        let ch = expr_children(node);
        if ch.len() != 2 {
            return MirType::Unit;
        }
        let arr_ty = self.check_expr_ref(&ch[0], &MirType::Unit);
        if !self.check_expr_ref(&ch[1], &MirType::U32).is_int() {
            self.ctx.err(
                "E0102",
                ch[1].span(),
                "array index must be an integer",
                "expected integer",
            );
        }
        if let MirType::Array(elem, _) = arr_ty {
            *elem
        } else {
            self.ctx.err(
                "E0102",
                ch[0].span(),
                format!("cannot index into `{}`", arr_ty.canonical_name()),
                "not an array",
            );
            MirType::Unit
        }
    }

    /// Type-checks `Struct { ... }`, `Event { ... }`, or `Message { ... }` literal expressions.
    fn check_struct_lit_expr(&mut self, node: &SyntaxNode) -> MirType {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return MirType::Unit;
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
            return MirType::Unit;
        };
        self.ctx.used_items.insert(name.clone());
        if let MirType::Struct { ref fields, .. } = st_ty
            && let Some(fil) = first_child(node, SyntaxKind::FieldInitList)
        {
            self.check_field_init_list(&fil, fields, &name);
        }
        st_ty
    }

    /// Type-checks binary operators, including unsuffixed LHS promotion (`1 + x_u32`) and
    /// vector/quaternion/matrix linear algebra products (`vec3 * f32`, `quat * vec3`, `mat4 * vec4`).
    fn check_binary_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let ch = expr_children(node);
        let op = binary_op_kind(node);
        if ch.len() < 2 {
            return MirType::Unit;
        }
        let class = binary_op_class(op);
        let mut lty = self.check_expr_ref(&ch[0], &binary_lhs_hint(class, expected));
        let rty = self.check_expr_ref(&ch[1], &lty);
        if is_unsuffixed_num_expr(&ch[0])
            && lty != rty
            && ((lty == MirType::I32 && rty.is_int())
                || (lty == MirType::F32 && rty == MirType::F64))
        {
            lty = self.check_expr_ref(&ch[0], &rty);
        }

        match class {
            BinOpClass::Logic => {
                if lty != MirType::Bool || rty != MirType::Bool {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        "logical `&&`/`||` operands must be `bool`",
                        "expected `bool`",
                    );
                }
                return MirType::Bool;
            }
            BinOpClass::Cmp => {
                if lty != rty && lty != MirType::Unit && rty != MirType::Unit {
                    self.ctx.err(
                        "E0102",
                        span_of(node),
                        format!(
                            "cannot compare `{}` with `{}`",
                            lty.canonical_name(),
                            rty.canonical_name()
                        ),
                        "type mismatch",
                    );
                }
                return MirType::Bool;
            }
            BinOpClass::Arith => {}
        }
        if op == Some(SyntaxKind::Star) {
            match (&lty, &rty) {
                (MirType::Vec2 | MirType::Vec3 | MirType::Vec4, MirType::F32) => return lty,
                (MirType::F32, MirType::Vec2 | MirType::Vec3 | MirType::Vec4) => return rty,
                (MirType::Quat, MirType::Quat) => return MirType::Quat,
                (MirType::Quat, MirType::Vec3) => return MirType::Vec3,
                (MirType::Mat4, MirType::Vec4) => return MirType::Vec4,
                (MirType::Mat4, MirType::Mat4) => return MirType::Mat4,
                _ => {}
            }
        }
        if op == Some(SyntaxKind::Slash)
            && matches!(lty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
            && rty == MirType::F32
        {
            return lty;
        }
        if lty != rty && lty != MirType::Unit && rty != MirType::Unit {
            self.ctx.err(
                "E0102",
                span_of(node),
                format!(
                    "mismatched binary operand types `{}` and `{}`",
                    lty.canonical_name(),
                    rty.canonical_name()
                ),
                "type mismatch",
            );
        }
        lty
    }

    /// Resolves `None`, locals, `const`s, observer event/target bindings, resources, vector
    /// constants (`vec3::UP`), and `Enum::Variant` paths.
    fn check_path_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let txt = path_text(node);
        if txt == "None" {
            return match expected {
                MirType::Option(inner) => MirType::Option(inner.clone()),
                _ => MirType::Option(Box::new(MirType::Unit)),
            };
        }
        if let Some(v) = self.lookup_var_mut(&txt) {
            v.used = true;
            return v.ty.clone();
        }
        if let Some((cty, _, _)) = self.ctx.const_vals.get(&txt).cloned() {
            self.ctx.used_items.insert(txt);
            return cty;
        }
        if let Some((ev_name, ev_ty)) = &self.event_payload
            && ev_name == &txt
        {
            return ev_ty.clone();
        }
        if self.event_target.as_deref() == Some(txt.as_str()) {
            return MirType::Entity;
        }
        if let Some((_, rname, _, _)) = self
            .res_params
            .iter()
            .find(|(b, _, _, _)| b == &txt)
            .cloned()
        {
            return self.resolve_type_of_res(&rname);
        }
        if let Some(c) = self.ctx.eval_builtin_vec_const(&txt, expected) {
            return c.ty();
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
            return en.clone();
        }
        if self.query_scopes.iter().any(|q| q.cursor_name == txt) {
            return MirType::Unit;
        }
        self.ctx.err(
            "E0301",
            span_of(node),
            format!("unresolved identifier `{txt}`"),
            "not found in this scope",
        );
        MirType::Unit
    }

    // --- Field Access, Swizzles, Methods & Function Calls ---

    /// Type-checks method calls, query/message cursor column reads (`c.pos`, `msg.dmg`), vector
    /// swizzles (`.xy`, `.rgb`), and struct field reads.
    fn check_field_expr(&mut self, node: &SyntaxNode) -> MirType {
        let (Some(base), Some(ftok)) = (expr_children(node).into_iter().next(), last_ident(node))
        else {
            return MirType::Unit;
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
                    f.ty.clone()
                } else {
                    self.ctx.err(
                        "E0106",
                        span_of(node),
                        format!("unknown field `{fname}` on message `{}`", qs.msg_name),
                        "no such field",
                    );
                    MirType::Unit
                };
            }
            if fname == "entity" && qs.allow_implicit_entity {
                return MirType::Entity;
            }
            if let Some(term) = qs.terms.iter().find(|t| t.binding == fname) {
                return if term.optional {
                    MirType::Option(Box::new(term.ty.clone()))
                } else {
                    term.ty.clone()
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
            return MirType::Unit;
        }

        let base_ty = self.check_expr_ref(&base, &MirType::Unit);
        match &base_ty {
            MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                let lanes = vec_lanes(&base_ty);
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
                    return MirType::Unit;
                }
                match fname.len() {
                    1 => MirType::F32,
                    2 => MirType::Vec2,
                    3 => MirType::Vec3,
                    _ => MirType::Vec4,
                }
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
                MirType::Unit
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
    ) -> MirType {
        if let Some(f) = find_field(fields, fname) {
            f.ty.clone()
        } else {
            self.ctx.err_field(sp, owner, fname);
            MirType::Unit
        }
    }

    /// Resolves built-in methods on `InputSnapshot`, `Option<T>`, `InlineStr<N>`, and `GlobalTransform`.
    fn check_method_call(
        &mut self,
        node: &SyntaxNode,
        base: &ExprRef,
        fname: &str,
        args: &[ExprRef],
    ) -> MirType {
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
                _ => 0,
            };
            self.ctx
                .method_targets
                .insert(key_of(node), MethodTarget::Input(res_idx, mk, code));
            return MirType::Bool;
        }

        let base_ty = self.check_expr_ref(base, &MirType::Unit);
        let resolved = match &base_ty {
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
                            let dt = self.check_expr_ref(def, &inner_ty);
                            if dt != inner_ty && dt != MirType::Unit {
                                self.ctx.err(
                                    "E0102",
                                    def.span(),
                                    "`unwrap_or` default type mismatch",
                                    "mismatched type",
                                );
                            }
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
            return ret;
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
        MirType::Unit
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
            let got = self.check_expr_ref(a, pt);
            if got != *pt && got != MirType::Unit {
                self.ctx.err(
                    code,
                    a.span(),
                    format!(
                        "argument type mismatch: expected `{}`, found `{}`",
                        pt.canonical_name(),
                        got.canonical_name()
                    ),
                    labels.1,
                );
            }
        }
    }

    /// Resolves vector constructors, `debug::gizmo_*`, the 12 math intrinsics, `extern fn`, and
    /// local helper `fn` calls, recording dispatch targets in `SemaCtx::call_targets`.
    fn check_call_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return MirType::Unit;
        };
        let cname = path_text(&p);
        let args = first_child(node, SyntaxKind::ArgList)
            .map(|al| expr_children(&al))
            .unwrap_or_default();

        if let Some(target) = lookup_vec_ctor(&cname) {
            let arg_tys: Vec<MirType> = args
                .iter()
                .map(|a| self.check_expr_ref(a, &MirType::F32))
                .collect();
            let lanes: usize = arg_tys
                .iter()
                .map(|t| match t {
                    MirType::F32 => 1,
                    MirType::Vec2 => 2,
                    MirType::Vec3 => 3,
                    MirType::Vec4 | MirType::Quat => 4,
                    _ => 99,
                })
                .sum();
            let valid = (args.len() == 1 && arg_tys[0] == MirType::F32 && target != MirType::Quat)
                || lanes == vec_lanes(&target) as usize;
            if !valid {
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
            return target;
        }

        if let Some(gk) = cname.strip_prefix("debug::") {
            let Some(expected_args) = lookup_gizmo_args(gk) else {
                self.ctx.err(
                    "E0402",
                    span_of(&p),
                    format!("unknown debug gizmo `{cname}`"),
                    "expected `gizmo_line`, `gizmo_sphere`, or `gizmo_aabb`",
                );
                return MirType::Unit;
            };
            self.check_call_args(
                &args,
                expected_args,
                span_of(node),
                &format!("`{cname}`"),
                "E0402",
                ("wrong gizmo argument count", "gizmo argument type mismatch"),
            );
            return MirType::Unit;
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
            return ret;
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
            return sig.ret;
        }

        self.ctx.err_unknown(span_of(&p), "function", &cname);
        MirType::Unit
    }

    /// Type-checks the 12 built-in math intrinsics, propagating expected vector/float widths.
    fn check_math_intrinsic(
        &mut self,
        ik: IntrinsicKind,
        args: &[ExprRef],
        expected: &MirType,
        sp: Range<usize>,
    ) -> MirType {
        let hint = if *expected != MirType::Unit {
            expected.clone()
        } else {
            MirType::F32
        };
        let mut tys = Vec::with_capacity(args.len());
        if let Some(first) = args.first() {
            let t0 = self.check_expr_ref(first, &hint);
            tys.push(t0.clone());
            for (idx, a) in args.iter().enumerate().skip(1) {
                let arg_hint = if *expected == MirType::Unit && t0 != MirType::Unit {
                    if ik == IntrinsicKind::Mix && idx == 2 {
                        if t0 == MirType::F64 {
                            MirType::F64
                        } else {
                            MirType::F32
                        }
                    } else {
                        t0.clone()
                    }
                } else {
                    hint.clone()
                };
                tys.push(self.check_expr_ref(a, &arg_hint));
            }
            if *expected == MirType::Unit
                && is_unsuffixed_num_expr(first)
                && let Some(t1) = tys.get(1).cloned()
                && ((tys[0] == MirType::I32 && t1.is_int() && t1 != MirType::I32)
                    || (tys[0] == MirType::F32 && t1 == MirType::F64))
            {
                tys[0] = self.check_expr_ref(first, &t1);
            }
        }
        match ik {
            IntrinsicKind::Dot | IntrinsicKind::Length => MirType::F32,
            IntrinsicKind::Cross => MirType::Vec3,
            IntrinsicKind::Mix => {
                if tys.len() != 3 {
                    self.ctx.err(
                        "E0102",
                        sp,
                        "`mix(a, b, t)` expects 3 arguments",
                        "wrong argument count",
                    );
                }
                tys.first().cloned().unwrap_or(MirType::F32)
            }
            _ => tys.first().cloned().unwrap_or(MirType::F32),
        }
    }

    // --- Control-Flow Expressions (`if` / `if let` / `match`) ---

    /// Type-checks `if` / `if let Some(x) = ...` expressions and records optional query column
    /// aliases (`?&T` / `?&mut T`) in `SemaCtx::query_opt_aliases`.
    pub(super) fn check_if_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let blks = children_of(node, SyntaxKind::Block);
        let cond_ref = expr_children(node).into_iter().find(|e| match e {
            ExprRef::Node(n) => !matches!(n.kind(), SyntaxKind::Block | SyntaxKind::IfExpr),
            ExprRef::Tok(_) => true,
        });

        let mut alias_binding: Option<(String, MirType, Range<usize>, Option<OptColInfo>)> = None;
        if has_token(node, SyntaxKind::KwLet) {
            if let Some(cond) = cond_ref {
                let opt_info = match &cond {
                    ExprRef::Node(cn) if cn.kind() == SyntaxKind::FieldExpr => {
                        self.resolve_opt_col_ref(cn)
                    }
                    _ => None,
                };
                let (inner_ty, opt_col) = if let Some(info) = opt_info {
                    (info.inner_ty.clone(), Some(info))
                } else {
                    let cty = self.check_expr_ref(&cond, &MirType::Unit);
                    let inner = match cty {
                        MirType::Option(i) => *i,
                        _ => {
                            self.ctx.err(
                                "E0102",
                                cond.span(),
                                format!(
                                    "`if let` requires `Option<T>`, found `{}`",
                                    cty.canonical_name()
                                ),
                                "expected `Option<T>`",
                            );
                            MirType::Unit
                        }
                    };
                    (inner, None)
                };
                if let Some(pat) = first_child(node, SyntaxKind::Pattern)
                    && let Some(btok) = pattern_binding_token(&pat)
                {
                    let bname = btok.text().to_owned();
                    if opt_col.is_some() {
                        self.ctx
                            .query_opt_aliases
                            .insert(key_of(node), bname.clone());
                    }
                    alias_binding = Some((bname, inner_ty, token_span(&btok), opt_col));
                }
            }
        } else if let Some(cond) = cond_ref {
            self.require_bool(&cond, "`if` condition");
        }

        let then_ty = if let Some(then_blk) = blks.first() {
            self.push_scope();
            if let Some((bname, bty, sp, opt_info)) = alias_binding {
                let is_mut = opt_info.as_ref().is_some_and(|o| o.mutable);
                self.insert_var(bname, bty, is_mut, sp, false, opt_info);
            }
            let t = self.check_block(then_blk, expected);
            self.pop_scope();
            t
        } else {
            MirType::Unit
        };

        let else_ty = if let Some(else_if) = first_child(node, SyntaxKind::IfExpr) {
            self.check_if_expr(&else_if, expected)
        } else if let Some(else_blk) = blks.get(1) {
            self.check_block(else_blk, &then_ty)
        } else {
            MirType::Unit
        };

        if then_ty != MirType::Unit && else_ty != MirType::Unit && then_ty != else_ty {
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
        }
        if blks.len() >= 2 || first_child(node, SyntaxKind::IfExpr).is_some() {
            then_ty
        } else {
            MirType::Unit
        }
    }

    /// Returns `OptColInfo` if `field_node` is `cursor.opt_col` targeting an optional query column.
    fn resolve_opt_col_ref(&self, field_node: &SyntaxNode) -> Option<OptColInfo> {
        let ExprRef::Node(bn) = expr_children(field_node).into_iter().next()? else {
            return None;
        };
        if bn.kind() != SyntaxKind::Path {
            return None;
        }
        let col_tok = last_ident(field_node)?;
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
        })
    }

    /// Type-checks `match` arms and enforces exhaustiveness over `bool`, `Option<T>`, and enums (`E0112`).
    pub(super) fn check_match_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let scrut_ty = expr_children(node)
            .into_iter()
            .find(|e| !matches!(e, ExprRef::Node(n) if n.kind() == SyntaxKind::Block))
            .map_or(MirType::Unit, |s| self.check_expr_ref(&s, &MirType::Unit));

        let (mut has_wildcard, mut seen_bool, mut seen_opt, mut seen_enum) =
            (false, [false; 2], [false; 2], HashSet::new());
        let mut arm_ty = expected.clone();

        for arm in children_of(node, SyntaxKind::MatchArm) {
            self.push_scope();
            if let Some(pat) = first_child(&arm, SyntaxKind::Pattern) {
                let ptxt = first_child(&pat, SyntaxKind::Path)
                    .map_or_else(|| path_text(&pat), |p| path_text(&p));
                if ptxt == "_" {
                    has_wildcard = true;
                } else if has_token(&pat, SyntaxKind::KwTrue) {
                    seen_bool[1] = true;
                } else if has_token(&pat, SyntaxKind::KwFalse) {
                    seen_bool[0] = true;
                } else if ptxt == "None" {
                    seen_opt[0] = true;
                } else if tokens_non_trivia(&pat)
                    .first()
                    .is_some_and(|t| t.text() == "Some")
                {
                    seen_opt[1] = true;
                    if let Some(btok) = pattern_binding_token(&pat) {
                        let inner = match &scrut_ty {
                            MirType::Option(i) => (**i).clone(),
                            _ => MirType::Unit,
                        };
                        self.insert_var(
                            btok.text().to_owned(),
                            inner,
                            false,
                            token_span(&btok),
                            false,
                            None,
                        );
                    }
                } else if let Some((_, vname)) = ptxt.split_once("::") {
                    seen_enum.insert(vname.to_owned());
                }
            }
            let got = self.check_closure_body(&arm, &arm_ty);
            if arm_ty == MirType::Unit {
                arm_ty = got;
            } else if got != arm_ty && got != MirType::Unit {
                self.ctx.err(
                    "E0102",
                    span_of(&arm),
                    "match arm type mismatch",
                    "incompatible arm type",
                );
            }
            self.pop_scope();
        }

        if !has_wildcard {
            let exhaustive = match &scrut_ty {
                MirType::Bool => seen_bool[0] && seen_bool[1],
                MirType::Option(_) => seen_opt[0] && seen_opt[1],
                MirType::Enum { variants, .. } => {
                    variants.iter().all(|(v, _)| seen_enum.contains(v))
                }
                _ => false,
            };
            if !exhaustive {
                self.ctx.err_help(
                    "E0112",
                    span_of(node),
                    format!("non-exhaustive `match` on `{}`", scrut_ty.canonical_name()),
                    "missing match patterns",
                    "cover all variants or add a `_ => ...` wildcard arm",
                );
            }
        }
        arm_ty
    }

    /// Finds the innermost active query/message scope matching `cursor_name`.
    fn find_query_scope(&self, cursor_name: &str) -> Option<QueryScope> {
        self.query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == cursor_name)
            .cloned()
    }

    /// Looks up a declared resource by name and projects it as a [`MirType::Struct`].
    fn resolve_type_of_res(&self, rname: &str) -> MirType {
        self.ctx
            .resources
            .get(rname)
            .map_or(MirType::Unit, |r| r.to_struct_type())
    }
}
