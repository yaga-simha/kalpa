//! Deterministic `#[repr(C)]` POD layout solver, `Option<T>` niche sizing, and DoS bounds.
//!
//! # Intent
//! Guarantee that every Kratu `struct`, `component`, `resource`, `event`, and `message` has an
//! exact, compiler-independent C-ABI Plain-Old-Data (`#[repr(C)]`) byte layout and initial
//! `default_bytes` image—so Cranelift JIT machine code, `kalpa_runtime`, and transpiled Bevy
//! Rust agree on every offset, while untrusted live scripts can never OOM or hang the editor.
//!
//! # How It Delivers
//! 1. **Field layout (`solve_field_block`):** Walks `FieldDecl` items in declaration order,
//!    aligning each field via `align_up(offset, f_align)`. Any inter-field or tail alignment gap
//!    synthesizes an explicit zeroed `_kalpa_pad_N` field (`is_padding: true`), or emits `E0104`
//!    when `@no_pad` is present.
//! 2. **Default-byte baking:** Evaluates each field's `= <const_expr>` initializer (or synthesizes
//!    its type's deterministic zero/identity default, e.g. `quat::IDENTITY`) and serializes it
//!    into `default_bytes` via `write_const_val_bytes`.
//! 3. **`Option<T>` niche sizing (`checked_pod_option_size`):** Uses `8 B` for `Option<Entity>`
//!    (`0_u64 = None`), `1 B` for `Option<bool>` (`2 = None`), `1 B` for `Option<Enum>` (`255 = None`,
//!    enforcing `E0105`), and tagged `#[repr(C)] { is_some: u8, _pad, value: T }` for other types.
//! 4. **Compile-time DoS guards (`MAX_ARRAY_LEN`, `MAX_POD_BYTES`, `checked_type_weight`):**
//!    Caps every array dimension at `65_536` elements and every POD type at `1 MiB` (`1_048_576 B`).
//!    `checked_type_weight` counts every non-padding leaf as `>= 1` and memoizes named structs so
//!    nested ZST arrays (`[[[u8; 0]; 65536]; 65536]`) and 21-level binary struct DAGs (`2^21`
//!    leaves) reject in microseconds with `E0104`.
//!
//! # Constraints & Order of Operations
//! - Must run in Pass 2 **after** scalar/array-length `const`s resolve (so `[T; N]` lengths are
//!   known) and **before** struct-typed `const`s and component/resource/event/message blocks.
//! - Rejects `()` and `usize` in stored fields (`E0103`) and requires `InlineStr<N>` capacities
//!   to be positive multiples of `4` (`<= MAX_POD_BYTES - 4`) so `InlineStr` stays 4-byte aligned.
//!
//! # Outcomes
//! Produces `(total_size, max_align, solved_fields, default_bytes)` ready for `TypeDefInfo`,
//! `compute_schema_hash` (which ignores `_kalpa_pad_N`), and `MirType::Struct`.
//!
//! # Example
//! ```text
//! component Example { flag: u8 = 1, speed: f32 = 5.0 }
//! // Solved layout:
//! //   offset 0: flag         (u8,  1 B)
//! //   offset 1: _kalpa_pad_0 ([u8; 3], 3 B, is_padding = true)
//! //   offset 4: speed        (f32, 4 B)
//! //   total = 8 B, align = 4 B, default_bytes = [0x01, 0, 0, 0, 0x00, 0x00, 0xA0, 0x40]
//! ```

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use kalpa_abi::FIELD_TYPE_ARRAY;

use super::builtins::{PrimitiveLookup, lookup_primitive_type};
use super::const_eval::ConstVal;
use super::cst::{
    after_eq_lit_token, first_ident, first_ident_name_span, is_expr_kind, key_of, parse_int_u64,
    token_span,
};
use super::{SemaCtx, SemaTy};
use crate::mir::types::{ExternParamMode, MirConst, MirEnumVariant, MirField, MirType, align_up};
use crate::syntax::{
    SyntaxKind, SyntaxNode, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

/// Maximum number of elements allowed in any single `[T; N]` array dimension.
pub(crate) const MAX_ARRAY_LEN: u32 = 65_536;

/// Maximum byte size (and maximum structural weight) allowed for any Kratu POD type (`1 MiB`).
pub(crate) const MAX_POD_BYTES: u32 = 1_048_576;

/// Reason an array type or literal exceeded Kratu's compile-time POD budget (`E0104`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArrayBudgetErr {
    /// Element count exceeds [`MAX_ARRAY_LEN`] (or overflowed `u64`).
    TooManyElements,
    /// Total byte size or memoized structural weight exceeds [`MAX_POD_BYTES`].
    TooManyBytes,
}

/// Computes the physical byte size of `Option<inner>` under Kratu's POD ABI (`None` on overflow).
///
/// Mirrors `MirType::option_niche_layout`:
/// - `Option<Entity>` -> `8 B` (`0_u64 == EntityBits::INVALID` is `None`)
/// - `Option<bool>`   -> `1 B` (`0 = false`, `1 = true`, `2 = None`)
/// - `Option<Enum>`   -> `1 B` (`255 = None`; enums with `> 255` variants or `= 255` fail `E0105`)
/// - Other `T`        -> `#[repr(C)] { is_some: u8, _pad, value: T }`, rounded up to `align(T)`.
pub(crate) fn checked_pod_option_size(inner: &MirType) -> Option<u32> {
    match inner {
        MirType::Entity => Some(8),
        MirType::Bool | MirType::Enum { .. } => Some(1),
        MirType::TaggedEnum { size, .. } => Some(*size),
        _ => {
            let (v_size, v_align) = inner.layout();
            let align = u64::from(v_align.max(1));
            let mask = align - 1;
            let val_off = (1u64 + mask) & !mask;
            let total = val_off.checked_add(u64::from(v_size))?.checked_add(mask)? & !mask;
            u32::try_from(total).ok()
        }
    }
}

/// Computes a bounded structural weight for `ty`, returning `None` if it exceeds [`MAX_POD_BYTES`].
///
/// Every non-padding leaf counts as at least `1` so zero-sized arrays cannot bypass the size cap,
/// and named `MirType::Struct` entries are memoized by `(name, size, field_count)` so exponential
/// binary struct DAGs reject in microseconds.
pub(crate) fn checked_type_weight(ty: &MirType) -> Option<u64> {
    checked_type_weight_memo(ty, &mut HashMap::new())
}

/// Memoized recursive implementation of `checked_type_weight`.
///
/// Keying `memo` by `(name, size, field_count)` prevents exponential traversal on diamond/binary
/// struct DAGs (`D21` with `2^21` leaves) while keeping total stack depth bounded by DAG height.
fn checked_type_weight_memo<'a>(
    ty: &'a MirType,
    memo: &mut HashMap<(&'a str, u32, usize), u64>,
) -> Option<u64> {
    let cap = u64::from(MAX_POD_BYTES);
    let weight = match ty {
        MirType::Array(elem, len) => checked_type_weight_memo(elem, memo)?
            .max(1)
            .checked_mul(u64::from(*len))?,
        MirType::Struct {
            name, size, fields, ..
        } => {
            let key = (name.as_str(), *size, fields.len());
            if !name.is_empty()
                && let Some(&cached) = memo.get(&key)
            {
                return Some(cached);
            }
            let mut sum = 0u64;
            for f in fields.iter().filter(|f| !f.is_padding) {
                sum = sum.checked_add(checked_type_weight_memo(&f.ty, memo)?.max(1))?;
                if sum > cap {
                    return None;
                }
            }
            let res = sum.max(u64::from(*size)).max(1);
            if !name.is_empty() && res <= cap {
                memo.insert(key, res);
            }
            res
        }
        MirType::Option(inner) => checked_type_weight_memo(inner, memo)?
            .max(u64::from(checked_pod_option_size(inner)?))
            .max(1),
        MirType::TaggedEnum { size, variants, .. } => {
            let mut sum = 0u64;
            for v in variants {
                for f in v.fields.iter().filter(|f| !f.is_padding) {
                    sum = sum.checked_add(checked_type_weight_memo(&f.ty, memo)?.max(1))?;
                    if sum > cap {
                        return None;
                    }
                }
            }
            sum.max(u64::from(*size)).max(1)
        }
        MirType::Tuple(elems) => {
            let mut sum = 0u64;
            for el in elems {
                sum = sum.checked_add(checked_type_weight_memo(el, memo)?.max(1))?;
                if sum > cap {
                    return None;
                }
            }
            sum.max(u64::from(ty.size())).max(1)
        }
        other => u64::from(other.size()).max(1),
    };
    (weight <= cap).then_some(weight)
}

/// Validates that `[elem; raw_len]` fits within both [`MAX_ARRAY_LEN`] and [`MAX_POD_BYTES`].
pub(super) fn check_array_pod_budget(elem: &MirType, raw_len: u64) -> Result<u32, ArrayBudgetErr> {
    if raw_len > u64::from(MAX_ARRAY_LEN) {
        return Err(ArrayBudgetErr::TooManyElements);
    }
    let cap = u64::from(MAX_POD_BYTES);
    let bytes_ok = u64::from(elem.size())
        .checked_mul(raw_len)
        .is_some_and(|b| b <= cap);
    let weight_ok = checked_type_weight(elem)
        .and_then(|w| w.max(1).checked_mul(raw_len))
        .is_some_and(|w| w <= cap);
    if !bytes_ok || !weight_ok {
        return Err(ArrayBudgetErr::TooManyBytes);
    }
    Ok(raw_len as u32)
}

/// Returns `true` if `Option<inner>` fits within [`MAX_POD_BYTES`] in both byte size and weight.
pub(super) fn option_fits_pod_budget(inner: &MirType) -> bool {
    checked_pod_option_size(inner).is_some_and(|sz| sz <= MAX_POD_BYTES)
        && checked_type_weight(inner).is_some_and(|w| w <= u64::from(MAX_POD_BYTES))
}

/// Synthesizes an explicit zero-initialized `_kalpa_pad_N` field spanning `pad_len` bytes.
fn make_padding_field(pad_idx: u32, offset: u32, pad_len: u32) -> MirField {
    let pad_ty = MirType::Array(Box::new(MirType::U8), pad_len);
    MirField {
        name: format!("_kalpa_pad_{pad_idx}"),
        type_hash: pad_ty.type_hash(),
        type_tag: FIELD_TYPE_ARRAY,
        ty: pad_ty,
        offset,
        size: pad_len,
        align: 1,
        is_padding: true,
    }
}

impl SemaCtx<'_> {
    /// Solves the deterministic `#[repr(C)]` POD layout and `default_bytes` image for a `FieldBlock`.
    ///
    /// Returns `(total_size, max_align, solved_fields, default_bytes)` with explicit `_kalpa_pad_N`
    /// fields inserted for every alignment gap (and `E0104` emitted when `@no_pad` forbids gaps).
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub(super) fn solve_field_block(
        &mut self,
        owner: &SyntaxNode,
        no_pad: bool,
    ) -> (u32, u32, Vec<MirField>, Vec<u8>) {
        let Some(fb) = first_child(owner, SyntaxKind::FieldBlock) else {
            return (0, 1, Vec::new(), Vec::new());
        };
        let (mut offset, mut total_weight, mut max_align, mut pad_idx) = (0u32, 0u64, 1u32, 0u32);
        let (mut fields, mut defaults, mut seen) = (Vec::new(), Vec::new(), HashSet::new());

        for fd in children_of(&fb, SyntaxKind::FieldDecl) {
            let Some(ftok) = first_ident(&fd) else {
                continue;
            };
            let fname = ftok.text().to_owned();
            if !seen.insert(fname.clone()) {
                self.err(
                    "E0303",
                    span_of(&fd),
                    format!("duplicate field `{fname}`"),
                    "duplicate field name",
                );
            }
            let Some(ty_n) = first_child(&fd, SyntaxKind::Type) else {
                continue;
            };
            let ty = self.resolve_type_node(&ty_n, true);
            if matches!(
                ty,
                MirType::Unit | MirType::Usize | MirType::Tuple(_) | MirType::OpaqueResource(_)
            ) {
                let msg = format!(
                    "non-POD type `{}` cannot be stored in fields",
                    ty.canonical_name()
                );
                let help = if matches!(ty, MirType::Tuple(_)) {
                    "use a named `struct` instead"
                } else if matches!(ty, MirType::OpaqueResource(_)) {
                    "opaque resources can only be borrowed via `&R` or `&mut R` in system headers"
                } else {
                    "use `u32` or `u64` instead"
                };
                self.err_help("E0103", span_of(&ty_n), msg, "banned in stored POD", help);
            }

            let (f_size, f_align) = ty.layout();
            max_align = max_align.max(f_align);
            let aligned = align_up(offset, f_align);
            if aligned > offset {
                let pad_len = aligned - offset;
                if no_pad {
                    let msg = format!(
                        "`@no_pad` forbids {pad_len}-byte alignment padding before `{fname}`"
                    );
                    self.err_help(
                        "E0104",
                        span_of(&fd),
                        msg,
                        "implicit alignment gap",
                        "reorder fields largest-alignment-first or drop `@no_pad`",
                    );
                }
                fields.push(make_padding_field(pad_idx, offset, pad_len));
                pad_idx += 1;
            }
            offset = aligned;

            let next_offset = offset.checked_add(f_size);
            let next_weight = checked_type_weight(&ty)
                .map(|w| w.max(1))
                .and_then(|w| total_weight.checked_add(w));
            if offset > MAX_POD_BYTES
                || next_offset.is_none_or(|e| e > MAX_POD_BYTES)
                || next_weight.is_none_or(|w| w > u64::from(MAX_POD_BYTES))
            {
                let msg = format!("POD type size exceeds maximum of {MAX_POD_BYTES} bytes");
                self.err(
                    "E0104",
                    span_of(&fb),
                    msg,
                    "POD size exceeds compile-time limit",
                );
                return (0, max_align, Vec::new(), Vec::new());
            }
            total_weight = next_weight.unwrap_or(u64::from(MAX_POD_BYTES));

            let def_val = self.eval_field_default(&fd, &fname, &ty);
            defaults.push((offset, ty.clone(), def_val));
            fields.push(MirField {
                name: fname,
                type_hash: ty.type_hash(),
                type_tag: ty.abi_field_tag().unwrap_or(0),
                ty,
                offset,
                size: f_size,
                align: f_align,
                is_padding: false,
            });
            offset = next_offset.unwrap_or(MAX_POD_BYTES);
        }

        let total_size = if fields.is_empty() {
            0
        } else {
            align_up(offset, max_align)
        };
        if total_size > MAX_POD_BYTES {
            let msg = format!(
                "POD type size ({total_size} bytes) exceeds maximum of {MAX_POD_BYTES} bytes"
            );
            self.err(
                "E0104",
                span_of(&fb),
                msg,
                "POD size exceeds compile-time limit",
            );
            return (0, max_align, Vec::new(), Vec::new());
        }
        if total_size > offset {
            let pad_len = total_size - offset;
            if no_pad {
                let msg = format!("`@no_pad` forbids {pad_len}-byte tail padding");
                self.err_help(
                    "E0104",
                    span_of(&fb),
                    msg,
                    "tail alignment gap",
                    "reorder fields or add explicit padding field",
                );
            }
            fields.push(make_padding_field(pad_idx, offset, pad_len));
        }

        let mut default_bytes = vec![0u8; total_size as usize];
        for (off, ty, cval) in defaults {
            self.write_const_val_bytes(&mut default_bytes, off as usize, &ty, &cval);
        }
        (total_size, max_align, fields, default_bytes)
    }

    /// Evaluates an optional `= <const_expr>` default initializer for field `fname`, falling back
    /// to `default_const_val_for_type(ty)` (and emitting `E0102` once) on failure.
    fn eval_field_default(&mut self, fd: &SyntaxNode, fname: &str, ty: &MirType) -> ConstVal {
        if !has_token(fd, SyntaxKind::Eq) {
            return self.default_const_val_for_type(ty);
        }
        // Snapshot diag count so we only emit generic `E0102` when no deeper error already fired.
        let prev = self.diags.len();
        let evaluated = if let Some(def_expr) = fd.children().find(|c| is_expr_kind(c.kind())) {
            self.eval_const_val(&def_expr, ty)
        } else if let Some(tok) = after_eq_lit_token(fd) {
            self.eval_const_token(&tok, ty).map(ConstVal::Scalar)
        } else {
            None
        };
        evaluated.unwrap_or_else(|| {
            if self.diags.len() == prev {
                let msg = format!(
                    "cannot evaluate constant default for field `{fname}` of type `{}`",
                    ty.canonical_name()
                );
                self.err("E0102", span_of(fd), msg, "invalid constant initializer");
            }
            self.default_const_val_for_type(ty)
        })
    }

    /// Validates `Option<inner>` enum 255-sentinel (`E0105`) and POD size budget (`E0104`).
    pub(super) fn check_option_inner(&mut self, inner: &MirType, span: Range<usize>) -> bool {
        let too_many_or_255 = match inner {
            MirType::Enum { name, variants } => (variants.len() > 255
                || variants.iter().any(|(_, d)| *d == 255))
            .then_some(name.as_str()),
            MirType::TaggedEnum { name, variants, .. } => (variants.len() > 255
                || variants.iter().any(|v| v.discriminant == 255))
            .then_some(name.as_str()),
            _ => None,
        };
        if let Some(name) = too_many_or_255 {
            let msg = format!("`Option<{name}>` reserves discriminant 255 for `None`");
            let help = "keep variants <= 255 and avoid explicit discriminant `255`";
            self.err_help(
                "E0105",
                span,
                msg,
                "enum has >255 variants or discriminant 255",
                help,
            );
            return false;
        }
        self.check_option_budget(inner, span)
    }

    /// Validates that `Option<inner>` fits within [`MAX_POD_BYTES`], emitting `E0104` on violation.
    pub(super) fn check_option_budget(&mut self, inner: &MirType, span: Range<usize>) -> bool {
        if option_fits_pod_budget(inner) {
            return true;
        }
        let msg = format!(
            "`Option<{}>` exceeds maximum POD size of {MAX_POD_BYTES} bytes",
            inner.canonical_name()
        );
        self.err("E0104", span, msg, "POD size exceeds compile-time limit");
        false
    }

    /// Resolves a `Type` CST node into its [`MirType`], enforcing POD rules when `stored` is `true`.
    pub(crate) fn resolve_type_node(&mut self, node: &SyntaxNode, stored: bool) -> MirType {
        self.resolve_type_node_sema(node, stored).into_mir()
    }

    /// Resolves a `Type` CST node into [`SemaTy`], keeping `()` distinct from `SemaTy::Error`.
    pub(super) fn resolve_type_node_sema(&mut self, node: &SyntaxNode, stored: bool) -> SemaTy {
        if let Some(arr) = first_child(node, SyntaxKind::ArrayType) {
            return SemaTy::Known(self.resolve_array_type(&arr, stored));
        }
        if let Some(opt) = first_child(node, SyntaxKind::OptionType) {
            return SemaTy::Known(self.resolve_option_type(&opt, stored));
        }
        if let Some(istr) = first_child(node, SyntaxKind::InlineStrType) {
            return SemaTy::Known(self.resolve_inline_str_type(&istr));
        }
        if let Some(tup) = first_child(node, SyntaxKind::TupleType) {
            let type_children = children_of(&tup, SyntaxKind::Type);
            let has_comma = has_token(&tup, SyntaxKind::Comma);
            if type_children.len() == 1 && !has_comma {
                return self.resolve_type_node_sema(&type_children[0], stored);
            }
            let elems: Vec<MirType> = type_children
                .iter()
                .map(|t| self.resolve_type_node(t, stored))
                .collect();
            if stored {
                self.err_help(
                    "E0103",
                    span_of(&tup),
                    "tuple types cannot be stored in POD schemas",
                    "non-POD wire type",
                    "use a named `struct` instead",
                );
            }
            return SemaTy::Known(MirType::Tuple(elems));
        }
        if has_token(node, SyntaxKind::LParen) {
            return SemaTy::Known(MirType::Unit);
        }
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return SemaTy::Error;
        };
        let name = path_text(&p);
        match lookup_primitive_type(&name, stored) {
            PrimitiveLookup::Known(ty) => SemaTy::Known(ty),
            PrimitiveLookup::ForbiddenNonPod => {
                let msg = format!("non-POD type `{name}` is forbidden in Kratu POD schemas");
                let help = "use `InlineStr<N>`, `[T; N]`, `u32`/`u64`, or `u8` instead";
                self.err_help("E0103", span_of(&p), msg, "non-POD wire type", help);
                SemaTy::Known(MirType::U32)
            }
            PrimitiveLookup::Unknown => {
                if self.opaque_resources.contains(&name) {
                    self.err_help(
                        "E0103",
                        span_of(&p),
                        format!("opaque resource `{name}` cannot be used by value or stored in POD schemas"),
                        "opaque resource banned by value",
                        &format!("borrow it via `&{name}` or `&mut {name}` in `sys`/`on`/`fsm` headers and `extern fn` parameters"),
                    );
                    SemaTy::Error
                } else if let Some(ty) = self
                    .structs
                    .get(&name)
                    .or_else(|| self.enums.get(&name))
                    .cloned()
                    .or_else(|| {
                        (!stored)
                            .then(|| self.components.get(&name).filter(|c| c.size > 0))
                            .flatten()
                            .map(|c| c.to_struct_type())
                    })
                {
                    self.used_items.insert(name);
                    SemaTy::Known(ty)
                } else {
                    self.err_unknown(span_of(&p), "type", &name);
                    SemaTy::Error
                }
            }
        }
    }

    /// Resolves `[T; N]` or `[T; CONST_NAME]` and enforces `MAX_ARRAY_LEN` / `MAX_POD_BYTES` (`E0104`).
    fn resolve_array_type(&mut self, arr: &SyntaxNode, stored: bool) -> MirType {
        let elem = first_child(arr, SyntaxKind::Type)
            .map_or(MirType::Unit, |t| self.resolve_type_node(&t, stored));
        let mut overflow = false;
        let raw_len = if let Some(tok) = tokens_non_trivia(arr)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::IntLit)
        {
            match parse_int_u64(tok.text()) {
                Some((_, Some("_f32" | "_f64"))) => {
                    self.err(
                        "E0102",
                        span_of(arr),
                        "array length must be an integer constant",
                        "expected integer constant",
                    );
                    0
                }
                Some((v, _)) => v,
                None => {
                    overflow = true;
                    0
                }
            }
        } else if let Some(p) = first_child(arr, SyntaxKind::Path) {
            self.resolve_array_len_const(&p)
        } else {
            0
        };

        let budget = if overflow {
            Err(ArrayBudgetErr::TooManyElements)
        } else {
            check_array_pod_budget(&elem, raw_len)
        };
        let len = match budget {
            Ok(n) => n,
            Err(ArrayBudgetErr::TooManyElements) => {
                let msg = format!("array length exceeds maximum of {MAX_ARRAY_LEN} elements");
                self.err(
                    "E0104",
                    span_of(arr),
                    msg,
                    "array exceeds compile-time element limit",
                );
                0
            }
            Err(ArrayBudgetErr::TooManyBytes) => {
                let msg = format!("array byte size exceeds maximum of {MAX_POD_BYTES} bytes");
                self.err(
                    "E0104",
                    span_of(arr),
                    msg,
                    "array exceeds compile-time POD size limit",
                );
                0
            }
        };
        MirType::Array(Box::new(elem), len)
    }

    /// Looks up a named `const` integer used as an array type length `[T; N]`.
    fn resolve_array_len_const(&mut self, p: &SyntaxNode) -> u64 {
        let cname = path_text(p);
        let Some((_, cval, _)) = self.consts.get(&cname).cloned() else {
            let msg = format!("unknown constant `{cname}` for array length");
            self.err("E0101", span_of(p), msg, "undeclared constant");
            return 0;
        };
        self.used_items.insert(cname);
        match cval {
            MirConst::U32(n) => u64::from(n),
            MirConst::I32(n) if n >= 0 => n as u64,
            MirConst::U64(n) => n,
            MirConst::I64(n) if n >= 0 => n as u64,
            _ => {
                self.err(
                    "E0102",
                    span_of(p),
                    "array length must be an integer constant",
                    "expected integer constant",
                );
                0
            }
        }
    }

    /// Resolves `Option<T>`, rejecting enums with `>255` variants or discriminant `255` (`E0105`)
    /// and oversized inner payloads (`E0104`).
    fn resolve_option_type(&mut self, opt: &SyntaxNode, stored: bool) -> MirType {
        let inner = first_child(opt, SyntaxKind::Type)
            .map_or(MirType::Unit, |t| self.resolve_type_node(&t, stored));
        if !self.check_option_inner(&inner, span_of(opt)) {
            return MirType::Option(Box::new(MirType::Unit));
        }
        MirType::Option(Box::new(inner))
    }

    /// Resolves `InlineStr<N>`, requiring a positive multiple-of-4 capacity `<= MAX_POD_BYTES - 4` (`E0104`).
    fn resolve_inline_str_type(&mut self, istr: &SyntaxNode) -> MirType {
        let int_tok = tokens_non_trivia(istr)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::IntLit);
        let parsed = int_tok.as_ref().and_then(|t| parse_int_u64(t.text()));
        let bad_suffix = parsed
            .as_ref()
            .is_some_and(|(_, suf)| matches!(*suf, Some("_f32" | "_f64")));
        let raw_cap = parsed.map_or(0, |(v, _)| v);
        let overflow = int_tok.is_some() && parsed.is_none();
        // `InlineStr<N>` layout is `{ len: u32, data: [u8; N] }` (align 4).
        let cap = if overflow
            || bad_suffix
            || raw_cap == 0
            || !raw_cap.is_multiple_of(4)
            || raw_cap > u64::from(MAX_POD_BYTES - 4)
        {
            let msg = format!(
                "`InlineStr<{raw_cap}>` capacity must be a positive multiple of 4 (<= {} bytes)",
                MAX_POD_BYTES - 4
            );
            let help = "use a multiple of 4 such as `InlineStr<32>` or `InlineStr<64>`";
            self.err_help(
                "E0104",
                span_of(istr),
                msg,
                "invalid `InlineStr` capacity",
                help,
            );
            0
        } else {
            raw_cap as u32
        };
        MirType::InlineStr(cap)
    }

    /// Evaluates a top-level `const NAME: Type = Expr;` declaration.
    pub(super) fn collect_const(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let Some(ty_n) = first_child(node, SyntaxKind::Type) else {
            return;
        };
        let ty = self.resolve_type_node(&ty_n, true);
        let prev = self.diags.len();

        let (evaluated, err_span, err_msg, err_label) =
            if let Some(expr_n) = node.children().find(|c| is_expr_kind(c.kind())) {
                let res = self.eval_const_val(&expr_n, &ty);
                if let Some(ref cval) = res {
                    self.expr_types.insert(key_of(&expr_n), ty.clone());
                    if let ConstVal::Scalar(ref mc) = *cval {
                        self.expr_consts.insert(key_of(&expr_n), mc.clone());
                    }
                }
                let msg = format!(
                    "cannot evaluate constant `{name}` of type `{}`",
                    ty.canonical_name()
                );
                (
                    res,
                    span_of(&expr_n),
                    msg,
                    "expected compile-time constant matching declared type",
                )
            } else if let Some(tok) = after_eq_lit_token(node) {
                let msg = format!(
                    "constant `{name}` initializer does not match type `{}`",
                    ty.canonical_name()
                );
                (
                    self.eval_const_token(&tok, &ty).map(ConstVal::Scalar),
                    token_span(&tok),
                    msg,
                    "constant type mismatch",
                )
            } else {
                return;
            };

        let val = evaluated.unwrap_or_else(|| {
            if self.diags.len() == prev {
                self.err("E0102", err_span, err_msg, err_label);
            }
            self.default_const_val_for_type(&ty)
        });
        if let ConstVal::Scalar(ref mc) = val {
            self.consts
                .insert(name.clone(), (ty.clone(), mc.clone(), sp.clone()));
        }
        self.const_vals.insert(name, (ty, val, sp));
    }

    /// Resolves an `extern fn` parameter's `(MirType, ExternParamMode)`, allowing `&OpaqueResource` / `&mut OpaqueResource`.
    pub(super) fn resolve_extern_fn_param_type(
        &mut self,
        param: &SyntaxNode,
    ) -> (MirType, ExternParamMode) {
        let is_ref = has_token(param, SyntaxKind::Amp);
        let is_mut = has_token(param, SyntaxKind::KwMut);
        let mode = match (is_ref, is_mut) {
            (true, true) => ExternParamMode::RefMut,
            (true, false) => ExternParamMode::Ref,
            (false, _) => ExternParamMode::Value,
        };
        let Some(ty_n) = first_child(param, SyntaxKind::Type) else {
            return (MirType::Unit, mode);
        };
        if is_ref
            && first_child(&ty_n, SyntaxKind::ArrayType).is_none()
            && first_child(&ty_n, SyntaxKind::OptionType).is_none()
            && first_child(&ty_n, SyntaxKind::InlineStrType).is_none()
            && first_child(&ty_n, SyntaxKind::TupleType).is_none()
            && let Some(p) = first_child(&ty_n, SyntaxKind::Path)
        {
            let name = path_text(&p);
            if self.opaque_resources.contains(&name) {
                self.used_items.insert(name.clone());
                return (MirType::OpaqueResource(name), mode);
            }
            if let Some(rinfo) = self.resources.get(&name).cloned() {
                self.used_items.insert(name);
                return (rinfo.to_struct_type(), mode);
            }
        }
        (self.resolve_type_node(&ty_n, false), mode)
    }

    /// Solves exact `#[repr(C, u8)]` tagged-union layout (`MirType::TaggedEnum`) for an `enum` or `fsm`.
    ///
    /// Returns `(total_size, max_align, solved_variants, variant_default_bytes)`.
    #[allow(clippy::type_complexity)]
    pub(super) fn solve_tagged_enum_variants(
        &mut self,
        owner_span: Range<usize>,
        variant_specs: &[(String, u8, SyntaxNode)],
    ) -> (u32, u32, Vec<MirEnumVariant>, Vec<(u8, Vec<u8>)>) {
        let mut solved_raw = Vec::with_capacity(variant_specs.len());
        let mut max_align = 1u32;
        let mut has_any_payload = false;

        for (vname, disc, vnode) in variant_specs {
            let (v_size, v_align, v_fields, v_defaults) =
                if first_child(vnode, SyntaxKind::FieldBlock).is_some() {
                    let (sz, al, fs, defs) = self.solve_field_block(vnode, false);
                    if !fs.is_empty() || sz > 0 {
                        has_any_payload = true;
                    }
                    max_align = max_align.max(al);
                    (sz, al, fs, defs)
                } else {
                    (0, 1, Vec::new(), Vec::new())
                };
            solved_raw.push((vname.clone(), *disc, v_size, v_align, v_fields, v_defaults));
        }

        let payload_offset = if has_any_payload {
            align_up(1, max_align)
        } else {
            0
        };
        let mut max_end = 1u32;
        let mut mir_variants = Vec::with_capacity(solved_raw.len());
        let mut var_defaults = Vec::with_capacity(solved_raw.len());

        for (vname, disc, v_size, _v_align, mut v_fields, v_defaults) in solved_raw {
            if v_fields.is_empty() && v_size == 0 {
                mir_variants.push(MirEnumVariant {
                    name: vname,
                    discriminant: disc,
                    payload_offset: 0,
                    fields: Vec::new(),
                });
                var_defaults.push((disc, Vec::new()));
            } else {
                for f in &mut v_fields {
                    f.offset = f.offset.saturating_add(payload_offset);
                }
                let vend = payload_offset.saturating_add(v_size);
                max_end = max_end.max(vend);
                mir_variants.push(MirEnumVariant {
                    name: vname,
                    discriminant: disc,
                    payload_offset,
                    fields: v_fields,
                });
                var_defaults.push((disc, v_defaults));
            }
        }

        let total_size = align_up(max_end, max_align);
        if total_size > MAX_POD_BYTES {
            self.err(
                "E0104",
                owner_span,
                format!(
                    "tagged enum size ({total_size} bytes) exceeds maximum of {MAX_POD_BYTES} bytes"
                ),
                "POD size exceeds compile-time limit",
            );
            return (1, 1, mir_variants, Vec::new());
        }
        (total_size, max_align, mir_variants, var_defaults)
    }
}
