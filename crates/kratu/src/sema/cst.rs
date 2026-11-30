//! Lightweight CST query helpers, span keys, and literal decoders shared by `sema` and `mir::lower`.
//!
//! # Intent
//! Bridge the gap between `rowan`'s raw lossless CST (which mixes whitespace, comments, tokens,
//! and composite nodes) and semantic analysis / MIR lowering without allocating a separate AST.
//!
//! # How It Delivers
//! - **Side-table keys (`SpanKey`, `key_of`, `token_key`):** Because `rowan` green trees are
//!   immutable, `sema` records resolved types, call targets, and constant values in hash maps
//!   keyed by `(SyntaxKind as u16, start_byte, end_byte)` (or `(start, end)` for leaf tokens).
//! - **Uniform expression view (`ExprRef`):** Treats both composite expression nodes (`BinaryExpr`,
//!   `CallExpr`) and bare leaf literal tokens (`IntLit`, `FloatLit`, `StringLit`, `KwTrue`/`KwFalse`)
//!   uniformly so type checking and lowering never duplicate literal-handling paths.
//! - **Strict literal decoders (`parse_int_u64`, `parse_float_f64`, `unescape_str`):** Decode
//!   radix prefixes (`0x`, `0b`, `0o`), underscore separators, explicit `_u32`/`_f64` suffixes,
//!   and string escapes cleanly with zero panics.
//!
//! # Constraints & Order of Operations
//! - Disambiguating `SpanKey` with `node.kind() as u16` is essential when a wrapper node (`LetStmt`
//!   or `Block`) shares the exact byte range of its single inner `Path` child.
//! - `expr_children_after_lparen` and `paths_before_lparen` prevent generic type arguments in
//!   `remove<A, B>(entity)` and `add_relation<Rel>(src, dst)` from being confused with value args.
//!
//! # Outcomes
//! Both `sema` and `mir::lower` navigate CST nodes through small, panic-free helpers without
//! duplicating `children_with_tokens()` boilerplate.
//!
//! # Example
//! ```rust,ignore
//! // `0xDEAD_BEEF_u32` splits cleanly into magnitude + suffix:
//! assert_eq!(parse_int_u64("0xDEAD_BEEF_u32"), Some((0xDEAD_BEEF, Some("_u32"))));
//! ```

use std::collections::HashSet;
use std::ops::Range;

use crate::mir::types::MirField;
use crate::syntax::{SyntaxKind, SyntaxNode, SyntaxToken, path_text, span_of};

/// Compact identity key for a CST node: `(SyntaxKind as u16, start_byte, end_byte)`.
///
/// Using the syntax kind alongside the byte range disambiguates wrapper nodes that share the
/// exact same source span (for example, a single-identifier `Path` inside a `LetStmt` or `Block`).
pub(crate) type SpanKey = (u16, u32, u32);

/// Returns the side-table [`SpanKey`] for `node`.
pub(crate) fn key_of(node: &SyntaxNode) -> SpanKey {
    let r = node.text_range();
    (node.kind() as u16, u32::from(r.start()), u32::from(r.end()))
}

/// Returns the `(start_byte, end_byte)` side-table key for a CST leaf token.
pub(crate) fn token_key(tok: &SyntaxToken) -> (u32, u32) {
    let r = tok.text_range();
    (u32::from(r.start()), u32::from(r.end()))
}

/// Converts a CST token's `rowan::TextRange` into a UTF-8 byte `Range<usize>` for diagnostics.
pub(super) fn token_span(tok: &SyntaxToken) -> Range<usize> {
    let r = tok.text_range();
    usize::from(r.start())..usize::from(r.end())
}

/// A direct expression child inside a CST node: either a composite expression node or a bare literal token.
///
/// Kratu's parser keeps scalar literals (`42`, `1.5`, `"hi"`, `true`, `false`) directly as tokens
/// rather than wrapping every literal in a single-child node. `ExprRef` lets type-checking,
/// constant evaluation, and MIR lowering treat both uniformly.
#[derive(Clone, Debug)]
pub(crate) enum ExprRef {
    /// Composite expression node (e.g. `BinaryExpr`, `CallExpr`, `Path`, `IfExpr`).
    Node(SyntaxNode),
    /// Bare literal token (`IntLit`, `FloatLit`, `StringLit`, `KwTrue`, `KwFalse`).
    Tok(SyntaxToken),
}

impl ExprRef {
    /// Returns the UTF-8 source byte span of this expression or literal token.
    pub(crate) fn span(&self) -> Range<usize> {
        match self {
            Self::Node(n) => span_of(n),
            Self::Tok(t) => token_span(t),
        }
    }
}

/// Returns `true` for bare literal tokens that act as leaf expressions in the CST.
pub(super) fn is_lit_token(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::IntLit
            | SyntaxKind::FloatLit
            | SyntaxKind::StringLit
            | SyntaxKind::KwTrue
            | SyntaxKind::KwFalse
    )
}

/// Returns `true` for composite CST node kinds that represent Kratu expressions.
pub(crate) fn is_expr_kind(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::Path
            | SyntaxKind::ParenExpr
            | SyntaxKind::TupleExpr
            | SyntaxKind::ArrayExpr
            | SyntaxKind::UnaryExpr
            | SyntaxKind::BinaryExpr
            | SyntaxKind::CastExpr
            | SyntaxKind::CallExpr
            | SyntaxKind::FieldExpr
            | SyntaxKind::IndexExpr
            | SyntaxKind::StructLitExpr
            | SyntaxKind::RefExpr
            | SyntaxKind::InStateExpr
            | SyntaxKind::SomeExpr
            | SyntaxKind::IfExpr
            | SyntaxKind::MatchExpr
            | SyntaxKind::Block
            | SyntaxKind::ChainExpr
    )
}

/// Iterates direct expression children (composite nodes and bare literal tokens) without allocating.
pub(crate) fn expr_children_iter(node: &SyntaxNode) -> impl Iterator<Item = ExprRef> + '_ {
    node.children_with_tokens().filter_map(|e| match e {
        rowan::NodeOrToken::Node(n) if is_expr_kind(n.kind()) => Some(ExprRef::Node(n)),
        rowan::NodeOrToken::Token(t) if is_lit_token(t.kind()) => Some(ExprRef::Tok(t)),
        _ => None,
    })
}

/// Returns the first two direct expression children of `node` without heap allocation.
pub(crate) fn two_expr_children(node: &SyntaxNode) -> (Option<ExprRef>, Option<ExprRef>) {
    let mut it = expr_children_iter(node);
    (it.next(), it.next())
}

/// Returns the `idx`-th direct expression child of `node` without heap allocation.
pub(crate) fn nth_expr_child(node: &SyntaxNode, idx: usize) -> Option<ExprRef> {
    expr_children_iter(node).nth(idx)
}

/// Iterates direct non-trivia tokens of `node` without heap allocation.
pub(crate) fn non_trivia_tokens(node: &SyntaxNode) -> impl Iterator<Item = SyntaxToken> + '_ {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| !t.kind().is_trivia())
}

/// Collects all direct expression children (composite nodes and bare literal tokens) of `node`.
pub(crate) fn expr_children(node: &SyntaxNode) -> Vec<ExprRef> {
    expr_children_iter(node).collect()
}

/// Collects direct expression children of `node` that appear after its first `(` token.
///
/// Used by statements like `remove<A, B>(entity)` and `add_relation<Rel>(src, dst)` where
/// type paths before `(` must not be confused with value expressions inside `(...)`.
pub(crate) fn expr_children_after_lparen(node: &SyntaxNode) -> Vec<ExprRef> {
    let mut after_lp = false;
    node.children_with_tokens()
        .filter_map(|e| match e {
            rowan::NodeOrToken::Token(ref t) if t.kind() == SyntaxKind::LParen => {
                after_lp = true;
                None
            }
            rowan::NodeOrToken::Node(n) if after_lp && is_expr_kind(n.kind()) => {
                Some(ExprRef::Node(n))
            }
            rowan::NodeOrToken::Token(t) if after_lp && is_lit_token(t.kind()) => {
                Some(ExprRef::Tok(t))
            }
            _ => None,
        })
        .collect()
}

/// Collects direct `Path` children of `node` that appear before its first `(` token.
pub(crate) fn paths_before_lparen(node: &SyntaxNode) -> Vec<SyntaxNode> {
    node.children_with_tokens()
        .take_while(
            |e| !matches!(e, rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::LParen),
        )
        .filter_map(|e| match e {
            rowan::NodeOrToken::Node(n) if n.kind() == SyntaxKind::Path => Some(n),
            _ => None,
        })
        .collect()
}

/// Returns the first direct `Ident` token of `node`, if any.
pub(super) fn first_ident(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .find(|t| t.kind() == SyntaxKind::Ident)
}

/// Returns `(name, byte_span)` for the first direct `Ident` token of `node`.
pub(super) fn first_ident_name_span(node: &SyntaxNode) -> Option<(String, Range<usize>)> {
    first_ident(node).map(|t| (t.text().to_owned(), token_span(&t)))
}

/// Returns the `prefab` declaration name token (skipping the leading contextual `prefab` keyword).
pub(crate) fn prefab_name_token(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .nth(1)
}

/// Returns `(name, byte_span)` for a `PrefabDecl` node.
pub(super) fn prefab_name_span(node: &SyntaxNode) -> Option<(String, Range<usize>)> {
    prefab_name_token(node).map(|t| (t.text().to_owned(), token_span(&t)))
}

/// Returns the last direct `Ident` token of `node` (e.g. the field/method name in `base.field`).
pub(super) fn last_ident(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .last()
}

/// Returns the last direct member identifier or hard-keyword token of a `FieldExpr` node.
pub(super) fn last_member_ident(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| t.kind() == SyntaxKind::Ident || t.kind().is_hard_keyword())
        .last()
}

/// Returns the first bare literal token occurring after `=` inside a `FieldDecl` or `ConstDecl`.
pub(super) fn after_eq_lit_token(node: &SyntaxNode) -> Option<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| !t.kind().is_trivia())
        .skip_while(|t| t.kind() != SyntaxKind::Eq)
        .skip(1)
        .find(|t| is_lit_token(t.kind()))
}

/// Returns `true` if `node` carries an attribute `@<name>` (e.g. `@no_pad`, `@sparse`, `@par`).
pub(crate) fn has_attr(node: &SyntaxNode, name: &str) -> bool {
    node.children()
        .filter(|c| c.kind() == SyntaxKind::Attr)
        .any(|a| first_ident(&a).is_some_and(|t| t.text() == name))
}

/// Returns the attribute identifier name (without `@`) of an `Attr` CST node.
pub(crate) fn attr_name(attr: &SyntaxNode) -> String {
    first_ident(attr).map_or_else(String::new, |t| t.text().to_owned())
}

/// Finds a non-padding user field by name inside a solved `MirField` slice.
pub(super) fn find_field<'a>(fields: &'a [MirField], name: &str) -> Option<&'a MirField> {
    fields.iter().find(|f| !f.is_padding && f.name == name)
}

/// Returns `true` if a `Type` CST node mentions any type name in `names`.
///
/// Used in Pass 2 to defer struct-typed `const` declarations until after `struct` layouts are solved,
/// while resolving primitive `const`s first so `[T; N]` array fields can reference them.
pub(super) fn type_mentions_any(ty_node: &SyntaxNode, names: &HashSet<String>) -> bool {
    !names.is_empty()
        && ty_node
            .descendants()
            .filter(|n| n.kind() == SyntaxKind::Path)
            .any(|p| names.contains(&path_text(&p)))
}

/// Extracts the operator token kind from a `BinaryExpr` CST node.
pub(crate) fn binary_op_kind(node: &SyntaxNode) -> Option<SyntaxKind> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .map(|t| t.kind())
        .find(|k| {
            matches!(
                k,
                SyntaxKind::Plus
                    | SyntaxKind::Minus
                    | SyntaxKind::Star
                    | SyntaxKind::Slash
                    | SyntaxKind::Percent
                    | SyntaxKind::EqEq
                    | SyntaxKind::Ne
                    | SyntaxKind::Lt
                    | SyntaxKind::Le
                    | SyntaxKind::Gt
                    | SyntaxKind::Ge
                    | SyntaxKind::AndAnd
                    | SyntaxKind::OrOr
                    | SyntaxKind::Amp
                    | SyntaxKind::Pipe
                    | SyntaxKind::Caret
                    | SyntaxKind::Shl
                    | SyntaxKind::Shr
            )
        })
}

/// Parses a Kratu integer literal (`42`, `0xDEAD_BEEF_u32`, `0xffu32`, `0b1010`, `0o755`, `10_f32`)
/// into `(magnitude, optional_normalized_type_suffix)`.
///
/// Returns `None` if the literal overflows `u64` or contains invalid digits for its radix.
pub(crate) fn parse_int_u64(raw: &str) -> Option<(u64, Option<&'static str>)> {
    let (body, suf) = split_int_suffix(raw);
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    let val = if let Some(h) = clean.strip_prefix("0x") {
        u64::from_str_radix(h, 16).ok()?
    } else if let Some(b) = clean.strip_prefix("0b") {
        u64::from_str_radix(b, 2).ok()?
    } else if let Some(o) = clean.strip_prefix("0o") {
        u64::from_str_radix(o, 8).ok()?
    } else {
        clean.parse::<u64>().ok()?
    };
    Some((val, suf))
}

/// Parses a Kratu floating-point literal (`1.5`, `3.14_f64`, `0.5f32`, `1_000.0_f32`) into `(value, suffix)`.
pub(crate) fn parse_float_f64(raw: &str) -> Option<(f64, Option<&'static str>)> {
    let (body, suf) = split_float_suffix(raw);
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    Some((clean.parse::<f64>().ok()?, suf))
}

/// Splits an optional trailing Kratu type suffix (`_u32` / `u32`, ...) off an integer literal.
fn split_int_suffix(raw: &str) -> (&str, Option<&'static str>) {
    const UNDERSCORE: &[(&str, &str)] = &[
        ("_u8", "_u8"),
        ("_u16", "_u16"),
        ("_u32", "_u32"),
        ("_u64", "_u64"),
        ("_i8", "_i8"),
        ("_i16", "_i16"),
        ("_i32", "_i32"),
        ("_i64", "_i64"),
        ("_f32", "_f32"),
        ("_f64", "_f64"),
    ];
    for &(pat, norm) in UNDERSCORE {
        if let Some(body) = raw.strip_suffix(pat) {
            return (body, Some(norm));
        }
    }
    const BARE_INT: &[(&str, &str)] = &[
        ("u8", "_u8"),
        ("u16", "_u16"),
        ("u32", "_u32"),
        ("u64", "_u64"),
        ("i8", "_i8"),
        ("i16", "_i16"),
        ("i32", "_i32"),
        ("i64", "_i64"),
    ];
    for &(pat, norm) in BARE_INT {
        if let Some(body) = raw.strip_suffix(pat) {
            return (body, Some(norm));
        }
    }
    if !raw.starts_with("0x") {
        for &(pat, norm) in &[("f32", "_f32"), ("f64", "_f64")] {
            if let Some(body) = raw.strip_suffix(pat) {
                return (body, Some(norm));
            }
        }
    }
    (raw, None)
}

/// Splits an optional trailing Kratu float suffix (`_f32`/`f32`, `_f64`/`f64`) off a float literal.
fn split_float_suffix(raw: &str) -> (&str, Option<&'static str>) {
    for &(pat, norm) in &[
        ("_f32", "_f32"),
        ("_f64", "_f64"),
        ("f32", "_f32"),
        ("f64", "_f64"),
    ] {
        if let Some(body) = raw.strip_suffix(pat) {
            return (body, Some(norm));
        }
    }
    (raw, None)
}

/// Removes surrounding quotes and decodes standard escape sequences (`\n`, `\r`, `\t`, `\0`, `\\`, `\"`, `\'`).
pub(crate) fn unescape_str(raw: &str) -> String {
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('0') => out.push('\0'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some(o) => out.push(o),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Returns `true` if `ex` is composed solely of unsuffixed numeric literals, parentheses,
/// unary operators, and binary operators.
///
/// This enables ergonomic numeric inference such as `1 + count_u32` or `0.5 * time_f64`:
/// when the left-hand side has no explicit suffix and defaults to `i32`/`f32`, the checker
/// re-checks it with the concrete integer/`f64` type of the right-hand side.
pub(crate) fn is_unsuffixed_num_expr(ex: &ExprRef) -> bool {
    match ex {
        ExprRef::Tok(t) => match t.kind() {
            SyntaxKind::IntLit => parse_int_u64(t.text()).is_some_and(|(_, s)| s.is_none()),
            SyntaxKind::FloatLit => parse_float_f64(t.text()).is_some_and(|(_, s)| s.is_none()),
            _ => false,
        },
        ExprRef::Node(n) => match n.kind() {
            SyntaxKind::ParenExpr | SyntaxKind::UnaryExpr => {
                expr_children(n).first().is_some_and(is_unsuffixed_num_expr)
            }
            SyntaxKind::BinaryExpr => {
                let ch = expr_children(n);
                ch.len() >= 2 && is_unsuffixed_num_expr(&ch[0]) && is_unsuffixed_num_expr(&ch[1])
            }
            _ => false,
        },
    }
}
