//! Recursive-descent + 13-tier Pratt EBNF parser producing a lossless `rowan` CST.
//!
//! # Intent
//! Build a complete, lossless Concrete Syntax Tree (`SyntaxKind::SourceFile`) in one linear
//! pass over [`Token`]s—preserving all whitespace, comments, `@meta(...)`, and error tokens
//! while enforcing Kratu's operator precedence and loop restrictions (`E0205`, `E0303`).
//!
//! # How It Delivers
//! - **Recursive descent** handles top-level declarations (`module`, `use`, `extern`, `const`,
//!   `struct`, `enum`, `component`, `tag`, `relation`, `resource`, `event`, `message`, `state`,
//!   `substate`, `fsm`, `schedule`, `sys`, `on`, `fn`), statements, and fluent `query(...)` /
//!   `messages<M>()` chains.
//! - **13-tier Pratt expression loop** (`parse_expr_bp`) handles expressions using `(left_bp, right_bp)`
//!   binding powers and `rowan::Checkpoint` retroactive wrapping (`in_node_at`) so left-recursive
//!   postfix chains (`a.b(c)[i]`) and binary trees nest cleanly without backtracking.
//! - **Transparent trivia flushing:** Lookahead (`peek_tok`, `at`, `nth_is`, `at_ident`) skips
//!   whitespace/comments without consuming them, while `bump` and `checkpoint` flush pending
//!   leading trivia into the active CST node so every byte lands in the tree.
//!
//! # 13-Tier Pratt Operator Precedence Table (`KRATU_SPEC.md §3.1`)
//! Odd-left / even-right pairs (`l_bp < r_bp`) encode left-associativity; range ops (`..`, `..=`)
//! and borrow prefixes (`&`, `&mut`) live only in dedicated syntactic productions (`for`,
//! `spawn_batch`, `SysParam`, `QueryTerm`), never in the expression table:
//!
//! ```text
//! ┌──────┬───────────────────────────────────────────┬────────────┬──────────┬────────────────────────────────────────┐
//! │ Tier │ Operators                                 │ Assoc.     │ BP (L,R) │ Notes                                  │
//! ├──────┼───────────────────────────────────────────┼────────────┼──────────┼────────────────────────────────────────┤
//! │  1   │ = += -= *= /= %= &= |= ^= <<= >>=         │ Right      │ stmt     │ Statement-only (no value)              │
//! │  2   │ ||                                        │ Left       │  (3,  4) │ Short-circuit logical OR               │
//! │  3   │ &&                                        │ Left       │  (5,  6) │ Short-circuit logical AND              │
//! │  4   │ == != < <= > >=                           │ Left       │  (7,  8) │ Comparisons                            │
//! │  5   │ |                                         │ Left       │  (9, 10) │ Bitwise OR                             │
//! │  6   │ ^                                         │ Left       │ (11, 12) │ Bitwise XOR                            │
//! │  7   │ &                                         │ Left       │ (13, 14) │ Bitwise AND (never unary `&`)          │
//! │  8   │ << >>                                     │ Left       │ (15, 16) │ Masked bit shifts                      │
//! │  9   │ + -                                       │ Left       │ (17, 18) │ Add / sub (scalars & vecs)             │
//! │ 10   │ * / %                                     │ Left       │ (19, 20) │ Mul / guarded div & rem                │
//! │ 11   │ as Type                                   │ Left       │  21      │ Explicit scalar conversion             │
//! │ 12   │ - ! ~                                     │ Right(Pre) │  24 (R)  │ Prefix unary (`-x as f32` -> `(-x) as`)│
//! │ 13   │ .field .m() () [i] S { ... }              │ Left(Post) │  25      │ Highest (`-v.x` -> `-(v.x)`)           │
//! └──────┴───────────────────────────────────────────┴────────────┴──────────┴────────────────────────────────────────┘
//! ```
//!
//! # Constraints & Order of Operations
//! - **`allow_struct_lit` disambiguation:** `Expr` (`true`) allows `Path { ... }` struct
//!   literals while `ExprNoStruct` (`false`) inside `if`, `match`, `for`, `when`, and `while`
//!   headers disables them so `if flag { ... }` parses `flag` followed by a `Block`.
//! - **Panic-free forward-progress recovery:** Missing-token `expect*` emits `E0002` at
//!   `current_span()` *without* consuming the unexpected token so enclosing delimiters (`)`, `}`,
//!   `;`) still sync; `bump_error` wraps one bad token in `Error` and advances.
//! - **Early syntax diagnostics & pass-through recovery:** Emits `E0205` immediately on
//!   forbidden `while`/`loop` and `E0303` on duplicate `module` headers; parses `SchedMod*`
//!   after `once` so `sema` emits `E0208`, and recovers after bare `?T` in `query(...)` with
//!   an `E0002` fix-it suggesting `?&T`/`?&mut T`.
//!
//! # Outcomes
//! Returns `(GreenNode, Vec<Diagnostic>)` whose reconstructed text matches `source` verbatim.
//!
//! # Example
//! ```text
//! `-v.x`       ──▶  UnaryExpr('-', FieldExpr(Path("v"), "x"))     [Tier 13 > Tier 12]
//! `-x as f32`  ──▶  CastExpr(UnaryExpr('-', Path("x")), Type("f32")) [Tier 12 > Tier 11]
//! ```

use core::ops::Range;
use rowan::{Checkpoint, GreenNode, GreenNodeBuilder};

use super::SyntaxKind::{self, *};
use super::lexer::Token;
use crate::diagnostic::{Diagnostic, Severity};

/// Left binding power of Tier 11 `as Type` casts (looser than Tier 12 prefix `24`).
const CAST_L_BP: u8 = 21;
/// Right binding power of Tier 12 prefix `-` / `!` / `~` (looser than Tier 13 postfix `25`).
const PREFIX_R_BP: u8 = 24;

/// Parses a lossless [`Token`] slice into a [`GreenNode`] (`SourceFile`) and diagnostics.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn parse_tokens(source: &str, tokens: &[Token]) -> (GreenNode, Vec<Diagnostic>) {
    let mut p = Parser {
        source,
        tokens,
        pos: 0,
        pending_gt: None,
        builder: GreenNodeBuilder::new(),
        diags: Vec::new(),
    };
    p.parse_source_file();
    (p.builder.finish(), p.diags)
}

/// Stateful recursive-descent and Pratt parser building a lossless `rowan::GreenNode`.
struct Parser<'a> {
    /// Original UTF-8 source text (sliced to feed token strings into `builder`).
    source: &'a str,
    /// Full lossless token stream (including trivia and `Error` tokens).
    tokens: &'a [Token],
    /// Index of the next unconsumed token in `tokens`.
    pos: usize,
    /// Pending second `>` byte span when splitting a `>>` (`Shr`) token closing nested generics.
    pending_gt: Option<Range<usize>>,
    /// Lossless `rowan` tree builder accumulating nodes and tokens.
    builder: GreenNodeBuilder<'static>,
    /// Syntax diagnostics (`E0002`, `E0205`, `E0303`) accumulated during parsing.
    diags: Vec<Diagnostic>,
}

impl<'a> Parser<'a> {
    // =========================================================================
    // Token Stream, Trivia & CST Combinators
    // =========================================================================

    /// Flushes all contiguous leading trivia tokens into the currently open CST node.
    fn eat_trivia(&mut self) {
        if self.pending_gt.is_some() {
            return;
        }
        while let Some(tok) = self.tokens.get(self.pos) {
            if !tok.kind.is_trivia() {
                break;
            }
            self.builder.token(
                tok.kind.into(),
                self.source.get(tok.span.clone()).unwrap_or(""),
            );
            self.pos += 1;
        }
    }

    /// Looks ahead to the `n`-th non-trivia token (0-based) without consuming trivia.
    fn peek_tok(&self, mut n: usize) -> Option<&'a Token> {
        for tok in self.tokens.get(self.pos..)? {
            if !tok.kind.is_trivia() {
                if n == 0 {
                    return Some(tok);
                }
                n -= 1;
            }
        }
        None
    }

    /// Returns the [`SyntaxKind`] of the next non-trivia token, or `None` at EOF.
    fn current(&self) -> Option<SyntaxKind> {
        if self.pending_gt.is_some() {
            return Some(Gt);
        }
        self.peek_tok(0).map(|t| t.kind)
    }

    /// Returns `true` if the next non-trivia token has kind `kind`.
    fn at(&self, kind: SyntaxKind) -> bool {
        self.current() == Some(kind)
    }

    /// Returns `true` if the `n`-th non-trivia lookahead token has kind `kind`.
    fn nth_is(&self, n: usize, kind: SyntaxKind) -> bool {
        if self.pending_gt.is_some() {
            if n == 0 {
                return kind == Gt;
            }
            return self.peek_tok(n - 1).is_some_and(|t| t.kind == kind);
        }
        self.peek_tok(n).is_some_and(|t| t.kind == kind)
    }

    /// Returns the source slice of the `n`-th non-trivia lookahead token.
    fn text_at(&self, n: usize) -> &'a str {
        if let Some(sp) = &self.pending_gt {
            if n == 0 {
                return self.source.get(sp.clone()).unwrap_or(">");
            }
            return self
                .peek_tok(n - 1)
                .and_then(|t| self.source.get(t.span.clone()))
                .unwrap_or("");
        }
        self.peek_tok(n)
            .and_then(|t| self.source.get(t.span.clone()))
            .unwrap_or("")
    }

    /// Returns `true` if the next non-trivia token is an `Ident` matching contextual keyword `kw`.
    fn at_ident(&self, kw: &str) -> bool {
        self.at(Ident) && self.text_at(0) == kw
    }

    /// Returns `true` if the `n`-th non-trivia token is an `Ident` matching `kw`.
    fn nth_ident(&self, n: usize, kw: &str) -> bool {
        self.nth_is(n, Ident) && self.text_at(n) == kw
    }

    /// Returns the byte span of the next non-trivia token (or `len..len` at EOF).
    fn current_span(&self) -> Range<usize> {
        if let Some(sp) = &self.pending_gt {
            return sp.clone();
        }
        self.peek_tok(0)
            .map_or(self.source.len()..self.source.len(), |t| t.span.clone())
    }

    /// Flushes leading trivia and consumes one non-trivia token into the active CST node.
    fn bump(&mut self) {
        if let Some(sp) = self.pending_gt.take() {
            self.builder
                .token(Gt.into(), self.source.get(sp).unwrap_or(">"));
            return;
        }
        self.eat_trivia();
        if let Some(tok) = self.tokens.get(self.pos) {
            self.builder.token(
                tok.kind.into(),
                self.source.get(tok.span.clone()).unwrap_or(""),
            );
            self.pos += 1;
        }
    }

    /// Consumes `n` non-trivia tokens (each preceded by any intervening trivia).
    fn bump_n(&mut self, n: usize) {
        for _ in 0..n {
            self.bump();
        }
    }

    /// Consumes the next non-trivia token if it matches `kind`, returning whether it matched.
    fn eat(&mut self, kind: SyntaxKind) -> bool {
        self.at(kind).then(|| self.bump()).is_some()
    }

    /// Consumes the next non-trivia token if its kind is in `kinds`.
    fn eat_any(&mut self, kinds: &[SyntaxKind]) -> bool {
        self.current()
            .is_some_and(|k| kinds.contains(&k))
            .then(|| self.bump())
            .is_some()
    }

    /// Consumes a contextual keyword identifier `kw` if present.
    fn eat_ctx(&mut self, kw: &str) -> bool {
        self.at_ident(kw).then(|| self.bump()).is_some()
    }

    /// Expects `kind`; on mismatch records `E0002` at `current_span()` without consuming tokens.
    fn expect(&mut self, kind: SyntaxKind, what: &str) -> bool {
        if self.eat(kind) {
            true
        } else {
            self.err_e0002(format!("expected {what}"), format!("expected {what}"));
            false
        }
    }

    /// Expects a standard punctuation token using its canonical backtick label (`token_label`).
    fn expect_tok(&mut self, kind: SyntaxKind) -> bool {
        self.expect(kind, token_label(kind))
    }

    /// Expects an identifier token, emitting `E0002` with `what` on mismatch.
    fn expect_ident(&mut self, what: &str) -> bool {
        self.expect(Ident, what)
    }

    /// Expects a member name after `.` (identifier, contextual keyword, or hard keyword).
    fn expect_member_ident(&mut self, what: &str) -> bool {
        if self
            .current()
            .is_some_and(|k| k == Ident || k.is_hard_keyword())
        {
            self.bump();
            true
        } else {
            self.err_e0002(format!("expected {what}"), format!("expected {what}"));
            false
        }
    }

    /// Expects a closing `>` in a generic type, splitting `>>` (`Shr`) losslessly when nested.
    fn expect_closing_gt(&mut self, what: &str) -> bool {
        if self.eat(Gt) {
            return true;
        }
        if self.pending_gt.is_none() && self.at(Shr) {
            self.eat_trivia();
            if let Some(tok) = self.tokens.get(self.pos) {
                let mid = tok.span.start + 1;
                self.builder.token(
                    Gt.into(),
                    self.source.get(tok.span.start..mid).unwrap_or(">"),
                );
                self.pending_gt = Some(mid..tok.span.end);
                self.pos += 1;
                return true;
            }
        }
        self.err_e0002(format!("expected {what}"), format!("expected {what}"));
        false
    }

    /// Expects contextual keyword `kw`, emitting `E0002` on mismatch without advancing.
    fn expect_ctx(&mut self, kw: &str) -> bool {
        if self.eat_ctx(kw) {
            true
        } else {
            self.err_e0002(format!("expected `{kw}`"), format!("expected `{kw}`"));
            false
        }
    }

    /// Expects either `..=` or `..` in `for` / `spawn_batch` range headers.
    fn expect_range_op(&mut self, what: &str) {
        if !self.eat(DotDotEq) {
            self.expect(DotDot, what);
        }
    }

    /// Flushes leading trivia and captures a `rowan::Checkpoint` for retroactive node wrapping.
    fn checkpoint(&mut self) -> Checkpoint {
        self.eat_trivia();
        self.builder.checkpoint()
    }

    /// Opens a composite CST node of `kind`, runs `f`, and finishes the node.
    fn in_node(&mut self, kind: SyntaxKind, f: impl FnOnce(&mut Self)) {
        self.builder.start_node(kind.into());
        f(self);
        self.builder.finish_node();
    }

    /// Retroactively wraps tokens parsed since `cp` in a composite node of `kind`, then runs `f`.
    fn in_node_at(&mut self, cp: Checkpoint, kind: SyntaxKind, f: impl FnOnce(&mut Self)) {
        self.builder.start_node_at(cp, kind.into());
        f(self);
        self.builder.finish_node();
    }

    /// Wraps `f` in `LParen ... RParen`.
    fn parens(&mut self, f: impl FnOnce(&mut Self)) {
        self.expect_tok(LParen);
        f(self);
        self.expect_tok(RParen);
    }

    /// Parses `<Path>`.
    fn angle_path(&mut self) {
        self.expect_tok(Lt);
        self.parse_path();
        self.expect_tok(Gt);
    }

    /// Wraps a statement node and consumes its trailing `;`.
    fn stmt_semi(&mut self, kind: SyntaxKind, semi_what: &str, f: impl FnOnce(&mut Self)) {
        self.in_node(kind, |p| {
            f(p);
            p.expect(Semi, semi_what);
        });
    }

    /// Parses zero or more comma-separated elements until `close` or EOF (trailing comma allowed).
    fn comma_sep(&mut self, close: SyntaxKind, mut elem: impl FnMut(&mut Self)) {
        while self.current().is_some() && !self.at(close) {
            elem(self);
            if !self.eat(Comma) {
                break;
            }
        }
    }

    /// Parses one or more comma-separated elements up to `stop` (optional trailing comma).
    fn comma_sep1(&mut self, stop: SyntaxKind, mut elem: impl FnMut(&mut Self)) {
        loop {
            elem(self);
            if !self.eat(Comma) || self.at(stop) {
                break;
            }
        }
    }

    /// Parses additional `, elem` entries after an initial element until `close`.
    fn trailing_comma_sep(&mut self, close: SyntaxKind, mut elem: impl FnMut(&mut Self)) {
        while self.eat(Comma) && !self.at(close) {
            elem(self);
        }
    }

    /// Parses `open (elem (',' elem)* ','?)? close` using standard punctuation labels.
    fn delimited(&mut self, open: SyntaxKind, close: SyntaxKind, elem: impl FnMut(&mut Self)) {
        self.expect_tok(open);
        self.comma_sep(close, elem);
        self.expect_tok(close);
    }

    /// Parses `{ (elem (',' elem)* ','?)? }` with a contextual `{ctx}` error label.
    fn braced_list(&mut self, ctx: &str, elem: impl FnMut(&mut Self)) {
        self.expect(LBrace, &format!("`{{` in `{ctx}`"));
        self.comma_sep(RBrace, elem);
        self.expect(RBrace, &format!("`}}` closing `{ctx}`"));
    }

    /// Parses `{ item* }` with explicit open/close diagnostic labels.
    fn brace_items(&mut self, open_what: &str, close_what: &str, mut item: impl FnMut(&mut Self)) {
        self.expect(LBrace, open_what);
        while self.current().is_some() && !self.at(RBrace) {
            item(self);
        }
        self.expect(RBrace, close_what);
    }

    /// Records a diagnostic at `current_span()`.
    fn push_diag(
        &mut self,
        code: &'static str,
        msg: impl Into<String>,
        label: impl Into<String>,
        help: Option<&str>,
    ) {
        self.diags.push(Diagnostic {
            code,
            severity: Severity::Error,
            span: self.current_span(),
            message: msg.into(),
            label: label.into(),
            secondary: None,
            help: help.map(str::to_owned),
        });
    }

    /// Emits a standard `E0002` syntax error at `current_span()`.
    fn err_e0002(&mut self, msg: impl Into<String>, label: impl Into<String>) {
        self.push_diag("E0002", msg, label, None);
    }

    /// Emits an `E0002` syntax error with an actionable `= help:` suggestion.
    fn err_e0002_help(&mut self, msg: impl Into<String>, label: impl Into<String>, help: &str) {
        self.push_diag("E0002", msg, label, Some(help));
    }

    /// Wraps a single unexpected token in an `Error` node and advances for guaranteed progress.
    fn bump_error(&mut self, msg: impl Into<String>) {
        self.err_e0002(msg, "unexpected token");
        self.in_node(Error, Self::bump);
    }

    // =========================================================================
    // SourceFile, Attributes, Paths & Types
    // =========================================================================

    /// Parses the root `SourceFile` (`Attr* module Path ; ItemDecl*`) and flushes trailing trivia.
    fn parse_source_file(&mut self) {
        self.in_node(SourceFile, |p| {
            p.parse_attrs();
            if p.eat(KwModule) {
                p.parse_path();
                p.expect(Semi, "`;` after module declaration");
            } else {
                p.err_e0002(
                    "expected `module` declaration at top of file",
                    "expected `module`",
                );
            }
            while p.current().is_some() {
                p.parse_item_decl();
            }
            p.eat_trivia();
        });
    }

    /// Parses zero or more `@attr` or `@meta(key: val, ...)` attributes.
    fn parse_attrs(&mut self) {
        while self.at(At) {
            self.in_node(Attr, |p| {
                p.bump();
                p.expect_ident("attribute name");
                if p.eat(LParen) {
                    p.comma_sep(RParen, |p| {
                        if p.at(Ident) && p.nth_is(1, Colon) {
                            p.in_node(MetaKv, |p| {
                                p.expect_ident("metadata key");
                                p.expect(Colon, "`:` in metadata entry");
                                p.parse_meta_val();
                            });
                        } else {
                            p.parse_meta_val();
                        }
                    });
                    p.expect(RParen, "`)` after attribute arguments");
                }
            });
        }
    }

    /// Parses a literal or nested literal-array value inside `@meta(...)`, rejecting runtime exprs.
    fn parse_meta_val(&mut self) {
        const META_HELP: &str =
            "`@meta` supports only literal ints, floats, strings, booleans, and arrays";
        self.in_node(MetaVal, |p| {
            if p.eat(LBracket) {
                p.comma_sep(RBracket, Self::parse_meta_val);
                p.expect(RBracket, "`]` in metadata array");
            } else if p.eat(Minus) {
                if !p.eat_any(&[IntLit, FloatLit]) {
                    p.err_e0002_help(
                        "invalid `@meta` value after `-`",
                        "expected numeric literal",
                        META_HELP,
                    );
                }
            } else if !p.eat_any(&[IntLit, FloatLit, StringLit, KwTrue, KwFalse]) {
                p.err_e0002_help(
                    "invalid `@meta` value (runtime expressions are forbidden)",
                    "expected literal or array",
                    META_HELP,
                );
                if !matches!(p.current(), Some(Comma | RParen | RBracket)) {
                    p.bump();
                }
            }
        });
    }

    /// Parses a `::`-separated identifier path (`a::b::c`).
    fn parse_path(&mut self) {
        self.in_node(Path, |p| {
            p.expect_ident("identifier");
            while p.eat(ColonColon) {
                p.expect_ident("path segment");
            }
        });
    }

    /// Parses a Kratu type annotation (`[T; N]`, `Option<T>`, `InlineStr<N>`, `()`, or `Path`).
    fn parse_type(&mut self) {
        self.in_node(Type, |p| {
            if p.at(LBracket) {
                p.in_node(ArrayType, |p| {
                    p.bump();
                    p.parse_type();
                    p.expect(Semi, "`;` in array type");
                    if !p.eat(IntLit) {
                        p.parse_path();
                    }
                    p.expect(RBracket, "`]` in array type");
                });
            } else if p.at_ident("Option") && p.nth_is(1, Lt) {
                p.in_node(OptionType, |p| {
                    p.bump_n(2);
                    p.parse_type();
                    p.expect_closing_gt("`>` closing `Option<...>`");
                });
            } else if p.at_ident("InlineStr") && p.nth_is(1, Lt) {
                p.in_node(InlineStrType, |p| {
                    p.bump_n(2);
                    p.expect(IntLit, "integer capacity in `InlineStr<N>`");
                    p.expect_closing_gt("`>` closing `InlineStr<N>`");
                });
            } else if p.eat(LParen) {
                if !p.eat(RParen) {
                    p.in_node(TupleType, |p| {
                        p.comma_sep1(RParen, Self::parse_type);
                        p.expect(RParen, "`)` closing tuple type");
                    });
                }
            } else {
                p.parse_path();
            }
        });
    }

    // =========================================================================
    // Top-Level Item Declarations
    // =========================================================================

    /// Parses one top-level declaration, wrapping leading `@attr`s via `checkpoint` into the item node.
    fn parse_item_decl(&mut self) {
        let cp = self.checkpoint();
        self.parse_attrs();
        match self.current() {
            Some(KwUse) => self.in_node_at(cp, UseDecl, |p| {
                p.bump();
                p.parse_path();
                p.expect(Semi, "`;` after `use`");
            }),
            Some(KwExtern) => self.parse_extern_decl(cp),
            Some(KwConst) => self.in_node_at(cp, ConstDecl, |p| {
                p.bump();
                p.expect_ident("const name");
                p.expect(Colon, "`:` in `const`");
                p.parse_type();
                p.expect(Eq, "`=` in `const`");
                p.parse_expr(true);
                p.expect(Semi, "`;` after `const`");
            }),
            Some(KwStruct) => self.parse_named_field_decl(cp, StructDecl, "struct name"),
            Some(KwResource) => self.parse_named_field_decl(cp, ResDecl, "resource name"),
            Some(KwComponent) => self.in_node_at(cp, CompDecl, |p| {
                p.bump();
                p.expect_ident("component name");
                if p.at_ident("require") {
                    p.parse_require_clause();
                }
                p.parse_field_block();
            }),
            Some(KwEnum) => self.in_node_at(cp, EnumDecl, |p| {
                p.bump();
                p.expect_ident("enum name");
                p.braced_list("enum", |p| {
                    p.in_node(EnumVariant, |p| {
                        p.parse_attrs();
                        p.expect_ident("enum variant");
                        if p.eat(Eq) {
                            p.expect(IntLit, "integer discriminant");
                        } else if p.at(LBrace) {
                            p.parse_field_block();
                        }
                    });
                });
            }),
            Some(KwTag) => self.in_node_at(cp, TagDecl, |p| {
                p.bump();
                p.comma_sep1(Semi, |p| {
                    p.expect_ident("tag name");
                });
                p.expect(Semi, "`;` after `tag`");
            }),
            Some(KwRelation) => self.in_node_at(cp, RelDecl, |p| {
                p.bump();
                p.expect_ident("relation name");
                p.expect(Semi, "`;` after `relation`");
            }),
            Some(KwEvent) => self.parse_optional_field_decl(cp, EventDecl, 1, "event name"),
            Some(Ident) if self.at_ident("entity") && self.nth_is(1, KwEvent) => {
                self.parse_optional_field_decl(cp, EventDecl, 2, "event name");
            }
            Some(KwMessage) => self.parse_optional_field_decl(cp, MsgDecl, 1, "message name"),
            Some(KwState) => self.in_node_at(cp, StateDecl, |p| {
                p.bump();
                p.expect_ident("state name");
                p.braced_list("state", Self::parse_state_variant);
            }),
            Some(KwSubstate) => self.in_node_at(cp, SubStateDecl, |p| {
                p.bump();
                p.expect_ident("substate name");
                p.expect_ctx("of");
                p.parse_path();
                p.braced_list("substate", Self::parse_state_variant);
            }),
            Some(KwFsm) => self.parse_fsm_decl(cp),
            Some(KwSchedule) => self.parse_sched_decl(cp),
            Some(KwSys) => self.in_node_at(cp, SysDecl, |p| {
                p.bump();
                p.expect_ident("system name");
                if p.at(LParen) {
                    p.parse_sys_param_list();
                }
                p.parse_block();
            }),
            Some(KwOn) => self.parse_obs_decl(cp),
            Some(KwFn) => self.in_node_at(cp, FnDecl, |p| {
                p.bump();
                p.expect_ident("function name");
                p.parse_param_list();
                if p.eat(ThinArrow) {
                    p.parse_type();
                }
                p.parse_block();
            }),
            Some(Ident) if self.at_ident("prefab") => self.in_node_at(cp, PrefabDecl, |p| {
                p.bump();
                p.expect_ident("prefab name");
                p.parse_param_list();
                p.parse_spawn_body();
            }),
            Some(KwModule) => {
                self.push_diag(
                    "E0303",
                    "duplicate `module` declaration",
                    "only one `module` header is allowed per file",
                    None,
                );
                self.in_node_at(cp, Error, |p| {
                    p.bump();
                    if p.at(Ident) {
                        p.parse_path();
                    }
                    let _ = p.eat(Semi);
                });
            }
            Some(_) => self.in_node_at(cp, Error, |p| {
                p.err_e0002("expected top-level declaration", "unexpected token here");
                p.bump();
            }),
            None => {}
        }
    }

    /// Parses `struct Name { ... }` or `resource Name { ... }`.
    fn parse_named_field_decl(&mut self, cp: Checkpoint, kind: SyntaxKind, what: &str) {
        self.in_node_at(cp, kind, |p| {
            p.bump();
            p.expect_ident(what);
            p.parse_field_block();
        });
    }

    /// Parses `[entity] event Name (; | { ... })` or `message Name (; | { ... })`.
    fn parse_optional_field_decl(
        &mut self,
        cp: Checkpoint,
        kind: SyntaxKind,
        lead_tokens: usize,
        what: &str,
    ) {
        self.in_node_at(cp, kind, |p| {
            p.bump_n(lead_tokens);
            p.expect_ident(what);
            if !p.eat(Semi) {
                p.parse_field_block();
            }
        });
    }

    /// Parses `extern (fn | [entity] event | component | opaque? resource | message | sys | set) ...;`.
    fn parse_extern_decl(&mut self, cp: Checkpoint) {
        self.in_node_at(cp, ExternDecl, |p| {
            p.bump(); // extern
            if p.eat(KwFn) {
                p.parse_path();
                p.parse_extern_param_list();
                if p.eat(ThinArrow) {
                    p.parse_type();
                }
                p.expect(Semi, "`;` after `extern fn`");
                return;
            }
            if p.eat_ctx("entity") {
                p.expect(KwEvent, "`event` after `extern entity`");
            } else if p.eat_ctx("opaque") {
                p.expect(KwResource, "`resource` after `extern opaque`");
            } else if !p.eat_any(&[KwStruct, KwComponent, KwResource, KwEvent, KwMessage, KwSys])
                && !p.eat_ctx("set")
            {
                p.err_e0002(
                    "expected `struct`, `component`, `resource`, `opaque resource`, `event`, `message`, `sys`, `set`, or `fn` after `extern`",
                    "invalid `extern` item",
                );
            }
            p.comma_sep1(Semi, Self::parse_path);
            p.expect(Semi, "`;` after `extern`");
        });
    }

    /// Parses `require(CompA, CompB, ...)` on `component` or `fsm` declarations.
    fn parse_require_clause(&mut self) {
        self.in_node(RequireClause, |p| {
            p.bump(); // require
            p.expect(LParen, "`(` after `require`");
            p.comma_sep(RParen, Self::parse_path);
            p.expect(RParen, "`)` closing `require`");
        });
    }

    /// Parses `{ (@attr name: Type (= expr)?),* }` for POD declarations.
    fn parse_field_block(&mut self) {
        self.in_node(FieldBlock, |p| {
            p.delimited(LBrace, RBrace, |p| {
                p.in_node(FieldDecl, |p| {
                    p.parse_attrs();
                    p.expect_ident("field name");
                    p.expect(Colon, "`:` after field name");
                    p.parse_type();
                    if p.eat(Eq) {
                        p.parse_expr(true);
                    }
                });
            });
        });
    }

    /// Parses one `(@default)? Variant FieldBlock?` inside `state` or `substate`.
    fn parse_state_variant(&mut self) {
        self.in_node(StateVariant, |p| {
            p.parse_attrs();
            p.expect_ident("state variant");
            if p.at(LBrace) {
                p.parse_field_block();
            }
        });
    }

    /// Lookahead check for `{ (@attr)* ident : ... }` inside an `fsm` state variant.
    fn at_field_block_start(&self) -> bool {
        if !self.at(LBrace) {
            return false;
        }
        let mut n = 1usize;
        while self.nth_is(n, At) {
            n += 1;
            if self.nth_is(n, Ident) {
                n += 1;
            }
            if self.nth_is(n, LParen) {
                let mut depth = 1usize;
                n += 1;
                while depth > 0 {
                    if self.nth_is(n, LParen) {
                        depth += 1;
                    } else if self.nth_is(n, RParen) {
                        depth -= 1;
                    } else if self.peek_tok(n).is_none() {
                        return false;
                    }
                    n += 1;
                }
            }
        }
        self.nth_is(n, Ident) && self.nth_is(n + 1, Colon)
    }

    /// Parses one `(@default)? Variant FieldBlock? ({ hook* })?` inside `fsm`; returns `true` if a `{ ... }` body was parsed.
    fn parse_fsm_state_variant(&mut self) -> bool {
        let mut has_body = false;
        self.in_node(StateVariant, |p| {
            p.parse_attrs();
            p.expect_ident("state variant");
            if p.at_field_block_start() {
                p.parse_field_block();
                has_body = true;
            }
            if p.eat(LBrace) {
                has_body = true;
                while p.current().is_some() && !p.at(RBrace) {
                    p.parse_fsm_hook();
                    let _ = p.eat(Comma);
                }
                p.expect(RBrace, "`}` closing `fsm` state variant");
            }
        });
        has_body
    }

    /// Parses `on_enter |...| { ... }`, `tick |...| { ... }`, or `on_exit |...| { ... }` inside an `fsm` variant.
    fn parse_fsm_hook(&mut self) {
        if self.at(Ident) {
            let txt = self.text_at(0);
            let is_known = matches!(txt, "on_enter" | "tick" | "on_exit");
            if is_known || self.nth_is(1, Pipe) || self.nth_is(1, OrOr) || self.nth_is(1, LBrace) {
                if !is_known {
                    self.err_e0002(
                        format!(
                            "unknown `fsm` state hook `{txt}`; expected `on_enter`, `tick`, or `on_exit`"
                        ),
                        "unknown `fsm` state hook",
                    );
                }
                self.in_node(FsmHook, |p| {
                    p.bump();
                    if p.at(Pipe) || p.at(OrOr) {
                        p.parse_closure();
                    } else if p.at(LBrace) {
                        p.in_node(Closure, Self::parse_block);
                    } else {
                        p.err_e0002(
                            "expected closure `|...| { ... }` after `fsm` state hook",
                            "expected `|...|` or `{`",
                        );
                    }
                });
                return;
            }
        }
        self.in_node(Error, |p| {
            p.err_e0002(
                "expected `on_enter`, `tick`, or `on_exit` inside `fsm` state variant",
                "unexpected token in `fsm` state variant",
            );
            p.bump();
        });
    }

    /// Lookahead check for `transition From -> To ...` inside an `fsm` block.
    fn at_fsm_transition(&self) -> bool {
        self.at_ident("transition") && self.nth_is(1, Ident) && self.nth_is(2, ThinArrow)
    }

    /// Parses `fsm Name (SysParams)? for entity (require(...))? (query(...))? { variants; transitions }`.
    fn parse_fsm_decl(&mut self, cp: Checkpoint) {
        self.in_node_at(cp, FsmDecl, |p| {
            p.bump(); // fsm
            p.expect_ident("fsm name");
            if p.at(LParen) {
                p.parse_sys_param_list();
            }
            p.expect(KwFor, "`for` in `fsm`");
            p.expect_ctx("entity");
            if p.at_ident("require") {
                p.parse_require_clause();
            }
            if p.at_ident("query") && p.nth_is(1, LParen) {
                p.parse_query_src();
            }
            p.expect(LBrace, "`{` in `fsm`");
            while p.current().is_some() && !p.at(RBrace) && !p.at_fsm_transition() {
                let has_body = p.parse_fsm_state_variant();
                if !p.eat(Comma) && !has_body {
                    break;
                }
            }
            while p.at_fsm_transition() {
                p.stmt_semi(FsmTransition, "`;` after `fsm` transition", |p| {
                    p.bump(); // transition
                    p.expect_ident("source state");
                    p.expect(ThinArrow, "`->` in transition");
                    p.expect_ident("target state");
                    p.expect_ctx("when");
                    if !p.eat(OrOr) && p.at(Pipe) {
                        p.delimited(Pipe, Pipe, Self::parse_closure_param);
                    }
                    p.parse_expr(false);
                    if p.eat_ctx("do") {
                        p.parse_closure();
                    }
                });
            }
            p.expect(RBrace, "`}` closing `fsm`");
        });
    }

    /// Parses `schedule Name(State::Var)? SchedMod* { SchedNode* }`.
    fn parse_sched_decl(&mut self, cp: Checkpoint) {
        self.in_node_at(cp, SchedDecl, |p| {
            p.bump(); // schedule
            p.in_node(SchedRef, |p| {
                p.expect_ident("schedule name");
                if p.eat(LParen) {
                    p.parse_path();
                    p.expect(RParen, "`)` after state");
                }
            });
            p.parse_sched_mods();
            p.brace_items(
                "`{` in `schedule`",
                "`}` closing `schedule`",
                Self::parse_sched_node,
            );
        });
    }

    /// Parses zero or more `before(Set)`, `after(Set)`, or `when ExprNoStruct` schedule modifiers.
    fn parse_sched_mods(&mut self) {
        while self.at_ident("before") || self.at_ident("after") || self.at_ident("when") {
            self.in_node(SchedMod, |p| {
                if p.eat_ctx("when") {
                    p.parse_expr(false);
                } else {
                    p.bump();
                    p.parens(Self::parse_path);
                }
            });
        }
    }

    /// Parses a `set`, `chain`, `once[(pre|post)]`, or system entry inside a `schedule` block.
    fn parse_sched_node(&mut self) {
        self.in_node(SchedNode, |p| {
            if p.at_ident("set") || p.at_ident("chain") {
                p.bump();
                p.expect_ident("set or chain name");
                p.parse_sched_mods();
                p.brace_items("`{`", "`}`", Self::parse_sched_node);
            } else if p.eat(KwOnce) {
                if p.eat(LParen) {
                    if !p.at_ident("pre") && !p.at_ident("post") {
                        p.err_e0002(
                            "expected `pre` or `post` inside `once(...)`",
                            "expected `pre` or `post`",
                        );
                    }
                    let _ = p.eat(Ident);
                    p.expect_tok(RParen);
                }
                p.parse_path();
                // Recover `SchedMod*` cleanly so `sema` can emit `E0208`.
                p.parse_sched_mods();
            } else if p.at(Ident) {
                p.parse_path();
                p.parse_sched_mods();
            } else {
                p.bump_error("expected schedule entry");
            }
            let _ = p.eat(Comma);
        });
    }

    /// Parses `(param: &mut Res, ...)` for `sys` and `fsm` headers.
    fn parse_sys_param_list(&mut self) {
        self.in_node(SysParamList, |p| {
            p.delimited(LParen, RParen, Self::parse_sys_param);
        });
    }

    /// Parses a single `name: &mut? Path` resource borrow parameter.
    fn parse_sys_param(&mut self) {
        self.in_node(SysParam, |p| {
            p.expect_ident("parameter name");
            p.expect_tok(Colon);
            p.expect_tok(Amp);
            let _ = p.eat(KwMut);
            p.parse_path();
        });
    }

    /// Parses `on (add<C>(e: Entity, ...) | remove<C>(e: Entity, ...) | Event(ev[, target: Entity], ...))`.
    fn parse_obs_decl(&mut self, cp: Checkpoint) {
        self.in_node_at(cp, ObsDecl, |p| {
            p.bump(); // on
            if (p.at_ident("add") || p.at_ident("remove")) && p.nth_is(1, Lt) {
                p.bump();
                p.angle_path();
                p.parens(|p| {
                    p.expect_ident("entity parameter");
                    p.expect_tok(Colon);
                    p.expect_ctx("Entity");
                    p.trailing_comma_sep(RParen, Self::parse_sys_param);
                });
            } else {
                p.parse_path();
                p.parens(|p| {
                    p.expect_ident("event parameter");
                    if p.eat(Colon) {
                        p.parse_path();
                    }
                    if p.eat(Comma) && !p.at(RParen) {
                        if p.nth_is(1, Colon) && p.nth_ident(2, "Entity") {
                            p.expect_ident("target parameter");
                            p.bump_n(2); // : Entity
                            p.trailing_comma_sep(RParen, Self::parse_sys_param);
                        } else {
                            p.comma_sep(RParen, Self::parse_sys_param);
                        }
                    }
                });
            }
            p.parse_block();
        });
    }

    /// Parses `(a: Type, b: Type)` parameter list on `fn` and `prefab`.
    fn parse_param_list(&mut self) {
        self.parse_param_list_inner(false);
    }

    /// Parses `(a: &mut? Type, ...)` parameter list on `extern fn`.
    fn parse_extern_param_list(&mut self) {
        self.parse_param_list_inner(true);
    }

    fn parse_param_list_inner(&mut self, allow_ref: bool) {
        self.in_node(ParamList, |p| {
            p.delimited(LParen, RParen, |p| {
                p.in_node(Param, |p| {
                    p.expect_ident("parameter name");
                    p.expect_tok(Colon);
                    if allow_ref && p.eat(Amp) {
                        let _ = p.eat(KwMut);
                    }
                    p.parse_type();
                });
            });
        });
    }

    // =========================================================================
    // Blocks, Statements & Declarative Spawning
    // =========================================================================

    /// Parses `{ stmt* tail_expr? }`.
    fn parse_block(&mut self) {
        self.in_node(Block, |p| {
            p.brace_items("`{`", "`}`", Self::parse_stmt_or_tail)
        });
    }

    /// Parses one statement inside a block, or falls back to `parse_expr_or_assign_stmt` for tail exprs.
    fn parse_stmt_or_tail(&mut self) {
        match self.current() {
            Some(KwLet) => self.stmt_semi(LetStmt, "`;` after `let`", |p| {
                p.bump();
                if p.at(KwMut)
                    || (p.at(Ident)
                        && !matches!(p.text_at(0), "None" | "Some")
                        && (p.nth_is(1, Colon) || p.nth_is(1, Eq)))
                {
                    let _ = p.eat(KwMut);
                    p.expect_ident("variable name");
                    if p.eat(Colon) {
                        p.parse_type();
                    }
                } else {
                    p.parse_pattern();
                    if p.eat(Colon) {
                        p.parse_type();
                    }
                }
                p.expect(Eq, "`=` in `let`");
                p.parse_expr(true);
                if p.eat(KwElse) {
                    p.parse_block();
                }
            }),
            Some(KwSpawn) => self.stmt_semi(SpawnStmt, "`;` after `spawn`", |p| {
                p.bump();
                p.parse_spawn_body();
            }),
            Some(KwSpawnBatch) => self.stmt_semi(SpawnBatchStmt, "`;`", |p| {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                    p.expect_range_op("`..` or `..=` in `spawn_batch`");
                    p.parse_expr(true);
                    p.expect_tok(Comma);
                    if !p.eat(OrOr) {
                        p.expect_tok(Pipe);
                        p.expect_ident("loop index variable");
                        p.expect_tok(Pipe);
                    }
                    p.parse_spawn_body();
                });
            }),
            Some(KwSetState) => self.stmt_semi(SetStateStmt, "`;`", |p| {
                p.bump();
                p.parens(Self::parse_path);
            }),
            Some(KwFor) => self.in_node(ForStmt, |p| {
                p.bump();
                p.expect_ident("loop variable");
                p.expect(KwIn, "`in` in `for` loop");
                p.parse_expr(false);
                p.expect_range_op("`..` or `..=` in `for` range");
                p.parse_expr(false);
                p.parse_block();
            }),
            Some(KwWhile | KwLoop) => self.parse_forbidden_loop(),
            Some(KwBreak) => self.stmt_semi(BreakStmt, "`;` after `break`", Self::bump),
            Some(KwContinue) => self.stmt_semi(ContinueStmt, "`;` after `continue`", Self::bump),
            Some(KwReturn) => self.stmt_semi(ReturnStmt, "`;` after `return`", |p| {
                p.bump();
                if !p.at(Semi) && !p.at(RBrace) {
                    p.parse_expr(true);
                }
            }),
            Some(Ident) => self.parse_ident_led_stmt(),
            _ => self.parse_expr_or_assign_stmt(),
        }
    }

    /// Rejects unbounded `while` / `loop` immediately with `E0205` while recovering the block cleanly.
    fn parse_forbidden_loop(&mut self) {
        let is_while = self.at(KwWhile);
        self.push_diag(
            "E0205",
            format!(
                "unbounded `{}` loop is forbidden in Kratu",
                if is_while { "while" } else { "loop" }
            ),
            "unbounded loops can freeze a live Bevy frame",
            Some(
                "use a fused `query(...)` chain, `spawn_batch(0..N, |i| ...)`, or a bounded `for i in 0..N` loop",
            ),
        );
        self.in_node(Error, |p| {
            p.bump();
            if is_while && !p.at(LBrace) {
                p.parse_expr(false);
            }
            if p.at(LBrace) {
                p.parse_block();
            }
        });
    }

    /// Disambiguates contextual statement keywords (`insert`, `remove`, `despawn`, `send`,
    /// `add_relation`, `remove_relation`, `trigger`, `info!`..`error!`, `assert!`) via lookahead.
    fn parse_ident_led_stmt(&mut self) {
        match self.text_at(0) {
            "insert" if self.nth_is(1, LParen) => self.stmt_semi(InsertStmt, "`;`", |p| {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                    p.expect(Comma, "`,` after target entity");
                    p.delimited(LBrace, RBrace, Self::parse_comp_init_entry);
                });
            }),
            "remove" if self.nth_is(1, Lt) => self.stmt_semi(RemoveStmt, "`;`", |p| {
                p.bump();
                p.delimited(Lt, Gt, Self::parse_path);
                p.parens(|p| {
                    p.parse_expr(true);
                });
            }),
            "despawn" if self.nth_is(1, LParen) => self.stmt_semi(DespawnStmt, "`;`", |p| {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                });
            }),
            "send" if self.nth_is(1, LParen) => self.stmt_semi(SendStmt, "`;`", |p| {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                });
            }),
            "add_relation" | "remove_relation" if self.nth_is(1, Lt) => {
                self.stmt_semi(RelStmt, "`;`", |p| {
                    p.bump();
                    p.angle_path();
                    p.parens(|p| {
                        p.parse_expr(true);
                        p.expect_tok(Comma);
                        p.parse_expr(true);
                    });
                });
            }
            "trigger" if self.nth_is(1, LParen) => self.stmt_semi(TriggerStmt, "`;`", |p| {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                    if p.eat(Comma) {
                        p.parse_expr(true);
                    }
                });
            }),
            "trace" | "debug" | "info" | "warn" | "error"
                if self.nth_is(1, Bang) && self.nth_is(2, LParen) =>
            {
                self.stmt_semi(LogStmt, "`;`", |p| {
                    p.bump_n(2); // level !
                    p.parens(|p| {
                        p.expect(StringLit, "format string literal");
                        p.trailing_comma_sep(RParen, |p| {
                            p.parse_expr(true);
                        });
                    });
                });
            }
            "assert" if self.nth_is(1, Bang) && self.nth_is(2, LParen) => {
                self.stmt_semi(AssertStmt, "`;`", |p| {
                    p.bump_n(2); // assert !
                    p.parens(|p| {
                        p.parse_expr(true);
                        p.expect(Comma, "`,` before assertion message");
                        p.expect(StringLit, "assertion message string literal");
                        let _ = p.eat(Comma);
                    });
                });
            }
            _ => self.parse_expr_or_assign_stmt(),
        }
    }

    /// Parses an expression statement, Tier-1 assignment, `IfStmt`/`MatchStmt`, or block tail expr.
    fn parse_expr_or_assign_stmt(&mut self) {
        let cp = self.checkpoint();
        let started_if = self.at(KwIf);
        let started_match = self.at(KwMatch);
        if !self.parse_expr(true) {
            if !self.at(RBrace) {
                self.bump_error("unexpected token in block");
            }
            return;
        }
        if self.current().is_some_and(SyntaxKind::is_assign_op) {
            self.in_node_at(cp, AssignOrExprStmt, |p| {
                p.bump();
                p.parse_expr(true);
                p.expect(Semi, "`;` after assignment");
            });
        } else if self.at(Semi) {
            self.in_node_at(cp, AssignOrExprStmt, Self::bump);
        } else if (started_if || started_match) && !self.at(RBrace) {
            let kind = if started_match { MatchStmt } else { IfStmt };
            self.in_node_at(cp, kind, |_| {});
        } else if !self.at(RBrace) {
            self.in_node_at(cp, AssignOrExprStmt, |p| {
                p.expect(Semi, "`;` after statement");
            });
        }
    }

    /// Parses `{ CompInit*, (children [ (spawn { ... }),* ])? }` inside `spawn` or `spawn_batch`.
    fn parse_spawn_body(&mut self) {
        self.in_node(SpawnBody, |p| {
            p.expect(LBrace, "`{` in `spawn`");
            while p.current().is_some() && !p.at(RBrace) {
                if p.at_ident("children") && p.nth_is(1, LBracket) {
                    p.in_node(ChildrenBlock, |p| {
                        p.bump_n(2); // children [
                        p.comma_sep(RBracket, |p| {
                            p.expect(KwSpawn, "`spawn` in `children`");
                            p.parse_spawn_body();
                        });
                        p.expect(RBracket, "`]` closing `children`");
                        let _ = p.eat(Comma);
                    });
                    break;
                }
                if p.at(DotDot) {
                    p.parse_prefab_spread();
                } else {
                    p.parse_comp_init_entry();
                }
                if !p.eat(Comma) {
                    break;
                }
            }
            p.expect(RBrace, "`}` closing `spawn`");
        });
    }

    /// Parses a compile-time prefab spread entry: `..Name(arg1, arg2, ...)`.
    fn parse_prefab_spread(&mut self) {
        self.in_node(PrefabSpread, |p| {
            p.bump(); // `..`
            p.parse_path();
            p.expect_tok(LParen);
            p.parse_arg_list();
            p.expect_tok(RParen);
        });
    }

    /// Parses one component initializer: `Comp { fields }`, `EntityName("...")`, `Tag`, or `Fsm::Var`.
    fn parse_comp_init_entry(&mut self) {
        self.in_node(CompInitEntry, |p| {
            p.parse_path();
            if p.eat(LBrace) {
                p.parse_field_init_list();
                p.expect_tok(RBrace);
            } else if p.eat(LParen) {
                p.parse_arg_list();
                p.expect_tok(RParen);
            }
        });
    }

    // =========================================================================
    // Fluent Query & Message Chains
    // =========================================================================

    /// Parses `(query(...) | single(...) | messages<M>()) (.ChainOp)*`.
    fn parse_chain_expr(&mut self) {
        self.in_node(ChainExpr, |p| {
            let is_single = p.at_ident("single");
            if p.at_ident("query") {
                p.parse_query_src_kind(QuerySrc, "query");
            } else if is_single {
                p.parse_query_src_kind(SingleSrc, "single");
            } else {
                p.in_node(MsgSrc, |p| {
                    p.bump(); // messages
                    p.angle_path();
                    p.parens(|_| {});
                });
            }
            while p.at(Dot) {
                if is_single && !p.at_single_chain_stage() {
                    break;
                }
                p.bump();
                p.parse_chain_op();
            }
        });
    }

    fn at_single_chain_stage(&self) -> bool {
        (self.nth_is(1, Ident) || self.nth_is(1, KwSpawn))
            && matches!(
                self.text_at(1),
                "with"
                    | "without"
                    | "changed"
                    | "added"
                    | "entity"
                    | "named"
                    | "related_from"
                    | "children_of"
                    | "filter"
                    | "probe"
                    | "count"
                    | "any"
                    | "update"
                    | "for_each"
                    | "reduce"
                    | "trigger"
                    | "send"
                    | "spawn"
                    | "despawn"
            )
    }

    /// Parses `query(col: Entity | ?&mut? Comp, ...)` with dedicated `E0002` recovery for bare `?T`.
    fn parse_query_src(&mut self) {
        self.parse_query_src_kind(QuerySrc, "query");
    }

    /// Parses `query(...)` or `single(...)` source terms into `kind`.
    fn parse_query_src_kind(&mut self, kind: SyntaxKind, kw: &str) {
        self.in_node(kind, |p| {
            p.bump(); // query / single
            p.expect_tok(LParen);
            if p.at(RParen) {
                p.err_e0002(
                    format!("`{kw}(...)` requires at least one column binding"),
                    "expected query term",
                );
            } else {
                p.comma_sep1(RParen, |p| {
                    p.in_node(QueryTerm, |p| {
                        p.expect_ident("query column binding");
                        p.expect_tok(Colon);
                        if p.at_ident("Entity") && !p.nth_is(1, ColonColon) {
                            p.bump();
                        } else if p.at_ident("Option") && p.nth_is(1, Lt) {
                            p.bump_n(2); // Option <
                            if !p.eat(Amp) {
                                p.err_e0002_help(
                                    "expected `&` inside `Option<...>` query term",
                                    "expected `&`",
                                    "write `Option<&T>`, `Option<&mut T>`, `?&T`, or `?&mut T`",
                                );
                            }
                            let _ = p.eat(KwMut);
                            p.parse_path();
                            p.expect_closing_gt("`>` closing `Option<...>`");
                        } else {
                            if p.eat(Question) && !p.at(Amp) {
                                p.err_e0002_help(
                                    "bare `?T` is invalid in `query(...)`",
                                    "expected `&` after `?`",
                                    "write `?&T` or `?&mut T` for optional query columns",
                                );
                            } else {
                                p.expect(Amp, "`&` in query term");
                            }
                            let _ = p.eat(KwMut);
                            p.parse_path();
                        }
                    });
                });
            }
            p.expect_tok(RParen);
        });
    }

    /// Parses one fluent chain clause after `.` (`.with<T>()`, `.filter(|c| ...)`, `.update(|c| ...)`, etc.).
    fn parse_chain_op(&mut self) {
        self.in_node(ChainOp, |p| match (p.current(), p.text_at(0)) {
            (_, "with" | "without" | "changed" | "added") => {
                p.bump();
                p.angle_path();
                p.parens(|_| {});
            }
            (_, "related_from") => {
                p.bump();
                p.angle_path();
                p.parens(|p| {
                    p.parse_expr(true);
                });
            }
            (_, "entity" | "named" | "probe" | "children_of") => {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                });
            }
            (_, "filter" | "update" | "for_each" | "trigger" | "send" | "any") => {
                p.bump();
                p.parens(Self::parse_closure);
            }
            (Some(KwSpawn), "spawn") => {
                p.bump();
                p.parens(|p| {
                    if !p.eat(OrOr) {
                        p.delimited(Pipe, Pipe, Self::parse_closure_param);
                    }
                    p.parse_spawn_body();
                });
            }
            (_, "reduce") => {
                p.bump();
                p.parens(|p| {
                    p.parse_expr(true);
                    p.expect_tok(Comma);
                    p.parse_closure();
                });
            }
            (_, "despawn" | "count") => {
                p.bump();
                p.parens(|_| {});
            }
            _ => {
                p.err_e0002("expected query chain stage", "unknown chain stage");
                let _ = p.eat(Ident);
            }
        });
    }

    /// Parses one closure parameter (`ident` or `(a, b, ...)` tuple destructuring).
    fn parse_closure_param(&mut self) {
        if self.at(LParen) {
            self.in_node(ClosureTupleParam, |p| {
                p.delimited(LParen, RParen, |p| {
                    p.expect_ident("closure parameter");
                });
            });
        } else {
            self.expect_ident("closure parameter");
        }
    }

    /// Parses `|param1, ...| (Block | Expr)`.
    fn parse_closure(&mut self) {
        self.in_node(Closure, |p| {
            if !p.eat(OrOr) {
                p.delimited(Pipe, Pipe, Self::parse_closure_param);
            }
            if p.at(LBrace) {
                p.parse_block();
            } else {
                p.parse_expr(true);
            }
        });
    }

    // =========================================================================
    // 13-Tier Pratt Expression & Pattern Parser
    // =========================================================================

    /// Parses an expression starting at minimum binding power `1`.
    fn parse_expr(&mut self, allow_struct_lit: bool) -> bool {
        self.parse_expr_bp(1, allow_struct_lit)
    }

    /// Pratt loop implementing Tiers 2–13 (see the binding-power table in the module header).
    fn parse_expr_bp(&mut self, min_bp: u8, allow_struct_lit: bool) -> bool {
        let cp = self.checkpoint();
        let mut is_path_base = false;
        if !self.parse_primary(allow_struct_lit, &mut is_path_base) {
            return false;
        }

        loop {
            if self.try_parse_postfix(cp, min_bp, allow_struct_lit, is_path_base) {
                is_path_base = false;
                continue;
            }
            let Some((l_bp, r_bp)) = self.current().and_then(infix_bp) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.in_node_at(cp, BinaryExpr, |p| {
                p.bump();
                p.parse_expr_bp(r_bp, allow_struct_lit);
            });
            is_path_base = false;
        }
        true
    }

    /// Parses Tier-13 postfix ops (`.field`/`.m()`, `(args)`, `[idx]`, `S { ... }`) & Tier-11 `as`.
    fn try_parse_postfix(
        &mut self,
        cp: Checkpoint,
        min_bp: u8,
        allow_struct_lit: bool,
        is_path_base: bool,
    ) -> bool {
        match self.current() {
            Some(Dot) => self.in_node_at(cp, FieldExpr, |p| {
                p.bump();
                p.expect_member_ident("field or method name");
                if p.at(LParen) {
                    p.parens(Self::parse_arg_list);
                }
            }),
            Some(LParen) => self.in_node_at(cp, CallExpr, |p| p.parens(Self::parse_arg_list)),
            Some(LBracket) => self.in_node_at(cp, IndexExpr, |p| {
                p.bump();
                p.parse_expr(true);
                p.expect_tok(RBracket);
            }),
            Some(LBrace) if allow_struct_lit && is_path_base => {
                self.in_node_at(cp, StructLitExpr, |p| {
                    p.bump();
                    p.parse_field_init_list();
                    p.expect_tok(RBrace);
                });
            }
            Some(KwAs) if CAST_L_BP >= min_bp => self.in_node_at(cp, CastExpr, |p| {
                p.bump();
                p.parse_type();
            }),
            _ => return false,
        }
        true
    }

    /// Parses a prefix unary operator, literal, grouped expr, array, block, `if`, `match`, chain, or path.
    fn parse_primary(&mut self, allow_struct_lit: bool, is_path_base: &mut bool) -> bool {
        match self.current() {
            Some(Minus | Bang | Tilde) => self.in_node(UnaryExpr, |p| {
                p.bump();
                p.parse_expr_bp(PREFIX_R_BP, allow_struct_lit);
            }),
            Some(IntLit | FloatLit | StringLit | KwTrue | KwFalse) => self.bump(),
            Some(LParen) => {
                let cp = self.checkpoint();
                self.bump();
                if self.eat(RParen) {
                    self.in_node_at(cp, ParenExpr, |_| {});
                } else {
                    self.parse_expr(true);
                    if self.eat(Comma) {
                        self.in_node_at(cp, TupleExpr, |p| {
                            p.comma_sep(RParen, |p| {
                                p.parse_expr(true);
                            });
                            p.expect_tok(RParen);
                        });
                    } else {
                        self.in_node_at(cp, ParenExpr, |p| {
                            p.expect_tok(RParen);
                        });
                    }
                }
            }
            Some(LBracket) => self.in_node(ArrayExpr, |p| {
                p.bump();
                if p.eat(DotDot) {
                    let _ = p.eat(Comma);
                    if !p.at(RBracket) {
                        p.err_e0002(
                            "sparse array `..` must be the final entry",
                            "unexpected entry after `..`",
                        );
                        while !p.at(RBracket) && p.current().is_some() {
                            p.bump();
                        }
                    }
                } else if !p.at(RBracket) {
                    let cp = p.checkpoint();
                    p.parse_expr(true);
                    if p.eat(Semi) {
                        p.parse_expr(true);
                    } else if p.at(Colon) {
                        p.in_node_at(cp, ArrayIndexInit, |p| {
                            p.bump();
                            p.parse_expr(true);
                        });
                        let mut saw_dotdot = false;
                        while p.eat(Comma) && !p.at(RBracket) && p.current().is_some() {
                            if p.eat(DotDot) {
                                saw_dotdot = true;
                                let _ = p.eat(Comma);
                                if !p.at(RBracket) {
                                    p.err_e0002(
                                        "sparse array `..` must be the final entry",
                                        "unexpected entry after `..`",
                                    );
                                    while !p.at(RBracket) && p.current().is_some() {
                                        p.bump();
                                    }
                                }
                                break;
                            }
                            let ecp = p.checkpoint();
                            p.parse_expr(true);
                            if p.at(Colon) {
                                p.in_node_at(ecp, ArrayIndexInit, |p| {
                                    p.bump();
                                    p.parse_expr(true);
                                });
                            } else {
                                p.err_e0002_help(
                                    "cannot mix positional and indexed entries in sparse array literal",
                                    "expected `index: value` or `..`",
                                    "use `[0: val, 1: val, ..]` with `index: value` entries",
                                );
                            }
                        }
                        if !saw_dotdot {
                            p.err_e0002_help(
                                "sparse array initializer must end with `, ..`",
                                "expected `, ..` before `]`",
                                "add `, ..` to fill remaining array elements with defaults",
                            );
                        }
                    } else {
                        p.trailing_comma_sep(RBracket, |p| {
                            if p.at(DotDot) {
                                p.bump();
                                p.err_e0002(
                                    "cannot mix positional entries with `..` in array literal",
                                    "unexpected `..` after positional element",
                                );
                                return;
                            }
                            let ecp = p.checkpoint();
                            p.parse_expr(true);
                            if p.at(Colon) {
                                p.in_node_at(ecp, ArrayIndexInit, |p| {
                                    p.bump();
                                    p.parse_expr(true);
                                });
                                p.err_e0002_help(
                                    "cannot mix positional and indexed entries in array literal",
                                    "unexpected `index: value` after positional element",
                                    "use `[0: val, 1: val, ..]` for sparse arrays",
                                );
                            }
                        });
                    }
                }
                p.expect_tok(RBracket);
            }),
            Some(KwIf) => self.parse_if_expr(),
            Some(KwMatch) => self.parse_match_expr(),
            Some(LBrace) => self.parse_block(),
            Some(Ident)
                if (self.at_ident("query") && self.nth_is(1, LParen))
                    || (self.at_ident("single") && self.nth_is(1, LParen))
                    || (self.at_ident("messages") && self.nth_is(1, Lt)) =>
            {
                self.parse_chain_expr();
            }
            Some(Ident) if self.at_ident("in_state") && self.nth_is(1, LParen) => {
                self.in_node(InStateExpr, |p| {
                    p.bump();
                    p.parens(Self::parse_path);
                });
            }
            Some(Ident) if self.at_ident("Some") && self.nth_is(1, LParen) => {
                self.in_node(SomeExpr, |p| {
                    p.bump();
                    p.parens(|p| {
                        p.parse_expr(true);
                    });
                });
            }
            Some(Ident) => {
                self.parse_path();
                *is_path_base = true;
            }
            Some(Amp) => {
                self.err_e0002(
                    "unary `&` is not an expression operator in Kratu",
                    "unexpected `&`",
                );
                return false;
            }
            _ => {
                self.err_e0002("expected expression", "expected expression");
                return false;
            }
        }
        true
    }

    /// Parses `if (let Pattern =)? ExprNoStruct Block (else (IfExpr | Block))?`.
    fn parse_if_expr(&mut self) {
        self.in_node(IfExpr, |p| {
            p.bump(); // if
            if p.eat(KwLet) {
                p.parse_pattern();
                p.expect(Eq, "`=` in `if let`");
            }
            p.parse_expr(false);
            p.parse_block();
            if p.eat(KwElse) {
                if p.at(KwIf) {
                    p.parse_if_expr();
                } else {
                    p.parse_block();
                }
            }
        });
    }

    /// Parses `match ExprNoStruct { (Pattern => (Block | Expr),?)* }`.
    fn parse_match_expr(&mut self) {
        self.in_node(MatchExpr, |p| {
            p.bump(); // match
            p.parse_expr(false);
            p.expect(LBrace, "`{` in `match`");
            while p.current().is_some() && !p.at(RBrace) {
                let mut had_block = false;
                p.in_node(MatchArm, |p| {
                    p.parse_pattern();
                    p.expect(FatArrow, "`=>` in match arm");
                    if p.at(LBrace) {
                        p.parse_block();
                        had_block = true;
                    } else {
                        p.parse_expr(true);
                    }
                });
                if !p.eat(Comma) && !had_block {
                    break;
                }
            }
            p.expect(RBrace, "`}` closing `match`");
        });
    }

    /// Parses an integer, boolean, `Some(pat)`, `None`, `_`, or `Enum::Variant` pattern.
    fn parse_pattern(&mut self) {
        self.in_node(Pattern, |p| {
            if p.eat(Minus) {
                p.expect(IntLit, "integer in pattern");
            } else if p.eat_any(&[IntLit, KwTrue, KwFalse]) {
            } else if p.at_ident("Some") && p.nth_is(1, LParen) {
                p.bump_n(2);
                p.parse_pattern();
                p.expect(RParen, "`)` in `Some(...)` pattern");
            } else if p.at(LParen) {
                p.in_node(TuplePat, |p| {
                    p.delimited(LParen, RParen, Self::parse_pattern);
                });
            } else {
                p.parse_path();
                if p.at(LBrace) {
                    p.in_node(FieldPatList, |p| {
                        p.delimited(LBrace, RBrace, |p| {
                            if p.eat(DotDot) {
                                return;
                            }
                            p.in_node(FieldPat, |p| {
                                p.expect_ident("field name");
                                if p.eat(Colon) {
                                    p.parse_pattern();
                                }
                            });
                        });
                    });
                }
            }
        });
    }

    /// Parses `field: expr` or `field` shorthand entries inside `{ ... }`.
    fn parse_field_init_list(&mut self) {
        self.in_node(FieldInitList, |p| {
            p.comma_sep(RBrace, |p| {
                p.in_node(FieldInit, |p| {
                    p.expect_ident("field name");
                    if p.eat(Colon) {
                        p.parse_expr(true);
                    }
                });
            });
        });
    }

    /// Parses comma-separated argument expressions inside `(...)`.
    fn parse_arg_list(&mut self) {
        self.in_node(ArgList, |p| {
            p.comma_sep(RParen, |p| {
                if p.at(Amp) {
                    p.in_node(RefExpr, |p| {
                        p.bump();
                        let _ = p.eat(KwMut);
                        p.parse_expr(true);
                    });
                } else {
                    p.parse_expr(true);
                }
            });
        });
    }
}

/// Canonical diagnostic label for standard punctuation tokens.
fn token_label(kind: SyntaxKind) -> &'static str {
    match kind {
        LParen => "`(`",
        RParen => "`)`",
        LBrace => "`{`",
        RBrace => "`}`",
        LBracket => "`[`",
        RBracket => "`]`",
        Lt => "`<`",
        Gt => "`>`",
        Pipe => "`|`",
        Comma => "`,`",
        Colon => "`:`",
        Semi => "`;`",
        Amp => "`&`",
        _ => "token",
    }
}

/// Maps Tiers 2–10 binary infix operators to `(left_bp, right_bp)` (left-associative).
fn infix_bp(kind: SyntaxKind) -> Option<(u8, u8)> {
    Some(match kind {
        OrOr => (3, 4),
        AndAnd => (5, 6),
        EqEq | Ne | Lt | Le | Gt | Ge => (7, 8),
        Pipe => (9, 10),
        Caret => (11, 12),
        Amp => (13, 14),
        Shl | Shr => (15, 16),
        Plus | Minus => (17, 18),
        Star | Slash | Percent => (19, 20),
        _ => return None,
    })
}
