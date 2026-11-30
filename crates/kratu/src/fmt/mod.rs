#![forbid(unsafe_code)]
//! Rustfmt-style lossless CST formatter for Kratu (`.kratu`) scripts.
//!
//! # Intent
//! Provide a deterministic, idempotent, zero-panic source formatter driven directly by
//! [`crate::parse`]'s lossless `rowan` Concrete Syntax Tree so comments, doc comments, and
//! `@meta(...)` attributes are preserved verbatim while indentation, blank lines, and token
//! spacing are normalized to canonical Kratu style.
//!
//! # How It Delivers
//! 1. Parses the input via [`crate::parse`] and rejects any input containing [`Severity::Error`]
//!    diagnostics.
//! 2. Walks all leaf CST tokens in document order, using each token's parent [`SyntaxKind`] to
//!    disambiguate context-sensitive punctuation (unary vs. binary `-`, generic `<...>` vs.
//!    comparisons, closure `|...|` vs. bitwise `|`, references `&` vs. bitwise `&`, macro `!`).
//! 3. Normalizes indentation (`indent_width` spaces per block/array/continuation level), collapses
//!    consecutive blank lines to at most `max_blank_lines`, strips trailing whitespace, and
//!    ensures a single trailing newline.
//!
//! # Constraints & Order of Operations
//! - **`#![forbid(unsafe_code)]`** and zero non-test panics.
//! - **Syntax-error gate:** Refuses to reformat broken syntax (`Err(parse_errors)`).
//! - **Idempotency:** `format_kratu(&format_kratu(s)?) == Ok(format_kratu(s)?)` for all valid inputs.

use crate::diagnostic::{Diagnostic, Severity};
use crate::syntax::{SyntaxKind, SyntaxNode, SyntaxToken};

/// Configuration options for the Kratu source formatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatConfig {
    /// Number of ASCII spaces per indentation level (default: `4`).
    pub indent_width: usize,
    /// Maximum number of consecutive blank lines preserved between items/statements (default: `1`).
    pub max_blank_lines: usize,
}

impl Default for FormatConfig {
    fn default() -> Self {
        Self {
            indent_width: 4,
            max_blank_lines: 1,
        }
    }
}

/// Formats a Kratu source string using [`FormatConfig::default()`].
///
/// Returns `Err(diagnostics)` if `source` contains any lexical or syntactic errors.
pub fn format_kratu(source: &str) -> Result<String, Vec<Diagnostic>> {
    format_kratu_with_config(source, &FormatConfig::default())
}

/// Formats a Kratu source string using the supplied [`FormatConfig`].
///
/// Returns `Err(diagnostics)` if `source` contains any lexical or syntactic errors.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn format_kratu_with_config(
    source: &str,
    config: &FormatConfig,
) -> Result<String, Vec<Diagnostic>> {
    let parsed = crate::parse(source);
    let errors: Vec<Diagnostic> = parsed
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    if !errors.is_empty() {
        return Err(errors);
    }

    let Some(root) = parsed.root() else {
        return Ok(String::new());
    };

    Ok(format_tree(&root, config))
}

/// Returns `Ok(true)` if `source` is already formatted according to [`FormatConfig::default()`],
/// `Ok(false)` if formatting would change it, or `Err(diagnostics)` on syntax errors.
pub fn check_formatted(source: &str) -> Result<bool, Vec<Diagnostic>> {
    let formatted = format_kratu(source)?;
    Ok(formatted == source)
}

/// Metadata captured for the previous non-whitespace token on the current line.
#[derive(Debug, Clone, Copy)]
struct PrevToken {
    kind: SyntaxKind,
    parent_kind: Option<SyntaxKind>,
    was_closing_closure_pipe: bool,
    was_when_kw: bool,
}

/// Walks the lossless CST and emits canonically formatted Kratu source text.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn format_tree(root: &SyntaxNode, config: &FormatConfig) -> String {
    let mut out = String::with_capacity(usize::from(root.text_range().len()));

    let mut brace_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut paren_depth: usize = 0;
    let mut in_closure_params = false;

    let mut at_file_start = true;
    let mut at_line_start = true;
    let mut pending_newlines: usize = 0;
    let mut prev_on_line: Option<PrevToken> = None;

    for element in root.descendants_with_tokens() {
        let Some(token) = element.into_token() else {
            continue;
        };
        let kind = token.kind();
        let text = token.text();

        if kind == SyntaxKind::Whitespace {
            let nl = text.bytes().filter(|&b| b == b'\n').count();
            if nl > 0 {
                pending_newlines = pending_newlines.saturating_add(nl);
            }
            continue;
        }

        let parent_kind = token.parent().map(|p| p.kind());

        // Emit any pending line breaks before this non-whitespace token.
        if pending_newlines > 0 {
            if !at_file_start {
                let blank_lines = pending_newlines
                    .saturating_sub(1)
                    .min(config.max_blank_lines);
                for _ in 0..=blank_lines {
                    out.push('\n');
                }
            }
            pending_newlines = 0;
            at_line_start = true;
            prev_on_line = None;
        }

        // Decrement closing delimiter depths before computing this line's indentation.
        match kind {
            SyntaxKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            SyntaxKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
            SyntaxKind::RParen => paren_depth = paren_depth.saturating_sub(1),
            _ => {}
        }

        if at_line_start {
            let extra_indent = line_continuation_indent(&token, parent_kind, brace_depth);
            let paren_indent = usize::from(paren_depth > 0);
            let total_levels = brace_depth
                .saturating_add(bracket_depth)
                .saturating_add(paren_indent)
                .saturating_add(extra_indent);
            let spaces = total_levels.saturating_mul(config.indent_width);
            for _ in 0..spaces {
                out.push(' ');
            }
            at_line_start = false;
        } else if let Some(prev) = prev_on_line
            && needs_space(prev, kind, parent_kind, in_closure_params)
        {
            out.push(' ');
        }

        // Emit token text verbatim (preserving comments, strings, literals, @meta).
        out.push_str(text);
        at_file_start = false;

        // Track closure parameter pipes (`|a, b|`) in closures, `spawn_batch`, `.spawn`, and `fsm`.
        let mut was_closing_closure_pipe = false;
        if kind == SyntaxKind::Pipe && is_closure_pipe_ctx(parent_kind) {
            if in_closure_params {
                in_closure_params = false;
                was_closing_closure_pipe = true;
            } else {
                in_closure_params = true;
            }
        }

        // Increment opening delimiter depths after emitting the token.
        match kind {
            SyntaxKind::LBrace => brace_depth = brace_depth.saturating_add(1),
            SyntaxKind::LBracket => bracket_depth = bracket_depth.saturating_add(1),
            SyntaxKind::LParen => paren_depth = paren_depth.saturating_add(1),
            _ => {}
        }

        let was_when_kw = kind == SyntaxKind::Ident
            && text == "when"
            && matches!(
                parent_kind,
                Some(SyntaxKind::SchedMod | SyntaxKind::FsmTransition)
            );
        prev_on_line = Some(PrevToken {
            kind,
            parent_kind,
            was_closing_closure_pipe,
            was_when_kw,
        });
    }

    // Trim any trailing blank lines and ensure a single trailing newline for non-empty files.
    while out.ends_with('\n') || out.ends_with(' ') || out.ends_with('\t') {
        out.pop();
    }
    if !out.is_empty() {
        out.push('\n');
    }

    out
}

/// Computes extra continuation indentation for lines starting with fluent chain dots
/// (`.with<...>()`, `.filter(...)`, `.update(...)`) or multiline `fsm` clauses (`query`, `when`, `do`).
fn line_continuation_indent(
    token: &SyntaxToken,
    parent_kind: Option<SyntaxKind>,
    brace_depth: usize,
) -> usize {
    let kind = token.kind();
    if kind == SyntaxKind::Dot {
        return 1;
    }
    if kind == SyntaxKind::Ident {
        let text = token.text();
        if (text == "when" || text == "do") && parent_kind == Some(SyntaxKind::FsmTransition) {
            return 1;
        }
        if text == "query"
            && matches!(
                parent_kind,
                Some(SyntaxKind::QuerySrc | SyntaxKind::SingleSrc)
            )
            && brace_depth == 0
        {
            return 1;
        }
        if text == "single" && parent_kind == Some(SyntaxKind::SingleSrc) && brace_depth == 0 {
            return 1;
        }
    }
    0
}

/// Returns `true` if `parent_kind` is a generic angle-bracket context (`<T>` rather than `a < b`).
fn is_generic_context(parent_kind: Option<SyntaxKind>) -> bool {
    matches!(
        parent_kind,
        Some(
            SyntaxKind::QueryTerm
                | SyntaxKind::ChainOp
                | SyntaxKind::OptionType
                | SyntaxKind::InlineStrType
                | SyntaxKind::ObsDecl
                | SyntaxKind::RemoveStmt
                | SyntaxKind::RelStmt
                | SyntaxKind::MsgSrc
                | SyntaxKind::Type
        )
    )
}

/// Returns `true` if `kind` is a keyword that takes a space before `(` (e.g. `if (x)`).
fn keyword_spaces_before_lparen(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::KwIf
            | SyntaxKind::KwElse
            | SyntaxKind::KwFor
            | SyntaxKind::KwIn
            | SyntaxKind::KwMatch
            | SyntaxKind::KwReturn
            | SyntaxKind::KwAs
            | SyntaxKind::KwLet
            | SyntaxKind::KwWhile
    )
}

/// Returns `true` if `kind` is a binary, assignment, or arrow operator.
fn is_operator(kind: SyntaxKind) -> bool {
    kind.is_assign_op()
        || matches!(
            kind,
            SyntaxKind::Plus
                | SyntaxKind::Minus
                | SyntaxKind::Star
                | SyntaxKind::Slash
                | SyntaxKind::Percent
                | SyntaxKind::Amp
                | SyntaxKind::Pipe
                | SyntaxKind::Caret
                | SyntaxKind::Shl
                | SyntaxKind::Shr
                | SyntaxKind::EqEq
                | SyntaxKind::Ne
                | SyntaxKind::Lt
                | SyntaxKind::Le
                | SyntaxKind::Gt
                | SyntaxKind::Ge
                | SyntaxKind::AndAnd
                | SyntaxKind::OrOr
                | SyntaxKind::ThinArrow
                | SyntaxKind::FatArrow
        )
}

fn is_closure_pipe_ctx(parent: Option<SyntaxKind>) -> bool {
    matches!(
        parent,
        Some(
            SyntaxKind::Closure
                | SyntaxKind::SpawnBatchStmt
                | SyntaxKind::ChainOp
                | SyntaxKind::FsmTransition
        )
    )
}

/// Determines whether a single ASCII space should be emitted between `prev` and `curr`
/// when both tokens appear on the same line.
fn needs_space(
    prev: PrevToken,
    curr: SyntaxKind,
    curr_parent: Option<SyntaxKind>,
    in_closure_params: bool,
) -> bool {
    // Always separate inline comments from preceding code with a single space.
    if matches!(curr, SyntaxKind::LineComment | SyntaxKind::BlockComment) {
        return true;
    }
    if matches!(
        prev.kind,
        SyntaxKind::LineComment | SyntaxKind::BlockComment
    ) {
        return true;
    }

    // Inside field patterns / spawn / prefab spreads, `..` followed by `}` keeps an inner space (`{ dist, .. }`).
    if prev.kind == SyntaxKind::DotDot
        && curr == SyntaxKind::RBrace
        && matches!(
            prev.parent_kind,
            Some(SyntaxKind::FieldPatList | SyntaxKind::SpawnBody | SyntaxKind::PrefabSpread)
        )
    {
        return true;
    }

    // Never a space immediately after opening parens/brackets or tight prefix/path tokens.
    if matches!(
        prev.kind,
        SyntaxKind::LParen
            | SyntaxKind::LBracket
            | SyntaxKind::Dot
            | SyntaxKind::ColonColon
            | SyntaxKind::DotDot
            | SyntaxKind::DotDotEq
            | SyntaxKind::At
            | SyntaxKind::Question
            | SyntaxKind::Tilde
    ) {
        return false;
    }

    // Never a space immediately before closing parens/brackets or tight punctuation,
    // except before `..` inside a sparse array initializer (`[0: expr, ..]`) or prefab spread (`{ ..Prefab() }`).
    if prev.kind == SyntaxKind::Comma
        && curr == SyntaxKind::DotDot
        && curr_parent == Some(SyntaxKind::ArrayExpr)
    {
        return true;
    }
    if matches!(prev.kind, SyntaxKind::Comma | SyntaxKind::LBrace)
        && curr == SyntaxKind::DotDot
        && matches!(
            curr_parent,
            Some(SyntaxKind::SpawnBody | SyntaxKind::PrefabSpread | SyntaxKind::FieldPatList)
        )
    {
        return true;
    }
    if matches!(
        curr,
        SyntaxKind::RParen
            | SyntaxKind::RBracket
            | SyntaxKind::Comma
            | SyntaxKind::Semi
            | SyntaxKind::Dot
            | SyntaxKind::Colon
            | SyntaxKind::ColonColon
            | SyntaxKind::DotDot
            | SyntaxKind::DotDotEq
    ) {
        return false;
    }

    // Empty braces `{}` have no inner space.
    if prev.kind == SyntaxKind::LBrace && curr == SyntaxKind::RBrace {
        return false;
    }

    // Unary prefix operators (`-x`, `!flag`, `-1` in patterns & `@meta`) have no space after.
    if matches!(prev.kind, SyntaxKind::Minus | SyntaxKind::Bang)
        && matches!(
            prev.parent_kind,
            Some(SyntaxKind::UnaryExpr | SyntaxKind::Pattern | SyntaxKind::MetaVal)
        )
    {
        return false;
    }

    // Reference `&` (`&T`, `&mut T`, `?&T`) has no space after `&`.
    if prev.kind == SyntaxKind::Amp && prev.parent_kind != Some(SyntaxKind::BinaryExpr) {
        return false;
    }

    // Macro bang (`info!(...)`, `warn!(...)`, `assert!(...)`).
    if curr == SyntaxKind::Bang
        && matches!(
            curr_parent,
            Some(SyntaxKind::LogStmt | SyntaxKind::AssertStmt)
        )
    {
        return false;
    }
    if prev.kind == SyntaxKind::Bang
        && matches!(
            prev.parent_kind,
            Some(SyntaxKind::LogStmt | SyntaxKind::AssertStmt)
        )
        && curr == SyntaxKind::LParen
    {
        return false;
    }

    // Generic `<` and `>` in type/query/observer contexts.
    if curr == SyntaxKind::Lt && is_generic_context(curr_parent) {
        return false;
    }
    if prev.kind == SyntaxKind::Lt && is_generic_context(prev.parent_kind) {
        return false;
    }
    if curr == SyntaxKind::Gt && is_generic_context(curr_parent) {
        return false;
    }
    if prev.kind == SyntaxKind::Gt && is_generic_context(prev.parent_kind) {
        return !matches!(curr, SyntaxKind::LParen | SyntaxKind::Gt);
    }

    // Closure parameter delimiters `|a, b| body`.
    if prev.kind == SyntaxKind::Pipe && is_closure_pipe_ctx(prev.parent_kind) {
        // Opening `|` has no space after; closing `|` has a space after.
        return prev.was_closing_closure_pipe;
    }
    if curr == SyntaxKind::Pipe && is_closure_pipe_ctx(curr_parent) {
        // Closing `|` has no space before; opening `|` has a space before unless after `(`/etc.
        return !in_closure_params;
    }

    // Opening `(` attaches tightly to function/macro/declaration names, but spaces after
    // keywords (`if`, `return`), operators (`+`, `=`), commas, colons, and arrows.
    if curr == SyntaxKind::LParen {
        return keyword_spaces_before_lparen(prev.kind)
            || prev.was_when_kw
            || is_operator(prev.kind)
            || matches!(
                prev.kind,
                SyntaxKind::Comma | SyntaxKind::Colon | SyntaxKind::LBrace
            );
    }

    // Opening `[` attaches tightly in indexing expressions (`arr[i]`).
    if curr == SyntaxKind::LBracket && curr_parent == Some(SyntaxKind::IndexExpr) {
        return false;
    }

    // Opening `{` has a space before it unless directly after `{`.
    if curr == SyntaxKind::LBrace {
        return prev.kind != SyntaxKind::LBrace;
    }

    // Everything else (keywords, identifiers, literals, operators, `,`, `:`, `;`, `{`, `}`)
    // gets a single canonical space.
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_messy_module_and_is_idempotent() {
        let messy = "\n\n// header comment\n@meta(title:\"Demo\",pos:[10,20])\nmodule   demo::fmt ;\n\n\n\nextern   resource   FrameTime ;\nconst  K : f32=1.0+2.0*3.0;\n\n/* block /* nested */ comment */\nsys   tick( time : & FrameTime ){\nlet   x = - time.fixed_dt;\nquery( e : Entity , tf : & mut Transform )\n.with<Cube>()\n.filter(| c | c.tf.translation.y<0.0)\n.update(| c | {\nc.tf.translation.y=1.35;\n});\n}\n\nschedule   Update  {  tick  }\n\n\n";

        let formatted = format_kratu(messy).expect("valid kratu should format");
        assert!(formatted.contains("// header comment\n"));
        assert!(formatted.contains("@meta(title: \"Demo\", pos: [10, 20])\n"));
        assert!(formatted.contains("module demo::fmt;\n"));
        assert!(formatted.contains("/* block /* nested */ comment */\n"));
        assert!(formatted.contains("sys tick(time: &FrameTime) {\n"));
        assert!(formatted.contains("    let x = -time.fixed_dt;\n"));
        assert!(formatted.contains("        .with<Cube>()\n"));
        assert!(formatted.contains("        .filter(|c| c.tf.translation.y < 0.0)\n"));
        assert!(formatted.contains("schedule Update { tick }\n"));
        assert!(formatted.ends_with('\n'));
        assert!(!formatted.ends_with("\n\n"));

        // Idempotency
        let second = format_kratu(&formatted).expect("re-format must succeed");
        assert_eq!(formatted, second);
        assert_eq!(check_formatted(&formatted), Ok(true));
        assert_eq!(check_formatted(messy), Ok(false));

        // Zero syntax errors on re-parse
        let reparsed = crate::parse(&formatted);
        assert!(reparsed.diagnostics.is_empty());
    }

    #[test]
    fn rejects_syntax_errors() {
        let broken = "module demo;\nsys broken() {\n    while true { break; }\n}\n";
        let err = format_kratu(broken).expect_err("forbidden while loop must fail formatting");
        assert!(!err.is_empty());
        assert_eq!(err[0].code, "E0205");
    }

    #[test]
    fn respects_custom_format_config() {
        let src = "module demo;\n\n\n\nsys tick {\nlet x = 1;\n}\n";
        let cfg = FormatConfig {
            indent_width: 2,
            max_blank_lines: 2,
        };
        let formatted = format_kratu_with_config(src, &cfg).expect("format with custom config");
        assert_eq!(formatted, "module demo;\n\n\nsys tick {\n  let x = 1;\n}\n");
        let second = format_kratu_with_config(&formatted, &cfg).expect("idempotent custom config");
        assert_eq!(formatted, second);
    }

    #[test]
    fn formats_cube_and_arena_idempotently() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("workspace root");

        for rel in [
            "examples/sandbox/assets/scripts/features/01_ecs_queries.kratu",
            "examples/sandbox/tests/fixtures/arena.kratu",
        ] {
            let path = root.join(rel);
            let src = std::fs::read_to_string(&path).expect("read fixture");
            let once = format_kratu(&src).expect("format fixture");
            let twice = format_kratu(&once).expect("re-format fixture");
            assert_eq!(once, twice, "formatter not idempotent on {rel}");
            let reparsed = crate::parse(&once);
            assert!(
                reparsed.diagnostics.is_empty(),
                "re-parse failed on {rel}: {:?}",
                reparsed.diagnostics
            );
        }
    }

    #[test]
    fn formats_spawn_batch_pattern_neg_meta_neg_and_empty_closure() {
        let src = "@meta(v:-1)\nmodule demo::fmt_p2;\nfn m(x:i32)->i32{\nmatch x{-1=>0,_=>1}\n}\nsys s{\nspawn_batch(0..4,| i |{\n});\nlet _n=query(e:Entity).filter(||true).count();\n}\nschedule Update{s}\n";
        let formatted = format_kratu(src).expect("formats cleanly");
        assert!(formatted.contains("@meta(v: -1)"), "{formatted}");
        assert!(formatted.contains("-1 => 0"), "{formatted}");
        assert!(formatted.contains("spawn_batch(0..4, |i| {"), "{formatted}");
        assert!(formatted.contains(".filter(|| true)"), "{formatted}");
    }

    #[test]
    fn formats_opaque_resource_tagged_variants_fuel_traversal_and_field_pats() {
        let src = "module demo::p2;\nextern opaque resource SpatialWorld;\nextern fn step(w:&mut SpatialWorld);\nenum E{Unit,Hit{dist:f32}}\n@fuel(2048)\nsys tick(w:&mut SpatialWorld){\nstep(&mut w);\nlet _m=match E::Unit{E::Unit=>0.0,E::Hit{dist,..}=>dist};\nlet _n=query(e:Entity)\n.children_of(e)\n.count();\n}\nschedule Update{tick}\n";
        let formatted = format_kratu(src).expect("formats cleanly");
        assert!(
            formatted.contains("extern opaque resource SpatialWorld;\n"),
            "{formatted}"
        );
        assert!(
            formatted.contains("extern fn step(w: &mut SpatialWorld);\n"),
            "{formatted}"
        );
        assert!(formatted.contains("@fuel(2048)\n"), "{formatted}");
        assert!(formatted.contains("step(&mut w);\n"), "{formatted}");
        assert!(
            formatted.contains("E::Hit { dist, .. } => dist"),
            "{formatted}"
        );
        assert!(formatted.contains(".children_of(e)\n"), "{formatted}");
        let twice = format_kratu(&formatted).expect("re-format must succeed");
        assert_eq!(formatted, twice);
    }
}
