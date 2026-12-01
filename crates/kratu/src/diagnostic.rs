//! Structured compiler diagnostics and pure-Rust Rustc-style snippet rendering.
//!
//! # Intent
//! Provide a single, panic-free [`Diagnostic`] representation shared by the lexer, parser,
//! semantic analyzer, MIR passes, `kalpa_runtime` live-reload logs, and `kratu_lsp`—with zero
//! heavyweight formatting dependencies.
//!
//! # How It Delivers
//! `kratu` already holds the raw UTF-8 `source: &str` and lossless `rowan` byte spans.
//! Rendering directly with [`core::fmt::Write`] avoids pulling diagnostic crates (`ariadne`,
//! `miette`, `annotate-snippets`) into compile times while producing Rustc-style underlined
//! snippets:
//!
//! 1. `LineIndex::new` scans `source` once for `b'\n'` bytes, storing the byte offset where
//!    each 1-based line begins (`starts[0] == 0`).
//! 2. `LineIndex::resolve` clamps out-of-bounds offsets to `source.len()` and walks back to
//!    the nearest UTF-8 character boundary (`is_char_boundary`), guaranteeing panics are
//!    impossible even on malformed, inverted, or EOF spans.
//! 3. `LineIndex::byte_to_line_col` binary-searches `starts` (`partition_point`) to find the
//!    1-based line number, then counts Unicode scalar values (`chars().count() + 1`) from the
//!    start of that line to produce a 1-based visual column.
//!
//! # Constraints & Order of Operations
//! - **Panic-free span clamping:** [`Diagnostic::render`] must never slice mid-codepoint or
//!   beyond `source.len()`, even if a caller constructs a synthetic or out-of-bounds span.
//! - **Two-span layout selection:** Disjoint spans on the same single line merge onto one
//!   source line (`render_same_line_pair`); spans on different lines render in ascending
//!   line order with `... |` elision when non-adjacent.
//!
//! # Outcomes
//! ```text
//! error[E0201]: conflicting resource borrow on `ArenaScore`
//!  --> arena.kratu:1:27
//!   |
//! 1 | sys tally(a: &ArenaScore, b: &mut ArenaScore) {}
//!   |              -----------     ^^^^^^^^^^^^^^^ mutable borrow conflicts with earlier borrow
//!   |              |
//!   |              first immutable borrow declared here
//!   |
//!   = help: merge both parameters into a single `score: &mut ArenaScore` parameter
//! ```
//! Primary spans are underlined with `^`, optional secondary spans with `-`, and optional
//! fix-it hints appear after `= help:`.
//!
//! # Example
//! ```
//! use kratu::{Diagnostic, Severity};
//!
//! let src = "module demo;\nsys f() { while true {} }\n";
//! let pos = src.find("while").unwrap_or(0);
//! let diag = Diagnostic {
//!     code: "E0205",
//!     severity: Severity::Error,
//!     span: pos..pos + 5,
//!     message: "unbounded `while` loop is forbidden in Kratu".into(),
//!     label: "unbounded loops can freeze a live Bevy frame".into(),
//!     secondary: None,
//!     help: Some("use a bounded `for i in 0..N` loop".into()),
//! };
//! let rendered = diag.render("demo.kratu", src);
//! assert!(rendered.contains("--> demo.kratu:2:11"));
//! ```

use core::fmt::Write as _;
use core::ops::Range;

/// Severity level of a compiler [`Diagnostic`].
///
/// # Intent
/// Distinguish fatal mistakes that must abort hot-reload module swaps from non-fatal lints
/// that guide authors toward cache-friendly ECS patterns.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Severity {
    /// Fatal compilation error (prevents module swap/execution; live hot-reload rolls back).
    Error,
    /// Non-fatal advisory lint or budget warning (e.g. `W0102` unused declaration, `W0104` >64 B component).
    Warning,
}

/// Structured compiler diagnostic emitted by [`crate::parse`] / [`crate::analyze`] and consumed
/// by runtime logs and `kratu_lsp`.
///
/// # Intent
/// Keep raw byte spans, diagnostic codes, labels, secondary conflict spans, and fix-it hints
/// structured so terminals render Rustc-style snippets while LSP maps the exact same spans to
/// editor squiggles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Stable diagnostic code from `KRATU_SPEC.md §7.5` (e.g. `"E0205"`, `"W0104"`).
    pub code: &'static str,
    /// Error or warning severity.
    pub severity: Severity,
    /// Primary UTF-8 byte span into the source text.
    pub span: Range<usize>,
    /// Short primary headline message printed on the `error[EXXXX]: ...` header line.
    pub message: String,
    /// Inline `^^^^` caret annotation label printed beneath the primary span.
    pub label: String,
    /// Optional secondary byte span and `----` note label explaining a related location.
    pub secondary: Option<(Range<usize>, String)>,
    /// Optional actionable `= help: ...` fix-it suggestion printed in the footer.
    pub help: Option<String>,
}

impl Diagnostic {
    /// Formats a Rustc-style error or warning with `file:line:col`, captured source line(s),
    /// `^^^^` primary span, optional `----` secondary span, and optional `= help:` hint.
    ///
    /// # How It Delivers
    /// Builds a `LineIndex` for `source`, clamps and resolves `self.span` (and optional
    /// `self.secondary`), computes the line-number gutter width, then dispatches to either
    /// single-line paired rendering or multi-line span rendering.
    ///
    /// # Constraints & Order of Operations
    /// Out-of-bounds, inverted (`start > end`), empty, or mid-UTF-8-codepoint spans are clamped
    /// safely via `clamp_char_boundary` rather than panicking.
    ///
    /// # Outcomes
    /// Returns a human-readable multi-line diagnostic string ending with a newline.
    pub fn render(&self, file_name: &str, source: &str) -> String {
        let index = LineIndex::new(source);
        let primary = index.resolve(&self.span);
        let secondary = self
            .secondary
            .as_ref()
            .map(|(sp, msg)| (index.resolve(sp), msg.as_str()));

        // Size the line-number gutter to fit the largest displayed line number.
        let max_line = secondary
            .map_or(primary.end_line, |(sec, _)| {
                primary.end_line.max(sec.end_line)
            })
            .max(1);
        let gutter_w = max_line.to_string().len();
        let pad = " ".repeat(gutter_w);
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };

        let mut out = String::new();
        let _ = writeln!(out, "{sev}[{}]: {}", self.code, self.message);
        let _ = writeln!(
            out,
            "{pad}--> {file_name}:{}:{}",
            primary.start_line, primary.start_col
        );
        let _ = writeln!(out, "{pad} |");

        match secondary {
            // Fast, compact layout when primary and secondary sit side-by-side on one line
            // without overlapping (e.g. two conflicting parameters in a `sys(...)` header).
            Some((sec, smsg)) if primary.is_disjoint_same_line(sec) => {
                render_same_line_pair(
                    &mut out,
                    &index,
                    gutter_w,
                    &pad,
                    (primary, self.label.as_str()),
                    (sec, smsg),
                );
            }
            // Secondary starts on an earlier line: display secondary first, then primary.
            Some((sec, smsg)) if sec.start_line < primary.start_line => {
                render_span_lines(&mut out, &index, gutter_w, &pad, sec, '-', smsg);
                if sec.end_line + 1 < primary.start_line {
                    let _ = writeln!(out, "... |");
                }
                render_span_lines(&mut out, &index, gutter_w, &pad, primary, '^', &self.label);
            }
            // Primary only, or secondary starts on the same/later line: display primary first.
            other => {
                render_span_lines(&mut out, &index, gutter_w, &pad, primary, '^', &self.label);
                if let Some((sec, smsg)) = other {
                    if primary.end_line + 1 < sec.start_line {
                        let _ = writeln!(out, "... |");
                    }
                    render_span_lines(&mut out, &index, gutter_w, &pad, sec, '-', smsg);
                }
            }
        }

        let _ = writeln!(out, "{pad} |");
        if let Some(help) = &self.help {
            let _ = writeln!(out, "{pad} = help: {help}");
        }
        out
    }
}

/// 1-based line and column bounds resolved from a UTF-8 byte range.
#[derive(Copy, Clone, Debug)]
struct ResolvedSpan {
    /// 1-based line number of the span's start byte.
    start_line: usize,
    /// 1-based Unicode scalar column of the span's start byte.
    start_col: usize,
    /// 1-based line number of the span's end byte.
    end_line: usize,
    /// 1-based Unicode scalar column of the span's end byte.
    end_col: usize,
}

impl ResolvedSpan {
    /// Width of a single-line highlight in Unicode scalar columns (always at least 1 caret).
    fn single_line_width(self) -> usize {
        self.end_col.saturating_sub(self.start_col).max(1)
    }

    /// Returns `true` if `self` ends at or before `other` starts on the same single line.
    fn is_strictly_before_on_line(self, other: Self) -> bool {
        self.start_line == self.end_line
            && other.start_line == other.end_line
            && self.start_line == other.start_line
            && self.start_col < other.start_col
            && self.start_col + self.single_line_width() <= other.start_col
    }

    /// Returns `true` if both spans live on the same single line and do not overlap visually.
    fn is_disjoint_same_line(self, other: Self) -> bool {
        self.is_strictly_before_on_line(other) || other.is_strictly_before_on_line(self)
    }
}

/// Precomputed newline byte-offset index for `O(log lines)` byte-to-line/column lookup.
struct LineIndex<'a> {
    /// Full source string slice.
    source: &'a str,
    /// Byte offsets where each 1-based line starts (`starts[0] == 0`).
    starts: Vec<usize>,
}

impl<'a> LineIndex<'a> {
    /// Scans `source` once to record the starting byte offset of every line.
    fn new(source: &'a str) -> Self {
        let starts = core::iter::once(0)
            .chain(
                source
                    .bytes()
                    .enumerate()
                    .filter_map(|(idx, b)| (b == b'\n').then_some(idx + 1)),
            )
            .collect();
        Self { source, starts }
    }

    /// Clamps `span` onto valid UTF-8 boundaries and resolves both endpoints to 1-based line/col.
    fn resolve(&self, span: &Range<usize>) -> ResolvedSpan {
        let start = clamp_char_boundary(self.source, span.start);
        let end = clamp_char_boundary(self.source, span.end).max(start);
        let (start_line, start_col) = self.byte_to_line_col(start);
        let (end_line, end_col) = self.byte_to_line_col(end);
        ResolvedSpan {
            start_line,
            start_col,
            end_line,
            end_col,
        }
    }

    /// Maps a clamped UTF-8 byte offset to a 1-based `(line, column)` pair.
    fn byte_to_line_col(&self, byte: usize) -> (usize, usize) {
        // `partition_point` finds the first line starting strictly after `byte`;
        // stepping back by 1 lands on the line containing `byte`.
        let line_idx = self
            .starts
            .partition_point(|&s| s <= byte)
            .saturating_sub(1);
        let line_start = self.starts.get(line_idx).copied().unwrap_or(0);
        let prefix = self.source.get(line_start..byte).unwrap_or("");
        (line_idx + 1, prefix.chars().count() + 1)
    }

    /// Returns the text of 1-based `line` without its trailing `\n` or `\r\n`.
    fn line_str(&self, line_1based: usize) -> &'a str {
        let idx = line_1based.saturating_sub(1);
        let start = self.starts.get(idx).copied().unwrap_or(self.source.len());
        let end = self
            .starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.source.len());
        self.source
            .get(start..end)
            .unwrap_or("")
            .trim_end_matches(['\n', '\r'])
    }
}

/// Renders two non-overlapping spans on the same source line, placing the rightmost label inline
/// and connecting the leftmost label below via a vertical `|` drop bar.
fn render_same_line_pair(
    out: &mut String,
    index: &LineIndex<'_>,
    gutter_w: usize,
    pad: &str,
    (primary, pri_label): (ResolvedSpan, &str),
    (secondary, sec_label): (ResolvedSpan, &str),
) {
    let ((left, l_mark, l_msg), (right, r_mark, r_msg)) =
        if secondary.is_strictly_before_on_line(primary) {
            ((secondary, '-', sec_label), (primary, '^', pri_label))
        } else {
            ((primary, '^', pri_label), (secondary, '-', sec_label))
        };

    let lw = left.single_line_width();
    let rw = right.single_line_width();
    let indent = " ".repeat(left.start_col.saturating_sub(1));
    let gap = " ".repeat(right.start_col.saturating_sub(left.start_col + lw));
    let l_marks: String = core::iter::repeat_n(l_mark, lw).collect();
    let r_marks: String = core::iter::repeat_n(r_mark, rw).collect();

    let line_str = index.line_str(primary.start_line);
    let _ = writeln!(out, "{:>gutter_w$} | {line_str}", primary.start_line);
    let _ = writeln!(out, "{pad} | {indent}{l_marks}{gap}{r_marks} {r_msg}");
    let _ = writeln!(out, "{pad} | {indent}|");
    let _ = writeln!(out, "{pad} | {indent}{l_msg}");
}

/// Renders one (possibly multi-line) span, attaching `label` to its final underlined line.
fn render_span_lines(
    out: &mut String,
    index: &LineIndex<'_>,
    gutter_w: usize,
    pad: &str,
    span: ResolvedSpan,
    mark: char,
    label: &str,
) {
    for ln in span.start_line..=span.end_line {
        let text = index.line_str(ln);
        let start_col = if ln == span.start_line {
            span.start_col
        } else {
            1
        };
        let end_col = if ln == span.end_line {
            span.end_col
        } else {
            text.chars().count() + 1
        };
        let width = end_col.saturating_sub(start_col).max(1);
        let spaces = " ".repeat(start_col.saturating_sub(1));
        let marks: String = core::iter::repeat_n(mark, width).collect();

        let _ = writeln!(out, "{ln:>gutter_w$} | {text}");
        if ln == span.end_line && !label.is_empty() {
            let _ = writeln!(out, "{pad} | {spaces}{marks} {label}");
        } else {
            let _ = writeln!(out, "{pad} | {spaces}{marks}");
        }
    }
}

/// Clamps `idx` to `s.len()` and walks left until it lands on a valid UTF-8 char boundary.
fn clamp_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to build a single-span diagnostic concisely in unit tests.
    fn make_diag(
        code: &'static str,
        severity: Severity,
        span: Range<usize>,
        message: &str,
        label: &str,
    ) -> Diagnostic {
        Diagnostic {
            code,
            severity,
            span,
            message: message.into(),
            label: label.into(),
            secondary: None,
            help: None,
        }
    }

    #[test]
    fn renders_primary_caret_and_help() {
        let src = "module test;\nsys f() {\n    while x < 10.0 {\n    }\n}\n";
        let start = src.find("while").unwrap();
        let mut diag = make_diag(
            "E0205",
            Severity::Error,
            start..start + 5,
            "unbounded `while` loop is forbidden in Kratu",
            "unbounded loops can freeze a live Bevy frame",
        );
        diag.help = Some("use a bounded `for i in 0..N` loop".into());

        let rendered = diag.render("assets/scripts/features/01_ecs_queries.kratu", src);
        assert!(rendered.contains("error[E0205]: unbounded `while` loop is forbidden in Kratu"));
        assert!(rendered.contains("--> assets/scripts/features/01_ecs_queries.kratu:3:5"));
        assert!(rendered.contains("3 |     while x < 10.0 {"));
        assert!(rendered.contains("^^^^^ unbounded loops can freeze a live Bevy frame"));
        assert!(rendered.contains("= help: use a bounded `for i in 0..N` loop"));
    }

    #[test]
    fn renders_same_line_secondary_and_warning() {
        let src = "sys tally(a: &ArenaScore, b: &mut ArenaScore) {}\n";
        let sec_start = src.find("&ArenaScore").unwrap();
        let pri_start = src.find("&mut ArenaScore").unwrap();
        let mut diag = make_diag(
            "E0201",
            Severity::Error,
            pri_start..pri_start + 15,
            "conflicting resource borrow on `ArenaScore`",
            "mutable borrow conflicts with earlier borrow",
        );
        diag.secondary = Some((
            sec_start..sec_start + 11,
            "first immutable borrow declared here".into(),
        ));

        let rendered = diag.render("arena.kratu", src);
        assert!(rendered.contains("-----------     ^^^^^^^^^^^^^^^ mutable borrow conflicts"));
        assert!(rendered.contains("first immutable borrow declared here"));

        let warn_diag = make_diag(
            "W0104",
            Severity::Warning,
            0..3,
            "dense component exceeds 64-byte cache-line budget",
            "consider splitting cold fields",
        );
        assert!(
            warn_diag
                .render("arena.kratu", src)
                .starts_with("warning[W0104]:")
        );
    }

    #[test]
    fn renders_multiline_and_cross_line_secondary() {
        let src = "let a = 1;\nlet b = foo(\n    bar,\n    baz\n);\n";
        let a_pos = src.find("1").unwrap();
        let foo_pos = src.find("foo").unwrap();
        let baz_end = src.find(");").unwrap() + 1;
        let mut diag = make_diag(
            "E0102",
            Severity::Error,
            foo_pos..baz_end,
            "mismatched types",
            "expected `f32`",
        );
        diag.secondary = Some((a_pos..a_pos + 1, "expected due to this".into()));

        let rendered = diag.render("main.kratu", src);
        assert!(rendered.contains("1 | let a = 1;"));
        assert!(rendered.contains("- expected due to this"));
        assert!(rendered.contains("2 | let b = foo("));
        assert!(rendered.contains("4 |     baz"));
        assert!(rendered.contains("^ expected `f32`"));
    }

    #[test]
    fn handles_empty_eof_oob_and_non_char_boundary_spans_safely() {
        // Out-of-bounds and inverted spans against empty source must clamp to 1:1 safely.
        let mut empty_diag = make_diag(
            "E0002",
            Severity::Error,
            50..100,
            "unexpected EOF",
            "missing `module`",
        );
        let bad_start = 120;
        empty_diag.secondary = Some((bad_start..20, "bad secondary".into()));
        let empty_rendered = empty_diag.render("empty.kratu", "");
        assert!(empty_rendered.contains("--> empty.kratu:1:1"));
        assert!(empty_rendered.contains("^ missing `module`"));

        // Spans pointing inside a 4-byte UTF-8 emoji must snap back to the emoji's start column.
        let utf8_src = "let s = \"🦀\";\n";
        let crab = utf8_src.find('🦀').unwrap();
        let utf8_diag = make_diag(
            "E0111",
            Severity::Error,
            (crab + 1)..(crab + 3),
            "utf8 boundary test",
            "here",
        );
        let utf8_rendered = utf8_diag.render("u.kratu", utf8_src);
        assert!(utf8_rendered.contains("--> u.kratu:1:10"));
    }
}
