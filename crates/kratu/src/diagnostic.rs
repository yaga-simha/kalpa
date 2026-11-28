//! Structured compiler diagnostics and pure-Rust Rustc-style snippet rendering.

use core::fmt::Write as _;
use core::ops::Range;

/// Diagnostic severity level.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Severity {
    /// Fatal compilation error (prevents module swap/execution).
    Error,
    /// Non-fatal lint or budget warning.
    Warning,
}

/// Structured compiler diagnostic emitted by `kratu::analyze` and consumed by runtime logs and `kratu-lsp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Diagnostic code (e.g. `"E0205"`, `"W0101"`).
    pub code: &'static str,
    /// Error or warning severity.
    pub severity: Severity,
    /// Primary UTF-8 byte span into the source text.
    pub span: Range<usize>,
    /// Short primary headline message.
    pub message: String,
    /// Inline `^^^^` caret annotation label.
    pub label: String,
    /// Optional secondary span and `----` note label.
    pub secondary: Option<(Range<usize>, String)>,
    /// Optional actionable `= help: ...` fix-it suggestion.
    pub help: Option<String>,
}

impl Diagnostic {
    /// Formats a Rustc-style error or warning with `file:line:col`, captured source line(s),
    /// `^^^^` primary span, optional `----` secondary span, and `= help:` hint.
    pub fn render(&self, file_name: &str, source: &str) -> String {
        let starts = line_starts(source);
        let (p_start, p_end) = normalize_span(source, &self.span);
        let (p_l1, p_c1, _) = byte_to_line_col(source, &starts, p_start);
        let (p_l2, p_c2, _) = byte_to_line_col(source, &starts, p_end);

        let sec_info = self.secondary.as_ref().map(|(sp, msg)| {
            let (s_start, s_end) = normalize_span(source, sp);
            let (s_l1, s_c1, _) = byte_to_line_col(source, &starts, s_start);
            let (s_l2, s_c2, _) = byte_to_line_col(source, &starts, s_end);
            (s_l1, s_c1, s_l2, s_c2, msg.as_str())
        });

        let max_line = sec_info
            .map_or(p_l2, |(_, _, sl2, _, _)| p_l2.max(sl2))
            .max(1);
        let gutter_w = max_line.to_string().len();
        let pad = " ".repeat(gutter_w);
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };

        let mut out = String::new();
        let _ = writeln!(out, "{sev}[{}]: {}", self.code, self.message);
        let _ = writeln!(out, "{pad}--> {file_name}:{p_l1}:{p_c1}");
        let _ = writeln!(out, "{pad} |");

        let same_single_line = matches!(
            sec_info,
            Some((sl1, sc1, sl2, sc2, _))
                if p_l1 == p_l2
                    && sl1 == sl2
                    && sl1 == p_l1
                    && ((sc1 < p_c1 && sc2.max(sc1 + 1) <= p_c1)
                        || (p_c1 < sc1 && p_c2.max(p_c1 + 1) <= sc1))
        );
        if same_single_line && let Some((_, sc1, _, sc2, smsg)) = sec_info {
            let line_str = line_slice(source, &starts, p_l1);
            let _ = writeln!(out, "{p_l1:>gutter_w$} | {line_str}");
            let (sw, pw) = (
                sc2.saturating_sub(sc1).max(1),
                p_c2.saturating_sub(p_c1).max(1),
            );
            if sc2.max(sc1 + 1) <= p_c1 && sc1 < p_c1 {
                let gap = p_c1.saturating_sub(sc1 + sw);
                let _ = writeln!(
                    out,
                    "{pad} | {}{}{}{} {}",
                    " ".repeat(sc1 - 1),
                    "-".repeat(sw),
                    " ".repeat(gap),
                    "^".repeat(pw),
                    self.label
                );
                let _ = writeln!(out, "{pad} | {}|", " ".repeat(sc1 - 1));
                let _ = writeln!(out, "{pad} | {}{smsg}", " ".repeat(sc1 - 1));
            } else {
                let gap = sc1.saturating_sub(p_c1 + pw);
                let _ = writeln!(
                    out,
                    "{pad} | {}{}{}{} {smsg}",
                    " ".repeat(p_c1 - 1),
                    "^".repeat(pw),
                    " ".repeat(gap),
                    "-".repeat(sw),
                );
                let _ = writeln!(out, "{pad} | {}|", " ".repeat(p_c1 - 1));
                let _ = writeln!(out, "{pad} | {}{}", " ".repeat(p_c1 - 1), self.label);
            }
        } else {
            if let Some((sl1, sc1, sl2, sc2, smsg)) = sec_info
                && sl1 < p_l1
            {
                render_span_lines(
                    &mut out,
                    source,
                    &starts,
                    gutter_w,
                    (sl1, sc1, sl2, sc2),
                    '-',
                    smsg,
                );
                if sl2 + 1 < p_l1 {
                    let _ = writeln!(out, "... |");
                }
            }
            render_span_lines(
                &mut out,
                source,
                &starts,
                gutter_w,
                (p_l1, p_c1, p_l2, p_c2),
                '^',
                &self.label,
            );
            if let Some((sl1, sc1, sl2, sc2, smsg)) = sec_info
                && sl1 >= p_l1
            {
                if p_l2 + 1 < sl1 {
                    let _ = writeln!(out, "... |");
                }
                render_span_lines(
                    &mut out,
                    source,
                    &starts,
                    gutter_w,
                    (sl1, sc1, sl2, sc2),
                    '-',
                    smsg,
                );
            }
        }

        let _ = writeln!(out, "{pad} |");
        if let Some(help) = &self.help {
            let _ = writeln!(out, "{pad} = help: {help}");
        }
        out
    }
}

fn render_span_lines(
    out: &mut String,
    source: &str,
    starts: &[usize],
    gutter_w: usize,
    (l1, c1, l2, c2): (usize, usize, usize, usize),
    mark: char,
    label: &str,
) {
    let pad = " ".repeat(gutter_w);
    for ln in l1..=l2 {
        let text = line_slice(source, starts, ln);
        let char_len = text.chars().count();
        let start_col = if ln == l1 { c1 } else { 1 };
        let end_col = if ln == l2 { c2 } else { char_len + 1 };
        let width = end_col.saturating_sub(start_col).max(1);
        let _ = writeln!(out, "{ln:>gutter_w$} | {text}");
        let spaces = " ".repeat(start_col.saturating_sub(1));
        let marks: String = core::iter::repeat_n(mark, width).collect();
        if ln == l2 && !label.is_empty() {
            let _ = writeln!(out, "{pad} | {spaces}{marks} {label}");
        } else {
            let _ = writeln!(out, "{pad} | {spaces}{marks}");
        }
    }
}

fn line_starts(source: &str) -> Vec<usize> {
    let mut starts = vec![0];
    for (idx, b) in source.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    starts
}

fn normalize_span(source: &str, span: &Range<usize>) -> (usize, usize) {
    let start = clamp_char_boundary(source, span.start);
    let end = clamp_char_boundary(source, span.end).max(start);
    (start, end)
}

fn clamp_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn byte_to_line_col(source: &str, starts: &[usize], byte: usize) -> (usize, usize, usize) {
    let line_idx = starts.partition_point(|&s| s <= byte).saturating_sub(1);
    let line_start = starts[line_idx];
    let col = source[line_start..byte].chars().count() + 1;
    (line_idx + 1, col, line_start)
}

fn line_slice<'a>(source: &'a str, starts: &[usize], line_1based: usize) -> &'a str {
    let idx = line_1based.saturating_sub(1);
    let start = *starts.get(idx).unwrap_or(&source.len());
    let end = starts.get(idx + 1).copied().unwrap_or(source.len());
    source[start..end].trim_end_matches(['\n', '\r'])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_primary_caret_and_help() {
        let src = "module test;\nsys f() {\n    while x < 10.0 {\n    }\n}\n";
        let start = src.find("while").unwrap();
        let diag = Diagnostic {
            code: "E0205",
            severity: Severity::Error,
            span: start..start + 5,
            message: "unbounded `while` loop is forbidden in Kratu".into(),
            label: "unbounded loops can freeze a live Bevy frame".into(),
            secondary: None,
            help: Some("use a bounded `for i in 0..N` loop".into()),
        };
        let rendered = diag.render("assets/scripts/cube.kratu", src);
        assert!(rendered.contains("error[E0205]: unbounded `while` loop is forbidden in Kratu"));
        assert!(rendered.contains("--> assets/scripts/cube.kratu:3:5"));
        assert!(rendered.contains("3 |     while x < 10.0 {"));
        assert!(rendered.contains("^^^^^ unbounded loops can freeze a live Bevy frame"));
        assert!(rendered.contains("= help: use a bounded `for i in 0..N` loop"));
    }

    #[test]
    fn renders_same_line_secondary_and_warning() {
        let src = "sys tally(a: &ArenaScore, b: &mut ArenaScore) {}\n";
        let sec_start = src.find("&ArenaScore").unwrap();
        let pri_start = src.find("&mut ArenaScore").unwrap();
        let diag = Diagnostic {
            code: "E0201",
            severity: Severity::Error,
            span: pri_start..pri_start + 15,
            message: "conflicting resource borrow on `ArenaScore`".into(),
            label: "mutable borrow conflicts with earlier borrow".into(),
            secondary: Some((
                sec_start..sec_start + 11,
                "first immutable borrow declared here".into(),
            )),
            help: None,
        };
        let rendered = diag.render("arena.kratu", src);
        assert!(rendered.contains("-----------     ^^^^^^^^^^^^^^^ mutable borrow conflicts"));
        assert!(rendered.contains("first immutable borrow declared here"));

        let warn_diag = Diagnostic {
            code: "W0101",
            severity: Severity::Warning,
            span: 0..3,
            message: "script exceeds 300 lines".into(),
            label: "consider splitting module".into(),
            secondary: None,
            help: None,
        };
        assert!(
            warn_diag
                .render("arena.kratu", src)
                .starts_with("warning[W0101]:")
        );
    }

    #[test]
    fn renders_multiline_and_cross_line_secondary() {
        let src = "let a = 1;\nlet b = foo(\n    bar,\n    baz\n);\n";
        let a_pos = src.find("1").unwrap();
        let foo_pos = src.find("foo").unwrap();
        let baz_end = src.find(");").unwrap() + 1;
        let diag = Diagnostic {
            code: "E0102",
            severity: Severity::Error,
            span: foo_pos..baz_end,
            message: "mismatched types".into(),
            label: "expected `f32`".into(),
            secondary: Some((a_pos..a_pos + 1, "expected due to this".into())),
            help: None,
        };
        let rendered = diag.render("main.kratu", src);
        assert!(rendered.contains("1 | let a = 1;"));
        assert!(rendered.contains("- expected due to this"));
        assert!(rendered.contains("2 | let b = foo("));
        assert!(rendered.contains("4 |     baz"));
        assert!(rendered.contains("^ expected `f32`"));
    }

    #[test]
    fn handles_empty_eof_oob_and_non_char_boundary_spans_safely() {
        let bad_start = 120;
        let empty_diag = Diagnostic {
            code: "E0002",
            severity: Severity::Error,
            span: 50..100,
            message: "unexpected EOF".into(),
            label: "missing `module`".into(),
            secondary: Some((bad_start..20, "bad secondary".into())),
            help: None,
        };
        let empty_rendered = empty_diag.render("empty.kratu", "");
        assert!(empty_rendered.contains("--> empty.kratu:1:1"));
        assert!(empty_rendered.contains("^ missing `module`"));

        let utf8_src = "let s = \"🦀\";\n";
        let crab = utf8_src.find('🦀').unwrap();
        let utf8_diag = Diagnostic {
            code: "E0111",
            severity: Severity::Error,
            span: (crab + 1)..(crab + 3),
            message: "utf8 boundary test".into(),
            label: "here".into(),
            secondary: None,
            help: None,
        };
        let utf8_rendered = utf8_diag.render("u.kratu", utf8_src);
        assert!(utf8_rendered.contains("--> u.kratu:1:10"));
    }
}
