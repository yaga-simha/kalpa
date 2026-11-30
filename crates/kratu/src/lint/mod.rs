//! Clippy-style static linter for Kratu (`.kratu`) ECS scripts.
//!
//! # Intent
//! Provide a zero-Bevy, `#![forbid(unsafe_code)]`, panic-free linter that combines Kratu's
//! built-in semantic warnings (`W0101`–`W0104`) with Clippy-style code quality, naming,
//! dead-code, and ECS-ergonomics lints (`W0201`–`W0210`), with configurable `Allow`/`Warn`/`Deny`
//! levels.
//!
//! # How It Delivers
//! [`lint_kratu`] parses the source into a lossless `rowan` CST via [`crate::parse`], runs
//! [`crate::sema::analyze_with_warnings`], executes the `W0201`–`W0210` CST and MIR lint passes,
//! applies [`LintConfig`] overrides (dropping `Allow`ed lints and upgrading `Deny`ed lints to
//! [`Severity::Error`]), and returns a [`LintReport`] with exact error and warning counts.

use std::collections::{BTreeMap, BTreeSet};

use crate::diagnostic::{Diagnostic, Severity};
use crate::mir::{HostSchema, MirModule};
use crate::syntax::{
    SyntaxKind, SyntaxNode, first_child, has_token, path_text, span_of, tokens_non_trivia,
};

/// Effective enforcement level for a Kratu lint rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LintLevel {
    /// Suppress the lint completely.
    Allow,
    /// Emit the lint as a [`Severity::Warning`].
    Warn,
    /// Promote the lint to a fatal [`Severity::Error`].
    Deny,
}

/// Static metadata describing a built-in or Clippy-style Kratu lint rule.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LintRule {
    /// Stable diagnostic code (e.g. `"W0201"`).
    pub code: &'static str,
    /// Human-readable snake_case lint name (e.g. `"naming_convention"`).
    pub name: &'static str,
    /// Default enforcement level when not overridden in [`LintConfig`].
    pub default_level: LintLevel,
    /// Short description displayed by `kratu-lint --list-lints`.
    pub description: &'static str,
}

/// Registry of all built-in semantic warnings (`W0101`–`W0104`) and Clippy-style lints (`W0201`–`W0210`).
pub const ALL_LINTS: &[LintRule] = &[
    LintRule {
        code: "W0101",
        name: "script_length",
        default_level: LintLevel::Warn,
        description: "script exceeds 300 lines; consider splitting into smaller modules",
    },
    LintRule {
        code: "W0102",
        name: "unused_declaration",
        default_level: LintLevel::Warn,
        description: "declared local component, resource, struct, enum, or helper fn is never used",
    },
    LintRule {
        code: "W0103",
        name: "large_inline_array",
        default_level: LintLevel::Warn,
        description: "`spawn { ... }` inside a bounded `for` loop; prefer `spawn_batch(0..N, |i| ...)`",
    },
    LintRule {
        code: "W0104",
        name: "large_component",
        default_level: LintLevel::Warn,
        description: "dense component exceeds 64 bytes (1 cache line); consider `@sparse`",
    },
    LintRule {
        code: "W0105",
        name: "dense_churn",
        default_level: LintLevel::Warn,
        description: "`insert`/`remove` on dense component triggers archetype migration; consider `@sparse`",
    },
    LintRule {
        code: "W0201",
        name: "naming_convention",
        default_level: LintLevel::Warn,
        description: "types should be PascalCase, sys/fn should be snake_case, const should be SCREAMING_SNAKE_CASE",
    },
    LintRule {
        code: "W0202",
        name: "empty_system",
        default_level: LintLevel::Warn,
        description: "`sys` or `on` observer body contains no statements",
    },
    LintRule {
        code: "W0203",
        name: "unscheduled_system",
        default_level: LintLevel::Warn,
        description: "`sys` declared in module is not wired in any `schedule { ... }` block",
    },
    LintRule {
        code: "W0204",
        name: "redundant_par",
        default_level: LintLevel::Warn,
        description: "`@par` attribute on a `sys` that has no parallel query",
    },
    LintRule {
        code: "W0205",
        name: "unused_extern",
        default_level: LintLevel::Warn,
        description: "`extern` component, resource, message, event, or fn is never referenced",
    },
    LintRule {
        code: "W0206",
        name: "boolean_comparison",
        default_level: LintLevel::Warn,
        description: "comparing an expression directly to `true` or `false`",
    },
    LintRule {
        code: "W0207",
        name: "self_comparison",
        default_level: LintLevel::Warn,
        description: "comparing an identical expression to itself",
    },
    LintRule {
        code: "W0208",
        name: "missing_module_header",
        default_level: LintLevel::Warn,
        description: "script omits a `module foo::bar;` header",
    },
    LintRule {
        code: "W0209",
        name: "unnecessary_mut",
        default_level: LintLevel::Warn,
        description: "`let mut` local variable is never mutated",
    },
    LintRule {
        code: "W0210",
        name: "dead_code_after_return",
        default_level: LintLevel::Warn,
        description: "unreachable statement after `return`, `break`, or `continue`",
    },
];

/// Looks up a [`LintRule`] by either its code (case-insensitive, e.g. `"W0201"`) or name (e.g. `"naming_convention"`).
pub fn find_lint_rule(code_or_name: &str) -> Option<&'static LintRule> {
    ALL_LINTS.iter().find(|rule| {
        rule.code.eq_ignore_ascii_case(code_or_name) || rule.name.eq_ignore_ascii_case(code_or_name)
    })
}

/// Configuration controlling per-lint overrides and global `--deny-warnings` promotion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LintConfig {
    /// Per-lint overrides keyed by lint code (e.g. `"W0201"`) or name (e.g. `"naming_convention"`).
    pub overrides: BTreeMap<String, LintLevel>,
    /// When `true`, any remaining [`LintLevel::Warn`] lint is promoted to [`LintLevel::Deny`].
    pub deny_warnings: bool,
}

impl LintConfig {
    /// Marks a lint (by code or name) as [`LintLevel::Allow`].
    pub fn allow(&mut self, lint: impl Into<String>) -> &mut Self {
        let key = normalize_lint_key(&lint.into());
        self.overrides.insert(key, LintLevel::Allow);
        self
    }

    /// Marks a lint (by code or name) as [`LintLevel::Warn`].
    pub fn warn(&mut self, lint: impl Into<String>) -> &mut Self {
        let key = normalize_lint_key(&lint.into());
        self.overrides.insert(key, LintLevel::Warn);
        self
    }

    /// Marks a lint (by code or name) as [`LintLevel::Deny`].
    pub fn deny(&mut self, lint: impl Into<String>) -> &mut Self {
        let key = normalize_lint_key(&lint.into());
        self.overrides.insert(key, LintLevel::Deny);
        self
    }

    /// Resolves the effective [`LintLevel`] for diagnostic `code` after applying overrides and `deny_warnings`.
    pub fn effective_level(&self, code: &str) -> LintLevel {
        let rule = find_lint_rule(code);
        let default = rule.map_or(LintLevel::Warn, |r| r.default_level);

        let override_level = self
            .overrides
            .get(code)
            .copied()
            .or_else(|| {
                let upper = code.to_ascii_uppercase();
                self.overrides.get(&upper).copied()
            })
            .or_else(|| {
                rule.and_then(|r| {
                    self.overrides
                        .get(r.code)
                        .copied()
                        .or_else(|| self.overrides.get(r.name).copied())
                })
            });

        let level = override_level.unwrap_or(default);
        if self.deny_warnings && level == LintLevel::Warn {
            LintLevel::Deny
        } else {
            level
        }
    }
}

/// Normalizes a lint code or name to its canonical code when known.
fn normalize_lint_key(raw: &str) -> String {
    if let Some(rule) = find_lint_rule(raw) {
        rule.code.to_string()
    } else {
        raw.to_string()
    }
}

/// Aggregated result of running [`lint_kratu`] on a single `.kratu` source string.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LintReport {
    /// All surviving diagnostics (errors and non-allowed warnings) in emission order.
    pub diagnostics: Vec<Diagnostic>,
    /// Number of [`Severity::Error`] diagnostics in [`Self::diagnostics`].
    pub error_count: usize,
    /// Number of [`Severity::Warning`] diagnostics in [`Self::diagnostics`].
    pub warning_count: usize,
}

/// Parses, semantically analyzes, and lints a `.kratu` script according to `config`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn lint_kratu(source: &str, schema: &HostSchema, config: &LintConfig) -> LintReport {
    let parsed = crate::parse(source);
    let mut raw_diags: Vec<Diagnostic> = parsed
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Warning)
        .cloned()
        .collect();

    match crate::sema::analyze_with_warnings(&parsed, schema) {
        Ok((mir, sema_warnings)) => {
            raw_diags.extend(sema_warnings);
            if let Some(root) = parsed.root() {
                run_cst_and_mir_lints(&root, &mir, &mut raw_diags);
            }
        }
        Err(errors) => {
            raw_diags.extend(errors);
            if let Some(root) = parsed.root() {
                lint_missing_module_header(&root, &mut raw_diags);
                lint_unused_externs(&root, &mut raw_diags);
            }
        }
    }

    let mut diagnostics = Vec::with_capacity(raw_diags.len());
    let mut error_count = 0usize;
    let mut warning_count = 0usize;

    for mut diag in raw_diags {
        if diag.severity == Severity::Warning {
            match config.effective_level(diag.code) {
                LintLevel::Allow => continue,
                LintLevel::Warn => {}
                LintLevel::Deny => {
                    diag.severity = Severity::Error;
                }
            }
        }
        match diag.severity {
            Severity::Error => error_count += 1,
            Severity::Warning => warning_count += 1,
        }
        diagnostics.push(diag);
    }

    LintReport {
        diagnostics,
        error_count,
        warning_count,
    }
}

/// Runs all `W0201`–`W0210` CST and MIR lint passes on a validated module.
fn run_cst_and_mir_lints(root: &SyntaxNode, mir: &MirModule, out: &mut Vec<Diagnostic>) {
    lint_missing_module_header(root, out);
    lint_naming_convention(root, out);
    lint_empty_systems(root, out);
    lint_unscheduled_systems(root, mir, out);
    lint_redundant_par(root, mir, out);
    lint_unused_externs(root, out);
    lint_binary_exprs_and_blocks(root, out);
}

/// `W0208` (`missing_module_header`): script omits `module foo::bar;`.
fn lint_missing_module_header(root: &SyntaxNode, out: &mut Vec<Diagnostic>) {
    if !has_token(root, SyntaxKind::KwModule) {
        out.push(Diagnostic {
            code: "W0208",
            severity: Severity::Warning,
            span: 0..0,
            message: "script is missing a `module` header".into(),
            label: "add `module <name>;` at the top of the file".into(),
            secondary: None,
            help: Some("declare a module path such as `module game::main;`".into()),
        });
    }
}

/// `W0201` (`naming_convention`): enforces PascalCase, snake_case, and SCREAMING_SNAKE_CASE.
fn lint_naming_convention(root: &SyntaxNode, out: &mut Vec<Diagnostic>) {
    for child in root.children() {
        let kind = child.kind();
        let expected = match kind {
            SyntaxKind::CompDecl
            | SyntaxKind::TagDecl
            | SyntaxKind::ResDecl
            | SyntaxKind::StateDecl
            | SyntaxKind::SubStateDecl
            | SyntaxKind::EnumDecl
            | SyntaxKind::StructDecl
            | SyntaxKind::EventDecl
            | SyntaxKind::MsgDecl
            | SyntaxKind::RelDecl
            | SyntaxKind::FsmDecl
            | SyntaxKind::PrefabDecl => Some(("PascalCase", is_pascal_case as fn(&str) -> bool)),
            SyntaxKind::SysDecl | SyntaxKind::FnDecl => {
                Some(("snake_case", is_snake_case as fn(&str) -> bool))
            }
            SyntaxKind::ConstDecl => Some((
                "SCREAMING_SNAKE_CASE",
                is_screaming_snake_case as fn(&str) -> bool,
            )),
            _ => None,
        };

        let Some((case_label, predicate)) = expected else {
            continue;
        };

        let ident = if kind == SyntaxKind::EventDecl {
            // Skip contextual `entity` keyword before `event` in `entity event Name { ... }`.
            child
                .children_with_tokens()
                .filter_map(|e| e.into_token())
                .skip_while(|t| t.kind() != SyntaxKind::KwEvent)
                .skip(1)
                .find(|t| t.kind() == SyntaxKind::Ident)
        } else if kind == SyntaxKind::PrefabDecl {
            // Skip contextual `prefab` keyword before `Name` in `prefab Name(...) { ... }`.
            child
                .children_with_tokens()
                .filter_map(|e| e.into_token())
                .filter(|t| t.kind() == SyntaxKind::Ident)
                .nth(1)
        } else {
            child
                .children_with_tokens()
                .filter_map(|e| e.into_token())
                .find(|t| t.kind() == SyntaxKind::Ident)
        };
        let Some(ident) = ident else {
            continue;
        };

        let name = ident.text();
        if !predicate(name) {
            let range = ident.text_range();
            let span = usize::from(range.start())..usize::from(range.end());
            out.push(Diagnostic {
                code: "W0201",
                severity: Severity::Warning,
                span,
                message: format!("identifier `{name}` should follow `{case_label}` naming"),
                label: format!("expected `{case_label}`"),
                secondary: None,
                help: Some(format!("rename `{name}` to use `{case_label}`")),
            });
        }
    }
}

/// Returns `true` if `s` follows `PascalCase` (starts with ASCII uppercase, no `_`, not ALLCAPS for len > 2).
fn is_pascal_case(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_uppercase() || s.contains('_') {
        return false;
    }
    s.len() <= 2 || s.chars().any(|c| c.is_ascii_lowercase())
}

/// Returns `true` if `s` follows `snake_case` (non-empty, no ASCII uppercase letters).
fn is_snake_case(s: &str) -> bool {
    !s.is_empty() && !s.chars().any(|c| c.is_ascii_uppercase())
}

/// Returns `true` if `s` follows `SCREAMING_SNAKE_CASE` (non-empty, no ASCII lowercase letters).
fn is_screaming_snake_case(s: &str) -> bool {
    !s.is_empty() && !s.chars().any(|c| c.is_ascii_lowercase())
}

/// `W0202` (`empty_system`): `sys` or `on` body has no statements.
fn lint_empty_systems(root: &SyntaxNode, out: &mut Vec<Diagnostic>) {
    for child in root.children() {
        let label_kind = match child.kind() {
            SyntaxKind::SysDecl => "system",
            SyntaxKind::ObsDecl => "observer",
            _ => continue,
        };
        let Some(block) = first_child(&child, SyntaxKind::Block) else {
            continue;
        };
        if block.children().next().is_none() {
            out.push(Diagnostic {
                code: "W0202",
                severity: Severity::Warning,
                span: span_of(&block),
                message: format!("empty {label_kind} body"),
                label: "body contains no statements".into(),
                secondary: None,
                help: Some(format!(
                    "remove this empty {label_kind} or add statements to its body"
                )),
            });
        }
    }
}

/// `W0203` (`unscheduled_system`): `sys` declared in module is not wired in any `schedule { ... }` block.
fn lint_unscheduled_systems(root: &SyntaxNode, mir: &MirModule, out: &mut Vec<Diagnostic>) {
    let scheduled: BTreeSet<&str> = mir.schedules.iter().map(|s| s.system.as_str()).collect();
    for child in root.children() {
        if child.kind() != SyntaxKind::SysDecl {
            continue;
        }
        let Some(ident) = child
            .children_with_tokens()
            .filter_map(|e| e.into_token())
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            continue;
        };
        let name = ident.text();
        if !scheduled.contains(name) {
            let range = ident.text_range();
            let span = usize::from(range.start())..usize::from(range.end());
            out.push(Diagnostic {
                code: "W0203",
                severity: Severity::Warning,
                span,
                message: format!("system `{name}` is never scheduled"),
                label: "not wired in any `schedule` block".into(),
                secondary: None,
                help: Some(format!(
                    "wire `{name}` in a `schedule Update {{ {name} }}` block or remove it"
                )),
            });
        }
    }
}

/// `W0204` (`redundant_par`): `@par` on a `sys` that has no parallel query (`q.parallel == true`).
fn lint_redundant_par(root: &SyntaxNode, mir: &MirModule, out: &mut Vec<Diagnostic>) {
    for child in root.children() {
        if child.kind() != SyntaxKind::SysDecl {
            continue;
        }
        let par_attr = child.children().find(|c| {
            c.kind() == SyntaxKind::Attr
                && tokens_non_trivia(c)
                    .iter()
                    .any(|t| t.kind() == SyntaxKind::Ident && t.text() == "par")
        });
        let Some(attr) = par_attr else {
            continue;
        };
        let Some(ident) = child
            .children_with_tokens()
            .filter_map(|e| e.into_token())
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            continue;
        };
        let name = ident.text();
        let has_parallel_query = mir
            .systems
            .iter()
            .find(|s| s.name == name)
            .is_some_and(|s| s.queries.iter().any(|q| q.parallel));
        if !has_parallel_query {
            out.push(Diagnostic {
                code: "W0204",
                severity: Severity::Warning,
                span: span_of(&attr),
                message: format!("redundant `@par` on system `{name}`"),
                label: "system has no parallelizable query".into(),
                secondary: None,
                help: Some("remove `@par` or add a parallel `query(...)` chain".into()),
            });
        }
    }
}

/// `W0205` (`unused_extern`): `extern component`/`resource`/`message`/`event`/`fn` declared but never referenced.
fn lint_unused_externs(root: &SyntaxNode, out: &mut Vec<Diagnostic>) {
    struct ExternEntry {
        is_fn: bool,
        has_sep: bool,
        name: String,
        span: std::ops::Range<usize>,
        used: bool,
    }

    let mut decls: Vec<ExternEntry> = Vec::new();
    for child in root.children() {
        if child.kind() != SyntaxKind::ExternDecl {
            continue;
        }
        let is_fn = has_token(&child, SyntaxKind::KwFn);
        let is_tracked_kind = is_fn
            || has_token(&child, SyntaxKind::KwComponent)
            || has_token(&child, SyntaxKind::KwResource)
            || has_token(&child, SyntaxKind::KwMessage)
            || has_token(&child, SyntaxKind::KwEvent);
        if !is_tracked_kind {
            continue;
        }

        if is_fn {
            if let Some(path_node) = first_child(&child, SyntaxKind::Path) {
                let full_path = path_text(&path_node);
                let has_sep = full_path.contains("::");
                decls.push(ExternEntry {
                    is_fn: true,
                    has_sep,
                    name: full_path,
                    span: span_of(&path_node),
                    used: false,
                });
            }
            continue;
        }

        for path_node in child.children().filter(|c| c.kind() == SyntaxKind::Path) {
            let name = path_text(&path_node);
            let has_sep = name.contains("::");
            decls.push(ExternEntry {
                is_fn: false,
                has_sep,
                name,
                span: span_of(&path_node),
                used: false,
            });
        }
    }

    if decls.is_empty() {
        return;
    }

    let mut remaining = decls.len();
    let mut path_buf = String::with_capacity(32);

    'outer: for child in root.children() {
        if child.kind() == SyntaxKind::ExternDecl {
            continue;
        }
        for elem in child.descendants_with_tokens() {
            match elem {
                rowan::NodeOrToken::Token(tok) if tok.kind() == SyntaxKind::Ident => {
                    let txt = tok.text();
                    for d in &mut decls {
                        if !d.used && !d.is_fn && d.name == txt {
                            d.used = true;
                            remaining -= 1;
                            if remaining == 0 {
                                break 'outer;
                            }
                        }
                    }
                }
                rowan::NodeOrToken::Node(node) if node.kind() == SyntaxKind::Path => {
                    let need_sep = decls.iter().any(|d| !d.used && d.has_sep);
                    let need_fn_plain = decls.iter().any(|d| !d.used && d.is_fn && !d.has_sep);
                    if !need_sep && !need_fn_plain {
                        continue;
                    }
                    path_buf.clear();
                    for pe in node.children_with_tokens() {
                        if let Some(tok) = pe.into_token()
                            && !tok.kind().is_trivia()
                        {
                            path_buf.push_str(tok.text());
                        }
                    }
                    for d in &mut decls {
                        if !d.used && d.name == path_buf {
                            d.used = true;
                            remaining -= 1;
                            if remaining == 0 {
                                break 'outer;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for d in decls {
        if d.used {
            continue;
        }
        if d.is_fn {
            out.push(Diagnostic {
                code: "W0205",
                severity: Severity::Warning,
                span: d.span,
                message: format!("unused `extern fn {}`", d.name),
                label: "extern function is never called".into(),
                secondary: None,
                help: Some(format!("remove unused `extern fn {}` declaration", d.name)),
            });
        } else {
            out.push(Diagnostic {
                code: "W0205",
                severity: Severity::Warning,
                span: d.span,
                message: format!("unused `extern` declaration `{}`", d.name),
                label: "never referenced in this module".into(),
                secondary: None,
                help: Some(format!("remove unused `extern` declaration `{}`", d.name)),
            });
        }
    }
}

/// Fused single-pass `W0206` (`boolean_comparison`), `W0207` (`self_comparison`),
/// `W0209` (`unnecessary_mut`), and `W0210` (`dead_code_after_return`).
fn lint_binary_exprs_and_blocks(root: &SyntaxNode, out: &mut Vec<Diagnostic>) {
    let mut lhs = String::new();
    let mut rhs = String::new();
    for node in root.descendants() {
        match node.kind() {
            SyntaxKind::BinaryExpr => lint_single_binary_expr(&node, &mut lhs, &mut rhs, out),
            SyntaxKind::Block => lint_single_block(&node, out),
            _ => {}
        }
    }
}

fn lint_single_binary_expr(
    node: &SyntaxNode,
    lhs: &mut String,
    rhs: &mut String,
    out: &mut Vec<Diagnostic>,
) {
    let op_tok = node
        .children_with_tokens()
        .filter_map(|e| e.into_token())
        .find(|t| {
            matches!(
                t.kind(),
                SyntaxKind::EqEq
                    | SyntaxKind::Ne
                    | SyntaxKind::Lt
                    | SyntaxKind::Le
                    | SyntaxKind::Gt
                    | SyntaxKind::Ge
            )
        });
    let Some(op) = op_tok else {
        return;
    };

    let is_eq_or_ne = matches!(op.kind(), SyntaxKind::EqEq | SyntaxKind::Ne);
    if is_eq_or_ne && (has_token(node, SyntaxKind::KwTrue) || has_token(node, SyntaxKind::KwFalse))
    {
        out.push(Diagnostic {
            code: "W0206",
            severity: Severity::Warning,
            span: span_of(node),
            message: "redundant comparison to boolean literal".into(),
            label: "comparing directly to `true` or `false`".into(),
            secondary: None,
            help: Some("use the boolean expression directly (or negate it with `!`)".into()),
        });
    }

    let op_range = op.text_range();
    lhs.clear();
    rhs.clear();
    let mut after_op = false;
    for elem in node.children_with_tokens() {
        if let rowan::NodeOrToken::Token(ref t) = elem
            && t.text_range() == op_range
        {
            after_op = true;
            continue;
        }
        let target: &mut String = if after_op { rhs } else { lhs };
        match elem {
            rowan::NodeOrToken::Token(t) => {
                if !t.kind().is_trivia() {
                    target.push_str(t.text());
                }
            }
            rowan::NodeOrToken::Node(n) => {
                collect_non_trivia_text(&n, target);
            }
        }
    }

    if !lhs.is_empty() && lhs == rhs {
        out.push(Diagnostic {
            code: "W0207",
            severity: Severity::Warning,
            span: span_of(node),
            message: format!("self-comparison `{lhs} {} {rhs}`", op.text()),
            label: "both sides of comparison are identical".into(),
            secondary: None,
            help: Some("check whether one side was meant to be a different variable".into()),
        });
    }
}

/// Appends all non-trivia token text under `node` into `out`.
fn collect_non_trivia_text(node: &SyntaxNode, out: &mut String) {
    for elem in node.descendants_with_tokens() {
        if let rowan::NodeOrToken::Token(t) = elem
            && !t.kind().is_trivia()
        {
            out.push_str(t.text());
        }
    }
}

/// `W0209` (`unnecessary_mut`) and `W0210` (`dead_code_after_return`) for a single `Block`.
fn lint_single_block(block: &SyntaxNode, out: &mut Vec<Diagnostic>) {
    let mut terminated = false;
    let mut reported_dead = false;
    let mut has_let_mut = false;

    for stmt in block.children() {
        if terminated && !reported_dead {
            out.push(Diagnostic {
                code: "W0210",
                severity: Severity::Warning,
                span: span_of(&stmt),
                message: "unreachable statement after control-flow terminator".into(),
                label: "dead code".into(),
                secondary: None,
                help: Some(
                    "remove unreachable statements after `return`, `break`, or `continue`".into(),
                ),
            });
            reported_dead = true;
        }
        match stmt.kind() {
            SyntaxKind::ReturnStmt | SyntaxKind::BreakStmt | SyntaxKind::ContinueStmt => {
                terminated = true;
            }
            SyntaxKind::LetStmt if has_token(&stmt, SyntaxKind::KwMut) => {
                has_let_mut = true;
            }
            _ => {}
        }
    }

    if !has_let_mut {
        return;
    }

    let stmts: Vec<SyntaxNode> = block.children().collect();
    // W0209: unnecessary `let mut`.
    for (idx, stmt) in stmts.iter().enumerate() {
        if stmt.kind() != SyntaxKind::LetStmt || !has_token(stmt, SyntaxKind::KwMut) {
            continue;
        }
        let bound_names: Vec<String> = if let Some(pat) = first_child(stmt, SyntaxKind::Pattern) {
            collect_let_pattern_idents(&pat)
        } else {
            stmt.children_with_tokens()
                .filter_map(|e| e.into_token())
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| vec![t.text().to_owned()])
                .unwrap_or_default()
        };
        let Some(primary_name) = bound_names.first() else {
            continue;
        };
        let mutated = bound_names.iter().any(|var_name| {
            stmts[idx + 1..]
                .iter()
                .any(|later| node_mutates_var(later, var_name))
        });
        if !mutated {
            let mut_span = stmt
                .children_with_tokens()
                .filter_map(|e| e.into_token())
                .find(|t| t.kind() == SyntaxKind::KwMut)
                .map_or_else(
                    || span_of(stmt),
                    |t| {
                        let r = t.text_range();
                        usize::from(r.start())..usize::from(r.end())
                    },
                );
            let label_vars = if bound_names.len() == 1 {
                primary_name.clone()
            } else {
                format!("({})", bound_names.join(", "))
            };
            out.push(Diagnostic {
                code: "W0209",
                severity: Severity::Warning,
                span: mut_span,
                message: format!("variable `{label_vars}` does not need to be mutable"),
                label: "never mutated".into(),
                secondary: None,
                help: Some(format!("remove `mut` from `let mut {label_vars}`")),
            });
        }
    }
}

/// Collects bound identifier names inside a `LetStmt`'s `Pattern` (skipping `_` and enum paths).
fn collect_let_pattern_idents(pat: &SyntaxNode) -> Vec<String> {
    let mut out = Vec::new();
    for elem in pat.descendants_with_tokens() {
        let rowan::NodeOrToken::Token(t) = elem else {
            continue;
        };
        if t.kind() != SyntaxKind::Ident {
            continue;
        }
        let text = t.text();
        if matches!(text, "_" | "Some" | "None" | "true" | "false") {
            continue;
        }
        if t.parent().is_some_and(|p| {
            p.kind() == SyntaxKind::Path
                && p.children_with_tokens()
                    .any(|c| c.kind() == SyntaxKind::ColonColon)
        }) {
            continue;
        }
        if t.parent().is_some_and(|p| {
            p.kind() == SyntaxKind::FieldPat
                && p.children_with_tokens()
                    .any(|c| c.kind() == SyntaxKind::Colon)
        }) {
            continue;
        }
        out.push(text.to_owned());
    }
    out
}

/// Returns `true` if `node` (or any descendant) assigns to `var_name` (including field/index targets).
fn node_mutates_var(node: &SyntaxNode, var_name: &str) -> bool {
    for desc in node.descendants() {
        if desc.kind() != SyntaxKind::AssignOrExprStmt {
            continue;
        }
        let has_assign = desc
            .children_with_tokens()
            .filter_map(|e| e.into_token())
            .any(|t| t.kind().is_assign_op());
        if !has_assign {
            continue;
        }
        // The first identifier on the LHS of an assignment statement is the mutated root variable.
        let first_lhs_ident = desc
            .descendants_with_tokens()
            .filter_map(|e| e.into_token())
            .find(|t| !t.kind().is_trivia());
        if let Some(tok) = first_lhs_ident
            && tok.kind() == SyntaxKind::Ident
            && tok.text() == var_name
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lint_config_overrides_and_deny_warnings() {
        let mut cfg = LintConfig::default();
        assert_eq!(cfg.effective_level("W0201"), LintLevel::Warn);
        cfg.allow("naming_convention");
        assert_eq!(cfg.effective_level("W0201"), LintLevel::Allow);
        cfg.deny("W0202");
        assert_eq!(cfg.effective_level("W0202"), LintLevel::Deny);
        cfg.deny_warnings = true;
        assert_eq!(cfg.effective_level("W0201"), LintLevel::Allow);
        assert_eq!(cfg.effective_level("W0203"), LintLevel::Deny);
    }

    #[test]
    fn clean_script_has_zero_diagnostics() {
        let src = "\
module demo::clean;

component Vel { v: f32 = 1.0 }

sys tick {
    query(v: &Vel).count();
}

schedule Update { tick }
";
        let report = lint_kratu(src, &HostSchema::default(), &LintConfig::default());
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
        assert!(report.diagnostics.is_empty());
    }

    #[test]
    fn lints_w0103_desc_and_unused_extern_entity_event_and_comma_list() {
        let w0103 = find_lint_rule("W0103").unwrap();
        assert!(w0103.description.contains("spawn"), "{}", w0103.description);

        let mut schema = HostSchema::standard();
        schema.events.push(crate::mir::HostTypeSchema {
            name: "HitEv".into(),
            size: 0,
            align: 1,
            schema_hash: 0,
            readonly: true,
            fields: Vec::new(),
            default_bytes: Vec::new(),
            ..crate::mir::HostTypeSchema::default()
        });
        let src = "\
module demo::ext_lint;
extern entity event HitEv;
extern component Transform, GlobalTransform;
sys s { let _ = query(t: &Transform).count(); }
schedule Update { s }
";
        let report = lint_kratu(src, &schema, &LintConfig::default());
        let w0205_msgs: Vec<&str> = report
            .diagnostics
            .iter()
            .filter(|d| d.code == "W0205")
            .map(|d| d.message.as_str())
            .collect();
        assert!(
            w0205_msgs.iter().any(|m| m.contains("HitEv")),
            "{w0205_msgs:?}"
        );
        assert!(
            w0205_msgs.iter().any(|m| m.contains("GlobalTransform")),
            "{w0205_msgs:?}"
        );
        assert!(
            !w0205_msgs.iter().any(|m| m.contains("`entity`")),
            "{w0205_msgs:?}"
        );
        assert!(
            !w0205_msgs.iter().any(|m| m.contains("`Transform`")),
            "{w0205_msgs:?}"
        );
    }

    #[test]
    fn exposes_w0105_and_extracts_field_pat_bindings_cleanly() {
        let w0105 = find_lint_rule("W0105").expect("W0105 must be registered");
        assert_eq!(w0105.name, "dense_churn");
        assert!(
            w0105.description.contains("@sparse"),
            "{}",
            w0105.description
        );

        let src = "module l;\nsys s { if let E::Hit { dist: d, keep } = v {} }\n";
        let parsed = crate::parse(src);
        let root = parsed.root().unwrap();
        let pat = root
            .descendants()
            .find(|n| n.kind() == SyntaxKind::Pattern)
            .expect("pattern node");
        let idents = collect_let_pattern_idents(&pat);
        assert_eq!(idents, vec!["d".to_owned(), "keep".to_owned()]);
    }
}
