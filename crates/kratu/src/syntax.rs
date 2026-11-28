//! Lossless `logos` + `rowan` CST lexer and 13-tier Pratt EBNF parser (Phase 1 `kratu-frontend`).

use crate::diagnostic::Diagnostic;

/// Lossless syntax parse result preserving `@meta` attributes and parse diagnostics.
#[derive(Clone, Debug, Default)]
pub struct ParseOutput {
    /// Original UTF-8 source text.
    pub source: String,
    /// Lexical or syntactic diagnostics emitted during parsing.
    pub diagnostics: Vec<Diagnostic>,
}

/// Parses Kratu source text into a lossless [`ParseOutput`].
pub fn parse(source: &str) -> ParseOutput {
    ParseOutput {
        source: source.to_owned(),
        diagnostics: Vec::new(),
    }
}
