//! Semantic analysis, POD layout solver, `fsm` desugaring, and MIR lowering (Phase 1 `kratu-frontend`).

use crate::diagnostic::{Diagnostic, Severity};
use crate::mir::{HostSchema, MirModule};
use crate::syntax::ParseOutput;

/// Analyzes a [`ParseOutput`] against [`HostSchema`] and produces an optimized [`MirModule`].
pub fn analyze(parse: &ParseOutput, _schema: &HostSchema) -> Result<MirModule, Vec<Diagnostic>> {
    if !parse.diagnostics.is_empty() {
        return Err(parse.diagnostics.clone());
    }
    Err(vec![Diagnostic {
        code: "E0405",
        severity: Severity::Error,
        span: 0..0,
        message: "semantic analyzer not yet implemented (Phase 1)".into(),
        label: "pending Phase 1 kratu-frontend".into(),
        secondary: None,
        help: None,
    }])
}
