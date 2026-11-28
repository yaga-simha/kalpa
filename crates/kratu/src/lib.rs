#![forbid(unsafe_code)]
//! Kratu v0.1 declarative Bevy-ECS compiler (`cranelift-jit` + standalone Bevy Rust transpiler).
//!
//! Invariants: `#![forbid(unsafe_code)]` and ZERO `bevy*` dependencies.
//! See `KRATU_SPEC.md` and `CONTRACTS.md` for full language and API contracts.

pub mod diagnostic;
pub mod jit;
pub mod mir;
pub mod sema;
pub mod syntax;

pub use diagnostic::{Diagnostic, Severity};
pub use jit::{CompiledKratuModule, KratuError, KratuModuleMeta};
pub use mir::{HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirModule};
pub use syntax::ParseOutput;

/// Parses a Kratu source string into a lossless CST [`ParseOutput`].
pub fn parse(source: &str) -> ParseOutput {
    syntax::parse(source)
}

/// Semantically analyzes a [`ParseOutput`] against [`HostSchema`] and runs the 4 ECS MIR passes.
pub fn analyze(parse: &ParseOutput, schema: &HostSchema) -> Result<MirModule, Vec<Diagnostic>> {
    sema::analyze(parse, schema)
}

/// Compiles an analyzed [`MirModule`] to in-memory machine code via `cranelift-jit`.
pub fn compile_jit(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
) -> Result<CompiledKratuModule, KratuError> {
    jit::compile_jit(mir, host_api_syms)
}

/// Transpiles an analyzed [`MirModule`] to standalone idiomatic Bevy `0.20.1` Rust (Slice 3).
pub fn transpile_rust(_mir: &MirModule) -> Result<String, KratuError> {
    Err(KratuError::Unsupported(
        "kratu::transpile_rust is scheduled for Slice 3".into(),
    ))
}
