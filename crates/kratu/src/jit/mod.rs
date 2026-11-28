//! In-memory scalar Cranelift JIT compiler (`cranelift-jit`).

pub mod types;

pub use types::*;

use crate::mir::MirModule;

/// Compiles a validated [`MirModule`] into an in-memory [`CompiledKratuModule`]
/// using `cranelift-jit` and direct-linked symbols from `host_api_syms`.
pub fn compile_jit(
    _mir: &MirModule,
    _host_api_syms: &[(&str, *const u8)],
) -> Result<CompiledKratuModule, KratuError> {
    Err(KratuError::Unsupported(
        "kratu-jit backend not yet implemented (Phase 1)".into(),
    ))
}
