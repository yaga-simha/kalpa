#![forbid(unsafe_code)]
//! Kratu v0.1 declarative Bevy-ECS compiler (`cranelift-jit` + standalone Bevy Rust transpiler).
//!
//! # Crate Invariants
//! - **`#![forbid(unsafe_code)]`** across the entire crate (executable JIT memory ownership
//!   is handed off safely via [`CompiledKratuModule`] to `kalpa_runtime::ffi::jit_loader`).
//! - **Zero `bevy*` dependencies** so scripts compile and test in seconds without linking Bevy.
//! - **Zero non-test panics**; every syntax, semantic, or codegen failure returns structured
//!   [`Diagnostic`]s or [`KratuError`] so live hot-reloads roll back cleanly.
//!
//! # Compiler Pipeline Architecture
//! ```text
//!   source (&str)
//!     │
//!     ▼  crate::parse()                 [syntax/{lexer,parser}.rs]
//!   ParseOutput
//!     │  • logos token stream (nested /* */ comments, strict _u32/1.0 literals)
//!     │  • lossless rowan CST preserving all whitespace, comments, and @meta(...)
//!     │
//!     ▼  crate::analyze()               [sema/ + mir/{lower,passes}.rs]
//!   MirModule
//!     │  • enforces the 9 Bevy/ECS primitives, no while/loop/recursion, POD layout
//!     │  • desugars single-query `fsm` sugar into #[repr(u8)] enum + fluent chain
//!     │  • runs the 4 zero-magic ECS MIR optimization passes:
//!     │      1. Chunk-loop fusion, invariant hoisting, unified Slot 2 push (Auto-@par)
//!     │      2. Selective Changed<T> marking + 63-bit u64 dirty mask & lazy entity_get
//!     │      3. Static FilteredAccessSet / ParamSet inference & ?&T hoisting
//!     │      4. spawn / insert batch coalescing & 1-based TempSlot tree assignment
//!     │
//!     ├──► crate::compile_jit()         [jit/]
//!     │      -> CompiledKratuModule (zero-heap, zero-trap, fuel-bounded Cranelift JIT)
//!     │
//!     └──► crate::transpile_rust()      [Slice 3]
//!            -> Standalone #![forbid(unsafe_code)] Bevy 0.20.1 Rust (+ kalpa_sync)
//! ```
//!
//! # Module Guide
//! - [`diagnostic`]: Structured compiler diagnostics and pure-Rust Rustc-style snippet rendering.
//! - [`syntax`]: `logos` lexer, 13-tier Pratt EBNF parser, and lossless `rowan` CST.
//! - [`sema`]: Type checker, POD `#[repr(C)]` layout solver, borrow/access checker, and `fsm` desugaring.
//! - [`mir`]: Frozen MIR data structures (`mir::types`), CST lowering (`mir::lower`), and 4 ECS passes (`mir::passes`).
//! - [`jit`]: In-memory `cranelift-jit` lowering, direct-linked C ABI leaves (`Seam 4`), and [`CompiledKratuModule`].
//!
//! See `KRATU_SPEC.md` and `CONTRACTS.md` at the workspace root for full language and ABI contracts.

pub mod diagnostic;
pub mod jit;
pub mod mir;
pub mod sema;
pub mod syntax;

pub use diagnostic::{Diagnostic, Severity};
pub use jit::{CompiledKratuModule, KratuError, KratuModuleMeta};
pub use mir::{HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirModule};
pub use syntax::ParseOutput;

/// Parses a Kratu source string into a lossless `rowan` CST ([`ParseOutput`]).
///
/// Lexing and parsing never abort on the first mistake: syntax errors are recorded in
/// [`ParseOutput::diagnostics`] and wrapped in lossless error nodes so downstream analysis
/// and IDE tooling still receive a complete tree.
pub fn parse(source: &str) -> ParseOutput {
    syntax::parse(source)
}

/// Semantically analyzes a [`ParseOutput`] against [`HostSchema`], lowers it to MIR, and runs
/// the 4 zero-magic ECS optimization passes.
///
/// Returns `Ok(MirModule)` when no fatal errors were encountered, or `Err(diagnostics)` with
/// all collected syntax and semantic diagnostics (which can be formatted via [`Diagnostic::render`]).
pub fn analyze(parse: &ParseOutput, schema: &HostSchema) -> Result<MirModule, Vec<Diagnostic>> {
    sema::analyze(parse, schema)
}

/// Compiles an analyzed [`MirModule`] to in-memory machine code via `cranelift-jit`.
///
/// `host_api_syms` supplies the linker table mapping direct-linked pure leaf symbols
/// (`host_sinf`, `host_cosf`, `host_quat_from_euler`, `extern fn` leaves) to host function
/// pointers. The 13 frozen `KalpaHostApi` slots are not linked through `host_api_syms`; they
/// are supplied at load time via `kalpa_module_init(api, ...)` and copied into `__kalpa_rt`.
///
/// Returns a safe [`CompiledKratuModule`] whose `jit_module` is handed off to
/// `kalpa_runtime::ffi::jit_loader` for pointer extraction and `ModLifecycleFlush` teardown.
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
