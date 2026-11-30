#![forbid(unsafe_code)]
//! Kratu v0.1 declarative Bevy-ECS compiler (`cranelift-jit` + standalone Bevy Rust transpiler).
//!
//! # Intent
//! Teach and implement a **zero-panic, live-hot-reloadable ECS scripting language** (`.kratu`)
//! whose source compiles in milliseconds inside a running Bevy application—without linking Bevy
//! into the compiler crate itself—and graduates cleanly to standalone, `#![forbid(unsafe_code)]`
//! Bevy `0.20.1` Rust.
//!
//! # How It Delivers
//! Compilation flows linearly through four explicit pipeline steps:
//!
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
//!     └──► crate::transpile_rust()      [transpile/]
//!            -> Standalone #![forbid(unsafe_code)] Bevy 0.20.1 Rust (+ kalpa_sync)
//! ```
//!
//! # Constraints & Order of Operations
//! - **`#![forbid(unsafe_code)]`** across the entire crate; executable JIT memory ownership is
//!   handed off via [`CompiledKratuModule`] to `kalpa_runtime::ffi::jit_loader`.
//! - **Zero `bevy*` dependencies** so scripts compile and test in seconds without linking Bevy.
//! - **Zero non-test panics** (`.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unreachable!()`
//!   are forbidden outside tests); every syntax, semantic, or codegen failure returns structured
//!   [`Diagnostic`]s or [`KratuError`] so live hot-reloads roll back cleanly.
//! - **Strict pipeline order:** [`parse`] always yields a lossless CST even on syntax errors;
//!   [`analyze`] rejects any parse-level [`Severity::Error`] before running its 5 semantic passes,
//!   CST-to-MIR lowering, and the 4 MIR passes; backends ([`compile_jit`] / [`transpile_rust`])
//!   consume only a validated [`MirModule`].
//!
//! # Outcomes
//! - IDE tooling and visual editors retain byte-for-byte source fidelity (`@meta`, comments).
//! - Both the Cranelift JIT and the Bevy Rust transpiler share one frozen MIR contract
//!   ([`MirModule`]) with identical `#[repr(C)]` POD field offsets and ECS semantics.
//!
//! # Example
//! ```
//! let source = "module demo::hello;\nsys tick {}\nschedule Update { tick }\n";
//! let parsed = kratu::parse(source);
//! assert!(parsed.diagnostics.is_empty());
//!
//! let mir = kratu::analyze(&parsed, &kratu::HostSchema::default());
//! assert!(mir.is_ok());
//! ```
//!
//! # Module Guide
//! - [`diagnostic`]: Structured compiler diagnostics and pure-Rust Rustc-style snippet rendering.
//! - [`fmt`]: Lossless CST source formatter (`format_kratu`, `FormatConfig`, `check_formatted`).
//! - [`syntax`]: `logos` lexer, 13-tier Pratt EBNF parser, and lossless `rowan` CST.
//! - [`sema`]: Type checker, POD `#[repr(C)]` layout solver, borrow/access checker, and `fsm` desugaring.
//! - [`lint`]: Clippy-style static linter (`lint_kratu`, `LintConfig`, `LintReport`, `ALL_LINTS`).
//! - [`mir`]: Frozen MIR data structures (`mir::types`), CST lowering (`mir::lower`), and 4 ECS passes (`mir::passes`).
//! - [`jit`]: In-memory `cranelift-jit` lowering, direct-linked C ABI leaf functions, and [`CompiledKratuModule`].
//! - [`transpile`]: Standalone `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust codegen.
//!
//! See `KRATU_SPEC.md` and `CONTRACTS.md` at the workspace root for full language and ABI contracts.

pub mod backend_types;
pub mod diagnostic;
pub mod fmt;
#[cfg(not(target_arch = "wasm32"))]
pub mod jit;
pub mod lint;
pub mod mir;
pub mod sema;
pub mod syntax;
pub mod transpile;
pub mod wasm;

pub use backend_types::{CompiledKratuWasm, KratuError, KratuModuleMeta};
pub use diagnostic::{Diagnostic, Severity};
pub use fmt::format_kratu;
#[cfg(not(target_arch = "wasm32"))]
pub use jit::CompiledKratuModule;
pub use lint::lint_kratu;
pub use mir::{
    DisabledFeatureSymbol, ExternParamMode, HostFieldSchema, HostFnSig, HostItemKind, HostSchema,
    HostTypeSchema, MirModule, standard_host_schema,
};
pub use syntax::ParseOutput;

/// Parses a Kratu source string into a lossless `rowan` CST ([`ParseOutput`]).
///
/// # Intent
/// Produce a complete syntax tree and full UTF-8 byte spans in a single pass without ever
/// panicking or discarding trivia.
///
/// # How It Delivers
/// Delegates to [`syntax::parse`], which runs the `logos` DFA + stateful literal/comment scanners
/// followed by the recursive-descent and 13-tier Pratt parser.
///
/// # Constraints & Order of Operations
/// Lexing and parsing never abort on the first mistake: syntax errors are recorded in
/// [`ParseOutput::diagnostics`] and wrapped in lossless error nodes so downstream analysis
/// and IDE tooling still receive a complete tree whose text equals `source`.
///
/// # Outcomes
/// Returns a [`ParseOutput`] ready for [`analyze`] or IDE inspection.
///
/// # Example
/// ```
/// let out = kratu::parse("module demo;\nconst N: u32 = 4;\n");
/// assert!(out.diagnostics.is_empty());
/// assert_eq!(out.source, "module demo;\nconst N: u32 = 4;\n");
/// ```
pub fn parse(source: &str) -> ParseOutput {
    syntax::parse(source)
}

/// Semantically analyzes a [`ParseOutput`] against [`HostSchema`], lowers it to MIR, and runs
/// the 4 zero-magic ECS optimization passes.
///
/// # Intent
/// Transform a syntax tree into a verified, backend-ready [`MirModule`] whose POD layouts,
/// borrows, schedules, and termination properties are statically proven safe.
///
/// # How It Delivers
/// Delegates to [`sema::analyze`], running five semantic passes (declarations, POD layout +
/// constants, helper recursion DFS, body/query checking, unused warnings), lowering CST +
/// semantic side-tables to MIR, and running [`mir::passes::run_passes`].
///
/// # Constraints & Order of Operations
/// Aborts early with `Err(parse_errors)` if [`ParseOutput::diagnostics`] contains any
/// [`Severity::Error`], ensuring semantic passes never invent cascading errors on broken syntax.
///
/// # Outcomes
/// Returns `Ok(MirModule)` when no fatal errors were encountered, or `Err(diagnostics)` with
/// all collected syntax and semantic diagnostics (which can be formatted via [`Diagnostic::render`]).
///
/// # Example
/// ```
/// let parsed = kratu::parse("module demo;\nsys tick {}\nschedule Update { tick }\n");
/// let mir = kratu::analyze(&parsed, &kratu::HostSchema::default());
/// assert!(mir.is_ok());
/// ```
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
#[cfg(not(target_arch = "wasm32"))]
pub fn compile_jit(
    mir: &MirModule,
    host_api_syms: &[(&str, *const u8)],
) -> Result<CompiledKratuModule, KratuError> {
    jit::compile_jit(mir, host_api_syms)
}

/// Compiles an analyzed [`MirModule`] to a dynamic WebAssembly 2.0 byte image (`dylink.0`).
///
/// Shares linear memory (`env.memory`), indirect function table (`env.__indirect_function_table`),
/// relocation globals (`__memory_base`, `__table_base`, `__stack_pointer`), and direct host
/// math leaves with the Bevy `wasm32-unknown-unknown` host runtime.
pub fn compile_wasm(mir: &MirModule) -> Result<CompiledKratuWasm, KratuError> {
    wasm::compile_wasm(mir)
}

/// Transpiles an analyzed [`MirModule`] to standalone idiomatic Bevy `0.20.1` Rust.
pub fn transpile_rust(mir: &MirModule) -> Result<String, KratuError> {
    transpile::transpile_rust(mir)
}
