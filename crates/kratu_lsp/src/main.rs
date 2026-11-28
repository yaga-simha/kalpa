#![forbid(unsafe_code)]
//! Lightweight synchronous Language Server (`kratu-lsp`) for Zed (Slice 5 — Last Rung).
//!
//! # Architecture & Hard Constraints
//! - **Zero `tokio`, zero `salsa`, zero `bevy*`:** Speaks standard LSP over stdio using
//!   synchronous `lsp-server` + `lsp-types`. Because `.kratu` scripts are capped at 300 lines
//!   (`W0101`), re-running [`kratu::parse`] + [`kratu::analyze`] directly on `didChange`/`didSave`
//!   completes in `<1 ms` without incremental query-framework machinery.
//! - **Lossless CST Reuse:** Shares [`kratu::ParseOutput`] and [`kratu::Diagnostic`] directly with
//!   the compiler so editor squiggles, `#[repr(C)]` layout hover cards, completions,
//!   go-to-definition, and document symbols never drift from JIT/transpile behavior.
//! - **Explicitly Out of Scope (Run 1):** Live debugger IPC sockets, remote runtime control,
//!   and DAP breakpoint stepping are deferred to post-Slice-5 stretch goals (`CONTRACTS.md §4`).
//!
//! Currently a compile-verified placeholder binary until Slice 5 begins.

fn main() {}
