# Crate Rules: `kratu_lsp` (Slice 5 — Last Rung)

- **Policy:** **`#![forbid(unsafe_code)]`**, **ZERO `bevy*` deps**, **ZERO `tokio`**, and **ZERO `salsa`**.
- **Scope (Strictly Thin LSP):** Live `didChange`/`didSave` diagnostics (`kratu::parse` + `kratu::analyze` in `<1 ms`), hover (`#[repr(C)]` POD layouts, fluent-chain column types, `state`/`fsm` transitions), intellisense completions, go-to-definition, and document symbols over synchronous `lsp-server` + `lsp-types`.
- **Out of Scope:** Do NOT build a live debugger, runtime socket IPC, or DAP breakpoint server here (post-Run-1 stretch goal after Slice 5).
- **Fast Verification:** `cargo test -p kratu_lsp && ! (cargo tree -p kratu_lsp | grep -qiE 'bevy|tokio|salsa')`.
