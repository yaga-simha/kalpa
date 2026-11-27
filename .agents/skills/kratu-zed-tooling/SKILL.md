---
name: kratu-zed-tooling
description: >-
  Guides implementation of Slice 5 (last rung) Zed editor support for Kratu:
  crates/kratu_lsp (zero-tokio/zero-salsa synchronous lsp-server for diagnostics,
  hover, completions, go-to-def, symbols), editors/tree-sitter-kratu/ syntax
  grammar, and editors/zed/ Wasm extension. Use ONLY in Slice 5 after Kratu's
  syntax and semantics stabilize.
---

# Kratu Zed Syntax Highlighter & Thin LSP Runbook (Slice 5 — Last Rung)

**Zed** is the sole external editor for `.kratu` scripts. Keep this layer strictly thin: **no `tokio`, no `salsa`, no `tower-lsp`, no `bevy*`, and NO live debugger / socket IPC / DAP** (debugger is a post-Run-1 stretch goal!).

## 1. Crate & Directory Split
- **`crates/kratu_lsp` (Native workspace member, `#![forbid(unsafe_code)]`, zero `bevy*`/`tokio`/`salsa`):**
  - Built on synchronous **`lsp-server = "0.10"` + `lsp-types = "0.97"`** over stdio.
  - Calls `kratu::parse` + `kratu::analyze` directly on `didChange`/`didSave` (`<1 ms` for `<300`-line scripts).
  - **Scope (5 core IDE capabilities only):**
    1. Live diagnostics (syntax errors, type errors, `<300`-line warning, banned `while`/`loop`/recursion, `SystemParam` checks).
    2. Hover cards (`#[repr(C)]` POD sizes/offsets, `Component`/`Resource`/`State`/`fsm` schemas, fluent-chain column types).
    3. Intellisense completions (host `FrameTime`, `InputSnapshot`, `Transform`, `GlobalTransform`, `SurfaceParams`, `MeshSource`, `DespawnOnExit`, `AppExit`, fluent stages `.with`/`.without`/`.changed`/`.filter`/`.probe`/`.update`/`.for_each`/`.spawn`/`.despawn`/`.trigger`/`.send`/`.reduce`/`.count`/`.any`, statements `insert`/`remove`/`despawn`, and `extern fn`s).
    4. Go-to-definition.
    5. Document symbols (outlining `component`, `resource`, `state`, `substate`, `fsm`, `event`, `entity event`, `message`, `sys`, `on`, `schedule`).
- **`editors/tree-sitter-kratu/` (Excluded from native Cargo workspace):**
  - Minimal Tree-sitter `grammar.js` matching [`KRATU_SPEC.md §8`](../../../KRATU_SPEC.md) EBNF + `queries/highlights.scm`, `brackets.scm`, `indents.scm`.
- **`editors/zed/` (Excluded from native Cargo workspace — `wasm32-wasip1`/`wasip2`):**
  - `extension.toml` + `src/lib.rs` (`zed_extension_api`) registering `.kratu`, loading the Tree-sitter grammar, and spawning `kratu-lsp`.

## 2. Verification
```bash
! (cargo tree -p kratu_lsp | grep -qiE 'bevy|tokio|salsa') && echo "OK: lean kratu_lsp"
cargo clippy -p kratu_lsp --lib --tests -- -D warnings
cargo test -p kratu_lsp
```
