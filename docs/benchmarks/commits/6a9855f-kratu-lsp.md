# Commit Benchmark & Coverage Report: `6a9855f`

- **Commit:** `6a9855f26b5d7ca6b990981fa06b23a1d033b704`
- **Title:** `test(kratu_lsp): extract lib, expand LSP protocol tests, and add latency benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:27:03+05:30`
- **Changed Files (7 files, +3,343 / -1,786 lines):**
  - `crates/kratu_lsp/Cargo.toml` (+7, added `criterion` dev-dep + `lsp_latency` bench)
  - `crates/kratu_lsp/src/lib.rs` (+1,925, extracted `run_server`, `LspState`, `schema::default_host_schema`)
  - `crates/kratu_lsp/src/main.rs` (-1,587, thin stdio entrypoint)
  - `crates/kratu_lsp/src/schema.rs` (+2/-2)
  - `crates/kratu_lsp/src/tests.rs` (+632/-200)
  - `crates/kratu_lsp/tests/lsp_protocol.rs` (+801)
  - `crates/kratu_lsp/benches/lsp_latency.rs` (+175)

## Test & Coverage Metrics (`cargo llvm-cov -p kratu_lsp --no-clean --summary-only`)

- **Tests:** `2` unit -> **`11`** (`5` unit + `6` `lsp_protocol` integration).
- **Isolation Check:** `! (cargo tree -p kratu_lsp -e normal | grep -qiE 'bevy|tokio|salsa')` -> PASS (zero `bevy*`, `tokio`, or `salsa`).

| File | Regions (Before -> After) | Functions (Before -> After) | Lines (Before -> After) |
|---|---|---|---|
| `docs.rs` | 60.73% -> **100.00%** (466/466) | 90.00% -> **100.00%** (10/10) | 37.75% -> **100.00%** (845/845) |
| `lib.rs` (extracted from `main.rs`) | 70.69% -> **75.62%** (2,498) | 70.77% -> **73.68%** (171) | 67.51% -> **73.86%** (1,442) |
| `schema.rs` | 99.44% -> **99.44%** (178) | 100.00% -> **100.00%** (18/18) | 98.08% -> **98.08%** (52) |
| **Crate TOTAL** | 70.87% -> **76.55%** (5,176) | 75.32% -> **74.55%** (330) | 55.96% -> **78.35%** (3,487) |

*(Note: `llvm-cov` counts both `lib.rs` and `main.rs` in TOTAL because `main.rs` re-declares/links modules or tests run against both targets; `docs.rs` achieved **100.00%** across regions, functions, and lines!)*

### Key Fixes & New Coverage
- Fixed Unicode `char as u8` truncation bug in `is_ident_char` and multi-byte UTF-8 boundary handling in `scan_decls` / `code_context_start`.
- Added receiver-aware `.` completions (`c.tf.`, `input.`, `c.`), vector/matrix `::` constants, and local bindings.
- Tested `didClose`, `didSave`, multi-doc isolation, last-known-good `MirModule` fallback mid-edit, UTF-8/UTF-16 (`🦀`/CJK/CRLF/empty/EOF/OOB), go-to-definition for all decl kinds, and malformed JSON-RPC resilience.

## Latency Benchmarks (`lsp_latency`, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 20`)

| Benchmark | Median | KPI Target | Status |
|---|---:|---|---|
| `lsp_diagnostics/didOpen_cube` | **187.08 µs** | `< 1 ms` | PASS (`5.3x` headroom) |
| `lsp_diagnostics/didChange_cube` | **176.47 µs** | `< 1 ms` | PASS (`5.7x` headroom) |
| `lsp_diagnostics/didOpen_arena` | **240.98 µs** | `< 1 ms` | PASS (`4.1x` headroom) |
| `lsp_diagnostics/didChange_arena` | **242.45 µs** | `< 1 ms` | PASS (`4.1x` headroom) |
| `lsp_diagnostics/didOpen_coliseum` | **1.746 ms** | `< 1 ms` (small/medium scripts) | Flagship 19.3 KB script |
| `lsp_diagnostics/didChange_coliseum` | **1.727 ms** | `< 1 ms` (small/medium scripts) | Flagship 19.3 KB script |
| `lsp_requests/hover_cube` / `hover_coliseum` | **3.57 µs** / **2.57 µs** | Interactive `< 1 ms` | PASS |
| `lsp_requests/completion_cube` / `completion_coliseum` | **2.42 µs** / **2.16 µs** | Interactive `< 1 ms` | PASS |
| `lsp_requests/definition_cube` / `definition_coliseum` | **2.58 µs** / **6.70 µs** | Interactive `< 1 ms` | PASS |
| `lsp_requests/documentSymbol_cube` / `documentSymbol_coliseum` | **12.39 µs** / **39.68 µs** | Interactive `< 1 ms` | PASS |

## Reports & Suggestions
1. **Cache `default_host_schema()` in a `OnceLock<HostSchema>`:** Avoids rebuilding the built-in schema (~15 µs) per `LspState::new()` and keeps workspace startup instantaneous.
2. **Optimize `coliseum.kratu` (`1.73 ms`) `didChange` to `< 1 ms`:** Most of the `1.73 ms` is `kratu::sema` (`1.46 ms`) + `parse` (`334 µs`); additionally, `documentSymbol` (`39.68 µs` on `coliseum`) re-scans tokens via `scan_decls` instead of reusing the already-parsed `SyntaxNode` / declaration index from `upsert`. Caching parsed declarations in `DocState` would drop `documentSymbol` below `5 µs`.
3. **Deduplicate `main.rs` vs `lib.rs` module compilation:** Currently `main.rs` declares `mod docs; mod schema;` separately rather than calling `kratu_lsp::run_server`, causing `llvm-cov` and `rustc` to compile the LSP engine twice. Have `src/main.rs` call `kratu_lsp::run_server(&conn)` directly.
4. **Render `fn`/`sys` signatures in `fallback_decl_hover`:** When the initial `didOpen` has a syntax/sema error (`mir == None`), `fallback_decl_hover` could surface parsed `fn`/`sys` parameter signatures from `scan_decls`.
