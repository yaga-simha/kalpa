# Commit Benchmark & Coverage Report: `02f57e2`

- **Commit:** `02f57e2005c22f08586017a1a54dd07c8a8b7a56`
- **Title:** `test(kratu): expand WASM/fmt/lint/compiler tests and full-pipeline benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:27:03+05:30`
- **Changed Files (8 files, +2,060 / -92 lines):**
  - `crates/kratu/Cargo.toml` (+4)
  - `crates/kratu/benches/kratu_subsystems.rs` (+243)
  - `crates/kratu/src/wasm/emit.rs` & `crates/kratu/src/wasm/mod.rs` (fixed `spawn_batch` `i64` range/cast emission bug uncovered by V8 WASM validation)
  - `crates/kratu/tests/compiler_coverage.rs` (+730)
  - `crates/kratu/tests/jit_codegen.rs` (+4, added warmup before `<15 ms` compile timing)
  - `crates/kratu/tests/wasm_codegen.rs` (+98)
  - `crates/kratu/tests/wasm_coverage.rs` (+894)

## Test & Coverage Metrics (`cargo llvm-cov -p kratu --no-clean --summary-only`)

- **Tests:** `103` -> **`116`** passing (`37` unit + `79` integration across 10 test binaries) + `10` doctests (`8` ignored).
- **Isolation Check:** `! (cargo tree -p kratu -e normal | grep -qi bevy)` -> PASS (zero `bevy*` deps).

| Module Highlights | Lines (Before -> After) | Notes |
|---|---:|---|
| `diagnostic.rs` | **99.63%** (270 lines, 1 missed) | Multi-span, Unicode & `... \|` elision verified |
| `fmt/mod.rs` | **98.24%** (284 lines, 5 missed) | Idempotency & `@meta`/comment preservation across 11 fixtures |
| `syntax/lexer.rs` | 77.02% -> **98.14%** (322 lines, 6 missed) | +21.12 percentage points |
| `lint/mod.rs` | 93.79% -> **94.92%** (531 lines) | Covers `W0101`–`W0104` and `W0201`–`W0210` |
| `mir/passes.rs` | 91.74% -> **95.51%** (847 lines) | Passes 1–4 + `BuildProfile::Release` |
| `sema/const_eval.rs` | 62.47% -> **74.11%** (730 lines) | +11.64 percentage points |
| `sema/expr.rs` | 74.36% -> **82.71%** (1,018 lines) | +8.35 percentage points |
| `jit/expr.rs` | 72.81% -> **76.67%** (1,762 lines) | +3.86 percentage points |
| `transpile/mod.rs` | 84.42% -> **87.84%** (1,669 lines) | +3.42 percentage points |
| `wasm/data.rs` | 93.88% -> **99.16%** (834 lines, 7 missed) | +5.28 percentage points |
| `wasm/emit.rs` | 66.98% (4,321 lines) -> **59.99%** (6,765 lines) | Denominator grew +2,444 lines from new WASM opcodes/fixes |
| **Crate TOTAL** | 83.82% (25,551) -> **82.88%** (28,010) | **+2,459 covered/new lines**, 13 new integration tests |

## Benchmark Results on `main`

### `kratu_pipeline` (`--warm-up-time 1 --measurement-time 2 --sample-size 20`)
| Benchmark | Median (Baseline `4cfde75` -> `main`) | Delta |
|---|---:|---|
| `cube_e2e_parse_analyze_jit` | 4.144 ms -> **3.747 ms** | -9.6% |
| `cube_jit_only` | 3.734 ms -> **3.414 ms** | -8.6% |
| `cube_transpile_rust` | 35.211 ms -> **29.990 ms** | -14.8% (still `rustfmt`-bound) |
| `arena_e2e_parse_analyze_jit` | 7.955 ms -> **4.205 ms** | -47.1% |
| `arena_jit_only` | 8.035 ms -> **3.761 ms** | -53.2% |
| `arena_transpile_rust` | 54.125 ms -> **31.439 ms** | -41.9% |
| `hologram_e2e_parse_analyze_jit` | 3.736 ms -> **1.760 ms** | -52.9% |
| `hologram_jit_only` | 3.278 ms -> **1.517 ms** | -53.7% |
| `hologram_transpile_rust` | 66.006 ms -> **31.609 ms** | -52.1% |

### `kratu_subsystems` (48 Benchmarks, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 15`, Median)
| Stage | `hologram` | `cube` | `arena` | `orbital_td` | `dungeon_tactics` | `coliseum` |
|---|---:|---:|---:|---:|---:|---:|
| `parse` | 18.10 µs | 35.34 µs | 39.87 µs | 173.73 µs | 190.11 µs | 334.38 µs |
| `sema_and_mir` | 82.36 µs | 137.87 µs | 189.50 µs | 989.02 µs | 1.314 ms | 1.460 ms |
| `compile_jit` | 1.522 ms | 3.463 ms | 3.910 ms | **18.500 ms** | **24.885 ms** | **18.879 ms** |
| `compile_wasm` | 26.65 µs | 43.81 µs | 42.21 µs | **222.51 µs** | **346.43 µs** | **277.52 µs** |
| `transpile_rust_raw` (`--no-fmt`) | 28.43 µs | 49.07 µs | 86.18 µs | 325.80 µs | 440.62 µs | 458.38 µs |
| `transpile_rust_formatted` (`rustfmt`) | 29.90 ms | 31.80 ms | 31.18 ms | 30.25 ms | 30.48 ms | 37.64 ms |
| `format_kratu` | 36.59 µs | 71.14 µs | 83.25 µs | 350.51 µs | 410.72 µs | 474.03 µs |
| `lint_kratu` | 130.77 µs | 238.07 µs | 325.04 µs | 1.544 ms | 2.063 ms | 2.374 ms |

## Reports & Suggestions
1. **Flagship scripts exceed `<15 ms` JIT target (`18.5–24.9 ms`) while `compile_wasm` is `68x–83x` faster (`222–346 µs`):** For 250–290 line arcade games (`orbital_td`, `coliseum`, `dungeon_tactics`), `cranelift-jit` accounts for ~92% of total compile time (`sema_and_mir` is only `0.99–1.46 ms`). Investigate Cranelift `opt_level = "none"` for dev hot-reloads or per-function Cranelift IR / machine-code caching across unchanged functions.
2. **Bypass `rustfmt` subprocess in check/preview paths:** `transpile_rust_formatted` spends `29.9–37.6 ms` spawning `rustfmt` vs `28–458 µs` for `transpile_rust_raw` (~648x slower on `cube`, ~82x slower on `coliseum`). Use `transpile_rust_unformatted` for `--check` and diagnostic previews, and batch a single `rustfmt` invocation for `--out-dir`.
3. **Remaining coverage targets:** `wasm/emit.rs` (59.99% lines across 6,765 lines), `sema/const_eval.rs` (74.11%), and `jit/expr.rs` (76.67%) represent the largest remaining uncovered surface; focus future unit tests on uncommon math/vector swizzles and error-recovery branches in those three files.
4. **Enforce `spawn_batch` / `for` index type consistency in `sema/check.rs`:** V8 WASM validation caught `spawn_batch(0_i64..2_i64, |k| ...)` mismatching `i64` loop variables against `U32` assumptions; `sema/check.rs` should reject or coerce mismatched explicit integer suffixes in range bounds.
