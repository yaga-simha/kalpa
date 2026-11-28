# Commit Benchmark & Coverage Report: `871d321`

- **Commit:** `871d321ba2a4bbfd325e0ca925fda61b6ad77429`
- **Title:** `test(kalpa_cli): expand scaffold/template/workflow/doctor tests and CLI benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:27:03+05:30`
- **Changed Files (8 files, +1,657 / -1 lines):**
  - `crates/kalpa_cli/Cargo.toml` (+7, added `criterion` dev-dep + `cli_ops` bench)
  - `crates/kalpa_cli/benches/cli_ops.rs` (+181)
  - `crates/kalpa_cli/src/doctor.rs` (+53)
  - `crates/kalpa_cli/src/lib.rs` (+129)
  - `crates/kalpa_cli/src/scaffold.rs` (+255)
  - `crates/kalpa_cli/src/templates.rs` (+184)
  - `crates/kalpa_cli/src/workflow.rs` (+448/-1)
  - `crates/kalpa_cli/tests/cli_e2e.rs` (+401)

## Test & Coverage Metrics (`cargo llvm-cov -p kalpa_cli --no-clean --summary-only`)

- **Tests:** `6` (`3` unit + `3` E2E) -> **`31`** (`24` unit + `7` E2E).
- **Isolation Check:** `! (cargo tree -p kalpa_cli -e normal | grep -qiE 'bevy|tokio|salsa|clap')` -> PASS (`clap` enters only under `[dev-dependencies]` via `criterion`).

| File | Regions (Before -> After) | Functions (Before -> After) | Lines (Before -> After) |
|---|---|---|---|
| `doctor.rs` | 69.39% -> **90.70%** (387) | 88.89% -> **100.00%** (13/13) | 60.64% -> **83.86%** (223) |
| `lib.rs` | 63.12% -> **93.76%** (834) | 87.50% -> **94.12%** (17) | 68.25% -> **94.29%** (473) |
| `main.rs` | 100.00% -> **100.00%** (8) | 100.00% -> **100.00%** (1/1) | 100.00% -> **100.00%** (5/5) |
| `scaffold.rs` | 61.92% -> **91.64%** (670) | 60.87% -> **78.79%** (33) | 54.98% -> **89.70%** (437) |
| `templates.rs` | 93.14% -> **98.92%** (557) | 100.00% -> **92.86%** (14) | 97.45% -> **99.28%** (418) |
| `workflow.rs` | 34.78% -> **89.44%** (1,846) | 54.55% -> **90.91%** (33) | 37.80% -> **88.15%** (920) |
| **Crate TOTAL** | 55.76% -> **91.98%** (4,302) | 71.79% -> **89.19%** (111) | 58.72% -> **91.11%** (2,476) |

### Key New Coverage
- `scaffold`: package name validation (keywords, leading digits, spaces, unicode), `infer_package_name_from_dir`, `detect_kalpa_workspace_root` (`KALPA_ROOT` + ancestor search), `--kalpa-git` + `--branch`/`--rev`/`--tag`, `--flag=value`, `--` separator, overwrite blockers & `--force`.
- `templates`: full `3 x 5` matrix (`3d`/`hud`/`headless` × `Path`/`Git{none,branch,rev,tag}`).
- `workflow`: directory traversal (`target`/`.git` skip), `fmt` (`--check`/`--diff`/`--stdout`/stdin), `lint` (`--deny-warnings`/`--list-lints`), `transpile` (`--check`/`--out-dir`/`--no-fmt`/`--deny-warnings`/stdin), `run` flag forwarding via fake `cargo` PATH shim.
- `doctor`: inside/outside project, `--strict`, broken `.kratu`, unknown options.

## Benchmark Results (`cli_ops`, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 15`)

| Benchmark | Median | Throughput |
|---|---:|---:|
| `templates/render_3d` | **60.82 µs** | — |
| `templates/render_hud` | **66.28 µs** | — |
| `templates/render_headless` | **26.71 µs** | — |
| `scaffold/project_3d` | **381.23 µs** | — |
| `scaffold/project_hud` | **418.64 µs** | — |
| `scaffold/project_headless` | **317.29 µs** | — |
| `workflow/discover_scripts` (8 scripts) | **27.83 µs** | 287.43 Kelem/s |
| `workflow/fmt_check_batch` (8 scripts) | **554.32 µs** | 14.43 Kelem/s |
| `workflow/lint_batch` (8 scripts) | **1.667 ms** | 4.80 Kelem/s |
| `workflow/transpile_check_batch` (8 scripts) | **256.68 ms** | 31.17 elem/s |
| `workflow/transpile_out_dir_batch` (8 scripts) | **250.53 ms** | 31.93 elem/s |

## Reports & Suggestions
1. **Skip `rustfmt` during `kalpa transpile --check`:** `workflow/transpile_check_batch` across 8 scripts takes `256.68 ms` vs `1.667 ms` for `lint_batch` (~154x slower) because `kratu::transpile_rust` spawns `rustfmt` per file even when `--check` immediately discards the output. Setting `no_fmt = true` implicitly under `--check` (and running `rustfmt` once across all generated `.rs` files in `--out-dir`) will drop `--check` latency by ~95%.
2. **Dependency gate nuance:** Because `criterion` pulls `clap` into `[dev-dependencies]`, enforce CLI dependency rules with `cargo tree -p kalpa_cli -e normal` rather than default `cargo tree` (which includes dev deps).
3. **Remaining uncovered lines (`8.89%`):** Mostly OS process error branches (`git init` spawn failure, stdin pipe I/O errors) in `scaffold.rs` and `workflow.rs`.
