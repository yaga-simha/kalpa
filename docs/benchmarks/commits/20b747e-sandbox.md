# Commit Benchmark & Coverage Report: `20b747e`

- **Commit:** `20b747e7658017b2d5aadc600dc63de7d27fbb6d`
- **Title:** `test(sandbox): add asset/codegen tests, multi-reload stress tests, and 8-game arcade benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:49:50+05:30`
- **Changed Files (11 files, +1,404 / -58 lines):**
  - `examples/sandbox/Cargo.toml` (+6, added `criterion` dev-dep + `sandbox_games` bench)
  - `examples/sandbox/build.rs` (+15/-? — always generates `orbit_cube.rs`, `combat_arena.rs`, `parity_mods.rs` for default-feature tests)
  - `examples/sandbox/src/main.rs` (+170/-? — preserved local updates + 5 unit tests)
  - `examples/sandbox/src/bin/arcade.rs`, `examples/sandbox/web/index.html`, `scripts/serve-wasm.sh`, `Cargo.lock`
  - `examples/sandbox/tests/assets_and_codegen.rs` (+274, 4 default-feature integration tests)
  - `examples/sandbox/tests/games_e2e.rs` (+406, suites 5 & 6)
  - `examples/sandbox/tests/parity.rs` (+125, 60-tick reload + multi-cycle state reset parity)
  - `examples/sandbox/benches/sandbox_games.rs` (+202)

## Test & Coverage Metrics

- **Default features (`cargo test -p sandbox`):** `0` -> **`9`** passing (`src/main.rs`: 5 unit, `tests/assets_and_codegen.rs`: 4 integration).
- **`kratu-jit` (`cargo test -p sandbox --features kratu-jit`):** `17` -> **`29`** passing (`src/main.rs`: 4 unit, `assets_and_codegen`: 4, `games_e2e`: 16, `parity`: 5).
- **Isolation Check:** `! (cargo tree -p sandbox -e normal | grep -qi egui)` -> PASS.
- **Note on `cargo-llvm-cov` (`sandbox`):** `cargo llvm-cov -p sandbox --features kratu-jit --no-clean --summary-only` ran all 29 tests (`0` failures) but printed `TOTAL 0` because `examples/sandbox` only defines `[[bin]]` targets without a `[lib]` target under `crates/`. Extracting shared testable helpers into `examples/sandbox/src/lib.rs` (or passing `--bins` explicitly) will surface per-line coverage in `llvm-cov`.

## Benchmark Results (`sandbox_games`, `--features kratu-jit`, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 15`)

### 1. Arcade Compile + Mount Latency (9 Scripts Across 8 Games)
| Game Cartridge | Median | Target (`<15 ms`) |
|---|---:|---|
| `sky_hopper` | **13.884 ms** | PASS (`<15 ms`) |
| `neon_breaker` | **17.963 ms** | Slightly over (Cranelift JIT cost) |
| `cyber_snake` | **18.614 ms** | Slightly over |
| `marble_labyrinth` | **19.325 ms** | Slightly over |
| `orbital_td` | **21.318 ms** | Over (large 3D script) |
| `astro_vector` | **24.892 ms** | Over |
| `dungeon_tactics` | **28.587 ms** | Over (largest single-file script) |
| `coliseum_fx + coliseum` (2-file DAG) | **31.151 ms** | Two modules compiled sequentially |

### 2. Steady-State Headless 60 Hz Frame Tick (`app.update()`)
| Game | Median / Frame | Headroom vs 16.67 ms (60 Hz) |
|---|---:|---:|
| `cyber_snake_2d` | **146.41 µs** | `113x` headroom |
| `neon_breaker_2d` | **155.25 µs** | `107x` headroom |
| `orbital_td_3d` | **155.93 µs** | `107x` headroom |
| `coliseum_3d` | **176.52 µs** | `94x` headroom |

### 3. JIT vs. Transpiled Rust (10-Tick Step Parity)
| Benchmark | JIT (10 ticks) | Transpiled Rust (10 ticks) | Ratio |
|---|---:|---:|---|
| `orbit_cube` | **835.66 µs** | **611.82 µs** | `1.37x` |
| `combat_arena` | **1.223 ms** | **1.275 ms** | `0.96x` (parity) |

## Reports & Suggestions
1. **Per-function JIT caching for hot-reloads (`18–31 ms` -> `<15 ms`):** Only `sky_hopper` (`13.88 ms`) currently compiles+mounts under the `15 ms` hot-reload budget; the other 7 cartridges take `18.0–31.2 ms` due to full-module Cranelift JIT emission. Hashing individual MIR function bodies and reusing unchanged JIT function code pointers (or using Cranelift `opt_level = "none"` during live edits) would keep interactive reloads well under `15 ms`.
2. **Expose `examples/sandbox/src/lib.rs` & unit-test `arcade.rs`:** `src/bin/arcade.rs` (1,581 lines) currently has `0` unit tests (`parse_initial_cartridge_index`, `format_recent_logs`, `DiskMutationGuard`), and having a thin `lib.rs` would allow `cargo-llvm-cov` to report line coverage for `sandbox` directly.
3. **Quiet `cranelift_jit` INFO log spam in `games_e2e.rs`:** `LogPlugin` captures Cranelift JIT IR logs at `INFO` (~35 MB per test run); filtering `cranelift_jit=warn` in the test `LogPlugin` will tighten CI logs and avoid unnecessary string formatting overhead.
4. **Runtime performance:** Once compiled, all 2D and 3D arcade games tick headlessly in **146–177 µs/frame** (<1.1% of a 60 Hz frame budget) and match transpiled Rust within **0.96x–1.37x**.
