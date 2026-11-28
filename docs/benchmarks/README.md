# Kalpa Benchmark & Coverage Reports (`main`-Only Automation)

Automatic per-commit benchmarking and report generation is scoped **exclusively to the `main` branch** so feature development on topic branches is never stalled by Criterion runs.

## Branching & Hook Workflow

1. **Develop new features on a dedicated branch** (for example `git checkout -b feat/my-feature`).
   - On any branch other than `main`, both [`.githooks/post-commit`](../../.githooks/post-commit) and [`scripts/bench-report.sh`](../../scripts/bench-report.sh) exit `0` immediately (`< 1 ms`).
2. **Merge/land onto `main`** when ready:
   - Run [`scripts/install-git-hooks.sh`](../../scripts/install-git-hooks.sh) once to enable `.githooks/`.
   - Commits or merges landing on `main` automatically run `scripts/bench-report.sh --commit HEAD --quick` for the crates touched by that commit and write a report under `docs/benchmarks/commits/`.
   - Set `KALPA_AUTO_BENCH=0` to temporarily skip hook execution on `main`, or pass `--force` to `scripts/bench-report.sh` to benchmark manually on another branch.

## Manual Commands

```bash
# Benchmark and generate a report for HEAD on main (touched crates only)
./scripts/bench-report.sh

# Full 8-crate benchmark + llvm-cov summary on main
./scripts/bench-report.sh --all --with-cov

# Benchmark a single crate manually on any branch
./scripts/bench-report.sh --crate kratu --force
```

## Per-Commit Reports on `main`

| Commit | Title | Crate / Scope | Report |
|---|---|---|---|
| `4cfde75` | `feat(ved,cli,wasm): checkpoint VEd overlay, kalpa CLI, Kratu WASM backend, and runtime inspector APIs` | Baseline (all 8 crates) | [4cfde75-baseline-wip-checkpoint.md](commits/4cfde75-baseline-wip-checkpoint.md) |
| `e14cda0` | `chore(bench): add main-branch-only per-commit benchmark and coverage report tooling` | Tooling & Git hooks | [e14cda0-main-only-bench-tooling.md](commits/e14cda0-main-only-bench-tooling.md) |
| `f9e0291` | `test(kalpa_abi): expand ABI wire tests, C99 header parity, and zero-dep wire benchmarks` | `kalpa_abi` | [f9e0291-kalpa-abi.md](commits/f9e0291-kalpa-abi.md) |
| `02f57e2` | `test(kratu): expand WASM/fmt/lint/compiler tests and full-pipeline benchmarks` | `kratu` | [02f57e2-kratu.md](commits/02f57e2-kratu.md) |
| `6a9855f` | `test(kratu_lsp): extract lib, expand LSP protocol tests, and add latency benchmarks` | `kratu_lsp` | [6a9855f-kratu-lsp.md](commits/6a9855f-kratu-lsp.md) |
| `871d321` | `test(kalpa_cli): expand scaffold/template/workflow/doctor tests and CLI benchmarks` | `kalpa_cli` | [871d321-kalpa-cli.md](commits/871d321-kalpa-cli.md) |
| `9ee5836` | `test(kalpa_sync): expand hot/cold sync, COW cache, shader key tests and sync benchmarks` | `kalpa_sync` | [9ee5836-kalpa-sync.md](commits/9ee5836-kalpa-sync.md) |
| `a5a7c52` | `test(kalpa_runtime): fix hotswap regression, expand inspector/lifecycle/state tests and KPI benchmarks` | `kalpa_runtime` | [a5a7c52-kalpa-runtime.md](commits/a5a7c52-kalpa-runtime.md) |
| `406f896` | `test(ved): add headless overlay, focus, entity/systems/world tab tests and VEd benchmarks` | `ved` | [406f896-ved.md](commits/406f896-ved.md) |
| `20b747e` | `test(sandbox): add asset/codegen tests, multi-reload stress tests, and 8-game arcade benchmarks` | `sandbox` | [20b747e-sandbox.md](commits/20b747e-sandbox.md) |
| `fdc9f20` | `bench(runtime,sync,sandbox): add head-to-head Native Bevy vs Kalpa+Kratu JIT benchmarks` | `kalpa_runtime`, `kalpa_sync`, `sandbox` (Native vs. JIT & 3-Way) | [fdc9f20-native-vs-jit.md](commits/fdc9f20-native-vs-jit.md) |

## Head-to-Head Native Bevy vs. Kalpa + Kratu JIT Highlights (`fdc9f20`)

| Dimension | Benchmark | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---|---:|---:|---:|
| Serial Query | `serial_vec_integrate / 10k` | `31.73 µs` | `33.07 µs` | **`1.04×`** |
| Parallel Query | `par_vec_integrate / 10k` | `25.10 µs` | `33.78 µs` | **`1.35×`** |
| Parallel Trig + FFI | `par_trig_orbit / 100k` | `359.45 µs` | `1.232 ms` | **`3.43×`** |
| Packed Reduction | `reduce_sum / 100k` | `121.67 µs` | `83.15 µs` | **`0.68×`** (`1.46×` faster) |
| State Exit Teardown | `state_despawn_on_exit / 1k` | `70.42 µs` | `48.49 µs` | **`0.69×`** (`1.45×` faster) |
| FSM Transitions | `fsm_transition / 1k` | `8.57 µs` | `10.66 µs` | **`1.24×`** |
| Structural `Insert` | `insert_component / 1k` | `46.06 µs` | `320.14 µs` | **`6.95×`** |
| Arena Bulk Drop | `ModHeap` (`2 MiB / 1,024` leaked) vs. `std::alloc` | `17.34 µs` | `576.70 ns` | **`0.033×`** (`30.1×` faster) |
| 3-Way Game Loop | `orbit_cube` (10 ticks) | `501.48 µs` (`504.93 µs` transp.) | `682.76 µs` | **`1.36×`** (`1.01×` transp.) |
| 3-Way Game Loop | `combat_arena` (10 ticks) | `1.056 ms` (`1.023 ms` transp.) | `1.002 ms` | **`0.95×`** (`0.97×` transp.) |

## 8-Crate Test, Coverage & Benchmark Matrix (`main`)

| Crate | Tests (Before -> After) | Line Coverage (`llvm-cov`) | Benchmark Targets | Key Headline Metrics |
|---|---:|---:|---|---|
| `kalpa_abi` | 10 -> **20** (+5 doctests) | 99.14% -> **99.65%** (100% fn) | `abi_wire` (zero-dep) | `spawn_batch_1000` **635 ns** (`34.3 GiB/s`), `decode_walk` **2.37 ns** |
| `kalpa_sync` | 5 -> **18** (+1 doctest) | 83.92% -> **95.62%** (`material.rs` +47 pp) | `sync_pipeline` | `10k noop` **26.56 µs** (`2.75×` native), `10k owned` **215.62 µs**, `meshes_1000` **2.17 ms** |
| `kalpa_runtime` | 49 (1 fail) -> **62** (0 fail) | **90.75%** (6,466 lines) | `mod_heap`, `runtime_kpis`, `native_vs_jit`, `runtime_subsystems` | `ModHeap drop` **576.7 ns** (`30.1×` native), `reduce/100k` **0.68×**, `serial/10k` **1.04×** |
| `kratu` | 103 -> **116** (+10 doctests) | **82.88%** (28,010 lines) | `kratu_pipeline`, `kratu_subsystems` (48) | `cube JIT` **3.46 ms**, `WASM` **26–346 µs**, `rustfmt` **30–38 ms** |
| `kratu_lsp` | 2 -> **11** | 55.96% -> **78.35%** (`docs.rs` 100%) | `lsp_latency` (14) | `cube didChange` **176 µs**, `arena` **242 µs**, `hover` **2.6–3.6 µs** |
| `kalpa_cli` | 6 -> **31** | 58.72% -> **91.11%** (`workflow.rs` +50 pp) | `cli_ops` (11) | `scaffold_3d` **381 µs**, `fmt_8` **554 µs**, `transpile_check_8` **257 ms** |
| `ved` | 5 -> **28** | 5.95% -> **45.89%** (`theme` 100%, `cam` 98%) | `ved_overhead` (10) | `collapsed_idle` **499–510 µs** (flat 1k->10k = O(archetypes)) |
| `sandbox` | 0 def / 17 jit -> **9 def / 29 jit** | — (binary-only crate) | `sandbox_games` (18) | `orbit_cube` **1.36×** native (`1.01×` transp.), `combat_arena` **0.95×** native (`0.97×` transp.) |

## Prioritized Cross-Crate Roadmap & Suggestions

1. **Eliminate `rustfmt` subprocess in check/preview transpile paths (`kratu`, `kalpa_cli`):** Saves ~30–40 ms per file (`~250 ms` across 8 scripts in `kalpa transpile --check`).
2. **Slice 4 Cranelift optimization (`kratu`, `kalpa_runtime`, `sandbox`):** Land `f32x4` SIMD + inline minimax `sin`/`cos` to pull `vec_jit_par` (`1.29x–1.69x`) and `trig_jit_par` (`2.42x–3.52x`) under the `<= 1.15x` native KPI, and add per-function JIT caching or `opt_level = "none"` so flagship 280+ line arcade games (`18–31 ms`) stay under the `<15 ms` hot-reload budget.
3. **Eliminate redundant `RecordSlice::new` zero-fill (`kalpa_abi`):** Zero only headers and trailing `<16 B` padding instead of `buf.fill(0)` across entire `SpawnBatch` columns.
4. **Add procedural `Mesh` weak cache (`kalpa_sync`):** Cut `sync_meshes_1000` (`2.17 ms`) and enable GPU instancing on identical primitive meshes.
5. **Decouple `ved` filter input from `VedDrawerBody` rebuilds & add `KalpaInputSet.after(InputSystems)` (`ved`, `kalpa_runtime`):** Eliminates `2.0–2.6 ms` UI tree respawns per filter keystroke and guarantees deterministic same-frame `InputSnapshot` updates.
6. **Close remaining file-level coverage gaps:** Target `crates/kratu/src/wasm/emit.rs` (59.99%), `crates/ved/src/entity_tab.rs` (31.50% widget callbacks), `crates/kalpa_runtime/src/ffi/cmd_replay.rs` (77.50%), and `examples/sandbox/src/bin/arcade.rs` (0 unit tests).
