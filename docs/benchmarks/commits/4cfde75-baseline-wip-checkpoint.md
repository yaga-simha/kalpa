# Commit Benchmark & Coverage Report: `4cfde75`

- **Commit:** `4cfde7558ee3848b46c79669a478a72687e69022`
- **Title:** `feat(ved,cli,wasm): checkpoint VEd overlay, kalpa CLI, Kratu WASM backend, and runtime inspector APIs`
- **Branch:** `main`
- **Committed At:** `2026-11-28T21:41:08+05:30`
- **Scope:** Baseline checkpoint of 54 files (`+22,052 / -910` lines) introducing `crates/ved`, `crates/kalpa_cli`, `crates/kratu/src/wasm/`, `crates/kalpa_runtime/src/ffi/wasm_loader.rs`, `KalpaInspectorExt` (`crates/kalpa_runtime/src/ffi/registry.rs`), `examples/sandbox/web/`, and `scripts/serve-wasm.sh`.

## Baseline Test & Coverage Snapshot (Before QA Expansion)

| Crate | Tests (Baseline) | Regions Cover | Functions Cover | Lines Cover | Notes |
|---|---:|---:|---:|---:|---|
| `kalpa_abi` | 10 (6 unit + 4 `formal`) + 5 doctests | 98.19% (938) | 98.04% (51) | 99.14% (579) | Already strong; missed 5 lines & C99 header drift check |
| `kalpa_sync` | 5 unit + 1 doctest | 84.30% (930) | 73.85% (65) | 83.92% (684) | `material.rs` at 42.61% lines; no bench suite |
| `kalpa_runtime` | 49 (48 pass, 1 fail in `kratu_e2e`) + 2 doctests | — | — | — | `topology_changing_hotswap_does_not_rerun_startup` flaked (`Vec3(8, 10, 0)` vs `Vec3(5, 5, 0)`) |
| `kratu` | 103 (37 unit + 66 integ) + 10 doctests | 81.34% (50,594) | 89.90% (2,108) | 83.82% (25,551) | `const_eval.rs` 62.47%, `wasm/emit.rs` 66.98%, `jit/expr.rs` 72.81% |
| `kratu_lsp` | 2 unit | 70.87% (2,667) | 75.32% (158) | 55.96% (2,039) | `docs.rs` 37.75%, `main.rs` 67.51%; no bench suite |
| `kalpa_cli` | 6 (3 unit + 3 E2E) | 55.76% (2,767) | 71.79% (78) | 58.72% (1,761) | `workflow.rs` 37.80%, `scaffold.rs` 54.98%, `doctor.rs` 60.64% |
| `ved` | 5 unit (`camera.rs` only) | 4.52% (9,412) | 5.21% (365) | 5.95% (6,711) | `entity_tab.rs`, `overlay.rs`, `systems_world_tabs.rs`, `theme.rs` all at 0.00% |
| `sandbox` | 0 default / 17 `kratu-jit` | — | — | — | Default build had 0 tests; 0 benches |

## Baseline Benchmark Snapshot (3 Pre-Existing Criterion Suites)

Measured on `4cfde75` with `--warm-up-time 1 --measurement-time 2 --sample-size 20`:

### `kalpa_runtime` — `mod_heap`
| Benchmark | Median |
|---|---|
| `single_alloc_dealloc/64` | 12.97 ns |
| `single_alloc_dealloc/256` | 12.94 ns |
| `single_alloc_dealloc/4096` | 12.84 ns |
| `ring_256x256B_churn` | 3.210 µs |
| `alloc_realloc_dealloc_128_to_1024B` | 13.22 ns |
| `drop_2MiB_across_1024_leaked_allocs` | 580.75 ns |

### `kalpa_runtime` (`--features kratu-jit`) — `runtime_kpis`
| Benchmark | Median |
|---|---|
| `vec_jit_par/10000` vs `vec_native_par/10000` | 37.95 µs vs 38.32 µs (`0.99x`) |
| `trig_jit_par/10000` vs `trig_native_par/10000` | 219.76 µs vs 93.67 µs (`2.35x`) |
| `vec_jit_par/100000` vs `vec_native_par/100000` | 171.29 µs vs 106.07 µs (`1.61x`) |
| `trig_jit_par/100000` vs `trig_native_par/100000` | 1.300 ms vs 427.89 µs (`3.04x`) |
| `cmd_writer_encode_spawn_batch_1000` | 641.25 ns |
| `cmd_writer_encode_insert_1000` | 11.54 µs |
| `jit_replay_spawn_batch_1000` | 141.37 µs |
| `jit_replay_insert_1000` | 336.31 µs |
| `cube_fresh_compile_and_load` / `cube_hot_swap` | 4.194 ms / 4.093 ms |
| `arena_fresh_compile_and_load` / `arena_hot_swap` | 4.898 ms / 4.961 ms |

### `kratu` — `kratu_pipeline`
| Benchmark | Median |
|---|---|
| `cube_e2e_parse_analyze_jit` / `cube_jit_only` | 4.144 ms / 3.734 ms |
| `cube_transpile_rust` | 35.211 ms |
| `arena_e2e_parse_analyze_jit` / `arena_jit_only` | 7.955 ms / 8.035 ms |
| `arena_transpile_rust` | 54.125 ms |
| `hologram_e2e_parse_analyze_jit` / `hologram_jit_only` | 3.736 ms / 3.278 ms |
| `hologram_transpile_rust` | 66.006 ms |

## Reports & Suggestions
1. **Unformatted vs `rustfmt` transpile regression:** Commit `00d4417` enabled `rustfmt --edition 2024` inside `kratu::transpile_rust` by default, increasing `cube_transpile_rust` from sub-100 µs to `35.2 ms` (`+74,211%` vs prior baseline). Check-only callers (`kalpa transpile --check`, `kratu-transpile --check`) should skip spawning `rustfmt`.
2. **Test gaps on newly landed crates:** `ved` (5.95% line coverage), `kalpa_cli` (58.72%), `kratu_lsp` (55.96%), `kalpa_sync::material` (42.61%), and `kratu::wasm` (66.98% in `wasm/emit.rs`) lacked sufficient automated regression coverage.
3. **Nondeterministic fixed-timestep harness:** `kalpa_runtime::tests::common::TestApp` used `TimeUpdateStrategy::Automatic`, causing `topology_changing_hotswap_does_not_rerun_startup` to fail whenever JIT compilation exceeded `15.625 ms`.
