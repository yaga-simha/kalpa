# Commit Benchmark & Coverage Report: `a5a7c52`

- **Commit:** `a5a7c52beb4e6896ea7a45c9bddaf6490acdc198`
- **Title:** `test(kalpa_runtime): fix hotswap regression, expand inspector/lifecycle/state tests and KPI benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:49:50+05:30`
- **Changed Files (11 files, +2,141 / -1 lines):**
  - `crates/kalpa_runtime/Cargo.toml` (+5, added `runtime_subsystems` bench)
  - `crates/kalpa_runtime/benches/mod_heap.rs` (+59/-1)
  - `crates/kalpa_runtime/benches/runtime_subsystems.rs` (+259)
  - `crates/kalpa_runtime/src/{assets,lifecycle,logging,states}.rs` & `src/ffi/tests.rs` (+664 unit tests)
  - `crates/kalpa_runtime/tests/common/mod.rs` (+8) & `tests/signed_trust.rs` (+4) — fixed `topology_changing_hotswap_does_not_rerun_startup`
  - `crates/kalpa_runtime/tests/runtime_coverage.rs` (+1,143)

## Regression Fix Summary
- **Bug:** `kratu_e2e::topology_changing_hotswap_does_not_rerun_startup` failed intermittently (`Vec3(8.0, 10.0, 0.0)` instead of `Vec3(5.0, 5.0, 0.0)`).
- **Root Cause:** `TestApp::minimal()` / `TestApp::with_asset_dir()` used Bevy's default `TimeUpdateStrategy::Automatic` (wall-clock delta). Under parallel test CPU load, JIT compilation exceeded `15.625 ms` (64 Hz `Time<Fixed>`), causing `app.update()` to step `FixedUpdate` once before `app.run_fixed()` stepped it a second time.
- **Fix:** Switched test harnesses to `TimeUpdateStrategy::ManualDuration(Duration::ZERO)`. All 13 `kratu_e2e` tests now pass deterministically.

## Test & Coverage Metrics (`cargo llvm-cov -p kalpa_runtime --features kratu-jit,signed-mods --no-clean --summary-only`)

- **Tests (`--features kratu-jit,signed-mods`):** `49` (`48` pass, `1` fail) -> **`62`** passing (`33` unit + `5` `helper_dll_e2e` + `13` `kratu_e2e` + `6` `runtime_coverage` + `5` `signed_trust`) + `2` doctests (`14` ignored). Default features: **`43`** passing + `2` doctests.
- **Isolation Check:** `! (cargo tree -p kalpa_runtime -e normal | grep -qiE 'egui|feathers|bevy_ui|bevy_scene')` -> PASS.

| Module | Regions | Functions | Lines |
|---|---:|---:|---:|
| `states.rs` | 99.12% | 100.00% | **98.83%** (341) |
| `trust.rs` | 97.23% | 95.24% | **99.42%** (173) |
| `logging.rs` | 96.84% | 94.74% | **96.08%** (153) |
| `lifecycle.rs` | 95.99% | 96.97% | **94.43%** (359) |
| `ffi/jit_loader.rs` | 94.63% | 93.33% | **94.86%** (350) |
| `ffi/registry.rs` | 91.09% | 89.22% | **93.90%** (1,131) |
| `ffi/lifecycle_ffi.rs` | 92.25% | 90.99% | **93.66%** (1,072) |
| `assets.rs` | 89.90% | 93.75% | **90.23%** (829) |
| `ffi/chunk_push.rs` | 87.27% | 94.12% | **87.70%** (512) |
| `ffi/host_api.rs` | 84.57% | 88.89% | **88.01%** (517) |
| `ffi/mod_heap.rs` | 85.65% | 91.67% | **86.61%** (127) |
| `ffi/cmd_replay.rs` | 77.62% | 82.35% | **77.50%** (800) |
| **Crate TOTAL** | **89.63%** (9,986) | **91.32%** (599) | **90.75%** (6,466) |

## Benchmark Results on `main`

### `mod_heap` (`--warm-up-time 1 --measurement-time 2 --sample-size 20`)
| Benchmark | Median | Notes |
|---|---:|---|
| `single_alloc_dealloc/{64,256,4096}` | **12.60 ns** / **12.67 ns** / **12.58 ns** | Flat O(1) `TalcLock` speed |
| `ring_256x256B_churn` | **3.147 µs** | ~12.3 ns per alloc+free |
| `alloc_realloc_dealloc_128_to_1024B` | **12.74 ns** | — |
| `drop_2MiB_across_1024_leaked_allocs` | **540.87 ns** | O(1) bulk slab teardown |
| `multi_size_fragmentation_256` *(new)* | **4.965 µs** | Mixed 16B..4KiB churn |
| `quota_boundary_rejection_64kib` *(new)* | **4.419 ns** | Fast quota-exceeded rejection |

### `runtime_kpis` (`--features kratu-jit`, idle CPU re-check for `chunk_view_jit_vs_native`)
| Benchmark | Median | KPI / Ratio |
|---|---:|---|
| `vec_jit_par/10000` vs `vec_native_par/10000` | **33.79 µs** vs **26.24 µs** | `1.29x` (pre-Slice-4 scalar JIT) |
| `trig_jit_par/10000` vs `trig_native_par/10000` | **200.19 µs** vs **82.74 µs** | `2.42x` (`extern` `sinf`/`cosf` overhead) |
| `vec_jit_par/100000` vs `vec_native_par/100000` | **154.91 µs** vs **91.56 µs** | `1.69x` |
| `trig_jit_par/100000` vs `trig_native_par/100000` | **1.263 ms** vs **358.88 µs** | `3.52x` |
| `cmd_writer_encode_{spawn_batch,insert}_1000` | `947.14 ns` / `15.99 µs` | (Note: full sequential suite saw thermal variance vs baseline `641 ns` / `11.5 µs`) |
| `jit_replay_{spawn_batch,insert}_1000` | `617.37 µs` / `896.57 µs` | Baseline idle: `141.37 µs` / `336.31 µs` |
| `cube_{fresh,hot_swap}_compile_and_load` | `6.27 ms` / `5.86 ms` | `< 15 ms` PASS (baseline idle: `4.19 ms` / `4.09 ms`) |
| `arena_{fresh,hot_swap}_compile_and_load` | `6.78 ms` / `6.94 ms` | `< 15 ms` PASS (baseline idle: `4.90 ms` / `4.96 ms`) |

### `runtime_subsystems` (`--features kratu-jit,signed-mods`, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 20`)
| Benchmark | Median |
|---|---:|
| `runtime_host_schema/build_host_schema` | **1.135 µs** |
| `runtime_inspector_ext/read_write_transform_pod` | **34.16 ns** |
| `runtime_inspector_ext/read_write_dynamic_component_pod` | **36.95 ns** |
| `runtime_dynamic_states/transition_and_despawn_1000_entities` | **20.92 µs** |
| `runtime_logging/push_512_entries_wraparound` | **11.86 µs** |
| `runtime_logging/layer_capture_and_drain_512` | **52.42 µs** |
| `runtime_ed25519_verify/verify_kratu_inline_envelope` | **38.08 µs** |
| `runtime_ed25519_verify/verify_binary_bundle_envelope` | **37.88 µs** |

## Reports & Suggestions
1. **Slice 4 SIMD + inline minimax `sin`/`cos` priority:** `vec_jit_par` (`1.29x–1.69x` native) and `trig_jit_par` (`2.42x–3.52x` native) demonstrate clear headroom for Slice 4's `f32x4` Cranelift SIMD vectorization and inline minimax `sin`/`cos` to hit the `<= 1.15x` native KPI.
2. **Schedule `KalpaInputSet.after(bevy::input::InputSystems)`:** In `lifecycle.rs`, `refresh_input_snapshot` runs in `KalpaInputSet` without an explicit `.after(InputSystems)` constraint, forcing headless tests (and potentially windowed apps) to rely on registration order for same-frame `ButtonInput` visibility.
3. **Clear stale upstream `Failed` status on partial cascade recovery (`assets.rs`):** When a cascade fixes an upstream module (`left`) while downstream (`top`) still fails, clear `left`'s prior `Failed` status if `left` compiled cleanly and holds an active LKG so `has_lkg_failure()` clears properly once `top` is fixed.
4. **Raise `ffi/cmd_replay.rs` coverage (`77.50%`):** Currently the lowest-covered file in `kalpa_runtime`; add unit tests targeting malformed command buffer error paths (`ERR_INVALID_ARG`, dangling `TempSlot`, observer recursion limit edge cases).
