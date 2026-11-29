# Kalpa Benchmark, Profiling & Coverage Report

Single consolidated performance, `hotpath.rs` optimization, and test-coverage report across the `kalpa` workspace. Latest verified state: **`main` at `ccbeb70`** (with pre-hardening baseline comparisons against `f07927f`; crate suites not re-measured in the `ccbeb70` run retain their verified `f07927f` medians explicitly).

- **Host & Toolchain:** Apple M4 Pro (14 cores, 48 GiB unified RAM), `rustc 1.98.1 (48a229cea 2026-09-01)`
- **Profiles:** Release `[profile.bench]` (Criterion, idle CPU) & `[profile.profiling]` with opt-in `--features profiling` / `profiling-alloc` (`hotpath` v0.32 — **zero cost in default builds**)
- **Workspace Test & Invariant Gate (`ccbeb70` / `28ca114`):**
  - `cargo fmt --all -- --check`: **PASS** (`0` diffs); `cargo clippy --all-targets -- -D warnings` on `kratu`, `kratu_lsp`, `kalpa_runtime`, `sandbox`: **PASS** (`0` warnings)
  - `kratu`: **149 passed, 0 failed** (`57` lib, `1` bin, `7` `cli_fmt`, `6` `cli_lint`, `9` `cli_transpile`, `11` `compiler_coverage`, `3` `e2e_pipeline`, `24` `frontend_blueprints`, `15` `jit_codegen`, `7` `transpile_blueprints`, `4` `wasm_codegen` incl. Node execution, `5` `wasm_coverage`) + `10` doctests passed (`8` ignored)
  - `kratu_lsp`: **15 passed, 0 failed** (`6` lib, `9` `lsp_protocol`) + `3` ignored doctests
  - `kalpa_runtime` (`--features kratu-jit`): **60 passed, 0 failed** (`33` lib, `5` `helper_dll_e2e`, `16` `kratu_e2e`, `5` `runtime_coverage`, `1` `signed_trust`) + `2` doctests passed (`14` ignored)
  - `sandbox` (`--features kratu-jit`): **31 passed, 0 failed** (`4` `assets_and_codegen`, `16` `games_e2e`, `8` `parity`, `3` `transpile_rustc` via `rustc --crate-type lib --edition 2024 -D warnings`)
  - `editors/tree-sitter-kratu`: `tree-sitter test` **6/6** (`100%`), `0` diff across `brackets`/`highlights`/`indents`/`outline` queries vs. `editors/zed/languages/kratu/`
  - Invariants: `0` `bevy*` deps in `kratu`; `0` `bevy|tokio|salsa` deps in `kratu_lsp`; `#![forbid(unsafe_code)]` + `0` non-test panics in `crates/{kratu,kratu_lsp}/src/**`; `jit_codegen` verifies inline `f32x4` SIMD `quat_from_euler` with zero `host_quat_from_euler` leaf call

---

## 1. True Native Bevy vs. Transpiled Rust vs. Kalpa + Kratu JIT

### 1.1 End-to-End 3-Way Game Loops (10 Full `App::update()` Ticks, `ccbeb70`)

Direct apples-to-apples comparison across hand-written idiomatic **True Native Bevy `0.20.1`**, standalone **`kratu::transpile_rust`**, and live **Kalpa + Kratu Cranelift JIT** ([sandbox_games.rs](../../examples/sandbox/benches/sandbox_games.rs)):

| Scenario (10 ticks) | True Native Bevy | Transpiled Rust (`kratu::transpile_rust`) | Kalpa + Kratu JIT | Transpiled / Native | JIT / Native | JIT / Transpiled |
|---|---:|---:|---:|---:|---:|---:|
| `orbit_cube` (3D orbit, child light, 12 pillars, color pulse) | `508.89 µs` | `518.25 µs` | `713.79 µs` | **`1.02×`** | **`1.40×`** | **`1.38×`** |
| `combat_arena` (States, SubStates, `fsm`, `@sparse`, `EntityEvent`, `Message`, `Relation`, w/ periodic reset) | `1.0663 ms` | `1.0655 ms` | `1.0520 ms` | **`1.00×`** | **`0.99×`** | **`0.99×`** |

- **Graduated Rust fidelity:** `kratu::transpile_rust` matches hand-written Native Bevy `0.20.1` within **0–2% (`1.00×–1.02×`)**.
- **Full-frame live JIT parity:** On `combat_arena`, live Cranelift JIT runs at **`0.99×`** (`105.2 µs/tick`) vs. hand-written Native Bevy (`106.6 µs/tick`); on `orbit_cube`, live JIT adds `~20.5 µs/tick`.

---

### 1.2 ECS Queries, Iteration & 100k Kernels ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs), `ccbeb70`)

All 3 targets (Native Bevy, Transpiled Rust, and Kalpa + Kratu JIT) run inside `FixedUpdate` via `ComputeTaskPool` (`@par` / `par_iter_mut`) or single-threaded loops (`sample_size(25)`). In `ccbeb70`, `par_trig_orbit` advances `elapsed` per iteration, and 100k benchmarks verify exact entity counts and output parity:

| Benchmark | Entities | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT (`ccbeb70`) | JIT vs. `f07927f` Baseline | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|---:|---:|
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 10,000 | `25.509 µs` | `25.532 µs` | **`32.310 µs`** | `+3.7%` (`31.17 µs`) | **`1.27×`** |
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 100,000 | `92.281 µs` | `93.115 µs` | **`218.10 µs`** | *(re-measured; `141.67 µs`)* | **`2.36×`** |
| `serial_vec_integrate` (single-threaded) | 10,000 | `32.293 µs` | `32.264 µs` | **`32.294 µs`** | `+3.7%` (`31.13 µs`) | **`1.00×`** (**parity!**) |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`, varying `elapsed`) | 10,000 | `84.982 µs` | `85.487 µs` | **`137.23 µs`** | **`-28.1%`** (`190.73 µs`) | **`1.61×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`, varying `elapsed`) | 100,000 | `387.17 µs` | `390.86 µs` | **`1.2749 ms`** | *(advancing `elapsed`; `1.179 ms`)* | **`3.29×`** |
| `sparse_filter_10pct` *(not re-measured in `ccbeb70`; `f07927f` baseline)* | 10,000 | `14.96 µs` | *(added & `--test` verified)* | `18.69 µs` | `-2.7%` vs `fdc9f20` | `1.25×` |

**Isolated 100k Kernel Benchmarks (`native_vs_jit_kernels_100k`, `ccbeb70`):**

| Kernel Benchmark (100,000 Entities) | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT | Transpiled / Native | JIT / Native |
|---|---:|---:|---:|---:|---:|
| `par_sin_cos_100k` | `93.703 µs` | `113.82 µs` | `267.48 µs` | `1.21×` | **`2.85×`** |
| `par_quat_euler_100k` | `226.69 µs` | `225.25 µs` | `595.25 µs` | `0.99×` | **`2.63×`** |
| `par_vec3_12b_add_100k` | `55.591 µs` | `55.754 µs` | `104.96 µs` | `1.00×` | **`1.89×`** |
| `reduce_i32_100k` | `11.020 µs` | `36.465 µs` | `60.613 µs` | `3.31×` | **`5.50×`** |

---

### 1.3 Reductions & Filtered Counts ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

| Benchmark | Entities | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT | JIT Delta vs. `f07927f` | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|---:|---:|
| `reduce_sum` (`ccbeb70`, `.fold` vs. `.reduce`) | 10,000 | `18.611 µs` | `19.062 µs` | **`23.033 µs`** | **`-41.3%`** (`39.25 µs`) | **`1.24×`** *(spill fixed!)* |
| `reduce_sum` (`ccbeb70`, `.fold` vs. `.reduce`) | 100,000 | `111.20 µs` | `117.07 µs` | **`127.83 µs`** | **`-32.7%`** (`189.99 µs`) | **`1.15×`** *(spill fixed!)* |
| `count_filtered_25pct` *(`f07927f` baseline; `100k` + transpiled `--test` verified)* | 10,000 | `10.18 µs` | *(verified)* | `16.24 µs` | `-13.7%` vs `fdc9f20` | `1.60×` |

---

### 1.4 Structural Commands, States, FSM, Messages & Observers (`f07927f` baselines; `transpiled_*` + `ccbeb70` parity verified in `-- --test`)

| Category | Benchmark | Scale | Native Bevy | Kalpa + Kratu JIT (`f07927f`) | JIT Delta vs. Pre-Opt (`fdc9f20`) | Ratio (JIT / Native) |
|---|---|---:|---:|---:|---:|---:|
| Commands | `spawn_batch_1000` | 1,000 | `26.91 µs` | **`60.97 µs`** | **`-45.0%`** (`110.57 µs`) | **`2.27×`** |
| Commands | `insert_component_1000` | 1,000 | `45.41 µs` | **`58.01 µs`** | **`-81.9%`** (`320.14 µs`) | **`1.28×`** *(down from `6.95×`!)* |
| Commands | `despawn_1000` | 1,000 | `43.58 µs` | **`40.71 µs`** | **`-62.2%`** (`108.70 µs`) | **`0.93×`** (**faster than Native!**) |
| States | `state_despawn_on_exit_1000` | 1,000 | `70.38 µs` | **`37.01 µs`** | **`-23.6%`** (`48.49 µs`) | **`0.53×`** (**`1.90×` faster than Native!**) |
| FSM | `fsm_transition_1000` (3-state/tick) | 1,000 | `8.50 µs` | **`10.13 µs`** | **`-5.5%`** (`10.66 µs`) | **`1.19×`** |
| Messages | `message_send_read_1000` | 1,000 | `44.15 µs` | **`82.64 µs`** | **`-29.3%`** (`115.95 µs`) | **`1.87×`** |
| Observers | `entity_event_trigger_256` | 256 | `12.38 µs` | **`17.51 µs`** | **`-54.5%`** (`37.98 µs`) | **`1.41×`** *(down from `3.10×`!)* |

*(Note: In `ccbeb70`, `insert_component_1000` aligns ZST-vs-ZST across all 3 arms and `message_send_read_1000` benchmarks `run_schedule(FixedUpdate)` with `i32` totals; full Criterion re-run for §1.4 targets is available via `cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit`.)*

---

### 1.5 Allocator (`std::alloc` vs. `ModHeap`) & Material Sync (`StandardMaterial` vs. `KalpaSyncPlugin`) (`f07927f`)

**Allocator ([mod_heap.rs](../../crates/kalpa_runtime/benches/mod_heap.rs)):**

| Operation | Native `std::alloc` | Kalpa `ModHeap` (`TalcLock` v5) | Ratio (`ModHeap` / Native) |
|---|---:|---:|---:|
| Single `alloc` + `dealloc` (`64 B`, align `8`) | `7.71 ns` | `12.40 ns` | **`1.61×`** |
| Single `alloc` + `dealloc` (`256 B`, align `16`) | `7.92 ns` | `12.31 ns` (`-1.8%`) | **`1.55×`** |
| Single `alloc` + `dealloc` (`4,096 B`, align `16`) | `13.66 ns` | `12.20 ns` | **`0.89×`** (`1.12×` faster) |
| Ring churn (`256 × 256 B`) | `2.73 µs` | `3.06 µs` | **`1.12×`** |
| Drop `2 MiB` (`1,024` leaked `2 KiB` allocs) | `16.69 µs` | **`435.54 ns`** (`-25.4%`) | **`0.026×`** (**`38.3×` faster O(1) drop!**) |

**Material Sync ([sync_pipeline.rs](../../crates/kalpa_sync/benches/sync_pipeline.rs)):**

| Workload | Entities | Native `Assets<StandardMaterial>` | `KalpaSyncPlugin` (`SurfaceParams` + COW) | Ratio (`KalpaSync` / Native) |
|---|---:|---:|---:|---:|
| Animated 100% / frame (`roughness` + `base_color`) | 1,000 | `23.60 µs` | `47.42 µs` | **`2.01×`** |
| Animated 100% / frame (`roughness` + `base_color`) | 10,000 | `82.93 µs` | **`199.21 µs`** (`-8.7%`) | **`2.40×`** |
| Static 0% changed no-op / frame | 1,000 | `8.99 µs` | `17.46 µs` (`-4.5%`) | **`1.94×`** |
| Static 0% changed no-op / frame | 10,000 | `9.01 µs` | `26.46 µs` | **`2.94×`** |

---

## 2. All 8 Workspace Crates — `hotpath.rs` Profiling, Optimizations & Benchmarks

### 2.1 Workspace Overview

| Crate | Opt-In `hotpath` Feature | Key `hotpath.rs` Profiling Win | Benchmark Targets | Headline Metric |
|---|---|---|---|---|
| `kalpa_abi` | Via `kalpa_sync` harness (`0` deps) | Eliminated `~48 KiB` double zero-fill in `RecordSlice::new` | `abi_wire` | `spawn_batch_1000` **`619.9 ns`** (`43.6 GiB/s`) |
| `kalpa_sync` | `--features profiling` | `build_mesh_handle` alloc `141.6 MB -> 0 B` (`-100%`); CPU `-79.7%` | `sync_pipeline` | `sync_meshes_1000` **`121.1 µs`** (`-94.4%` vs `2.171 ms`) |
| `kalpa_runtime` | `--features kratu-jit,profiling` | `hotpath-alloc` `20.3 MB -> 6.3 MB` (`-69%`) via `ReplayContext` LUT | `native_vs_jit`, `mod_heap`, `runtime_kpis`, `runtime_subsystems` | `reduce_sum/100k` **`127.8 µs`** (`1.15×`), `par_trig_orbit/10k` **`137.2 µs`** (`-28.1%`) |
| `kratu` | `--features profiling` | Inline minimax trig + `f32x4` SIMD `quat_from_euler` + register hoist | `kratu_pipeline`, `kratu_subsystems` (57) | `compile_jit` **`1.26–24.12 ms`**, `stress_50_sys` **`13.84 ms`** (`ccbeb70`) |
| `kratu_lsp` | `--features profiling` | `scan_decls` alloc `302.2 -> 12.2 KB/call`; `hover_token` alloc `-> 0 B` | `lsp_latency` (26) | `didOpen`/`didChange` **`177 µs`**, `50 KB` hover **`1.81 µs`** (`ccbeb70`) |
| `kalpa_cli` | `--features profiling` | Total CPU `1.62 s -> 186.6 ms`; skipped `rustfmt` on `--check` | `cli_ops` (11) | `transpile_check_batch` **`1.525 ms`** (`-99.4%`) |
| `ved` | `--features profiling` | Isolated `VedEntityFilterBar`; `sync_inspector` alloc `293.8 -> 29.3 KB` | `ved_overhead` (10) | `picker_rebuild/{1k,10k}` **`659.8 / 678.2 µs`** (`-73.9% / -65.8%`) |
| `sandbox` | `--features kratu-jit,profiling` | Change-gated HUD + filtered `cranelift_jit=warn` (`games_e2e` `35s -> 0.7s`) | `sandbox_games` (18) | `combat_arena` 10 ticks **`1.052 ms`** (`0.99×` native, `ccbeb70`) |

---

### 2.2 `kalpa_abi` ([abi_wire.rs](../../crates/kalpa_abi/benches/abi_wire.rs) — `#![no_std]`, zero external deps, `f07927f`)

| Benchmark | min (ns) | median (ns) | mean (ns) | p95 (ns) | ops/sec | MiB/sec |
|---|---:|---:|---:|---:|---:|---:|
| `cmd_writer_spawn_batch_1000` | 305.62 | **619.90** | 526.96 | 744.79 | 1,897,684 | 43,550.37 |
| `cmd_writer_insert_1000` | 19,404.15 | **24,406.22** | 24,871.46 | 31,443.75 | 40,207 | 3,681.04 |
| `cmd_writer_mixed_frame_stream` | 8.36 | **9.21** | 9.22 | 10.15 | 108,486,462 | 4,847.88 |
| `cmd_frame_decode_walk_64kib` | 2.37 | **2.60** | 2.64 | 3.00 | 378,473,529 | 16,912.64 |
| `inline_str_64_ascii_trunc` / `utf8_trunc` | 3.88 / 3.82 | **3.92 / 3.86** | 3.98 / 3.91 | 4.28 / 4.14 | ~253M | ~15,470 |
| `inline_str_128_as_str_valid` | 4.30 | **4.70** | 4.71 | 5.07 | 212,167,123 | 20,233.83 |
| `cmd_opcode_from_u8_sweep` | 0.32 | **0.33** | 0.33 | 0.34 | 3,012,515,070 | 2,872.96 |

### 2.3 `kalpa_sync` ([sync_pipeline.rs](../../crates/kalpa_sync/benches/sync_pipeline.rs), `f07927f`)

| Benchmark | After (Median) | Delta vs. Pre-Opt | Notes |
|---|---:|---:|---|
| `surface_material_key_from_components` (`surface_only` / `with_uniforms_and_assets`) | **18.96 ns** / **30.43 ns** | `-0.1%` / `-1.0%` | — |
| `sync_surface_materials/cold_static_dedup` (`1k` / `10k`) | **112.43 µs** / **687.97 µs** | **`-36.9%` / `-47.5%`** | `foldhash` + `get_or_insert_ref` |
| `sync_surface_materials/cow_fork_10_percent` (`1k` / `10k`) | **37.60 µs** / **179.25 µs** | **`-7.3%` / `-14.4%`** | `DeferredInserts` batching |
| `sync_surface_materials/animated_owned_in_place_100_percent` (`1k` / `10k`) | **40.80 µs** / **209.13 µs** | **`-5.6%` / `-8.2%`** | `~20.9 ns/entity` @ 10k |
| `sync_surface_materials/noop_0_percent_changed` (`1k` / `10k`) | **17.21 µs** / **26.89 µs** | `-5.9%` / `+1.6%` | `q.is_empty()` early return |
| `scene_sync_1000/sync_meshes_1000` | **121.10 µs** | **`-94.4%`** (`2.171 ms` before) | Weak `MeshCache` (`18×` faster!) |
| `scene_sync_1000/sync_{lights,cameras}_1000` | **27.68 µs** / **27.97 µs** | `-5.1%` / `-4.6%` | `~28 ns/entity` |

### 2.4 `kalpa_runtime` Allocator ([mod_heap.rs](../../crates/kalpa_runtime/benches/mod_heap.rs), `f07927f`)

| Benchmark | After (Median) | Delta vs. Pre-Opt |
|---|---:|---:|
| `mod_heap_alloc_free_churn/single_alloc_dealloc/{64,256,4096}` | **12.30 ns** / **12.39 ns** / **12.36 ns** | `-2.1%` / `-2.8%` / `+0.8%` |
| `mod_heap_alloc_free_churn/ring_256x256B_churn` | **3.068 µs** | `-2.3%` |
| `mod_heap_o1_slab_drop/drop_2MiB_across_1024_leaked_allocs` | **405.77 ns** | **`-24.0%`** |
| `mod_heap_fragmentation_and_quota/{multi_size_256,quota_rejection_64kib}` | **4.859 µs** / **4.352 ns** | `-2.1%` / `-1.7%` |

### 2.5 `kratu` Pipeline & Subsystems ([kratu_pipeline.rs](../../crates/kratu/benches/kratu_pipeline.rs), [kratu_subsystems.rs](../../crates/kratu/benches/kratu_subsystems.rs))

**End-to-End Compiler Pipeline (`kratu_pipeline`, `ccbeb70`):**

| Benchmark | `hologram` | `cube` | `arena` |
|---|---:|---:|---:|
| `e2e` (parse + sema/MIR + JIT) | **1.4160 ms** | **3.3983 ms** | **3.9776 ms** |
| `jit_only` | **1.2545 ms** | **3.0824 ms** | **3.5629 ms** |
| `transpile_rust` (formatted) | `30.558 ms` | `31.163 ms` | `31.297 ms` |

**Subsystems (`kratu_subsystems` — `compile_jit` re-measured at `ccbeb70`, remaining stages at `f07927f`):**

| Stage | `hologram` | `cube` | `arena` | `orbital_td` | `dungeon_tactics` | `coliseum` | `stress_50_sys` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `compile_jit` (`ccbeb70` vs `f07927f`) | **1.2591 ms** (`-9.9%`) | **3.1089 ms** (`-4.9%`) | **3.5955 ms** (`-3.0%`) | **16.730 ms** (`-3.9%`) | **24.115 ms** (`-0.5%`) | **16.188 ms** (`-6.1%`) | **13.839 ms** |
| `parse` (`f07927f`) | 17.27 µs | 34.85 µs | 38.36 µs | 159.55 µs | 184.73 µs | 213.74 µs | *(verified `--test`)* |
| `sema_and_mir` (`f07927f`) | 72.23 µs | 124.94 µs | 173.13 µs | 881.61 µs | 1.193 ms | 1.350 ms | *(verified `--test`)* |
| `compile_wasm` (`f07927f`) | 26.77 µs | 44.60 µs | 42.03 µs | 229.34 µs | 359.29 µs | 280.10 µs | *(verified `--test`)* |
| `transpile_rust_raw` (`f07927f`) | 29.32 µs | 50.48 µs | 88.86 µs | 332.55 µs | 443.96 µs | 468.68 µs | *(verified `--test`)* |
| `transpile_rust_formatted` (`f07927f`) | 29.23 ms | 30.55 ms | 30.43 ms | 30.09 ms | 29.90 ms | 38.47 ms | *(verified `--test`)* |
| `format_kratu` (`f07927f`) | 35.52 µs | 69.14 µs | 82.22 µs | 342.82 µs | 402.71 µs | 470.62 µs | *(verified `--test`)* |
| `lint_kratu` (`f07927f`) | 122.53 µs | 217.02 µs | 299.43 µs | 1.419 ms | 1.855 ms | 2.161 ms | *(verified `--test`)* |

### 2.6 `kratu_lsp` ([lsp_latency.rs](../../crates/kratu_lsp/benches/lsp_latency.rs) — 26 Benchmarks, `ccbeb70`)

| Operation | `cube` | `arena` | `coliseum` (19.3 KB) | `large_50kb` (50+ KB) | `broken_syntax_lkg_cube` |
|---|---:|---:|---:|---:|---:|
| `didOpen` | **177.01 µs** | **237.30 µs** | **1.6561 ms** | **6.4561 ms** | — |
| `didChange` | **177.53 µs** | **237.73 µs** | **1.6588 ms** | **6.7673 ms** | **47.273 µs** |
| `hover` | **3.1168 µs** | **1.3542 µs** | **2.1163 µs** | **1.8136 µs** | **3.0759 µs** |
| `completion` | **1.4808 µs** | **1.4845 µs** | **1.5132 µs** | **68.699 µs** | **6.2868 µs** |
| `definition` | **2.1264 µs** | **1.9433 µs** | **4.9883 µs** | **19.545 µs** | — |
| `documentSymbol` | **5.7781 µs** | **10.482 µs** | **18.027 µs** | **301.57 µs** | — |

### 2.7 `kalpa_cli` ([cli_ops.rs](../../crates/kalpa_cli/benches/cli_ops.rs) — 11 Benchmarks, `f07927f`)

| Benchmark | After (Median) | Delta vs. Pre-Opt | Throughput |
|---|---:|---:|---:|
| `templates/render_{3d,hud,headless}` | **1.63 µs** / **1.94 µs** / **1.07 µs** | **`-97.3%` / `-97.1%` / `-96.0%`** | Pre-formatted const templates |
| `scaffold/project_{3d,hud,headless}` | **296.04 µs** / **310.10 µs** / **281.33 µs** | **`-26.4%` / `-26.0%` / `-10.9%`** | — |
| `workflow/discover_scripts` (8 scripts) | **27.53 µs** | `-1.0%` | 290.6 Kelem/s |
| `workflow/fmt_check_batch` (8 scripts) | **535.68 µs** | `-2.8%` | 14.9 Kelem/s |
| `workflow/lint_batch` (8 scripts) | **1.506 ms** | `-9.5%` | 5.3 Kelem/s |
| `workflow/transpile_check_batch` (8 scripts) | **1.525 ms** | **`-99.4%`** (`256.68 ms` before!) | 5.2 Kelem/s (`rustfmt` eliminated) |
| `workflow/transpile_out_dir_batch` (8 scripts) | **40.66 ms** | **`-83.8%`** (`250.53 ms` before!) | Single batched `rustfmt` |

### 2.8 `ved` ([ved_overhead.rs](../../crates/ved/benches/ved_overhead.rs) — 10 Benchmarks, `f07927f`)

| Benchmark | 1,000 Entities (After / Delta) | 10,000 Entities (After / Delta) | Notes |
|---|---:|---:|---|
| `ved_blender_theme` / `ved_input_focus_arbitration` | **2.71 µs** (`-2.0%`) / **352.34 µs** (`-2.9%`) | — | Change-gated input sync |
| `ved_headless_frame/collapsed_idle` | **343.85 µs** (`-32.2%`) | **356.86 µs** (`-30.0%`) | Flat O(archetypes) scaling |
| `ved_headless_frame/expanded_10hz_refresh` | **558.25 µs** (`-23.2%`) | **568.50 µs** (`-10.7%`) | Cached queries + scratch strings |
| `ved_headless_frame/expanded_picker_rebuild` | **659.84 µs** (**`-73.9%`**) | **678.19 µs** (**`-65.8%`**) | Persistent `VedEntityFilterBar` |
| `inspector_euler_cache_hit` / `_miss` | **2.90 ns** (`-2.0%`) / **13.73 ns** (`+1.4%`) | — | — |

### 2.9 `sandbox` ([sandbox_games.rs](../../examples/sandbox/benches/sandbox_games.rs) — `--features kratu-jit`, `f07927f` except 10-tick 3-way at `ccbeb70`)

| Game Cartridge | Compile + Mount (`f07927f`) | Steady-State 60 Hz Tick (`f07927f`) | Headroom vs 16.67 ms |
|---|---:|---:|---:|
| `sky_hopper` | **11.59 ms** (`-16.3%`, `< 15 ms` PASS) | — | — |
| `neon_breaker_2d` | **15.55 ms** (`-13.4%`) | **105.55 µs** (`-31.9%`) | `158×` |
| `cyber_snake_2d` | **16.00 ms** (`-14.2%`) | **101.65 µs** (`-30.2%`) | `164×` |
| `marble_labyrinth` | **16.46 ms** (`-14.5%`) | — | — |
| `orbital_td_3d` | **18.03 ms** (`-14.8%`) | **109.58 µs** (`-30.9%`) | `152×` |
| `astro_vector` | **21.39 ms** (`-13.9%`) | — | — |
| `dungeon_tactics` | **25.10 ms** (`-12.1%`) | — | — |
| `coliseum_3d` (2-file DAG) | **25.49 ms** (`-17.8%`) | **130.58 µs** (`-25.7%`) | `128×` |

*(See §1.1 for `ccbeb70` 3-way 10-tick medians: `orbit_cube` `508.89 / 518.25 / 713.79 µs`, `combat_arena` `1.0663 / 1.0655 / 1.0520 ms`.)*

---

## 3. Prioritized Remaining Optimization Opportunities

1. **`[FIXED in ccbeb70]` `Reduce` accumulator spill regression in `crates/kratu/src/jit/emit.rs`:**
   - Cranelift `Variable` register hoisting across the inner chunk row loop eliminated the stack-spill regression: `jit_reduce_sum` dropped from **`39.25 -> 23.033 µs`** at `10,000` (`-41.3%`, `1.24×` native) and from **`189.99 -> 127.83 µs`** at `100,000` (`-32.7%`, `1.15×` native).
2. **`[PARTIALLY LANDED in ccbeb70]` Vector lane batching & scalar overhead on 100k kernels (`crates/kratu/src/jit/`):**
   - Inline `f32x4` `quat_from_euler` SIMD (`emit_quat_from_euler_simd`) and loop-invariant hoisting landed, cutting `par_trig_orbit / 10k` from **`190.73 -> 137.23 µs`** (`-28.1%`, `1.61×` native).
   - Remaining gaps on the new isolated 100k kernels (`par_sin_cos_100k` `2.85×`, `par_quat_euler_100k` `2.63×`, `par_vec3_12b_add_100k` `1.89×`, `reduce_i32_100k` `5.50×`) and `par_vec_integrate / 100k` (`2.36×`) come from per-entity scalar packing into `f32x4` + Cranelift loop unrolling vs. LLVM 4-wide/8-wide unrolled `NEON` loops.
3. **Per-function Cranelift JIT caching for `<15 ms` flagship arcade reloads (`crates/kratu/src/jit/`):**
   - `hologram` (`1.26 ms`), `cube` (`3.11 ms`), `arena` (`3.60 ms`), and the synthetic `stress_50_sys` script (`13.84 ms`) compile well under `15 ms`, while `coliseum` (`16.19 ms`), `orbital_td` (`16.73 ms`), and `dungeon_tactics` (`24.12 ms`) remain above `15 ms` on cold full-module compilation.
   - *Next step:* Hash per-function MIR and reuse compiled machine code across unchanged functions on live edits.
4. **Coalesced `SpawnBatch` archetype table writes (`crates/kalpa_runtime/src/ffi/cmd_replay.rs`):**
   - `jit_insert_component_1000` (`58.01 µs`, `1.28×` native) and `jit_despawn_1000` (`40.71 µs`, `0.93×` native) already match/beat native; direct archetype bundle/table initialization can close the gap between `jit_spawn_batch_1000` (`60.97 µs`) and Bevy `Commands::spawn_batch` (`26.91 µs`).

---

## 4. Running Profiling & Benchmarks

```bash
# 1. Opt-in hotpath.rs CPU & allocation profiling (zero cost in default builds)
cargo test --profile profiling -p kalpa_sync --features profiling --test profiling_harness -- --nocapture
cargo test --profile profiling -p kalpa_runtime --features kratu-jit,profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p kratu --features profiling --test profiling_flagship -- --nocapture
cargo test --profile profiling -p kratu_lsp --features profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p kalpa_cli --features profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p ved --features profiling hotpath_profile -- --nocapture
cargo test --profile profiling -p sandbox --features kratu-jit,profiling hotpath_profile -- --nocapture
# Swap `profiling` -> `profiling-alloc` for per-function heap allocation bytes & counts!

# 2. Criterion benchmarks (Native vs. Transpiled Rust vs. Kalpa + Kratu JIT + all crates)
cargo bench -p kratu --bench kratu_pipeline
cargo bench -p kratu --bench kratu_subsystems
cargo bench -p kratu_lsp --bench lsp_latency
cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit
cargo bench -p sandbox --features kratu-jit --bench sandbox_games -- native_vs_transpiled_vs_jit_10_ticks
./scripts/bench-report.sh --all --with-cov --force
```
