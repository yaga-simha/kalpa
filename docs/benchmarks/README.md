# Kalpa Benchmark, Profiling & Coverage Report

Single consolidated performance, `hotpath.rs` optimization, and test-coverage report across the `kalpa` workspace (`main` at `f07927f`).

- **Host & Toolchain:** Apple M4 Pro (14 cores, 48 GiB unified RAM), `rustc 1.98.1 (48a229cea 2026-09-01)`
- **Profiles:** Release `[profile.bench]` (Criterion, idle CPU) & `[profile.profiling]` with opt-in `--features profiling` / `profiling-alloc` (`hotpath` v0.32 — **zero cost in default builds**)

---

## 1. True Native Bevy vs. Transpiled Rust vs. Kalpa + Kratu JIT

### 1.1 End-to-End 3-Way Game Loops (10 Full `App::update()` Ticks)

Direct apples-to-apples comparison across hand-written idiomatic **True Native Bevy `0.20.1`**, standalone **`kratu::transpile_rust`**, and live **Kalpa + Kratu Cranelift JIT** ([sandbox_games.rs](../../examples/sandbox/benches/sandbox_games.rs), 30 samples over 3s):

| Scenario (10 ticks) | True Native Bevy | Transpiled Rust (`kratu::transpile_rust`) | Kalpa + Kratu JIT | Transpiled / Native | JIT / Native | JIT / Transpiled |
|---|---:|---:|---:|---:|---:|---:|
| `orbit_cube` (3D orbit, child light, 12 pillars, color pulse) | `503.39 µs` | `508.48 µs` | `692.19 µs` | **`1.01×`** | **`1.38×`** | **`1.36×`** |
| `combat_arena` (States, SubStates, `fsm`, `@sparse`, `EntityEvent`, `Message`, `Relation`) | `1.011 ms` | `1.040 ms` | `1.016 ms` | **`1.03×`** | **`1.01×`** | **`0.98×`** |

- **Graduated Rust fidelity:** `kratu::transpile_rust` matches hand-written Native Bevy `0.20.1` within **1–3% (`1.01×–1.03×`)**.
- **Full-frame live JIT parity:** On `combat_arena`, live Cranelift JIT runs at **`1.01×`** (`101.6 µs/tick`) vs. hand-written Native Bevy (`101.1 µs/tick`); on `orbit_cube`, live JIT adds only `~18.9 µs/tick`.

---

### 1.2 ECS Queries & Iteration ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

Both Native Bevy and Kalpa + Kratu JIT run inside `FixedUpdate` via `ComputeTaskPool` (`@par` / `par_iter_mut`) or single-threaded loops (`sample_size(25)`), showing post-`hotpath` numbers and delta vs. pre-optimization baseline `fdc9f20`:

| Benchmark | Entities | Native Bevy | Kalpa + Kratu JIT (After) | JIT Delta vs. Pre-Opt | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|---:|
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 10,000 | `24.48 µs` | **`31.17 µs`** | **`-7.2%`** (`33.78 µs`) | **`1.27×`** |
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 100,000 | `86.00 µs` | **`141.67 µs`** | **`-8.6%`** (`153.72 µs`) | **`1.65×`** |
| `serial_vec_integrate` (single-threaded) | 10,000 | `31.51 µs` | **`31.13 µs`** | **`-6.4%`** (`33.07 µs`) | **`0.99×`** (**parity / faster!**) |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`) | 10,000 | `82.21 µs` | **`190.73 µs`** | **`-5.7%`** (`202.12 µs`) | **`2.32×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`) | 100,000 | `359.47 µs` | **`1.179 ms`** | **`-3.9%`** (`1.232 ms`) | **`3.28×`** |
| `sparse_filter_10pct` (`active` on 10% of rows) | 10,000 | `14.96 µs` | **`18.69 µs`** | **`-2.7%`** (`19.31 µs`) | **`1.25×`** |

---

### 1.3 Reductions & Filtered Counts ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

| Benchmark | Entities | Native Bevy | Kalpa + Kratu JIT (After) | JIT Delta vs. Pre-Opt | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|---:|
| `count_filtered_25pct` (`filter.count()`) | 10,000 | `10.18 µs` | **`16.24 µs`** | **`-13.7%`** (`18.63 µs`) | **`1.60×`** |
| `reduce_sum` (`.fold` vs. `.reduce`) | 10,000 | `18.04 µs` | `39.25 µs` | `+79.4%` (`22.14 µs`) | `2.18×` *(register hoist needed)* |
| `reduce_sum` (`.fold` vs. `.reduce`) | 100,000 | `108.34 µs` | `189.99 µs` | `+126.7%` (`83.15 µs`) | `1.75×` *(register hoist needed)* |

---

### 1.4 Structural Commands, States, FSM, Messages & Observers ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

| Category | Benchmark | Scale | Native Bevy | Kalpa + Kratu JIT (After) | JIT Delta vs. Pre-Opt | Ratio (JIT / Native) |
|---|---|---:|---:|---:|---:|---:|
| Commands | `spawn_batch_1000` | 1,000 | `26.91 µs` | **`60.97 µs`** | **`-45.0%`** (`110.57 µs`) | **`2.27×`** |
| Commands | `insert_component_1000` | 1,000 | `45.41 µs` | **`58.01 µs`** | **`-81.9%`** (`320.14 µs`) | **`1.28×`** *(down from `6.95×`!)* |
| Commands | `despawn_1000` | 1,000 | `43.58 µs` | **`40.71 µs`** | **`-62.2%`** (`108.70 µs`) | **`0.93×`** (**faster than Native!**) |
| States | `state_despawn_on_exit_1000` | 1,000 | `70.38 µs` | **`37.01 µs`** | **`-23.6%`** (`48.49 µs`) | **`0.53×`** (**`1.90×` faster than Native!**) |
| FSM | `fsm_transition_1000` (3-state/tick) | 1,000 | `8.50 µs` | **`10.13 µs`** | **`-5.5%`** (`10.66 µs`) | **`1.19×`** |
| Messages | `message_send_read_1000` | 1,000 | `44.15 µs` | **`82.64 µs`** | **`-29.3%`** (`115.95 µs`) | **`1.87×`** |
| Observers | `entity_event_trigger_256` | 256 | `12.38 µs` | **`17.51 µs`** | **`-54.5%`** (`37.98 µs`) | **`1.41×`** *(down from `3.10×`!)* |

---

### 1.5 Allocator (`std::alloc` vs. `ModHeap`) & Material Sync (`StandardMaterial` vs. `KalpaSyncPlugin`)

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

| Crate | Opt-In `hotpath` Feature | Key `hotpath.rs` Profiling Win | Benchmark Targets | Post-Opt Headline Metric (vs. Pre-Opt) |
|---|---|---|---|---|
| `kalpa_abi` | Via `kalpa_sync` harness (`0` deps) | Eliminated `~48 KiB` double zero-fill in `RecordSlice::new` | `abi_wire` | `spawn_batch_1000` **`619.9 ns`** (`43.6 GiB/s`, min `305.6 ns`) |
| `kalpa_sync` | `--features profiling` | `build_mesh_handle` alloc `141.6 MB -> 0 B` (`-100%`); CPU `-79.7%` | `sync_pipeline` | `sync_meshes_1000` **`121.1 µs`** (**`-94.4%`** from `2.171 ms`!) |
| `kalpa_runtime` | `--features kratu-jit,profiling` | `hotpath-alloc` `20.3 MB -> 6.3 MB` (`-69%`) via `ReplayContext` LUT | `native_vs_jit`, `mod_heap`, `runtime_kpis`, `runtime_subsystems` | `insert_1k` **`58.0 µs`** (**`-81.9%`**), `despawn_1k` **`40.7 µs`** (**`-62.2%`**) |
| `kratu` | `--features profiling` | Flagship CPU `317.9 -> 278.5 ms`; allocs `543.4 -> 464.6 MB` (`-14.5%`) | `kratu_pipeline`, `kratu_subsystems` (48) | `lint` `-6.3%..-10.4%`, `sema` `-6.8%..-12.5%`, `jit` `-2.6%..-8.6%` |
| `kratu_lsp` | `--features profiling` | `scan_decls` alloc `302.2 -> 12.2 KB/call`; `hover_token` alloc `-> 0 B` | `lsp_latency` (14) | `documentSymbol` **`6.07 / 18.57 µs`** (**`-51.6% / -52.6%`**), `completion` **`-35.9%`** |
| `kalpa_cli` | `--features profiling` | Total CPU `1.62 s -> 186.6 ms`; skipped `rustfmt` on `--check` | `cli_ops` (11) | `transpile_check_batch` **`1.525 ms`** (**`-99.4%`** from `256.7 ms`!) |
| `ved` | `--features profiling` | Isolated `VedEntityFilterBar`; `sync_inspector` alloc `293.8 -> 29.3 KB` | `ved_overhead` (10) | `picker_rebuild/{1k,10k}` **`659.8 / 678.2 µs`** (**`-73.9% / -65.8%`**) |
| `sandbox` | `--features kratu-jit,profiling` | Change-gated HUD + filtered `cranelift_jit=warn` (`games_e2e` `35s -> 0.7s`) | `sandbox_games` (18) | `arcade_frame_tick_60hz` **`101.7–130.6 µs`** (**`-25.7%..-31.9%`**) |

---

### 2.2 `kalpa_abi` ([abi_wire.rs](../../crates/kalpa_abi/benches/abi_wire.rs) — `#![no_std]`, zero external deps)

| Benchmark | min (ns) | median (ns) | mean (ns) | p95 (ns) | ops/sec | MiB/sec |
|---|---:|---:|---:|---:|---:|---:|
| `cmd_writer_spawn_batch_1000` | 305.62 | **619.90** | 526.96 | 744.79 | 1,897,684 | 43,550.37 |
| `cmd_writer_insert_1000` | 19,404.15 | **24,406.22** | 24,871.46 | 31,443.75 | 40,207 | 3,681.04 |
| `cmd_writer_mixed_frame_stream` | 8.36 | **9.21** | 9.22 | 10.15 | 108,486,462 | 4,847.88 |
| `cmd_frame_decode_walk_64kib` | 2.37 | **2.60** | 2.64 | 3.00 | 378,473,529 | 16,912.64 |
| `inline_str_64_ascii_trunc` / `utf8_trunc` | 3.88 / 3.82 | **3.92 / 3.86** | 3.98 / 3.91 | 4.28 / 4.14 | ~253M | ~15,470 |
| `inline_str_128_as_str_valid` | 4.30 | **4.70** | 4.71 | 5.07 | 212,167,123 | 20,233.83 |
| `cmd_opcode_from_u8_sweep` | 0.32 | **0.33** | 0.33 | 0.34 | 3,012,515,070 | 2,872.96 |

### 2.3 `kalpa_sync` ([sync_pipeline.rs](../../crates/kalpa_sync/benches/sync_pipeline.rs))

| Benchmark | After (Median) | Delta vs. Pre-Opt | Notes |
|---|---:|---:|---|
| `surface_material_key_from_components` (`surface_only` / `with_uniforms_and_assets`) | **18.96 ns** / **30.43 ns** | `-0.1%` / `-1.0%` | — |
| `sync_surface_materials/cold_static_dedup` (`1k` / `10k`) | **112.43 µs** / **687.97 µs** | **`-36.9%` / `-47.5%`** | `foldhash` + `get_or_insert_ref` |
| `sync_surface_materials/cow_fork_10_percent` (`1k` / `10k`) | **37.60 µs** / **179.25 µs** | **`-7.3%` / `-14.4%`** | `DeferredInserts` batching |
| `sync_surface_materials/animated_owned_in_place_100_percent` (`1k` / `10k`) | **40.80 µs** / **209.13 µs** | **`-5.6%` / `-8.2%`** | `~20.9 ns/entity` @ 10k |
| `sync_surface_materials/noop_0_percent_changed` (`1k` / `10k`) | **17.21 µs** / **26.89 µs** | `-5.9%` / `+1.6%` | `q.is_empty()` early return |
| `scene_sync_1000/sync_meshes_1000` | **121.10 µs** | **`-94.4%`** (`2.171 ms` before) | Weak `MeshCache` (`18×` faster!) |
| `scene_sync_1000/sync_{lights,cameras}_1000` | **27.68 µs** / **27.97 µs** | `-5.1%` / `-4.6%` | `~28 ns/entity` |

### 2.4 `kalpa_runtime` ([mod_heap.rs](../../crates/kalpa_runtime/benches/mod_heap.rs))

| Benchmark | After (Median) | Delta vs. Pre-Opt |
|---|---:|---:|
| `mod_heap_alloc_free_churn/single_alloc_dealloc/{64,256,4096}` | **12.30 ns** / **12.39 ns** / **12.36 ns** | `-2.1%` / `-2.8%` / `+0.8%` |
| `mod_heap_alloc_free_churn/ring_256x256B_churn` | **3.068 µs** | `-2.3%` |
| `mod_heap_o1_slab_drop/drop_2MiB_across_1024_leaked_allocs` | **405.77 ns** | **`-24.0%`** |
| `mod_heap_fragmentation_and_quota/{multi_size_256,quota_rejection_64kib}` | **4.859 µs** / **4.352 ns** | `-2.1%` / `-1.7%` |

### 2.5 `kratu` ([kratu_subsystems.rs](../../crates/kratu/benches/kratu_subsystems.rs) — 48 Benchmarks)

| Stage (Delta vs. Pre-Opt) | `hologram` | `cube` | `arena` | `orbital_td` | `dungeon_tactics` | `coliseum` |
|---|---:|---:|---:|---:|---:|---:|
| `parse` | **17.27 µs** (`-5.5%`) | **34.85 µs** (`-2.0%`) | **38.36 µs** (`-3.7%`) | **159.55 µs** (`-14.7%`) | **184.73 µs** (`-1.2%`) | **213.74 µs** (`-30.5%`) |
| `sema_and_mir` | **72.23 µs** (`-12.5%`) | **124.94 µs** (`-9.9%`) | **173.13 µs** (`-8.7%`) | **881.61 µs** (`-10.9%`) | **1.193 ms** (`-9.9%`) | **1.350 ms** (`-6.8%`) |
| `compile_jit` | **1.398 ms** (`-6.8%`) | **3.269 ms** (`-2.9%`) | **3.704 ms** (`-4.5%`) | **17.413 ms** (`-5.8%`) | **24.243 ms** (`-2.6%`) | **17.236 ms** (`-8.6%`) |
| `compile_wasm` | 26.77 µs | 44.60 µs | 42.03 µs | 229.34 µs | 359.29 µs | 280.10 µs |
| `transpile_rust_raw` | 29.32 µs | 50.48 µs | 88.86 µs | 332.55 µs | 443.96 µs | 468.68 µs |
| `transpile_rust_formatted` | 29.23 ms | 30.55 ms | 30.43 ms | 30.09 ms | 29.90 ms | 38.47 ms |
| `format_kratu` | **35.52 µs** (`-2.7%`) | **69.14 µs** (`-3.6%`) | **82.22 µs** (`-0.9%`) | **342.82 µs** (`-2.6%`) | **402.71 µs** (`-1.3%`) | **470.62 µs** (`-1.9%`) |
| `lint_kratu` | **122.53 µs** (`-6.3%`) | **217.02 µs** (`-7.6%`) | **299.43 µs** (`-7.0%`) | **1.419 ms** (`-7.6%`) | **1.855 ms** (`-10.4%`) | **2.161 ms** (`-8.2%`) |

### 2.6 `kratu_lsp` ([lsp_latency.rs](../../crates/kratu_lsp/benches/lsp_latency.rs) — 14 Benchmarks)

| Operation | `cube` (After / Delta) | `arena` (After / Delta) | `coliseum` 19.3 KB (After / Delta) |
|---|---|---|---|
| `didOpen` | **172.29 µs** (`-6.4%`) | **228.75 µs** (`-4.4%`) | **1.606 ms** (`-7.5%`) |
| `didChange` | **173.18 µs** (`-1.7%`) | **229.40 µs** (`-5.5%`) | **1.622 ms** (`-7.1%`) |
| `hover` | **3.11 µs** (`-12.5%`) | — | **2.14 µs** (`-14.6%`) |
| `completion` | **1.53 µs** (**`-35.9%`**) | — | **1.58 µs** (**`-26.3%`**) |
| `definition` | **2.14 µs** (`-16.5%`) | — | **5.21 µs** (`-22.1%`) |
| `documentSymbol` | **6.07 µs** (**`-51.6%`**) | — | **18.57 µs** (**`-52.6%`**) |

### 2.7 `kalpa_cli` ([cli_ops.rs](../../crates/kalpa_cli/benches/cli_ops.rs) — 11 Benchmarks)

| Benchmark | After (Median) | Delta vs. Pre-Opt | Throughput |
|---|---:|---:|---:|
| `templates/render_{3d,hud,headless}` | **1.63 µs** / **1.94 µs** / **1.07 µs** | **`-97.3%` / `-97.1%` / `-96.0%`** | Pre-formatted const templates |
| `scaffold/project_{3d,hud,headless}` | **296.04 µs** / **310.10 µs** / **281.33 µs** | **`-26.4%` / `-26.0%` / `-10.9%`** | — |
| `workflow/discover_scripts` (8 scripts) | **27.53 µs** | `-1.0%` | 290.6 Kelem/s |
| `workflow/fmt_check_batch` (8 scripts) | **535.68 µs** | `-2.8%` | 14.9 Kelem/s |
| `workflow/lint_batch` (8 scripts) | **1.506 ms** | `-9.5%` | 5.3 Kelem/s |
| `workflow/transpile_check_batch` (8 scripts) | **1.525 ms** | **`-99.4%`** (`256.68 ms` before!) | 5.2 Kelem/s (`rustfmt` eliminated) |
| `workflow/transpile_out_dir_batch` (8 scripts) | **40.66 ms** | **`-83.8%`** (`250.53 ms` before!) | Single batched `rustfmt` |

### 2.8 `ved` ([ved_overhead.rs](../../crates/ved/benches/ved_overhead.rs) — 10 Benchmarks)

| Benchmark | 1,000 Entities (After / Delta) | 10,000 Entities (After / Delta) | Notes |
|---|---:|---:|---|
| `ved_blender_theme` / `ved_input_focus_arbitration` | **2.71 µs** (`-2.0%`) / **352.34 µs** (`-2.9%`) | — | Change-gated input sync |
| `ved_headless_frame/collapsed_idle` | **343.85 µs** (`-32.2%`) | **356.86 µs** (`-30.0%`) | Flat O(archetypes) scaling |
| `ved_headless_frame/expanded_10hz_refresh` | **558.25 µs** (`-23.2%`) | **568.50 µs** (`-10.7%`) | Cached queries + scratch strings |
| `ved_headless_frame/expanded_picker_rebuild` | **659.84 µs** (**`-73.9%`**) | **678.19 µs** (**`-65.8%`**) | Persistent `VedEntityFilterBar` |
| `inspector_euler_cache_hit` / `_miss` | **2.90 ns** (`-2.0%`) / **13.73 ns** (`+1.4%`) | — | — |

### 2.9 `sandbox` ([sandbox_games.rs](../../examples/sandbox/benches/sandbox_games.rs) — `--features kratu-jit`)

| Game Cartridge | Compile + Mount (After / Delta) | Steady-State 60 Hz Tick (After / Delta) | Headroom vs 16.67 ms |
|---|---:|---:|---:|
| `sky_hopper` | **11.59 ms** (`-16.3%`, `< 15 ms` PASS) | — | — |
| `neon_breaker_2d` | **15.55 ms** (`-13.4%`) | **105.55 µs** (`-31.9%`) | `158×` |
| `cyber_snake_2d` | **16.00 ms** (`-14.2%`) | **101.65 µs** (`-30.2%`) | `164×` |
| `marble_labyrinth` | **16.46 ms** (`-14.5%`) | — | — |
| `orbital_td_3d` | **18.03 ms** (`-14.8%`) | **109.58 µs** (`-30.9%`) | `152×` |
| `astro_vector` | **21.39 ms** (`-13.9%`) | — | — |
| `dungeon_tactics` | **25.10 ms** (`-12.1%`) | — | — |
| `coliseum_3d` (2-file DAG) | **25.49 ms** (`-17.8%`) | **130.58 µs** (`-25.7%`) | `128×` |

---

## 3. Prioritized Remaining Optimization Opportunities

1. **Fix `Reduce` accumulator spill regression in `crates/kratu/src/jit/emit.rs` (`emit_chunk_cb` / `emit_slot2_query_chain`):**
   - *Measured gap:* `jit_reduce_sum` regressed from `22.14 / 83.15 µs` (`0.68×` native at `100k`) to `39.25 / 189.99 µs` (`+79% / +127%`) after scalar accumulator reads/writes inside the row loop stayed in `UserDataScalar` stack memory while nearby loop refactoring changed register/block layout.
   - *Fix:* Hoist scalar `MirSink::Reduce` accumulators into a Cranelift `Variable` register across the inner chunk row loop (`def_var`/`use_var`, mirroring `chunk_count_flush`), flushing once to `user_data` at chunk exit.
2. **Inline degree-7 minimax `sin`/`cos` & vector lane SIMD in `crates/kratu/src/jit/` (`par_trig_orbit`):**
   - *Measured gap:* `par_trig_orbit / 100k` is **`3.28×`** native (`1.179 ms` vs. `359.47 µs`) because per-row `sin`/`cos` and `quat_from_euler` make external ABI calls.
   - *Fix:* Emit inline `f32x4` polynomial minimax `sin`/`cos` + inline Euler->Quaternion trig inside Cranelift IR to pull `par_trig_orbit` and `par_vec_integrate` (`1.65×`) toward `<= 1.15×` native.
3. **Per-function Cranelift JIT caching for `<15 ms` flagship arcade reloads (`crates/kratu/src/jit/`):**
   - *Measured gap:* `orbital_td`, `astro_vector`, `dungeon_tactics`, and `coliseum` still take `17.2–25.5 ms` to full-compile (`neon_breaker`, `cyber_snake`, and `marble_labyrinth` are now right on the `15.5–16.5 ms` boundary after `-13–18%` JIT allocation cuts).
   - *Fix:* Hash per-function MIR and reuse compiled machine code pointers across unchanged functions on live edits.
4. **Coalesced `SpawnBatch` archetype table writes (`crates/kalpa_runtime/src/ffi/cmd_replay.rs`):**
   - `jit_insert_component_1000` dropped `81.9%` (`320.14 -> 58.01 µs`, `1.28×` native) and `jit_despawn_1000` dropped `62.2%` (`40.71 µs`, `0.93×` native); remaining `jit_spawn_batch_1000` (`60.97 µs`, `2.27×` native) can close the gap to Bevy's `Commands::spawn_batch` (`26.91 µs`) via direct archetype bundle/table initialization.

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
cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit
cargo bench -p sandbox --features kratu-jit --bench sandbox_games -- native_vs_transpiled_vs_jit_10_ticks
./scripts/bench-report.sh --all --with-cov --force
```
