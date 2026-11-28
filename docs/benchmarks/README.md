# Kalpa Benchmark & Coverage Report

Single consolidated performance, comparison, and test-coverage report across the `kalpa` workspace.

- **Host & Toolchain:** Apple M4 Pro (14 cores, 48 GiB unified RAM), `rustc 1.98.1 (48a229cea 2026-09-01)`
- **Profile:** Release `[profile.bench]`, idle CPU, Criterion `--warm-up-time 1 --measurement-time 2 --sample-size 20` (25–30 samples where noted)

---

## 1. True Native Bevy vs. Transpiled Rust vs. Kalpa + Kratu JIT

### 1.1 End-to-End 3-Way Game Loops (10 Full `App::update()` Ticks)

Direct apples-to-apples comparison across hand-written idiomatic **True Native Bevy `0.20.1`**, standalone **`kratu::transpile_rust`**, and live **Kalpa + Kratu Cranelift JIT** (`examples/sandbox/benches/sandbox_games.rs`, 30 samples over 3s):

| Scenario (10 ticks) | True Native Bevy | Transpiled Rust (`kratu::transpile_rust`) | Kalpa + Kratu JIT | Transpiled / Native | JIT / Native | JIT / Transpiled |
|---|---:|---:|---:|---:|---:|---:|
| `orbit_cube` (3D orbit, child light, 12 pillars, color pulse) | `501.48 µs` | `504.93 µs` | `682.76 µs` | **`1.01×`** | **`1.36×`** | **`1.35×`** |
| `combat_arena` (States, SubStates, `fsm`, `@sparse`, `EntityEvent`, `Message`, `Relation`) | `1.056 ms` | `1.023 ms` | `1.002 ms` | **`0.97×`** | **`0.95×`** | **`0.98×`** |

- **Graduated Rust parity:** `kratu::transpile_rust` emits standalone Bevy code within **±3% (`0.97×–1.01×`)** of hand-written Native Bevy `0.20.1`.
- **Live JIT cost:** Only **`~18 µs/tick`** overhead on `orbit_cube` and **`0.95×`** (parity/slightly faster) on multi-feature `combat_arena`.

---

### 1.2 ECS Queries & Iteration (`crates/kalpa_runtime/benches/native_vs_jit.rs`)

Both Native Bevy and Kalpa + Kratu JIT run inside `FixedUpdate` via `ComputeTaskPool` (`@par` / `par_iter_mut`) or single-threaded loops (`sample_size(25)`):

| Benchmark | Entities | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 10,000 | `25.10 µs` `[25.05, 25.16]` | `33.78 µs` `[33.60, 34.00]` | **`1.35×`** |
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 100,000 | `91.37 µs` `[90.97, 91.74]` | `153.72 µs` `[152.65, 155.47]` | **`1.68×`** |
| `serial_vec_integrate` (single-threaded) | 10,000 | `31.73 µs` `[31.49, 31.95]` | `33.07 µs` `[32.96, 33.20]` | **`1.04×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`) | 10,000 | `85.39 µs` `[84.86, 85.89]` | `202.12 µs` `[200.49, 203.39]` | **`2.37×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`) | 100,000 | `359.45 µs` `[358.15, 360.67]` | `1.232 ms` `[1.222, 1.243]` | **`3.43×`** |
| `sparse_filter_10pct` (`active` on 10% of rows) | 10,000 | `14.68 µs` `[14.58, 14.78]` | `19.31 µs` `[19.07, 19.50]` | **`1.32×`** |

---

### 1.3 Reductions & Filtered Counts (`crates/kalpa_runtime/benches/native_vs_jit.rs`)

| Benchmark | Entities | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|
| `reduce_sum` (`.fold` vs. `.reduce`) | 10,000 | `18.59 µs` `[18.50, 18.67]` | `22.14 µs` `[21.92, 22.49]` | **`1.19×`** |
| `reduce_sum` (`.fold` vs. `.reduce`) | 100,000 | `121.67 µs` `[120.83, 123.27]` | `83.15 µs` `[82.54, 83.89]` | **`0.68×`** (`1.46×` faster) |
| `count_filtered_25pct` (`filter.count()`) | 10,000 | `9.83 µs` `[9.79, 9.89]` | `18.63 µs` `[18.10, 19.29]` | **`1.90×`** |

At `100k` entities, packed `ChunkView` column slices let Kratu JIT `.reduce(...)` beat Bevy's unparallelized `Query::iter().fold(...)` by `1.46×`.

---

### 1.4 Structural Commands, States, FSM, Messages & Observers (`native_vs_jit.rs`)

| Category | Benchmark | Scale | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---|---:|---:|---:|---:|
| Commands | `spawn_batch_1000` | 1,000 | `28.53 µs` `[28.39, 28.71]` | `110.57 µs` `[110.24, 110.82]` | **`3.88×`** |
| Commands | `insert_component_1000` | 1,000 | `46.06 µs` `[45.75, 46.41]` | `320.14 µs` `[319.47, 320.72]` | **`6.95×`** |
| Commands | `despawn_1000` | 1,000 | `44.16 µs` `[43.53, 44.98]` | `108.70 µs` `[107.77, 109.62]` | **`2.46×`** |
| States | `state_despawn_on_exit_1000` | 1,000 | `70.42 µs` `[69.59, 71.61]` | `48.49 µs` `[47.52, 49.64]` | **`0.69×`** (`1.45×` faster) |
| FSM | `fsm_transition_1000` (3-state/tick) | 1,000 | `8.57 µs` `[8.55, 8.59]` | `10.66 µs` `[10.49, 10.90]` | **`1.24×`** |
| Messages | `message_send_read_1000` | 1,000 | `46.87 µs` `[45.27, 48.21]` | `115.95 µs` `[115.44, 116.70]` | **`2.47×`** |
| Observers | `entity_event_trigger_256` | 256 | `12.27 µs` `[12.22, 12.32]` | `37.98 µs` `[37.83, 38.24]` | **`3.10×`** |

---

### 1.5 Allocator (`std::alloc` vs. `ModHeap`) & Material Sync (`StandardMaterial` vs. `KalpaSyncPlugin`)

**Allocator (`crates/kalpa_runtime/benches/mod_heap.rs`):**

| Operation | Native `std::alloc` | Kalpa `ModHeap` (`TalcLock` v5) | Ratio (`ModHeap` / Native) |
|---|---:|---:|---:|
| Single `alloc` + `dealloc` (`64 B`, align `8`) | `7.60 ns` `[7.55, 7.65]` | `12.32 ns` `[12.03, 12.55]` | **`1.62×`** |
| Single `alloc` + `dealloc` (`256 B`, align `16`) | `7.78 ns` `[7.68, 7.91]` | `12.46 ns` `[12.42, 12.53]` | **`1.60×`** |
| Single `alloc` + `dealloc` (`4,096 B`, align `16`) | `13.95 ns` `[13.82, 14.09]` | `12.23 ns` `[11.87, 12.48]` | **`0.88×`** (`1.14×` faster) |
| Ring churn (`256 × 256 B`) | `2.78 µs` `[2.76, 2.80]` | `3.07 µs` `[3.05, 3.10]` | **`1.11×`** |
| Drop `2 MiB` (`1,024` leaked `2 KiB` allocs) | `17.34 µs` `[16.67, 18.06]` | `576.70 ns` `[549.66, 597.75]` | **`0.033×`** (**`30.1×` faster!**) |

**Material Sync (`crates/kalpa_sync/benches/sync_pipeline.rs`):**

| Workload | Entities | Native `Assets<StandardMaterial>` | `KalpaSyncPlugin` (`SurfaceParams` + COW) | Ratio (`KalpaSync` / Native) |
|---|---:|---:|---:|---:|
| Animated 100% / frame (`roughness` + `base_color`) | 1,000 | `24.14 µs` `[24.05, 24.24]` | `48.10 µs` `[46.59, 49.50]` | **`1.99×`** |
| Animated 100% / frame (`roughness` + `base_color`) | 10,000 | `80.87 µs` `[79.46, 83.07]` | `215.62 µs` `[213.67, 217.92]` | **`2.67×`** |
| Static 0% changed no-op / frame | 1,000 | `9.37 µs` `[9.13, 9.60]` | `18.66 µs` `[17.88, 19.28]` | **`1.99×`** |
| Static 0% changed no-op / frame | 10,000 | `9.66 µs` `[9.45, 9.85]` | `26.56 µs` `[26.39, 26.75]` | **`2.75×`** |

---

## 2. All 8 Workspace Crates — Coverage & Subsystem Benchmarks

| Crate | Tests (Before -> After) | Line Coverage (`llvm-cov`) | Benchmark Targets | Key Headline Metrics |
|---|---:|---:|---|---|
| `kalpa_abi` | 10 -> **20** (+5 doctests) | 99.14% -> **99.65%** (100% fn) | `abi_wire` | `spawn_batch_1000` **635.3 ns** (`34.3 GiB/s`), `decode_walk` **2.37 ns** |
| `kalpa_sync` | 5 -> **18** (+1 doctest) | 83.92% -> **95.62%** | `sync_pipeline` | `10k noop` **26.56 µs**, `10k owned` **215.62 µs**, `meshes_1000` **2.171 ms** |
| `kalpa_runtime` | 49 (1 fail) -> **62** (0 fail) | **90.75%** (6,466 lines) | `mod_heap`, `runtime_kpis`, `native_vs_jit`, `runtime_subsystems` | `ModHeap drop` **576.7 ns**, `reduce/100k` **0.68×** native, `cube hot-swap` **4.09–5.86 ms** |
| `kratu` | 103 -> **116** (+10 doctests) | **82.88%** (28,010 lines) | `kratu_pipeline`, `kratu_subsystems` (48) | `cube JIT` **3.46 ms**, `WASM` **26–346 µs**, `rustfmt` **30–38 ms** |
| `kratu_lsp` | 2 -> **11** | 55.96% -> **78.35%** (`docs.rs` 100%) | `lsp_latency` (14) | `cube didChange` **176.5 µs**, `arena` **242.5 µs**, `hover` **2.6–3.6 µs** |
| `kalpa_cli` | 6 -> **31** | 58.72% -> **91.11%** | `cli_ops` (11) | `scaffold_3d` **381.2 µs**, `fmt_8` **554.3 µs**, `transpile_check_8` **256.7 ms** |
| `ved` | 5 -> **28** | 5.95% -> **45.89%** | `ved_overhead` (10) | `collapsed_idle` **498.7–510.2 µs** (flat `1k -> 10k`), `picker_rebuild` **2.02–2.57 ms** |
| `sandbox` | 0 def / 17 jit -> **9 def / 29 jit** | — (binary-only crate) | `sandbox_games` (18) | 8 games tick in **146–177 µs/frame**; `combat_arena` JIT **0.95×** native |

### 2.1 `kalpa_abi` (`abi_wire` — `#![no_std]`, zero external deps)

| Benchmark | min (ns) | median (ns) | mean (ns) | p95 (ns) | ops/sec | MiB/sec |
|---|---:|---:|---:|---:|---:|---:|
| `cmd_writer_spawn_batch_1000` | 588.96 | **635.32** | 668.74 | 768.96 | 1,495,346 | 34,317.03 |
| `cmd_writer_insert_1000` | 14,385.45 | **15,418.75** | 15,455.09 | 16,404.20 | 64,704 | 5,923.79 |
| `cmd_writer_mixed_frame_stream` | 9.35 | **9.45** | 9.76 | 10.98 | 102,431,370 | 4,577.29 |
| `cmd_frame_decode_walk_64kib` | 2.29 | **2.37** | 2.38 | 2.58 | 419,862,743 | 18,762.18 |
| `inline_str_64_ascii_trunc` / `utf8_trunc` | 3.81 / 3.87 | **3.90 / 3.96** | 3.94 / 4.07 | 4.18 / 4.50 | ~250M | ~15,240 |
| `inline_str_128_as_str_valid` | 4.70 | **4.82** | 4.96 | 5.48 | 201,681,280 | 19,233.83 |
| `cmd_opcode_from_u8_sweep` | 0.33 | **0.33** | 0.33 | 0.34 | 3,003,507,816 | 2,864.37 |

### 2.2 `kalpa_sync` (`sync_pipeline`)

| Benchmark | Median | Per-Entity Cost |
|---|---:|---:|
| `surface_material_key_from_components` (`surface_only` / `with_uniforms_and_assets`) | **19.12 ns** / **30.77 ns** | — |
| `sync_surface_materials/cold_static_dedup` (`1k` / `10k`) | **177.33 µs** / **1.306 ms** | ~177 ns / ~131 ns |
| `sync_surface_materials/cow_fork_10_percent` (`1k` / `10k`) | **40.80 µs** / **208.73 µs** | ~408 ns / ~209 ns per fork |
| `sync_surface_materials/animated_owned_in_place_100_percent` (`1k` / `10k`) | **43.42 µs** / **227.75 µs** | ~43 ns / ~22.8 ns |
| `sync_surface_materials/noop_0_percent_changed` (`1k` / `10k`) | **18.67 µs** / **26.15 µs** | — |
| `scene_sync_1000` (`meshes` / `lights` / `cameras`) | **2.171 ms** / **29.76 µs** / **29.03 µs** | ~2.17 µs / ~30 ns / ~29 ns |

### 2.3 `kalpa_runtime` (`mod_heap`, `runtime_kpis`, `runtime_subsystems`)

| Suite | Benchmark | Median | Notes / Target |
|---|---|---:|---|
| `mod_heap` | `alloc_realloc_dealloc_128_to_1024B` | **12.74 ns** | `TalcLock` fast realloc |
| `mod_heap` | `multi_size_fragmentation_256` / `quota_boundary_rejection_64kib` | **4.965 µs** / **4.419 ns** | Clean O(1) quota denial |
| `runtime_kpis` | `cube_{fresh,hot_swap}_compile_and_load` | **4.19 ms / 4.09 ms** (idle) | `< 15 ms` PASS |
| `runtime_kpis` | `arena_{fresh,hot_swap}_compile_and_load` | **4.90 ms / 4.96 ms** (idle) | `< 15 ms` PASS |
| `runtime_subsystems` | `build_host_schema` | **1.135 µs** | — |
| `runtime_subsystems` | `read_write_{transform,dynamic_component}_pod` | **34.16 ns** / **36.95 ns** | Zero reflection |
| `runtime_subsystems` | `dynamic_states/transition_and_despawn_1000_entities` | **20.92 µs** | — |
| `runtime_subsystems` | `logging` (`push_512_wraparound` / `layer_capture_and_drain_512`) | **11.86 µs** / **52.42 µs** | — |
| `runtime_subsystems` | `ed25519_verify` (`kratu_inline` / `binary_bundle`) | **38.08 µs** / **37.88 µs** | `--features signed-mods` |

### 2.4 `kratu` (`kratu_pipeline`, `kratu_subsystems` — 48 Benchmarks)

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

### 2.5 `kratu_lsp` (`lsp_latency` — 14 Benchmarks)

| Operation | `cube` (Median) | `arena` (Median) | `coliseum` (19.3 KB, Median) |
|---|---:|---:|---:|
| `didOpen` / `didChange` | **187.08 µs** / **176.47 µs** | **240.98 µs** / **242.45 µs** | **1.746 ms** / **1.727 ms** |
| `hover` / `completion` | **3.57 µs** / **2.42 µs** | — | **2.57 µs** / **2.16 µs** |
| `definition` / `documentSymbol` | **2.58 µs** / **12.39 µs** | — | **6.70 µs** / **39.68 µs** |

### 2.6 `kalpa_cli` (`cli_ops` — 11 Benchmarks)

| Benchmark | Median | Throughput |
|---|---:|---:|
| `templates/render_{3d,hud,headless}` | **60.82 µs** / **66.28 µs** / **26.71 µs** | — |
| `scaffold/project_{3d,hud,headless}` | **381.23 µs** / **418.64 µs** / **317.29 µs** | — |
| `workflow/discover_scripts` / `fmt_check_batch` (8 scripts) | **27.83 µs** / **554.32 µs** | 287.4 Kelem/s / 14.43 Kelem/s |
| `workflow/lint_batch` / `transpile_check_batch` / `transpile_out_dir_batch` (8 scripts) | **1.667 ms** / **256.68 ms** / **250.53 ms** | `rustfmt` subprocess dominates `transpile` |

### 2.7 `ved` (`ved_overhead` — 10 Benchmarks)

| Benchmark | 1,000 Entities | 10,000 Entities | Scaling |
|---|---:|---:|---|
| `ved_blender_theme` / `ved_input_focus_arbitration` | **2.794 µs** / **361.63 µs** | — | Constant |
| `ved_headless_frame/collapsed_idle` | **510.15 µs** | **498.72 µs** | O(archetypes) / O(1) vs entities |
| `ved_headless_frame/expanded_10hz_refresh` | **726.29 µs** | **634.23 µs** | O(archetypes) |
| `ved_headless_frame/expanded_picker_rebuild` | **2.571 ms** | **2.020 ms** | UI tree respawn per keystroke |
| `inspector_euler_cache_hit` / `_miss` | **2.95 ns** / **13.53 ns** | — | — |

### 2.8 `sandbox` (`sandbox_games` — 8 Arcade Cartridges, `--features kratu-jit`)

| Game Cartridge | Compile + Mount (Median) | Steady-State 60 Hz Tick | Headroom vs 16.67 ms |
|---|---:|---:|---:|
| `sky_hopper` | **13.884 ms** (`< 15 ms` PASS) | — | — |
| `neon_breaker_2d` / `cyber_snake_2d` | **17.963 ms** / **18.614 ms** | **155.25 µs** / **146.41 µs** | `107×` / `113×` |
| `marble_labyrinth` / `orbital_td_3d` / `astro_vector` | **19.325 ms** / **21.318 ms** / **24.892 ms** | **155.93 µs** (`orbital_td_3d`) | `107×` |
| `dungeon_tactics` / `coliseum_3d` (2-file DAG) | **28.587 ms** / **31.151 ms** | **176.52 µs** (`coliseum_3d`) | `94×` |

---

## 3. Prioritized Optimization Recommendations

1. **Slice 4 `f32x4` SIMD + inline minimax `sin`/`cos` in `crates/kratu` JIT:**
   - *Measured gap:* `par_trig_orbit / 100k` is **`3.43×`** native (`1.232 ms` vs. `359.45 µs`) and `par_vec_integrate / 100k` is **`1.68×`** (`153.72 µs` vs. `91.37 µs`).
   - *Fix:* Vectorize `Vec3`/`Vec4`/`Quat` into Cranelift `f32x4` lanes and inline minimax `sin`/`cos` so FFI `libm`/`quat_from_euler` hops disappear, pulling both under `<= 1.15×` native.
2. **Coalesced structural `CmdBuf` replay (`crates/kalpa_runtime/src/ffi/cmd_replay.rs`):**
   - *Measured gap:* `jit_insert_component_1000` is **`6.95×`** native (`320.14 µs` vs. `46.06 µs`) and `jit_spawn_batch_1000` is **`3.88×`** (`110.57 µs` vs. `28.53 µs`), despite wire encoding taking just `15.4 µs` / `635 ns`.
   - *Fix:* Cache per-module `HandleId -> ComponentId` descriptors in a flat LUT outside the replay loop and group batch spawns/inserts into table-level bundle writes instead of per-entity `EntityWorldMut::insert_by_id`.
3. **Skip `rustfmt` subprocess in check/preview transpile paths (`kratu`, `kalpa_cli`):**
   - *Measured gap:* `transpile_rust_formatted` spends **`29.9–37.6 ms`** per file spawning `rustfmt` (~`257 ms` across 8 scripts) vs. **`28–458 µs`** for `transpile_rust_raw`.
   - *Fix:* Use unformatted emission for `--check` and diagnostic previews, and invoke `rustfmt` once over all emitted files under `--out-dir`.
4. **Per-function JIT caching or `opt_level = "none"` hot-reloads (`crates/kratu`):**
   - *Measured gap:* 250–290 line arcade cartridges take **`18.0–31.2 ms`** to full-compile in Cranelift (`sema` is only `1.0–1.5 ms`), exceeding the `< 15 ms` hot-reload budget.
   - *Fix:* Cache unchanged MIR function machine code across reloads so single-system live edits compile `< 5 ms`.
5. **Fast-path single-entity triggered JIT observers (`kalpa_runtime` Slot 2) & early-exit empty `kalpa_sync` queries (`kalpa_sync`):**
   - *Measured gap:* `jit_entity_event_trigger_256` (`37.98 µs`, **`3.10×`** native) opens a full Slot 2 cursor per observer firing; `kalpa_sync_static_noop_0pct / 10k` (`26.56 µs`, **`2.75×`** native) checks resources even when `Changed<SurfaceParams>` is empty; `sync_meshes_1000` (`2.171 ms`) recreates identical primitive `Mesh` assets.
   - *Fix:* Early-return on empty queries in `kalpa_sync`, add a weak `Mesh` cache keyed on `(kind, dims)`, and direct-dispatch single-entity `.entity(target)` observers.
6. **Eliminate redundant `RecordSlice::new` zero-fill (`kalpa_abi`) & isolate `ved` filter rebuilds (`ved`):**
   - Zero only headers + trailing alignment padding in `crates/kalpa_abi/src/cmd.rs`, and keep `ved`'s filter input outside `VedDrawerBody` to drop `2.0–2.6 ms` keystroke respawns.

---

## 4. Running Benchmarks

Automatic runs on `main` can invoke the consolidated script (skipped immediately on topic branches):

```bash
# Run Native vs. Transpiled Rust vs. Kalpa + Kratu JIT benchmarks directly
cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit
cargo bench -p kalpa_runtime --bench mod_heap -- native_global_alloc_vs_mod_heap
cargo bench -p kalpa_sync --bench sync_pipeline -- native_vs_kalpa_sync_materials
cargo bench -p sandbox --features kratu-jit --bench sandbox_games -- native_vs_transpiled_vs_jit_10_ticks

# Or regenerate the full workspace report into docs/benchmarks/README.md
./scripts/bench-report.sh --all --with-cov --force
```
