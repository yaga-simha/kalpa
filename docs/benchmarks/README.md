# Kalpa & Kratu Benchmark Suite

Honest, parity-verified Criterion and wire benchmarks across all 8 active native crates in the `kalpa` workspace (`kalpa_abi`, `kalpa_sync`, `kalpa_avian3d`, `kalpa_runtime`, `kratu`, `kratu_lsp`, `kalpa_cli`, and `examples/sandbox`).

> **Scope note:** The legacy `ved` crate is archived out of the active build and benchmark suite (`scripts/bench-report.sh`).

---

## 1. Environment, Toolchain & Measurement Protocol

- **Hardware:** Apple M4 Pro (14 cores: `hw.physicalcpu = 14`, `hw.logicalcpu = 14`), 48 GiB RAM (`51,539,607,552` bytes)
- **OS / Kernel:** `Darwin 27.2.0` (`RELEASE_ARM64_T6041 arm64`)
- **Toolchain:** `rustc 1.98.1 (48a229cea 2026-09-01)` / `cargo 1.98.1 (797e8a9bc 2026-08-05)`
- **Revision:** `63aadf5`
- **Build profile:** `cargo bench` (`[profile.bench]`, `opt-level = 3`) with `--all-features` / `--features kratu-jit,signed-mods` where applicable
- **Execution hygiene:**
  - All benchmarks ran **strictly sequentially** while the host CPU had zero concurrent build/test workers.
  - Every `native_vs_jit`, `runtime_kpis`, `sync_pipeline`, and `sandbox_games` comparison runs **pre-bench numerical, ULP, entity-count, and state parity assertions** before Criterion timing begins.
  - Benchmarks with accumulating state reset or bound entity state every 256 iterations outside `Instant::now()` via Criterion `iter_custom` so repeated samples never drift to `Inf`/`NaN` or stall on stale state.
  - Criterion defaults (`3.0 s` warmup, `5.0 s` measurement, `100` samples) apply unless explicitly configured per group (`sample_size(20|25|30)` or `sample_size(10)` for compile+mount groups).

---

## 2. Forensic Revision: Why Earlier "Faster Than Native" Claims Were Invalid

An audit of the prior benchmark suite identified seven concrete flaws that artificially penalized Native Bevy `0.20.1` and made Kalpa Cranelift JIT appear faster than native Rust on workloads where native Rust is actually at parity or faster:

1. **Minimax polynomial trig + `F32X4` SIMD vs. scalar IEEE-754 `libm`:**
   Kratu's JIT (`crates/kratu/src/jit/expr.rs`) lowers `sin`/`cos`/`tan` to a branchless 3-step Cody-Waite range reduction + degree-7 minimax polynomial (with CSE `sincos_cache` and `F32X4` lane vectorization for `math::quat_from_euler`), whereas the prior native baselines exclusively called full-precision IEEE-754 `f32::sin_cos()` and `glam::Quat::from_euler()`. On `trig_orbit/100k`, switching native Rust from `libm` (`676.33 µs`) to the exact same minimax polynomial (`271.65 µs`) removes **~2.5×** of the apparent gap before changing anything else.
2. **Bevy default `Query::par_iter_mut()` vs. matched intra-table batching:**
   Kalpa's `for_each_chunk` (`crates/kalpa_runtime/src/ffi/chunk_push.rs`) slices dense archetypes into `64`-row-aligned chunks (`PAR_CHUNK_ALIGN_ROWS = 64`, `MIN_PAR_CHUNK_ROWS = 512`) and hoists `ChunkView` dirty-tick updates (`dm_hoisted_mask`). The prior benchmarks compared against Bevy's unaligned `Query::par_iter_mut()` (`BatchingStrategy::new()`) without also benchmarking `Query::contiguous_par_iter_mut().batching_strategy(BatchingStrategy::fixed(bs))` matched to Kalpa's granularity. On `par_sin_cos_100k`, matched contiguous batching drops Native minimax from `73.84 µs` to **`44.92 µs`**—nearly **2× faster** than Kalpa JIT (`89.76 µs`).
3. **`16 B` vs. `1 B` struct layout mismatch & iterator choice in `reduce`/`count`:**
   Prior `count_filtered_25pct` packed native entities with a 16-byte `NativeMotion { euler: Vec3, active: bool }` against a 1-byte Kratu component, letting the JIT's 64-byte `I8X16` fast-path stream 16× fewer bytes; and `reduce_i32_100k` compared `q.iter().fold(...)` against contiguous slices. With an identical 1-byte `NativeFlag` layout, Native contiguous slice scan (`10.08 µs` @ 100k) beats Kalpa JIT (`10.81 µs`).
4. **Uncached Bevy `DespawnOnExit` vs. cached `DespawnQueryCache`:**
   Bevy's built-in `DespawnOnExit` (`despawn_all_where_with_caller`) allocates a fresh `QueryState` + `VecDeque` and queues per-entity `Commands::despawn`, whereas `kalpa_state_transition_system` uses a cached `DespawnQueryCache` and executes direct reverse-order `world.despawn` at `ModLifecycleFlush`. The revised suite separates both `native_bevy_despawn_on_exit_1000` and `native_cached_despawn_on_exit_1000` from `jit_state_despawn_on_exit_1000`.
5. **Unbounded iteration state drift & `jit_replay_insert_1000` no-op bug:**
   `jit_replay_insert_1000` previously never removed `ExtraTag` between iterations, turning iterations 2..N into zero-migration overwrites while Native benchmarks didn't even exist for `Commands::spawn_batch` / `insert`. Unreset `Transform`/`euler` loops also risked `Inf`/`NaN` drift (and `runtime_kpis` `trig_par` froze `elapsed`). Both are now reset/bounded every 256 iterations and paired with `native_commands_spawn_batch_1000` / `native_commands_insert_1000`.
6. **Non-equivalent micro-game benchmarks & missing parity checks:**
   The legacy 5-entity `combat_arena` schedule benchmark mixed app schedule boilerplate and `!has_pending` short-circuits with zero post-run numerical or state parity assertions. Every multi-target benchmark now asserts pre-bench numerical, ULP, count, and FSM state parity.
7. **Stale references:**
   Old `cube.kratu`, `games/*.kratu`, and archived `ved` crate references are removed across benches, scripts, and this report.

---

## 3. Native Bevy vs. Transpiled Rust vs. Kalpa JIT (`kalpa_runtime`)

Source: [`crates/kalpa_runtime/benches/native_vs_jit.rs`](../../crates/kalpa_runtime/benches/native_vs_jit.rs) (`cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit`).

> **Accuracy parity verified pre-bench:** Across 100,000 angles in `[0, 100)` radians, the Cranelift degree-7 minimax `(sin, cos)` matches IEEE-754 `libm` within `< 3e-7` max absolute error and `<= 4` ULP, and `trig_orbit` / `par_quat_euler` outputs agree with Native minimax within `< 1e-5`.

### 3.1 `@par` & Serial ECS Query Updates (`native_vs_jit_query_update`)

| Workload | Entities | Native Default `par_iter_mut` | Native Chunked `contiguous_par_iter_mut` | Transpiled Rust (`kratu::transpile_rust`) | Kalpa JIT (`ChunkView`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `par_vec_integrate` | 10,000 | 28.59 µs | 27.00 µs | 27.35 µs | **24.99 µs** |
| `par_vec_integrate` | 100,000 | 105.47 µs | 93.46 µs | 94.60 µs | **80.13 µs** |
| `par_trig_orbit` (`libm` / Transpiled `libm`) | 10,000 | 85.25 µs | — | 85.39 µs | — |
| `par_trig_orbit` (matched **minimax** / JIT) | 10,000 | 66.16 µs | 64.76 µs | — | **61.75 µs** |
| `par_trig_orbit` (`libm` / Transpiled `libm`) | 100,000 | 676.33 µs | — | 631.00 µs | — |
| `par_trig_orbit` (matched **minimax** / JIT) | 100,000 | 271.65 µs | 256.52 µs | — | **244.45 µs** |
| `serial_vec_integrate` (`iter` / `contiguous`) | 10,000 | 32.55 µs (`iter`) | 33.57 µs (`contig`) | 32.75 µs | **26.97 µs** |
| `sparse_filter_10pct` (`@par`) | 10,000 | 18.03 µs | **16.47 µs** | 17.60 µs | 19.00 µs |

*Takeaway:* Once minimax math and chunked batching are held equal, Kalpa JIT's hoisted dirty-tick mask (`dm_hoisted_mask`) gives only a modest edge on dense transform writes (`~1.05×–1.17×` vs. `contiguous_par_iter_mut`), while Native `contiguous_par_iter_mut` wins on sparse filtered updates (`16.47 µs` vs. `19.00 µs`).

### 3.2 `reduce` & Filtered `count` (`native_vs_jit_reduce_and_count`, 1 B Layout Parity)

| Workload | Entities | Native `iter()` | Native `contiguous` | Transpiled Rust | Kalpa JIT |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reduce_sum` (`f32`) | 10,000 | 19.86 µs | **13.11 µs** | 19.16 µs | 23.69 µs |
| `reduce_sum` (`f32`) | 100,000 | 115.57 µs | **67.19 µs** | 119.81 µs | 135.25 µs |
| `count_filtered_25pct` (1 B `MotionFlag`) | 10,000 | 8.21 µs | **8.03 µs** | 8.30 µs | 9.25 µs |
| `count_filtered_25pct` (1 B `MotionFlag`) | 100,000 | 11.12 µs | **10.08 µs** | 11.19 µs | 10.81 µs |

### 3.3 Isolated 100,000-Entity Kernels (`native_vs_jit_kernels_100k`)

| Kernel (100,000 entities) | Native Default `par_iter_mut` | Native Chunked `contiguous_par_iter_mut` | Transpiled Rust | Kalpa JIT |
| --- | ---: | ---: | ---: | ---: |
| `par_sin_cos_100k` (`libm`) | 85.16 µs | — | 118.92 µs | — |
| `par_sin_cos_100k` (matched **minimax**) | 73.84 µs | **44.92 µs** | — | 89.76 µs |
| `par_quat_euler_100k` (`libm`) | 207.71 µs | — | 211.00 µs | — |
| `par_quat_euler_100k` (matched **minimax**) | 163.39 µs | 161.08 µs | — | **142.35 µs** (`F32X4`) |
| `par_vec3_12b_add_100k` | 56.79 µs | **47.75 µs** | 56.85 µs | 52.06 µs |
| `reduce_i32_100k` | 11.34 µs (`iter`) | 11.49 µs (`contig`) | **11.22 µs** | 13.08 µs |

*Takeaway:* `rustc`/LLVM auto-vectorizes Native `contiguous_par_iter_mut` minimax `sin_cos` (`44.92 µs`) to nearly **2× faster** than Cranelift JIT (`89.76 µs`). Kalpa JIT wins only on `par_quat_euler_100k` (`142.35 µs` vs. `161.08 µs`) where Cranelift explicitly emits `F32X4` SIMD lanes for the quaternion cross-terms (`emit_quat_from_euler_simd`).

### 3.4 Commands, States, FSM, Messages & Observers (`native_vs_jit`)

| Operation | Native Default / Bevy | Native Cached / Chunked | Transpiled Rust | Kalpa JIT |
| --- | ---: | ---: | ---: | ---: |
| `spawn_batch_1000` | 29.28 µs | — | **27.31 µs** | 54.25 µs |
| `insert_component_1000` | 47.26 µs | — | **46.83 µs** | 60.64 µs |
| `despawn_1000` | **46.29 µs** | — | 46.45 µs | 46.32 µs |
| `despawn_on_exit_1000` (`DespawnOnExit`) | 72.28 µs | 76.07 µs (`QueryState`) | 72.57 µs | **40.26 µs** (direct `world.despawn`) |
| `fsm_transition_1000` | 10.89 µs | **10.38 µs** | 11.10 µs | 10.39 µs |
| `message_send_read_1000` | **10.35 µs** | — | 11.38 µs | 22.73 µs |
| `entity_event_trigger_256` | 12.73 µs | — | **12.51 µs** | 25.00 µs |
| `observer_cascade_64x4` (256 triggers) | **13.18 µs** | — | 13.27 µs | 31.98 µs |

### 3.5 Runtime KPI Suite (`kalpa_runtime/benches/runtime_kpis.rs`)

| Group / Benchmark | Native Default | Native Chunked / Commands | Kalpa JIT / Wire |
| --- | ---: | ---: | ---: |
| `chunk_view_jit_vs_native/vec_par` (10k) | 25.87 µs | 26.18 µs | **24.46 µs** |
| `chunk_view_jit_vs_native/vec_par` (100k) | 91.14 µs | 91.92 µs | **78.90 µs** |
| `chunk_view_jit_vs_native/trig_par` (10k, `libm` / minimax / JIT) | 80.35 µs (`libm`) / 61.44 µs (mm) | 61.40 µs (mm) | **58.66 µs** |
| `chunk_view_jit_vs_native/trig_par` (100k, `libm` / minimax / JIT) | 380.80 µs (`libm`) / 265.22 µs (mm) | 255.16 µs (mm) | **235.83 µs** |
| `cmd_buf_16b/spawn_batch_1000` (wire encode / Native `Commands` / JIT replay) | — | **29.35 µs** (Native) | 410.48 ns (encode) / 53.89 µs (replay) |
| `cmd_buf_16b/insert_1000` (wire encode / Native `Commands` / JIT replay) | — | **44.61 µs** (Native) | 7.00 µs (encode) / 59.90 µs (replay) |
| `kratu_e2e_compile_and_load/orbit` (fresh / hot-swap) | — | — | **1.465 ms** / **1.364 ms** |
| `kratu_e2e_compile_and_load/arena` (fresh / hot-swap) | — | — | **3.173 ms** / **3.079 ms** |

---

## 4. Canonical Sandbox Examples & 3-Way Parity (`examples/sandbox`)

Source: [`examples/sandbox/benches/sandbox_games.rs`](../../examples/sandbox/benches/sandbox_games.rs) (`cargo bench -p sandbox --features kratu-jit --bench sandbox_games`).

### 4.1 Fair 3-Way 10-Tick Parity (`native_vs_transpiled_vs_jit_10_ticks`)

| Example (10 ticks) | Native `libm` | Native `minimax_chunked` | Transpiled Rust | Kalpa JIT |
| --- | ---: | ---: | ---: | ---: |
| `05_parallel_simd` (32 entities, trig/mat4/quat + reduce/count/changed) | **1.083 ms** | 1.085 ms | 1.090 ms | 1.352 ms (+24.8%) |
| `combat_arena` (arena fixture combat + FSM waves + `DespawnOnExit`) | **1.048 ms** | — | 1.071 ms (+2.2%) | 1.586 ms (+51.3%) |

### 4.2 End-to-End Compile + Mount Latency (`sandbox_compile_and_mount`)

| Script | Compile + Mount Median |
| --- | ---: |
| `features/01_ecs_queries.kratu` | 4.336 ms |
| `features/05_parallel_simd.kratu` | 2.956 ms |
| `features/06_3d_pbr_camera.kratu` | 2.915 ms |
| `features/10_physics_avian3d.kratu` | 2.893 ms |
| `features/11_ui_layout.kratu` | 3.813 ms |
| `features/12_feathers_widgets.kratu` | 3.893 ms |
| `combined/physics_ui_sandbox.kratu` | 8.114 ms |
| `combined/tactical_fsm_hud.kratu` | 7.072 ms |
| `combined/arcade_2d_shader_audio.kratu` | 6.436 ms |
| `combined/multi_module_world_{core,fx,ui}.kratu` (3-file DAG) | 8.011 ms |
| `stress/stress_par_swarm.kratu` | 3.989 ms |
| `stress/stress_cmd_churn.kratu` | 3.968 ms |
| `stress/stress_observer_cascade.kratu` | 4.265 ms |
| `stress/stress_material_sync_cow.kratu` | 5.311 ms |
| `stress/stress_physics_queries.kratu` | 4.556 ms |
| `stress/stress_compiler_mega.kratu` | 5.385 ms |
| `stress/stress_hotreload_lifecycle.kratu` | 3.342 ms |

### 4.3 Steady-State 60 Hz Single-Frame Tick (`sandbox_frame_tick_60hz`)

| Scenario (1 `FixedUpdate` + `Update` + `ModLifecycleFlush` frame) | Median Frame Time | % of 16.67 ms (60 Hz) Budget |
| --- | ---: | ---: |
| `combined_physics_ui_sandbox` | 330.80 µs | 1.98% |
| `combined_tactical_fsm_hud` | 267.16 µs | 1.60% |
| `combined_arcade_2d_shader_audio` | 271.37 µs | 1.63% |
| `combined_multi_module_world_dag` (3 modules) | 344.04 µs | 2.06% |
| `stress_par_swarm` | 338.71 µs | 2.03% |
| `stress_cmd_churn` | 356.54 µs | 2.14% |
| `stress_observer_cascade` | 272.96 µs | 1.64% |
| `stress_material_sync_cow` | 297.65 µs | 1.79% |
| `stress_physics_queries` | 375.00 µs | 2.25% |
| `stress_compiler_mega` | 270.56 µs | 1.62% |
| `stress_hotreload_lifecycle` | 302.99 µs | 1.82% |

---

## 5. Sync Pipeline (`kalpa_sync`) — PBR, Scene, UI & Feathers

Source: [`crates/kalpa_sync/benches/sync_pipeline.rs`](../../crates/kalpa_sync/benches/sync_pipeline.rs) (`cargo bench -p kalpa_sync --all-features --bench sync_pipeline`).

| Group / Benchmark | 1,000 (or 250) Entities | 10,000 Entities |
| --- | ---: | ---: |
| `surface_material_key_from_components/surface_only` | 28.76 ns | — |
| `surface_material_key_from_components/with_uniforms_and_assets` | 38.62 ns | — |
| `sync_surface_materials/cold_static_dedup` | 441.77 µs | 1.067 ms |
| `sync_surface_materials/cow_fork_10_percent` | 95.05 µs | 241.56 µs |
| `sync_surface_materials/animated_owned_in_place_100_percent` | 100.50 µs | 318.54 µs |
| `sync_surface_materials/noop_0_percent_changed` | 71.12 µs | 72.40 µs |
| `scene_sync_1000/sync_meshes_1000` | 451.87 µs | — |
| `scene_sync_1000/sync_lights_1000` | 80.58 µs | — |
| `scene_sync_1000/sync_cameras_1000` | 80.89 µs | — |
| `native_vs_kalpa_sync_materials/native_animated_standard_material` | **26.66 µs** | **90.51 µs** |
| `native_vs_kalpa_sync_materials/kalpa_sync_animated_surface_params` | 105.63 µs | 323.07 µs |
| `native_vs_kalpa_sync_materials/native_static_noop_0pct` | **9.27 µs** | **9.37 µs** |
| `native_vs_kalpa_sync_materials/kalpa_sync_static_noop_0pct` | 72.48 µs | 74.47 µs |
| `ui_sync_1000/cold_layout_style_text_1000` (`bevy_ui`) | 1.700 ms | — |
| `ui_sync_1000/animated_layout_style_1000` (`bevy_ui`) | 150.27 µs | — |
| `ui_sync_1000/noop_0_percent_changed_1000` (`bevy_ui`) | 81.12 µs | — |
| `ui_sync_1000/ui_shader_material_cow_10pct_1000` (`bevy_ui`) | 125.90 µs | — |
| `feathers_sync_250/cold_widgets_and_panes_250` (`bevy_feathers`) | 1.328 ms | — |
| `feathers_sync_250/animated_sliders_toggles_250` (`bevy_feathers`) | 86.27 µs | — |
| `feathers_sync_250/noop_0_percent_changed_250` (`bevy_feathers`) | 78.63 µs | — |

---

## 6. Physics Integration (`kalpa_avian3d`)

Source: [`crates/kalpa_avian3d/benches/physics_sync.rs`](../../crates/kalpa_avian3d/benches/physics_sync.rs) (`cargo bench -p kalpa_avian3d --bench physics_sync`).

| Benchmark | Median Time |
| --- | ---: |
| `avian_body_collider_sync/cold_1000` | 2.936 ms |
| `avian_body_collider_sync/noop_steady_state_1000` | 221.60 µs |
| `avian_external_forces_1000/apply_force_and_impulse_1000` | 561.24 µs |
| `avian_external_forces_1000/noop_zero_forces_1000` | 564.69 µs |
| `avian_ray_probes_1000/sync_ray_probes_1000` | 314.60 µs |
| `avian_spatial_world_queries/raycast_hit/100` vs. `avian_raycast_c_abi/100` | **90.90 ns** vs. 91.45 ns |
| `avian_spatial_world_queries/raycast_hit/1000` vs. `avian_raycast_c_abi/1000` | 486.31 ns vs. **485.02 ns** |
| `avian_spatial_world_queries/shapecast_sphere_100` | 89.08 ns |

---

## 7. Runtime Subsystems & `ModHeap` (`kalpa_runtime`)

### 7.1 `ModHeap` (`TalcLock` Sandbox Allocator vs. Native Global Allocator)

Source: [`crates/kalpa_runtime/benches/mod_heap.rs`](../../crates/kalpa_runtime/benches/mod_heap.rs).

| Workload | Native Global Alloc | `ModHeap` (`TalcLock`) |
| --- | ---: | ---: |
| `single_alloc_dealloc/64` | **7.66 ns** | 11.63 ns |
| `single_alloc_dealloc/256` | **7.99 ns** | 11.60 ns |
| `single_alloc_dealloc/4096` | 13.81 ns | **11.57 ns** |
| `ring_256x256B_churn` | **2.74 µs** | 3.09 µs |
| `alloc_realloc_dealloc_128_to_1024B` | — | 13.30 ns |
| `multi_size_fragmentation_256` | — | 4.85 µs |
| `quota_boundary_rejection_64kib` | — | 4.39 ns |
| `drop_2MiB_1024_allocs` ($O(1)$ slab drop vs. 1,024 frees) | 21.82 µs | **462.36 ns** (~47× faster teardown) |

### 7.2 Runtime Subsystems (`runtime_subsystems`, `--features kratu-jit,signed-mods`)

| Benchmark | Median Time |
| --- | ---: |
| `runtime_host_schema/build_host_schema` | 15.12 µs |
| `runtime_inspector_ext/read_write_transform_pod` | 34.23 ns |
| `runtime_inspector_ext/read_write_dynamic_component_pod` | 36.39 ns |
| `runtime_dynamic_states/transition_and_despawn_1000_entities` | 16.79 µs |
| `runtime_logging/push_512_entries_wraparound` | 10.90 µs |
| `runtime_logging/layer_capture_and_drain_512` | 42.12 µs |
| `runtime_ed25519_verify/verify_kratu_inline_envelope` | 31.90 µs |
| `runtime_ed25519_verify/verify_binary_bundle_envelope` | 31.71 µs |

---

## 8. ABI Wire Microbenchmarks (`kalpa_abi`)

Source: [`crates/kalpa_abi/benches/abi_wire.rs`](../../crates/kalpa_abi/benches/abi_wire.rs) (`warmup=5, batches=50`).

| Benchmark | Min (ns) | Median (ns) | Mean (ns) | p95 (ns) | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cmd_writer_spawn_batch_1000` | 202.08 | 235.21 | 260.68 | 351.25 | 88,036.48 MiB/s |
| `cmd_writer_insert_1000` | 9,354.15 | 10,027.10 | 10,287.25 | 11,306.25 | 8,899.63 MiB/s |
| `cmd_writer_mixed_frame_stream` | 3.99 | 4.10 | 4.15 | 4.55 | 10,768.44 MiB/s |
| `cmd_frame_decode_walk_64kib` | 2.10 | 2.35 | 2.36 | 2.50 | 18,927.86 MiB/s |
| `inline_str_64_ascii_trunc` | 2.93 | 3.12 | 3.18 | 3.51 | 19,163.82 MiB/s |
| `inline_str_64_utf8_trunc` | 2.76 | 3.18 | 3.21 | 3.65 | 19,040.27 MiB/s |
| `inline_str_128_as_str_valid` | 4.70 | 5.51 | 5.25 | 5.96 | 18,156.47 MiB/s |
| `cmd_opcode_from_u8_sweep` | 0.32 | 0.33 | 0.34 | 0.36 | 2,843.19 MiB/s |

---

## 9. Compiler, LSP & CLI Tooling (`kratu`, `kratu_lsp`, `kalpa_cli`)

### 9.1 `kratu` Compiler Pipeline & Stage Breakdown (`kratu_pipeline`, `kratu_subsystems`)

| Fixture | Parse | Sema + MIR | Compile JIT | Compile Wasm | Transpile Rust (raw / formatted) | Format | Lint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_ecs_queries` | 50.34 µs | 285.68 µs | 2.891 ms | 38.75 µs | 165.46 µs / 32.922 ms | 108.31 µs | 363.09 µs |
| `arena` | 39.60 µs | 189.46 µs | 2.634 ms | 37.59 µs | 136.57 µs / 30.597 ms | 84.43 µs | 276.41 µs |
| `hologram` | 17.87 µs | 78.22 µs | 844.48 µs | 17.85 µs | 46.91 µs / 30.809 ms | 36.32 µs | 120.31 µs |
| `physics_ui_sandbox` | 117.39 µs | 647.61 µs | 6.502 ms | 99.31 µs | 357.01 µs / 35.165 ms | 253.80 µs | 1.042 ms |
| `tactical_fsm_hud` | 98.48 µs | 513.66 µs | 5.331 ms | 88.45 µs | 324.05 µs / 34.010 ms | 205.75 µs | 728.91 µs |
| `stress_compiler_mega` | 64.85 µs | 375.43 µs | 3.661 ms | 61.73 µs | 248.23 µs / 32.937 ms | 142.28 µs | 507.37 µs |
| `stress_50_sys` (50 systems) | 306.97 µs | 2.254 ms | 12.398 ms (12.211 ms inc. 1-fn edit) | 242.39 µs | 1.341 ms / 37.314 ms | 752.31 µs | 2.734 ms |

`kratu_pipeline` end-to-end (`e2e_parse_analyze_jit` / `jit_only` / `transpile_rust` with formatting):
- `ecs_queries`: `3.620 ms` / `2.990 ms` / `33.045 ms`
- `arena`: `3.048 ms` / `2.670 ms` / `31.636 ms`
- `hologram`: `1.016 ms` / `869.26 µs` / `30.971 ms`

Microbenchmarks (`M1`–`M5`):
- `kratu_m1_remedy6`: parse `13.74 µs`, sema `77.48 µs`, jit `828.15 µs`, wasm `27.26 µs`, transpile `5.831 ms`, fmt `29.14 µs`, lint `100.53 µs`
- `kratu_m2_remedy2`: parse `15.23 µs`, sema `89.73 µs`, jit `1.058 ms`, wasm `19.17 µs`, transpile `60.29 µs`, fmt `33.88 µs`, lint `116.41 µs`
- `kratu_m3_remedy1`: parse `17.14 µs`, sema `89.39 µs`, jit `1.083 ms`, wasm `22.88 µs`, transpile `51.76 µs`, fmt `35.88 µs`, lint `112.09 µs`
- `kratu_m4_when_immutable`: parse `13.82 µs`, sema `58.51 µs`, jit `833.75 µs`, wasm `15.07 µs`, transpile `43.31 µs`, fmt `28.65 µs`, lint `77.87 µs`
- `kratu_m5_fsm_behavior`: parse `19.90 µs`, sema `120.74 µs`, jit `1.127 ms`, wasm `20.15 µs`, transpile `66.76 µs`, fmt `42.56 µs`, lint `149.22 µs`

### 9.2 Language Server (`kratu_lsp/benches/lsp_latency.rs`)

| Fixture | `didOpen` | `didChange` | Hover | Completion | Definition | DocumentSymbol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ecs_queries` | 338.81 µs | 344.57 µs | 509.32 ns | 1.79 µs | 449.03 ns | 8.77 µs |
| `arena` | 239.05 µs | 239.55 µs | 976.28 ns | 1.73 µs | 441.67 ns | 10.77 µs |
| `parallel_simd` | 201.27 µs | 199.87 µs | 448.00 ns | 1.74 µs | 436.35 ns | 4.64 µs |
| `large_50kb` | 6.107 ms | 6.542 ms | 719.21 ns | 66.92 µs | 454.33 ns | 310.88 µs |
| `broken_syntax_lkg_ecs` | — | 55.18 µs | 513.79 ns | 6.98 µs | — | — |

### 9.3 CLI Operations (`kalpa_cli/benches/cli_ops.rs`)

| Operation | Median Time |
| --- | ---: |
| `templates/render_{3d,hud,headless}` | `668.24 ns` / `948.50 ns` / `535.94 ns` |
| `scaffold/project_{3d,hud,headless}` | `480.49 µs` / `344.18 µs` / `279.60 µs` |
| `workflow/discover_scripts` | `27.88 µs` |
| `workflow/fmt_check_batch` | `555.34 µs` |
| `workflow/lint_batch` | `1.426 ms` |
| `workflow/transpile_check_batch` | `1.866 ms` |
| `workflow/transpile_out_dir_batch` | `2.037 ms` |

---

## 10. Reproducing & Verifying

Run the workspace lint, compile, and single-iteration parity checks:

```bash
cargo clippy --workspace --all-features --benches --lib --tests -- -D warnings
cargo test --workspace --benches --all-features --no-run
```

Run the full sequential benchmark & verification report via [`scripts/bench-report.sh`](../../scripts/bench-report.sh) or individual Criterion targets:

```bash
cargo bench -p kalpa_abi --bench abi_wire
cargo bench -p kalpa_sync --all-features --bench sync_pipeline
cargo bench -p kalpa_avian3d --bench physics_sync
cargo bench -p kalpa_runtime --bench mod_heap
cargo bench -p kalpa_runtime --features kratu-jit,signed-mods --bench runtime_subsystems
cargo bench -p kalpa_runtime --features kratu-jit --bench runtime_kpis
cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit
cargo bench -p kratu --bench kratu_pipeline
cargo bench -p kratu --bench kratu_subsystems
cargo bench -p kratu_lsp --bench lsp_latency
cargo bench -p kalpa_cli --bench cli_ops
cargo bench -p sandbox --features kratu-jit --bench sandbox_games
```
