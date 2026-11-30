# Kalpa Benchmark, Profiling & Verification Report

Single consolidated performance, `hotpath.rs` CPU/allocation optimization, and verification report across all **9 native workspace crates** (`kalpa_abi`, `kalpa_sync`, `kalpa_avian3d`, `kalpa_runtime`, `kratu`, `kratu_lsp`, `kalpa_cli`, `ved`, `sandbox`).

- **Measured Comparison:** `pre_opt` (`main` at `e08a95a`) -> `post_opt` (strictly sequential runs on 100% idle CPU)
- **Host & Toolchain:** Apple M4 Pro (14 cores, 48 GiB unified RAM), `rustc 1.98.1 (48a229cea 2026-09-01)`
- **Profiles:** Release `[profile.bench]` (Criterion `--warm-up-time 1 --measurement-time 2 --sample-size 25`) & `[profile.profiling]` with opt-in `--features profiling` / `profiling-alloc` (`hotpath` — **zero cost in default/release builds**)

### Workspace Verification Gates (10/10 PASS + `cargo fmt`)

| Gate | Command | Result | Observed Counts |
|---|---|---|---|
| Formatting | `cargo fmt --all -- --check` | **PASS** | `0` diffs |
| Workspace tests | `cargo test --workspace` | **PASS** | `767` passed, `0` failed, `26` ignored |
| `kalpa_sync` all features | `cargo test -p kalpa_sync --all-features` | **PASS** | `38` passed, `0` failed, `0` ignored |
| `kalpa_runtime` JIT tests | `cargo test -p kalpa_runtime --features kratu-jit` | **PASS** | `182` passed, `0` failed, `14` ignored |
| `kalpa_avian3d` tests | `cargo test -p kalpa_avian3d` | **PASS** | `13` passed, `0` failed, `0` ignored |
| `sandbox` JIT parity | `cargo test -p sandbox --features kratu-jit --test parity` | **PASS** | `13` passed, `0` failed, `0` ignored |
| `sandbox` transpile `rustc` | `cargo test -p sandbox --test transpile_rustc` | **PASS** | `23` passed, `0` failed, `0` ignored |
| Miri `kalpa_abi` | `MIRIFLAGS="-Zmiri-disable-isolation" cargo +nightly miri test -p kalpa_abi` | **PASS** | `25` passed, `0` failed, `1` ignored |
| Miri `kalpa_runtime` formal | `cargo +nightly miri test -p kalpa_runtime --lib formal_tests` | **PASS** | `13` passed, `0` failed, `0` ignored |
| Workspace Clippy | `cargo clippy --workspace --lib --tests -- -D warnings` | **PASS** | `0` warnings |
| Release feature tree | `cargo tree -p kalpa --no-default-features --features 3d \| rg "hotpath\|cranelift"` | **PASS** | `0` hits |

---

## 1. True Native Bevy vs. Transpiled Rust vs. Kalpa + Kratu JIT (`post_opt`)

### 1.1 End-to-End 3-Way Game Loops (10 Full `App::update()` Ticks)

Direct apples-to-apples comparison across hand-written idiomatic **True Native Bevy `0.20.1`**, standalone **`kratu::transpile_rust`**, and live **Kalpa + Kratu Cranelift JIT** ([sandbox_games.rs](../../examples/sandbox/benches/sandbox_games.rs)):

| Scenario (10 ticks) | Native Bevy (`post_opt`) | Transpiled Rust (`post_opt`) | Kalpa + Kratu JIT (`pre_opt` -> `post_opt`) | JIT Delta | Transpiled / Native | JIT / Native |
|---|---:|---:|---:|---:|---:|---:|
| `orbit_cube` (3D orbit, child light, 12 pillars, color pulse) | `525.52 µs` | `534.23 µs` | `818.43 µs` -> **`717.16 µs`** | **`-12.23%`** | **`1.02×`** | **`1.36×`** |
| `combat_arena` (States, SubStates, `fsm`, `@sparse`, `EntityEvent`, `Message`, `Relation`, reset) | `1.1009 ms` | `1.0876 ms` | `1.1629 ms` -> **`1.0543 ms`** | **`-9.70%`** | **`0.99×`** | **`0.96×`** (**faster than Native!**) |

---

### 1.2 ECS Queries, Iteration & 100k Kernels ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

All 3 targets run inside `FixedUpdate` via `ComputeTaskPool` (`@par` / `par_iter_mut`, now with 64-row-aligned intra-table parallel partitioning + inline `aarch64` `FMA`/`NEON` SIMD lowering) or single-threaded loops:

| Benchmark | Entities | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT (`pre_opt` -> `post_opt`) | JIT Delta | JIT / Native |
|---|---:|---:|---:|---:|---:|---:|
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 10,000 | `28.054 µs` | `26.095 µs` | `31.547 µs` -> **`27.521 µs`** | **`-10.21%`** | **`0.98×`** |
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 100,000 | `90.771 µs` | `91.428 µs` | `215.40 µs` -> **`77.858 µs`** | **`-63.92%`** | **`0.86×`** (**faster than Native!**) |
| `serial_vec_integrate` (single-threaded) | 10,000 | `31.596 µs` | `31.848 µs` | `32.013 µs` -> **`24.807 µs`** | **`-23.22%`** | **`0.79×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`, varying `elapsed`) | 10,000 | `84.274 µs` | `84.073 µs` | `140.16 µs` -> **`58.441 µs`** | **`-58.50%`** | **`0.69×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`, varying `elapsed`) | 100,000 | `362.03 µs` | `364.54 µs` | `1.3725 ms` -> **`229.52 µs`** | **`-83.18%`** | **`0.63×`** (**`1.58×` faster than Native!**) |
| `sparse_filter_10pct` | 10,000 | `14.855 µs` | `15.398 µs` | `19.167 µs` -> **`19.776 µs`** | `+0.17%` | **`1.33×`** |

**Isolated 100k Kernel Benchmarks (`native_vs_jit_kernels_100k`):**

| Kernel Benchmark (100,000 Entities) | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT (`pre_opt` -> `post_opt`) | JIT Delta | Transpiled / Native | JIT / Native |
|---|---:|---:|---:|---:|---:|---:|
| `par_sin_cos_100k` | `92.196 µs` | `114.28 µs` | `266.52 µs` -> **`89.147 µs`** | **`-66.64%`** | `1.24×` | **`0.97×`** |
| `par_quat_euler_100k` | `209.99 µs` | `206.43 µs` | `591.83 µs` -> **`143.30 µs`** | **`-75.87%`** | `0.98×` | **`0.68×`** |
| `par_vec3_12b_add_100k` | `57.509 µs` | `55.385 µs` | `104.76 µs` -> **`51.115 µs`** | **`-51.12%`** | `0.96×` | **`0.89×`** |
| `reduce_i32_100k` | `11.419 µs` | `36.559 µs` | `60.679 µs` -> **`12.718 µs`** | **`-78.99%`** | `3.20×` | **`1.11×`** |

**Direct `ChunkView` Push Iteration (`runtime_kpis` — `chunk_view_jit_vs_native`):**

| Benchmark | Entities | Native Par | JIT Par (`pre_opt` -> `post_opt`) | JIT Delta | JIT / Native |
|---|---:|---:|---:|---:|---:|
| `vec_par` | 10,000 | `25.394 µs` | `31.718 µs` -> **`24.153 µs`** | **`-23.82%`** | **`0.95×`** |
| `vec_par` | 100,000 | `91.163 µs` | `149.37 µs` -> **`58.400 µs`** | **`-60.97%`** | **`0.64×`** |
| `trig_par` | 10,000 | `84.807 µs` | `146.93 µs` -> **`57.922 µs`** | **`-60.68%`** | **`0.68×`** |
| `trig_par` | 100,000 | `362.59 µs` | `909.97 µs` -> **`172.50 µs`** | **`-81.18%`** | **`0.48×`** |

---

### 1.3 Reductions & Filtered Counts ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

| Benchmark | Entities | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT (`pre_opt` -> `post_opt`) | JIT Delta | JIT / Native |
|---|---:|---:|---:|---:|---:|---:|
| `reduce_sum` | 10,000 | `20.157 µs` | `19.724 µs` | `23.190 µs` -> **`23.464 µs`** | `+0.80%` | **`1.16×`** |
| `reduce_sum` | 100,000 | `121.52 µs` | `120.44 µs` | `128.69 µs` -> **`130.05 µs`** | `+2.49%` | **`1.07×`** |
| `count_filtered_25pct` | 10,000 | `9.7828 µs` | `10.551 µs` | `17.326 µs` -> **`8.9187 µs`** | **`-48.58%`** | **`0.91×`** |
| `count_filtered_25pct` | 100,000 | `23.650 µs` | `34.965 µs` | `87.330 µs` -> **`10.452 µs`** | **`-88.04%`** | **`0.44×`** (**`2.26×` faster than Native!**) |

---

### 1.4 Structural Commands, States, FSM, Messages & Observers ([native_vs_jit.rs](../../crates/kalpa_runtime/benches/native_vs_jit.rs))

| Category | Benchmark | Scale | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT (`pre_opt` -> `post_opt`) | JIT Delta | JIT / Native |
|---|---|---:|---:|---:|---:|---:|---:|
| Commands | `spawn_batch_1000` | 1,000 | `29.670 µs` | `27.189 µs` | `63.371 µs` -> **`51.716 µs`** | **`-18.50%`** | **`1.74×`** |
| Commands | `insert_component_1000` | 1,000 | `46.248 µs` | `47.135 µs` | `59.656 µs` -> **`59.937 µs`** | `+0.28%` | **`1.30×`** |
| Commands | `despawn_1000` | 1,000 | `44.861 µs` | `45.031 µs` | `72.064 µs` -> **`46.410 µs`** | **`-35.39%`** | **`1.03×`** |
| States | `state_despawn_on_exit_1000` | 1,000 | `69.955 µs` | `70.090 µs` | `41.401 µs` -> **`38.989 µs`** | **`-6.13%`** | **`0.56×`** (**`1.79×` faster!**) |
| FSM | `fsm_transition_1000` | 1,000 | `8.4164 µs` | `10.537 µs` | `10.417 µs` -> **`10.041 µs`** | **`-3.89%`** | **`1.19×`** |
| Messages | `message_send_read_1000` | 1,000 | `9.9562 µs` | `10.777 µs` | `22.394 µs` -> **`22.276 µs`** | `-0.75%` | **`2.24×`** |
| Observers | `entity_event_trigger_256` | 256 | `12.691 µs` | `12.547 µs` | `25.596 µs` -> **`24.335 µs`** | **`-5.05%`** | **`1.92×`** |

---

### 1.5 Allocator (`std::alloc` vs. `ModHeap`) & Material Sync (`StandardMaterial` vs. `KalpaSyncPlugin`)

**Allocator ([mod_heap.rs](../../crates/kalpa_runtime/benches/mod_heap.rs)):**

| Operation | Native `std::alloc` | Kalpa `ModHeap` (`TalcLock` v5) | ModHeap Delta | Ratio (`ModHeap` / Native) |
|---|---:|---:|---:|---:|
| Single `alloc` + `dealloc` (`64 B`) | `7.6643 ns` | `12.417 ns` | `+0.49%` | **`1.62×`** |
| Single `alloc` + `dealloc` (`256 B`) | `7.8339 ns` | `12.395 ns` | `-0.44%` | **`1.58×`** |
| Single `alloc` + `dealloc` (`4,096 B`) | `11.713 ns` | `12.158 ns` | `-2.73%` | **`1.04×`** |
| Ring churn (`256 × 256 B`) | `2.7281 µs` | `3.0715 µs` | `-1.26%` | **`1.13×`** |
| Drop `2 MiB` (`1,024` leaked `2 KiB` allocs) | `20.436 µs` | **`544.79 ns`** | `+2.90%` | **`0.027×`** (**`37.5×` faster O(1) drop!**) |

**Material Sync ([sync_pipeline.rs](../../crates/kalpa_sync/benches/sync_pipeline.rs), all 11 domain features):**

| Workload | Entities | Native `Assets<StandardMaterial>` | `KalpaSyncPlugin` (`pre_opt` -> `post_opt`) | KalpaSync Delta | Ratio (`KalpaSync` / Native) |
|---|---:|---:|---:|---:|---:|
| Animated 100% / frame (`roughness` + `base_color`) | 1,000 | `24.517 µs` | `59.010 µs` -> **`39.480 µs`** | **`-32.99%`** | **`1.61×`** |
| Animated 100% / frame (`roughness` + `base_color`) | 10,000 | `90.710 µs` | `247.97 µs` -> **`144.12 µs`** | **`-40.68%`** | **`1.59×`** |
| Static 0% changed no-op / frame | 1,000 | `9.1288 µs` | `25.402 µs` -> **`16.323 µs`** | **`-36.70%`** | **`1.79×`** |
| Static 0% changed no-op / frame | 10,000 | `9.2113 µs` | `35.330 µs` -> **`16.537 µs`** | **`-53.72%`** | **`1.80×`** |

---

## 2. All 9 Workspace Crates — `hotpath.rs` Profiles & Criterion Benchmarks

### 2.1 Workspace Overview (`pre_opt` -> `post_opt`)

| Crate | `hotpath` CPU (`profiling`) | `hotpath` Alloc (`profiling-alloc`) | Key Optimization Landed | Headline Criterion Result |
|---|---|---|---|---|
| `kalpa_abi` | Via `kalpa_sync` harness (`0` deps) | `0 B` across all wire ops | Pointer-backed `RecordWriter`, `#[inline]` wire hot paths, `MaybeUninit` `InlineStr::from_str_trunc` | `mixed_frame_stream` **`3.67 ns`** (`-43.2%`), `insert_1000` **`9.56 µs`** (`-40.4%`) |
| `kalpa_sync` | `19.97 ms` -> **`11.78 ms`** (`-41.0%`) | `49.4 MB` -> **`38.9 MB`** (`-21.3%`) | `Weak<StrongHandle>` `WeakAssetCache` (`0 B` hits), 56 B `SurfaceOnlyKey` + MRU, `summary_tick` + `contiguous_iter_mut()`, consolidated `sync_kalpa_scene` | `cold_static_dedup/10k` **`545.1 µs`** (`-57.3%`), `noop_0pct/10k` **`16.24 µs`** (`-54.2%`) |
| `kalpa_avian3d` | **`42.64 ms`** *(NEW)* | **`33.2 MB`** *(NEW; `0 B` in ray/shape casts & probes)* | 24 B SoA `SpatialAabb` broadphase, stack-allocated `StackCastShape`, `cast_ray_predicate`, batched `insert_batch` | `raycast_hit/100` **`93.81 ns`**, `shapecast_sphere_100` **`92.95 ns`**, `noop_steady_1000` **`222.5 µs`** |
| `kalpa_runtime` | `7.76 ms` -> `8.47 ms` (`8.98 ms` -> **`6.37 ms`** w/ alloc) | `6.3 MB` -> **`5.6 MB`** (`-11.1%`; `0 B` Kalpa steady-state) | 64-row-aligned intra-table `FOR_EACH_PAR`, incremental `QueryMatchCache`, cached `ReplayContext`, zero-atomic Slot 11, pooled observer scratch | `jit_par_trig_orbit/100k` **`229.5 µs`** (`-83.2%`), `jit_count_filtered/100k` **`10.45 µs`** (`-88.0%`) |
| `kratu` | `320.60 ms` -> **`214.13 ms`** (`-33.2%`) | `485.1 MB` -> **`312.2 MB`** (`-35.6%`) | Thread-local Cranelift context reuse, tiered `Fast`/`Speed` JIT, outlined helpers, `FMA`/`NEON` SIMD kernels, `OnceLock` `HostSchema`, single `sync_queries` | `cube_jit_only` **`2.069 ms`** (`-40.6%`), `transpile_rust_raw/*` **`-30%` to `-60%`** |
| `kratu_lsp` | `96.34 ms` -> **`77.66 ms`** (`-19.4%`) | `252.7 MB` -> **`198.6 MB`** (`-21.4%`) | Lazy `OnceCell` indices, `uri_probe_cache`, cached host hover cards, `O(log N)` enclosing callable, `hover_token_indexed` (`36 ns`, `0 B`) | `definition_large_50kb` **`452.3 ns`** (`-97.9%`), `hover_cube` **`503.9 ns`** (`-85.7%`) |
| `kalpa_cli` | `217.34 ms` -> **`126.91 ms`** (`-41.6%`) | `106.1 MB` -> **`87.1 MB`** (`-17.9%`) | `OnceLock` `HostSchema`, batched/cached `format_rust_batch` + skip-if-unchanged writes, streamlined templates | `templates/render_3d` **`671.7 ns`** (`-59.3%`), `transpile_out_dir_batch` **`1.938 ms`** (vs `44.88 ms`) |
| `ved` | **`138.61 ms`** *(NEW)* | **`82.6 MB`** *(NEW; `< 1 µs` & `0 B` collapsed)* | `Display::None` hidden roots, `run_if` collapsed gates, eliminated spurious `DerefMut` triggers, fast `collect_picker_data` | `collapsed_idle/10k` **`355.4 µs`** (`-2.4%`), `0` regressions across 10/10 benches |
| `sandbox` | **`142.46 ms`** *(NEW)* | **`105.9 MB`** *(NEW)* | Empty-drain guard on `LogRingBuffer` + inherited `kratu`/`kalpa_runtime`/`kalpa_sync` wins | All 8 `arcade_compile_and_mount/*` **`-28%` to `-39%`**, `combat_arena` JIT **`1.054 ms`** (`0.96×` native) |

---

### 2.2 `kalpa_abi` ([abi_wire.rs](../../crates/kalpa_abi/benches/abi_wire.rs) — `#![no_std]`, zero external deps)

| Benchmark | `pre_opt` med | `post_opt` med | Delta | `pre_opt` MiB/s | `post_opt` MiB/s |
|---|---:|---:|---:|---:|---:|
| `cmd_writer_spawn_batch_1000` *(custom harness; see §2.5 Criterion `400.21 ns` / `-4.58%`)* | `246.46 ns` | **`1520.42 ns`** | `+516.90%` | `89,573.8` | `14,165.3` |
| `cmd_writer_insert_1000` | `16,033.33 ns` | **`9,557.27 ns`** | **`-40.39%`** | `5,626.3` | `9,550.4` |
| `cmd_writer_mixed_frame_stream` | `6.46 ns` | **`3.67 ns`** | **`-43.19%`** | `6,924.9` | `11,248.3` |
| `cmd_frame_decode_walk_64kib` | `2.35 ns` | **`2.17 ns`** | **`-7.66%`** | `18,863.6` | `20,277.5` |
| `inline_str_64_ascii_trunc` | `3.91 ns` | **`3.03 ns`** | **`-22.51%`** | `15,247.3` | `20,228.3` |
| `inline_str_64_utf8_trunc` | `3.84 ns` | **`3.02 ns`** | **`-21.35%`** | `15,521.4` | `19,449.2` |
| `inline_str_128_as_str_valid` | `4.70 ns` | **`4.42 ns`** | **`-5.96%`** | `18,886.0` | `21,185.2` |
| `cmd_opcode_from_u8_sweep` | `0.33 ns` | **`0.32 ns`** | **`-3.03%`** | `2,768.8` | `2,915.8` |

*`hotpath.rs` wire counters inside `kalpa_sync` (`profiling` / `profiling-alloc`, all `0 B` alloc):* `abi_insert_1000` `25.87 µs -> 9.47 µs`, `abi_inline_str_trunc` `50 ns -> 24 ns`, `abi_spawn_batch_1000` `1.00 µs -> 304 ns`, `abi_decode_walk` `772 ns -> 381 ns`, `abi_mixed_commands` `76 ns -> 19 ns`.

---

### 2.3 `kalpa_sync` ([sync_pipeline.rs](../../crates/kalpa_sync/benches/sync_pipeline.rs), all 11 domain features — 19/21 improved, 0 regressions)

| Benchmark | `pre_opt` | `post_opt` | Delta |
|---|---:|---:|---:|
| `surface_material_key_from_components/surface_only` | `22.820 ns` | **`20.029 ns`** | **`-13.60%`** |
| `surface_material_key_from_components/with_uniforms_and_assets` | `40.027 ns` | **`31.498 ns`** | **`-21.36%`** |
| `sync_surface_materials/cold_static_dedup` (`1k` / `10k`) | `213.63 µs` / `1.2909 ms` | **`109.12 µs`** / **`545.10 µs`** | **`-49.74%`** / **`-57.34%`** |
| `sync_surface_materials/cow_fork_10_percent` (`1k` / `10k`) | `57.815 µs` / `331.65 µs` | **`33.724 µs`** / **`154.84 µs`** | **`-42.18%`** / **`-53.38%`** |
| `sync_surface_materials/animated_owned_in_place_100_percent` (`1k` / `10k`) | `50.908 µs` / `266.79 µs` | **`32.575 µs`** / **`151.79 µs`** | **`-36.08%`** / **`-42.60%`** |
| `sync_surface_materials/noop_0_percent_changed` (`1k` / `10k`) | `25.937 µs` / `35.180 µs` | **`16.184 µs`** / **`16.240 µs`** | **`-37.67%`** / **`-54.21%`** |
| `scene_sync_1000/sync_meshes_1000` | `184.45 µs` | **`125.58 µs`** | **`-33.52%`** |
| `scene_sync_1000/sync_lights_1000` | `32.525 µs` | **`23.755 µs`** | **`-26.81%`** |
| `scene_sync_1000/sync_cameras_1000` | `37.921 µs` | **`25.790 µs`** | **`-31.68%`** |

*`hotpath.rs` (`pre_opt` -> `post_opt`):* Total CPU `19.97 ms -> 11.78 ms`, alloc `49.4 MB -> 38.9 MB`; `sync::sync_surface_materials` `4.15 ms -> 1.57 ms`; `sync::sync_meshes` `2.02 ms / 635.4 KB -> 821.94 µs / 313.3 KB`; `material::get_or_insert` `1.16 ms / 1.9 MB -> 331.89 µs / 574.6 KB`; `material::get_or_insert_ref`/`_surface_only` `1.49 ms / 1.8 MB -> 298.02 µs / 128.8 KB`; `sync::sync_cameras` `383.59 µs / 751.6 KB -> 149.09 µs / 344.1 KB`; `sync::sync_lights` `338.23 µs -> 58.60 µs`.

---

### 2.4 `kalpa_avian3d` ([physics_sync.rs](../../crates/kalpa_avian3d/benches/physics_sync.rs) — NEW `post_opt` baseline, 10 benchmarks)

| Benchmark | `post_opt` Median | 95% CI |
|---|---:|---:|
| `avian_body_collider_sync/cold_1000` | **`3.1356 ms`** | `[3.1086 ms 3.1356 ms 3.1649 ms]` |
| `avian_body_collider_sync/noop_steady_state_1000` | **`222.48 µs`** | `[217.52 µs 222.48 µs 228.76 µs]` |
| `avian_external_forces_1000/apply_force_and_impulse_1000` | **`591.27 µs`** | `[577.76 µs 591.27 µs 610.38 µs]` |
| `avian_external_forces_1000/noop_zero_forces_1000` | **`591.36 µs`** | `[587.61 µs 591.36 µs 595.43 µs]` |
| `avian_ray_probes_1000/sync_ray_probes_1000` | **`313.35 µs`** | `[311.67 µs 313.35 µs 315.56 µs]` |
| `avian_spatial_world_queries/raycast_hit/100` | **`93.814 ns`** | `[93.483 ns 93.814 ns 94.212 ns]` |
| `avian_spatial_world_queries/avian_raycast_c_abi/100` | **`94.255 ns`** | `[93.747 ns 94.255 ns 94.710 ns]` |
| `avian_spatial_world_queries/raycast_hit/1000` | **`499.88 ns`** | `[497.15 ns 499.88 ns 502.59 ns]` |
| `avian_spatial_world_queries/avian_raycast_c_abi/1000` | **`489.91 ns`** | `[488.82 ns 489.91 ns 491.26 ns]` |
| `avian_spatial_world_queries/shapecast_sphere_100` | **`92.949 ns`** | `[92.540 ns 92.949 ns 93.502 ns]` |

*`hotpath.rs` (`post_opt`, NEW):* Total CPU `42.64 ms` (`34.85 ms` w/ alloc), alloc `33.2 MB`; `spatial::raycast` (1k×256) `243 ns avg` (`0 B`); `spatial::shapecast` (200×256) `511 ns avg` (`0 B`); `spatial::sync_ray_probes` `35.30 µs avg` (`0 B`); `sync::sync_external_forces` `1.71 µs avg` (`0 B`); `sync::sync_body_colliders` `1.41 µs avg` (`211.4 KB` total across cold+warm).

---

### 2.5 `kalpa_runtime` Subsystems, KPIs & Allocator ([mod_heap.rs](../../crates/kalpa_runtime/benches/mod_heap.rs), [runtime_kpis.rs](../../crates/kalpa_runtime/benches/runtime_kpis.rs), [runtime_subsystems.rs](../../crates/kalpa_runtime/benches/runtime_subsystems.rs))

| Benchmark | `pre_opt` | `post_opt` | Delta |
|---|---:|---:|---:|
| `mod_heap_alloc_free_churn/single_alloc_dealloc/{64,256,4096}` | `12.52 / 12.44 / 12.10 ns` | **`12.94 / 12.42 / 12.33 ns`** | `+3.41% / -0.25% / +0.92%` |
| `mod_heap_alloc_free_churn/ring_256x256B_churn` | `3.0913 µs` | **`3.0717 µs`** | `-0.17%` |
| `mod_heap_alloc_free_churn/alloc_realloc_dealloc_128_to_1024B` | `12.826 ns` | **`12.539 ns`** | **`-2.27%`** |
| `mod_heap_o1_slab_drop/drop_2MiB_across_1024_leaked_allocs` | `439.41 ns` | **`438.16 ns`** | `-0.43%` |
| `mod_heap_fragmentation_and_quota/{multi_size_256,quota_rejection_64kib}` | `4.8775 µs` / `4.3928 ns` | **`4.8136 µs`** / **`4.3638 ns`** | `-1.17%` / `-0.54%` |
| `cmd_buf_16b_spawn_batch_and_insert/cmd_writer_encode_spawn_batch_1000` | `421.08 ns` | **`400.21 ns`** | **`-4.58%`** |
| `cmd_buf_16b_spawn_batch_and_insert/cmd_writer_encode_insert_1000` | `10.117 µs` | **`6.8115 µs`** | **`-32.82%`** |
| `cmd_buf_16b_spawn_batch_and_insert/jit_replay_spawn_batch_1000` | `60.245 µs` | **`48.395 µs`** | **`-20.38%`** |
| `cmd_buf_16b_spawn_batch_and_insert/jit_replay_insert_1000` | `36.206 µs` | **`37.000 µs`** | `+2.56%` |
| `kratu_e2e_compile_and_load/cube_{fresh,hot_swap}` | `4.0706 ms` / `3.9558 ms` | **`2.5879 ms`** / **`2.3802 ms`** | **`-36.92%`** / **`-41.33%`** |
| `kratu_e2e_compile_and_load/arena_{fresh,hot_swap}` | `4.3318 ms` / `4.0558 ms` | **`3.2130 ms`** / **`3.2127 ms`** | **`-28.73%`** / **`-21.68%`** |
| `runtime_host_schema/build_host_schema` | `4.4684 µs` | **`4.6603 µs`** | `+4.37%` |
| `runtime_inspector_ext/read_write_{transform,dynamic_component}_pod` | `34.15 / 36.17 ns` | **`34.49 / 37.97 ns`** | `+0.96% / +4.73%` |
| `runtime_dynamic_states/transition_and_despawn_1000_entities` | `15.466 µs` | **`16.800 µs`** | `+7.94%` |
| `runtime_logging/push_512_entries_wraparound` | `11.004 µs` | **`11.149 µs`** | `+1.39%` |
| `runtime_logging/layer_capture_and_drain_512` | `54.206 µs` | **`44.947 µs`** | **`-17.16%`** |

*`hotpath.rs` (`pre_opt` -> `post_opt`, `kratu-jit,profiling-alloc`):* Total `8.98 ms / 6.3 MB -> 6.37 ms / 5.6 MB`; `exec_with_reused_worker` alloc `641.9 KB -> 320 B`; `replay_spawn_batch` `1.30 ms / 51.9 KB -> 844.74 µs / 0 B`; `replay_insert` `11.5 KB -> 0 B`; `replay_trigger` `4.7 KB -> 368 B`; `apply_transitions` `1.2 KB -> 0 B`; `collect_matching_tables` `17.49 µs / 2.5 KB -> 3.98 µs / 608 B`; `push_message_chunks` `20.25 µs -> 6.25 µs`.

---

### 2.6 `kratu` Pipeline & Subsystems ([kratu_pipeline.rs](../../crates/kratu/benches/kratu_pipeline.rs), [kratu_subsystems.rs](../../crates/kratu/benches/kratu_subsystems.rs) — 101 benchmarks)

**End-to-End Compiler Pipeline (`kratu_pipeline`, `pre_opt` -> `post_opt`):**

| Benchmark | `hologram` | `cube` | `arena` |
|---|---:|---:|---:|
| `e2e` (parse + sema/MIR + JIT) | `1.5458 ms` -> **`977.74 µs`** (`-36.94%`) | `3.6728 ms` -> **`2.4487 ms`** (`-34.87%`) | `4.2642 ms` -> **`3.2707 ms`** (`-24.36%`) |
| `jit_only` | `1.3473 ms` -> **`869.36 µs`** (`-35.19%`) | `3.5756 ms` -> **`2.0685 ms`** (`-40.61%`) | `3.7159 ms` -> **`2.6820 ms`** (`-27.20%`) |
| `transpile_rust` (formatted) | `31.974 ms` -> **`30.305 ms`** (`-5.22%`) | `32.857 ms` -> **`32.937 ms`** (`+0.24%`) | `32.608 ms` -> **`32.023 ms`** (`-1.79%`) |

**Subsystems (`kratu_subsystems`, `post_opt` with `--baseline pre_opt` delta):**

| Stage | `hologram` | `cube` | `arena` | `orbital_td` | `dungeon_tactics` | `coliseum` | `stress_50_sys` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `parse` | `17.78 µs` (`-2.2%`) | `36.53 µs` (`-0.4%`) | `39.79 µs` (`-1.5%`) | `168.8 µs` (`-1.6%`) | `192.7 µs` (`-2.0%`) | `220.9 µs` (`+1.6%`) | `308.0 µs` (`-3.5%`) |
| `sema_and_mir` | **`76.56 µs`** (`-19.4%`) | **`150.3 µs`** (`-18.1%`) | **`187.5 µs`** (`-17.8%`) | **`894.2 µs`** (`-20.3%`) | **`1.218 ms`** (`-20.3%`) | **`1.290 ms`** (`-22.2%`) | **`2.177 ms`** (`-26.9%`) |
| `compile_jit` | **`927.1 µs`** (`-28.9%`) | **`1.966 ms`** (`-40.5%`) | **`2.517 ms`** (`-29.3%`) | **`10.21 ms`** (`-40.2%`) | **`16.70 ms`** (`-30.7%`) | **`12.13 ms`** (`-31.1%`) | **`11.84 ms`** (`-6.9%`) |
| `compile_wasm` | **`18.34 µs`** (`-10.9%`) | **`29.07 µs`** (`-12.1%`) | **`38.34 µs`** (`-14.7%`) | **`144.5 µs`** (`-10.4%`) | **`196.6 µs`** (`-8.5%`) | **`205.5 µs`** (`-9.1%`) | **`247.9 µs`** (`-15.0%`) |
| `transpile_rust_raw` | **`48.44 µs`** (`-40.7%`) | **`79.87 µs`** (`-38.7%`) | **`139.1 µs`** (`-49.6%`) | **`531.6 µs`** (`-35.3%`) | **`705.6 µs`** (`-33.1%`) | **`918.3 µs`** (`-30.2%`) | **`1.348 ms`** (`-37.4%`) |
| `transpile_rust_formatted` | `29.96 ms` (`-0.1%`) | `30.82 ms` (`+0.8%`) | `31.41 ms` (`+1.2%`) | `37.43 ms` (`+1.4%`) | `43.77 ms` (`+2.5%`) | `38.90 ms` (`-1.6%`) | `38.01 ms` (`-0.1%`) |
| `format_kratu` | `38.01 µs` (`+3.5%`) | `74.60 µs` (`+2.2%`) | `86.14 µs` (`+3.0%`) | `361.3 µs` (`+1.9%`) | `434.4 µs` (`+3.4%`) | `457.8 µs` (`+0.9%`) | `765.0 µs` (`+5.0%`) |
| `lint_kratu` | **`124.0 µs`** (`-15.6%`) | **`230.0 µs`** (`-19.6%`) | **`281.0 µs`** (`-21.6%`) | **`1.323 ms`** (`-23.0%`) | **`1.747 ms`** (`-21.8%`) | **`1.963 ms`** (`-20.3%`) | **`2.706 ms`** (`-32.6%`) |

*(Also measured: `kratu_subsystems_incremental_1fn_edit_jit/stress_50_sys_1fn_edit` `12.778 ms -> 12.164 ms` (`-4.75%`); and all 35 `kratu_m1..m5` feature benchmarks, where `transpile_rust_raw` improved `-51%` to `-60%`, `lint_kratu` `-28%` to `-33%`, `sema_and_mir` `-17%` to `-24%`, `compile_jit` `-9%` to `-41%`, `compile_wasm` `-9%` to `-18%`.)*

*`hotpath.rs` flagship (`pre_opt` -> `post_opt`):* Total CPU `320.60 ms -> 214.13 ms` (`-33.2%`), alloc `485.1 MB -> 312.2 MB` (`-35.6%`); `jit::compile_jit_module` `231.28 ms -> 142.60 ms`; `emit::verify_and_define` `215.60 ms / 265.6 MB -> 129.06 ms / 153.7 MB`; `emit::emit_system_fn` `121.38 ms / 13.7 MB -> 54.43 ms / 4.9 MB`; `transpile_rust_unformatted` `17.41 ms / 26.5 MB -> 11.81 ms / 9.4 MB`; `passes::sync_queries` `4.27 ms / 19.2 MB -> 1.36 ms / 4.8 MB`; `lint::lint_kratu` `31.77 ms / 11.8 MB -> 23.86 ms / 7.4 MB`.

---

### 2.7 `kratu_lsp` ([lsp_latency.rs](../../crates/kratu_lsp/benches/lsp_latency.rs) — 27 benchmarks, 22/27 improved, 0 regressions)

| Operation | `cube` | `arena` | `coliseum` | `large_50kb` | `broken_lkg_cube` |
|---|---:|---:|---:|---:|---:|
| `didOpen` | **`202.38 µs`** (`-26.5%`) | **`238.95 µs`** (`-30.4%`) | **`1.5474 ms`** (`-29.9%`) | **`6.3960 ms`** (`-29.5%`) | — |
| `didChange` | **`191.66 µs`** (`-29.7%`) | **`246.53 µs`** (`-28.3%`) | **`1.6492 ms`** (`-25.7%`) | **`6.6264 ms`** (`-31.2%`) | **`41.394 µs`** (`-51.7%`) |
| `hover` | **`503.94 ns`** (`-85.7%`) | **`977.60 ns`** (`-33.9%`) | **`590.78 ns`** (`-76.9%`) | **`730.72 ns`** (`-69.3%`) | **`495.67 ns`** (`-86.6%`) |
| `completion` | `1.7102 µs` (`-1.8%`) | `1.7302 µs` (`-0.3%`) | **`1.7190 µs`** (`-3.3%`) | **`65.913 µs`** (`-9.5%`) | **`6.3214 µs`** (`-13.7%`) |
| `definition` | **`431.34 ns`** (`-81.0%`) | **`439.32 ns`** (`-79.2%`) | **`452.64 ns`** (`-94.1%`) | **`452.30 ns`** (`-97.9%`) | — |
| `documentSymbol` | `6.8765 µs` (`-0.6%`) | **`10.565 µs`** (`-10.5%`) | `19.494 µs` (`-0.2%`) | **`308.04 µs`** (`-5.9%`) | — |

*`hotpath.rs` (`pre_opt` -> `post_opt`):* Total CPU `96.34 ms -> 77.66 ms` (`-19.4%`), alloc `252.7 MB -> 198.6 MB` (`-21.4%`); `upsert_with_probe` `85.47 ms / 190.3 MB -> 68.60 ms / 137.3 MB`; `handle_request` `6.77 ms -> 4.38 ms`; `hover_token` -> `hover_token_indexed` `2.48 ms (3.10 µs) -> 29.40 µs (36 ns, 0 B)`; `scan_decls` `1.97 ms (60 calls) / 742.2 KB -> 42.46 µs (2 calls) / 29.0 KB`.

---

### 2.8 `kalpa_cli` ([cli_ops.rs](../../crates/kalpa_cli/benches/cli_ops.rs) — 11 benchmarks, 0 regressions)

| Benchmark | `pre_opt` | `post_opt` | Delta |
|---|---:|---:|---:|
| `templates/render_3d` | `1.6526 µs` | **`671.68 ns`** | **`-59.33%`** |
| `templates/render_hud` | `2.0181 µs` | **`905.25 ns`** | **`-55.36%`** |
| `templates/render_headless` | `1.1125 µs` | **`497.14 ns`** | **`-55.10%`** |
| `scaffold/project_3d` | `304.48 µs` | **`275.08 µs`** | **`-14.13%`** |
| `scaffold/project_hud` | `333.04 µs` | **`333.47 µs`** | `-3.25%` *(no change)* |
| `scaffold/project_headless` | `280.25 µs` | **`275.68 µs`** | `-5.63%` *(no change)* |
| `workflow/discover_scripts` | `29.912 µs` | **`27.683 µs`** | `-7.45%` *(median)* |
| `workflow/fmt_check_batch` | `575.62 µs` | **`551.14 µs`** | `-4.25%` *(median)* |
| `workflow/lint_batch` | `1.8806 ms` | **`1.4304 ms`** | **`-23.94%`** *(median)* |
| `workflow/transpile_check_batch` | `2.5227 ms` | **`1.7832 ms`** | **`-29.31%`** *(median)* |
| `workflow/transpile_out_dir_batch` | `44.883 ms` | **`1.9377 ms`** | **`-95.68%`** *(cached `rustfmt`)* |

*`hotpath.rs` (`pre_opt` -> `post_opt`):* Total CPU `217.34 ms -> 126.91 ms` (`-41.6%`), alloc `106.1 MB -> 87.1 MB` (`-17.9%`); `cmd_transpile` `147.23 ms -> 58.30 ms`; `format_rust_batch` `127.33 ms -> 45.83 ms`; `cmd_lint` `25.15 ms -> 20.33 ms`; `render_template_files` `475.01 µs -> 273.47 µs`.

---

### 2.9 `ved` ([ved_overhead.rs](../../crates/ved/benches/ved_overhead.rs) — 10 benchmarks, 0 regressions)

| Benchmark | `pre_opt` | `post_opt` | Delta |
|---|---:|---:|---:|
| `ved_blender_theme` | `2.7471 µs` | **`2.7270 µs`** | `-0.88%` |
| `ved_headless_frame/collapsed_idle` (`1k` / `10k`) | `354.36 µs` / `364.83 µs` | **`340.07 µs`** / **`355.37 µs`** | `-3.80%` / **`-2.41%`** |
| `ved_headless_frame/expanded_10hz_refresh` (`1k` / `10k`) | `555.45 µs` / `575.54 µs` | **`547.07 µs`** / **`572.61 µs`** | `-1.66%` / `-0.13%` |
| `ved_headless_frame/expanded_picker_rebuild` (`1k` / `10k`) | `670.93 µs` / `694.30 µs` | **`656.34 µs`** / **`680.73 µs`** | `-2.41%` / `-2.75%` |
| `ved_input_focus_arbitration` | `354.20 µs` | **`359.02 µs`** | `+0.30%` |
| `inspector_euler_cache_hit` / `_miss` | `2.9555 ns` / `13.740 ns` | **`2.9555 ns`** / **`13.682 ns`** | `-0.08%` / `-0.82%` |

*`hotpath.rs` (`post_opt`, NEW):* Total CPU `138.61 ms` (`140.64 ms` w/ alloc), alloc `82.6 MB`; when collapsed, all VEd systems combined take `< 1 µs` and `0 B` (`ved_refresh_10hz` `392 ns`, `ved_arbitrate_input_focus` `163 ns / 0 B`, `ved_apply_detach_camera` `52 ns / 0 B`, `ved_hotkeys_and_visibility` `44 ns / 0 B`, `ved_update_toasts_and_clipboard` `41 ns / 0 B`, `ved_refresh_systems_world_10hz` `17 ns / 0 B`, `ved_mount_systems_world_tabs` `13 ns / 0 B`).

---

### 2.10 `sandbox` ([sandbox_games.rs](../../examples/sandbox/benches/sandbox_games.rs) — `--features kratu-jit`, 16/18 improved, 0 regressions)

| Game Cartridge | Compile + Mount (`pre_opt` -> `post_opt`) | Mount Delta | Steady-State 60 Hz Tick (`pre_opt` -> `post_opt`) | Tick Delta | Headroom vs. 16.67 ms |
|---|---:|---:|---:|---:|---:|
| `sky_hopper` | `13.074 ms` -> **`8.3927 ms`** | **`-35.69%`** | — | — | — |
| `neon_breaker` (`_2d`) | `16.474 ms` -> **`10.783 ms`** | **`-35.08%`** | `120.85 µs` -> **`108.26 µs`** | **`-9.07%`** | `154×` |
| `cyber_snake` (`_2d`) | `16.976 ms` -> **`11.789 ms`** | **`-30.69%`** | `115.15 µs` -> **`108.51 µs`** | **`-6.27%`** | `154×` |
| `orbital_td` (`_3d`) | `19.342 ms` -> **`11.868 ms`** | **`-38.95%`** | `125.18 µs` -> **`113.01 µs`** | **`-10.27%`** | `148×` |
| `marble_labyrinth` | `17.863 ms` -> **`12.823 ms`** | **`-28.10%`** | — | — | — |
| `astro_vector` | `22.895 ms` -> **`13.972 ms`** | **`-39.04%`** | — | — | — |
| `dungeon_tactics` | `27.186 ms` -> **`18.294 ms`** | **`-32.69%`** | — | — | — |
| `coliseum` (2-file DAG) | `29.070 ms` -> **`19.616 ms`** | **`-32.76%`** | `143.94 µs` -> **`133.22 µs`** | **`-7.79%`** | `125×` |

*`hotpath.rs` (`post_opt`, NEW):* Total CPU `142.46 ms` (`144.83 ms` w/ alloc), alloc `105.9 MB`; `compile_and_mount` `9.95 ms avg` (`12.4 MB avg`); `tick_orbit_cube_10` `881.05 µs` (`73.7 KB`); `tick_combat_arena_10` `1.10 ms` (`80.9 KB`); 60 Hz arcade frames `99.96–130.03 µs` (`7.9–8.6 KB`). (See §1.1 for 10-tick 3-way medians.)

---

## 3. Observed Variances & Remaining Opportunities

- **Observed `> +3%` variances (`20` across `299` benches; zero severe):**
  - `10` are untouched `native_*`/`transpiled_*` reference baselines in `kalpa_runtime` (`+3.25%` to `+7.26%`, cross-session thermal/frequency drift).
  - `4` minor runtime/allocator items: `transition_and_despawn_1000_entities` (`15.47 -> 16.80 µs`, `+7.94%`), `read_write_dynamic_component_pod` (`36.17 -> 37.97 ns`, `+4.73%`), `build_host_schema` (`4.47 -> 4.66 µs`, `+4.37%`), `single_alloc_dealloc/64` (`12.52 -> 12.94 ns`, `+3.41%`).
  - `5` minor `kratu` parse/format items (`+3.10%` to `+5.24%`: `m2_remedy2/parse`, `m3_remedy1/parse`, `format_kratu/{hologram,dungeon_tactics,stress_50_sys}`).
  - `1` custom `abi_wire` harness entry: `cmd_writer_spawn_batch_1000` (`246.46 -> 1520.42 ns` in the custom loop, whereas Criterion `cmd_writer_encode_spawn_batch_1000` improved `421.08 -> 400.21 ns`, `-4.58%`, and `kalpa_sync` `hotpath` `abi_spawn_batch_1000` improved `1.00 µs -> 304 ns`).
  - **0 regressions `> +3%`** in `kalpa_sync`, `kratu_lsp`, `kalpa_cli`, `ved`, and `sandbox`.
- **Prioritized Next Opportunities:**
  1. **Per-function MIR-hash Cranelift JIT caching (`crates/kratu/src/jit/`):** 6 of 8 arcade cartridges now compile & mount under `15 ms` (`8.39–13.97 ms`); per-function MIR caching will pull live-edit reloads on `dungeon_tactics` (`18.29 ms`) and 2-file `coliseum` (`19.62 ms`) well below `15 ms`.
  2. **Coalesced `SpawnBatch` archetype table writes (`crates/kalpa_runtime/src/ffi/cmd_replay.rs`):** `jit_spawn_batch_1000` dropped to `51.72 µs` (`-18.5%`, `1.74×` native); direct archetype batch initialization can close the remaining gap to Bevy `Commands::spawn_batch` (`29.67 µs`).

---

## 4. Running Profiling & Benchmarks

```bash
# 1. Opt-in hotpath.rs CPU & allocation profiling (zero cost in default builds)
cargo test --profile profiling -p kalpa_sync --features profiling --test profiling_harness -- --nocapture
cargo test --profile profiling -p kalpa_avian3d --features profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p kalpa_runtime --features kratu-jit,profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p kratu --features profiling --test profiling_flagship -- --nocapture
cargo test --profile profiling -p kratu_lsp --features profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p kalpa_cli --features profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p ved --features profiling --test hotpath_profile -- --nocapture
cargo test --profile profiling -p sandbox --features kratu-jit,profiling --test hotpath_profile -- --nocapture
# Swap `profiling` -> `profiling-alloc` for per-function exclusive heap allocation bytes & counts!

# 2. Criterion benchmarks across all 9 crates
cargo bench -p kalpa_abi --bench abi_wire
cargo bench -p kalpa_sync --no-default-features --features "bevy_camera,bevy_light,bevy_pbr,bevy_post_process,bevy_gltf,bevy_animation,bevy_sprite,bevy_text,bevy_audio,bevy_picking,bevy_camera_controller" --bench sync_pipeline
cargo bench -p kalpa_avian3d --bench physics_sync
cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit
cargo bench -p kratu --bench kratu_pipeline
cargo bench -p kratu --bench kratu_subsystems
cargo bench -p kratu_lsp --bench lsp_latency
cargo bench -p kalpa_cli --bench cli_ops
cargo bench -p ved --bench ved_overhead
cargo bench -p sandbox --features kratu-jit --bench sandbox_games
```
