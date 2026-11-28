# Native Bevy vs. Transpiled Rust vs. Kalpa + Kratu JIT Benchmark Report (`fdc9f20`)

- **Commit:** `fdc9f20f65c3d30e97a55944d4e86e008d084528` (`fdc9f20`)
- **Branch:** `main`
- **Host & Toolchain:** Apple M4 Pro (14 cores, 48 GiB unified RAM), `rustc 1.98.1 (48a229cea 2026-09-01)`
- **Measurement Settings:** Release `[profile.bench]`, idle CPU, Criterion `--warm-up-time 1 --measurement-time 2 --sample-size 20` (25 samples in `native_vs_jit` query/reduce/message groups; 30 samples over 3s in `sandbox_games`).
- **Suites Executed:**
  1. `cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit` ([native_vs_jit.rs](../../../crates/kalpa_runtime/benches/native_vs_jit.rs))
  2. `cargo bench -p kalpa_runtime --bench mod_heap -- native_global_alloc_vs_mod_heap` ([mod_heap.rs](../../../crates/kalpa_runtime/benches/mod_heap.rs))
  3. `cargo bench -p kalpa_sync --bench sync_pipeline -- native_vs_kalpa_sync_materials` ([sync_pipeline.rs](../../../crates/kalpa_sync/benches/sync_pipeline.rs))
  4. `cargo bench -p sandbox --features kratu-jit --bench sandbox_games -- native_vs_transpiled_vs_jit_10_ticks` ([sandbox_games.rs](../../../examples/sandbox/benches/sandbox_games.rs))

---

## Executive Summary

Across headless ECS simulation loops, memory sandboxing, state transitions, and full multi-system game workloads, **Kalpa + Kratu Cranelift JIT** achieves near-native latency where work stays inside packed 64 B `ChunkView` columns and 16 B `CmdBuf` batches, while **graduated `kratu::transpile_rust` matches hand-written Native Bevy `0.20.1` within ±3% (`0.97×–1.01×`)**:

| Category | Highlight Benchmark | Native Bevy / Rust | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---|---:|---:|---:|
| Serial ECS Iteration | `serial_vec_integrate / 10k` | `31.73 µs` | `33.07 µs` | **`1.04×`** |
| Parallel ECS Iteration | `par_vec_integrate / 10k` | `25.10 µs` | `33.78 µs` | **`1.35×`** |
| Trig + Direct-Linked Leaf | `par_trig_orbit / 100k` | `359.45 µs` | `1.232 ms` | **`3.43×`** |
| Packed Column Reduction | `reduce_sum / 100k` | `121.67 µs` | `83.15 µs` | **`0.68×`** (`1.46×` faster) |
| State Scoped Teardown | `state_despawn_on_exit / 1k` | `70.42 µs` | `48.49 µs` | **`0.69×`** (`1.45×` faster) |
| Entity FSM Transitions | `fsm_transition / 1k` | `8.57 µs` | `10.66 µs` | **`1.24×`** |
| Per-Entity `insert` Cmd | `insert_component / 1k` | `46.06 µs` | `320.14 µs` | **`6.95×`** |
| Sandbox Arena Bulk Free | `ModHeap` O(1) drop (`2 MiB / 1,024`) | `17.34 µs` | `576.70 ns` | **`0.033×`** (`30.1×` faster) |
| 3-Way `orbit_cube` (10 ticks) | Native vs. Transpiled vs. JIT | `501.48 µs` (`504.93 µs` transp.) | `682.76 µs` | **`1.36×`** (`1.01×` transp.) |
| 3-Way `combat_arena` (10 ticks) | Native vs. Transpiled vs. JIT | `1.056 ms` (`1.023 ms` transp.) | `1.002 ms` | **`0.95×`** (`0.97×` transp.) |

---

## 1. ECS Queries & Iteration (`native_vs_jit_query_update`)

Both sides update identical components (`Transform`, velocity/motion, `SurfaceParams`) inside `FixedUpdate` using `ComputeTaskPool` (`@par` / `par_iter_mut`) or single-threaded iteration.

| Benchmark | Entities | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 10,000 | `25.10 µs` `[25.05, 25.16]` | `33.78 µs` `[33.60, 34.00]` | **`1.35×`** |
| `par_vec_integrate` (`tf.translation += tf.rotation * (vel * dt)`) | 100,000 | `91.37 µs` `[90.97, 91.74]` | `153.72 µs` `[152.65, 155.47]` | **`1.68×`** |
| `serial_vec_integrate` (single-threaded) | 10,000 | `31.73 µs` `[31.49, 31.95]` | `33.07 µs` `[32.96, 33.20]` | **`1.04×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`) | 10,000 | `85.39 µs` `[84.86, 85.89]` | `202.12 µs` `[200.49, 203.39]` | **`2.37×`** |
| `par_trig_orbit` (`sin`/`cos`/`quat_from_euler`/`mix`) | 100,000 | `359.45 µs` `[358.15, 360.67]` | `1.232 ms` `[1.222, 1.243]` | **`3.43×`** |
| `sparse_filter_10pct` (`active` on 10% of rows) | 10,000 | `14.68 µs` `[14.58, 14.78]` | `19.31 µs` `[19.07, 19.50]` | **`1.32×`** |

**Analysis:**
- Serial JIT matches Native Rust within **4%** (`1.04×`), proving Cranelift's inner scalar loop adds minimal dispatch overhead per chunk.
- Under `@par` (`100k`), scalar Cranelift quaternion/vector math without LLVM SLP/NEON auto-vectorization leaves a `1.68×` gap on vector math and `3.43×` on `trig_orbit` (due to per-entity `libm` calls and `call_indirect`/direct-link ABI hops for `quat_from_euler`).

---

## 2. Reductions & Filtered Counts (`native_vs_jit_reduce_and_count`)

| Benchmark | Entities | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|
| `reduce_sum` (`.fold` vs. `.reduce`) | 10,000 | `18.59 µs` `[18.50, 18.67]` | `22.14 µs` `[21.92, 22.49]` | **`1.19×`** |
| `reduce_sum` (`.fold` vs. `.reduce`) | 100,000 | `121.67 µs` `[120.83, 123.27]` | `83.15 µs` `[82.54, 83.89]` | **`0.68×`** (**`1.46×` faster**) |
| `count_filtered_25pct` (`filter.count()`) | 10,000 | `9.83 µs` `[9.79, 9.89]` | `18.63 µs` `[18.10, 19.29]` | **`1.90×`** |

**Analysis:**
- At 100k entities, Kalpa's tight `ChunkView` column-slice stride in `reduce_sum` outperforms Bevy's unparallelized `Query::iter().fold(...)` (`83.15 µs` vs. `121.67 µs`), because the JIT walks raw linear column pointers chunk-by-chunk with zero Bevy `Fetch` per-item checks.
- At 10k `count_filtered_25pct`, Native's single-boolean read wins (`9.83 µs` vs. `18.63 µs`) due to Slot 2 `for_each_chunk` query setup and per-chunk descriptor overhead on tiny predicates.

---

## 3. Structural Commands (`native_vs_jit_commands`)

Measures structural mutations over 1,000 entities per iteration (`Commands` vs. 16 B `CmdBuf` encode + `apply_deferred` replay):

| Benchmark (1,000 entities) | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|
| `spawn_batch_1000` | `28.53 µs` `[28.39, 28.71]` | `110.57 µs` `[110.24, 110.82]` | **`3.88×`** |
| `insert_component_1000` | `46.06 µs` `[45.75, 46.41]` | `320.14 µs` `[319.47, 320.72]` | **`6.95×`** |
| `despawn_1000` | `44.16 µs` `[43.53, 44.98]` | `108.70 µs` `[107.77, 109.62]` | **`2.46×`** |

**Analysis (primary structural bottleneck found):**
- **Per-entity `Insert` replay (`320.14 µs`, `6.95×`):** Encoding 1,000 separate `CmdOpcode::Insert` headers + dynamic `insert_by_id` resolution per entity incurs `~275 µs` overhead compared to Bevy's direct typed `Commands::entity(e).insert(...)`.
- **`SpawnBatch` (`110.57 µs`, `3.88×`):** Wire encoding takes only `~635 ns` (measured in `abi_wire`), so `>99%` of the `110.57 µs` sits in dynamic host replay constructing 1,000 `EntityWorldMut` allocations and copying POD fields column-by-column.

---

## 4. States & FSM Transitions (`native_vs_jit_states_and_fsm`)

| Benchmark (1,000 entities) | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|
| `state_despawn_on_exit_1000` (`Update` + `StateTransition`) | `70.42 µs` `[69.59, 71.61]` | `48.49 µs` `[47.52, 49.64]` | **`0.69×`** (**`1.45×` faster**) |
| `fsm_transition_1000` (3-state cycle/tick) | `8.57 µs` `[8.55, 8.59]` | `10.66 µs` `[10.49, 10.90]` | **`1.24×`** |

**Analysis:**
- Kalpa's `DynamicStates` + `KalpaDespawnOnExit` teardown (`48.49 µs`) beats Bevy's typed `DespawnOnExit` (`70.42 µs`) across 1,000 scoped entities by batching `world.despawn` in one direct pass without typed observer scheduling overhead.
- Desugared Kratu `fsm` transitions over 1,000 entities run in `10.66 µs` (`10.7 ns/entity`, `1.24×` native enum matching).

---

## 5. Messages & `EntityEvent` Observers (`native_vs_jit_messages_and_observers`)

| Benchmark | Scale | Native Bevy | Kalpa + Kratu JIT | Ratio (JIT / Native) |
|---|---:|---:|---:|---:|
| `message_send_read_1000` | 1,000 msgs/tick | `46.87 µs` `[45.27, 48.21]` | `115.95 µs` `[115.44, 116.70]` | **`2.47×`** |
| `entity_event_trigger_256` | 256 events/tick | `12.27 µs` `[12.22, 12.32]` | `37.98 µs` `[37.83, 38.24]` | **`3.10×`** |

**Analysis:**
- `jit_message_send_read_1000` (`115.95 µs`) encodes 1,000 `CmdBuf::SendMessage` records and reads them back via `QUERY_KIND_MESSAGE` (`Slot 2`), paying `CmdBuf` serialization vs. Bevy's direct `Vec::push`.
- `jit_entity_event_trigger_256` (`37.98 µs`) runs 256 triggered JIT observers (`~148 ns/event` vs. `48 ns/event` native), dominated by each observer opening a `.entity(target)` single-row Slot 2 query.

---

## 6. Allocator: `std::alloc` vs. `ModHeap` (`TalcLock` v5)

| Operation | Native `std::alloc` | Kalpa `ModHeap` | Ratio (`ModHeap` / Native) |
|---|---:|---:|---:|
| Single `alloc` + `dealloc` (`64 B`, align `8`) | `7.60 ns` `[7.55, 7.65]` | `12.32 ns` `[12.03, 12.55]` | **`1.62×`** |
| Single `alloc` + `dealloc` (`256 B`, align `16`) | `7.78 ns` `[7.68, 7.91]` | `12.46 ns` `[12.42, 12.53]` | **`1.60×`** |
| Single `alloc` + `dealloc` (`4,096 B`, align `16`) | `13.95 ns` `[13.82, 14.09]` | `12.23 ns` `[11.87, 12.48]` | **`0.88×`** (`1.14×` faster) |
| Ring churn (`256 × 256 B`) | `2.78 µs` `[2.76, 2.80]` | `3.07 µs` `[3.05, 3.10]` | **`1.11×`** |
| Drop `2 MiB` across `1,024` leaked `2 KiB` allocs | `17.34 µs` `[16.67, 18.06]` | `576.70 ns` `[549.66, 597.75]` | **`0.033×`** (**`30.1×` faster!**) |

**Analysis:**
- `ModHeap` stays within **`~4.7 ns`** of macOS `libmalloc` on small alloc/free, beats `std::alloc` at `4 KiB` (`12.23 ns` vs. `13.95 ns`), adds only `11%` on 256-slot ring churn, and delivers **`30.1×` faster module teardown** (`576.7 ns` O(1) backing slab release vs. `17.34 µs` per-object `free` walks) while enforcing per-module memory quotas.

---

## 7. Material Sync: Direct `Assets<StandardMaterial>` vs. `KalpaSyncPlugin`

| Workload | Entities | Native `Assets<StandardMaterial>` | `KalpaSyncPlugin` (`SurfaceParams` + COW) | Ratio (`KalpaSync` / Native) |
|---|---:|---:|---:|---:|
| Animated 100% / frame (`roughness` + `base_color`) | 1,000 | `24.14 µs` `[24.05, 24.24]` | `48.10 µs` `[46.59, 49.50]` | **`1.99×`** |
| Animated 100% / frame (`roughness` + `base_color`) | 10,000 | `80.87 µs` `[79.46, 83.07]` | `215.62 µs` `[213.67, 217.92]` | **`2.67×`** |
| Static 0% changed no-op / frame | 1,000 | `9.37 µs` `[9.13, 9.60]` | `18.66 µs` `[17.88, 19.28]` | **`1.99×`** |
| Static 0% changed no-op / frame | 10,000 | `9.66 µs` `[9.45, 9.85]` | `26.56 µs` `[26.39, 26.75]` | **`2.75×`** |

**Analysis:**
- The extra **`1.0–1.7×` (`~17 µs` @ 1k, `~135 µs` @ 10k)** buys strict thread/safety isolation (`&mut Assets<T>` never touched inside parallel `Update`/`FixedUpdate`), automatic static GPU handle deduplication across `SurfaceMaterialCache`, zero-VRAM-leak copy-on-write forking on first animation, and live `.wesl` shader hot-reloading. Even at 10,000 concurrently animated materials, total `PostUpdate` sync takes just `0.216 ms` (`1.3%` of a 60 Hz frame budget).

---

## 8. End-to-End 3-Way Game Loops (10 Full `App::update()` Ticks)

Compares hand-written idiomatic Native Bevy `0.20.1` plugins, standalone `kratu::transpile_rust` output, and live Cranelift JIT modules executing 10 deterministic `app.update()` frames:

| Scenario (10 ticks) | Native Bevy | Transpiled Rust | Kalpa + Kratu JIT | Transpiled / Native | JIT / Native | JIT / Transpiled |
|---|---:|---:|---:|---:|---:|---:|
| `orbit_cube` (3D orbit, child light, 12 pillars, color pulse) | `501.48 µs` | `504.93 µs` | `682.76 µs` | **`1.01×`** | **`1.36×`** | **`1.35×`** |
| `combat_arena` (States, SubStates, `fsm`, `@sparse`, `EntityEvent`, `Message`, `Relation`) | `1.056 ms` | `1.023 ms` | `1.002 ms` | **`0.97×`** | **`0.95×`** | **`0.98×`** |

**Key Finding:**
- **Graduated Rust fidelity is verified:** `kratu::transpile_rust` reaches `1.01×` on `orbit_cube` and `0.97×` on `combat_arena` relative to hand-written Bevy code.
- **Cold/live JIT overhead per full frame is negligible (`~18 µs/tick` on `orbit_cube`, parity `0.95×` on `combat_arena`)**, making live `.kratu` hot-reload scripting practical inside production 60/120 Hz loops.

---

## Prioritized Optimization Recommendations (From Measured Bottlenecks)

1. **`f32x4` SIMD + inline minimax `sin`/`cos` in `crates/kratu` JIT (Slice 4 target):**
   - **Evidence:** `par_trig_orbit / 100k` sits at `3.43×` native (`1.232 ms` vs. `359.45 µs`) and `par_vec_integrate / 100k` at `1.68×`.
   - **Action:** Lower `Vec3`/`Vec4`/`Quat` arithmetic to Cranelift `f32x4` SIMD ops and replace `libm`/`quat_from_euler` FFI hops in `@par` loops with inline degree-7 minimax `sin`/`cos` SIMD instructions to pull both below `1.15×` native.
2. **Coalesced structural `CmdBuf` replay (`crates/kalpa_runtime/src/ffi/cmd_replay.rs`):**
   - **Evidence:** `jit_insert_component_1000` is `6.95×` slower than native (`320.14 µs` vs. `46.06 µs`) and `jit_spawn_batch_1000` is `3.88×` (`110.57 µs` vs. `28.53 µs`).
   - **Action:** Pre-sort or group contiguous `Insert`/`Remove` records by `HandleId` and cache resolved `ComponentId` + component metadata in a flat per-mod LUT outside the inner `1..1000` replay loop; batch `SpawnBatch` archetypes using Bevy `Table`/bundle builders rather than per-entity `EntityWorldMut::insert_by_id` loops.
3. **Direct single-entity pointer fast path for triggered JIT observers (`crates/kalpa_runtime` Slot 2):**
   - **Evidence:** `jit_entity_event_trigger_256` (`37.98 µs`) is `3.10×` native (`12.27 µs`) because every observer firing opens a full single-entity `ChunkView` query cursor.
   - **Action:** Fast-path `.entity(target)` queries on known single-component observers via cached `TableRow` lookup or skip `WorkerSysCtx` setup when `ChunkView` iterates exactly 1 entity.
4. **Skip `Assets<AbstractMaterial>` table check in `sync_surface_materials` when `Changed<SurfaceParams>` query is empty (`crates/kalpa_sync`):**
   - **Evidence:** `kalpa_sync_static_noop_0pct / 10k` is `26.56 µs` vs. `9.66 µs` native.
   - **Action:** Early-return immediately in each sync system if `query.is_empty()` before locking or inspecting any secondary resource, bringing 0%-changed overhead closer to native `~10 µs`.
