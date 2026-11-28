# Commit Benchmark & Coverage Report: `9ee5836`

- **Commit:** `9ee5836acd183bbf7eeb67f40b6e9f781b737134`
- **Title:** `test(kalpa_sync): expand hot/cold sync, COW cache, shader key tests and sync benchmarks`
- **Branch:** `main`
- **Committed At:** `2026-11-28T22:49:50+05:30`
- **Changed Files (4 files, +1,209 insertions):**
  - `crates/kalpa_sync/Cargo.toml` (+7, added `criterion` dev-dep + `sync_pipeline` bench)
  - `crates/kalpa_sync/src/material.rs` (+185, 6 unit tests)
  - `crates/kalpa_sync/tests/sync_coverage.rs` (+744, 7 integration tests)
  - `crates/kalpa_sync/benches/sync_pipeline.rs` (+273)

## Test & Coverage Metrics (`cargo llvm-cov -p kalpa_sync --no-clean --summary-only`)

- **Tests:** `5` unit -> **`18`** (`11` unit + `7` integration) + `1` doctest (`1` ignored).
- **Isolation Check:** `! (cargo tree -p kalpa_sync -e normal | grep -qiE 'egui|feathers|bevy_ui|bevy_scene|kalpa_runtime|cranelift')` -> PASS.

| File | Regions (Before -> After) | Functions (Before -> After) | Lines (Before -> After) |
|---|---|---|---|
| `lib.rs` | 98.51% -> **99.57%** (469) | 100.00% -> **100.00%** (24/24) | 98.53% -> **99.71%** (340, 1 missed) |
| `material.rs` | 44.97% -> **93.09%** (405) | 55.00% -> **88.89%** (27) | 42.61% -> **89.68%** (252, 26 missed) |
| `sync.rs` | 81.73% -> **95.83%** (312) | 61.90% -> **100.00%** (21/21) | 82.97% -> **96.07%** (229, 9 missed) |
| **Crate TOTAL** | 84.30% -> **96.37%** (1,186) | 73.85% -> **95.83%** (72) | 83.92% -> **95.62%** (821) |

### Key New Coverage
- `material.rs` jumped **+47.07 percentage points** in line coverage: tests `KalpaShaderKey::from(&KalpaShaderExt)`, `resolve_shader_handle` (`AssetId::Uuid` vs `AssetId::Index` + dead-entry eviction), weak shader cache pruning (`>= 64` entries), `is_prepass_pipeline` fragment & `Bool(_, false)` branches, `cull_mode_from_u8`, and `SurfaceMaterialCache` partial `prune_stale` + stale overwrite.
- `tests/sync_coverage.rs`: tests all `alpha_mode`/`cull_mode` variants, `SurfaceMaterialKey` field sensitivity & `-0.0` normalization, missing `Assets` resources, `ShaderUniforms`-only COW fork, externally removed owned material recovery, `Changed<SurfaceAssets>` cold reload vs hot-only update, and `sync_meshes`/`sync_lights`/`sync_cameras` edge cases.

## Benchmark Results (`sync_pipeline`, `--warm-up-time 0.5 --measurement-time 1.5 --sample-size 20`)

| Benchmark | Median | Per-Entity Cost |
|---|---:|---:|
| `surface_material_key_from_components/surface_only` | **19.12 ns** | — |
| `surface_material_key_from_components/with_uniforms_and_assets` | **30.77 ns** | — |
| `sync_surface_materials/cold_static_dedup/1000` | **177.33 µs** | ~177 ns |
| `sync_surface_materials/cold_static_dedup/10000` | **1.306 ms** | ~131 ns |
| `sync_surface_materials/cow_fork_10_percent/1000` | **40.80 µs** | ~408 ns/fork |
| `sync_surface_materials/cow_fork_10_percent/10000` | **208.73 µs** | ~209 ns/fork |
| `sync_surface_materials/animated_owned_in_place_100_percent/1000` | **43.42 µs** | ~43 ns |
| `sync_surface_materials/animated_owned_in_place_100_percent/10000` | **227.75 µs** | ~22.8 ns |
| `sync_surface_materials/noop_0_percent_changed/1000` | **18.67 µs** | — |
| `sync_surface_materials/noop_0_percent_changed/10000` | **26.15 µs** | — |
| `scene_sync_1000/sync_meshes_1000` | **2.171 ms** | ~2.17 µs |
| `scene_sync_1000/sync_lights_1000` | **29.76 µs** | ~30 ns |
| `scene_sync_1000/sync_cameras_1000` | **29.03 µs** | ~29 ns |

## Reports & Suggestions
1. **Deduplicate procedural `Mesh` creation in `sync_meshes`:** `sync_meshes` takes **2.171 ms** for 1,000 entities (~73x slower than `sync_lights` at `29.76 µs` and ~12x slower than `sync_surface_materials` cold static dedup at `177.33 µs`) because it regenerates and inserts a fresh `Mesh` asset per entity. Adding a weak `AssetId<Mesh>` cache keyed on normalized `(kind, dims)` (mirroring `SurfaceMaterialCache`) will enable mesh GPU instancing and cut `sync_meshes_1000` by >10x.
2. **Opportunistic `SurfaceMaterialCache::prune_stale` sweep:** Mirror `lock_shader_cache`'s `>= 64` entry sweep inside `SurfaceMaterialCache::get_or_insert` so long-running live-coding sessions automatically reclaim stale keys without manual `prune_stale()` calls.
3. **Zero-change overhead:** `noop_0_percent_changed/10000` completes in **26.15 µs**, confirming Bevy `Changed<T>` filtering scales cleanly for large scenes.
