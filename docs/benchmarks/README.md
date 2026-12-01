# Commit Benchmark & Coverage Report: `9161c53`

- **Commit:** `9161c537314582425adde2416b03a070f38f3edc`
- **Title:** feat: bevy_ui/feathers parity, 28-script example/stress catalog, and fair benchmark overhaul
- **Branch:** `main`
- **Committed At:** 2026-11-30T22:42:04+05:30
- **Crates Evaluated:** kalpa_abi kalpa_sync kalpa_avian3d kalpa_runtime kratu kratu_lsp sandbox

## Changed Files

```text
 .kalpa/schema_manifest.json                        | 15790 +++++++++++++++++++
 ARCHITECTURE.md                                    |    25 +
 CONTRACTS.md                                       |    23 +-
 Cargo.lock                                         |    20 +-
 Cargo.toml                                         |    11 +-
 KRATU_SPEC.md                                      |     8 +-
 README.md                                          |    13 +-
 crates/kalpa/Cargo.toml                            |    22 +
 crates/kalpa/src/lib.rs                            |    51 +
 crates/kalpa_abi/include/kalpa_abi.h               |    18 +-
 crates/kalpa_abi/src/cmd.rs                        |    19 +-
 crates/kalpa_abi/src/lib.rs                        |    22 +-
 crates/kalpa_abi/tests/wire_coverage.rs            |    14 +-
 crates/kalpa_avian3d/src/lib.rs                    |    62 +-
 crates/kalpa_avian3d/src/plugin.rs                 |    44 +-
 crates/kalpa_avian3d/src/sync.rs                   |    10 +-
 crates/kalpa_avian3d/src/tests.rs                  |   110 +-
 crates/kalpa_runtime/Cargo.toml                    |     2 +
 crates/kalpa_runtime/benches/native_vs_jit.rs      |  2206 ++-
 crates/kalpa_runtime/benches/runtime_kpis.rs       |   728 +-
 crates/kalpa_runtime/benches/runtime_subsystems.rs |     2 +-
 crates/kalpa_runtime/src/assets.rs                 |     4 +-
 crates/kalpa_runtime/src/ffi/chunk_push.rs         |    20 +
 crates/kalpa_runtime/src/ffi/cmd_replay.rs         |   194 +-
 crates/kalpa_runtime/src/ffi/jit_loader.rs         |    78 +-
 crates/kalpa_runtime/src/ffi/lifecycle_ffi.rs      |    43 +-
 crates/kalpa_runtime/src/ffi/mod.rs                |    11 +
 crates/kalpa_runtime/src/ffi/registry.rs           |   130 +-
 crates/kalpa_runtime/src/ffi/tests.rs              |   250 +
 crates/kalpa_runtime/src/lib.rs                    |     2 +-
 crates/kalpa_runtime/src/lifecycle.rs              |    26 +
 crates/kalpa_runtime/src/types.rs                  |     2 +
 crates/kalpa_runtime/tests/kratu_e2e.rs            |    97 +-
 crates/kalpa_runtime/tests/signed_trust.rs         |     4 +-
 crates/kalpa_runtime/tests/v02_e2e_runtime.rs      |   137 +-
 crates/kalpa_sync/Cargo.toml                       |    22 +
 crates/kalpa_sync/benches/sync_pipeline.rs         |  1138 +-
 crates/kalpa_sync/src/feathers/containers.rs       |  1093 ++
 crates/kalpa_sync/src/feathers/controls.rs         |  1698 ++
 crates/kalpa_sync/src/feathers/display.rs          |   458 +
 crates/kalpa_sync/src/feathers/events.rs           |   782 +
 crates/kalpa_sync/src/feathers/mod.rs              |   326 +
 crates/kalpa_sync/src/feathers/slots.rs            |   146 +
 crates/kalpa_sync/src/feathers/theme.rs            |   317 +
 crates/kalpa_sync/src/lib.rs                       |    71 +-
 crates/kalpa_sync/src/schema.rs                    |   164 +-
 crates/kalpa_sync/src/schema_ui.rs                 |  1400 ++
 crates/kalpa_sync/src/ui/interaction.rs            |   248 +
 crates/kalpa_sync/src/ui/layout.rs                 |  1068 ++
 crates/kalpa_sync/src/ui/material.rs               |   265 +
 crates/kalpa_sync/src/ui/mod.rs                    |   233 +
 crates/kalpa_sync/src/ui/pool.rs                   |   646 +
 crates/kalpa_sync/src/ui/visuals.rs                |   781 +
 crates/kalpa_sync/tests/sync_coverage.rs           |    10 +-
 crates/kratu/README.md                             |    12 +-
 crates/kratu/benches/kratu_pipeline.rs             |     5 +-
 crates/kratu/benches/kratu_subsystems.rs           |    51 +-
 crates/kratu/src/bin/kratu-fmt.rs                  |     4 +-
 crates/kratu/src/bin/kratu-lint.rs                 |    53 +-
 crates/kratu/src/bin/kratu-transpile.rs            |    57 +-
 crates/kratu/src/diagnostic.rs                     |     4 +-
 crates/kratu/src/fmt/mod.rs                        |     2 +-
 crates/kratu/src/jit/cmd.rs                        |    58 +-
 crates/kratu/src/jit/data.rs                       |     9 +-
 crates/kratu/src/jit/emit.rs                       |    31 +-
 crates/kratu/src/mir/lower.rs                      |   155 +-
 crates/kratu/src/mir/passes.rs                     |    11 +-
 crates/kratu/src/mir/schema.rs                     |   120 +-
 crates/kratu/src/mir/types.rs                      |    19 +-
 crates/kratu/src/sema/check.rs                     |   190 +-
 crates/kratu/src/sema/expr.rs                      |    20 +
 crates/kratu/src/sema/mod.rs                       |   101 +-
 crates/kratu/src/syntax/parser.rs                  |     7 +-
 crates/kratu/src/transpile/mod.rs                  |   551 +-
 crates/kratu/src/wasm/data.rs                      |     9 +-
 crates/kratu/src/wasm/emit.rs                      |    77 +-
 crates/kratu/tests/challenger_regressions.rs       |     2 +-
 crates/kratu/tests/cli_fmt.rs                      |     7 +-
 crates/kratu/tests/cli_lint.rs                     |    14 +-
 crates/kratu/tests/cli_transpile.rs                |    46 +-
 crates/kratu/tests/common/mod.rs                   |     3 +
 crates/kratu/tests/compiler_coverage.rs            |   111 +-
 crates/kratu/tests/jit_codegen.rs                  |   144 +
 crates/kratu/tests/profiling_flagship.rs           |    45 +-
 crates/kratu/tests/transpile_blueprints.rs         |    18 +-
 crates/kratu/tests/v02_e2e_suite.rs                |    21 +-
 crates/kratu/tests/wasm_codegen.rs                 |    73 +-
 crates/kratu/tests/wasm_coverage.rs                |    30 +-
 crates/kratu_lsp/benches/lsp_latency.rs            |    75 +-
 crates/kratu_lsp/src/layout_sidecar.rs             |     2 +-
 crates/kratu_lsp/src/lib.rs                        |    62 +-
 crates/kratu_lsp/src/schema.rs                     |     1 +
 crates/kratu_lsp/src/tests.rs                      |   167 +-
 crates/kratu_lsp/tests/hotpath_profile.rs          |    67 +-
 docs/LEARNING_PATH.md                              |     6 +-
 docs/TRANSPILER_AND_JIT.md                         |    29 +-
 docs/benchmarks/README.md                          |   577 +-
 editors/tree-sitter-kratu/grammar.js               |    12 +
 editors/tree-sitter-kratu/queries/highlights.scm   |     3 +
 examples/sandbox/Cargo.toml                        |     3 +-
 examples/sandbox/EXAMPLES_GUIDE.md                 |    96 +
 examples/sandbox/GAMES_GUIDE.md                    |   119 -
 .../sandbox/assets/scripts/arena_physics.kratu     |   201 -
 .../scripts/combined/arcade_2d_shader_audio.kratu  |   236 +
 .../scripts/combined/multi_module_world_core.kratu |    81 +
 .../scripts/combined/multi_module_world_fx.kratu   |    88 +
 .../scripts/combined/multi_module_world_ui.kratu   |    94 +
 .../scripts/combined/physics_ui_sandbox.kratu      |   272 +
 .../assets/scripts/combined/tactical_fsm_hud.kratu |   281 +
 examples/sandbox/assets/scripts/cube.kratu         |   162 -
 .../assets/scripts/features/01_ecs_queries.kratu   |   187 +
 .../scripts/features/02_prefabs_hierarchy.kratu    |   132 +
 .../assets/scripts/features/03_states_fsm.kratu    |   133 +
 .../scripts/features/04_events_messages.kratu      |   134 +
 .../assets/scripts/features/05_parallel_simd.kratu |    94 +
 .../assets/scripts/features/06_3d_pbr_camera.kratu |   166 +
 .../scripts/features/07_custom_shaders.kratu       |   136 +
 .../scripts/features/08_2d_sprites_text.kratu      |   122 +
 .../scripts/features/09_audio_input_picking.kratu  |   157 +
 .../scripts/features/10_physics_avian3d.kratu      |   172 +
 .../assets/scripts/features/11_ui_layout.kratu     |   205 +
 .../scripts/features/12_feathers_widgets.kratu     |   200 +
 .../scripts/features/13_modules_consumer.kratu     |    36 +
 .../scripts/features/13_modules_export.kratu       |    46 +
 .../scripts/features/14_gltf_animation.kratu       |    68 +
 .../assets/scripts/games/astro_vector.kratu        |   291 -
 .../sandbox/assets/scripts/games/coliseum.kratu    |   294 -
 .../sandbox/assets/scripts/games/coliseum_fx.kratu |   244 -
 .../sandbox/assets/scripts/games/cyber_snake.kratu |   268 -
 .../assets/scripts/games/dungeon_tactics.kratu     |   286 -
 .../assets/scripts/games/marble_labyrinth.kratu    |   260 -
 .../assets/scripts/games/neon_breaker.kratu        |   286 -
 .../sandbox/assets/scripts/games/orbital_td.kratu  |   289 -
 .../sandbox/assets/scripts/games/sky_hopper.kratu  |   291 -
 .../assets/scripts/stress/stress_cmd_churn.kratu   |   147 +
 .../scripts/stress/stress_compiler_mega.kratu      |   206 +
 .../stress/stress_hotreload_lifecycle.kratu        |   139 +
 .../scripts/stress/stress_material_sync_cow.kratu  |   149 +
 .../scripts/stress/stress_observer_cascade.kratu   |   187 +
 .../assets/scripts/stress/stress_par_swarm.kratu   |   124 +
 .../scripts/stress/stress_physics_queries.kratu    |   163 +
 examples/sandbox/assets/shaders/ui_badge.wesl      |    24 +
 examples/sandbox/benches/sandbox_games.rs          |   781 +-
 examples/sandbox/build.rs                          |   464 +-
 examples/sandbox/src/bin/arcade.rs                 |  1122 +-
 examples/sandbox/src/main.rs                       |   369 +-
 examples/sandbox/tests/assets_and_codegen.rs       |   142 +-
 examples/sandbox/tests/examples_e2e.rs             |   701 +
 examples/sandbox/tests/games_e2e.rs                |  1706 --
 examples/sandbox/tests/hotpath_profile.rs          |   107 +-
 examples/sandbox/tests/parity.rs                   |   270 +-
 examples/sandbox/tests/transpile_rustc.rs          |   291 +-
 examples/sandbox/tests/ui_parity.rs                |   444 +
 examples/sandbox/web/index.html                    |     6 +-
 scripts/bench-report.sh                            |    16 +-
 155 files changed, 39949 insertions(+), 7864 deletions(-)
```

## Crate Results

### `kalpa_abi`

- **Test Command:** `cargo test -p kalpa_abi` (PASS)
```text
running 6 tests
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 4 tests
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 10 tests
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 6 tests
test result: ok. 5 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

- **Benchmark (`cargo bench -p kalpa_abi --bench abi_wire` — PASS):**
```text
    Finished `bench` profile [optimized] target(s) in 0.07s
     Running benches/abi_wire.rs (target/release/deps/abi_wire-8478beb7cf438500)
benchmark                           min(ns)    med(ns)   mean(ns)    p95(ns)        ops/sec      MiB/sec
--------------------------------------------------------------------------------------------------------
```

### `kalpa_sync`

- **Test Command:** `cargo test -p kalpa_sync --all-features` (PASS)
```text
running 22 tests
test result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s
running 22 tests
test result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

- **Benchmark (`cargo bench -p kalpa_sync --all-features --bench sync_pipeline -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [30.118 ns 30.357 ns 30.572 ns]
                        change: [+4.6715% +5.2523% +5.9390%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [40.080 ns 41.335 ns 42.894 ns]
                        change: [+1.7334% +4.9804% +10.030%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [489.07 µs 525.15 µs 573.08 µs]
                        change: [+20.519% +25.671% +31.125%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [132.79 µs 135.32 µs 138.75 µs]
                        change: [+43.747% +47.552% +51.009%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [132.61 µs 134.80 µs 136.99 µs]
                        change: [+30.189% +32.679% +35.083%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [102.42 µs 103.46 µs 104.45 µs]
                        change: [+39.136% +42.275% +44.995%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.1201 ms 1.1455 ms 1.1866 ms]
                        change: [+10.185% +14.084% +19.039%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [242.77 µs 247.18 µs 251.46 µs]
                        change: [−1.4349% +1.3244% +3.8129%] (p = 0.35 > 0.05)
                        time:   [311.60 µs 316.28 µs 320.35 µs]
                        change: [−2.4265% −1.2553% −0.0927%] (p = 0.05 < 0.05)
                        time:   [74.428 µs 77.391 µs 79.911 µs]
                        change: [−0.7977% +1.9978% +5.4673%] (p = 0.21 > 0.05)
                        time:   [446.63 µs 463.57 µs 478.00 µs]
                        change: [−0.6724% +1.6047% +3.8299%] (p = 0.13 > 0.05)
                        time:   [74.655 µs 75.474 µs 76.817 µs]
                        change: [−11.703% −9.3471% −7.1489%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [80.101 µs 82.106 µs 83.661 µs]
                        change: [−2.2052% −0.5197% +1.4156%] (p = 0.59 > 0.05)
                        time:   [24.968 µs 25.385 µs 25.891 µs]
                        change: [−4.4822% −1.7957% +0.8663%] (p = 0.21 > 0.05)
                        time:   [104.64 µs 105.63 µs 106.88 µs]
                        change: [−4.0683% −1.6551% +0.4482%] (p = 0.19 > 0.05)
                        time:   [9.6502 µs 9.8740 µs 10.113 µs]
                        change: [+7.2384% +10.014% +13.167%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [70.374 µs 71.768 µs 72.985 µs]
                        change: [−5.2113% −2.8071% −0.6511%] (p = 0.02 < 0.05)
                        time:   [86.462 µs 87.878 µs 90.684 µs]
                        change: [+1.8900% +3.3988% +5.7551%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [301.55 µs 304.26 µs 307.66 µs]
                        change: [−9.6168% −8.3379% −6.9724%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [8.9834 µs 9.0283 µs 9.0852 µs]
                        change: [−9.5782% −7.7911% −6.0177%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [70.340 µs 72.952 µs 74.937 µs]
                        change: [−7.6400% −5.0961% −2.1808%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.6866 ms 1.7214 ms 1.7643 ms]
                        change: [+0.0585% +2.0766% +4.0154%] (p = 0.07 > 0.05)
                        time:   [143.44 µs 143.77 µs 144.26 µs]
                        change: [−7.9036% −6.7649% −5.6249%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [80.424 µs 81.956 µs 84.282 µs]
                        change: [+1.1199% +3.2723% +5.6022%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [120.52 µs 124.48 µs 130.63 µs]
                        change: [−3.4328% +0.3664% +4.9713%] (p = 0.86 > 0.05)
                        time:   [1.2750 ms 1.3086 ms 1.3469 ms]
                        change: [−4.3441% −2.4979% −0.5597%] (p = 0.02 < 0.05)
                        time:   [87.303 µs 90.371 µs 93.220 µs]
                        change: [−2.3392% +0.0693% +2.7705%] (p = 0.96 > 0.05)
                        time:   [76.539 µs 79.210 µs 82.925 µs]
                        change: [−5.5646% +0.2260% +7.1016%] (p = 0.95 > 0.05)
```

### `kalpa_avian3d`

- **Test Command:** `cargo test -p kalpa_avian3d` (PASS)
```text
running 14 tests
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

- **Benchmark (`cargo bench -p kalpa_avian3d --bench physics_sync -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [2.7943 ms 2.9074 ms 3.0011 ms]
                        change: [−3.2216% −1.0655% +1.1437%] (p = 0.35 > 0.05)
                        time:   [214.31 µs 216.49 µs 219.19 µs]
                        change: [−3.9406% −2.5855% −1.2132%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [573.56 µs 587.98 µs 603.34 µs]
                        change: [+1.0400% +3.1652% +5.6051%] (p = 0.01 < 0.05)
                        Performance has regressed.
                        time:   [558.74 µs 573.25 µs 588.35 µs]
                        change: [+0.3683% +2.5582% +4.9903%] (p = 0.05 < 0.05)
                        time:   [331.09 µs 339.40 µs 347.03 µs]
                        change: [+3.6156% +7.5433% +11.584%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [92.177 ns 92.990 ns 94.078 ns]
                        change: [+1.7197% +2.4706% +3.2117%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [92.066 ns 92.262 ns 92.538 ns]
                        change: [+1.3262% +1.8712% +2.4223%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [495.68 ns 497.79 ns 500.27 ns]
                        change: [+2.6505% +3.3185% +4.0896%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [483.62 ns 487.99 ns 491.75 ns]
                        change: [−0.3043% +0.2014% +0.7784%] (p = 0.42 > 0.05)
                        time:   [90.765 ns 91.214 ns 91.829 ns]
                        change: [+1.5388% +2.1215% +2.8973%] (p = 0.00 < 0.05)
                        Performance has regressed.
```

### `kalpa_runtime`

- **Test Command:** `cargo test -p kalpa_runtime --features kratu-jit,signed-mods` (PASS)
```text
running 57 tests
test result: ok. 57 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.68s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 16 tests
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.86s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.00s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
running 4 tests
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
running 6 tests
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.14s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.97s
running 79 tests
test result: ok. 79 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 3.52s
running 16 tests
test result: ok. 2 passed; 0 failed; 14 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

- **Benchmark (`cargo bench -p kalpa_runtime --bench mod_heap -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [11.347 ns 11.519 ns 11.681 ns]
                        change: [−2.9727% −1.4390% −0.2227%] (p = 0.01 < 0.05)
                        time:   [11.680 ns 11.715 ns 11.757 ns]
                        change: [+0.3525% +0.7733% +1.2597%] (p = 0.00 < 0.05)
                        time:   [11.017 ns 11.244 ns 11.400 ns]
                        change: [−5.6709% −3.7538% −2.1184%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [3.0882 µs 3.1051 µs 3.1192 µs]
                        change: [−0.7426% −0.3288% +0.1045%] (p = 0.13 > 0.05)
                        time:   [13.487 ns 13.603 ns 13.734 ns]
                        change: [+2.4634% +3.6095% +4.7098%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [439.08 ns 483.42 ns 516.07 ns]
                        change: [−4.4380% +8.3079% +22.864%] (p = 0.26 > 0.05)
                        time:   [4.8504 µs 4.8589 µs 4.8682 µs]
                        change: [−0.7174% −0.2737% +0.0699%] (p = 0.35 > 0.05)
                        time:   [4.4382 ns 4.4630 ns 4.4922 ns]
                        change: [+1.1637% +1.7291% +2.3735%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [7.4609 ns 7.5069 ns 7.5547 ns]
                        change: [−1.4254% −0.7442% −0.0574%] (p = 0.03 < 0.05)
                        time:   [11.537 ns 11.593 ns 11.674 ns]
                        change: [+0.1679% +1.0848% +2.0885%] (p = 0.01 < 0.05)
                        time:   [8.0031 ns 8.0846 ns 8.1691 ns]
                        change: [−0.8570% +0.2468% +1.3886%] (p = 0.65 > 0.05)
                        time:   [11.324 ns 11.449 ns 11.555 ns]
                        change: [−1.3822% −0.5665% +0.1263%] (p = 0.09 > 0.05)
                        time:   [13.690 ns 13.738 ns 13.792 ns]
                        change: [−0.8488% −0.4870% −0.1279%] (p = 0.03 < 0.05)
                        time:   [10.900 ns 11.129 ns 11.367 ns]
                        change: [−4.7702% −2.9143% −1.4791%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.6933 µs 2.7110 µs 2.7340 µs]
                        change: [−1.2836% −0.6970% −0.0971%] (p = 0.02 < 0.05)
                        time:   [3.0841 µs 3.0975 µs 3.1152 µs]
                        change: [−0.0075% +0.4415% +0.9325%] (p = 0.05 < 0.05)
                        time:   [18.439 µs 19.075 µs 19.669 µs]
                        change: [−14.384% −8.2252% −2.8467%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [415.49 ns 456.30 ns 482.12 ns]
                        change: [−10.338% +2.1869% +16.406%] (p = 0.73 > 0.05)
```

- **Benchmark (`cargo bench -p kalpa_runtime --features kratu-jit --bench runtime_kpis -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [26.236 µs 26.591 µs 27.070 µs]
                        change: [+0.6318% +2.0004% +3.3068%] (p = 0.00 < 0.05)
                        time:   [26.501 µs 26.686 µs 26.820 µs]
                        change: [+0.4193% +1.0876% +1.7755%] (p = 0.00 < 0.05)
                        time:   [24.517 µs 24.660 µs 24.777 µs]
                        change: [−0.7999% −0.0798% +0.6353%] (p = 0.84 > 0.05)
                        time:   [77.560 µs 77.956 µs 78.208 µs]
                        change: [−3.9421% −3.4850% −3.0117%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [59.966 µs 60.465 µs 60.916 µs]
                        change: [−3.0724% −2.5431% −1.9398%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [60.124 µs 60.603 µs 61.068 µs]
                        change: [−1.8933% −1.2673% −0.5829%] (p = 0.00 < 0.05)
                        time:   [57.606 µs 57.701 µs 57.829 µs]
                        change: [−1.5895% −1.2728% −0.9315%] (p = 0.00 < 0.05)
                        time:   [87.172 µs 87.645 µs 88.060 µs]
                        change: [−4.0274% −3.4833% −2.8727%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [88.965 µs 89.725 µs 90.544 µs]
                        change: [−3.4408% −2.9111% −2.2752%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [77.458 µs 77.802 µs 78.100 µs]
                        change: [−2.4650% −1.9225% −1.4033%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [352.70 µs 353.24 µs 353.76 µs]
                        change: [−6.9439% −6.3635% −5.8659%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [249.48 µs 250.18 µs 250.93 µs]
                        change: [−5.9874% −5.6437% −5.2939%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [243.14 µs 243.76 µs 244.43 µs]
                        change: [−4.5087% −3.1774% −2.2185%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [228.83 µs 229.22 µs 229.56 µs]
                        change: [−2.9806% −2.5655% −2.0582%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [399.43 ns 401.41 ns 403.29 ns]
                        change: [−6.0775% −3.2043% −1.2078%] (p = 0.01 < 0.05)
                        Performance has improved.
                        time:   [7.0652 µs 7.0806 µs 7.1005 µs]
                        change: [+0.6741% +1.2625% +1.8071%] (p = 0.00 < 0.05)
                        time:   [26.583 µs 26.662 µs 26.736 µs]
                        change: [−12.026% −10.396% −9.1223%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [50.963 µs 51.356 µs 51.733 µs]
                        change: [−13.559% −6.0219% −1.0056%] (p = 0.10 > 0.05)
                        time:   [45.087 µs 45.886 µs 46.638 µs]
                        change: [−1.3308% +0.2609% +2.0924%] (p = 0.77 > 0.05)
                        time:   [58.295 µs 58.421 µs 58.571 µs]
                        change: [−2.9133% −2.4553% −1.9885%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.3757 ms 1.3940 ms 1.4120 ms]
                        change: [−6.2538% −4.7456% −3.2959%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.2875 ms 1.3006 ms 1.3196 ms]
                        change: [−4.5419% −3.2199% −1.8403%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [3.0328 ms 3.0783 ms 3.1285 ms]
                        change: [−7.0707% −5.5773% −3.8766%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [3.0419 ms 3.1193 ms 3.1733 ms]
                        change: [−3.1155% −1.1399% +1.0933%] (p = 0.27 > 0.05)
```

- **Benchmark (`cargo bench -p kalpa_runtime --features kratu-jit --bench native_vs_jit -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [25.628 µs 25.888 µs 26.227 µs]
                        change: [−12.332% −8.6972% −5.0602%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [25.513 µs 25.732 µs 25.965 µs]
                        change: [−8.2035% −6.0842% −4.0681%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [25.020 µs 25.431 µs 25.805 µs]
                        change: [−10.630% −8.9323% −7.0493%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [24.018 µs 24.143 µs 24.295 µs]
                        change: [−4.0232% −2.9396% −1.8864%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [78.938 µs 79.084 µs 79.247 µs]
                        change: [−7.4669% −6.6598% −5.7591%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [60.285 µs 60.639 µs 61.054 µs]
                        change: [−8.8880% −7.7931% −6.7181%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [60.446 µs 60.639 µs 60.849 µs]
                        change: [−6.4598% −5.8628% −5.2325%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [79.036 µs 79.208 µs 79.354 µs]
                        change: [−8.6988% −7.9737% −7.2247%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [57.862 µs 57.975 µs 58.076 µs]
                        change: [−7.5568% −6.0391% −4.9131%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [90.556 µs 90.920 µs 91.369 µs]
                        change: [+4.7508% +5.2490% +5.6818%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [91.723 µs 91.969 µs 92.316 µs]
                        change: [+3.4915% +4.0932% +4.6945%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [90.662 µs 90.832 µs 90.967 µs]
                        change: [+2.3691% +3.7251% +4.8447%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [78.092 µs 78.219 µs 78.326 µs]
                        change: [+4.0594% +4.3069% +4.5678%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [351.30 µs 351.87 µs 352.58 µs]
                        change: [−49.740% −48.065% −45.495%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [251.21 µs 251.57 µs 251.85 µs]
                        change: [−7.7451% −7.3962% −7.0946%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [245.05 µs 246.62 µs 249.68 µs]
                        change: [−4.0925% +1.8724% +9.8077%] (p = 0.71 > 0.05)
                        time:   [360.66 µs 361.54 µs 362.43 µs]
                        change: [−47.359% −44.464% −40.622%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [230.90 µs 233.09 µs 237.14 µs]
                        change: [−3.3492% −0.9086% +2.7454%] (p = 0.66 > 0.05)
                        time:   [31.787 µs 31.906 µs 32.013 µs]
                        change: [−5.0331% −3.7934% −2.6704%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [32.469 µs 33.065 µs 33.604 µs]
                        change: [−3.7858% −2.6824% −1.4092%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [31.563 µs 31.699 µs 31.840 µs]
                        change: [−3.8209% −2.9878% −2.2023%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [24.117 µs 24.406 µs 24.776 µs]
                        change: [−11.447% −9.9523% −8.3811%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [17.002 µs 17.485 µs 17.944 µs]
                        change: [−6.3924% −3.6146% −0.5356%] (p = 0.02 < 0.05)
                        time:   [16.122 µs 16.346 µs 16.629 µs]
                        change: [−1.8272% −0.4765% +1.2328%] (p = 0.57 > 0.05)
                        time:   [16.490 µs 16.896 µs 17.544 µs]
                        change: [−0.8817% +2.4790% +6.4029%] (p = 0.20 > 0.05)
                        time:   [18.253 µs 18.424 µs 18.604 µs]
                        change: [−3.4642% −2.5241% −1.6783%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [18.437 µs 18.484 µs 18.547 µs]
                        change: [−6.4660% −5.2860% −4.1586%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [12.227 µs 12.334 µs 12.425 µs]
                        change: [−8.6972% −7.3046% −5.9959%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [18.379 µs 18.469 µs 18.544 µs]
                        change: [−4.9118% −4.2225% −3.5547%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [23.324 µs 23.389 µs 23.452 µs]
                        change: [−3.7383% −2.7282% −1.7919%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [113.95 µs 114.61 µs 115.41 µs]
                        change: [−0.0277% +1.4082% +2.8002%] (p = 0.05 > 0.05)
                        time:   [66.446 µs 66.550 µs 66.648 µs]
                        change: [−1.3648% −0.5659% +0.1709%] (p = 0.17 > 0.05)
                        time:   [112.40 µs 113.16 µs 113.92 µs]
                        change: [−5.7240% −4.3220% −2.8975%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [130.12 µs 131.46 µs 133.33 µs]
                        change: [−4.4639% −3.0524% −1.6113%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [7.6325 µs 7.6689 µs 7.6991 µs]
                        change: [−7.3955% −6.3560% −5.3283%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [7.6276 µs 7.6812 µs 7.7269 µs]
                        change: [−8.1335% −6.4879% −4.9137%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [7.6927 µs 7.7738 µs 7.8542 µs]
                        change: [−7.3450% −5.4375% −3.4375%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [8.9027 µs 8.9477 µs 8.9884 µs]
                        change: [−6.5536% −4.8510% −3.3618%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [11.132 µs 11.178 µs 11.222 µs]
                        change: [+0.0942% +0.4299% +0.7589%] (p = 0.01 < 0.05)
                        time:   [10.032 µs 10.084 µs 10.150 µs]
                        change: [−1.5260% −0.7143% +0.1129%] (p = 0.11 > 0.05)
                        time:   [11.054 µs 11.111 µs 11.153 µs]
                        change: [−1.1083% −0.6975% −0.2980%] (p = 0.00 < 0.05)
                        time:   [10.850 µs 10.993 µs 11.090 µs]
                        change: [−3.3138% −2.0504% −0.8685%] (p = 0.00 < 0.05)
                        time:   [84.620 µs 85.216 µs 85.949 µs]
                        change: [+0.9454% +1.9821% +2.9713%] (p = 0.00 < 0.05)
                        time:   [75.724 µs 78.419 µs 81.894 µs]
                        change: [+2.6159% +4.8996% +8.0439%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [46.859 µs 48.427 µs 50.834 µs]
                        change: [+4.7727% +12.526% +20.988%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [118.34 µs 118.84 µs 119.17 µs]
                        change: [−3.5157% −1.4045% +0.2628%] (p = 0.19 > 0.05)
                        time:   [87.801 µs 88.222 µs 88.756 µs]
                        change: [−1.6890% +0.6500% +2.4819%] (p = 0.60 > 0.05)
                        time:   [206.84 µs 209.84 µs 212.50 µs]
                        change: [−0.3867% +0.2427% +0.9388%] (p = 0.52 > 0.05)
                        time:   [165.69 µs 167.32 µs 169.42 µs]
                        change: [−3.6071% −2.0597% −0.3781%] (p = 0.02 < 0.05)
                        time:   [160.41 µs 162.04 µs 163.87 µs]
                        change: [−1.6485% +0.0311% +1.7902%] (p = 0.97 > 0.05)
                        time:   [203.24 µs 203.61 µs 204.28 µs]
                        change: [−1.0624% −0.2301% +0.8816%] (p = 0.75 > 0.05)
                        time:   [140.73 µs 141.29 µs 141.96 µs]
                        change: [−2.2464% −1.3031% −0.3985%] (p = 0.01 < 0.05)
                        time:   [56.496 µs 56.814 µs 57.164 µs]
                        change: [−1.4809% −0.7097% +0.0943%] (p = 0.08 > 0.05)
                        time:   [46.956 µs 47.296 µs 47.711 µs]
                        change: [−1.6511% −1.0066% −0.3757%] (p = 0.00 < 0.05)
                        time:   [57.182 µs 57.973 µs 59.099 µs]
                        change: [+4.0216% +6.0679% +8.2608%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [51.632 µs 52.100 µs 52.642 µs]
                        change: [−2.0379% −1.2873% −0.5850%] (p = 0.00 < 0.05)
                        time:   [10.929 µs 11.031 µs 11.149 µs]
                        change: [−1.8655% −0.4321% +0.8749%] (p = 0.55 > 0.05)
                        time:   [10.826 µs 10.997 µs 11.273 µs]
                        change: [−6.9866% −3.6579% −0.3363%] (p = 0.04 < 0.05)
                        time:   [10.452 µs 10.504 µs 10.549 µs]
                        change: [−7.8677% −6.8630% −5.8483%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [12.746 µs 12.863 µs 13.030 µs]
                        change: [−1.8793% −0.8423% +0.2910%] (p = 0.15 > 0.05)
                        time:   [28.652 µs 28.732 µs 28.873 µs]
                        change: [−2.8533% −2.0516% −1.3242%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [27.315 µs 27.740 µs 28.190 µs]
                        change: [−0.2078% +1.3098% +2.7684%] (p = 0.10 > 0.05)
                        time:   [51.671 µs 52.352 µs 52.860 µs]
                        change: [−6.9095% −5.4670% −3.8359%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [46.611 µs 48.187 µs 49.493 µs]
                        change: [−2.6498% −0.7134% +1.5136%] (p = 0.52 > 0.05)
                        time:   [46.749 µs 47.122 µs 47.672 µs]
                        change: [+1.4826% +2.7983% +4.2147%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [58.689 µs 59.224 µs 59.575 µs]
                        change: [−2.5398% −2.0994% −1.6947%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [43.721 µs 44.200 µs 44.874 µs]
                        change: [−3.4224% −0.3950% +2.9703%] (p = 0.83 > 0.05)
                        time:   [44.733 µs 45.336 µs 46.012 µs]
                        change: [−6.1196% −3.1708% −0.6014%] (p = 0.03 < 0.05)
                        time:   [45.120 µs 45.671 µs 46.394 µs]
                        change: [−4.2123% −2.1614% +0.0550%] (p = 0.05 > 0.05)
                        time:   [69.057 µs 72.597 µs 78.603 µs]
                        change: [−5.4823% −1.3893% +3.3661%] (p = 0.58 > 0.05)
                        time:   [71.520 µs 72.108 µs 72.838 µs]
                        change: [−7.5539% −4.9352% −2.3167%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [68.874 µs 69.528 µs 70.444 µs]
                        change: [−3.2563% −0.9031% +2.0365%] (p = 0.53 > 0.05)
                        time:   [37.661 µs 38.181 µs 38.951 µs]
                        change: [−3.4502% −0.1741% +3.3996%] (p = 0.93 > 0.05)
                        time:   [10.492 µs 10.530 µs 10.564 µs]
                        change: [−3.3846% −2.9955% −2.5954%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [10.095 µs 10.132 µs 10.173 µs]
                        change: [−2.9818% −2.5042% −2.0587%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [10.550 µs 10.604 µs 10.673 µs]
                        change: [−4.5774% −4.0896% −3.5483%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [9.9433 µs 10.013 µs 10.051 µs]
                        change: [−4.1324% −3.5470% −3.0648%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [9.8775 µs 9.9478 µs 10.006 µs]
                        change: [−4.4282% −3.9338% −3.5028%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [10.993 µs 11.130 µs 11.310 µs]
                        change: [−3.9270% −2.9442% −1.4924%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [22.116 µs 22.415 µs 22.730 µs]
                        change: [−2.0696% −1.4824% −0.8948%] (p = 0.00 < 0.05)
                        time:   [12.637 µs 12.704 µs 12.765 µs]
                        change: [−0.7391% −0.0109% +0.6194%] (p = 0.98 > 0.05)
                        time:   [12.437 µs 12.471 µs 12.509 µs]
                        change: [−0.4193% +0.1763% +0.7842%] (p = 0.58 > 0.05)
                        time:   [25.036 µs 25.131 µs 25.227 µs]
                        change: [+0.7319% +1.2895% +1.8325%] (p = 0.00 < 0.05)
                        time:   [13.303 µs 13.354 µs 13.395 µs]
                        change: [+0.4212% +0.8024% +1.1906%] (p = 0.00 < 0.05)
                        time:   [13.391 µs 13.461 µs 13.531 µs]
                        change: [−0.3360% +0.2818% +0.8439%] (p = 0.37 > 0.05)
                        time:   [32.101 µs 32.201 µs 32.297 µs]
                        change: [−0.4250% +0.3562% +1.0242%] (p = 0.36 > 0.05)
```

- **Benchmark (`cargo bench -p kalpa_runtime --features kratu-jit,signed-mods --bench runtime_subsystems -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [14.829 µs 14.906 µs 14.990 µs]
                        change: [−1.6953% −1.2237% −0.7567%] (p = 0.00 < 0.05)
                        time:   [33.681 ns 33.852 ns 34.046 ns]
                        change: [−1.4899% −1.1524% −0.7258%] (p = 0.00 < 0.05)
                        time:   [35.927 ns 36.104 ns 36.284 ns]
                        change: [−1.0897% −0.7326% −0.3584%] (p = 0.00 < 0.05)
                        time:   [16.346 µs 16.474 µs 16.611 µs]
                        change: [−3.5025% −1.0919% +1.8400%] (p = 0.45 > 0.05)
                        time:   [10.663 µs 10.721 µs 10.807 µs]
                        change: [−1.6746% −0.8160% +0.2759%] (p = 0.13 > 0.05)
                        time:   [42.082 µs 42.299 µs 42.510 µs]
                        change: [+0.0990% +0.7575% +1.3815%] (p = 0.01 < 0.05)
                        time:   [31.747 µs 31.797 µs 31.845 µs]
                        change: [−0.5646% −0.3329% −0.1269%] (p = 0.00 < 0.05)
                        time:   [31.647 µs 31.733 µs 31.790 µs]
                        change: [−0.4802% −0.2476% −0.0178%] (p = 0.05 < 0.05)
```

### `kratu`

- **Test Command:** `cargo test -p kratu` (PASS)
```text
running 72 tests
test result: ok. 72 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.19s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 15 tests
test result: ok. 15 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s
running 7 tests
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.41s
running 6 tests
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.40s
running 9 tests
test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.50s
running 11 tests
test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 4.18s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s
running 24 tests
test result: ok. 24 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.51s
running 16 tests
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s
running 13 tests
test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.24s
running 16 tests
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.27s
running 7 tests
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s
running 7 tests
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 7 tests
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.08s
running 147 tests
test result: ok. 147 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 1.38s
running 6 tests
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.26s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.37s
running 18 tests
test result: ok. 10 passed; 0 failed; 8 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

- **Benchmark (`cargo bench -p kratu --bench kratu_pipeline -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [3.3649 ms 3.3928 ms 3.4228 ms]
                        change: [−7.9438% −6.8478% −5.8115%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.7561 ms 2.7760 ms 2.7997 ms]
                        change: [−7.2409% −6.4167% −5.5456%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [31.944 ms 32.273 ms 32.567 ms]
                        change: [−3.9150% −2.3344% −1.0229%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.8794 ms 2.9024 ms 2.9288 ms]
                        change: [−6.3156% −5.4230% −4.5111%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.4258 ms 2.4389 ms 2.4541 ms]
                        change: [−9.0429% −8.2997% −7.5941%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [31.540 ms 31.813 ms 32.065 ms]
                        change: [−0.3596% +0.5580% +1.4448%] (p = 0.22 > 0.05)
                        time:   [946.18 µs 956.80 µs 968.28 µs]
                        change: [−5.4136% −4.3055% −3.1994%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [810.34 µs 816.59 µs 821.53 µs]
                        change: [−9.9000% −8.8720% −7.8373%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [31.053 ms 31.190 ms 31.323 ms]
                        change: [−0.0714% +0.7083% +1.4539%] (p = 0.04 < 0.05)
```

- **Benchmark (`cargo bench -p kratu --bench kratu_subsystems -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [49.606 µs 49.695 µs 49.772 µs]
                        change: [−1.7623% −1.4336% −1.1263%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [39.099 µs 39.224 µs 39.362 µs]
                        change: [−1.3737% −0.9974% −0.6358%] (p = 0.00 < 0.05)
                        time:   [17.518 µs 17.575 µs 17.627 µs]
                        change: [−2.1922% −1.8690% −1.5505%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [116.10 µs 116.42 µs 116.65 µs]
                        change: [−1.7199% −1.2512% −0.8338%] (p = 0.00 < 0.05)
                        time:   [94.885 µs 95.073 µs 95.257 µs]
                        change: [−4.0947% −3.5907% −3.0928%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [64.199 µs 64.400 µs 64.611 µs]
                        change: [−0.5671% −0.1698% +0.1655%] (p = 0.37 > 0.05)
                        time:   [303.69 µs 304.73 µs 305.59 µs]
                        change: [−0.9020% −0.5838% −0.2916%] (p = 0.01 < 0.05)
                        time:   [277.69 µs 279.29 µs 282.70 µs]
                        change: [−2.3657% +0.4938% +5.6865%] (p = 0.72 > 0.05)
                        time:   [187.49 µs 190.02 µs 192.13 µs]
                        change: [−2.1986% −1.1392% −0.0588%] (p = 0.09 > 0.05)
                        time:   [76.716 µs 77.108 µs 77.560 µs]
                        change: [−1.5801% −1.0036% −0.4703%] (p = 0.01 < 0.05)
                        time:   [617.23 µs 620.10 µs 622.33 µs]
                        change: [−3.3969% −2.6564% −1.7959%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [476.45 µs 480.04 µs 482.74 µs]
                        change: [−6.4405% −5.5830% −4.7580%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [368.18 µs 369.26 µs 370.38 µs]
                        change: [−1.6540% −1.1464% −0.6540%] (p = 0.00 < 0.05)
                        time:   [2.1572 ms 2.1718 ms 2.1831 ms]
                        change: [−4.7588% −4.0062% −3.2802%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.7925 ms 2.8044 ms 2.8184 ms]
                        change: [−3.7655% −3.0387% −2.3552%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.4656 ms 2.4931 ms 2.5337 ms]
                        change: [−4.3750% −2.5217% −0.6423%] (p = 0.03 < 0.05)
                        time:   [805.54 µs 812.45 µs 817.37 µs]
                        change: [−4.3104% −3.3876% −2.4722%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [6.1853 ms 6.2175 ms 6.2572 ms]
                        change: [−4.9401% −4.3834% −3.7852%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [5.2142 ms 5.2314 ms 5.2450 ms]
                        change: [−2.3793% −1.9970% −1.6287%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [3.4309 ms 3.4619 ms 3.4993 ms]
                        change: [−6.9993% −5.8482% −4.8488%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [11.625 ms 11.703 ms 11.789 ms]
                        change: [−5.6043% −4.7369% −3.7251%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [11.768 ms 11.844 ms 11.915 ms]
                        change: [−4.0403% −3.4159% −2.7650%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [38.488 µs 38.727 µs 39.025 µs]
                        change: [−0.1415% +0.3551% +0.8349%] (p = 0.17 > 0.05)
                        time:   [37.089 µs 37.287 µs 37.498 µs]
                        change: [−0.7435% −0.3720% −0.0260%] (p = 0.05 < 0.05)
                        time:   [17.652 µs 17.781 µs 17.875 µs]
                        change: [−0.9137% −0.3818% +0.1238%] (p = 0.17 > 0.05)
                        time:   [100.96 µs 102.25 µs 103.38 µs]
                        change: [+0.9104% +2.5751% +4.4766%] (p = 0.00 < 0.05)
                        time:   [88.128 µs 88.426 µs 88.752 µs]
                        change: [−0.6340% −0.2871% +0.0520%] (p = 0.16 > 0.05)
                        time:   [59.058 µs 59.377 µs 59.643 µs]
                        change: [−4.4673% −3.7252% −3.0191%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [237.95 µs 239.46 µs 240.92 µs]
                        change: [−1.3233% −0.9378% −0.5848%] (p = 0.00 < 0.05)
                        time:   [161.79 µs 162.29 µs 162.85 µs]
                        change: [−3.6191% −2.9767% −2.2962%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [134.27 µs 134.84 µs 135.26 µs]
                        change: [−1.4690% −1.1061% −0.7524%] (p = 0.00 < 0.05)
                        time:   [46.527 µs 46.640 µs 46.738 µs]
                        change: [−1.3264% −0.8982% −0.4949%] (p = 0.00 < 0.05)
                        time:   [345.16 µs 345.70 µs 346.37 µs]
                        change: [−2.4279% −1.8674% −1.3280%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [319.07 µs 320.47 µs 321.90 µs]
                        change: [−0.7781% −0.3165% +0.1436%] (p = 0.23 > 0.05)
                        time:   [240.70 µs 241.53 µs 242.08 µs]
                        change: [−2.8382% −2.2051% −1.5504%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.2975 ms 1.3043 ms 1.3125 ms]
                        change: [−2.5654% −1.9313% −1.3454%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [105.69 µs 106.21 µs 106.63 µs]
                        change: [−1.7838% −1.3328% −0.8969%] (p = 0.00 < 0.05)
                        time:   [82.863 µs 83.226 µs 83.580 µs]
                        change: [−0.7702% −0.2945% +0.2567%] (p = 0.33 > 0.05)
                        time:   [35.764 µs 36.023 µs 36.268 µs]
                        change: [−1.6810% −1.1540% −0.6885%] (p = 0.00 < 0.05)
                        time:   [248.58 µs 249.67 µs 250.87 µs]
                        change: [−1.9089% −1.3851% −0.8699%] (p = 0.00 < 0.05)
                        time:   [204.41 µs 206.34 µs 207.80 µs]
                        change: [−3.3093% −1.6038% −0.2564%] (p = 0.10 > 0.05)
                        time:   [138.22 µs 139.75 µs 141.37 µs]
                        change: [−3.1958% −2.4027% −1.6143%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [746.68 µs 751.04 µs 754.97 µs]
                        change: [−0.9081% −0.2043% +0.4661%] (p = 0.70 > 0.05)
                        time:   [352.62 µs 355.31 µs 359.14 µs]
                        change: [−0.9748% +0.8535% +2.7460%] (p = 0.35 > 0.05)
                        time:   [275.41 µs 278.43 µs 282.29 µs]
                        change: [+1.4855% +2.8104% +4.1631%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [118.48 µs 118.76 µs 119.15 µs]
                        change: [−0.9822% −0.3975% +0.1952%] (p = 0.25 > 0.05)
                        time:   [942.30 µs 959.00 µs 975.28 µs]
                        change: [−8.9795% −7.9071% −6.8014%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [716.13 µs 724.16 µs 733.16 µs]
                        change: [−5.6933% −4.4379% −3.1443%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [466.36 µs 467.74 µs 468.80 µs]
                        change: [−7.3870% −6.3444% −5.3592%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [2.6327 ms 2.6542 ms 2.6729 ms]
                        change: [−3.7408% −3.1676% −2.5889%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [32.792 ms 33.249 ms 33.714 ms]
                        change: [−0.4318% +1.0275% +2.5137%] (p = 0.21 > 0.05)
                        time:   [32.177 ms 32.453 ms 32.850 ms]
                        change: [+4.2451% +5.9474% +7.7511%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [30.601 ms 30.988 ms 31.745 ms]
                        change: [+1.2822% +4.2238% +7.0705%] (p = 0.02 < 0.05)
                        Performance has regressed.
                        time:   [34.238 ms 34.517 ms 34.744 ms]
                        change: [−2.7534% −0.9935% +0.7998%] (p = 0.32 > 0.05)
                        time:   [33.327 ms 33.884 ms 34.306 ms]
                        change: [−1.2646% +0.4561% +2.1483%] (p = 0.64 > 0.05)
                        time:   [32.478 ms 33.536 ms 34.257 ms]
                        change: [−0.8470% +1.0706% +3.1140%] (p = 0.35 > 0.05)
                        time:   [37.746 ms 38.122 ms 38.323 ms]
                        change: [−0.3214% +0.8287% +1.8604%] (p = 0.17 > 0.05)
kratu_m1_remedy6/parse  time:   [13.600 µs 13.652 µs 13.696 µs]
                        change: [−1.8881% −1.4213% −0.9604%] (p = 0.00 < 0.05)
                        time:   [75.993 µs 76.253 µs 76.545 µs]
                        change: [−1.3488% −0.7316% −0.0815%] (p = 0.03 < 0.05)
                        time:   [801.00 µs 806.44 µs 812.14 µs]
                        change: [−3.0212% −1.9349% −0.7040%] (p = 0.00 < 0.05)
                        time:   [26.617 µs 26.727 µs 26.810 µs]
                        change: [−4.2070% −3.3893% −2.6723%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [5.6863 ms 5.7403 ms 5.7824 ms]
                        change: [−3.1314% −2.3068% −1.5016%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [29.255 µs 29.474 µs 29.691 µs]
                        change: [+0.1180% +0.8574% +1.6086%] (p = 0.03 < 0.05)
                        time:   [99.448 µs 100.11 µs 100.79 µs]
                        change: [−0.4026% +1.0057% +2.5705%] (p = 0.23 > 0.05)
kratu_m2_remedy2/parse  time:   [15.227 µs 15.390 µs 15.644 µs]
                        change: [+0.3384% +1.1248% +1.9608%] (p = 0.01 < 0.05)
                        time:   [89.476 µs 89.815 µs 90.146 µs]
                        change: [+0.0795% +0.5865% +1.1012%] (p = 0.03 < 0.05)
                        time:   [1.0416 ms 1.0504 ms 1.0588 ms]
                        change: [−3.2425% −2.1626% −0.9255%] (p = 0.00 < 0.05)
                        time:   [18.852 µs 18.917 µs 18.972 µs]
                        change: [−2.8361% −2.2966% −1.7570%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [60.487 µs 60.680 µs 60.931 µs]
                        change: [+0.5247% +0.9161% +1.3287%] (p = 0.00 < 0.05)
                        time:   [32.126 µs 32.291 µs 32.444 µs]
                        change: [−4.4062% −3.6584% −2.8948%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [114.87 µs 116.70 µs 119.13 µs]
                        change: [−3.4675% −1.5220% +0.8841%] (p = 0.19 > 0.05)
kratu_m3_remedy1/parse  time:   [17.365 µs 17.463 µs 17.561 µs]
                        change: [−0.8582% +0.2113% +1.3011%] (p = 0.71 > 0.05)
                        time:   [85.474 µs 85.866 µs 86.221 µs]
                        change: [−6.1867% −5.2192% −4.2293%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0632 ms 1.0822 ms 1.1066 ms]
                        change: [+0.9400% +3.8121% +6.5624%] (p = 0.01 < 0.05)
                        time:   [22.551 µs 22.696 µs 22.855 µs]
                        change: [−1.5072% −0.7241% +0.0604%] (p = 0.08 > 0.05)
                        time:   [49.933 µs 50.064 µs 50.214 µs]
                        change: [−3.1560% −2.4037% −1.6341%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [35.673 µs 35.959 µs 36.235 µs]
                        change: [−2.3985% −1.0062% +0.1822%] (p = 0.14 > 0.05)
                        time:   [111.64 µs 112.52 µs 113.26 µs]
                        change: [−0.9337% −0.0167% +0.8962%] (p = 0.97 > 0.05)
                        time:   [13.496 µs 13.571 µs 13.652 µs]
                        change: [−1.9403% −1.2906% −0.5881%] (p = 0.00 < 0.05)
                        time:   [56.868 µs 57.171 µs 57.537 µs]
                        change: [−2.9522% −2.1186% −1.3577%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [793.35 µs 801.91 µs 813.24 µs]
                        change: [−3.2401% −1.5259% +0.0900%] (p = 0.09 > 0.05)
                        time:   [14.671 µs 14.744 µs 14.809 µs]
                        change: [−2.5226% −2.0595% −1.5650%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [42.632 µs 43.048 µs 43.378 µs]
                        change: [−3.8411% −1.7217% −0.2574%] (p = 0.06 > 0.05)
                        time:   [28.587 µs 28.767 µs 28.953 µs]
                        change: [+0.3551% +1.2000% +1.9593%] (p = 0.01 < 0.05)
                        time:   [76.786 µs 77.134 µs 77.505 µs]
                        change: [−6.5469% −4.2651% −2.3043%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [19.293 µs 19.549 µs 20.035 µs]
                        change: [−2.1933% +0.0549% +3.9578%] (p = 0.97 > 0.05)
                        time:   [122.39 µs 123.16 µs 124.09 µs]
                        change: [+1.6282% +2.3764% +3.1652%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.1200 ms 1.1375 ms 1.1628 ms]
                        change: [−0.2571% +2.1845% +4.7144%] (p = 0.10 > 0.05)
                        time:   [19.857 µs 19.940 µs 20.029 µs]
                        change: [−1.1798% −0.5362% +0.1081%] (p = 0.12 > 0.05)
                        time:   [66.220 µs 66.436 µs 66.613 µs]
                        change: [−2.5030% −1.8334% −1.2840%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [41.735 µs 42.212 µs 42.820 µs]
                        change: [−0.4772% +0.4357% +1.3577%] (p = 0.37 > 0.05)
                        time:   [148.86 µs 149.83 µs 150.53 µs]
                        change: [−1.1778% −0.5447% +0.0865%] (p = 0.11 > 0.05)
```

### `kratu_lsp`

- **Test Command:** `cargo test -p kratu_lsp` (PASS)
```text
running 28 tests
test result: ok. 28 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 10 tests
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s
running 3 tests
test result: ok. 0 passed; 0 failed; 3 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

- **Benchmark (`cargo bench -p kratu_lsp --bench lsp_latency -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [347.45 µs 352.65 µs 359.66 µs]
                        change: [+2.4284% +4.2069% +5.9973%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [344.52 µs 346.38 µs 348.29 µs]
                        change: [+0.3863% +1.4903% +2.4894%] (p = 0.00 < 0.05)
                        time:   [237.87 µs 239.85 µs 241.70 µs]
                        change: [−1.2060% −0.6035% +0.0482%] (p = 0.13 > 0.05)
                        time:   [244.80 µs 248.75 µs 251.46 µs]
                        change: [+1.6324% +2.7982% +3.9015%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [210.16 µs 211.74 µs 213.63 µs]
                        change: [+5.1172% +6.2280% +7.7132%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [200.18 µs 201.57 µs 203.29 µs]
                        change: [+1.0243% +2.2758% +3.5991%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [6.0539 ms 6.0962 ms 6.1382 ms]
                        change: [−0.5662% +0.4734% +1.4632%] (p = 0.36 > 0.05)
                        time:   [6.4363 ms 6.5270 ms 6.6269 ms]
                        change: [−0.3492% +1.2623% +2.9980%] (p = 0.12 > 0.05)
                        time:   [55.069 µs 55.183 µs 55.305 µs]
                        change: [+0.0563% +0.4690% +0.8726%] (p = 0.01 < 0.05)
                        time:   [508.84 ns 512.61 ns 516.73 ns]
                        change: [−0.5292% +0.2700% +1.0755%] (p = 0.51 > 0.05)
                        time:   [1.6767 µs 1.6950 µs 1.7159 µs]
                        change: [−4.2665% −3.2447% −2.2922%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [514.00 ns 516.96 ns 519.55 ns]
                        change: [+14.281% +14.949% +15.585%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [9.0484 µs 9.1131 µs 9.1975 µs]
                        change: [+2.0430% +2.9839% +3.8538%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [970.47 ns 974.70 ns 979.09 ns]
                        change: [−0.4361% +0.0068% +0.4659%] (p = 0.97 > 0.05)
                        time:   [1.7075 µs 1.7285 µs 1.7483 µs]
                        change: [−2.0599% −1.1068% −0.1968%] (p = 0.05 < 0.05)
                        time:   [516.52 ns 521.54 ns 526.29 ns]
                        change: [+18.110% +18.976% +19.866%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [11.205 µs 11.295 µs 11.363 µs]
                        change: [+2.1020% +3.2269% +4.3018%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [459.04 ns 461.25 ns 463.69 ns]
                        change: [+2.2418% +2.9119% +3.5861%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.6983 µs 1.7145 µs 1.7311 µs]
                        change: [−1.3275% −0.1887% +0.9099%] (p = 0.80 > 0.05)
                        time:   [513.04 ns 516.69 ns 519.28 ns]
                        change: [+16.754% +17.509% +18.265%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [4.7383 µs 4.7757 µs 4.8213 µs]
                        change: [+3.0715% +3.9225% +4.9003%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [726.60 ns 729.40 ns 733.60 ns]
                        change: [+1.7873% +2.2949% +2.8403%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [68.045 µs 68.338 µs 68.629 µs]
                        change: [+0.2365% +0.8634% +1.4663%] (p = 0.00 < 0.05)
                        time:   [522.08 ns 524.49 ns 526.98 ns]
                        change: [+15.899% +16.558% +17.233%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [318.29 µs 321.58 µs 325.46 µs]
                        change: [+2.3732% +3.2974% +4.1982%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [530.62 ns 535.65 ns 539.92 ns]
                        change: [+2.7750% +3.6114% +4.5344%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [6.9453 µs 6.9994 µs 7.0486 µs]
                        change: [+0.5149% +1.4157% +2.3246%] (p = 0.01 < 0.05)
```

### `sandbox`

- **Test Command:** `cargo test -p sandbox --features kratu-jit` (PASS)
```text
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
running 4 tests
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 6.90s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 14 tests
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.65s
running 23 tests
test result: ok. 23 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 36.59s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.05s
```

- **Benchmark (`cargo bench -p sandbox --features kratu-jit --bench sandbox_games -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [4.4596 ms 4.7212 ms 4.8644 ms]
                        change: [+0.8316% +5.5353% +10.342%] (p = 0.03 < 0.05)
                        time:   [3.0950 ms 3.1659 ms 3.2144 ms]
                        change: [+5.9440% +8.0391% +10.057%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [2.9867 ms 3.0804 ms 3.1397 ms]
                        change: [+3.2175% +5.5918% +7.6293%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [3.0920 ms 3.1704 ms 3.2073 ms]
                        change: [+0.2981% +5.1784% +9.2825%] (p = 0.05 < 0.05)
                        time:   [3.9529 ms 4.0429 ms 4.0991 ms]
                        change: [+3.0292% +4.9921% +6.7546%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [4.0654 ms 4.1459 ms 4.2343 ms]
                        change: [+5.4683% +7.9226% +10.048%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [8.2951 ms 8.4166 ms 8.4771 ms]
                        change: [+2.0728% +3.3694% +4.5456%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [7.0536 ms 7.2005 ms 7.3147 ms]
                        change: [+0.2984% +2.5681% +4.6434%] (p = 0.03 < 0.05)
                        time:   [6.3817 ms 6.4458 ms 6.5121 ms]
                        change: [−0.4131% +0.8414% +2.1532%] (p = 0.25 > 0.05)
                        time:   [3.9806 ms 4.0656 ms 4.1445 ms]
                        change: [−0.4203% +1.3940% +3.3570%] (p = 0.20 > 0.05)
                        time:   [3.9046 ms 3.9980 ms 4.0935 ms]
                        change: [−1.0291% +1.2704% +3.4815%] (p = 0.31 > 0.05)
                        time:   [3.9989 ms 4.0985 ms 4.2376 ms]
                        change: [−6.1243% −3.6939% −1.4647%] (p = 0.01 < 0.05)
                        Performance has improved.
                        time:   [5.0589 ms 5.1590 ms 5.2529 ms]
                        change: [−4.2183% −2.6342% −1.1804%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [4.3685 ms 4.4465 ms 4.5246 ms]
                        change: [−2.3161% −0.9572% +0.3785%] (p = 0.19 > 0.05)
                        time:   [5.1160 ms 5.2255 ms 5.3265 ms]
                        change: [−2.9589% −1.2443% +0.1910%] (p = 0.16 > 0.05)
                        time:   [3.0846 ms 3.1936 ms 3.2842 ms]
                        change: [−8.1572% −5.6554% −3.3637%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [7.9763 ms 8.1392 ms 8.2285 ms]
                        change: [−1.7693% −0.1395% +1.7071%] (p = 0.89 > 0.05)
                        time:   [337.03 µs 348.13 µs 360.96 µs]
                        change: [+2.0276% +4.7250% +7.4009%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [263.08 µs 264.72 µs 266.85 µs]
                        change: [−0.3464% +0.5922% +1.3814%] (p = 0.20 > 0.05)
                        time:   [263.98 µs 266.52 µs 268.71 µs]
                        change: [−2.8953% −1.7601% −0.7660%] (p = 0.00 < 0.05)
                        time:   [336.70 µs 339.66 µs 342.97 µs]
                        change: [−1.9207% −1.0346% +0.0383%] (p = 0.03 < 0.05)
                        time:   [334.81 µs 338.61 µs 342.75 µs]
                        change: [−4.6735% −2.7340% −0.9889%] (p = 0.00 < 0.05)
                        time:   [341.57 µs 343.97 µs 346.01 µs]
                        change: [−4.2345% −3.0152% −1.9753%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [265.47 µs 268.91 µs 273.13 µs]
                        change: [−2.9952% −1.9027% −0.8782%] (p = 0.00 < 0.05)
                        time:   [290.43 µs 292.43 µs 294.02 µs]
                        change: [−2.3689% −1.6984% −1.1136%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [364.25 µs 365.23 µs 366.24 µs]
                        change: [−2.4986% −1.8699% −1.2089%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [262.07 µs 263.79 µs 265.40 µs]
                        change: [−3.8127% −2.6275% −1.4893%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [273.72 µs 277.59 µs 281.13 µs]
                        change: [−8.9836% −7.4610% −5.8924%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0646 ms 1.0701 ms 1.0760 ms]
                        change: [−10.046% −8.4577% −6.8679%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0626 ms 1.0670 ms 1.0708 ms]
                        change: [−9.9543% −6.5845% −3.7816%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0706 ms 1.0754 ms 1.0801 ms]
                        change: [−1.6380% −0.9169% −0.2812%] (p = 0.01 < 0.05)
                        time:   [1.3259 ms 1.3335 ms 1.3410 ms]
                        change: [−4.2490% −3.2201% −2.2640%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0322 ms 1.0397 ms 1.0458 ms]
                        change: [−6.8458% −5.5305% −4.2773%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0595 ms 1.0670 ms 1.0759 ms]
                        change: [−2.4945% −1.6796% −0.8813%] (p = 0.00 < 0.05)
                        time:   [1.5736 ms 1.5797 ms 1.5857 ms]
                        change: [−1.4900% −0.6637% +0.1993%] (p = 0.16 > 0.05)
```

