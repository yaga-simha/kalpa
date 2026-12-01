# Commit Benchmark & Coverage Report: `ffce45f`

- **Commit:** `ffce45f00e616ad708bb3db6b653b8bc17527cfe`
- **Title:** feat(sandbox,kalpa_sync): overhaul Kratu 3D showcase, ocean/aurora shaders, physical sky IBL, and fix HDR overlay clear
- **Branch:** `main`
- **Committed At:** 2026-12-01T08:04:49+05:30
- **Crates Evaluated:** kalpa_sync kratu sandbox

## Changed Files

```text
 .kalpa/schema_manifest.json                        |    8 +
 CONTRACTS.md                                       |    2 +-
 Cargo.lock                                         |   17 +
 DECISIONS.md                                       |    8 +-
 KRATU_SPEC.md                                      |    5 +-
 SPEC.md                                            |    4 +-
 SWARM_BRIEF.md                                     |    4 +-
 crates/kalpa/Cargo.toml                            |    1 +
 crates/kalpa_sync/Cargo.toml                       |    2 +-
 crates/kalpa_sync/src/animation.rs                 |  196 +++
 crates/kalpa_sync/src/feathers/containers.rs       |   38 +-
 crates/kalpa_sync/src/feathers/controls.rs         |  145 +-
 crates/kalpa_sync/src/lib.rs                       |   25 +-
 crates/kalpa_sync/src/material.rs                  |   11 +-
 crates/kalpa_sync/src/post_process.rs              |  289 +++-
 crates/kalpa_sync/src/schema.rs                    |    6 +
 crates/kalpa_sync/src/sync.rs                      |   32 +-
 crates/kratu/GEMINI.md                             |    2 +-
 crates/kratu/README.md                             |    8 +-
 crates/kratu/src/bin/kratu-lint.rs                 |    2 +-
 crates/kratu/src/diagnostic.rs                     |   12 +-
 crates/kratu/src/lint/mod.rs                       |   10 +-
 crates/kratu/src/sema/mod.rs                       |   27 +-
 crates/kratu/tests/cli_lint.rs                     |    2 +-
 crates/kratu/tests/compiler_coverage.rs            |    6 +-
 crates/kratu/tests/frontend_blueprints.rs          |   26 +-
 docs/TRANSPILER_AND_JIT.md                         |    2 +-
 docs/benchmarks/README.md                          | 1508 ++++++++++++++++----
 examples/sandbox/Cargo.toml                        |    1 +
 examples/sandbox/assets/audio/ambient_loop.ogg     |  Bin 0 -> 9851 bytes
 examples/sandbox/assets/audio/arcade_synth.ogg     |  Bin 0 -> 10326 bytes
 examples/sandbox/assets/audio/click.ogg            |  Bin 0 -> 4196 bytes
 examples/sandbox/assets/audio/deploy.ogg           |  Bin 0 -> 5204 bytes
 examples/sandbox/assets/audio/generate_audio.py    |  189 +++
 examples/sandbox/assets/audio/laser.ogg            |  Bin 0 -> 4922 bytes
 examples/sandbox/assets/audio/pulse.ogg            |  Bin 0 -> 4762 bytes
 examples/sandbox/assets/audio/shield_break.ogg     |  Bin 0 -> 13765 bytes
 examples/sandbox/assets/audio/start.ogg            |  Bin 0 -> 6087 bytes
 examples/sandbox/assets/audio/tactical_bed.ogg     |  Bin 0 -> 9749 bytes
 examples/sandbox/assets/models/ATTRIBUTION.md      |   30 +
 examples/sandbox/assets/models/brass_lantern.glb   |  Bin 0 -> 1559596 bytes
 examples/sandbox/assets/models/bronze_whale.glb    |  Bin 0 -> 2189112 bytes
 examples/sandbox/assets/models/cesium_man.glb      |  Bin 0 -> 438044 bytes
 examples/sandbox/assets/models/character.glb       |  Bin 0 -> 162852 bytes
 examples/sandbox/assets/models/coastal_boulder.glb |  Bin 0 -> 5770992 bytes
 examples/sandbox/assets/models/cyber_crate.glb     |  Bin 0 -> 64628 bytes
 examples/sandbox/assets/models/dutch_ship.glb      |  Bin 0 -> 8732884 bytes
 examples/sandbox/assets/models/generate_models.py  |  703 +++++++++
 .../sandbox/assets/models/iridescence_lamp.glb     |  Bin 0 -> 4083912 bytes
 examples/sandbox/assets/models/naval_cannon.glb    |  Bin 0 -> 4048856 bytes
 examples/sandbox/assets/models/nexus_pedestal.glb  |  Bin 0 -> 85412 bytes
 examples/sandbox/assets/models/relic_crystal.glb   |  Bin 0 -> 82748 bytes
 examples/sandbox/assets/models/sentinel_drone.glb  |  Bin 0 -> 134564 bytes
 examples/sandbox/assets/models/shader_ball.glb     |  Bin 0 -> 1319652 bytes
 examples/sandbox/assets/models/shader_sculpt.glb   |  Bin 0 -> 158700 bytes
 examples/sandbox/assets/models/tactical_mech.glb   |  Bin 0 -> 45484 bytes
 examples/sandbox/assets/models/toy_car.glb         |  Bin 0 -> 5421552 bytes
 examples/sandbox/assets/models/vintage_camera.glb  |  Bin 0 -> 2436224 bytes
 .../scripts/combined/arcade_2d_shader_audio.kratu  |  261 ++--
 .../scripts/combined/multi_module_world_core.kratu |  120 +-
 .../scripts/combined/multi_module_world_fx.kratu   |   67 +-
 .../scripts/combined/multi_module_world_ui.kratu   |   16 +-
 .../scripts/combined/physics_ui_sandbox.kratu      |  800 +++++++++--
 .../assets/scripts/combined/tactical_fsm_hud.kratu |  284 +++-
 .../assets/scripts/features/01_ecs_queries.kratu   |   19 +-
 .../scripts/features/02_prefabs_hierarchy.kratu    |   33 +-
 .../assets/scripts/features/03_states_fsm.kratu    |   24 +-
 .../scripts/features/04_events_messages.kratu      |   57 +-
 .../assets/scripts/features/06_3d_pbr_camera.kratu |  257 +++-
 .../scripts/features/07_custom_shaders.kratu       |  256 +++-
 .../scripts/features/08_2d_sprites_text.kratu      |  115 +-
 .../scripts/features/09_audio_input_picking.kratu  |  100 +-
 .../scripts/features/10_physics_avian3d.kratu      |   23 +-
 .../assets/scripts/features/11_ui_layout.kratu     |  146 +-
 .../scripts/features/12_feathers_widgets.kratu     |   50 +-
 .../scripts/features/13_modules_export.kratu       |   31 +-
 .../scripts/features/14_gltf_animation.kratu       |  333 ++++-
 .../scripts/stress/stress_compiler_mega.kratu      |    2 +-
 .../scripts/stress/stress_material_sync_cow.kratu  |   14 +-
 .../assets/scripts/stress/stress_par_swarm.kratu   |   24 +-
 examples/sandbox/assets/shaders/aurora_frag.wesl   |   47 +
 examples/sandbox/assets/shaders/aurora_vert.wesl   |   47 +
 examples/sandbox/assets/shaders/hologram.wesl      |   82 +-
 examples/sandbox/assets/shaders/live_fx.wesl       |   40 +-
 examples/sandbox/assets/shaders/neon_grid.wesl     |   74 +-
 .../sandbox/assets/shaders/ocean_water_frag.wesl   |  149 ++
 .../sandbox/assets/shaders/ocean_water_vert.wesl   |  115 ++
 examples/sandbox/assets/shaders/plasma_core.wesl   |   54 +-
 examples/sandbox/assets/shaders/toon_rim.wesl      |   35 +-
 examples/sandbox/assets/shaders/ui_badge.wesl      |   23 +-
 examples/sandbox/assets/textures/ast_sheet.png     |  Bin 4499 -> 36482 bytes
 examples/sandbox/assets/textures/ast_sheet_alt.png |  Bin 4790 -> 37251 bytes
 examples/sandbox/assets/textures/brk_gold.png      |  Bin 2838 -> 32943 bytes
 examples/sandbox/assets/textures/brk_neon.png      |  Bin 2644 -> 32275 bytes
 examples/sandbox/assets/textures/brk_retro.png     |  Bin 2781 -> 31215 bytes
 examples/sandbox/assets/textures/clm_aether.png    |  Bin 7831 -> 99138 bytes
 examples/sandbox/assets/textures/clm_solar.png     |  Bin 8159 -> 84792 bytes
 examples/sandbox/assets/textures/clm_void.png      |  Bin 8596 -> 87420 bytes
 examples/sandbox/assets/textures/dng_tiles.png     |  Bin 1822 -> 5893 bytes
 examples/sandbox/assets/textures/dng_tiles_ice.png |  Bin 1819 -> 6077 bytes
 .../sandbox/assets/textures/generate_textures.py   |  973 +++++--------
 examples/sandbox/assets/textures/hop_hull.png      |  Bin 253 -> 18816 bytes
 examples/sandbox/assets/textures/hop_hull_alt.png  |  Bin 286 -> 14520 bytes
 examples/sandbox/assets/textures/mrb_chrome.png    |  Bin 7466 -> 137771 bytes
 examples/sandbox/assets/textures/mrb_magma.png     |  Bin 8796 -> 111112 bytes
 .../assets/textures/skins/clm_aether_orig.png      |  Bin 7831 -> 99138 bytes
 .../assets/textures/skins/clm_solar_skin.png       |  Bin 8159 -> 84792 bytes
 .../assets/textures/skins/clm_void_skin.png        |  Bin 8596 -> 87420 bytes
 examples/sandbox/assets/textures/snk_cyber.png     |  Bin 1286 -> 5348 bytes
 examples/sandbox/assets/textures/snk_jade.png      |  Bin 1289 -> 5254 bytes
 examples/sandbox/assets/textures/twd_gold.png      |  Bin 484 -> 22832 bytes
 examples/sandbox/assets/textures/twd_metal.png     |  Bin 483 -> 19263 bytes
 examples/sandbox/src/bin/arcade.rs                 |  822 +++++++++--
 examples/sandbox/src/main.rs                       |  197 ++-
 examples/sandbox/tests/examples_e2e.rs             |   18 +-
 examples/sandbox/tests/ui_parity.rs                |    7 +-
 116 files changed, 7023 insertions(+), 2013 deletions(-)
```

## Crate Results

### `kalpa_sync`

- **Test Command:** `cargo test -p kalpa_sync --all-features` (PASS)
```text
running 22 tests
test result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s
running 22 tests
test result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

- **Benchmark (`cargo bench -p kalpa_sync --all-features --bench sync_pipeline -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [29.725 ns 29.933 ns 30.100 ns]
                        change: [−1.9979% −1.3255% −0.6498%] (p = 0.00 < 0.05)
                        time:   [37.915 ns 38.249 ns 38.509 ns]
                        change: [−10.570% −6.4515% −3.4713%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [411.65 µs 414.45 µs 417.78 µs]
                        change: [−27.281% −24.523% −21.198%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [94.299 µs 94.676 µs 95.095 µs]
                        change: [−34.395% −32.847% −31.219%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [97.013 µs 97.628 µs 98.233 µs]
                        change: [−28.338% −27.289% −26.147%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [70.258 µs 71.104 µs 72.697 µs]
                        change: [−28.871% −26.242% −23.406%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0783 ms 1.0914 ms 1.1053 ms]
                        change: [−13.385% −10.216% −6.8420%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [239.21 µs 241.39 µs 245.23 µs]
                        change: [−4.2547% −2.0270% +0.4348%] (p = 0.11 > 0.05)
                        time:   [313.77 µs 316.57 µs 319.51 µs]
                        change: [−0.5205% +0.6976% +1.9329%] (p = 0.28 > 0.05)
                        time:   [69.076 µs 69.422 µs 69.814 µs]
                        change: [−8.4790% −5.7254% −3.0669%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [433.69 µs 435.24 µs 436.96 µs]
                        change: [−5.9166% −3.8467% −1.8155%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [74.973 µs 75.402 µs 75.689 µs]
                        change: [−2.7553% −1.6914% −0.6801%] (p = 0.00 < 0.05)
                        time:   [78.298 µs 78.688 µs 78.960 µs]
                        change: [−3.9215% −2.2256% −0.6816%] (p = 0.01 < 0.05)
                        time:   [24.835 µs 25.093 µs 25.455 µs]
                        change: [−2.3930% −0.6207% +1.0947%] (p = 0.50 > 0.05)
                        time:   [102.69 µs 104.83 µs 106.97 µs]
                        change: [−3.2994% −1.9366% −0.5600%] (p = 0.01 < 0.05)
                        time:   [9.1694 µs 9.3231 µs 9.5596 µs]
                        change: [−9.4953% −6.5396% −3.5247%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [71.141 µs 72.285 µs 73.731 µs]
                        change: [+0.0165% +1.6238% +3.3355%] (p = 0.07 > 0.05)
                        time:   [84.065 µs 85.528 µs 88.125 µs]
                        change: [−4.9076% −2.1959% +0.2010%] (p = 0.13 > 0.05)
                        time:   [304.69 µs 306.99 µs 308.96 µs]
                        change: [−1.1638% −0.3022% +0.5375%] (p = 0.50 > 0.05)
                        time:   [8.9477 µs 8.9911 µs 9.0372 µs]
                        change: [−0.7305% −0.2520% +0.2620%] (p = 0.35 > 0.05)
                        time:   [70.816 µs 71.301 µs 71.762 µs]
                        change: [−4.1246% −1.7629% +0.3430%] (p = 0.15 > 0.05)
                        time:   [1.7752 ms 1.8644 ms 1.9483 ms]
                        change: [+2.2334% +6.4407% +10.651%] (p = 0.01 < 0.05)
                        Performance has regressed.
                        time:   [142.81 µs 143.27 µs 144.06 µs]
                        change: [−0.2318% +0.4780% +1.1545%] (p = 0.21 > 0.05)
                        time:   [78.900 µs 79.109 µs 79.351 µs]
                        change: [−6.9624% −4.9891% −3.0659%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [116.88 µs 118.58 µs 120.21 µs]
                        change: [−9.5396% −5.7214% −2.0949%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.6248 ms 1.6342 ms 1.6455 ms]
                        change: [+24.597% +26.884% +29.033%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [107.78 µs 108.62 µs 109.27 µs]
                        change: [+21.480% +24.476% +27.263%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [75.296 µs 75.586 µs 75.877 µs]
                        change: [−10.268% −4.0161% +1.8245%] (p = 0.26 > 0.05)
```

### `kratu`

- **Test Command:** `cargo test -p kratu` (FAIL)
```text
running 72 tests
test result: FAILED. 71 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.27s
```

- **Benchmark (`cargo bench -p kratu --bench kratu_pipeline -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — FAIL):**
```text
   Compiling kratu v0.1.0 (/Users/simha/Desktop/kalpa/crates/kratu)
    Finished `bench` profile [optimized] target(s) in 40.25s
     Running benches/kratu_pipeline.rs (target/release/deps/kratu_pipeline-7d35ce75ec54dd02)
Benchmarking kratu_compile_pipeline/ecs_queries_e2e_parse_analyze_jit
Benchmarking kratu_compile_pipeline/ecs_queries_e2e_parse_analyze_jit: Warming up for 1.0000 s

thread 'main' (11467759) panicked at crates/kratu/benches/kratu_pipeline.rs:135:71:
analyze: [Diagnostic { code: "E0101", severity: Error, span: 599..611, message: "unknown `extern component SceneSource`", label: "not found in `HostSchema::components`", secondary: None, help: None }, Diagnostic { code: "E0101", severity: Error, span: 1545..1565, message: "unknown component or tag `SceneSource`", label: "undeclared component", secondary: None, help: None }, Diagnostic { code: "E0101", severity: Error, span: 2024..2052, message: "unknown component or tag `SceneSource`", label: "undeclared component", secondary: None, help: None }, Diagnostic { code: "E0101", severity: Error, span: 2612..2636, message: "unknown component or tag `SceneSource`", label: "undeclared component", secondary: None, help: None }]
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace

error: bench failed, to rerun pass `-p kratu --bench kratu_pipeline`
```

- **Benchmark (`cargo bench -p kratu --bench kratu_subsystems -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [55.842 µs 56.063 µs 56.221 µs]
                        change: [+12.029% +12.513% +12.982%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [39.342 µs 39.442 µs 39.561 µs]
                        change: [+0.4682% +0.9335% +1.4784%] (p = 0.00 < 0.05)
                        time:   [17.470 µs 17.543 µs 17.618 µs]
                        change: [−0.2566% +0.1415% +0.5619%] (p = 0.52 > 0.05)
                        time:   [269.30 µs 269.99 µs 270.82 µs]
                        change: [+132.43% +133.40% +134.47%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [182.48 µs 183.09 µs 183.74 µs]
                        change: [+91.794% +92.507% +93.259%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [64.444 µs 64.615 µs 64.807 µs]
                        change: [−0.3162% +0.0604% +0.4526%] (p = 0.77 > 0.05)
                        time:   [301.92 µs 302.54 µs 303.09 µs]
                        change: [−0.9015% −0.6580% −0.4169%] (p = 0.00 < 0.05)
                        time:   [289.60 µs 290.93 µs 292.56 µs]
                        change: [−2.4580% +2.0978% +4.9976%] (p = 0.40 > 0.05)
                        time:   [184.16 µs 185.98 µs 188.66 µs]
                        change: [−0.0586% +1.5280% +3.2054%] (p = 0.07 > 0.05)
                        time:   [76.426 µs 76.689 µs 76.970 µs]
                        change: [−1.2098% −0.6834% −0.1595%] (p = 0.02 < 0.05)
                        time:   [1.4139 ms 1.4232 ms 1.4297 ms]
                        change: [+125.18% +127.24% +129.05%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [878.92 µs 882.21 µs 885.01 µs]
                        change: [+83.604% +84.789% +86.025%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [370.06 µs 381.50 µs 390.41 µs]
                        change: [−0.3143% +1.1063% +2.9876%] (p = 0.25 > 0.05)
                        time:   [2.1585 ms 2.1699 ms 2.1870 ms]
                        change: [+0.1908% +1.1404% +2.2509%] (p = 0.04 < 0.05)
                        time:   [3.0570 ms 3.0699 ms 3.0887 ms]
                        change: [+9.8595% +10.951% +12.145%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [2.4532 ms 2.4738 ms 2.4932 ms]
                        change: [−4.7098% −2.6279% −0.3204%] (p = 0.03 < 0.05)
                        time:   [853.60 µs 886.55 µs 909.17 µs]
                        change: [+2.7841% +5.3287% +8.3363%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [14.608 ms 14.773 ms 14.909 ms]
                        change: [+134.50% +136.43% +138.48%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [10.971 ms 11.126 ms 11.316 ms]
                        change: [+109.43% +112.12% +115.08%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [3.6422 ms 3.7146 ms 3.7818 ms]
                        change: [+5.9159% +7.8997% +9.9581%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [11.870 ms 11.976 ms 12.130 ms]
                        change: [+1.3683% +2.7374% +4.1941%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [11.865 ms 11.969 ms 12.066 ms]
                        change: [+0.3397% +1.1092% +1.8380%] (p = 0.01 < 0.05)
                        time:   [44.078 µs 44.160 µs 44.226 µs]
                        change: [+13.041% +13.632% +14.253%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [37.775 µs 37.919 µs 38.032 µs]
                        change: [+1.0477% +1.4201% +1.8209%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [18.018 µs 18.108 µs 18.191 µs]
                        change: [+1.7637% +2.3577% +2.9226%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [229.37 µs 231.20 µs 233.01 µs]
                        change: [+121.52% +126.23% +130.02%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [163.74 µs 164.21 µs 164.76 µs]
                        change: [+85.608% +86.441% +87.444%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [59.818 µs 60.023 µs 60.222 µs]
                        change: [+1.0475% +1.5198% +1.9483%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [242.58 µs 243.47 µs 244.59 µs]
                        change: [+1.4320% +2.0245% +2.6780%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [181.26 µs 183.57 µs 186.26 µs]
                        change: [+12.186% +13.352% +14.510%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [138.41 µs 138.77 µs 139.15 µs]
                        change: [+2.6091% +3.0246% +3.4650%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [47.957 µs 48.225 µs 48.588 µs]
                        change: [+2.7181% +3.4662% +4.1937%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [912.32 µs 922.20 µs 935.81 µs]
                        change: [+164.59% +167.33% +170.52%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [597.79 µs 609.23 µs 618.10 µs]
                        change: [+85.096% +86.897% +88.899%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [257.34 µs 260.37 µs 262.68 µs]
                        change: [+7.1376% +8.0960% +8.9984%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.3524 ms 1.3629 ms 1.3757 ms]
                        change: [+2.6988% +3.4664% +4.3322%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [118.37 µs 118.78 µs 119.14 µs]
                        change: [+11.426% +11.915% +12.371%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [84.146 µs 84.573 µs 84.958 µs]
                        change: [+0.0654% +0.6893% +1.2852%] (p = 0.03 < 0.05)
                        time:   [36.271 µs 36.440 µs 36.610 µs]
                        change: [+0.8423% +1.3866% +1.9558%] (p = 0.00 < 0.05)
                        time:   [592.94 µs 595.16 µs 597.45 µs]
                        change: [+137.53% +139.03% +140.47%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [406.92 µs 408.46 µs 410.10 µs]
                        change: [+98.379% +100.63% +102.79%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [139.28 µs 139.71 µs 140.26 µs]
                        change: [+0.3616% +1.2738% +2.1585%] (p = 0.01 < 0.05)
                        time:   [742.62 µs 745.25 µs 747.46 µs]
                        change: [−1.4343% −0.7786% −0.1532%] (p = 0.02 < 0.05)
                        time:   [384.92 µs 386.36 µs 387.86 µs]
                        change: [+3.8780% +5.9672% +7.9648%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [267.43 µs 269.02 µs 271.47 µs]
                        change: [−4.4390% −2.6120% −0.3656%] (p = 0.02 < 0.05)
                        time:   [117.89 µs 118.19 µs 118.54 µs]
                        change: [−1.5874% −0.9883% −0.4495%] (p = 0.00 < 0.05)
                        time:   [2.1829 ms 2.1921 ms 2.2033 ms]
                        change: [+128.23% +130.47% +132.44%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.3228 ms 1.3313 ms 1.3385 ms]
                        change: [+84.039% +86.139% +88.316%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [468.38 µs 470.15 µs 471.88 µs]
                        change: [−0.1870% +0.6980% +1.5082%] (p = 0.12 > 0.05)
                        time:   [2.6267 ms 2.6616 ms 2.6957 ms]
                        change: [−0.6141% +0.2564% +1.2661%] (p = 0.60 > 0.05)
                        time:   [33.841 ms 34.835 ms 35.385 ms]
                        change: [+0.5523% +3.1038% +5.4778%] (p = 0.03 < 0.05)
                        time:   [32.105 ms 32.608 ms 32.995 ms]
                        change: [−2.3186% −0.5174% +1.2044%] (p = 0.59 > 0.05)
                        time:   [31.264 ms 31.772 ms 32.242 ms]
                        change: [−1.8176% +1.4475% +4.8348%] (p = 0.42 > 0.05)
                        time:   [39.556 ms 39.964 ms 40.489 ms]
                        change: [+15.560% +17.674% +19.724%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [36.617 ms 37.038 ms 37.276 ms]
                        change: [+6.6433% +8.3087% +10.242%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [33.231 ms 33.304 ms 33.425 ms]
                        change: [−1.2270% +0.6467% +2.6530%] (p = 0.55 > 0.05)
                        time:   [37.664 ms 38.518 ms 39.035 ms]
                        change: [−1.4152% +0.2740% +1.8814%] (p = 0.76 > 0.05)
kratu_m1_remedy6/parse  time:   [13.621 µs 13.646 µs 13.677 µs]
                        change: [+0.1656% +0.5681% +0.9830%] (p = 0.01 < 0.05)
                        time:   [75.592 µs 76.065 µs 76.622 µs]
                        change: [−1.2277% −0.3588% +0.3962%] (p = 0.39 > 0.05)
                        time:   [804.71 µs 810.21 µs 815.76 µs]
                        change: [−0.4932% +0.5803% +1.7002%] (p = 0.32 > 0.05)
                        time:   [26.673 µs 26.731 µs 26.797 µs]
                        change: [+0.4022% +0.7690% +1.1310%] (p = 0.00 < 0.05)
                        time:   [5.7764 ms 5.8172 ms 5.8538 ms]
                        change: [+1.6415% +2.6887% +3.7352%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [28.728 µs 28.972 µs 29.216 µs]
                        change: [−2.1977% −1.4662% −0.7725%] (p = 0.00 < 0.05)
                        time:   [95.980 µs 96.329 µs 96.639 µs]
                        change: [−6.3656% −5.0222% −3.8918%] (p = 0.00 < 0.05)
                        Performance has improved.
kratu_m2_remedy2/parse  time:   [15.018 µs 15.066 µs 15.110 µs]
                        change: [−2.7727% −1.9186% −1.1430%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [88.962 µs 89.323 µs 89.685 µs]
                        change: [−1.4919% −0.9592% −0.4826%] (p = 0.00 < 0.05)
                        time:   [1.0449 ms 1.0548 ms 1.0641 ms]
                        change: [−0.0665% +1.1274% +2.3628%] (p = 0.08 > 0.05)
                        time:   [19.149 µs 19.251 µs 19.341 µs]
                        change: [+2.0618% +2.6607% +3.2948%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [61.122 µs 61.272 µs 61.475 µs]
                        change: [+0.3929% +0.8127% +1.2246%] (p = 0.00 < 0.05)
                        time:   [32.517 µs 32.680 µs 32.838 µs]
                        change: [+0.4202% +0.9707% +1.5229%] (p = 0.00 < 0.05)
                        time:   [113.96 µs 115.07 µs 116.27 µs]
                        change: [−3.1172% −1.0906% +0.5664%] (p = 0.29 > 0.05)
kratu_m3_remedy1/parse  time:   [16.896 µs 16.947 µs 16.994 µs]
                        change: [−3.4268% −2.8644% −2.3223%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [85.240 µs 85.799 µs 86.321 µs]
                        change: [−0.6091% +0.0473% +0.7517%] (p = 0.90 > 0.05)
                        time:   [1.0207 ms 1.0253 ms 1.0306 ms]
                        change: [−9.8563% −7.7520% −5.5561%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [22.405 µs 22.483 µs 22.537 µs]
                        change: [−2.5586% −1.8504% −1.1633%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [51.014 µs 51.182 µs 51.365 µs]
                        change: [+1.3772% +1.7766% +2.1773%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [35.954 µs 36.049 µs 36.163 µs]
                        change: [+0.5350% +1.3891% +2.2774%] (p = 0.00 < 0.05)
                        time:   [109.10 µs 109.60 µs 110.11 µs]
                        change: [−2.4402% −1.6903% −0.9690%] (p = 0.00 < 0.05)
                        time:   [13.384 µs 13.414 µs 13.440 µs]
                        change: [−2.1494% −1.5671% −1.0269%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [57.477 µs 57.712 µs 57.937 µs]
                        change: [−0.7028% +0.1536% +0.8841%] (p = 0.71 > 0.05)
                        time:   [805.30 µs 814.59 µs 828.56 µs]
                        change: [+0.9392% +2.7070% +4.6467%] (p = 0.01 < 0.05)
                        time:   [14.990 µs 15.095 µs 15.180 µs]
                        change: [+1.3002% +1.8615% +2.4344%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [43.112 µs 43.310 µs 43.562 µs]
                        change: [+0.5478% +1.4301% +2.2758%] (p = 0.00 < 0.05)
                        time:   [28.552 µs 28.698 µs 28.895 µs]
                        change: [−1.3536% −0.3545% +0.5428%] (p = 0.51 > 0.05)
                        time:   [75.369 µs 75.671 µs 75.947 µs]
                        change: [−2.2970% −1.7871% −1.2697%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [19.500 µs 19.546 µs 19.611 µs]
                        change: [−4.4957% −0.8858% +1.3953%] (p = 0.74 > 0.05)
                        time:   [118.24 µs 118.87 µs 119.46 µs]
                        change: [−4.3862% −3.5173% −2.5789%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [1.0889 ms 1.0958 ms 1.1025 ms]
                        change: [−8.7081% −6.6522% −4.6338%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [20.234 µs 20.372 µs 20.528 µs]
                        change: [+2.0457% +2.9968% +4.0440%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [67.279 µs 67.537 µs 67.815 µs]
                        change: [+1.9297% +2.5299% +3.1547%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [41.738 µs 41.862 µs 42.004 µs]
                        change: [−1.8403% −1.0369% −0.2336%] (p = 0.02 < 0.05)
                        time:   [146.58 µs 147.10 µs 147.60 µs]
                        change: [−1.3386% −0.7713% −0.2110%] (p = 0.01 < 0.05)
```

### `sandbox`

- **Test Command:** `cargo test -p sandbox --features kratu-jit` (PASS)
```text
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s
running 4 tests
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 7.76s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 14 tests
test result: ok. 14 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.86s
running 23 tests
test result: ok. 23 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 38.97s
running 3 tests
test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s
```

- **Benchmark (`cargo bench -p sandbox --features kratu-jit --bench sandbox_games -- --warm-up-time 1 --measurement-time 2 --sample-size 20` — PASS):**
```text
                        time:   [4.5850 ms 4.6941 ms 4.8045 ms]
                        change: [+1.1673% +5.9916% +10.904%] (p = 0.03 < 0.05)
                        Performance has regressed.
                        time:   [2.9506 ms 3.0282 ms 3.0972 ms]
                        change: [−9.2914% −6.5321% −3.8469%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [5.0036 ms 5.0566 ms 5.1150 ms]
                        change: [+60.142% +63.839% +67.981%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [3.1108 ms 3.1412 ms 3.1667 ms]
                        change: [−1.8773% +2.2985% +7.1754%] (p = 0.35 > 0.05)
                        time:   [5.1266 ms 5.1715 ms 5.2018 ms]
                        change: [+24.675% +27.227% +29.983%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [4.7200 ms 4.7828 ms 4.8368 ms]
                        change: [+10.731% +13.468% +16.373%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [17.253 ms 17.420 ms 17.631 ms]
                        change: [+102.26% +105.21% +108.31%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [13.173 ms 13.339 ms 13.531 ms]
                        change: [+79.810% +83.746% +87.877%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [9.5729 ms 9.6734 ms 9.7559 ms]
                        change: [+44.800% +47.477% +50.008%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [4.1078 ms 4.1600 ms 4.2342 ms]
                        change: [+2.8720% +5.5241% +8.4012%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [3.7869 ms 3.8572 ms 3.9245 ms]
                        change: [−5.8953% −3.2068% −0.4688%] (p = 0.05 > 0.05)
                        time:   [3.9256 ms 4.0207 ms 4.0800 ms]
                        change: [−6.9194% −4.2551% −1.4776%] (p = 0.01 < 0.05)
                        Performance has improved.
                        time:   [5.1283 ms 5.1985 ms 5.2676 ms]
                        change: [−3.3728% −0.8670% +1.6979%] (p = 0.54 > 0.05)
                        time:   [4.2878 ms 4.4358 ms 4.5446 ms]
                        change: [−4.3098% −2.1414% −0.1017%] (p = 0.09 > 0.05)
                        time:   [5.3598 ms 5.4453 ms 5.5586 ms]
                        change: [+2.1101% +3.8296% +5.5830%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [3.1061 ms 3.1456 ms 3.1874 ms]
                        change: [−5.3511% −2.9130% −0.6141%] (p = 0.04 < 0.05)
                        time:   [10.390 ms 10.515 ms 10.636 ms]
                        change: [+28.933% +31.169% +33.513%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [327.95 µs 329.29 µs 330.43 µs]
                        change: [−7.5673% −5.5073% −3.4316%] (p = 0.00 < 0.05)
                        Performance has improved.
                        time:   [307.15 µs 317.56 µs 332.19 µs]
                        change: [+20.153% +23.397% +26.285%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [290.60 µs 291.52 µs 292.54 µs]
                        change: [+8.9799% +9.7343% +10.500%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [359.30 µs 363.44 µs 366.22 µs]
                        change: [+2.9030% +4.3831% +5.8176%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [352.25 µs 355.31 µs 358.15 µs]
                        change: [+4.6756% +5.9002% +7.0472%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [344.84 µs 347.07 µs 349.18 µs]
                        change: [+0.2200% +0.9576% +1.6992%] (p = 0.01 < 0.05)
                        time:   [269.52 µs 276.56 µs 287.79 µs]
                        change: [−0.3299% +1.3651% +3.3152%] (p = 0.17 > 0.05)
                        time:   [294.78 µs 296.24 µs 297.43 µs]
                        change: [+0.4377% +1.1587% +1.9118%] (p = 0.00 < 0.05)
                        time:   [368.74 µs 369.96 µs 371.07 µs]
                        change: [+0.0937% +0.7147% +1.3105%] (p = 0.03 < 0.05)
                        time:   [267.41 µs 269.03 µs 271.19 µs]
                        change: [+2.1619% +3.2417% +4.4535%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [276.12 µs 292.36 µs 320.58 µs]
                        change: [−1.0681% +2.0227% +7.6183%] (p = 0.43 > 0.05)
                        time:   [1.0863 ms 1.0920 ms 1.0987 ms]
                        change: [+1.4369% +1.9754% +2.4790%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.0691 ms 1.0773 ms 1.0863 ms]
                        change: [+0.2161% +0.9478% +1.6309%] (p = 0.01 < 0.05)
                        time:   [1.0874 ms 1.0924 ms 1.0975 ms]
                        change: [+0.2498% +0.8535% +1.4358%] (p = 0.01 < 0.05)
                        time:   [1.3522 ms 1.3574 ms 1.3633 ms]
                        change: [+1.6433% +2.2635% +2.8896%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.0308 ms 1.0354 ms 1.0390 ms]
                        change: [−1.0288% −0.4259% +0.1594%] (p = 0.17 > 0.05)
                        time:   [1.0967 ms 1.1048 ms 1.1129 ms]
                        change: [+3.1751% +3.8122% +4.4412%] (p = 0.00 < 0.05)
                        Performance has regressed.
                        time:   [1.5732 ms 1.5808 ms 1.5882 ms]
                        change: [−0.4648% +0.4342% +1.1984%] (p = 0.34 > 0.05)
```

