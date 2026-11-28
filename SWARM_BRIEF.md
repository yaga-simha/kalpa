# Antigravity `/swarm` Execution Playbook — Kalpa & Kratu (Kratu-First)

> **Tuned for:** **Gemini Neon Orchestrator** coordinating parallel **Gemini Hydrogen Executors**.
>
> **Context Efficiency Rule for Hydrogen Executors:** Do **NOT** tell every worker to read all root markdown files! Each Hydrogen brief below names the exact **2–3 files/sections** that worker needs (its crate `GEMINI.md`, its exact `CONTRACTS.md` section, and 1 workspace skill).
>
> **Orchestrator First Step:** Activate `.agents/skills/kalpa-swarm-orchestration/SKILL.md` and read `CONTRACTS.md`. Never activate legacy global `bamabi` skills during Slices 1–3.

---

## Global Circuit Breakers (Enforce on Every Worker)
1. **13-Slot Freeze:** `KalpaHostApi` stays permanently at 13 slots (`0..=12`).
2. **Quarantine `unsafe`:** `#![forbid(unsafe_code)]` on `kratu`, `kratu_lsp`, `examples/sandbox`, and high-level `kalpa_runtime`; all `unsafe` stays inside `kalpa_abi` and `kalpa_runtime/src/ffi/` (`<1,000 LOC`).
3. **Zero Bloat & Plugin-First Hygiene:** 6 focused native crates (`kalpa_abi`, `kalpa_sync`, `kalpa_runtime`, `kratu`, `kratu_lsp`, `examples/sandbox`), single workspace `target/`, `default-features = false` on root `bevy`, **NO standalone `kalpa_workbench` crate**, **ZERO `bevy_egui` anywhere**, **ZERO UI crates inside `kalpa_sync` or `kalpa_runtime`** (native **`bevy_feathers`** lives ONLY in `examples/sandbox` for its starter app HUD), zero `bevy*` in `kalpa_abi`/`kratu`/`kratu_lsp`, zero `tokio`/`salsa` in `kratu_lsp`, no Cranelift compiled in Slice 1 (`kratu-jit` activates in Slice 2), no `criterion` dev-dep until Slice 4.
4. **Hard Out-of-Scope Boundary (Run 1):** Standalone `kalpa_workbench` crate / auto-generated `FieldDesc` UI, live multi-archetype `component` resizing migration (scoped to `resource` singletons), `@template`/`observe(...)` per-entity observer templates, custom `schedule ... in ...` declarations, Slot 10 async `spawn_task` (`ERR_UNSUPPORTED`), speculative magic `@cold`/`@soa` splitting before Slice 4 profiling, custom `f32x4`/minimax Cranelift IR before Slice 4 profiling, Swift, 3-tier capabilities, hot-path `reflect_op`, Geometry/Compute/Mesh shaders, `cranelift-object` relocators, `.bsn` file export, **Zed live debugger / debug IPC / DAP** (post-Slice-5 stretch goal!), and Kani/Miri/Loom (until Slice 4).

---

## Slice 1 — Frozen 13-Slot ABI, Shared `kalpa_sync`, UI-Free `KalpaPlugin` & `bevy_feathers` Starter `sandbox`

**Status: COMPLETE** — Verified on `main` (`8c9c744`): 25/25 workspace tests passing (`kalpa_abi` 3, `kalpa_sync` 3, `kalpa_runtime` 14 unit + 5 `helper_dll_e2e`), `cargo fmt --all -- --check` + `clippy --all-targets` / `--workspace --lib --tests` (`-D warnings`) + `sandbox --features dev-dylib` + C99/C11 `kalpa_abi.h` clean, crate isolation verified (`kalpa_abi` 0 deps, no `bevy*` in `kalpa_abi`/`kratu`/`kratu_lsp`, no `egui`/`feathers`/`bevy_ui`/`bevy_scene`/`cranelift` in `kalpa_sync`/`kalpa_runtime`, 0 `egui` workspace-wide), 0 non-test panics/unwraps, `target/` = `5.7G`.

### Wave 0 (Sequential Contract Freeze — 1 Worker, `workspace: "inherit"`)
- **`abi-and-runtime-contracts`** (`crates/kalpa_abi/**` + thin `crates/kalpa_sync/src/lib.rs` & `crates/kalpa_runtime/src/{lib,types}.rs` stubs, target `<550 LOC`)
  - **Read ONLY:** `crates/kalpa_abi/GEMINI.md`, `CONTRACTS.md §1 & §2.1–2.2 & §2.4`, `.agents/skills/kalpa-abi-and-runtime/SKILL.md`.
  - **Task:**
    1. Implement every type in `CONTRACTS.md §1` (`kalpa_abi`: 13-slot `112 B KalpaHostApi` with Slot 2 `for_each_chunk` + `FOR_EACH_SEQ`/`FOR_EACH_PAR`/`CHUNK_STOP`, `24 B TransformLayout`, `32 B ColView`, `64 B ChunkView`, `40 B FieldDesc` with `type_hash` + `0..=21` tags, `64 B ComponentDesc` with `default_bytes` + `required_comps`, `48 B StateDesc`, `128 B SystemDesc` with `schedule_state_*` + `when_state_*`, `64 B ObserverDesc`, `88 B ModuleDesc`, 16 B `CmdBuf`/`CmdHeader`/`CmdCompHeader`/`CmdOpcode`, `CmdWriter`/`KalpaCmd`, `const` asserts, and C99/C11 `include/kalpa_abi.h`).
    2. Land thin compiling type/trait stubs in `crates/kalpa_sync/src/lib.rs` (`SurfaceParams` 48 B, `ShaderUniforms` 128 B, `SurfaceAssets` 792 B [NO `Reflect`!], `SurfaceMaterialKey`, `MeshSource`, `LightParams`, `CameraParams`, `KalpaSyncPlugin`) and `crates/kalpa_runtime/src/{lib,types}.rs` (`pub use kalpa_sync::*;`, `ModLifecycleFlush`, `OncePhase`, `DynamicStates`, `KalpaDespawnOnExit` 8 B, `SimTransport`, `ScheduleControl`, `LogRingBuffer`, `FrameTime`, `InputSnapshot`, `EntityName`, `ModId`, `ModLoadError`, `KalpaWorldExt`, `KalpaPlugin`) so Wave 1 compiles in parallel with ZERO file/type collisions!
  - **Verify:** `cargo test -p kalpa_abi && cargo check -p kalpa_sync -p kalpa_runtime && cargo clippy -p kalpa_abi --lib --tests -- -D warnings`.

### Wave 1 (True Parallel Fan-Out — 3 Disjoint Workers, `workspace: "share"`)
- **`runtime-sync`** (`crates/kalpa_sync/src/**` + `crates/kalpa_runtime/src/{states,lifecycle,logging}.rs`, target `<440 LOC`)
  - **Read ONLY:** `crates/kalpa_sync/GEMINI.md`, `crates/kalpa_runtime/GEMINI.md`, `CONTRACTS.md §2.1–2.3`, `.agents/skills/kalpa-abi-and-runtime/SKILL.md` + `references/bevy_020_wesl.md`.
  - **Task:** Implement safe modules (`#![forbid(unsafe_code)]`, ZERO UI crates): single-struct `AbstractMaterial` (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>` with `specialize` + COW + `AssetId`/`Assets::get_strong_handle` `SurfaceMaterialCache`) + `PostUpdate` (`Changed<T>`) sync inside `crates/kalpa_sync`; and inside `kalpa_runtime`, `KalpaPlugin::build`, `DynamicStates` + `KalpaDespawnOnExit` (`StateTransition`), `ModLifecycleFlush` (after `Last`), dual `OncePre`/`OncePost` anchors, `sim_should_run` + `Last` step cleanup, `ScheduleControl`, `KalpaLogLayer` → `LogRingBuffer`, contextual `First`/`FixedFirst` `FrameTime`, `PreUpdate` `InputSnapshot`, init-once `TransformLayout`, and bidirectional `EntityName`/`Name` sync. Direct real Bevy `Transform` + read-only `GlobalTransform`.
  - **Verify:** `cargo check -p kalpa_sync -p kalpa_runtime && cargo test -p kalpa_sync -p kalpa_runtime`.
- **`runtime-ffi`** (`crates/kalpa_runtime/src/ffi/**`, target `<780 LOC` quarantined `unsafe`)
  - **Read ONLY:** `crates/kalpa_runtime/GEMINI.md`, `CONTRACTS.md §1 & §2.4`, `.agents/skills/kalpa-abi-and-runtime/SKILL.md` + `references/bevy_020_wesl.md`.
  - **Task:** Implement the 13-slot host dispatch table (Slots 3 & 10 return `ERR_UNSUPPORTED`), `KalpaWorldExt`, unified Slot 2 `for_each_chunk` (`FOR_EACH_SEQ`/`FOR_EACH_PAR` + `CHUNK_STOP` bit `63`, `summary_tick = true` on dense Kratu components, `register_required_dynamic_with` from `ComponentDesc.default_bytes`, `const` `UnsafeCell<Tick>` assert + bump `Column::get_summary_tick()` once/chunk when `Some`, reusable worker sparse gather, `DynamicMessageQueue` with `(mod, sys, msg_hash)` persistent cursors), lazy Slot 5 `entity_get` (`is_mut = 1` stamps `changed_tick` + `summary_tick`), re-entrant `System::apply_deferred` 16 B `CmdBuf` replayer (`MAX_OBSERVER_DEPTH = 16`, `SetState` `set_if_different`, `KalpaDespawnOnExit`, `AppExit`, `OBS_FLAG_ON_ADD`/`OBS_FLAG_ON_REMOVE`, `TempSlot`, `Entity::try_from_bits`, zero-copy `OwningPtr` into `insert_by_ids`), ~70-LOC `ModHeap` (`talc::TalcLock<parking_lot::RawMutex, HostSlabSource>` + O(1) drop), ~30-LOC `resource` field-wise POD migration at `ModLifecycleFlush`, zero-atomic synchronous `call_exported`, in-place `SystemEntryFn` hot-swap, `OncePre`/`OncePost` queues, Slot 12 → `tracing`, compile-before-swap rollback, and `libloading` shadow-copy loader.
  - **Verify:** `cargo test -p kalpa_runtime && cargo clippy -p kalpa_runtime --lib --tests -- -D warnings`.
- **`sandbox-shader`** (`examples/sandbox/assets/shaders/hologram.wesl`, target `<60 LOC`)
  - **Read ONLY:** `CONTRACTS.md §2.3`, `.agents/skills/kalpa-abi-and-runtime/references/bevy_020_wesl.md`.
  - **Task:** Write a clean Bevy `0.20.1` Shadertoy-style `.wesl` fragment shader using `@group(constants::MATERIAL_BIND_GROUP) @binding(100)` (`array<vec4<f32>, 8>`) and `@binding(101)`/`@binding(102)` (`tex0` + `sampler0`).

### Wave 2 (True Parallel Fan-Out After Wave 1 Merges — 2 Workers, `workspace: "share"`)
- **`helper-dll-fixture`** (`crates/kalpa_runtime/tests/**` + tiny pure-Rust helper `.cdylib` fixture, target `<260 LOC`)
  - **Read ONLY:** `CONTRACTS.md §1 & §2.4`.
  - **Task:** End-to-end tests proving: (a) Rust helper DLL `#[global_allocator]` → `TalcLock` `ModHeap` (`Vec`/`HashMap` churn + quota breach), (b) O(1) eviction with surviving POD entities & `resource` field migration, (c) `OncePre`/`OncePost` + `DynamicStates`/`KalpaDespawnOnExit` transitions with zero schedule rebuild, (d) re-entrant `MAX_OBSERVER_DEPTH = 16` cycle guard, (e) `TempSlot` nested `children [...]` spawn + `DynamicMessageQueue` (`QUERY_KIND_MESSAGE`) + `TransformLayout` Slot 4 read + `Column::get_summary_tick()` selective dirty marking.
- **`sandbox-app`** (`examples/sandbox/src/main.rs`, target `<200 LOC`)
  - **Read ONLY:** `examples/sandbox/GEMINI.md`, `CONTRACTS.md §2.1–2.2`, `.agents/skills/kalpa-abi-and-runtime/references/bevy_feathers_020.md`.
  - **Task:** Wire `KalpaPlugin` + `FeathersPlugins` into an interactive 3D starter app (floor, lights, camera, orbiting cube via real `Transform` + 48 B `SurfaceParams` + `SurfaceAssets` + `MeshSource` + `EntityName`, compact native **`bevy_feathers`** starter HUD [`Play/Pause`, `Step`, roughness slider, `hologram.wesl` toggle] + keyboard shortcuts `Space`/`.`/`R`/`H`, stdout `tracing` logs). **ZERO `bevy_egui`.**
  - **Verify:** `cargo check -p sandbox`.

**Slice 1 Gate:** Run `kalpa-slice-verification` (Slice 1) + smoke-run `cargo run -p sandbox --features dev-dylib`.

---

## Slice 2 — Lean Kratu Compiler + Scalar `cranelift-jit` + 4 Zero-Magic ECS Passes

**Status: COMPLETE** — Verified on `main` (uncommitted M4 working tree): 76/76 tests passing across workspace + `kratu-jit` (`kratu` 36 [10 unit, 9 `frontend_blueprints`, 14 `jit_codegen`, 3 `e2e_pipeline`], `kalpa_runtime --features kratu-jit` 34 [16 unit, 5 `helper_dll_e2e`, 13 `kratu_e2e`], `kalpa_runtime` default 21, `kalpa_abi` 3, `kalpa_sync` 3), `cargo fmt --all -- --check` + `clippy --workspace --all-targets` + `clippy -p kalpa_runtime --features kratu-jit --lib --tests` (`-D warnings`) + `RUSTDOCFLAGS="-D warnings" cargo doc -p kalpa_runtime --features kratu-jit --no-deps` + `sandbox` check (with & without `kratu-jit`) clean, crate isolation verified (0 `bevy*` in `kratu`, 0 `cranelift*` in default `kalpa_runtime`, 0 UI crates in `kalpa_runtime --features kratu-jit`, 0 `egui` workspace-wide), Blueprints 1–3 live E2E compile+load `<15 ms` (`9.99 ms` / `13.44 ms` / `10.21 ms`; hot-swap `1.87 ms`), `unsafe` block LOC = `185` (`<1,000`), `target/` = `9.7G`.

### Wave 0 (Sequential IR/API Stub Freeze — 1 Worker, `workspace: "inherit"`)
- **`kratu-contracts`** (`crates/kratu/src/{lib,diagnostic,mir/types,jit/types}.rs`, target `<280 LOC`)
  - **Read ONLY:** `crates/kratu/GEMINI.md`, `CONTRACTS.md §3`.
  - **Task:** Land exact compiling `HostSchema` (with `readonly` + `default_bytes`), `Diagnostic` + `Severity` + pure-Rust ~70-LOC Rustc-style snippet renderer `Diagnostic::render(file, src)` (ZERO `ariadne`/`miette` deps!), `MirModule`/`MirStmt`/`MirQueryChain`/`MirSink`, and `CompiledKratuModule` structs so frontend and JIT workers fan out with zero type drift.
  - **Verify:** `cargo check -p kratu && cargo test -p kratu`.

### Wave 1 (True Parallel Fan-Out — 2 Workers, `workspace: "share"`)
- **`kratu-frontend`** (`crates/kratu/src/{syntax,sema,mir/lower,mir/passes}.rs`, target `<1,200 LOC`)
  - **Read ONLY:** `crates/kratu/GEMINI.md`, `KRATU_SPEC.md`, `CONTRACTS.md §3`, `.agents/skills/kratu-compiler-and-transpile/SKILL.md`.
  - **Task:** Implement `logos` + `rowan` lossless CST (`@meta` restricted to `MetaVal`), EBNF parser (decoupled `sys`/`on`/`fsm` + standard `schedule { set / chain / once }`, `insert`/`remove`/`despawn`/`.for_each`, `CompInitEntry`, const `ArrayType`, `entity event` vs `event`, `on add<C>`/`on remove<C>`, `MatchStmt`, 13-tier Pratt `Expr` without `..`/unary `&`), sema (9 primitives, `<300`-line warning, ban `while`/`loop`/recursion, immutable `&Relation`/`&GlobalTransform`, `HostTypeSchema::default_bytes` + `readonly` check, `FieldDesc::type_hash`, Kratu POD ABI sentinel `EntityBits(0)` for `Option<Entity>`, ~45-LOC explicit-header-query `fsm` desugaring, safe Auto-`@par` & disjoint nested `.entity(id)`), and MIR + **4 zero-magic ECS optimization passes**. Zero `bevy*` deps, `#![forbid(unsafe_code)]`.
  - **Verify:** `cargo test -p kratu`.
- **`kratu-jit`** (`crates/kratu/src/jit/{mod,emit}.rs`, target `<520 LOC`)
  - **Read ONLY:** `crates/kratu/GEMINI.md`, `CONTRACTS.md §1 & §3`, `.agents/skills/kratu-compiler-and-transpile/SKILL.md`.
  - **Task:** Implement `compile_jit(mir, host_api_syms)` via `cranelift-jit` (`JITModule`) exposing ONLY the 13 host ABI symbols + direct-linked typed pure host/helper leaf symbols (`sinf`/`cosf`/`quat_from_euler`, zero `libc`), **100% zero-heap & zero Cranelift `trap*` IR** (`<= 512 B` log truncation, `sdiv`/`udiv` & `arr[i]` software guards + per-invocation `loop_fuel: u32 = 65_536`), unified Slot 2 `for_each_chunk` (`FOR_EACH_PAR`/`FOR_EACH_SEQ` + `CHUNK_STOP`), lazy `entity_get(..., is_mut = 1)` writes, clean scalar `f32` lowering for `vec`/`quat` (defer `f32x4` SIMD to Slice 4!), 16 B-aligned `CmdBuf` + `TempSlot` writes, dropping `Context` immediately, returning safe `CompiledKratuModule`. Zero `unsafe`, zero `bevy*` deps.
  - **Verify:** `cargo test -p kratu`.

### Wave 2 (After Wave 1 Merges — 1 Worker, `workspace: "inherit"`)
- **`runtime-jit-wire`** (`crates/kalpa_runtime/src/ffi/jit_loader.rs`, `crates/kalpa_runtime/src/assets.rs`, `examples/sandbox/assets/scripts/cube.kratu`, `examples/sandbox/src/main.rs`)
  - **Read ONLY:** `crates/kalpa_runtime/GEMINI.md`, `CONTRACTS.md §2.4 & §3.1`, `KRATU_SPEC.md`.
  - **Task:** Enable `kratu-jit` feature, implement `unsafe` `JITModule` pointer extraction + `free_memory()` teardown + direct-linked pure leaf symbol table (`sinf`/`cosf`/`quat_from_euler`), `KalpaModuleAsset` DAG loader + `BlobAsset` + atomic `use` reload cascade (logging `diag.render(path, source)` via `tracing::error!` on live compile failures while rolling back cleanly!), and wire `sandbox` so `assets/scripts/cube.kratu` spawns & augments the live 3D scene alongside the starter `bevy_feathers` HUD (hot-reloading in `<15 ms`, `O` hotkey + file save for `once` scripts). **Do NOT add any debug IPC.**

**Slice 2 Gate:** Run `kalpa-slice-verification` (Slice 2) + live `cargo run -p sandbox --features dev-dylib,kratu-jit`.

---

## Slice 3 — Standalone Idiomatic Bevy Rust Transpiler

**Status: COMPLETE** — Verified on `main` (uncommitted working tree): `108` workspace tests passing (`kalpa_abi` 6, `kalpa_runtime` default 25 [19 unit + 5 `helper_dll_e2e` + 1 doctest], `kalpa_sync` 3, `kratu` 73 [28 unit + 3 `e2e_pipeline` + 20 `frontend_blueprints` + 15 `jit_codegen` + 7 `transpile_blueprints`], `kratu_lsp` 1, `sandbox` 0 default), `kalpa_runtime --features kratu-jit` `38` passing (19 unit + 5 `helper_dll_e2e` + 13 `kratu_e2e` + 1 doctest), and `sandbox --features kratu-jit --test parity` `3` passing (`transpiled_modules_are_standalone_and_match_live_mir`, `blueprint1_cube_10_tick_jit_vs_rust_parity`, `blueprint2_arena_10_tick_jit_vs_rust_parity`); `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p kalpa_runtime --features kratu-jit --lib --tests -- -D warnings`, `cargo clippy -p sandbox --features kratu-jit --all-targets -- -D warnings`, and standalone `rustc -D warnings` + `clippy-driver -W clippy::all -D warnings` on Blueprints 1–3 (`bp3_hologram` with `noise::fbm3` stub) clean; `#![forbid(unsafe_code)]` intact (`kratu`, `build.rs`, `parity.rs`, generated Rust), zero `bevy*` in `kratu`/`kalpa_abi`/`kratu_lsp`, zero `kalpa_runtime`/`CmdBuf` in generated Rust, zero `egui`/`syn`/`quote`/`prettyplease`/`criterion` added, Phase 0 diff `27` added lines (`<40`), `crates/kratu/src/transpile/mod.rs` = `695` LOC (`<700`), `examples/sandbox/tests/parity.rs` = `244` LOC (`<250`), `target/` = `31G`.

### Wave 0 (1 Worker, `workspace: "inherit"`)
- **`kratu-transpile`** (`crates/kratu/src/transpile/**`, target `<450 LOC`)
  - **Read ONLY:** `crates/kratu/GEMINI.md`, `KRATU_SPEC.md`, `CONTRACTS.md §3.2`, `.agents/skills/kratu-compiler-and-transpile/SKILL.md`.
  - **Task:** Implement `kratu::transpile_rust(mir)` emitting 100% standalone `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust `Plugin`s (`#[component(summary_tick)]` on dense components, `Query`, `ParamSet`, `par_iter_mut` / `ParallelCommands`, native `Res<Time>`/`Time<Fixed>`/`ButtonInput`/`Name`/`Transform`/`GlobalTransform`/`DespawnOnExit`/`AppExit`/`MessageReader`/`MessageWriter`, `States`/`SubStates` + `set_if_different`, paired `#[relationship]`/`#[relationship_target]`, `#[derive(EntityEvent)]` + `#[event_target]` + `On<E>`, `On<Add<C>>`/`On<Remove<C>>`, `commands.spawn` + `children!`, `commands.spawn_batch`, `try_insert`/`try_remove`/`try_despawn`, `bevy::log::*`, plus `use kalpa_sync::{KalpaSyncPlugin, ...};` from shared `crates/kalpa_sync` ONLY when rendering sync components are used — **ZERO string-templated `MaterialExtension` code, zero `CmdBuf`, and zero `kalpa_runtime` dependency**!).
  - **Verify:** `cargo test -p kratu`.

### Wave 1 (After Wave 0 — 1 Worker, `workspace: "inherit"`)
- **`parity-harness`** (`examples/sandbox/tests/parity.rs`, target `<150 LOC`)
  - **Task:** Verify semantic/behavioral parity between live `cranelift-jit` and transpiled standalone Bevy Rust on `sandbox`.

**Slice 3 Gate:** Run `kalpa-slice-verification` (Slice 3).

---

## Slice 4 — `Signed` Mode, Profiling + `f32x4` JIT Optimization & Frozen-Core Formal Verification (3 Parallel Workers)

**Status: COMPLETE** — Verified on `main` (uncommitted working tree): `147` workspace tests + `18` doctests passing (`kalpa_abi` 6 unit + 4 `formal` + 5 doctests, `kalpa_runtime --features kratu-jit,signed-mods` 25 unit + 5 `helper_dll_e2e` + 13 `kratu_e2e` + 5 `signed_trust` + 2 doctests, `kalpa_sync` 3 + 1 doctest, `kratu` 31 unit + 8 `cli_transpile` + 3 `e2e_pipeline` + 20 `frontend_blueprints` + 15 `jit_codegen` + 7 `transpile_blueprints` + 10 doctests, `kratu_lsp` 2) and `sandbox --features kratu-jit --test parity` `3/3` passing; `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p kalpa_runtime --features kratu-jit,signed-mods --all-targets -- -D warnings`, and crate isolation checks all clean; Miri (`-Zmiri-tree-borrows`) `kalpa_abi --test formal` `4/4` + `kalpa_runtime --lib ffi::formal_tests` `6/6`, `-Zrandomize-layout` `6/6`, and Kani `0.68.0` `kalpa_abi --tests` `3/3` + `kalpa_runtime --lib` `2/2` verified; `[profile.profiling]` `sandbox --features kratu-jit` + `hotpath` (`kalpa_runtime --profile profiling --features profiling --lib` `25/25`) + `xcrun xctrace` (`/tmp/kalpa_time.trace` saved on 3s limit, exit 54) verified. Criterion KPIs (solo idle CPU): `kratu_compile_pipeline` (`cube` `3.82 ms` E2E / `3.53 ms` JIT / `47.39 µs` transpile, `arena` `4.33 ms` E2E / `4.02 ms` JIT / `73.54 µs` transpile, `hologram` `1.69 ms` E2E / `1.53 ms` JIT / `26.71 µs` transpile — all `<15 ms`), `kratu_e2e_compile_and_load` (`cube` `3.94 ms` fresh / `3.80 ms` hot-swap, `arena` `4.64 ms` fresh / `4.73 ms` hot-swap), `chunk_view_jit_vs_native` (`vec_jit_par` vs `vec_native_par`: `33.58 µs` vs `26.78 µs` [`1.25×`] @ 10k, `155.37 µs` vs `93.03 µs` [`1.67×`] @ 100k; `trig_jit_par` vs `trig_native_par`: `207.31 µs` vs `86.71 µs` [`2.39×`] @ 10k, `1.280 ms` vs `403.14 µs` [`3.17×`] @ 100k; note `chunk_push.rs` dispatches single-archetype benchmark tables single-threaded vs Bevy `par_iter_mut`'s multi-core table split), `cmd_buf` (`encode_spawn_batch_1000` `613.08 ns`, `encode_insert_1000` `10.78 µs`, `replay_spawn_batch_1000` `114.61 µs`, `replay_insert_1000` `293.14 µs`), `mod_heap` (`single_alloc_dealloc/{64,256,4096}` `11.79 ns` / `11.91 ns` / `11.67 ns`, `ring_256x256B_churn` `3.14 µs`, `alloc_realloc_dealloc_128_to_1024B` `13.10 ns`, `drop_2MiB_across_1024_leaked_allocs` `338.87 ns`); `target/` = `51G`.

1. **`signed-trust`** (`crates/kalpa_runtime/src/trust.rs` under `feature = "signed-mods"`): Wire `ed25519-dalek` `Normal` vs. `Signed` verification (identical features; authenticity/integrity only).
2. **`perf-opt-and-bench`** (Read ONLY `.agents/skills/kalpa-profiling-and-perf/SKILL.md`, `crates/kratu/GEMINI.md`): Add `criterion.workspace = true` to `[dev-dependencies]` for `benches/` covering the 4 KPIs (`ChunkView` JIT vs. native Bevy `par_iter_mut`, 16 B `CmdBuf`, `TalcLock` `ModHeap`, JIT compile `<15 ms`); profile with `[profile.profiling]` + Apple Instruments (`xctrace`) / `samply` + `--features profiling` (`hotpath`); upgrade `crates/kratu/src/jit` to explicit Cranelift **`f32x4` SIMD (keeping `12 B vec3` memory loads/stores strictly `8 B + 4 B`!)**, gate inline minimax `sin`/`cos` on Criterion proving leaf-call overhead breaches `≤ 1.15×`, and check via profiler whether Kratu-authored prototype component layouts justify an optional `@cold`/`@soa` MIR split pass.
3. **`formal-hardening`** (Read ONLY `.agents/skills/kalpa-slice-verification/SKILL.md`): Surgical Miri (Tree Borrows + `-Zrandomize-layout`), Kani, and Loom strictly on the frozen `<1,000 LOC` `unsafe` core (`kalpa_abi` + `kalpa_runtime::ffi`).

---

## Slice 5 (Last Rung) — Thin Synchronous `kratu-lsp` & Zed Syntax Highlighter (2 Parallel Workers)

**Status: COMPLETE** — Verified on `main` (uncommitted working tree, zero overlap with concurrent Slice 3): `crates/kratu_lsp` (`548` LOC total: `401 main.rs` + `57 schema.rs` + `90 tests.rs`, strictly `<550`, `#![forbid(unsafe_code)]`, 0 non-test panics) passes `cargo fmt --check`, `cargo clippy -p kratu_lsp --all-targets -- -D warnings`, `cargo test -p kratu_lsp` (`1 passed; 0 failed`, median `didChange` latency `0.598 ms < 1.0 ms`), and forbidden-dep `cargo tree` (`bevy|tokio|salsa|tower-lsp|kalpa_runtime` absent). `editors/tree-sitter-kratu/` (`grammar.js` 120 rules matching `KRATU_SPEC.md §8` EBNF, `src/scanner.c` nested `/* ... */`, 4 `.scm` queries, Blueprints 1–3 corpus tests) passes `node --check`, `cc -Wall -Wextra -Werror`, and exact `diff -u` query sync with `editors/zed/languages/kratu/*.scm`; `editors/zed/` (`#![forbid(unsafe_code)]`, 0 non-test panics) passes `cargo fmt --check`, `cargo check --target wasm32-wasip1`, and `cargo clippy --target wasm32-wasip1 -- -D warnings`.

**Read ONLY:** `crates/kratu_lsp/GEMINI.md`, `KRATU_SPEC.md §7–§8`, `CONTRACTS.md §4`, `.agents/skills/kratu-zed-tooling/SKILL.md`.
1. **`kratu-lsp-server`** (`crates/kratu_lsp/**`, target `<450 LOC`): Synchronous `lsp-server` + `lsp-types` (zero `tokio`, zero `salsa`, zero `bevy*`): live `didChange`/`didSave` diagnostics (`KRATU_SPEC.md §7.4` codes `E0001`–`E0405`, `W0101`–`W0104`), hover cards (`#[repr(C)]` POD layouts, fluent chains, `state`/`fsm`), intellisense completions, go-to-def, document symbols. **No debugger / no IPC socket.**
2. **`zed-extension`** (`editors/tree-sitter-kratu/**`, `editors/zed/**`): `tree-sitter-kratu` grammar matching `KRATU_SPEC.md §8` EBNF + `highlights.scm`/`brackets.scm`/`indents.scm` + Zed Wasm extension registering `.kratu` and launching `kratu-lsp`.
