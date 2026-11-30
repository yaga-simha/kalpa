# Kalpa & Kratu Builder's Learning Path

Welcome! If you are reading this codebase for the first time, **do not start by opening a 1,400-line Cranelift emitter or Bevy FFI replay loop**. Instead, read Kalpa from the **narrow waist outward**, following the dependency graph so every new layer clicks cleanly onto the layer below it.

```text
  1. kalpa_abi      (0 deps, #![no_std])       ──► The frozen binary contract
     │
     ▼
  2. kalpa_sync     (kalpa_abi + bevy)         ──► How POD components become 3D PBR/WESL renders
     │
     ▼
  3. kalpa_runtime  (host Bevy plugin + ffi/)  ──► How schedules, ModHeap & CmdBuf execute guests
     │
     ▼
  4. kratu          (0 Bevy deps)              ──► Lexer -> CST -> Sema -> MIR -> JIT & Rust transpile
     │
     ▼
  5. examples/sandbox                          ──► Everything running together in 3D + bevy_feathers
     │
     ▼
  6. kratu_lsp & editors/                      ──► Tree-sitter grammar, Zed Wasm ext & stdio LSP
```

---

## 1. The Frozen Narrow Waist (`crates/kalpa_abi`)

### Intent

Understand the **only** binary contract shared between the Bevy host (`kalpa_runtime`) and guest code (Cranelift JIT or native `.cdylib` helpers). Everything else in the workspace either **produces** or **consumes** these wire structs.

### Exact Reading Order

1. [`crates/kalpa_abi/Cargo.toml`](../crates/kalpa_abi/Cargo.toml) — Notice `#![no_std]` and zero external dependencies.
2. [`crates/kalpa_abi/src/lib.rs`](../crates/kalpa_abi/src/lib.rs) — Read the module doc, opaque context markers (`LoadCtx`, `HostCtx`, `SysCtx`, `ModCtx`), `InlineStr<N>`, `TransformLayout`, `ColView` (`32 B`), `ChunkView` (`64 B`), `ComponentDesc` (`64 B`), `SystemDesc` (`128 B`), `ModuleDesc` (`88 B`), and `KalpaHostApi` (`112 B`, slots `0..=12`).
3. [`crates/kalpa_abi/src/cmd.rs`](../crates/kalpa_abi/src/cmd.rs) — Read `CmdHeader` (`16 B`), `CmdCompHeader` (`16 B`), `CmdOpcode` (`1..=14`), `EntityTarget` (`Root`, `Existing`, `Temp`), `KalpaCmd`, and `CmdWriter`.
4. [`crates/kalpa_abi/include/kalpa_abi.h`](../crates/kalpa_abi/include/kalpa_abi.h) — Skim the C99/C11 mirror and note why `struct Transform` is intentionally omitted (Bevy's `Transform` is `#[repr(Rust)]`).

### Checkpoints Before Moving On

- Why does `ChunkCallbackFn` return a `u64` instead of `void`? *(Bits `0..=62` mark dirty columns for `Column::get_summary_tick()`, bit `63` is `CHUNK_STOP`.)*
- Why must every `CmdBuf` record and component payload start on a `16`-byte boundary? *(Zero-copy `OwningPtr` replay into Bevy's `EntityWorldMut::insert_by_ids`.)*

---

## 2. Shared Hot/Cold Render Sync (`crates/kalpa_sync`)

### Intent

See how plain POD components (`SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`) turn into Bevy `0.20.1` meshes, lights, cameras, and live `.wesl` materials without putting UI crates or `&mut Assets<T>` locks into `Update`/`FixedUpdate`.

### Exact Reading Order

1. [`crates/kalpa_sync/Cargo.toml`](../crates/kalpa_sync/Cargo.toml) — Confirm `#![forbid(unsafe_code)]`, zero UI dependencies, and zero runtime/JIT dependencies so *both* `kalpa_runtime` and graduated standalone Rust plugins can import it.
2. [`crates/kalpa_sync/src/lib.rs`](../crates/kalpa_sync/src/lib.rs) — Read the hot/cold split (`48 B` `SurfaceParams` vs. `128 B` `ShaderUniforms` vs. `792 B` `SurfaceAssets`), `SurfaceMaterialKey` (`-0.0` → `+0.0` normalization), and `KalpaSyncPlugin`.
3. [`crates/kalpa_sync/src/material.rs`](../crates/kalpa_sync/src/material.rs) — Study `AbstractMaterial` (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>`), `@binding(100..=108)`, weak shader handle caching (`KalpaShaderKey`), and `SurfaceMaterialCache` (`AssetId` + `Assets::get_strong_handle`).
4. [`crates/kalpa_sync/src/sync.rs`](../crates/kalpa_sync/src/sync.rs) — Trace `sync_surface_materials`'s copy-on-write lifecycle (`Unattached` → `Shared` → `OwnedMaterialHandle`).

### Checkpoints Before Moving On

- Why does `SurfaceMaterialCache` store `AssetId<AbstractMaterial>` instead of `Handle<AbstractMaterial>`? *(Strong handles in the cache would leak dropped materials; `get_strong_handle` upgrades live entries on demand.)*
- How does `OwnedMaterialHandle` stop animated entities from leaking GPU bind groups every frame? *(Fork once on first mutation, then mutate `Assets<AbstractMaterial>` in place.)*

---

## 3. Host Bevy Runtime & Quarantined FFI Kernel (`crates/kalpa_runtime`)

### Intent

Learn how `KalpaPlugin` embeds dynamic modules safely inside Bevy `0.20.1`'s scheduler, manages `DynamicStates`, isolates native helper memory in `ModHeap`, replays `CmdBuf`, and hot-swaps modules cleanly at `ModLifecycleFlush`.

### Exact Reading Order — Safe Outer Shell (`#![forbid(unsafe_code)]`)

1. [`crates/kalpa_runtime/src/lib.rs`](../crates/kalpa_runtime/src/lib.rs) — Safety boundary map and frame schedule timeline.
2. [`crates/kalpa_runtime/src/types.rs`](../crates/kalpa_runtime/src/types.rs) — `KalpaPlugin`, `ModLifecycleFlush`, `OncePhase`, `KalpaDespawnOnExit`, `SimTransport`, `ScheduleControl`, `FrameTime`, `InputSnapshot`, `TransformLayoutRes`, `EntityName`, and `KalpaWorldExt`.
3. [`crates/kalpa_runtime/src/lifecycle.rs`](../crates/kalpa_runtime/src/lifecycle.rs) — Schedule installation (`Startup`..`ModLifecycleFlush`), `OncePre`/`OncePost` permanent anchors, contextual `FrameTime` (`First` vs. `FixedFirst`/`FixedLast`), and `KEY_CODE_BITS`.
4. [`crates/kalpa_runtime/src/states.rs`](../crates/kalpa_runtime/src/states.rs) — Non-generic `DynamicStates`, substate fixed-point cascade, `Box<u32>` pointer-stable POD slots, and `kalpa_state_transition_system`.
5. [`crates/kalpa_runtime/src/assets.rs`](../crates/kalpa_runtime/src/assets.rs) — `KalpaModuleAsset`, `use` dependency scanning, topological cascade reload, and compile-all-then-commit atomic swap + rollback.
6. [`crates/kalpa_runtime/src/logging.rs`](../crates/kalpa_runtime/src/logging.rs) — `KalpaLogLayer` bridging `tracing` and Slot 12 logs into `LogRingBuffer`.

### Exact Reading Order — Quarantined FFI Kernel (`src/ffi/`)

7. [`crates/kalpa_runtime/src/ffi/mod.rs`](../crates/kalpa_runtime/src/ffi/mod.rs) — Architecture map, 4 opaque context lifetimes, and 3-step eviction order.
8. [`crates/kalpa_runtime/src/ffi/host_api.rs`](../crates/kalpa_runtime/src/ffi/host_api.rs) — The `HOST_API` static table, `ffi_guard` (`catch_unwind`), and `512 B` Darwin-probe-safe stack logging.
9. [`crates/kalpa_runtime/src/ffi/mod_heap.rs`](../crates/kalpa_runtime/src/ffi/mod_heap.rs) — `TalcLock<RawMutex, HostSlabSource>` geometric slabs (`64 KiB` → `16 MiB`) and O(1) bulk drop.
10. [`crates/kalpa_runtime/src/ffi/registry.rs`](../crates/kalpa_runtime/src/ffi/registry.rs) — `KalpaHostRegistry`, padding-safe `PodBytes` / `AlignedPodBuf`, `migrate_pod_fields` for `resource` reloads, and double-buffered `DynamicMessageQueues`.
11. [`crates/kalpa_runtime/src/ffi/chunk_push.rs`](../crates/kalpa_runtime/src/ffi/chunk_push.rs) — `SharedSysData`, per-worker `WorkerSysCtx`, `FOR_EACH_PAR` over `ComputeTaskPool`, and `Column::get_summary_tick()` updates.
12. [`crates/kalpa_runtime/src/ffi/cmd_replay.rs`](../crates/kalpa_runtime/src/ffi/cmd_replay.rs) — `CmdReader`, `TempSlots`, `insert_by_ids`, and re-entrant observer flushing (`MAX_OBSERVER_DEPTH = 16`).
13. [`crates/kalpa_runtime/src/ffi/lifecycle_ffi.rs`](../crates/kalpa_runtime/src/ffi/lifecycle_ffi.rs) — `KalpaDynamicSystem` (`FilteredAccessSet`), `is_lifecycle_safe_now`, `hot_swap_same_topology`, and `evict_module_with_preserved_exports`.
14. [`crates/kalpa_runtime/src/ffi/jit_loader.rs`](../crates/kalpa_runtime/src/ffi/jit_loader.rs) — `build_host_schema`, `host_api_syms`, direct-linked math leaves (`host_sinf`, `host_cosf`, `host_quat_from_euler`), and `JITModule` handoff/cleanup.
15. **Tests as live specs:** Skim [`crates/kalpa_runtime/tests/helper_dll_e2e.rs`](../crates/kalpa_runtime/tests/helper_dll_e2e.rs) (native `.cdylib` `ModHeap`, `DynamicStates`, observer recursion, and `summary_tick` E2E tests) and [`crates/kalpa_runtime/tests/kratu_e2e.rs`](../crates/kalpa_runtime/tests/kratu_e2e.rs) (live `.kratu` JIT + DAG cascade tests).

---

## 4. The Kratu Compiler (`crates/kratu`)

### Intent

Trace how a declarative `.kratu` script becomes *both* trap-free in-memory Cranelift machine code and standalone idiomatic Bevy `0.20.1` Rust. Read [`docs/TRANSPILER_AND_JIT.md`](TRANSPILER_AND_JIT.md) alongside these files.

### Exact Reading Order

1. [`crates/kratu/src/lib.rs`](../crates/kratu/src/lib.rs) — Public entry points (`parse`, `analyze`, `compile_jit`, `transpile_rust`) and `#![forbid(unsafe_code)]` / zero-Bevy guarantees.
2. [`crates/kratu/src/diagnostic.rs`](../crates/kratu/src/diagnostic.rs) — Pure-Rust Rustc-style diagnostic rendering (`Diagnostic::render`).
3. [`crates/kratu/src/syntax/mod.rs`](../crates/kratu/src/syntax/mod.rs), [`lexer.rs`](../crates/kratu/src/syntax/lexer.rs), [`parser.rs`](../crates/kratu/src/syntax/parser.rs) — Lossless `logos` + `rowan` CST and 13-tier Pratt EBNF parser.
4. [`crates/kratu/src/sema/mod.rs`](../crates/kratu/src/sema/mod.rs) → [`layout.rs`](../crates/kratu/src/sema/layout.rs) → [`const_eval.rs`](../crates/kratu/src/sema/const_eval.rs) → [`builtins.rs`](../crates/kratu/src/sema/builtins.rs) → [`check.rs`](../crates/kratu/src/sema/check.rs) → [`expr.rs`](../crates/kratu/src/sema/expr.rs) → [`query.rs`](../crates/kratu/src/sema/query.rs) — 5-pass semantic checker, deterministic `_kalpa_pad_N` layout solver, `Option<T>` niches, and borrow/chain rules.
5. [`crates/kratu/src/mir/types.rs`](../crates/kratu/src/mir/types.rs) → [`lower.rs`](../crates/kratu/src/mir/lower.rs) → [`passes.rs`](../crates/kratu/src/mir/passes.rs) — Frozen MIR data model, `fsm` desugaring, and the 4 zero-magic ECS optimization passes.
6. [`crates/kratu/src/jit/types.rs`](../crates/kratu/src/jit/types.rs) → [`data.rs`](../crates/kratu/src/jit/data.rs) → [`emit.rs`](../crates/kratu/src/jit/emit.rs) → [`expr.rs`](../crates/kratu/src/jit/expr.rs) → [`cmd.rs`](../crates/kratu/src/jit/cmd.rs) — `__kalpa_rt` table, two-step `ModuleDesc` registration, zero-trap/fuel-bounded scalar IR, direct-linked leaves, and 16 B `CmdBuf` emission.
7. [`crates/kratu/src/transpile/mod.rs`](../crates/kratu/src/transpile/mod.rs) — Standalone Bevy `0.20.1` Rust codegen.
8. **Tests:** [`crates/kratu/tests/frontend_blueprints.rs`](../crates/kratu/tests/frontend_blueprints.rs), [`e2e_pipeline.rs`](../crates/kratu/tests/e2e_pipeline.rs), [`jit_codegen.rs`](../crates/kratu/tests/jit_codegen.rs), and [`transpile_blueprints.rs`](../crates/kratu/tests/transpile_blueprints.rs).

---

## 5. Living 3D Starter App & Parity (`examples/sandbox`)

### Intent

See the intended real-world integration pattern: a developer-built Bevy app with a native `bevy_feathers` HUD, augmented live by `.kratu` scripts and `.wesl` shaders, plus automated JIT-vs-transpiled-Rust behavioral parity tests.

### Exact Reading Order

1. [`examples/sandbox/src/main.rs`](../examples/sandbox/src/main.rs) and [`examples/sandbox/src/bin/arcade.rs`](../examples/sandbox/src/bin/arcade.rs) — Starter 3D app and the interactive `kalpa-arcade` studio launcher for all 28 `.kratu` examples ([`EXAMPLES_GUIDE.md`](../examples/sandbox/EXAMPLES_GUIDE.md)).
2. [`examples/sandbox/assets/scripts/features/01_ecs_queries.kratu`](../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu) — Core ECS queries, `@sparse` tags, `spawn_batch`, and commands.
3. [`examples/sandbox/assets/shaders/hologram.wesl`](../examples/sandbox/assets/shaders/hologram.wesl) — Bevy `0.20.1` WESL shader using `@group(constants::MATERIAL_BIND_GROUP) @binding(100..=102)`.
4. [`examples/sandbox/build.rs`](../examples/sandbox/build.rs) and [`examples/sandbox/tests/parity.rs`](../examples/sandbox/tests/parity.rs) — Build-time transpilation of the full example catalog and fixtures compared tick-for-tick against `cranelift-jit`.

---

## 6. Editor Tooling (`crates/kratu_lsp` & `editors/`)

### Intent

See how Kratu delivers `<1 ms` diagnostics, hover cards, completions, go-to-definition, document symbols, and syntax highlighting in Zed without `tokio`, `salsa`, or `bevy*`.

### Exact Reading Order

1. [`crates/kratu_lsp/src/main.rs`](../crates/kratu_lsp/src/main.rs) and [`schema.rs`](../crates/kratu_lsp/src/schema.rs) — Synchronous `lsp-server` loop + static `HostSchema`.
2. [`editors/tree-sitter-kratu/grammar.js`](../editors/tree-sitter-kratu/grammar.js) and [`queries/highlights.scm`](../editors/tree-sitter-kratu/queries/highlights.scm) — Tree-sitter grammar matching `KRATU_SPEC.md §8`.
3. [`editors/zed/extension.toml`](../editors/zed/extension.toml) and [`editors/zed/src/lib.rs`](../editors/zed/src/lib.rs) — WASI Zed extension locating and launching `kratu-lsp`.
