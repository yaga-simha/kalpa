# Kalpa Architecture Blueprint (`Kalpa` Runtime + `Kratu` DSL)

> **Design North Star:** Make **Kratu** (`.kratu`) scripting the native-speed entry point for live-scripting, composing, and validating a running 3D Bevy game—with `<300`-line Bevy-native scripts, zero impact on Bevy's parallel ECS scheduler, host-managed per-module isolated scratch heaps (`ModHeap`), clean graduation to standalone Bevy Rust `Plugin`s, and Rust shared libraries strictly as native support/helper extensions.
>
> **Companion Documents:**
> - [`SPEC.md`](SPEC.md) — Global spec sheet: master outcomes, quantitative KPIs, 10 reused prior-prototype learnings, non-goals, and 5-slice acceptance matrix.
> - [`CONTRACTS.md`](CONTRACTS.md) — Complete wire/type/MIR/API contracts for zero-drift parallel `/swarm` execution.
> - [`KRATU_SPEC.md`](KRATU_SPEC.md) — Kratu v0.1 specification, 9 Bevy/ECS primitives, declarative spawning, state machines, fluent chains, 4 zero-magic ECS passes, and EBNF grammar.
> - [`DECISIONS.md`](DECISIONS.md) — Architectural Decision Records (`ADR-01`–`ADR-13`) & adversarial mechanical-sympathy audit log.
> - [`SWARM_BRIEF.md`](SWARM_BRIEF.md) — Wave-by-wave `/swarm` launchpad for Neon Orchestrator + Hydrogen Executors.

---

## 1. System Topology (6 Native Crates + Zed Extension)

```mermaid
flowchart TD
    subgraph Authoring["App Starter UI + Live Kratu Authoring Loop"]
        ZED["Zed Editor + Tree-sitter + kratu-lsp\n(Slice 5: .kratu editing, syntax highlighting,\ndiagnostics, hover, completions)"]
        APP["examples/sandbox Starter App\n(Developer-built native bevy_feathers HUD +\nkeyboard shortcuts + tracing logs + KalpaPlugin)"]
        FILES[".kratu & .wesl files on disk\n(Bevy AssetServer file_watcher)"]
        ZED <--> FILES
    end

    subgraph KratuCompiler["Lean Kratu Compiler (crates/kratu — 0 Bevy deps)"]
        FE["Lossless CST/AST (@meta) + Sema + MIR\n(9 Bevy/ECS Primitives + 4 Zero-Magic ECS Passes)"]
        JIT["Runtime Target: cranelift-jit\n(100% zero-heap, unified Slot 2 push; Slice 2: scalar;\nSlice 4: F32X4 SIMD + profiler-gated minimax sin/cos)"]
        RS["Graduation Target: Standalone Rust\n(Idiomatic Bevy Plugin + shared crates/kalpa_sync,\nzero CmdBuf, zero kalpa_runtime dep)"]
        FE --> JIT
        FE --> RS
    end

    subgraph NativeExt["Native Support / Helper Extensions"]
        EXT["Rust Shared Libraries (.dylib/.so/.dll)\n(C99/C11 ABI, pure helper fns + optional ECS,\n#[global_allocator] -> per-mod TalcLock ModHeap)"]
    end

    subgraph NarrowWaist["Frozen 13-Slot C99/C11 Narrow Waist (crates/kalpa_abi)"]
        ABI["13 Frozen Primitives (0..=12)\n(Register, Resolve, Unified Slot 2 64B ChunkView Push,\n16B CmdBuf + TempSlot, ModHeap, CallExported, Log/Fault)"]
    end

    subgraph SharedSync["Shared UI-Free Render Sync (crates/kalpa_sync)"]
        SYNC["PostUpdate Sync & AbstractMaterial\n(48B SurfaceParams + 128B ShaderUniforms + cold SurfaceAssets ->\nCOW AssetId ExtendedMaterial PBR + live .wesl)"]
    end

    subgraph Host["UI-Free Kalpa / Bevy Host Plugin (crates/kalpa_runtime)"]
        ECS["Bevy ECS, ComputeTaskPool & DynamicStates\n(Host-driven WorkerSysCtx push, summary_tick bump,\ndirect real Transform POD, DynamicMessageQueue, zero DROP_PAGES)"]
        LIFE["ModLifecycleFlush & OncePre/OncePost\n(In-place fn-ptr swap, resource POD migration,\nO(1) ModHeap slab drop, Normal/Signed)"]
        LOG["Top-Level tracing Pipeline\n(stdout + file + LogRingBuffer Layer)"]
    end

    FILES --> FE
    JIT --> ABI
    EXT --> ABI
    ABI --> ECS
    ABI --> LIFE
    ABI --> LOG
    ECS --> SYNC
    RS --> SYNC
    APP --> LIFE
    LOG --> APP
```

---

## 2. The Frozen 13-Slot Narrow-Waist ABI (`crates/kalpa_abi`)

`kalpa_abi` is `#![no_std]` with **zero external dependencies**, exporting C99/C11 `include/kalpa_abi.h` and Rust wire types verified by zero-cost `const` `size_of`/`offset_of!`/`align_of` assertions. See [`CONTRACTS.md §1`](CONTRACTS.md#1-crateskalpa_abi-no_std-0-external-deps) for exact struct definitions and 16 B-aligned `CmdOpcode` byte layouts.

| # | Slot | Category | Contract |
|---|---|---|---|
| **0** | `register_module` | Lifecycle | Registers POD components (`64 B ComponentDesc`: `default_bytes`, `required_comps`, `40 B FieldDesc` with `type_hash`), resources, states (`48 B StateDesc`), relations, events, messages, systems (`128 B SystemDesc`: `schedule_state_*`, `when_state_*`, `ResourceAccessDesc`, `QUERY_KIND_MESSAGE`), observers (`64 B ObserverDesc`), and exported functions via one `88 B ModuleDesc`. |
| **1** | `resolve_handle` | Lifecycle | Cold init-time name/hash → dense `HandleId` lookup (zero string hashing in hot loops). |
| **2** | `for_each_chunk` | Hot ECS | Unified sequential (`FOR_EACH_SEQ`) and `ComputeTaskPool` parallel (`FOR_EACH_PAR`) push over `64 B ChunkView` slices (ECS tables or `DynamicMessageQueue`); callback returns `u64` (`0..=62` dirty column bits bumped once/chunk on `Column::get_summary_tick()`, bit `63` `CHUNK_STOP` for early exit). |
| **3** | `iter_next_chunk` | Reserved | Reserved pull-iterator slot for future external C/Rust helpers (`ERR_UNSUPPORTED` in Run 1; Kratu uses Slot 2 push exclusively). |
| **4** | `res_ptr` | Hot ECS | Direct pointer to a declared POD singleton resource (`FrameTime`, `InputSnapshot`, `TransformLayout`, `GameConfig`). |
| **5** | `entity_get` | Hot ECS | O(1) random entity component lookup (`is_mut = 0` read-only; `is_mut = 1` stamps entity `changed_tick` + column `summary_tick`). |
| **6** | `cmd_flush_or_grow` | Hot CRUD | Systems append 16-byte-aligned `CmdOpcode` records (`TempSlot` trees, zero-copy `OwningPtr` replay) into thread-local host-arena `CmdBuf` (0 FFI calls/command); grows/flushes only on slab full. |
| **7–9** | `mem_alloc` / `mem_realloc` / `mem_dealloc` | Local Heap | Per-module isolated `ModHeap` (`talc` v5 `TalcLock<parking_lot::RawMutex, HostSlabSource>` over geometric slabs `64 KiB -> limit_bytes`) for stateful Rust helper DLLs (Kratu JIT itself is 100% zero-heap!). |
| **10** | `spawn_task` | Reserved | Reserved async task-pool slot (`ERR_UNSUPPORTED` in Run 1; eliminates async UAF / epoch-drain complexity until needed). |
| **11** | `call_exported` | Helper Calls | Synchronous cross-module / Rust helper DLL / host service call (**zero per-call atomics** because unloads defer strictly to `ModLifecycleFlush` after `Last`!). |
| **12** | `log_or_fault` | Diagnostics | Formats into Bevy's top-level `tracing` subscriber (with module & schedule tags) or triggers fault eviction. |

---

## 3. Essential Fast-Path vs. Workaround Split

| Capability | Architectural Home | Mechanism (Zero ABI Growth) |
|---|---|---|
| **Hot POD ECS loops & parallel dispatch** | **Fast Path** (Slots 2–5) | Host `ComputeTaskPool` pushes 64 B `ChunkView` slices with `WorkerSysCtx`, `last_run_tick`/`this_run_tick`, and `u64` dirty mask for `Column::get_summary_tick()` (`summary_tick = true` on dense Kratu components). Real Bevy `Transform` + read-only `GlobalTransform` accessed directly via `HostSchema` / Slot 4 `TransformLayout`. |
| **ECS CRUD, Nested Spawning, States, Events, Relations** | **Fast Path** (Slot 6 `CmdBuf`) | 16 B-aligned `CmdOpcode` records (`Spawn`, `SpawnBatch`, `Insert`, `Remove`, `Despawn`, `Observe` `observer_idx`, `SetState` `set_if_different`, `Trigger`, `SendMsg`) replayed in `System::apply_deferred`. Rust transpile emits native `Commands` / `spawn_batch` / `try_insert` / `try_remove`. |
| **Buffered Message Reads** | **Fast Path** (Slots 2–3) | Unified `QUERY_KIND_MESSAGE` over `ChunkView` backed by host-managed contiguous double-buffered `DynamicMessageQueue` (persisting `(mod, sys, msg_hash)` cursors across reloads; Rust transpile lowers directly to `MessageReader`/`MessageWriter`; 0 new ABI slots). |
| **3D Meshes, PBR, Live `.wesl`, Lights, Cameras** | **Hot/Cold `PostUpdate` Sync + One `AbstractMaterial`** (0 ABI slots) | Hot 48 B `SurfaceParams` + optional 128 B `ShaderUniforms` stay in dense `@par` columns; cold `SurfaceAssets` paths live separately; `EntityName` bi-syncs with `Name`. COW + `AssetId`/`get_strong_handle` `SurfaceMaterialCache` deduplicates static entities and mutates animated handles in-place (zero `Assets<T>` lock contention in `Update`/`FixedUpdate`, zero VRAM leak). |
| **Clock, Input & Host Layout** | **Host POD Resources** (Slot 4) | Read-only contextual `FrameTime` (refreshed in `First` from `Time<Virtual>` and `FixedFirst` from `Time<Fixed>`), `InputSnapshot` (`PreUpdate`), and `TransformLayout` (init-once). |
| **Pure Math, RNG, Physics, Networking** | **Direct-Linked Host Leaf Fns / Helper DLLs** (JITBuilder & Slot 11) | Slice 2 lowers scalar `f32` ops + direct-linked pure host/helper leaf symbols (`sinf`/`cosf`/`quat_from_euler`, zero `libc`); Slice 4 upgrades hot loops to `f32x4` SIMD + inline minimax `sin`/`cos`; dynamic helpers use zero-atomic Slot 11. |
| **Library-Local State (`Vec`/`HashMap`/scratch)** | **Host Isolated `ModHeap`** (Slots 7–9) | Per-mod `TalcLock` geometric slabs (`64 KiB -> limit_bytes`) with continuous free reuse and O(1) bulk slab drop. Never exposed to Bevy. |
| **Singleton / One-Shot Fixups & Checks** | **Dual `OncePre` / `OncePost` Anchors** (0 ABI slots) | Permanent `OncePre` and `OncePost` anchors per schedule (`run_if(once_queue_non_empty)`) run `once` scripts with zero schedule rebuild, then auto-evict at `ModLifecycleFlush`. |
| **Unified Structured Logging** | **Stack Scratch → Slot 12 → Top-Level `tracing`** | Fans out to stdout (`bevy_log`), log files, and `LogRingBuffer`. Transpiles 1-to-1 to `bevy::log::*`. |
| **Visual Metadata & Dev Telemetry** | **AST `@meta(...)` + Dev `.probe()` / `Gizmos`** (0 ABI slots) | Preserved in CST for future visual tools; `.probe()`/`gizmo_*` compile out completely in release/transpiled builds. |
| **Empty-Boot Scene & Asset DAGs** | **`KalpaModuleAsset` + `AssetServer` + `BlobAsset`** (0 ABI slots) | Boots empty; `use` imports load as native Bevy asset dependencies; custom non-GPU formats load via `BlobAsset(Vec<u8>)`. |
| **External Editing & Highlighting (Slice 5 — Last Rung)** | **Zed (`crates/kratu_lsp` + `editors/zed` + `editors/tree-sitter-kratu`)** | Synchronous `lsp-server` (zero `tokio`/`salsa`/`bevy*`) + Tree-sitter syntax grammar. |

---

## 4. Key Subsystem Guarantees

- **Rendering (`crates/kalpa_sync` — `AbstractMaterial`):** Single compiled ~200-LOC `#![forbid(unsafe_code)]` crate (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>`, no enum) shared by `kalpa_runtime` and graduated Kratu Rust plugins. Hot 48 B `SurfaceParams` + optional 128 B `ShaderUniforms` + cold `SurfaceAssets` keep hot loops single-cache-line dense. COW + `AssetId`/`Assets::get_strong_handle` `SurfaceMaterialCache` deduplicates static materials for GPU instancing and forks once into an owned in-place-mutated handle when animated. Vertex + Fragment `.wesl`/`.wgsl` only via Bevy `0.20.1`'s `@group(constants::MATERIAL_BIND_GROUP) @binding(100..=108)` and `file_watcher`.
- **Dynamic States, Re-Entrant Replay, Resource Migration & Ejection (`ModHeap` + POD World):** `DynamicStates` + `KalpaDespawnOnExit` (`8 B`) in Bevy's `StateTransition` schedule drive non-generic runtime `state`/`substate`/`OnEnter`/`OnExit` transitions; re-entrant `CmdBuf` observer flushes cap recursion at `MAX_OBSERVER_DEPTH = 16`. Pure POD components survive unload/eviction (zero `DROP_PAGES`); unchanged `schema_hash` reuses columns/resources 0-copy; changed Kratu **`resource` singletons** auto-migrate matching `(name, type_hash, size)` fields onto `ComponentDesc.default_bytes` (~30 LOC), while resized `component` layouts return `ModLoadError::SchemaMismatch` (resolved on explicit `R` soft-reset). Safe eviction at `ModLifecycleFlush`: `disarm systems/observers -> drop TalcLock ModHeap slabs O(1) -> unsafe { jit_module.free_memory() } / drop Library`.
- **JIT & Safe-Point Execution:** `crates/kratu` (`#![forbid(unsafe_code)]`, zero `bevy*`) compiles 100% zero-heap code via `cranelift-jit` with mandatory **zero hardware traps** (`div`/`arr[i]` software guards + per-invocation `loop_fuel = 65_536`) and unified Slot 2 push (`for_each_chunk`) — Slice 2 emits clean scalar + direct-linked pure leaf symbols (~5–15 ms, zero `libc`, `Context` dropped immediately) and Slice 4 upgrades to profiler-verified `f32x4` SIMD (`8 B + 4 B` `vec3` load/store safety, plus profiler-gated minimax `sin`/`cos`) — handing `CompiledKratuModule` to `kalpa_runtime::ffi::jit_loader` (`feature = "kratu-jit"`). Compile-before-swap preserves last-known-good modules on edit errors; unchanged topology swaps `SystemEntryFn` in-place with zero Bevy `Schedule` rebuild.
- **Trust (`Normal` vs. `Signed`):** Two modes with identical features; `Signed` (Slice 4, `feature = "signed-mods"`) verifies Ed25519 authenticity/integrity on Kratu MIR bundles and Rust helper DLLs.
- **Zero-Bloat Profiling:** Dedicated `[profile.profiling]` (`inherits = "release"`, `debug = "line-tables-only"`, `strip = false`) supports Apple Instruments (`xcrun xctrace`), `samply`, `lldb`, and Linux Valgrind/Callgrind; `hotpath` is behind opt-in `profiling*` features; `criterion` is added only in Slice 4.

---

## 5. Phased Formal Verification & 5-Slice Kratu-First Roadmap

### Verification Policy
- **Commit 1:** `#![forbid(unsafe_code)]` on `kratu`, `kratu_lsp`, `examples/sandbox`, and high-level `kalpa_runtime`; quarantine all `unsafe` in `kalpa_abi` + `kalpa_runtime/src/ffi/` (`<1,000 LOC`) with `const` layout asserts.
- **Slices 1–3:** Fast `fmt`, `clippy --lib --tests`, `test`, zero-Bevy/zero-UI `cargo tree` checks, and `du -sh target/`.
- **Slice 4:** Surgical Miri, Kani, and Loom strictly on the frozen `<1,000 LOC` `unsafe` core.

### 5 Incremental Kratu-First Vertical Slices
1. **Slice 1 — Frozen 13-Slot ABI, Shared `kalpa_sync`, UI-Free `KalpaPlugin` Runtime Core & `bevy_feathers` Starter `sandbox`:** `kalpa_abi` (`64 B ChunkView`, `32 B ColView`, `64 B ComponentDesc`, `40 B FieldDesc`, `128 B SystemDesc`, `16 B CmdBuf` + `TempSlot`) + shared UI-free `kalpa_sync` (hot/cold `AbstractMaterial` COW sync + `.wesl` hot-reload) + UI-free `kalpa_runtime` (`DynamicStates` + `KalpaDespawnOnExit`, `ModLifecycleFlush`, `OncePre`/`OncePost`, `ffi` kernel with unified Slot 2 `for_each_chunk`, `MAX_OBSERVER_DEPTH = 16`, `TalcLock` `ModHeap`, `DynamicMessageQueue`, helper DLL fixture) + `examples/sandbox` starter 3D app with native `bevy_feathers` HUD & keyboard shortcuts.
2. **Slice 2 — Lean Kratu v0.1 Compiler + Zero-Heap Scalar `cranelift-jit` + 4 Zero-Magic ECS Passes:** Lossless CST (`@meta`), sema (9 primitives, declarative `spawn`/`spawn_batch`, `state`/`substate`/explicit-query `fsm`, fluent chains, `once`/`assert!`, `HostTypeSchema::default_bytes`), MIR + 4 ECS passes, 100% zero-heap trap-free scalar `cranelift-jit` + direct-linked pure leaf symbols (`sinf`/`cosf`, zero `libc`), `KalpaModuleAsset` DAG loader, and `sandbox` augmented live from `cube.kratu`.
3. **Slice 3 — Standalone Idiomatic Bevy Rust Transpiler:** `kratu::transpile_rust` emitting zero-`kalpa_runtime`-dependency Bevy `0.20.1` Rust `Plugin`s (native `Time`/`ButtonInput`/`Name`/`Transform`/`GlobalTransform`/`EntityEvent`/`MessageReader` + shared `crates/kalpa_sync` import when rendering components are used) verified for behavioral parity on `sandbox`.
4. **Slice 4 — `Signed` Mode, Profiling + `f32x4` JIT Optimization & Frozen-Core Formal Verification:** Ed25519 `Normal`/`Signed` mode, Criterion + `hotpath` + Apple Instruments/`samply` benchmarks, profiler-driven **`f32x4` SIMD (`8 B + 4 B` `vec3`-safe) + profiler-gated minimax `sin`/`cos`** upgrade (`≤ 1.15×`, `<15 ms`) + profiler evaluation of optional `@cold`/`@soa` splitting for Kratu-authored prototype components, `ModHeap` stress tests, and surgical Miri/Kani/Loom on the frozen `unsafe` core.
5. **Slice 5 (Last Rung) — Zed Syntax Highlighter & Thin Synchronous `kratu-lsp`:** `editors/tree-sitter-kratu/` + `editors/zed/` syntax highlighting and `crates/kratu_lsp` (`lsp-server`, zero `tokio`/`salsa`/`bevy*`) for diagnostics, hover, completions, go-to-def, and document symbols.

> **Explicit Post-Run-1 Stretch Goals (Keep Out of Current Context):** Standalone Workbench crate / auto-generated UI, Zed live debugger (runtime telemetry IPC & DAP breakpoint stepping), `.bsn` file scene export, Compute/Mesh shaders.
