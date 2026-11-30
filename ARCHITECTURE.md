# Kalpa & Kratu System Architecture

> **Design North Star:** Make **Kratu** (`.kratu`) live-scripting a native-speed entry point for Bevy `0.20.1` worlds—with zero regression to Bevy's parallel ECS scheduler, host-isolated `ModHeap` sandboxing for native helper DLLs, compile-before-swap hot-reload safety, and zero-overhead graduation to standalone Bevy Rust `Plugin`s.
>
> **Companion Documents:**
> - [`docs/LEARNING_PATH.md`](docs/LEARNING_PATH.md) — Recommended source-reading curriculum across the workspace crates.
> - [`docs/TRANSPILER_AND_JIT.md`](docs/TRANSPILER_AND_JIT.md) — End-to-end Kratu compiler deep dive (CST → MIR → JIT vs. Rust).
> - [`CONTRACTS.md`](CONTRACTS.md) — Exact `#[repr(C)]` wire layouts, `CmdOpcode` payloads, and MIR definitions.
> - [`DECISIONS.md`](DECISIONS.md) — Architectural Decision Records (`ADR-01`–`ADR-13`).

---

## 1. End-to-End System Topology

### Intent

Separate **what changes rapidly during development** (`.kratu` gameplay scripts, `.wesl` shaders, optional native helper `.cdylib`s) from **what must remain rock-solid and fast** (Bevy's ECS storage, parallel `ComputeTaskPool` scheduler, GPU asset caches, physics stepping, and memory safety).

### How It Delivers

```mermaid
flowchart TD
    subgraph Authoring["Authoring Loop, CLI & App Starter UI"]
        ZED["Zed + tree-sitter-kratu + kratu-lsp\n(crates/kratu_lsp, editors/)"]
        CLI["crates/kalpa_cli (kalpa CLI)\nProject scaffolding & workflow tools"]
        DISK[".kratu, .kratu.layout, .wesl & .kalpa/schema_manifest.json"]
        VED["crates/ved (VedPlugin)\nBlender-dark-slate runtime overlay"]
        APP["examples/sandbox\n(Game-owned native bevy_feathers HUD +\nKalpaDefaultPlugins)"]
        ZED <--> DISK
    end

    subgraph Compiler["crates/kratu (#![forbid(unsafe_code)], 0 Bevy deps)"]
        FE["Lexer + Lossless CST + Sema + MIR\n(9 primitives + 4 zero-magic ECS passes)"]
        JIT["compile_jit(): cranelift-jit\n(zero-heap, zero-trap, loop_fuel = 65_536,\nscalar IR + direct-linked leaves)"]
        RS["transpile_rust(): Standalone Rust\n(#![forbid(unsafe_code)] Bevy Plugin +\noptional kalpa_sync / kalpa_avian3d import)"]
        FE --> JIT
        FE --> RS
    end

    subgraph NarrowWaist["crates/kalpa_abi (#![no_std], 0 external deps)"]
        ABI["Frozen 13-Slot KalpaHostApi (0..=12)\n64B ChunkView · 32B ColView · 16B CmdBuf\n64B ComponentDesc · 128B SystemDesc"]
    end

    subgraph Umbrella["crates/kalpa (#![forbid(unsafe_code)] Lockstep Umbrella)"]
        UM["KalpaDefaultPlugins · Lockstep Bevy 0.20.1 profiles\n(default_app, 2d, 3d, audio, avian3d, kratu-jit)\n+ kalpa-dump-schemas -> .kalpa/schema_manifest.json"]
    end

    subgraph Runtime["crates/kalpa_runtime (UI-free Bevy 0.20.1 Plugin)"]
        FFI["src/ffi/ (Quarantined unsafe)\nChunkPush · CmdReplay · ModHeap (TalcLock)\nRegistry · Lifecycle · JitLoader · write_schema_manifest"]
        SAFE["Safe Host Systems (#![forbid(unsafe_code)])\nDynamicStates · KalpaModuleAsset DAG\nFrameTime · InputSnapshot · KalpaLogLayer"]
        FFI <--> SAFE
    end

    subgraph Sync["crates/kalpa_sync (#![forbid(unsafe_code)], 0 UI/JIT deps)"]
        MAT["PostUpdate Changed<T> Sync (feature-gated 2D/3D/Audio/Picking)\n64B SurfaceParams + 128B ShaderUniforms\n+ 792B SurfaceAssets -> COW AbstractMaterial"]
    end

    subgraph Physics["crates/kalpa_avian3d (#![forbid(unsafe_code)], optional)"]
        AV["Avian3D 0.8.0 Zero-Copy POD Bridge\nBodyCollider · LinearVelocity · RayProbeHit\nOpaque SpatialWorld + avian::raycast / shapecast"]
    end

    EXT["Native Helper .cdylib\n(#[global_allocator] -> Slots 7..=9 ModHeap)"]

    DISK --> FE
    JIT --> ABI
    EXT --> ABI
    ABI --> FFI
    SAFE --> MAT
    AV --> SAFE
    UM --> SAFE
    UM --> AV
    RS --> MAT
    RS --> AV
    APP --> UM
    APP --> VED
    CLI --> FE
```

#### Workspace Crate Topology (10 Crates)

| Crate | Path | Safety & Isolation | Responsibility |
|---|---|---|---|
| `kalpa_abi` | `crates/kalpa_abi` | `#![no_std]`, 0 external deps | Frozen 13-slot `KalpaHostApi`, POD wire descriptors, 16 B-aligned `CmdBuf` opcodes, `InlineStr<N>`, `kalpa_abi.h`. |
| `kalpa_sync` | `crates/kalpa_sync` | `#![forbid(unsafe_code)]`, 0 UI/JIT deps | Feature-gated Bevy `0.20.1` `PostUpdate` sync (`bevy_pbr`, `bevy_light`, `bevy_camera`, `bevy_sprite`, `bevy_text`, `bevy_audio`, `bevy_picking`, etc.) & COW `AbstractMaterial`. |
| `kalpa_runtime` | `crates/kalpa_runtime` | Quarantined `unsafe` in `src/ffi/` only, 0 UI deps | Host `KalpaPlugin`, `ModLifecycleFlush`, `OncePre`/`OncePost`, `DynamicStates`, `TalcLock` `ModHeap`, `JITModule` loader, `write_schema_manifest`. |
| `kalpa_avian3d` | `crates/kalpa_avian3d` | `#![forbid(unsafe_code)]`, 0 UI deps | Optional Avian3D `0.8.0` physics bridge (`KalpaAvianPlugin`, `BodyCollider`, `LinearVelocity`, opaque `SpatialWorld`, `avian::raycast` / `shapecast`). |
| `kalpa` | `crates/kalpa` | `#![forbid(unsafe_code)]` | Lockstep umbrella crate (`KalpaDefaultPlugins`, Bevy `0.20.1` profiles/subcrates, `kratu-jit` off by default, `kalpa-dump-schemas` binary). |
| `kratu` | `crates/kratu` | `#![forbid(unsafe_code)]`, 0 `bevy*` deps | Lexer, lossless `rowan` CST, sema, POD solver, 4 ECS MIR passes, `compile_jit`, `compile_wasm`, `transpile_rust`, `HostSchema` manifest JSON. |
| `kratu_lsp` | `crates/kratu_lsp` | `#![forbid(unsafe_code)]`, 0 `bevy*`/`tokio`/`salsa` | Synchronous LSP (`<1 ms` `didChange`), `.kalpa/schema_manifest.json` mtime cache, `<module>.kratu.layout` sidecar, hover/completions/diagnostics. |
| `kalpa_cli` | `crates/kalpa_cli` | `#![forbid(unsafe_code)]`, 0 `bevy*` deps | Standalone `kalpa` CLI for project scaffolding, formatting, linting, and Rust graduation workflows. |
| `ved` | `crates/ved` | `#![forbid(unsafe_code)]`, UI isolated | Slim runtime overlay & POD ECS inspector (`bevy_feathers`), used strictly by app crates such as `examples/sandbox`. |
| `sandbox` | `examples/sandbox` | `#![forbid(unsafe_code)]` | Living 2D/3D/Avian3D showcase app (`KalpaDefaultPlugins` + `VedPlugin` + game-owned `bevy_feathers` HUD, arcade cartridges, and JIT-vs-Rust parity suite). |

### Constraints & Order of Operations

1. **Dependency acyclicity:** `kalpa_abi` has zero dependencies; `kalpa_sync` depends only on `kalpa_abi` + feature-gated UI-free Bevy subcrates; `kratu` depends only on `kalpa_abi` + `logos`/`rowan`/`cranelift-*`/`serde`/`thiserror`; `kalpa_runtime` bridges `kalpa_abi`, `kalpa_sync`, `bevy`, and optionally `kratu` (`--features kratu-jit`); `kalpa_avian3d` bridges `kalpa_abi`, `kalpa_runtime`, and `avian3d`; `kalpa` re-exports Bevy + Kalpa crates in lockstep.
2. **UI isolation:** `kalpa_sync`, `kalpa_runtime`, `kalpa_avian3d`, `kratu`, `kratu_lsp`, and `kalpa_cli` carry **zero UI dependencies**. Native `bevy_feathers` lives strictly in `ved` and `examples/sandbox` (or a game's own crate), never in `kalpa_runtime`.
3. **`unsafe` quarantine:** Every crate and high-level `kalpa_runtime` module enforces `#![forbid(unsafe_code)]`; `unsafe` exists solely in `crates/kalpa_abi` and `crates/kalpa_runtime/src/ffi/`.

### Outcomes

- Editing a `.kratu` file triggers atomic DAG recompilation off the hot tick and swaps function pointers in place when schedule topology is unchanged.
- Graduating a `.kratu` file with `kratu::transpile_rust` drops `crates/kratu`, Cranelift, and `kalpa_runtime` completely while preserving identical ECS and `kalpa_sync` rendering behavior.

---

## 2. The Frozen 13-Slot Narrow-Waist ABI (`crates/kalpa_abi`)

### Intent

Prior FFI runtime designs suffer from slot proliferation (38 → 93+ ABI functions) whenever a new ECS feature appears. Kalpa permanently freezes `KalpaHostApi` at **13 slots (`0..=12`, `112 B` on 64-bit targets)** in [`crates/kalpa_abi/src/lib.rs`](crates/kalpa_abi/src/lib.rs) and [`crates/kalpa_abi/include/kalpa_abi.h`](crates/kalpa_abi/include/kalpa_abi.h).

### How It Delivers

| Slot | Symbol | Context | Category | Responsibility |
|---:|---|---|---|---|
| **0** | `register_module` | `*mut LoadCtx` | Lifecycle | Registers POD components (`64 B ComponentDesc` with `default_bytes` & `required_comps`), `40 B FieldDesc` (`type_hash`), `48 B StateDesc`, `128 B SystemDesc`, `64 B ObserverDesc`, and `32 B ExportedFnDesc` via `88 B ModuleDesc`. |
| **1** | `resolve_handle` | `*const HostCtx` | Lifecycle | Cold init-time `(kind, name, expected_hash)` → dense 1-based `HandleId`. Eliminates string hashing on hot frames. |
| **2** | `for_each_chunk` | `*mut SysCtx` | Hot ECS | Unified sequential (`FOR_EACH_SEQ`) and `ComputeTaskPool` parallel (`FOR_EACH_PAR`) push over `64 B ChunkView` slices (ECS tables or `QUERY_KIND_MESSAGE`). |
| **3** | `iter_next_chunk` | `*mut SysCtx` | Reserved | Pull-iterator slot reserved for future external helpers (returns `KalpaResult::ERR_UNSUPPORTED`). |
| **4** | `res_ptr` | `*mut SysCtx` | Hot ECS | Direct pointer to a statically declared singleton resource (`FrameTime`, `InputSnapshot`, `TransformLayout`, Kratu `resource`, or `DynamicStates` POD slot). |
| **5** | `entity_get` | `*mut SysCtx` | Hot ECS | O(1) random entity lookup by `(query_idx, EntityBits, term_idx, is_mut)`. Stamps entity + summary ticks **only when `is_mut == 1`**. |
| **6** | `cmd_flush_or_grow` | `*mut SysCtx` | Hot CRUD | Grows or syncs a worker's `16 B`-aligned `CmdBuf` slab (`24 B` header) when `cap - cursor < needed_bytes`. |
| **7–9** | `mem_alloc` / `mem_realloc` / `mem_dealloc` | `*mut ModCtx` | Local Heap | Routes native helper `.cdylib` scratch allocations into that module's isolated `TalcLock` `ModHeap`. Never called by Kratu JIT. |
| **10** | `spawn_task` | `*mut ModCtx` | Reserved | Reserved async task-pool slot (returns `KalpaResult::ERR_UNSUPPORTED`, avoiding async UAF/epoch-drain complexity). |
| **11** | `call_exported` | `*mut SysCtx` | Helpers | Synchronous cross-module / helper DLL call with **zero per-call atomics** (safe because unloads defer to `ModLifecycleFlush`). |
| **12** | `log_or_fault` | `*const HostCtx` | Diagnostics | Emits structured logs (`0..=4`) into Bevy's `tracing` subscriber or triggers clean fault disarm (`LOG_LEVEL_FAULT = 0xFF`). |

### Constraints & Order of Operations

1. **Zero implicit padding & compile-time proofs:** Every wire struct uses `#[repr(C)]` or `#[repr(transparent)]` with explicit `_pad` fields, verified at compile time by `assert_abi_layouts!` in [`crates/kalpa_abi/src/lib.rs`](crates/kalpa_abi/src/lib.rs) and `KALPA_STATIC_ASSERT` in [`crates/kalpa_abi/include/kalpa_abi.h`](crates/kalpa_abi/include/kalpa_abi.h).
2. **`nounwind` C-ABI barrier:** Every slot in [`HOST_API`](crates/kalpa_runtime/src/ffi/host_api.rs) runs inside `ffi_guard` (`catch_unwind`) so panics never unwind across `extern "C"`.
3. **No hardcoded `Transform` in C ABI:** Because Bevy's `Transform` is `#[repr(Rust)]` (`Quat` reordered before `Vec3`), `kalpa_abi.h` intentionally omits `struct Transform`. Kratu JIT resolves `offset_of!` via `HostSchema` ([`jit_loader.rs`](crates/kalpa_runtime/src/ffi/jit_loader.rs)), and helper DLLs read `TransformLayout` (`24 B`) via Slot 4.

### Outcomes

- All new gameplay capabilities (`EntityEvent`, `Add<C>`/`Remove<C>` observers, `QUERY_KIND_MESSAGE`, `TempSlot` hierarchies, `KalpaDespawnOnExit`) fit inside the exact same 13 slots.

---

## 3. Unified Slot 2 `ChunkView` Push & Bevy `0.20.1` Tick Sympathy

### Intent

Expose Bevy's contiguous SoA archetype columns (and `DynamicMessageQueues`) to both Kratu JIT and native `.cdylib` guests without breaking Bevy's parallel `ComputeTaskPool` scheduler or `Changed<T>` change detection.

### How It Delivers

Implemented in [`crates/kalpa_runtime/src/ffi/chunk_push.rs`](crates/kalpa_runtime/src/ffi/chunk_push.rs) and [`crates/kalpa_runtime/src/ffi/lifecycle_ffi.rs`](crates/kalpa_runtime/src/ffi/lifecycle_ffi.rs):

```text
KalpaDynamicSystem::initialize(world)
  └─ Declares exact Bevy FilteredAccessSet (reads, writes, With, Without,
     DynamicStates, DynamicMessageQueues, KalpaHostRegistry)
        │
        ▼ (During Update / FixedUpdate / ComputeTaskPool)
Slot 2: for_each_chunk(sys_ctx, query_idx, FOR_EACH_SEQ | FOR_EACH_PAR, cb, user_data)
  ├─ 1. Skips untouched tables via Column::get_summary_tick() for Changed<T> queries
  ├─ 2. Builds stack WorkerSysCtx (per-worker OwnedCmdSlab + sparse gather scratch)
  ├─ 3. Pushes 64 B ChunkView + up to 63 × 32 B ColViews into ChunkCallbackFn
  └─ 4. Guest returns u64:
        • bits 0..=62 -> dirty column bitmask (host bumps Column::get_summary_tick() ONCE/chunk)
        • bit  63     -> CHUNK_STOP (early exit for `.any()`, preserving that chunk's dirty bits!)
```

### Constraints & Order of Operations

1. **63-column cap:** `ChunkCallbackFn -> u64` packs up to 63 column dirty bits in `0..=62` and reserves bit `63` for `CHUNK_STOP`, enforcing `col_count <= 63` (`E0203` in Kratu sema/MIR).
2. **`summary_tick` enabled on dense components:** [`registry.rs`](crates/kalpa_runtime/src/ffi/registry.rs) registers dense Kratu components with `summary_tick = true` (`false` on `@sparse`) and verifies `size_of::<UnsafeCell<Tick>>() == 4 && align_of::<UnsafeCell<Tick>>() == 4` at compile time.
3. **Selective dirtying & lazy `entity_get`:** Guest `.update(...)` loops write `this_run_tick` into `changed_ticks[row]` only on rows whose write branch executes, and Slot 5 `entity_get` stamps ticks strictly when `is_mut == 1`.
4. **Contiguous double-buffered messages (`QUERY_KIND_MESSAGE`):** Because Bevy's native `Messages<M>` interleaves private `MessageInstance<M>` headers, [`DynamicMessageQueues`](crates/kalpa_runtime/src/ffi/registry.rs) stores contiguous raw POD bytes across two frame buffers (`buf_a`/`buf_b`), pushing them through the exact same `ChunkView` pipeline and persisting reader cursors by `(mod_name, sys_name, msg_schema_hash)` across hot-reloads.

### Outcomes

- Zero lock contention across parallel worker threads, accurate `Changed<T>` / `Added<T>` propagation, and unified iteration for both ECS queries and buffered messages.

---

## 4. 16-Byte `CmdBuf` Replay, `TempSlot` Trees & Bounded Re-Entrancy

### Intent

Let parallel worker threads record structural ECS mutations (`Spawn`, `SpawnBatch`, `Insert`, `Remove`, `Despawn`, `SetState`, `Trigger`, `SendMsg`, `AddRelation`, `RemoveRelation`, `Observe`, `DebugGizmo`) with zero FFI calls per command and zero-copy `OwningPtr` replay.

### How It Delivers

Implemented in [`crates/kalpa_abi/src/cmd.rs`](crates/kalpa_abi/src/cmd.rs) and [`crates/kalpa_runtime/src/ffi/cmd_replay.rs`](crates/kalpa_runtime/src/ffi/cmd_replay.rs):

```text
WorkerSysCtx.cmd_buf (16-byte-aligned host slab, grows geometrically from 4 KiB)
  ├─ +0..16   CmdHeader { opcode: 1..=14, flags, reserved, payload_len, aux }
  └─ +16..    Payload (padded to 16 B boundary)
                ├─ Spawn: [parent_ref, temp_slot (1..=N), comp_count] + N × [CmdCompHeader (16B) | bytes | pad16]
                └─ SpawnBatch: [count, comp_count] + N × [CmdCompHeader (16B) | count * stride | pad16]
                       │
                       ▼ System::apply_deferred (or immediate after Once / Observer)
               replay_cmd_slabs(world, slabs, depth)
                 ├─ Entity::try_from_bits(bits) (never panicking from_bits)
                 ├─ TempSlots table resolves ENTITY_REF_TEMP in one forward pass
                 ├─ EntityWorldMut::insert_by_ids (zero-copy OwningPtr + transitive required_comps)
                 └─ Trigger / OnAdd / OnRemove -> synchronous ObserverEntryFn
                      └─ nested CmdBuf replay(depth + 1), capped at MAX_OBSERVER_DEPTH = 16
```

### Constraints & Order of Operations

1. **16-byte alignment everywhere:** Every `CmdHeader` and `CmdCompHeader` is `16 B`. Component payloads start on 16-byte boundaries so components with `align <= 16` (including `48 B` `Transform` and `16 B` `Vec4`/`Quat`) borrow straight from the slab as `PodStorage::Borrowed` (`OwningPtr`) with zero extra copy; `align > 16` or default bytes fall back to `AlignedPodBuf`.
2. **Exact-stride `SpawnBatch`:** `SpawnBatch` packs `count * size_of::<T>()` contiguously without per-element padding, padding only the end of the column block to `16 B`.
3. **Single-archetype placement:** Explicit components and transitive `required_comps` defaults are merged before one `EntityWorldMut::insert_by_ids` call, firing `OnAdd` hooks/observers accurately with one archetype move.
4. **Re-entrant observer cap (`MAX_OBSERVER_DEPTH = 16`):** If an observer triggers another event or `Add<C>`/`Remove<C>` cascade, nested slabs replay up to `depth == 16`, then log an error and abort deeper recursion cleanly.

### Outcomes

- Nested `spawn { ... children [ spawn { ... } ] }` hierarchies create real Bevy `ChildOf` trees in one linear replay pass, and `SendMsg` commands become visible to downstream `chain`ed systems on the same frame via `System::apply_deferred`.

---

## 5. Frame Timeline, `ModLifecycleFlush` & `OncePre`/`OncePost`

### Intent

Guarantee that schedule edits, hot-reloads, `TalcLock` slab drops, and `JITModule::free_memory()` **never** execute while any Bevy simulation schedule is leased or while stale function pointers could still be called.

### How It Delivers

[`KalpaPlugin`](crates/kalpa_runtime/src/lifecycle.rs) wires Bevy's `MainScheduleOrder` as follows:

```text
Startup           │ OncePre ──► KalpaDynamicSet ──► OncePost
First             │ refresh_virtual_frame_time (Time<Virtual> -> FrameTime + snapshot)
PreUpdate         │ refresh_input_snapshot     (ButtonInput / Window -> InputSnapshot)
                  │ OncePre ──► KalpaDynamicSet ──► OncePost
StateTransition   │ kalpa_state_transition_system (DynamicStates, KalpaDespawnOnExit, OnExit/OnEnter)
FixedFirst        │ refresh_fixed_frame_time   (Time<Fixed> -> FrameTime)
FixedUpdate       │ OncePre ──► KalpaDynamicSet [run_if(sim_should_run)] ──► OncePost
FixedLast         │ restore_virtual_frame_time (restores virtual FrameTime)
Update            │ OncePre ──► KalpaDynamicSet ──► OncePost
PostUpdate        │ sync_entity_names + KalpaSyncPlugin (AbstractMaterial, Mesh, Light, Camera)
                  │ OncePre ──► KalpaDynamicSet ──► OncePost
Last              │ clear_step_once (resets SimTransport::step_once)
                  │ OncePre ──► KalpaDynamicSet ──► OncePost
ModLifecycleFlush │ 1. run_mod_lifecycle_flush     (unloads, ScheduleControl reorders, heap/JIT drops)
 (after Last)     │ 2. process_kratu_asset_events  (AssetServer .kratu DAG topo-sort & atomic swap)
```

### Constraints & Order of Operations

1. **Leased-schedule guard (`is_lifecycle_safe_now`):** Direct module loads fail with `ModLoadError::ScheduleLeased` if any schedule other than `{ModLifecycleFlush, Main}` is leased (or if `Main` is running outside `ModLifecycleFlush`). Calling `unload_mod` while leased queues into `PendingModLifecycleOps` for the next `ModLifecycleFlush`.
2. **Dual permanent `OncePre` / `OncePost` anchors:** Each of the 6 schedules owns two permanent anchor systems gated by `run_if(once_queue_non_empty)`, so queuing or triggering `once` systems never mutates or rebuilds Bevy's schedule graph.
3. **Zero-rebuild in-place hot-swap (`hot_swap_same_topology`):** When a reloaded module preserves the exact same `SystemTopologyKey` list (names, schedules, sets, queries, resources, state predicates), `KalpaDynamicSystem` swaps `entry_ptr: Arc<AtomicPtr<()>>` atomically with zero Bevy `Schedule` rebuild.
4. **Atomic `.kratu` DAG cascade (`assets.rs`):** When `.kratu` files change on disk, `process_kratu_asset_events` computes the transitive dirty closure (`use` imports + reverse dependents), topologically sorts it, compiles **all** dirty modules first, and then commits them transactionally under `begin_startup_batch()`/`commit_startup_batch()`—rolling back cleanly to last-known-good (LKG) if any script fails.
5. **Mandatory 3-step eviction order (`evict_module_with_preserved_exports`):**
   - **Step 1:** Disarm systems, observers, state-transition systems, `OnceQueues`, and non-reexported Slot 11 exports, and remove `KalpaModSet(mod_id)` from all 6 schedules.
   - **Step 2:** Drop `ModCtxData` (`ModHeap` frees all slabs in O(1)) and `HostCtxData`.
   - **Step 3:** Release executable pages (`drop(libloading::Library)` + remove shadow-copied DLL, or `unsafe { jit.free_memory() }`).

### Outcomes

- Typos during live `.kratu` editing log structured Rustc-style diagnostics and leave the last-known-good module running uninterrupted.
- Hot-reloads that only edit system bodies incur zero schedule rebuilds.

---

## 6. `TalcLock` `ModHeap`, Surviving POD Entities & Resource Migration

### Intent

Give stateful Rust helper `.cdylib`s ordinary `Vec`/`HashMap`/scratch memory inside a byte-capped sandbox while keeping Kratu JIT 100% zero-heap and keeping all ECS entities alive across module unloads and reloads (no `DROP_PAGES` foreign-destructor tables).

### How It Delivers

- **`ModHeap` ([`crates/kalpa_runtime/src/ffi/mod_heap.rs`](crates/kalpa_runtime/src/ffi/mod_heap.rs)):** Wraps `talc::TalcLock<parking_lot::RawMutex, HostSlabSource>`, growing backing slabs geometrically from `64 KiB` up to `limit_bytes` (default `DEFAULT_MOD_HEAP_LIMIT = 16 MiB`). When `ModHeap` drops at `ModLifecycleFlush`, `HostSlabSource::drop` returns every claimed slab to `std::alloc::dealloc` in one O(1) pass regardless of leaked guest allocations.
- **Surviving POD Entities & Resource Migration ([`crates/kalpa_runtime/src/ffi/registry.rs`](crates/kalpa_runtime/src/ffi/registry.rs)):**
  - Every component/resource registered by Kratu or helper DLLs is pure POD (`drop = None`). Entities and components stay in Bevy's `World` when modules unload or reload.
  - Unchanged `schema_hash` reuses existing ECS columns and `IsResource` singletons with zero copying.
  - Changed Kratu **`resource` singletons** run `migrate_pod_fields`: allocate a fresh buffer seeded from `ComponentDesc.default_bytes` and `memcpy` every field whose `(name, type_hash, size)` matches from `old_offset -> new_offset`, preserving live-tuned configuration values across edits.
  - Changed `component` layouts return `ModLoadError::SchemaMismatch` (protecting live archetypes from partial layout corruption and spurious `Add`/`Remove` observer fires until explicit reset).

---

## 7. Hot/Cold Rendering Sync & COW `AbstractMaterial` (`crates/kalpa_sync`)

### Intent

Let scripts animate PBR colors, emissive values, and shader uniforms at high frame rates across thousands of entities without touching 792-byte asset path strings on hot ticks, contending on `Assets<T>` locks in `Update`/`FixedUpdate`, or leaking GPU bind groups when animating floats.

### How It Delivers

[`crates/kalpa_sync`](crates/kalpa_sync) splits GPU state into explicit hot and cold POD components synced exclusively in `PostUpdate` on `Changed<T>`, gated 1-to-1 with Bevy `0.20.1` subcrates via [`crates/kalpa`](crates/kalpa):

| Component | Size / Align | Cache Role | Mapped Bevy `0.20.1` Target |
|---|---:|---|---|
| `SurfaceParams` | `64 B / 4 B` | **Hot** (fits 1 × 64 B cache line) | `StandardMaterial` PBR fields + `cull_mode` + `shader_defs` + `uv_scale`/`uv_offset` |
| `ShaderUniforms` | `128 B / 4 B` | **Hot optional** (2 cache lines) | `@group(constants::MATERIAL_BIND_GROUP) @binding(100) kalpa_params` |
| `SurfaceAssets` | `792 B / 4 B` | **Cold** (separate ECS column) | `vert_shader`, `frag_shader`, `tex_paths[4]` (`@binding(101..=108)`) |
| `MeshSource` | `152 B / 4 B` | **Cold / On-change** | `Mesh3d` (Cuboid, Sphere, Plane3d, Cylinder, Capsule3d, Rectangle, or asset path) |
| `LightParams` | `36 B / 4 B` | **On-change** | `PointLight`, `DirectionalLight`, or `SpotLight` (`inner_angle`/`outer_angle`) |
| `CameraParams` | `48 B / 4 B` | **On-change** | `Camera3d`, `Camera2d`, `Camera`, `Hdr`, `Projection::Perspective`/`Orthographic` |

### Constraints & Order of Operations (`sync_surface_materials`)

1. **Unattached → Shared:** Entities without `MeshMaterial3d<AbstractMaterial>` compute `SurfaceMaterialKey::from_components` (normalizing `-0.0` → `+0.0` and NaNs before `f32::to_bits()`) and look up `SurfaceMaterialCache` (`HashMap<SurfaceMaterialKey, AssetId<AbstractMaterial>>` upgraded via `Assets::get_strong_handle`—since Bevy `0.20.1` has no `WeakHandle`, the cache never keeps dead materials alive). Static entities share one handle for GPU instancing.
2. **Shared → Owned (skip-fork on identical key, else COW fork once):** If `Changed<SurfaceParams | ShaderUniforms | SurfaceAssets>` yields the exact same canonical `SurfaceMaterialKey` (`cache.matches_handle`), `sync_surface_materials` skips COW forking completely; otherwise it allocates a dedicated `AbstractMaterial` once and attaches `OwnedMaterialHandle`, leaving sibling static entities untouched.
3. **Owned (In-place mutation):** Every subsequent animated frame mutates `Assets<AbstractMaterial>` in place via `materials.get_mut(&handle_comp.0)`—zero new asset allocations and zero bind-group leaks.
4. **Live `.wesl` specialization:** `KalpaShaderExt::specialize` overrides `descriptor.vertex.shader` / `descriptor.fragment.as_mut().shader` using weak-cached shader handles (`KalpaShaderKey`), and Bevy's `file_watcher` hot-reloads edited `.wesl` files automatically.

---

## 8. Non-Generic Dynamic States (`DynamicStates`)

### Intent

Bevy `0.20.1` `States`, `SubStates`, `OnEnter<S>`, `OnExit<S>`, and `DespawnOnExit<S>` are generic over a compile-time Rust enum `S`, which dynamic runtime scripts cannot monomorphize.

### How It Delivers

[`crates/kalpa_runtime/src/states.rs`](crates/kalpa_runtime/src/states.rs) provides `DynamicStates` + `KalpaDespawnOnExit` (`8 B`) driven by `kalpa_state_transition_system` inside Bevy's `StateTransition` schedule:

1. Applies queued root `CmdOpcode::SetState` requests (`flags == 0` → `set_if_different`; `flags == 1` → forced) sorted deterministically by `HandleId`.
2. Cascades dependent `SubState`s to a fixed point (`u32::MAX` stored in a heap-boxed `Box<u32>` `pod_slot` while inactive so FFI/JIT `res_ptr` pointers remain stable across reloads).
3. Despawns entities carrying `KalpaDespawnOnExit { state, variant }` for every exited `(state, variant)`.
4. Dispatches registered dynamic `OnExit` and `OnEnter` guest systems via `dispatch_state_transition_systems`.

When graduated with `kratu::transpile_rust`, these lower 1-to-1 to native Bevy `States`, `SubStates`, `NextState::set_if_different`, `OnEnter`/`OnExit`, and `DespawnOnExit<S>`.

---

## 9. Opt-In `bevy_ui` & `bevy_feathers` Sync, `KalpaPendingHostEvents`, and Scoped `observe(...)`

### Intent

Expose full Bevy `0.20.1` `bevy_ui`, `bevy_ui_widgets`, `bevy_input_focus`, `bevy_ui_render`, and `bevy_feathers` authoring inside `.kratu` scripts while keeping `crates/kratu`, `crates/kratu_lsp`, `crates/kalpa_runtime`, and non-UI builds of `crates/kalpa` 100% free of UI crate dependencies and keeping the 13-slot `KalpaHostApi` frozen.

### How It Delivers

1. **Strict Cargo Feature Isolation (`crates/kalpa_sync` + `crates/kalpa`):**
   - `bevy_ui` and `bevy_feathers` are purely opt-in features on `kalpa_sync` and `kalpa`. Headless and 3D-only builds (`kalpa --no-default-features --features 3d`) never link `bevy_ui` or `bevy_feathers` and emit feature-hint entries into `disabled_catalog`.
   - `crates/kalpa_runtime` remains UI-free: UI sync schemas, Bevy world registration callbacks (`SyncTypeMeta::register_in_world`), and direct-linked pure leaves (`ui::*`, `ui_pool::*`, `feathers_theme::*`) are supplied dynamically from `kalpa_sync`.
2. **POD Sync + Generational Host Pools (`UiPool`, `UiTheme`, `UiSlot`):**
   - Layout, spacing, grid tracks, borders, gradients, shadows, custom `.wesl` UI shaders (`AbstractUiMaterial` / `UiShaderParams` + `UiShaderAsset`), and Feathers containers/widgets are represented as pure `#[repr(C)]` POD components (`Drop::drop` is a no-op).
   - Dynamic strings (`EditableText`), select options, color swatches, gradient stops, and multi-layer shadows use generational handles (`UiTextHandle`, `UiSliceHandle`) stored inside the `extern opaque resource UiPool`.
   - Container chrome (`UiPane`, `UiDialog`, `UiSplitter`, etc.) uses `UiSlot` (`HEADER`, `BODY`, `FOOTER`, `LABEL`, `LEFT`, `RIGHT`, ...) with snapshot/detach/reattach helpers so widget structural rebuilds never destroy user child entities.
   - Bidirectional widgets (`UiSlider`, `UiCheckbox`, `UiToggleSwitch`, `UiRadioGroup`, `UiTextInput`, `UiNumberInput`, `UiFocusState`, `UiScroll`) use `UiLastSynced*` / `Local` guards to eliminate `Changed<T>` sync ping-pong, and `propagate_inherited_theme_text_colors` propagates `InheritableThemeTextColor` -> `ThemedText` descendants cleanly across runtime theme switches.
3. **UI-Agnostic Event Forwarding (`KalpaPendingHostEvents`):**
   - `bevy_ui_widgets` observers in `kalpa_sync` write POD state back into widget components and push raw `#[repr(C)]` bytes into the unconditional `KalpaPendingHostEvents` resource (`crate::kalpa_sync`). `kalpa_runtime`'s `forward_host_entity_events` drains this queue in `PostUpdate` and dispatches dynamic `EntityEvent` triggers into Kratu observers.
4. **Scoped Entity Observers & `stop_propagation()`:**
   - Scripts attach template `on` handlers directly in `spawn { ..., observe(handler) }` or `insert(e, { observe(handler) })`. Both `compile_jit` (via `CmdOpcode::Observe` + `OBS_FLAG_TEMPLATE`) and `transpile_rust` (`commands.spawn(...).observe(handler)`) behave identically.
   - Calling `stop_propagation()` inside an `on` observer sets `OBS_CTX_STOP_PROPAGATE` in the JIT observer header (or emits `ev.propagate(false)` in graduated Rust), halting `ChildOf` ancestor bubbling immediately.

