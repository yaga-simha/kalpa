---
name: kalpa-abi-and-runtime
description: >-
  Guides implementation of crates/kalpa_abi and crates/kalpa_runtime, covering
  the frozen 13-slot ABI, 64B ChunkView / 32B ColView parallel push with Bevy
  0.20.1 summary_tick updates, 16B CmdBuf replay with TempSlot trees, TalcLock
  v5 ModHeap sandboxing, hot/cold AbstractMaterial COW sync with live .wesl
  hot-reload, ModLifecycleFlush in-place swaps, OncePre/OncePost anchors, and
  quarantined unsafe JITModule lifecycle management. Use when implementing or
  modifying ABI or Bevy runtime code.
---

# Kalpa ABI & Host Runtime Implementation Runbook

Always read [`CONTRACTS.md`](../../../CONTRACTS.md) and [`references/bevy_020_wesl.md`](./references/bevy_020_wesl.md) before writing code so all struct layouts, discriminants, Bevy `0.20.1` WESL bindings (`@group(constants::MATERIAL_BIND_GROUP)`), and Bevy `0.20.1` ECS internals match across workers.

## 1. `crates/kalpa_abi` Rules (Zero External Deps, `#![no_std]`)
1. Implement the exact **13-slot** `112 B KalpaHostApi` (`0..=12` with unified Slot 2 `for_each_chunk` + `FOR_EACH_SEQ`/`FOR_EACH_PAR`/`CHUNK_STOP`), `KalpaResult`, `StrView`, `InlineStr<N>`, `HandleId`, `EntityBits`, `TransformLayout` (24 B), `ColView` (32 B), `ChunkView` (64 B, `col_count <= 63`), `FieldDesc` (40 B: `type_hash` + `0..=21` tags), `ComponentDesc` (64 B: `default_bytes` + `required_comps`), `StateDesc` (48 B), `SystemDesc` (128 B: `schedule_state_*` + `when_state_*` + `ResourceAccessDesc`), `ObserverDesc` (64 B), `ModuleDesc` (88 B), `CmdBuf` (24 B, 16 B-aligned slabs), `QUERY_KIND_MESSAGE`, 16 B `CmdHeader`/`CmdCompHeader`/`CmdOpcode`, and `CmdWriter`/`KalpaCmd` from `CONTRACTS.md §1`.
2. Add compile-time `const _: () = { assert!(size_of::<...>() == ...); assert!(offset_of!(...) == ...); };` checks for every `#[repr(C)]` struct.
3. Keep `include/kalpa_abi.h` (strict C99/C11) in exact sync with Rust structs — **never** emit a hardcoded C99 `struct Transform` (since Bevy `Transform` is `#[repr(Rust)]`).

## 2. `crates/kalpa_sync` & `crates/kalpa_runtime` Safe Modules (`#![forbid(unsafe_code)]`)
Keep all high-level Bevy logic 100% safe Rust (**ZERO UI / `bevy_feathers` / `bevy_ui` / `bevy_scene` / `bevy_egui` in `kalpa_sync` or `kalpa_runtime`** — starter `bevy_feathers` UI lives strictly in `examples/sandbox`, referencing [`references/bevy_feathers_020.md`](./references/bevy_feathers_020.md)):
- **Host Resources & Dynamic States (`First`, `FixedFirst`, `PreUpdate`, `StateTransition`):** Refresh `FrameTime` contextually in `First` (`Time<Virtual>`) AND `FixedFirst` (`Time<Fixed>`, restored after `FixedMain`); sync `InputSnapshot` in `PreUpdate`; publish runtime `TransformLayout` (`offset_of!`) for Slot 4; run non-generic `DynamicStates` + `KalpaDespawnOnExit` (`8 B`) inside Bevy's `StateTransition` schedule (`SystemDesc.schedule_state_*` for `OnEnter`/`OnExit`, `when_state_*` for `in_state`).
- **Direct POD vs. Shared `crates/kalpa_sync` (`PostUpdate`, `Changed<T>`):**
  - Real Bevy `Transform` and read-only `GlobalTransform` (`64 B` `Affine3A`) are accessed directly; `EntityName(InlineStr<64>)` bi-syncs with `Name`, alongside `KalpaDespawnOnExit` and `AppExit`.
  - Keep rendering sync in shared ~200-LOC `crates/kalpa_sync` (re-exported by `kalpa_runtime`): **hot** `SurfaceParams` (48 B) + optional `ShaderUniforms` (128 B) + **cold** `SurfaceAssets` (792 B), `MeshSource`, `LightParams`, `CameraParams`, `AbstractMaterial`, `SurfaceMaterialCache`, and `KalpaSyncPlugin`. **Do NOT derive `Reflect`**.
- **Single-Struct COW `AbstractMaterial`:**
  - Define `pub type AbstractMaterial = ExtendedMaterial<StandardMaterial, KalpaShaderExt>;` (NO enum!).
  - `KalpaShaderExt` carries `vert_shader`/`frag_shader: Option<Handle<Shader>>`, `params: [Vec4; 8]`, `tex0..tex3: Option<Handle<Image>>`, and `#[bind_group_data(KalpaShaderKey)]`.
  - Override `descriptor.vertex.shader` / `descriptor.fragment.as_mut().shader` in `MaterialExtension::specialize(...)` only when `Some`.
  - **`SurfaceMaterialCache` (Zero Animated VRAM Leak; NO `WeakHandle` in Bevy `0.20.1`):** Deduplicate static materials via `HashMap<SurfaceMaterialKey, AssetId<AbstractMaterial>>` upgraded with `assets.get_strong_handle(id)` (pruning stale entries on `None`) for GPU instancing; on hot `SurfaceParams`/`ShaderUniforms` mutation of a shared handle, COW-fork ONCE into an owned handle (tagging `OwnedMaterialHandle`) and mutate `Assets<AbstractMaterial>` **in-place** on subsequent frames.
  - Vertex + Fragment `.wesl`/`.wgsl` ONLY (no Geometry/Compute/Mesh shaders).
- **Safe-Point & Singleton Execution:**
  - Insert `ModLifecycleFlush` immediately after `Last` in `MainScheduleOrder`.
  - Register **two permanent anchors** per target schedule (`OncePre` before `KalpaDynamicSet`, `OncePost` after `KalpaDynamicSet` as default, selected via `OncePhase`), each gated by `run_if(once_queue_non_empty)` — never mutate/rebuild schedules for `once` scripts.
  - Wire `SimTransport { paused, step_once }` cleanly to simulation schedules and `ScheduleControl` (atomic `enabled` toggle + flush-time reorder).
  - Register `KalpaLogLayer` (`tracing_subscriber::Layer`) feeding stdout + file + `LogRingBuffer` (cap 512).

## 3. Quarantined `unsafe` Kernel (`crates/kalpa_runtime/src/ffi/`, Target `<1,000 LOC`)
All `unsafe` code MUST stay inside `src/ffi/` with `// SAFETY:` on every block:
1. **`ModHeap` (`talc` v5):** Wrap 2-param `talc::TalcLock<parking_lot::RawMutex, HostSlabSource>` (`talc = "5"` **`Source` trait**, NOT v4 `OomHandler`; `talc` & `parking_lot` share `lock_api = "0.4"`), growing host slabs geometrically from `64 KiB` up to `limit_bytes` (default `16 MiB`). Dropping `ModHeap` reclaims 100% of slabs in O(1).
2. **Unified Slot 2 `for_each_chunk`, Lazy `entity_get` & Persistent Message Cursors:** Register dense Kratu components with `summary_tick = true` (`false` on `@sparse`) and `require(...)` via `RequiredComponentsRegistrator::register_required_dynamic_with` (`ComponentDesc.default_bytes`). Slot 2 `for_each_chunk` (`FOR_EACH_SEQ` or `FOR_EACH_PAR`) creates a stack `WorkerSysCtx` (`&SharedSysData`, worker-local 16 B `CmdBuf`, reusable `Vec<*mut u8>` for `COL_FLAG_SPARSE`), asserts `size_of::<UnsafeCell<Tick>>() == 4 && align_of::<UnsafeCell<Tick>>() == 4`, backs `QUERY_KIND_MESSAGE` with `DynamicMessageQueue` (persisting cursors by `(mod, sys, msg_hash)`), bumps `Column::get_summary_tick()` once per chunk when `Some` for set bits `0..=62` of `ChunkCallbackFn -> u64` (stopping on `CHUNK_STOP` bit `63`), and in Slot 5 `entity_get` stamps `changed_tick` + `summary_tick` **only when `is_mut == 1`**. Slots 3 (`iter_next_chunk`) and 10 (`spawn_task`) return `ERR_UNSUPPORTED` in Run 1.
3. **Re-Entrant `System::apply_deferred` 16 B `CmdBuf` Replay (`MAX_OBSERVER_DEPTH = 16`):** Dynamic systems report `System::has_deferred() -> true` and replay `CmdBuf` inside `System::apply_deferred`, allocating fresh nested `CmdBuf` slabs for synchronous observers inside a bounded flush loop capped at `MAX_OBSERVER_DEPTH = 16`. Validate bounds + 16 B alignment; decode `EntityBits` with `Entity::try_from_bits(bits)`; pass zero-copy `OwningPtr` into `EntityWorldMut::insert_by_ids`.
4. **Zero-Atomic Synchronous Slot 11, Resource POD Migration & Safe Unload (`ffi/jit_loader.rs`):**
   - Synchronous Slot 11 (`call_exported`) uses zero per-call atomics (unloads run strictly at `ModLifecycleFlush` after `Last`).
   - On Kratu **`resource` singleton** `schema_hash` changes, migrate in-place (~30 LOC at `ModLifecycleFlush`) by initializing from `ComponentDesc.default_bytes` and `memcpy`ing matching `(name, type_hash, size)` fields (`old_offset -> new_offset`); resized `component` layouts return `ModLoadError::SchemaMismatch` (resolved on explicit `R` soft-reset).
   - Fast-path hot-reload swaps `SystemEntryFn` pointers **in-place** when topology & `FilteredAccessSet` are unchanged (zero `Schedule` rebuild).
   - **Mandatory eviction order at `ModLifecycleFlush`:**
     1. Disarm systems/observers.
     2. Drop `TalcLock` `ModHeap` slabs in O(1) (surviving POD entities stay untouched—zero `DROP_PAGES`!).
     3. Call `unsafe { jit_module.free_memory() }` (or drop `libloading::Library`).

## 4. Battle-Tested Soundness & Performance Habits (Reused From Prior Prototype)
Apply these exact proven patterns from `SPEC.md §3` (zero bloat):
- **Leased-schedule guard:** Defer lifecycle ops into `PendingModLifecycleOps` unless `leased ⊆ {ModLifecycleFlush, Main} && (ModLifecycleFlush ∈ leased || Main ∉ leased)`; reject direct leased-schedule calls with `ModLoadError::ScheduleLeased`.
- **Single-archetype placement:** Replay `CmdOpcode::Spawn` / `SpawnBatch` via Bevy's `EntityWorldMut::insert_by_ids` so `#[require]`, `ComponentHooks`, and `ChildOf` work in one archetype move.
- **Resource reload reuse:** On unchanged POD `Resource` schema hash, reuse `world.resource_entities().get(component_id)` rather than removing and spawning a duplicate `IsResource` entity.
- **macOS stack-probe limit:** Keep stack scratch buffers (Slot 12 log formatting) `<= 512 B` (`#[repr(C, align(16))]`) to avoid `___chkstk_darwin` probes.
- **Padding/niche-safe FFI:** Copy POD bytes via `MaybeUninit<u8>` (never `&[u8]` over padding), normalize `(NULL, 0)` slices to `NonNull::dangling()`, use `u8` (never Rust `bool`), clamp `DynamicMessageQueue` batch drains (`isize::MAX / elem_size`, `.take(max_count)`), keep all `extern "C"` slots strictly `nounwind`, and shadow-copy `.cdylib` files on reload.

## 5. Verification
```bash
cargo clippy -p kalpa_abi -p kalpa_runtime --lib --tests -- -D warnings
cargo test -p kalpa_abi -p kalpa_runtime
```
