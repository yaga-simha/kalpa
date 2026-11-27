---
name: kratu-compiler-and-transpile
description: >-
  Guides implementation of crates/kratu: lossless CST/AST preserving @meta,
  sema enforcing the 9 Bevy/ECS primitives and fluent chains (no while/loop/
  recursion, explicit hot/cold components, HostTypeSchema default_bytes),
  state/substate/fsm desugaring, the 4 zero-magic ECS MIR optimization passes,
  clean scalar cranelift-jit compilation (upgraded to f32x4 SIMD + inline
  minimax sin/cos in Slice 4; zero unsafe), and standalone idiomatic Bevy Rust
  transpilation with inline mod kalpa_sync. Use when implementing or editing
  crates/kratu.
---

# Kratu Compiler, `cranelift-jit` & Rust Transpiler Runbook

Read [`KRATU_SPEC.md`](../../../KRATU_SPEC.md) and [`CONTRACTS.md §3`](../../../CONTRACTS.md) before writing code.

## 1. Non-Negotiable Crate Invariants
- **`#![forbid(unsafe_code)]`** across the entire `crates/kratu` crate.
- **ZERO `bevy*` dependencies** (`cargo tree -p kratu | grep -i bevy` MUST be empty).
- **No stdlib/math bloat:** Only primitive arithmetic + basic scalar/vec ops (`min`/`max`/`clamp`/`mix`/`sin`/`cos`/`sqrt`/`abs`/`dot`/`cross`/`normalize`/`length`); specialized math/RNG binds via `extern fn`.
- **No forbidden language features:** Never add speculative magic `@cold`/`@soa` splitting (only re-evaluate in Slice 4 if profiler data proves Kratu prototype components regress `> 1.15×`), `while`, `loop`, recursion, SI units, stackless coroutines (`timeline`/`task`), CSR spatial grids, networking/`@authority`, `SubApp`, or bidirectional Graph-IR JSON editors.

## 2. Pipeline Architecture (Keep Lean & Linear)
1. **Frontend (`src/syntax/`):**
   - `logos` lexer + error-recovering `rowan` lossless CST preserving all whitespace, comments, and `@meta(k: v, ...)` attributes for future visual graph tools.
2. **Semantic Analysis (`src/sema/`):**
   - Enforce the **9 irreducible Bevy/ECS primitives** (explicit hot/cold `component`/`require`, `tag`, `resource`, `state`/`substate`, single-header-query `fsm` sugar, immutable source-side POD `relation`, global `event` vs targeted `entity event` + `on`/`on add<C>`/`on remove<C>`, `message`, `insert`/`remove`/`despawn`/`.for_each` fluent chains, `once`/`assert!`, `extern`).
   - Emit a lint warning (`W0101`) if a script exceeds 300 lines, and `W0104` if a dense component exceeds `64 B`.
   - Reject unbounded loops (`while`/`loop`), recursive call graphs, `&mut` on `ChildOf`/Kratu `relation`/`GlobalTransform`, non-disjoint nested `.entity(id)` borrows (`E0201`), sending+reading the same `message M` in one `sys` (`E0201`), and `@par` + `send`/`.send` (`E0202`) statically.
   - Enforce `SystemParam`-aligned scope: `sys`, `on`, and `fsm` declarations are decoupled from schedule wiring (wired in separate `schedule { set / chain / once }` blocks over standard Bevy schedules + `OnEnter`/`OnExit`); singleton resources are declared explicitly as `&Res` / `&mut Res` parameters in the header (`ResourceAccessDesc`).
   - Emit structured `Diagnostic` values and render Rustc-style captured-snippet diagnostics via a tiny ~70-LOC pure-Rust `Diagnostic::render(file, src)` (**ZERO** external diagnostic crates like `ariadne`/`miette`!).
   - Compute `40 B FieldDesc` (`type_hash` + `0..=21` tags) and `64 B ComponentDesc` (`default_bytes` + `required_comps`); encode `Option<Entity>` in JIT using Kratu's POD ABI sentinel `EntityBits(0)` (`8 B`), `Option<bool>` as `1 B`, and `Option<Enum>` as `1 B` (`255 = None`); initialize omitted fields in partial struct literals from declared defaults or `HostTypeSchema::default_bytes`.
   - Desugar `fsm Name ... for entity query(...) { ... }` (~45 LOC, zero magic optional widening!) into a pure POD `#[repr(u8)] enum` component + one fused fluent query pass.
3. **MIR + 4 Zero-Magic ECS-Native Optimization Passes (`src/mir/`):**
   - Lower fluent chains (`query().with().without().changed().filter().probe().<sink>()` and `messages<M>()...`) into SSA CFG MIR and execute the **4 passes** in order:
     1. **Chunk-Loop Fusion, Loop-Invariant Hoisting & Unified Slot 2 Push:** Fuse fluent stages into one contiguous `noalias` slice loop over `64 B ChunkView` (`col_count <= 63`); enable Auto-`@par` (`FOR_EACH_PAR`) ONLY on ECS-command/message-free `.update`/`.count`/`.any` chains (`FOR_EACH_SEQ` otherwise; `CHUNK_STOP` bit `63` for `.any()`).
     2. **Selective `Changed<T>` Marking + `u64` Dirty Mask:** Read mutable columns untracked, stamp `*changed_ticks.add(i) = this_run_tick` *only* on rows passing `.filter(...)` / `if` guards that actually mutate (and call `entity_get(..., is_mut = 1)` lazily on `.entity(target)`), returning dirty column bits `0..=62` from `ChunkCallbackFn`.
     3. **Static `FilteredAccessSet` / `ParamSet` Inference & `?T` Hoisting:** Compute exact `FilteredAccessSet` (queries + `ResourceAccessDesc`), mark conflicting sequential queries for `ParamSet` lowering on Rust transpile, and hoist optional `?&T` / `?&mut T` null checks outside inner row loops.
     4. **`spawn` / `insert` Batch Coalescing:** Lower `.spawn(...)` chains and bounded `0..N` spawn loops into 16 B-aligned `CmdOpcode::SpawnBatch` (JIT) / `commands.spawn_batch(...)` (Rust), and nested `spawn { ... children [...] }` + `insert(e, { ... })` into `TempSlot` `CmdOpcode::Spawn` / `CmdOpcode::Insert` records.
   - Strip `.probe(...)` and `debug::gizmo_*` completely when `BuildProfile::Release` or `transpile_rust` is selected.
4. **In-Memory `cranelift-jit` Backend (`src/jit/`):**
   - Target `cranelift_jit::JITModule` (`cranelift-jit = "0.135.10"`).
   - Register ONLY the 13 host ABI symbols + direct-linked typed pure host/helper leaf symbols passed via `host_api_syms` (never `libc`!).
   - **Mandatory 100% Zero-Heap & Zero-Trap IR:** Kratu JIT never calls Slots 7–10 (`<= 512 B` stack log scratch truncates cleanly) and NEVER emits Cranelift `trap`/`trapz`/`trapnz` or unguarded `sdiv`/`udiv`/`srem`/`urem`! Guard integer `/` and `%`, guard `arr[i]`, and decrement a single per-invocation register-held `loop_fuel: u32 = 65_536` on every `for` back-edge across all nesting depths.
   - **Slice 2:** Emit clean scalar `f32` Cranelift IR for `vec`/`quat` and call direct-linked host Rust pure leaf symbols for `sin`/`cos`/`quat_from_euler`.
   - **Slice 4 (Profiler-Verified `F32X4` & Profiler-Gated Minimax):** Upgrade hot vector loops to explicit Cranelift **`f32x4` SIMD IR** (full 16 B loads/stores only on 16 B-aligned `vec4`/`quat`/`mat4`; **`12 B vec3` MUST load/store strictly as `8 B + 4 B`**), gating inline minimax `sin`/`cos` IR on Criterion proving leaf-call overhead breaches `≤ 1.15×` native.
   - Lower `CmdBuf` writes with exact **16-byte record and component payload alignment** (`CmdHeader` + `CmdCompHeader` + `TempSlot`, with `SpawnBatch` using exact `size_of::<T>()` stride).
   - Finalize definitions, drop Cranelift `Context` immediately, and return safe `CompiledKratuModule`—NEVER call `transmute` or `free_memory()` inside `crates/kratu`.
5. **Standalone Bevy Rust Transpiler (`src/transpile/`):**
   - Lower `FrameTime` → `Res<Time>`/`Time<Fixed>`, `InputSnapshot` → `ButtonInput`, `EntityName` → `Name`, `Transform`/`GlobalTransform` → `Transform`/`GlobalTransform`, `DespawnOnExit` → `DespawnOnExit`, `AppExit` → `AppExit`, `relation` → paired `#[relationship]`/`#[relationship_target]`, `entity event` → `#[derive(EntityEvent)]` + `#[event_target] pub __kratu_target: Entity` + `On<E>`, `on add<C>`/`on remove<C>` → `On<Add<C>>`/`On<Remove<C>>`, `insert`/`remove`/`despawn` → `try_insert`/`try_remove`/`try_despawn`, `set_state` → `NextState::set_if_different`, and `messages<M>()` → `MessageReader`/`MessageWriter`.
   - Whenever a script uses `SurfaceParams`/`ShaderUniforms`/`SurfaceAssets`/`MeshSource`/`LightParams`/`CameraParams`, emit `use kalpa_sync::{KalpaSyncPlugin, ...};` against the shared ~200-LOC UI-free `crates/kalpa_sync` crate (**zero string-templated `MaterialExtension` code and zero `kalpa_runtime` dependency**; pure-ECS scripts graduate with zero extra crate dependencies!).
   - Emit `#![forbid(unsafe_code)]`, `#[component(summary_tick)]` on dense Kratu components, `Query`, `ParamSet`, `par_iter_mut` / `ParallelCommands`, `commands.spawn` + `children!`, `commands.spawn_batch`, `bevy::log::*`, and `Plugin` with **zero `CmdBuf` and zero `kalpa_runtime` imports**.
   - Parity bar: **semantic/behavioral equivalence** (never add bit-exact float lockstep machinery).

## 3. Verification
```bash
cargo tree -p kratu | grep -i bevy && echo "ERROR: bevy leaked!" || echo "OK: zero bevy"
cargo clippy -p kratu --lib --tests -- -D warnings
cargo test -p kratu
```
