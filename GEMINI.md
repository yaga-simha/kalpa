# Workspace Control Rules (`kalpa`)

`kalpa` is a single-workspace Rust monorepo for the **Kalpa** Bevy-native live-scripting runtime and **Kratu** (`.kratu`) declarative ECS DSL. **Kratu scripting is the entry point.**

---

## 1. Context & Skill Routing (CRITICAL)

- **Read ONLY what your crate needs:** Start with your crate's `GEMINI.md`, your assigned section of [`CONTRACTS.md`](CONTRACTS.md), and 1 workspace skill. (Orchestrators also read [`SPEC.md`](SPEC.md) and [`SWARM_BRIEF.md`](SWARM_BRIEF.md).)
- **DO NOT activate legacy global `bamabi` skills** (`rust-federated-workspace-hygiene`, `rust-polyglot-c-abi`, `rust-ffi-formal-verification`, `bevy-ecs-native-modding`, `rust-bevy-profiling`) during Slices 1–3. They target an obsolete 534k-LOC federated stack and will re-introduce Kani/Miri/s390x/C++17/Zig/DROP_PAGES bloat.
- **Use `kalpa`'s 7 workspace-local skills** under `.agents/skills/`:
  - `kalpa-swarm-orchestration` (Neon Orchestrator Kratu-first wave fan-out & circuit breakers)
  - `kalpa-rust-bloat-guard` (compile-time, dependency, and `target/` storage discipline)
  - `kalpa-abi-and-runtime` (`kalpa_abi`, 64 B `ChunkView` / 32 B `ColView`, 16 B `CmdBuf`, `TalcLock` `ModHeap`, hot/cold `AbstractMaterial` COW sync, `ModLifecycleFlush`, `OncePre`/`OncePost`, Bevy `0.20.1` `.wesl` + `bevy_feathers` refs)
  - `kratu-compiler-and-transpile` (`crates/kratu` CST/sema/MIR/4 zero-magic ECS passes/scalar `cranelift-jit` + direct-linked leaves in Slice 2 → `f32x4` SIMD + minimax in Slice 4/standalone Rust transpile)
  - `kalpa-slice-verification` (phase-appropriate build/test checks)
  - `kalpa-profiling-and-perf` (`[profile.profiling]`, Apple Instruments `xctrace`, `samply`, `lldb`, opt-in `hotpath`, `criterion`, Linux Valgrind/Callgrind)
  - `kratu-zed-tooling` (Slice 5 last-rung thin synchronous `kratu_lsp` + Zed Tree-sitter extension)

---

## 2. Hard Architectural Invariants (Zero Blind Decisions)

If a task appears to violate ANY rule below, **STOP and escalate**—never improvise around them:

1. **13-Slot ABI Freeze:** `KalpaHostApi` has **exactly 13 slots (`0..=12`)** (`CONTRACTS.md §1`). Never add a 14th slot. New commands go in 16 B-aligned `CmdBuf` opcodes; `messages<M>()` reads unify via `QUERY_KIND_MESSAGE` over `ChunkView`; non-POD render/asset properties go in split hot/cold `PostUpdate` sync components; external math/engines go through direct-linked pure leaf symbols or zero-atomic Slot 11 (`call_exported`).
2. **Strict `unsafe` Quarantine:** `crates/kalpa_sync`, `crates/kratu`, `crates/kratu_lsp`, `examples/sandbox`, and all high-level `crates/kalpa_runtime` modules MUST keep `#![forbid(unsafe_code)]`. All `unsafe` lives strictly in `crates/kalpa_abi` and `crates/kalpa_runtime/src/ffi/` (`<1,000 LOC` total), with `// SAFETY:` on every block and `# Safety` on every `unsafe fn`.
3. **Zero Non-Test Panics:** Never use `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, or `unreachable!()` outside `#[cfg(test)]` and `tests/`. Live reloads MUST compile-before-swap (keeping the last-known-good module running on any error).
4. **Parallelism & Safe-Point Rules:** Host Bevy `ComputeTaskPool` drives unified push iteration via Slot 2 (`for_each_chunk` with per-worker `WorkerSysCtx` and `ChunkCallbackFn -> u64` dirty mask + `CHUNK_STOP` bit `63` for Bevy `0.20.1` `Column::get_summary_tick()`). Never introduce runtime `reflect_op`, `&mut Assets<T>` locks, or per-call Slot 11 atomics into `Update`/`FixedUpdate`. All schedule mutations, reloads (in-place `SystemEntryFn` swap when topology unchanged + `resource` field migration), `OncePre`/`OncePost` teardowns, and `TalcLock` `ModHeap` evictions execute strictly at `ModLifecycleFlush` (after `Last`).
5. **Hard Out-of-Scope Guardrail (Run 1):** **Kratu scripting + `KalpaPlugin` is the entry point.** Keep OUT of Run 1: **a standalone `kalpa_workbench` crate**, **`bevy_egui` anywhere**, **any UI crate inside `kalpa_sync` or `kalpa_runtime`**, auto-generated `FieldDesc` UI, live multi-archetype `component` resizing migration, `@template`/`observe` templates, custom `schedule ... in ...` declarations, Slot 10 async `spawn_task`, speculative magic `@cold`/`@soa` splitting before Slice 4 profiling, Swift, 3-tier capabilities, Geometry/Compute/Mesh shaders, `cranelift-object` custom relocators, `.bsn` file export, **Zed live debugger / debug IPC / DAP** (post-Slice-5 stretch goal), `SubApp`/`Extract`, pure-math prelude bloat, and multi-repo splits. *(Native **`bevy_feathers`** belongs ONLY in `examples/sandbox` as the game/developer's starter UI augmented live by Kratu scripts!)*

---

## 3. Rust Compile-Time & Storage Bloat Prevention

1. **Single Workspace `target/`:** Never add a nested `[workspace]` inside `examples/` or `tests/` (only `editors/zed` and `editors/tree-sitter-kratu` are excluded for Wasm/Tree-sitter toolchains).
2. **Strict Crate Isolation (6 Native Crates):**
   - `kalpa_abi`: `#![no_std]`, **0 external dependencies**.
   - `kalpa_sync`: **`#![forbid(unsafe_code)]`, 0 UI crate dependencies, 0 runtime/JIT dependencies** (depends ONLY on `kalpa_abi` + `bevy`).
   - `kalpa_runtime`: **0 UI crate dependencies** (`bevy_feathers`, `bevy_ui`, `bevy_scene`, `bevy_egui` MUST NOT appear in `cargo tree -p kalpa_runtime`).
   - `kratu`: **0 `bevy*` dependencies**.
   - `kratu_lsp`: **0 `bevy*`, 0 `tokio`, 0 `salsa` dependencies**.
   - `examples/sandbox`: Living 3D starter app built on native **`bevy_feathers`** + `KalpaPlugin` (developer starter HUD + keyboard transport + `tracing` logs, augmented live by `.kratu` scripts; **0 `bevy_egui`**).
3. **Minimal Dependencies & Feature Gates:** Keep `default-features = false` on `bevy`, `talc`, `tracing-subscriber`, `hotpath`, `criterion`, and `ed25519-dalek`. Keep `hotpath` behind opt-in `profiling*` features, `kratu` behind `kratu-jit`, `ed25519-dalek` behind `signed-mods`, and `criterion` out of crate `[dev-dependencies]` until Slice 4.
4. **Targeted Checks:** Run `cargo check -p <crate>` / `cargo test -p <crate>` during inner loops and `cargo clippy --workspace --lib --tests -- -D warnings` at Slices 1–3 gates. Formal verification (Miri/Kani/Loom) activates ONLY at **Slice 4** on the frozen `unsafe` core.
