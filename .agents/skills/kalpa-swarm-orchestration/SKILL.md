---
name: kalpa-swarm-orchestration
description: >-
  Guides the Gemini Neon Orchestrator when running a /swarm in the kalpa
  workspace to coordinate parallel Gemini Hydrogen executors across Slices 1
  through 5 (Kratu-first) with zero merge drift, strict contract-first fan-out,
  and hard anti-bloat circuit breakers. Use whenever coordinating multi-worker
  parallel implementation in kalpa.
---

# Kalpa Swarm Orchestration (Neon Orchestrator Runbook — Kratu-First)

Use this procedure to spin up parallel **Gemini Hydrogen** executors cleanly with minimal thinking overhead and zero cross-worker interface drift.

## 1. Pre-Flight Checklist (Before Spawning Any Worker)
1. Confirm the active slice in [`SWARM_BRIEF.md`](../../../SWARM_BRIEF.md) (`Slice 1` -> `Slice 2` -> `Slice 3` -> `Slice 4` -> `Slice 5`). Never skip slices.
2. Verify [`CONTRACTS.md`](../../../CONTRACTS.md) specifies every shared Rust struct, enum discriminant, resource, and plugin signature needed for the active slice.
3. **Never** load legacy global `bamabi` skills during Slices 1–3.
4. Keep Hydrogen worker prompts tight: point each worker to **only 2–3 files** (its crate `GEMINI.md`, its assigned `CONTRACTS.md` section, and 1 skill) plus explicit LOC targets.

## 2. Two-Phase Parallel Fan-Out Pattern (Zero Drift)

### Phase A — Wave 0 Contract Freeze (Sequential Gate)
Never fan out parallel writers until the shared interface compiles:
- **Slice 1 Wave 0:** Land `crates/kalpa_abi` **AND** thin `crates/kalpa_sync/src/lib.rs` + `crates/kalpa_runtime/src/{lib,types}.rs` stubs (`abi-and-runtime-contracts`) before fanning out `runtime-sync` + `runtime-ffi` + `sandbox-shader`!
- **Slice 2 Wave 0:** Land `HostSchema` (`default_bytes`) + `MirModule` + `CompiledKratuModule` stubs (`kratu-contracts`) before fanning out `kratu-frontend` and `kratu-jit` in parallel!

### Phase B — Disjoint Parallel Fan-Out (`workspace: "share"` for Concurrent Writers)
- Assign **strictly disjoint crate/directory ownership** so no two workers edit the same file:
  - `abi-and-runtime-contracts` (Wave 0) -> `crates/kalpa_abi/**` + `crates/kalpa_sync/src/lib.rs` + `crates/kalpa_runtime/src/{lib,types}.rs`
  - `runtime-sync` / `runtime-ffi` -> `crates/kalpa_sync/src/**` + `crates/kalpa_runtime/src/{states,lifecycle,logging}.rs` vs `crates/kalpa_runtime/src/ffi/**`
  - `helper-dll-fixture` -> `crates/kalpa_runtime/tests/**`
  - `kratu-frontend` / `kratu-jit` / `kratu-transpile` -> `crates/kratu/src/{syntax,sema,mir}/**` vs `crates/kratu/src/jit/**` vs `crates/kratu/src/transpile/**`
  - `sandbox-app` / `sandbox-shader` -> `examples/sandbox/src/**` vs `examples/sandbox/assets/**`
  - `kratu-lsp-server` / `zed-extension` (Slice 5) -> `crates/kratu_lsp/**` vs `editors/**`

## 3. Hard Stop-and-Escalate Circuit Breakers
Reject or pause a worker immediately if it proposes ANY of the following:
- Adding a 14th slot to `KalpaHostApi` (route via 16 B `CmdBuf`, `QUERY_KIND_MESSAGE`, hot/cold `PostUpdate` sync, or direct-linked/zero-atomic Slot 11).
- Adding any `bevy*` dependency to `kalpa_abi`, `kratu`, or `kratu_lsp`.
- Adding a standalone `kalpa_workbench` crate, `bevy_egui` anywhere, any UI crate inside `kalpa_runtime`, or auto-generated `FieldDesc` UI (starter native `bevy_feathers` HUD lives ONLY in `examples/sandbox`!).
- Adding speculative magic `@cold`/`@soa` splitting or custom `f32x4`/minimax Cranelift IR in Slices 1–3 (defer both to Slice 4 profiler-gated work!).
- Adding per-call atomic refcounting to synchronous Slot 11 (`call_exported`), or hardcoding `#[repr(Rust)]` `Transform` in `kalpa_abi.h`.
- Adding an isolated `[workspace]` table inside `examples/` or `tests/` (only `editors/zed` and `editors/tree-sitter-kratu` are excluded for Wasm/Tree-sitter toolchains).
- Adding `tokio`, `salsa`, `tower-lsp`, `syn`, `quote`, Swift bindings, Compute/Mesh shaders, `.bsn` export, **Zed live debugger / debug IPC / DAP** (post-Slice-5 stretch goal!), 3-tier capabilities, or Kani/Miri/Loom before Slice 4.
- Putting `unsafe` outside `kalpa_abi` or `kalpa_runtime/src/ffi/`.

## 4. Slice Merge & Gate
Once all workers for a slice finish:
1. Merge their changes into the main workspace.
2. Activate `kalpa-slice-verification` and run the single slice gate (`fmt` + `clippy` + `test` + bloat checks).
3. Update `SWARM_BRIEF.md` slice status before opening the next slice.
