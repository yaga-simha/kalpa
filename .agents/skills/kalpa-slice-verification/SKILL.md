---
name: kalpa-slice-verification
description: >-
  Runs phase-appropriate verification gates for the kalpa workspace without
  triggering premature formal-verification or compile-time bloat. Use at the
  end of every slice (Slice 1, 2, 3, 4, 5) before declaring work done.
---

# Kalpa Phase-Appropriate Slice Verification (Kratu-First)

Match verification weight strictly to the active slice so prototyping stays fast and formal proofs run only on the frozen `unsafe` core.

## Slices 1, 2, 3, and 5 Gate (Fast & Mandatory)
Run in a single shell pass after merging a slice (uses `--lib --tests` in Slices 1–3 so Criterion benches are never compiled prematurely):

```bash
cargo fmt --all -- --check \
  && cargo clippy --workspace --lib --tests -- -D warnings \
  && cargo test --workspace \
  && ! (cargo tree -p kalpa_abi | grep -qi bevy) \
  && ! (cargo tree -p kratu | grep -qi bevy) \
  && ! (cargo tree -p kratu_lsp | grep -qiE 'bevy|tokio|salsa') \
  && ! (cargo tree -p kalpa_sync | grep -qiE 'egui|feathers|bevy_ui|bevy_scene|kalpa_runtime|cranelift') \
  && ! (cargo tree -p kalpa_runtime | grep -qiE 'egui|feathers|bevy_ui|bevy_scene') \
  && ! (cargo tree --workspace | grep -qi egui) \
  && du -sh target/
```

### Slice-Specific Functional Gates
- **Slice 1:** Rust helper `.cdylib` allocates/frees `Vec`+`HashMap` via `TalcLock` `ModHeap`, hits quota cleanly, unloads in O(1) with surviving POD entities & `resource` field migration, enforces `MAX_OBSERVER_DEPTH = 16`, runs `OncePre`/`OncePost` + `DynamicStates`/`KalpaDespawnOnExit` with zero schedule rebuild, spawns nested `TempSlot` `children [...]`, reads `DynamicMessageQueue` (`QUERY_KIND_MESSAGE`) + Slot 4 `TransformLayout`, bumps `Column::get_summary_tick()` via Slot 2 `for_each_chunk`; AND `cargo run -p sandbox --features dev-dylib` boots cleanly with its starter native `bevy_feathers` HUD + keyboard transport (`Space`/`.`/`R`/`H`), shared `kalpa_sync` COW `AbstractMaterial`, and live `.wesl` reload.
- **Slice 2:** Live `.kratu` edit (including `spawn { ... children [...] }` / `spawn_batch` + fluent chains + `HostTypeSchema::default_bytes` partial literals) compiles via 100% zero-heap trap-free scalar `cranelift-jit` + direct-linked pure leaves in `<15 ms`, swaps `SystemEntryFn` in-place when topology is unchanged, rolls back cleanly on typo, runs `once` + `assert!` via Zed save / `O` hotkey without crashing, and round-trips `@meta` lossless.
- **Slice 3:** `kratu::transpile_rust` output compiles standalone against `bevy = "0.20.1"` + shared `kalpa_sync` (zero `kalpa_runtime` dependency, zero string-templated `MaterialExtension` code) and matches JIT behavior on `sandbox`.
- **Slice 5:** `kratu-lsp` passes stdio LSP diagnostic/hover/completion tests and `tree-sitter-kratu` parses `examples/sandbox/assets/scripts/cube.kratu` cleanly.

### Prohibitions During Slices 1–3
Do **NOT** run Kani, Loom, Miri/s390x matrices, `cargo doc --all-features`, `cargo llvm-cov`, or Criterion benchmarks during Slices 1–3.

## Slice 4 Gate (Frozen-Core Formal Hardening + Profiling & `f32x4` JIT Optimization)
Activate ONLY after the 13-slot ABI and quarantined `unsafe` core (`crates/kalpa_abi` + `crates/kalpa_runtime/src/ffi/`) freeze:
1. Run Ed25519 `Normal` vs. `Signed` tests and `TalcLock` `ModHeap` eviction stress tests.
2. Run Criterion benchmarks (`≤ 1.15×` native `par_iter_mut` after landing `f32x4` SIMD with `8 B + 4 B` `vec3` safety + profiler-gated minimax `sin`/`cos`, `<15 ms` JIT reload) + `[profile.profiling]` Apple Instruments (`xctrace`) / `samply` + opt-in `--features profiling` (`hotpath`), and check profiler data for whether Kratu prototype component layouts justify an optional `@cold`/`@soa` MIR split pass.
3. Run Miri (`MIRIFLAGS="-Zmiri-tree-borrows" cargo +nightly miri test -p kalpa_abi && MIRIFLAGS="-Zmiri-tree-borrows" cargo +nightly miri test -p kalpa_runtime --lib ffi::` + `-Zrandomize-layout` check on `TransformLayout`) and targeted Kani/Loom proofs strictly on 16 B `CmdBuf` bounds, `ModHeap` slab invariants, and `JITModule::free_memory()`.
