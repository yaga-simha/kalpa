# Contributing to Kalpa & Kratu

Welcome to **Kalpa**. This repository is structured to stay fast to compile, easy to audit for `unsafe` soundness, and strictly faithful to Bevy `0.20.1` without dependency sprawl.

> **Read First:** Before modifying a crate, read [`ARCHITECTURE.md`](ARCHITECTURE.md), the crate's `Cargo.toml` and `src/lib.rs`, and the matching section of [`CONTRACTS.md`](CONTRACTS.md).

---

## 1. Non-Negotiable Workspace Invariants

Every invariant below is enforced either by `#![forbid(unsafe_code)]`, `[workspace.lints]` in [`Cargo.toml`](Cargo.toml), compile-time `const` assertions, or the workspace verification gate.

### A. Frozen 13-Slot ABI (`crates/kalpa_abi`)
- **Intent:** Prevent host/guest ABI churn across features and versions.
- **How it delivers:** `KalpaHostApi` has **exactly 13 slots (`0..=12`)** (`KALPA_HOST_API_SLOT_COUNT == 13`).
- **Constraints:** Never add a 14th slot. New deferred world edits become `CmdOpcode` variants (`16 B`-aligned); new buffered reads ride on `QUERY_KIND_MESSAGE` over `ChunkView`; new pure math/helper entrypoints become direct-linked leaf symbols or Slot 11 `call_exported` functions. Every `#[repr(C)]` struct must keep zero implicit padding and update both `assert_abi_layouts!` in [`crates/kalpa_abi/src/lib.rs`](crates/kalpa_abi/src/lib.rs) and `KALPA_STATIC_ASSERT` in [`crates/kalpa_abi/include/kalpa_abi.h`](crates/kalpa_abi/include/kalpa_abi.h).

### B. Strict `unsafe` Quarantine & Zero Non-Test Panics
- **Intent:** Keep memory-unsafe FFI/JIT surface tiny, auditable, and crash-proof during live editing.
- **How it delivers:**
  - `crates/kalpa_sync`, `crates/kratu`, `crates/kratu_lsp`, `examples/sandbox`, and all non-`ffi` modules of `crates/kalpa_runtime` enforce `#![forbid(unsafe_code)]`.
  - All `unsafe` lives strictly in `crates/kalpa_abi` and `crates/kalpa_runtime/src/ffi/`.
  - Workspace Clippy denies `undocumented_unsafe_blocks` and `missing_safety_doc`; `rustc` denies `unsafe_op_in_unsafe_fn` and `improper_ctypes_definitions`.
- **Constraints:**
  - Every `unsafe` block requires a `// SAFETY: ...` comment; every `unsafe fn` requires a `# Safety` doc section.
  - **Zero non-test panics:** Never use `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, or `unreachable!()` outside `#[cfg(test)]` and `tests/`. Return structured errors (`Diagnostic`, `KratuError`, `ModLoadError`, `KalpaResult`) so live hot-reloads always roll back to the last-known-good module.

### C. Crate Isolation & Anti-Bloat Rules
- **Intent:** Keep inner-loop `cargo test -p kratu` / `-p kalpa_abi` builds fast and prevent multi-GB `target/` bloat.
- **Crate dependency boundaries:**
  - `kalpa_abi`: `#![no_std]`, **0 external dependencies**.
  - `kalpa_sync`: `#![forbid(unsafe_code)]`, depends **only** on `kalpa_abi` + `bevy` (`default-features = false`). **0 UI crates, 0 runtime/JIT crates**.
  - `kalpa_runtime`: UI-free Bevy `0.20.1` plugin. **0 UI crates** (`bevy_feathers`, `bevy_ui`, `bevy_scene`, `bevy_egui` are forbidden). Gate Cranelift behind `kratu-jit`, Ed25519 behind `signed-mods`, and `hotpath` behind `profiling*`.
  - `kratu`: **0 `bevy*` dependencies**.
  - `kratu_lsp`: **0 `bevy*`, 0 `tokio`, 0 `salsa` dependencies**.
  - `examples/sandbox`: Starter 3D app using native `bevy_feathers` + `KalpaPlugin`. **0 `bevy_egui`**, and **never** add a nested `[workspace]` inside `examples/` or `tests/`.

### D. Architectural Scope Boundaries
Keep the following out of the core runtime and compiler unless explicitly approved against [`DECISIONS.md`](DECISIONS.md):
- Standalone workbench crates, `bevy_egui` anywhere, or auto-generated `FieldDesc` UI.
- Live multi-archetype `component` resizing migration (`SchemaMismatch` is intentional; only `resource` singletons auto-migrate field-wise).
- Custom `schedule Name in Parent` declarations, dynamic per-entity `@template`/`observe(...)` templates, Slot 10 async `spawn_task`, Geometry/Compute/Mesh shaders, `.bsn` export, `SubApp`/`Extract`, `cranelift-object` relocators, or Zed live debugger / DAP IPC.

---

## 2. Verification Commands

### Inner-Loop Checks (Fast, Per-Crate)

Run targeted crate checks while iterating:

```bash
cargo test -p kalpa_abi
cargo test -p kratu
cargo check -p kalpa_sync && cargo test -p kalpa_sync
cargo test -p kalpa_runtime --features kratu-jit
cargo test -p kratu_lsp
```

### Mandatory Workspace Verification Gate

Run this full gate across formatting, linting, tests, and crate isolation before submitting changes:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps \
  && cargo fmt --all -- --check \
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

To run the parity and live runtime tests gated behind `kratu-jit`:

```bash
RUSTDOCFLAGS="-D warnings" cargo doc -p kalpa_runtime -p sandbox --features kratu-jit --no-deps \
  && cargo clippy -p kalpa_runtime -p sandbox --features kratu-jit --lib --tests -- -D warnings \
  && cargo test -p kalpa_runtime --features kratu-jit --test kratu_e2e \
  && cargo test -p sandbox --features kratu-jit --test parity
```

### Profiling & Formal Verification (Frozen `unsafe` Core)

- **Profiling (`[profile.profiling]`):** Built with `inherits = "release"`, `debug = "line-tables-only"`, `strip = false` for Apple Instruments (`xcrun xctrace`), `samply`, `lldb`, and Valgrind/Callgrind, plus opt-in `--features profiling` (`hotpath`).
- **Formal verification:** Targeted Miri (`MIRIFLAGS="-Zmiri-tree-borrows" cargo +nightly miri test -p kalpa_abi` and `-p kalpa_runtime --lib ffi::`), `-Zrandomize-layout` verification on `TransformLayout`, and bounded model checks on 16 B `CmdBuf` bounds, `ModHeap`, and `JITModule::free_memory()` target strictly the frozen `unsafe` core.

---

## 3. Rustdoc & Markdown Documentation Style Guide

Workspace lints set `missing_docs = "warn"` across all crates. Write every module (`//!`), public item (`///`), and architecture guide in clear, beginner-friendly **Rust `std` documentation style**:

### Five-Part Construct Checklist

For every non-trivial module, type, compiler step, or subsystem, explain:

1. **Intent** — *Why* this construct exists and what problem or hazard it prevents.
2. **How it delivers** — Exact mechanism, wire/MIR types, or state transitions (ASCII diagrams and Mermaid flowcharts are encouraged for multi-component flows).
3. **Constraints & Order of Operations** — Alignment rules, invariants, thread/schedule rules, and exact execution sequence.
4. **Outcomes** — Guarantees callers and downstream passes rely on (including rollback/error behavior).
5. **Examples** — Concrete, verified usage snippets.

### Code Fence & Accuracy Rules

- **Compilable vs. conceptual doctests:** Mark conceptual or cross-crate Rust snippets in Rustdoc with ```` ```rust,ignore ```` or ```` ```rust,no_run ```` (so `cargo test --doc` never fails on incomplete snippets), or write complete, self-contained doctests that pass `cargo test --doc`. Never leave comment-only ```` ```rust,ignore ```` blocks (use ```` ```text ```` for diagrams/pseudocode), as `-D rustdoc::invalid-rust-codeblocks` rejects empty Rust blocks.
- **100% verified symbols only:** Never guess symbol names, byte sizes, feature flags, or file paths—verify them directly against the source files in `crates/`, `examples/`, and `editors/`.
- **Preserve `# Safety` and `// SAFETY:`:** Never remove or weaken safety documentation when editing around `unsafe` code.
- **Test docstrings:** On integration tests, document **What** is tested, **Why** it matters (what regression it catches), and **How** the harness exercises it.
