---
name: kalpa-rust-bloat-guard
description: >-
  Prevents Rust compile-time regressions, dependency sprawl, and multi-gigabyte
  target/ storage bloat in the kalpa workspace. Use before adding any Cargo
  dependency, editing Cargo.toml or .cargo/config.toml, creating example/test
  crates, or diagnosing slow builds and large target/ directories.
---

# Kalpa Rust Compile-Time & Storage Bloat Guard

The prior prototype accumulated multi-gigabyte duplicate `target/` folders across isolated workspaces and slow full-Bevy rebuilds. Follow these mandatory rules on every Cargo change.

## 1. Mandatory Dependency Hygiene Rules
1. **Single Shared Workspace & `target/`:** Every native crate, example, and integration fixture MUST be a member of root `Cargo.toml` (**6 focused native crates**). **Never** add a standalone `[workspace]` table inside `examples/` or `tests/` (only `editors/zed` and `editors/tree-sitter-kratu` are excluded because Zed extensions target `wasm32-wasip1/2`).
2. **Strict `default-features = false` & UI Isolation:** Never depend on `bevy = "0.20.1"` with default features enabled. Keep only the explicit slim UI-free 3D PBR + `.wesl` feature list in root `Cargo.toml` (`kalpa_sync` & `kalpa_runtime` MUST stay 100% UI-free!). `examples/sandbox` alone additively enables native **`bevy_feathers`** (`bevy_ui`, `bevy_ui_widgets`, `ui_picking`, `bevy_text`, `default_font`, `bevy_scene`, `custom_cursor`) for its starter app HUD. **NEVER** add `kalpa_workbench`, `bevy_egui`, `bevy_audio`, `bevy_animation`, `bevy_gltf`, `vorbis`, or `mp3`.
3. **Hard Crate Isolation (6 Native Crates):**
   - `kalpa_abi`: `#![no_std]`, **0 external crates**.
   - `kalpa_sync`: **`#![forbid(unsafe_code)]`, 0 UI crates, 0 runtime/JIT crates** (depends ONLY on `kalpa_abi` + `bevy`).
   - `kalpa_runtime`: **0 UI crates** (`bevy_feathers`, `bevy_ui`, `bevy_scene`, `bevy_egui` MUST NOT appear in `cargo tree -p kalpa_runtime`).
   - `kratu`: **0 `bevy*` crates** (compiles in `<3s` independently of Bevy!).
   - `kratu_lsp`: **0 `bevy*`, 0 `tokio`, 0 `salsa` crates** (uses synchronous `lsp-server` + `lsp-types`).
   - `examples/sandbox`: 3D starter app built on native `bevy_feathers` + `KalpaPlugin` (ZERO `bevy_egui`).
4. **Banned Heavyweight Dependencies (Run 1):** Do not introduce `bevy_egui`, `tokio`, `salsa`, `tower-lsp`, `bevy_remote`, `syn`, `quote`, or `proptest` without explicit user approval. Keep `hotpath` strictly behind opt-in `profiling*` features, and keep `criterion` out of crate `[dev-dependencies]` until Slice 4 (so Slices 1–3 never compile Criterion).
5. **No Unused Dev-Profile Debug Symbols:** Preserve root `Cargo.toml`'s `[profile.dev]` (`debug = "line-tables-only"`) and `[profile.dev.package."*"]` (`opt-level = 2`, `debug = false`). Turning `debug = true` on Bevy deps triples `target/` size (~8+ GB) and slows linking.
6. **Optional Fast Dev Relink (`dev-dylib`):** In `examples/sandbox`, expose an opt-in `dev-dylib = ["bevy/dynamic_linking"]` feature for fast local interactive runs (`cargo run -p sandbox --features dev-dylib`); never enable `dynamic_linking` by default or in release builds.

## 2. Fast Inner-Loop Build Commands
- When editing `kalpa_abi` or `kratu`: run `cargo test -p kalpa_abi` or `cargo test -p kratu` (never rebuild Bevy unnecessarily).
- When editing `kalpa_runtime`: run `cargo check -p kalpa_runtime` during iteration; run full `cargo test --workspace` only once at slice merge.
- **Never** run `cargo doc`, `cargo bench`, `--all-features` matrices, or Kani/Miri sweeps during Slices 1–3.

## 3. Bloat Audit Commands (Run at Every Slice Boundary)
```bash
# 1. Verify isolation & zero banned crates (all MUST succeed)
! (cargo tree -p kalpa_abi | grep -qi bevy)
! (cargo tree -p kratu | grep -qi bevy)
! (cargo tree -p kratu_lsp | grep -qiE 'bevy|tokio|salsa')
! (cargo tree -p kalpa_sync | grep -qiE 'egui|feathers|bevy_ui|bevy_scene|kalpa_runtime|cranelift')
! (cargo tree -p kalpa_runtime | grep -qiE 'egui|feathers|bevy_ui|bevy_scene')
! (cargo tree --workspace | grep -qi egui)

# 2. Verify kalpa_abi has zero external deps
cargo tree -p kalpa_abi --depth 1

# 3. Check for duplicate crate versions & measure target/ disk footprint
cargo tree -d --workspace | head -n 40
du -sh target/
```
Escalate to the Orchestrator if `target/` exceeds ~4.0 GB during Slices 1–3 or if any forbidden crate appears in `cargo tree`.
