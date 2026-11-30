# Kalpa & Kratu

**Kalpa** is a slim, UI-free Bevy `0.20.1` live-scripting runtime (`KalpaPlugin`), and **Kratu** (`.kratu`) is its declarative ECS scripting language. Together they let you script, live-reload, inspect, and validate a running 3D Bevy world at native speed—and then graduate proven scripts straight into standalone, idiomatic Bevy Rust `Plugin`s with zero runtime overhead.

> **Mental Model in One Sentence:** Write your game's shell, assets, and starter UI natively in Bevy (`examples/sandbox` uses `bevy_feathers`), drop in `KalpaPlugin`, and author gameplay behaviors live in `.kratu` scripts that hot-reload via `cranelift-jit` in memory or transpile 1-to-1 into standalone Rust.

---

## Where to Start / Reading Order

If you are opening this repository for the first time, follow this reading order rather than jumping straight into low-level FFI or Cranelift internals:

1. **[`docs/LEARNING_PATH.md`](docs/LEARNING_PATH.md)** — **Start here.** A step-by-step curriculum walking through concepts and exact source files in dependency order (`kalpa_abi` → `kalpa_sync` → `kalpa_runtime` → `kratu` → `examples/sandbox` → `kratu_lsp` & `editors/`).
2. **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Holistic system design: the frozen 13-slot ABI, `ChunkView` push, 16-byte `CmdBuf` replay, `ModLifecycleFlush`, `TalcLock` `ModHeap`, and hot/cold `AbstractMaterial` copy-on-write sync.
3. **[`docs/TRANSPILER_AND_JIT.md`](docs/TRANSPILER_AND_JIT.md)** — End-to-end walkthrough of the Kratu compiler (`logos` lexer → lossless `rowan` CST → semantic analysis → 4 zero-magic ECS MIR passes → `cranelift-jit` vs. standalone Bevy Rust transpiler) and [`examples/sandbox/EXAMPLES_GUIDE.md`](examples/sandbox/EXAMPLES_GUIDE.md) for the full example catalog.
4. **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — Builder's guide: workspace invariants, crate isolation rules, verification commands, and the Rust-`std`-style documentation guide.
5. **Reference Specifications (for deep contract lookups):**
   - [`SPEC.md`](SPEC.md) — Master outcomes, quantitative KPIs, reused runtime lessons, and scope boundaries.
   - [`CONTRACTS.md`](CONTRACTS.md) — Exact `#[repr(C)]` struct layouts, `CmdOpcode` byte frames, `MirModule` types, and verified `.wesl` bindings.
   - [`KRATU_SPEC.md`](KRATU_SPEC.md) — Complete Kratu v0.1 language spec, 9 ECS primitives, EBNF grammar, and example scripts.
   - [`DECISIONS.md`](DECISIONS.md) — Architectural Decision Records (`ADR-01`–`ADR-13`) explaining *why* rejected ideas stay out.

---

## Etymology & Conceptual Split

- **`Kalpa` (कल्प — *cycle, prescribed rule, world-shaping*):** The **immortal host kernel & runtime contract** ([`crates/kalpa_abi`](crates/kalpa_abi), [`crates/kalpa_sync`](crates/kalpa_sync), [`crates/kalpa_runtime`](crates/kalpa_runtime)). Scripts, per-module `TalcLock` `ModHeap` slabs, and transient `once` diagnostics arise and dissolve cleanly across reloads while Bevy's `World` and POD entities persist untouched.
- **`Kratu` (क्रतु — *deliberate plan, resolve, purposeful design*):** The **declarative ECS language** ([`crates/kratu`](crates/kratu)) written *into* a `Kalpa` cycle—binding components, queries, states, observers, messages, and native helper libraries into live behaviors that graduate cleanly to standalone Bevy Rust.

---

## Quickstart

### Prerequisites

- **Rust toolchain:** Rust `1.97+` (`edition = "2024"`, pinned in [`rust-toolchain.toml`](rust-toolchain.toml)).
- **Target platform:** 64-bit little-endian macOS, Linux, or Windows.

### 1. Run the Fast Unit & Compiler Tests (Zero Bevy Wait)

`kalpa_abi` and `kratu` have **zero Bevy dependencies**, so their full test suites compile and run in seconds:

```bash
cargo test -p kalpa_abi
cargo test -p kratu
```

### 2. Run the 3D Starter Sandbox (Pure Rust + Live `.wesl` Hot-Reload)

Boot the starter Bevy `0.20.1` app with `KalpaPlugin`, a native `bevy_feathers` HUD, and live [`hologram.wesl`](examples/sandbox/assets/shaders/hologram.wesl) shader reloading:

```bash
cargo run -p sandbox
```

*(Add `--features dev-dylib` for faster incremental relinking during local iteration.)*

### 3. Run the 3D Sandbox & Examples Studio (`features/`, `combined/`, `stress/`)

Enable `kratu-jit` to load [`examples/sandbox/assets/scripts/features/01_ecs_queries.kratu`](examples/sandbox/assets/scripts/features/01_ecs_queries.kratu) (or pass `--script <asset-rel-path>`) through Bevy's `AssetServer`, compile it in-memory with `cranelift-jit`, and hot-swap systems in place whenever you save the `.kratu` file:

```bash
cargo run -p sandbox --features kratu-jit
cargo run -p sandbox --bin kalpa-arcade --features kratu-jit
```

See [`examples/sandbox/EXAMPLES_GUIDE.md`](examples/sandbox/EXAMPLES_GUIDE.md) for the full 28-script catalog across `features/`, `combined/`, and `stress/`.

**Sandbox Controls:**

| Key / Control | Action |
|---|---|
| `Space` (or HUD `Pause/Play`) | Pause or resume `FixedUpdate` via `SimTransport` |
| `.` (or HUD `Step +1`) | Advance exactly one `FixedUpdate` tick while paused |
| `H` (or HUD `Toggle Hologram`) | Toggle custom `shaders/hologram.wesl` on the hero cube |
| `O` | Re-trigger Kratu `once` verification systems (`verify_scene`) |
| `R` (or HUD `Reset Cube`) | Reset cube state (or reload `.kratu` assets if `"hero_cube"` is missing) |

### 4. Transpile `.kratu` Scripts with the Standalone CLI (`kratu-transpile`)

Compile any `.kratu` script into standalone Bevy `0.20.1` Rust without building Bevy (zero `bevy*` dependencies):

```bash
# Transpile a single script to a Rust file (omit -o to print to stdout, or pass `-` for stdin)
cargo run -p kratu --bin kratu-transpile -- examples/sandbox/assets/scripts/features/01_ecs_queries.kratu -o generated/ecs_queries.rs

# Build a standalone release binary
cargo build --release -p kratu --bin kratu-transpile
```

Supports `--out-dir <DIR>` (batch/directory output), `--check`, `--deny-warnings`, `-q`/`--quiet`, `--no-std-schema`, `-h`/`--help`, and `-V`/`--version`. See [`docs/TRANSPILER_AND_JIT.md`](docs/TRANSPILER_AND_JIT.md#standalone-cli-kratu-transpile) for full usage and exit codes.

### 5. Bootstrap a New Project with the `kalpa` CLI

Install the `kalpa` CLI from the workspace or run it directly with Cargo to scaffold a new Bevy `0.20.1` + `KalpaPlugin` + Kratu project:

```bash
# Install `kalpa` globally into ~/.cargo/bin
cargo install --path crates/kalpa_cli

# Create a new 3D project (`3d`, `hud`, or `headless` templates)
kalpa new my-game
kalpa new my-hud-game --template hud
kalpa new my-sim --template headless

# Or initialize in an existing directory
kalpa init --template 3d

# Day-to-day workflow inside your project
kalpa doctor
kalpa run            # Runs with live `--features kratu-jit` hot-reload
kalpa run --dylib    # Adds `--features dev-dylib` for fast incremental relinks
kalpa fmt --check
kalpa lint --deny-warnings
kalpa transpile --out-dir src/generated
```

### 6. Run Runtime & Transpiler Parity Tests

```bash
cargo test -p kalpa_sync
cargo test -p kalpa_runtime --features kratu-jit
cargo test -p sandbox --features kratu-jit
cargo test -p kratu_lsp
```

---

## Architecture at a Glance

```text
  .kratu script on disk ──► crates/kratu (0 Bevy, #![forbid(unsafe_code)])
                               │   parse (logos + rowan CST) -> analyze (sema + 4 ECS MIR passes)
                               ├──► compile_jit()    ──► in-memory cranelift-jit (live hot-reload)
                               └──► transpile_rust() ──► standalone Bevy 0.20.1 Rust Plugin
                                                                   │
  Native .cdylib helper ──► crates/kalpa_abi (13 frozen slots) ◄───┼─── (live path via KalpaPlugin)
                               │                                   │
                               ▼                                   ▼
                     crates/kalpa_runtime ──► crates/kalpa_sync (PostUpdate COW AbstractMaterial)
                     (ChunkView push, 16B CmdBuf, ModLifecycleFlush, DynamicStates, TalcLock ModHeap)
```

### Workspace Topology (6 Native Crates + Zed Extension)

| Crate / Directory | Role & Isolation Contract | Key Entry Points |
|---|---|---|
| [`crates/kalpa_abi`](crates/kalpa_abi) | `#![no_std]`, **0 external deps**. Frozen 13-slot C99/Rust ABI + `16 B` `CmdWriter`. | [`src/lib.rs`](crates/kalpa_abi/src/lib.rs), [`src/cmd.rs`](crates/kalpa_abi/src/cmd.rs), [`include/kalpa_abi.h`](crates/kalpa_abi/include/kalpa_abi.h) |
| [`crates/kalpa_sync`](crates/kalpa_sync) | `#![forbid(unsafe_code)]`, **0 UI / JIT deps**. Hot/cold PBR & `.wesl` COW `AbstractMaterial` sync. | [`src/lib.rs`](crates/kalpa_sync/src/lib.rs), [`src/material.rs`](crates/kalpa_sync/src/material.rs), [`src/sync.rs`](crates/kalpa_sync/src/sync.rs) |
| [`crates/kalpa_runtime`](crates/kalpa_runtime) | UI-free Bevy `0.20.1` `KalpaPlugin`; `unsafe` quarantined strictly to `src/ffi/`. | [`src/lib.rs`](crates/kalpa_runtime/src/lib.rs), [`src/lifecycle.rs`](crates/kalpa_runtime/src/lifecycle.rs), [`src/ffi/mod.rs`](crates/kalpa_runtime/src/ffi/mod.rs) |
| [`crates/kratu`](crates/kratu) | `#![forbid(unsafe_code)]`, **0 `bevy*` deps**. CST, sema, MIR, 4 ECS passes, JIT & Rust transpiler. | [`src/lib.rs`](crates/kratu/src/lib.rs), [`src/mir/passes.rs`](crates/kratu/src/mir/passes.rs), [`src/jit/mod.rs`](crates/kratu/src/jit/mod.rs), [`src/transpile/mod.rs`](crates/kratu/src/transpile/mod.rs), [`src/bin/kratu-transpile.rs`](crates/kratu/src/bin/kratu-transpile.rs) |
| [`crates/kratu_lsp`](crates/kratu_lsp) | `#![forbid(unsafe_code)]`, **0 `bevy*`/`tokio`/`salsa`**. Thin synchronous stdio LSP for Zed. | [`src/main.rs`](crates/kratu_lsp/src/main.rs), [`src/schema.rs`](crates/kratu_lsp/src/schema.rs) |
| [`examples/sandbox`](examples/sandbox) | `#![forbid(unsafe_code)]`. Starter 3D app + `kalpa-arcade` Examples Studio (`features/`, `combined/`, `stress/`) with native `bevy_feathers` HUD + `KalpaPlugin`. | [`src/main.rs`](examples/sandbox/src/main.rs), [`src/bin/arcade.rs`](examples/sandbox/src/bin/arcade.rs), [`EXAMPLES_GUIDE.md`](examples/sandbox/EXAMPLES_GUIDE.md), [`assets/shaders/hologram.wesl`](examples/sandbox/assets/shaders/hologram.wesl) |
| [`editors/`](editors) | Excluded from root Cargo workspace for WASI/Tree-sitter toolchains: Tree-sitter grammar + Zed extension. | [`editors/tree-sitter-kratu/grammar.js`](editors/tree-sitter-kratu/grammar.js), [`editors/zed/src/lib.rs`](editors/zed/src/lib.rs) |

---

## Core Engineering Ethos & Optional Capabilities

1. **Permanent 13-Slot Narrow Waist:** `KalpaHostApi` is frozen at **13 slots (`0..=12`)**. New gameplay/engine capabilities ride over `16 B` `CmdOpcode`s, `QUERY_KIND_MESSAGE`, hot/cold sync components, or direct-linked pure leaf functions—never ABI sprawl.
2. **Quarantined `unsafe` & Zero Non-Test Panics:** All `unsafe` lives inside `crates/kalpa_abi` and `crates/kalpa_runtime/src/ffi/`; every other crate enforces `#![forbid(unsafe_code)]`. Live reloads compile-before-swap and never crash the host process.
3. **UI-Free Runtime, Game-Owned Starter UI:** `kalpa_runtime` contains zero UI crates (no `bevy_egui`, no `bevy_feathers`, no standalone `kalpa_workbench` crate). Games own their UI (as `examples/sandbox` demonstrates with native `bevy_feathers`).
4. **Implemented Core vs. Optional / Upcoming Hardening:**
   - **Core Implemented:** Frozen 13-slot ABI, `kalpa_sync` COW `AbstractMaterial`, UI-free `KalpaPlugin` runtime, Kratu v0.1 frontend + 4 ECS MIR passes + zero-heap/zero-trap scalar `cranelift-jit`, standalone Bevy Rust transpiler (`parity.rs`), `examples/sandbox`, `kratu-lsp`, and Zed/Tree-sitter support.
   - **Optional / Planned Hardening:** `TrustMode::Signed` Ed25519 signature verification (`--features signed-mods`), Criterion microbenchmarks, profiler-driven `f32x4` SIMD vectorization + minimax `sin`/`cos` JIT lowering, and surgical Miri/Kani/Loom verification on the frozen `unsafe` core.
