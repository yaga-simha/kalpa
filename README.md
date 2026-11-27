# Kalpa & Kratu

**Kalpa** is a lean, Bevy-native live-scripting runtime, and **Kratu** (`.kratu`) is its `<300`-line declarative ECS scripting language—serving as the direct entry point for live 3D Bevy authoring.

> **Vision:** Make a running Bevy game live-scriptable at native speed directly from `<300`-line `.kratu` scripts—enabling real-time behavior composition, live `.wesl` shader sculpting, non-crashing `once` diagnostic scripts, and one-step graduation to standalone idiomatic Bevy `0.20.1` Rust `Plugin`s with zero runtime overhead.

---

## Etymology & Conceptual Split

- **`Kalpa` (कल्प — *cycle, prescribed rule, world-shaping*):** The **immortal host kernel & runtime contract** (`kalpa_abi`, `kalpa_runtime`). Scripts, isolated `TalcLock` `ModHeap` slabs, and transient `once` runs arise and dissolve cleanly across hot-reloads while Bevy's `World` and POD entities persist untouched.
- **`Kratu` (क्रतु — *deliberate plan, resolve, purposeful design*):** The **terse, declarative `<300`-line ECS language** (`.kratu`) written *into* a `Kalpa` cycle—binding components, queries, states, events, messages, and native helper libraries into live behaviors.

---

## Monorepo Crate Topology (6 Native Workspace Members + Zed Extension)

```text
kalpa/
├── Cargo.toml                 # Single Cargo workspace (+ [profile.profiling], slim UI-free root Bevy 0.20.1)
├── GEMINI.md                  # Root agent guardrails (blocks legacy bloat skills & Run-1 non-goals)
├── SPEC.md                    # Master outcomes, KPIs, 10 reused prototype learnings, 5-slice acceptance matrix
├── ARCHITECTURE.md            # System architecture, 13-slot ABI, shared kalpa_sync AbstractMaterial, ModHeap, roadmap
├── CONTRACTS.md               # Exact Rust layouts (64B ChunkView, 32B ColView, 64B ComponentDesc, 128B SystemDesc)
├── KRATU_SPEC.md              # Kratu v0.1 spec: 9 primitives, declarative spawn, state/fsm, 4 ECS passes, EBNF
├── DECISIONS.md               # Architectural Decision Records (ADR-01..ADR-13) & mechanical-sympathy audit
├── SWARM_BRIEF.md             # Wave-by-wave Kratu-first /swarm playbook for Neon + Hydrogen
├── crates/
│   ├── kalpa_abi/             # Frozen 13-slot C99/C11 ABI (kalpa_abi.h + 16B CmdWriter), #![no_std], 0 deps
│   ├── kalpa_sync/            # Shared ~200-LOC UI-free Bevy 0.20 PBR & WESL sync (`AbstractMaterial` COW cache)
│   ├── kalpa_runtime/         # Slim UI-free Bevy 0.20 plugin (`KalpaPlugin`): Slot 2 ChunkView push, 16B CmdBuf,
│   │                          # DynamicStates, TalcLock ModHeap, ModLifecycleFlush, OncePre/Post
│   ├── kratu/                 # Lean <300-line Bevy-ECS compiler: lossless CST (@meta), sema, MIR,
│   │                          # 4 zero-magic ECS passes, cranelift-jit + standalone Rust transpiler (0 Bevy)
│   └── kratu_lsp/             # Slice 5 (Last Rung): thin synchronous LSP (lsp-server; 0 tokio/salsa/bevy)
├── editors/
│   ├── tree-sitter-kratu/     # Slice 5: Tree-sitter syntax grammar & highlights for .kratu
│   └── zed/                   # Slice 5: Zed Wasm extension (syntax highlighting + kratu-lsp)
└── examples/
    └── sandbox/               # Starter 3D Bevy + native `bevy_feathers` app augmented live by `.kratu`/`.wesl`
```

---

## Core Engineering Ethos

1. **Narrow Waist Forever:** The runtime ABI is permanently frozen at **13 slots (`0..=12`)** with hardware-verified 64 B `ChunkView`, 32 B `ColView`, and 16 B `CmdBuf` layouts.
2. **Plugin-First Runtime, Game-Owned Starter UI:** `kalpa_runtime` (`KalpaPlugin`) stays strictly UI-free; there is no standalone `kalpa_workbench` crate. Developers build their starter UI natively with **`bevy_feathers`** in their app (demonstrated in `examples/sandbox`) and let Kratu scripts load and augment the live world on top.
3. **Keep `<300`-Line Scripts Pure Glue:** Heavy engines and specialized math/RNG stay in native Bevy Rust or pure-function Rust helper DLLs via `extern fn`.
4. **Stay Lean Until Freeze:** Single shared `target/`, slim root `bevy` (zero `bevy_egui` anywhere; `bevy_feathers` isolated to `examples/sandbox`), feature-gated Cranelift/profiling/signing, scalar JIT first → profiler-verified SIMD in Slice 4, zero premature Kani/Miri before Slice 4, and Zed LSP/highlighting strictly on the last rung (**Slice 5**).

---

## Document Index

| File | Purpose |
|---|---|
| [`SPEC.md`](SPEC.md) | **Master Global Spec Sheet:** project outcomes, quantitative KPIs, 10 reused prior-prototype learnings, non-goals, hazard mitigations, and 5-slice acceptance matrix. |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | System design, 13-slot ABI, Essential-vs-Workaround split, hot/cold `AbstractMaterial`, `ModHeap`, and 5-slice Kratu-first roadmap. |
| [`CONTRACTS.md`](CONTRACTS.md) | Complete copy-paste-ready Rust structs, `CmdOpcode` byte layouts, `MirModule` IR, `.wesl` bindings, and crate boundaries. |
| [`KRATU_SPEC.md`](KRATU_SPEC.md) | Kratu v0.1 language spec: 9 Bevy/ECS primitives, declarative `spawn`/`spawn_batch`, `state`/`fsm`, fluent chains, 4 zero-magic ECS passes, and EBNF grammar. |
| [`DECISIONS.md`](DECISIONS.md) | 13 ADRs (`ADR-01`–`ADR-13`) documenting every choice, rejected alternative, and mechanical-sympathy audit patch. |
| [`SWARM_BRIEF.md`](SWARM_BRIEF.md) | Wave-by-wave `/swarm` execution DAG with tight 2–3 file worker reading lists for Neon + Hydrogen. |
| [`GEMINI.md`](GEMINI.md) | Root + per-crate control rules blocking legacy bloat skills and enforcing invariants. |
| [`.agents/skills/`](.agents/skills/) | 7 workspace-local Antigravity skills + verified Bevy `0.20.1` `.wesl`/`ECS` and `bevy_feathers` references. |
