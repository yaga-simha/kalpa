# VEd (Visual Editor) Specification — Kalpa & Kratu

> **Crate Target:** `crates/ved` (`VedPlugin`, `#![forbid(unsafe_code)]`)
> **Target Stack:** Bevy `0.20.1` (`bevy_feathers` + `bsn!` + `PanOrbitCamera` + `bevy_picking` + `Gizmos`) · `kalpa_abi` (`0x0001_0000`, frozen 13 slots) · `kalpa_sync` · `kalpa_runtime` · `kratu` (lossless `rowan` CST + Cranelift JIT + Rust graduation).
> **Look & Feel:** **Ultra-Minimal Collapsible Overlay** — **Blender Dark-Slate Aesthetic (UI)** + **Node-First, Gameplay-Equals-Development UX**.

---

## 1. Core Philosophy: Gameplay = Game Development

**VEd (Visual Editor)** is a tiny, self-contained, instant-collapse native Bevy `0.20.1` plugin (`VedPlugin`) where **playing the game and developing the game are the exact same live window**.

1. **Zero Permanent Chrome (Collapse to Pure Gameplay in One Keystroke):** There is **no** permanent 4-pane IDE frame, **no** top menu bar, and **no** full-width bottom asset browser. By default, the full-bleed live 3D game fills 100% of the viewport with only a single tiny floating top-center pill (`Play | Pause | Step` · `[Graph] [Inspect] [Perf]`). Press **`F12`** (or `Tab`) to collapse all UI to zero and play the game unobstructed; compile without `feature = "ved"` and **zero** editor code ships in release builds. `kalpa_runtime` and `kalpa_sync` stay 100% UI-free (`ADR-09`).
2. **The Kratu Node Graph Is the Primary Driver of Everything:** Everything in a Kalpa game is driven exclusively by **Bevy ECS exposed through Kratu**, and Kratu's lossless `rowan` CST projects 1-to-1 to a clean, calm **Node Graph** floating over the dimmed live 3D scene:
   * **Asset Loading Happens Inside Nodes:** There is no separate Asset Browser panel. Loading a `.wesl` shader, mesh, texture, or `BlobAsset` happens directly on `SurfaceAssets` / `MeshSource` / `Asset` nodes inside the graph (via an inline file picker socket) and wiring them to `spawn` or `sys` nodes.
   * **All Interactions Are Node-Driven:** Spawning hierarchies (`spawn`), tuning global `resource`s, defining `component`s, switching `state`/`fsm`s, wiring `query -> filter -> probe -> update` pipelines, and ordering `schedule`s all happen in one unified node canvas that writes directly back to `.kratu` (`@meta(pos: [x, y])`) and hot-reloads in `<15 ms` via Cranelift JIT.
3. **Three Tiny Collapsible Drawers ONLY (On Demand):** Outside the primary Node Graph, VEd exposes **only** three small, self-contained, collapsible floating drawers:
   * **`[Inspect]` (Composition & Reflection):** Slim right-edge drawer (`~240px`) + direct 3D RGB gizmos (`Q`/`W`/`E`/`R`) to inspect/tweak a clicked entity's `Transform`, `ChildOf` tree, and live `FieldDesc` POD components—plus one-click `Sync to .kratu`.
   * **`[Perf]` (Performance & Tracing):** Compact corner drawer (`~340px`) showing FPS, entity/archetype counts, `ScheduleControl` per-system µs timings + lock-free mute toggles, `.probe()` live row counts, `LogRingBuffer` tail, and `Diagnostic::render` error/LKG pills.
   * **Top Transport Pill (Live Debugging):** `Play / Pause` (`Space`), `Step +1` (`.`), `Run Once` (`O`), `DynamicStates` switcher, and `debug::gizmo_*` toggle.
4. **100% Native Stack & Dual Extensibility:** Built exclusively on Bevy `0.20.1` `bevy_feathers` (`@Feathers*` + `bsn!`), `bevy_picking`, `Gizmos`, `PanOrbitCamera`, Kalpa, and Kratu (zero `bevy_egui`). Extensible natively via `VedAppExt::register_ved_drawer(...)` or live via `<50`-line `.kratu` `once` / `resource` nodes.

---

## 2. Visual Language & Interaction Model

### 2.1 Visual Language — Minimal Blender Dark-Slate (`ved_blender_theme()`)
* **Translucent Floating Surfaces:** Matte dark-slate pills and drawers (`#1D1D1D` / `#282828` at subtle opacity over the 3D viewport), hairline `1px` `#181818` borders, `6–8px` rounded corners, zero heavy window frames or nested tab clutter.
* **Color Discipline:** Desaturated light labels (`#E5E5E5` / `#9E9E9E`), Blender **cobalt blue (`#4772B3`)** for active pills/toggles, **warm orange (`#E87D0D`)** for selected 3D outlines and `Paused` state, and slim colored header bars on graph nodes (Blue = `sys`/`spawn`, Teal = `component`/`SurfaceParams`, Amber = `SurfaceAssets`/`MeshSource` asset nodes, Green = `resource`, Purple = `state`/`fsm`, Slate = `schedule`).

### 2.2 Interaction Model — Unity/Godot Direct Manipulation + Node-First Authoring
* **Viewport:** Full-bleed 3D scene; **RMB + WASD** fly-through, **Alt + LMB** orbit, **MMB** pan, **Scroll** zoom, **`F`** focus `SelectedEntity`, direct click-to-select (`bevy_picking`), always-visible RGB gizmos (`W`/`E`/`R` + `Ctrl/Cmd` snap).
* **Node Canvas (`[Graph]`):** Toggles a calm, translucent dot-grid canvas directly over the dimmed live game. Dragging nodes rewrites `@meta(pos: [x, y])` via `rowan` CST (zero `schema_hash` drift); clicking a socket or pressing `Shift+A` opens a single compact quick-add search pill (`+ Add Node / Asset...`) to spawn components, assets, queries, or systems.
* **Undo/Redo Ready:** Bevy `0.20.1` `ValueChange<T> { is_final }` lets scrubbers, gizmos, and node drags commit as clean single undoable actions (`Cmd/Ctrl+Z`).

---

## 3. Core Minimal Workflows & Visual UI/UX References

All visual references live under `crates/ved/docs/ui/` to guide implementation:

### Workflow 1: Live Gameplay ↔ Scene Composition & Inspection (`[Inspect]`)
![VEd Workflow 1 — Minimal Play-to-Compose Overlay](docs/ui/ved_wf1_minimal_compose.jpg)

1. Play the full-bleed live game unobstructed; click any 3D entity (or press `I` / `[Inspect]`) to reveal the single slim right-edge drawer (`~240px`) and direct RGB gizmos (`Q`/`W`/`E`/`R`).
2. Adjust `Transform` via direct 3D gizmos or color-coded X/Y/Z scrub pills, inspect `ChildOf` parent/children, and edit live Kratu `FieldDesc` POD components (zero `bevy_reflect` needed).
3. Click **Sync to `.kratu`** (`Cmd/Ctrl+S`) to patch `spawn { ... children [...] }` via `rowan` CST, then press `F12` / `[Inspect]` to collapse back to 100% pure gameplay.

### Workflow 2: Node-Driven Asset Loading, Materials & Live Resources (`[Graph]`)
![VEd Workflow 2 — Node-Driven Asset Loading & Material Graph](docs/ui/ved_wf2_node_assets.jpg)

1. Toggle **`[Graph]`** (`G`) to bring up the translucent Kratu node canvas directly over the dimmed live 3D scene.
2. Add or edit an Amber **`SurfaceAssets`** / **`MeshSource`** node and pick `shaders/hologram.wesl` or a mesh/texture inline on the node—no bottom Asset Browser needed.
3. Wire **`SurfaceAssets`** + **`SurfaceParams`** (with inline color swatch & roughness slider) + **`SandboxConfig`** (`resource`) directly into **`spawn_hero`** and **`orbit_cubes`**. Saving hot-reloads in `<15 ms` (`cube.kratu · 9.9ms JIT`) while the live 3D scene updates immediately behind the canvas.

### Workflow 3: Node-Driven ECS Systems, States & Pipelines (`[Graph]`)
![VEd Workflow 3 — Node-Driven ECS Systems & State Graph](docs/ui/ved_wf3_node_systems.jpg)

1. Author and inspect the entire game's ECS architecture as clean nodes: Purple **`state` / `fsm`** swimlanes (active state highlighted live), Blue **`sys`** fluent pipelines (`query -> filter -> probe -> send/update/despawn`), and Slate **`schedule`** chains (`FixedUpdate`).
2. Press **`Shift+A`** (or drag from a socket) to open the minimal floating `+ Add Node / Asset...` quick-search pill—wire new transitions, filters, or schedule edges without ever leaving the node canvas (or jump to Zed + `kratu-lsp` for fine-grained math expressions).

### Workflow 4: Collapsible Performance, Reflection & ECS Debugging (`[Perf]`)
![VEd Workflow 4 — Minimal Collapsible Debug & Performance HUD](docs/ui/ved_wf4_minimal_perf_debug.jpg)

1. Click **`Pause`** (`Space`) and **`Step +1`** (`.`) on the top floating pill to freeze and step the simulation one `FixedUpdate` tick at a time, toggling `debug::gizmo_*` wireframes directly in the full-bleed viewport.
2. Toggle **`[Perf]`** (`P`) to reveal the single compact bottom-right drawer (`~340px`, tabs: `Perf | Trace`): live FPS/ECS ms, `ScheduleControl` per-system µs timings with lock-free mute checkboxes, live `.probe("tag")` row counts (`ProbeMetrics`), `LogRingBuffer` tail, and compact `Diagnostic::render` error cards with an **`LKG Active`** rollback badge.
3. Click **`Run Once`** (`O`) to fire non-crashing `once` + `assert!` invariant checks or switch `DynamicStates` live, then collapse `[Perf]` back to full-bleed gameplay.

---

## 4. Technical Architecture & Subsystem Boundaries

* **Strict Isolation (`ADR-09`):** All UI (`bevy_feathers`, `bsn!`, `bevy_picking`, gizmo interaction) lives strictly in `crates/ved`. `kalpa_runtime` gains only a ~40-LOC UI-free `ProbeMetrics` resource + per-system µs timing on `ScheduleControl` (zero new `KalpaHostApi` slots).
* **Lossless CST Single Source:** `crates/ved/src/graph/**` projects directly from `crates/kratu`'s `rowan` CST + `MirModule` and writes `@meta(pos: [x, y])`, asset paths, and structural edits back to `.kratu` byte-for-byte.
* **Explicit Non-Goals:** No permanent multi-pane IDE chrome, no standalone bottom Asset Browser, no embedded code editor (use Zed + `kratu-lsp`), no proprietary scene/graph file formats, no `bevy_egui`, and no Cranelift line-level DAP debugger.

---

## 5. Phased Implementation Roadmap (3 Lean Vertical Slices)

| Phase | Scope & LOC Target | Key Deliverables |
|---|---|---|
| **VEd-1: Minimal Shell, Primary CST Node Graph & Inline Asset Nodes** | `crates/ved/src/{lib,theme,pill,graph/**}.rs` (`<1,100 LOC`) | `VedPlugin`, `ved_blender_theme()`, instant-collapse top floating pill (`F12`), primary translucent dot-grid Kratu Node Graph projecting `component`/`resource`/`state`/`fsm`/`sys`/`schedule` from `rowan` CST, inline `SurfaceAssets`/`MeshSource` asset-picker nodes, `@meta(pos)` drag round-trip, and `+ Add Node / Asset...` quick-wiring (`<15 ms` live JIT reload). |
| **VEd-2: Collapsible `[Inspect]` Drawer & Direct 3D Composition** | `crates/ved/src/{camera,gizmo,inspect,compose}.rs` (`<800 LOC`) | `PanOrbitCamera` + RMB+WASD + `F` focus, 3D `bevy_picking`, direct RGB Translate/Rotate/Scale gizmos (`Q`/`W`/`E`/`R`), single slim collapsible `[Inspect]` drawer (entity `ChildOf` tree + typed `Transform`/`SurfaceParams` + generic `FieldDesc` POD inspector), and `Sync to .kratu` CST writer. |
| **VEd-3: Collapsible `[Perf]` Drawer, Tracing & ECS Debugger** | `crates/ved/src/{perf,trace}.rs` + ~40-LOC `ProbeMetrics` in `kalpa_runtime` (`<500 LOC`) | Compact collapsible bottom-right `[Perf | Trace]` drawer (4 Hz FPS/ECS/archetype/`SurfaceMaterialCache` stats, `ScheduleControl` µs timings + mute checkboxes, `.probe()` live row counters, `LogRingBuffer` + `Diagnostic::render` LKG pill), `DynamicStates` switcher, and `once` trigger. |
