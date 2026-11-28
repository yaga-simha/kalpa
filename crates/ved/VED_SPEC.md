# VEd (Visual Editor) Specification — Kalpa & Kratu

> **Crate Target:** `crates/ved` (`VedPlugin`, `#![forbid(unsafe_code)]`, always-on default UI in `examples/sandbox`, optional plugin for downstream Bevy apps)
> **Target Stack:** Bevy `0.20.1` (`bevy_feathers` + `bsn!` + `bevy_ui` + `bevy_picking` + `bevy_gizmos` + `custom_cursor`, zero `bevy_egui`) · `kalpa_abi` (`0x0001_0000`, frozen 13 slots) · `kalpa_sync` · `kalpa_runtime` (100% UI-free). **Zero `kratu` or `cranelift-*` dependency in `crates/ved`.**
> **Look & Feel:** **Blender Dark-Slate Tiled Workspaces** — non-overlapping Workspace Presets (`Play` · `Scene` · `Systems` · `Perf`), true `Camera::viewport` tiling, collapsible side panels, keyboard-first ergonomics, and 1-key (`F12` / `Ctrl+Space`) instant collapse to 100% full-bleed gameplay.

---

## 1. Executive Summary, Core Philosophy & Architecture Decisions

**VEd (Visual Editor)** is a sleek, ultra-lean native Bevy `0.20.1` editor plugin (`VedPlugin`) built on top of Kalpa. It gives game developers everything needed to **inspect, manipulate, test, tune, and profile** a live Bevy/Kalpa game at runtime—while strictly refusing to absorb external authoring tools or accumulate fragile editor bloat.

### 1.1 Core Principles & Anti-Creep Boundaries

1. **External Tools Own Authoring & Persistence; VEd Is 100% Read-Only on Disk:**
   * **Scripts (`.kratu`, Rust):** Authored in Zed (`kratu-lsp`) or `$EDITOR`. VEd never writes `.kratu` files on disk—eliminating save races and file-watcher loops. Instead, VEd offers 1-click **`Copy as .kratu`** snippets for tuned `resource`s and components, triggers manual reloads, and displays line-accurate diagnostics.
   * **Textures, Shaders & 3D Models:** Authored in external tools (Blender, Krita, Aseprite, Zed for `.wesl`). VEd provides lazy inline asset pickers on `SurfaceAssets` / `MeshSource` and 1-click **Open in External Editor**, **without** embedding a texture painter, shader graph, 3D modeler, or background filesystem watcher.
   * **Structural Ownership Stays in Code/Scripts:** VEd inspects and tweaks existing runtime entities, components, resources, dynamic systems, and states. It does **not** spawn/despawn entities or perform live component add/remove surgery.
2. **Blender-Inspired Tiled Clarity (Zero Window Clutter):**
   * Non-overlapping **Workspace Presets** (`Play` · `Scene` · `Systems` · `Perf`) across a single slim top bar, paired with true non-overlapping `Camera::viewport` 3D rendering and full-height collapsible side panels in `Scene`.
   * Zero floating window spaghetti, zero 2D node canvas, and instant **`F12` / `Ctrl+Space`** collapse to 100% unobstructed full-bleed gameplay.
3. **Kalpa POD + Curated Bevy Built-ins Only (Zero `bevy_reflect` Noise):**
   * VEd inspects and edits **only** `KalpaHostRegistry`-registered POD components/resources (`FieldDesc` `type_tag 0..=21`) and curated built-ins (`Transform`, `GlobalTransform`, `EntityName`, `ChildOf`, `SurfaceParams`, `SurfaceAssets`, `ShaderUniforms`, `MeshSource`, `LightParams`, `CameraParams`, `FrameTime`, `InputSnapshot`, `DynamicStates`).
   * Zero `bevy_reflect` traversal means zero low-level Bevy render/UI/asset component clutter.
4. **Live Continuous World + Instant Revert/Reset:**
   * The game world stays live at all times (`SimTransport` Play / Pause / Step +1). Runtime edits show subtle orange override dots (`●`); double-click or middle-click any dot to revert that single field, or click **Reload Scripts** (`R` / `reload_kratu_assets`) for a clean reset.

### 1.2 Architecture Decision Log (`VED-ADR-01` .. `VED-ADR-08`)

| ID | Decision | Why & Failure Mode Prevented |
|---|---|---|
| **`VED-ADR-01`** | **True non-overlapping `Camera::viewport` tiling** (`VedViewportSlot`) | Drawing panels directly over a full-screen 3D viewport offsets the camera center behind the Outliner/Inspector, clips gizmos behind sidebars, and wastes picking raycasts under UI. `Camera::viewport` gives Blender-exact framing and accurate picking. |
| **`VED-ADR-02`** | **Explicit 4-state `VedInputFocus` arbitration in `PreUpdate`** | Prevents `Space`, `WASD`, `W`/`E`/`R`, or mouse drags inside VEd widgets or Editor Free-Cam from leaking into Kalpa's `InputSnapshot` (`keys_down` / `keys_just_pressed` / `mouse_buttons`) and accidentally triggering game controls. |
| **`VED-ADR-03`** | **Retained `bevy_feathers` widget trees + `10 Hz` telemetry vs. `60 Hz` active drag** | Immediate-mode UI rebuilding every frame causes `bevy_ui` layout churn and steals slider/text focus. VEd rebuilds panel trees only when `SelectedEntity` or `KalpaRegistryRevision` changes, refreshes telemetry at `10 Hz`, and updates only the actively dragged widget at `60 Hz`. |
| **`VED-ADR-04`** | **Archetype-first `O(archetypes)` Outliner + virtualized ~40-row pool** | Iterating 100k entities or spawning 100k UI row nodes stalls frames. Scanning `world.archetypes()` folds unnamed identical-signature batches (`▸ Pillar (×12)`) in microseconds while rendering into a fixed ~40-row `bevy_ui` pool. |
| **`VED-ADR-05`** | **100% read-only on disk (`Copy as .kratu` only; zero `kratu` / Cranelift dep in `ved`)** | Eliminates brittle CST heuristic patching on `spawn`/`spawn_batch`, prevents Zed save conflicts and file-watcher feedback loops, and keeps non-JIT builds of `crates/ved` free of `crates/kratu` and Cranelift. `kalpa_runtime` captures `State`/`Enum` variant names straight from `MirModule` under `kratu-jit` (falling back to `Variant(i)` for `.cdylib`). |
| **`VED-ADR-06`** | **No snapshot/restore engine; rely on Pause/Step, single-field revert & `reload_kratu_assets`** | Avoids ~600–800 LOC of fragile entity-remapping code and eliminates half-restored zombie entities when native Rust stateful components (timers, audio, physics) exist alongside Kalpa POD data. |
| **`VED-ADR-07`** | **Clickable RGB 3D Gizmos only (no parallel modal `G`/`R`/`S` engine) & no bottom browser panel** | Eliminates duplicate 3D transform math and duplicate filesystem polling; lazy inline Inspector pickers + Loaded `.kratu` Modules in `Systems` free 100% vertical viewport height in `Scene`. |
| **`VED-ADR-08`** | **Zero-alloc `KalpaInspectorExt` + flat `FieldDesc` editing** | Cached `&[KalpaTypeMeta]` and buffer-reuse `read_pod_*_into` keep per-frame heap allocations at zero; flat `FieldDesc` editing with read-only summaries for nested `Struct`/`Array`/arbitrary `Option<T>` avoids a complex recursive reflection mirror in `kalpa_runtime`. |

---

## 2. Visual Language, Tiled Layout, Input Focus & UX Details

### 2.1 Visual Language — Blender Dark-Slate (`ved_blender_theme()`)

Built exclusively on Bevy `0.20.1` `bevy_feathers` (`@FeathersButton`, `@FeathersCheckbox`, `@FeathersSlider`, `@FeathersToggleSwitch`, `bsn!`, `UiTheme`, `tokens`) and `bevy_ui`—with **zero `bevy_egui`**:

* **Surfaces & Chrome:** Matte dark-slate tiled panels (`#1D1D1D` deep canvas/console, `#282828` primary panel fill, `#303030` sub-headers/rows), `1px` `#181818` hairline dividers, `4–6px` compact radii, high-density monospace numeric fields (`tabular-nums` alignment so scrubbing numbers never jitters row widths).
* **Semantic Color Discipline:**
  * **Primary Text / Secondary Labels:** `#E5E5E5` / `#9E9E9E` (dimmed `#6E6E6E` for read-only fields).
  * **Blender Cobalt Blue (`#4772B3`):** Active Workspace tab, active tool/camera toggle, enabled system row.
  * **Warm Orange (`#E87D0D`):** Selected 3D entity outline/gizmo focus, `Paused` simulation badge, and ephemeral runtime-modified field override dots.
  * **Alert Red (`#D94A4A`):** `LKG Active` hot-reload rollback badge, broken `.kratu` compile error cards, and `ERROR` log entries.
  * **Live Green (`#4CAF78`):** Clean JIT reload confirmation (`8.7 ms JIT`) and active `DynamicStates` variant indicator.
  * **Axis Colors (Blender Standard):** X = `#E05252` (Red), Y = `#66B856` (Green), Z = `#4C88E0` (Blue).

### 2.2 Workspace Presets & Tiled Layout

```text
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ [Play] [Scene] [Systems] [Perf]  │ ⏯ Space │ ⏭ . │ ⚡ O │ ↻ Reload │ 📷 Editor │ LKG/FPS │ F12 │
├──────────────┬───────────────────────────────────────────────────────────┬───────────────┤
│              │                                                           │               │
│   OUTLINER   │                   3D VIEWPORT                             │   INSPECTOR   │
│  (O(arch)    │        (True Camera::viewport sub-rect, full height;      │  (Built-ins,  │
│   ChildOf +  │         bevy_picking + Clickable RGB Gizmos W/E/R)        │   Flat POD,   │
│   Batch Fold)│                                                           │   Lazy Picker,│
│              │                                                           │   Copy .kratu)│
└──────────────┴───────────────────────────────────────────────────────────┴───────────────┘
```

1. **Slim Top Bar (`32px`, Always Present Unless Collapsed via `F12` / `Ctrl+Space`):**
   * **Left — Workspace Tabs:** `Play` · `Scene` · `Systems` · `Perf`.
   * **Center — Transport & Reset:** `Play / Pause` (`Space`) · `Step +1` (`.`) · `Run Once` (`O`) · `Reload Scripts` (`R`, triggers `reload_kratu_assets`).
   * **Right — Viewport & Status Pills:** Camera mode pill (`Editor Cam` / `Game Cam`), conditional red **`LKG Active`** pill (click jumps straight to `Perf` Console), live `FPS / ms` pill, and `F12` collapse hint.
2. **`Play` Workspace:** Full-bleed viewport + slim top bar (`F12` / `Ctrl+Space` hides even the top bar for 100% pure gameplay).
   ![VEd Play Workspace](docs/ui/ved_ws1_play.jpg)
3. **`Scene` Workspace:**
   * **Left Collapsible Outliner (`240px`, `T`):** Virtualized `O(archetypes)` `ChildOf` tree with search query bar + consecutive unnamed sibling batch folding (`▸ Pillar (×12)`).
   * **Center `VedViewportSlot` (Full Vertical Height):** Non-overlapping rect driven via `Camera::viewport` (`bevy_picking`, constant-screen-size clickable RGB Gizmos `W`/`E`/`R`).
   * **Right Collapsible Inspector (`280px`, `N`):** Typed editors for curated built-ins + flat `FieldDesc` POD components, lazy inline asset dropdown pickers on `SurfaceAssets` / `MeshSource`, 1-click **Open in External Editor**, and 1-click **`Copy as .kratu`**.
   ![VEd Scene Workspace](docs/ui/ved_ws2_scene.jpg)
4. **`Systems` Workspace:**
   * **Top — Loaded `.kratu` Modules Card:** Lists active/failed `.kratu` modules with path, JIT compile ms, `Loaded` / `LKG Active` badge, manual **Reload**, and **Open in External Editor**.
   * **Left/Main — Kalpa Dynamic Schedules & Systems Swimlane:** Lists Kalpa dynamic systems registered via `ScheduleControl` (grouped by `Startup`, `PreUpdate`, `FixedUpdate`, `Update`, `PostUpdate`, `Last`; note native Rust Bevy systems are omitted), showing module ownership, lock-free **Mute** toggle, **EMA smoothed + peak µs timing**, and **`Run Once`** trigger.
   * **Right Top — Global Resources Editor:** Live `FieldDesc` tuning for `SandboxConfig` and other POD `resource` singletons (+ **`Copy as .kratu`** and read-only `FrameTime` / `InputSnapshot` telemetry).
   * **Right Bottom — `DynamicStates` & Substates Switcher:** Live state/substate tree displaying variant names (captured from `MirModule` during `kratu-jit` load, or `Variant(i)` for `.cdylib`) and 1-click transition buttons.
   ![VEd Systems Workspace](docs/ui/ved_ws3_systems.jpg)
5. **`Perf` Workspace:**
   * **Top Metrics Strip (`10 Hz`):** Live FPS, frame ms, `FixedUpdate` tick rate, entity & archetype counts, active `.kratu`/`.cdylib` module count, `SurfaceMaterialCache` cached handle count.
   * **Main — Filterable `LogRingBuffer` Console:** Level filters (`TRACE`..`ERROR`), substring search, target filter (`kalpa::kratu`, `sandbox`, etc.), plus pinned `Diagnostic::render` error cards with `LKG Active` status and **Open at Line in Editor**.
   ![VEd Perf Workspace](docs/ui/ved_ws4_perf.jpg)

### 2.3 True Tiled Viewport (`Camera::viewport`) & `kalpa_sync` Ordering

* **Dynamic Viewport Sub-Rect:** In `Scene` (and `Play` when the top bar is visible), an invisible `VedViewportSlot` `bevy_ui` node occupies the center flex area. Each frame in `PostUpdate`, VEd reads `ComputedNode` + `UiGlobalTransform` (scaled to physical window pixels) and writes `Camera::viewport = Some(Viewport { physical_position, physical_size, .. })` on the active camera.
* **Zero-Crop Collapse (`F12`):** When collapsed to full-bleed gameplay, `Camera::viewport` resets to `None` so the game renders edge-to-edge at native resolution.
* **`kalpa_sync` Ordering Guard:** `kalpa_sync::sync_cameras` updates `Camera::is_active` whenever `Changed<CameraParams>` fires (e.g., when tweaking `CameraParams::fov_deg` or `clear_color` in the Inspector). Therefore, **`ved_apply_viewport_camera` MUST run in `PostUpdate.after(kalpa_sync::sync_cameras)`** so editing `CameraParams` while in `Editor Cam` never hijacks `Camera::is_active` back to the game camera.

### 2.4 Input Arbitration State Machine (`VedInputFocus`)

VEd maintains a clean **4-state** `VedInputFocus` resource evaluated in `PreUpdate` **after** `kalpa_runtime::refresh_input_snapshot` and **before** `KalpaDynamicSet`:

```text
  ┌──────────────────┐  click viewport / Editor Cam   ┌──────────────────┐
  │  ViewportGame    │◄──────────────────────────────►│  ViewportEditor  │
  │ (InputSnapshot   │  switch to Game Cam / F12      │ (MMB/RMB+WASD,   │
  │  passes through) │                                │  picking, W/E/R  │
  └────────┬─────────┘                                │  RGB Gizmos)     │
           │                                          └────────┬─────────┘
           │ focus text field / drag UI slider or gizmo        │
           ▼                                                   ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                 UiTextInput / UiWidgetDrag                  │
  │           (InputSnapshot masked; 60 Hz active drag)         │
  └─────────────────────────────────────────────────────────────┘
```

* **`InputSnapshot` Masking Rule:** Whenever `VedInputFocus` is **not** `ViewportGame` (or whenever the pointer hovers a visible VEd UI panel), VEd masks `InputSnapshot` (`keys_down`, `keys_just_pressed`, `mouse_buttons`, `scroll_delta` cleared to `0`). Pressing `Space`, `W`/`A`/`S`/`D`, `O`, or typing `"hero_cube"` in the Outliner search box never leaks into Kratu gameplay systems.

### 2.5 Sleek UX Micro-Interactions

1. **Numeric Scrubbing, Single-Field Revert & Zero-Dep `Copy as .kratu`:**
   * Built directly on Bevy `0.20.1` `bevy_feathers::controls::{number_input, slider, text_input, color_input, select, checkbox}`—with **`Shift`** (`0.1×` fine precision) and **`Ctrl`/`Cmd`** (step snap) on drag inputs, plus warm orange **override dots** (`●`) next to runtime-edited fields.
   * **Double-click or Middle-click on an orange override dot** reverts just that single field to its pre-edit baseline (or registered `default_bytes`).
   * **1-Click `Copy as .kratu`:** Formats the selected component or resource as ready-to-paste `.kratu` syntax (e.g. `SurfaceParams { metallic: 0.05, roughness: 0.58 }`) and copies via a zero-dependency OS clipboard pipe (`pbcopy` on macOS, `wl-copy`/`xclip` on Linux, `clip` on Windows) with an inline selectable `text_input` fallback if headless.
2. **Continuous Euler Drag Cache (`InspectorEulerCache`):**
   * Caches the `(Entity, [f32; 3] euler_deg)` currently edited in the Inspector and reconstructs `Quat::from_euler(EulerRot::YXZ, ...)` during drag, preventing `±90°` gimbal jumps when scrubbing `Transform::rotation`.
3. **Clickable Constant-Screen-Size RGB 3D Gizmos (`W` / `E` / `R`):**
   * Gizmo handle radius/length scales by `distance(cam_pos, entity_pos) * tan(fov / 2.0) * k` so Translate (`W`), Rotate (`E`), and Scale (`R`) handles stay equally clickable at any zoom distance, with Global/Local orientation toggle and `Ctrl`/`Cmd` increment snapping (`0.25 m` / `15°` / `0.1×`).
   * Because entities may be `ChildOf` children, gizmo drags convert world-space ray/plane deltas into local `Transform` space via the parent's `GlobalTransform` inverse.
4. **Driven-Field Detection & Drag Isolation:**
   * When VEd edits a field, it records `(entity, handle, field_offset, last_ved_write_tick)`. If Bevy's component `changed_tick` advances on a later frame *without* a VEd write, the row shows a subtle pulsing **`Driven`** pill (*"Overwritten at runtime by active system"*).
   * During `UiWidgetDrag`, inbound ECS->UI readback pauses for the actively dragged widget so `10 Hz` telemetry refreshes never fight a `60 Hz` drag.
5. **`F12` Collapse Whisper:**
   * Pressing `F12` / `Ctrl+Space` hides all panels immediately and shows a tiny bottom-center translucent pill (`VEd Hidden — F12 to Restore`) that fades out over `1.5 s`, leaving zero pixels of editor chrome over gameplay.
6. **Archetype-First Virtualized Outliner & Batch Folding (`O(archetypes)`):**
   * Scans `world.archetypes()` rather than iterating every entity (`<= 10 Hz` refresh), building a compact `Vec<OutlinerNode>` rendered into a fixed pool of ~40 recycled `bevy_ui` row nodes.
   * **Deterministic Naming & Batch Folding:** Named entities show `EntityName`; consecutive unnamed root entities sharing an archetype containing at least one Kalpa component fold into a single expandable group (`▸ Pillar (×12)`)—only enumerating individual entity IDs (`Pillar #0`..`Pillar #11`) when expanded.
   * **Filter Syntax:** Plain substring (`hero`), `tag:Pillar`, `comp:CubeMotion`, and `dirty:` (entities with active VEd overrides).

### 2.6 Complete Inspector Widget Mapping Table

#### Curated Built-In Components & Resources

| Type (ABI Size) | VEd Inspector Controls | Notes |
|---|---|---|
| **`Transform` (`48 B`)** | Color-coded `X`/`Y`/`Z` numeric inputs for `translation`, continuous Euler deg (`InspectorEulerCache`) for `rotation`, uniform-link toggle + `X`/`Y`/`Z` for `scale` | Runtime `offset_of!` via `TransformLayout`; stamps `Changed<Transform>` |
| **`GlobalTransform` (`64 B`)** | Read-only collapsed world position / rotation / scale summary | Computed in `PostUpdate` |
| **`EntityName` (`68 B`)** | Single-line UTF-8 `text_input` (`InlineStr<64>`, max 64 bytes) | Bidirectionally synced with Bevy `Name` in `PostUpdate` |
| **`SurfaceParams` (`48 B`)** | `base_color` `color_input`, `emissive` HDR RGBA, `metallic` (`0..1`), `roughness` (`0..1`), `unlit` checkbox, `alpha_mode` (`Opaque`/`Mask(0.5)`/`Blend`/`Add`), `cull_mode` (`Back`/`Front`/`None`), `shader_defs` hex mask | Triggers `kalpa_sync` COW fork + in-place `AbstractMaterial` update |
| **`SurfaceAssets` (`792 B`)** | `vert_shader` (`InlineStr<128>`), `frag_shader` (`InlineStr<128>`), `tex_paths[0..4]` (`InlineStr<128>`, bound to `tex0..tex3` `@binding(101..=108)`)—each with **lazy inline asset picker** + **Open** button | Cold column; `assets/` scanned only when picker dropdown opens |
| **`ShaderUniforms` (`128 B`)** | 8 numbered `vec4<f32>` rows (`params[0..8]` `@binding(100)`); non-zero rows expanded, zero rows collapsed under `Show unused slots` | Ideal for live shader parameter tweaking |
| **`MeshSource` (`152 B`)** | `kind` `select` (`0=Cuboid`, `1=Sphere`, `2=Plane3d`, `3=Cylinder`, `4=External Asset`); contextual `dims` labels (`[W, H, D]` / `[Radius]` / `[W, D]` / `[Radius, H]`); lazy `path` (`InlineStr<128>`) picker when `kind == 4` | Triggers `kalpa_sync::sync_meshes` in `PostUpdate` |
| **`LightParams` (`28 B`)** | `kind` (`0=Point`, `1=Directional`, `2=Spot`), `color` `color_input`, `intensity` (`lm` for Point/Spot, `lux` for Directional), `range` (dimmed for Directional), `shadows_enabled` checkbox | Triggers `kalpa_sync::sync_lights` in `PostUpdate` |
| **`CameraParams` (`32 B`)** | `clear_color` `color_input`, `fov_deg` (`10..120`), `near`, `far`, `active` checkbox | Triggers `kalpa_sync::sync_cameras`; `ved_apply_viewport_camera` preserves Editor Cam |
| **`FrameTime` (`24 B`) / `InputSnapshot` (`96 B`)** | Read-only telemetry cards in `Systems > Resources` (`dt`, `fixed_dt`, `elapsed`, `frame`; active key count, cursor pos) | Telemetry only |

#### Generic Flat `FieldDesc` POD Widgets (`type_tag 0..=21`)

| `type_tag` | Type | VEd Widget |
|---|---|---|
| `0` | `Bool` (`u8` `0`/`1`) | `checkbox` |
| `1..=8` | `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64` | Integer `number_input` (clamped to integer bounds) |
| `9`, `10` | `F32`, `F64` | Float `number_input` (`Shift` fine, `Ctrl` snap) |
| `11..=13` | `Vec2`, `Vec3`, `Vec4` | Multi-axis color-coded `X`/`Y`/`Z`/`W` inputs (plus optional color hint when field name contains `color`/`tint`) |
| `14` | `Quat` | Euler degrees `X`/`Y`/`Z` (`InspectorEulerCache`) + raw XYZW tooltip |
| `15` | `Mat4` | Collapsible 4×4 compact float grid |
| `16` | `Entity` (`EntityBits`) | Clickable entity chip (`"hero_cube" (#12)` or `Invalid (0)`)—clicking jumps `SelectedEntity` |
| `17` | `InlineStr<N>` | Bounded UTF-8 `text_input` (`len` clamped to `N`) |
| `20` | `Enum` | `select` dropdown using `MirModule` variant names (or `Variant(discriminant)` fallback for `.cdylib`) |
| `21` (if `Entity`) | `Option<Entity>` | Checkbox toggle (`Some` / `None` via `EntityBits(0)` sentinel) + clickable entity chip |
| `18`, `19`, `21` (other) | `Array`, nested `Struct`, arbitrary `Option<T>` | **Read-only summary badge** (`[len × stride B]` / `Struct (size B)`)—zero recursive reflection mirror in `kalpa_runtime` |

### 2.7 Complete Hotkey Reference

| Scope | Shortcut | Action |
|---|---|---|
| **Global** | `F12` or `Ctrl+Space` | Collapse / restore all VEd UI (`1.5 s` fading whisper -> 0 pixels) |
| **Global** | `1` / `2` / `3` / `4` | Switch Workspace (`Play` / `Scene` / `Systems` / `Perf`) |
| **Global** | `Space` | `SimTransport` Play / Pause (`FixedUpdate`) |
| **Global** | `.` | `SimTransport` Step `+1` `FixedUpdate` tick (auto-pauses) |
| **Global** | `O` | Trigger `Once` verification systems (`OncePre`/`OncePost`) |
| **Global** | `R` | Reload `.kratu` assets (`reload_kratu_assets`) / reset scene |
| **Scene** | `T` / `N` | Toggle Left Outliner / Right Inspector panels |
| **Viewport** | `C` | Toggle `Editor Free-Cam` ↔ `Game Camera` |
| **Viewport** | `MMB` / `Shift+MMB` / `Scroll` | Orbit / Pan / Zoom (Editor Free-Cam) |
| **Viewport** | `RMB + W/A/S/D/Q/E` (+ `Shift`) | Fly-through camera (+ sprint) |
| **Viewport** | `F` or `Numpad .` | Frame / Focus Editor Free-Cam on selected entity |
| **Gizmo** | `W` / `E` / `R` (while viewport focused) | Switch RGB 3D Gizmo mode: Translate / Rotate / Scale |
| **Gizmo** | `Ctrl` / `Cmd` (hold) | Increment snap (`0.25 m` / `15°` / `0.1×`) |
| **Viewport** | `Esc` | Clear entity selection (or cancel active gizmo drag) |

---

## 3. Detailed End-to-End Usage Scenarios

Every scenario below traces a concrete workflow inside `examples/sandbox` (driving `assets/scripts/cube.kratu` and `assets/shaders/hologram.wesl`), detailing exact user actions, UI feedback, under-the-hood Kalpa/Bevy mechanics, edge cases, and outcomes.

---

### Scenario 1: Play-to-Inspect Loop & Live Material/POD Tuning

* **Goal & Context:** You are playing the live `cube.kratu` sandbox and want to check why `"hero_cube"` looks too metallic against `"orbit_light"`, tune its surface look while paused, inspect its Kratu `CubeMotion` fields, and drop straight back into full-bleed gameplay.
* **Preconditions:** `sandbox` is running with `VedPlugin` and `--features kratu-jit`. `cube.kratu` has spawned `"hero_cube"` (`Cube`, `CubeMotion`, `Transform`, `MeshSource`, `SurfaceParams`, `SurfaceAssets`), child `"orbit_light"`, and 12 `Pillar` entities. You start in `Play` or collapsed (`F12`).
* **Step-by-Step Interaction Flow:**
  1. Press **`F12`** (or `2`) to switch from full-bleed gameplay into **`Scene`**. The Outliner (`240px`) and Inspector (`280px`) appear cleanly while `VedViewportSlot` shrinks `Camera::viewport` to the center rect so nothing is occluded.
  2. Press **`Space`** to pause `FixedUpdate` (`orbit_cubes` stops). The top-bar transport pill turns orange **`Paused`**.
  3. Left-click the cyan cube in the 3D viewport. `bevy_picking` selects `"hero_cube"`—its outline and RGB gizmo highlight in warm orange, the Outliner expands/scrolls to `"hero_cube"`, and the Inspector populates with `EntityName`, `Transform`, `MeshSource`, `SurfaceParams`, `SurfaceAssets`, `CubeMotion`, and tag `Cube`.
  4. In the Inspector under `SurfaceParams`, drag **`roughness`** from `0.25` to `0.58` and **`metallic`** from `0.35` to `0.05` (holding `Shift` for `0.1×` fine scrubbing). Orange override dots (`●`) appear beside both fields.
  5. Under `CubeMotion`, uncheck **`active`** (`false`) to freeze just this cube's orbit logic, or leave it `true` and press **`Space`** to observe the tuned roughness under live lighting.
  6. Notice `SurfaceParams::base_color` shows a subtle pulsing **`Driven`** pill once `orbit_cubes` resumes: VEd detects `orbit_cubes` overwriting `base_color` every tick (`mix(COLOR_CYAN, COLOR_MAGENTA, ...)`), while your `roughness` and `metallic` overrides stay intact.
  7. Press **`F12`** to collapse all VEd chrome—showing the `1.5 s` fading `VEd Hidden — F12 to Restore` whisper—and evaluate the final look in unobstructed gameplay.
* **Under-the-Hood Mechanics:**
  * `Space` toggles `SimTransport::paused`, gating `FixedUpdate` via `sim_should_run` while `Update`, `PostUpdate`, and `VedPlugin` continue running at full frame rate.
  * `KalpaInspectorExt::write_pod_component` writes edited bytes for `SurfaceParams` / `CubeMotion` and stamps Bevy's `changed_ticks` + dense `Column::get_summary_tick()`.
  * In `PostUpdate`, `kalpa_sync::sync_surface_materials` sees `Changed<SurfaceParams>`, forks `"hero_cube"` once via `OwnedMaterialHandle` (COW) if shared, and updates `Assets<AbstractMaterial>` in-place with zero VRAM leak.
  * Telemetry refreshes at `10 Hz`, while `VedInputFocus::UiWidgetDrag` isolates the actively dragged slider at `60 Hz` without rebuilding widget trees.
* **Edge Cases & Guardrails:**
  * `GlobalTransform` renders dimmed/read-only so users never fight `PostUpdate` transform propagation.
  * Driven detection (`changed_tick > last_ved_write_tick`) prevents confusion when a running system overwrites an edited field.
* **Observable Outcome:** Live PBR and custom Kratu POD tuning at 60 FPS with zero recompiles and instant collapse back to pure gameplay.

---

### Scenario 2: Blender-Style 3D Navigation, Dual Camera & Clickable RGB 3D Gizmos

* **Goal & Context:** You want to reposition `"orbit_light"` (a child of `"hero_cube"`) and inspect how its point light hits the 12 `Pillar`s from behind—without touching the player's `MainCamera`.
* **Preconditions:** In `Scene` workspace, `MainCamera` (`CameraParams`) is initially active.
* **Step-by-Step Interaction Flow:**
  1. Press **`C`** (or click the top-bar `Game Cam` pill) to switch to **`Editor Cam`**. VEd activates `VedEditorCamera` initialized to `MainCamera`'s current pose so there is no jarring jump.
  2. Hold **`MMB`** to orbit, **`Shift+MMB`** to pan, and **`Scroll`** to zoom; then hold **`RMB + W/D`** + **`Q`** (`Shift` to sprint) to fly behind the 12 pillars. `VedInputFocus::ViewportEditor` masks `InputSnapshot` so `W/A/S/D` never triggers game controls.
  3. In the Outliner, expand `"hero_cube"` and click child **`"orbit_light"`**. Press **`F`** to frame `VedEditorCamera` smoothly onto `"orbit_light"`. Notice the 12 unnamed pillars sit collapsed neatly as `▸ Pillar (×12)` above it.
  4. With the RGB Translate gizmo (`W`) active—scaling to constant screen size regardless of zoom—drag the blue Z arrow to `-0.85 m`, then toggle Global/Local, hold **`Ctrl`/`Cmd`** for `0.25 m` snapping, and drag the green Y arrow up `+0.50 m`.
  5. Switch to Rotate (`E`) and scrub/drag an axis handle; `InspectorEulerCache` keeps Euler degrees continuous past `±90°`.
  6. In the Inspector, test tweaking `MainCamera`'s `CameraParams::fov_deg` from `45.0` to `55.0` while staying in `Editor Cam`—`ved_apply_viewport_camera` (ordered `.after(sync_cameras)`) keeps `Editor Cam` active until you press **`C`** to inspect through `MainCamera`.
* **Under-the-Hood Mechanics:**
  * `VedEditorCamera` toggles `Camera::is_active` and `Camera::viewport` strictly `.after(kalpa_sync::sync_cameras)` in `PostUpdate`.
  * Because `"orbit_light"` carries `ChildOf("hero_cube")`, RGB gizmo drags convert world-space axis/plane ray intersections into local `Transform` space using `"hero_cube"`'s `GlobalTransform` inverse.
* **Edge Cases & Guardrails:**
  * Entities without `Transform` hide the 3D gizmo cleanly.
  * Clicking a gizmo handle transitions `VedInputFocus` to `UiWidgetDrag` so `bevy_picking` doesn't accidentally deselect `"orbit_light"` behind the handle.
* **Observable Outcome:** Fast Blender-style 3D navigation and precision nested `ChildOf` placement with zero interference to `MainCamera` or gameplay input.

---

### Scenario 3: Clean Playtest Reset & Single-Field Revert

* **Goal & Context:** After pausing, stepping, and experimenting with aggressive tweaks across several components on `"hero_cube"` and `SandboxConfig`, you want to undo a specific mistake cleanly—or reset the entire scripted scene back to its initial state.
* **Preconditions:** Several fields carry orange override dots (`●`), and simulation has progressed.
* **Step-by-Step Interaction Flow:**
  1. Decide you pushed `SurfaceParams::metallic` too far (`0.95`): **double-click** (or middle-click) its orange override dot (`●`). The field immediately reverts to its baseline (`0.35`) and the orange dot clears—leaving all your other tweaks (`roughness = 0.58`, `SandboxConfig::orbit_speed = 2.1`) intact.
  2. Now suppose an experimental system moved entities out of bounds and you want a clean slate: click **`Reload Scripts`** in the top bar (or press **`R`**).
  3. VEd triggers `kalpa_runtime::reload_kratu_assets` (and optional `sandbox` scene reset), cleanly re-initializing `.kratu` modules at `ModLifecycleFlush` so `setup_scene` and defaults start fresh.
* **Under-the-Hood Mechanics:**
  * VEd's `OverrideTracker` stores `(entity_or_resource_key, field_offset, baseline_bytes)` on first edit; single-field revert simply writes `baseline_bytes` back via `KalpaInspectorExt`.
  * `reload_kratu_assets` marks active `KalpaModuleAsset`s dirty and unloads old modules safely at `ModLifecycleFlush`.
* **Edge Cases & Guardrails:**
  * Avoiding heavyweight world snapshots keeps VEd free of half-restored native Rust zombie components; `Reload Scripts` gives deterministic clean resets whenever scripts own scene setup.
* **Observable Outcome:** Instant per-field recovery for tuning mistakes plus 1-click clean scene/script resets.

---

### Scenario 4: Zero-Conflict External Script Editing & 1-Click `Copy as .kratu`

* **Goal & Context:** You tuned `SandboxConfig` (`orbit_speed = 2.1`, `pulse_amp = 0.42`) and `"hero_cube"`'s `SurfaceParams` (`metallic: 0.05, roughness: 0.58`) inside VEd, while editing logic in Zed at the same time. You want to persist your keepers cleanly without VEd ever fighting your Zed buffer.
* **Preconditions:** `cube.kratu` is loaded via `KalpaModuleAsset` and open in Zed (`kratu-lsp`).
* **Step-by-Step Interaction Flow:**
  1. Notice VEd never touches files on disk—your Zed buffer has zero merge conflicts or unexpected reloads.
  2. In `Systems > Resources` next to `SandboxConfig`, click **`Copy as .kratu`**. VEd formats the current live POD values into clean Kratu syntax:
     ```kratu
     resource SandboxConfig {
         orbit_speed: f32 = 2.1,
         pulse_amp: f32 = 0.42,
     }
     ```
     and copies it straight to your OS clipboard (confirmed by a toast: `Copied SandboxConfig as .kratu`).
  3. In `Scene > Inspector` on `"hero_cube"`, click **`Copy as .kratu`** on `SurfaceParams` (or **Copy Modified Fields**) to copy:
     ```kratu
     SurfaceParams { metallic: 0.05, roughness: 0.58 }
     ```
     and paste/adapt it inside `setup_scene` in Zed.
  4. Save in Zed: Bevy's `file_watcher` hot-reloads `cube.kratu` (and any `use` dependents) in `<15 ms` at `ModLifecycleFlush`.
  5. **Reverse Flow (External Editor → VEd):** In Zed, add `bob_freq: f32 = 2.6,` to `resource SandboxConfig` and save. `KalpaHostRegistry` migrates `orbit_speed = 2.1` and `pulse_amp = 0.42`, seeds `bob_freq = 2.6`, bumps `KalpaRegistryRevision`, and VEd's `Systems > Resources` panel immediately adds the `bob_freq` widget without restarting.
* **Under-the-Hood Mechanics:**
  * Clipboard write uses a tiny zero-dependency OS pipe (`pbcopy` / `wl-copy` / `xclip` / `clip`)—if unavailable in a headless/minimal environment, VEd shows a compact selectable `text_input` modal to `Cmd+C` manually.
  * `crates/ved` links zero `kratu` or Cranelift code.
* **Edge Cases & Guardrails:**
  * Read-only fields (`GlobalTransform`) and opaque nested `Struct`/`Array` summaries omit `Copy as .kratu` or mark themselves non-literal so you never paste invalid syntax.
* **Observable Outcome:** Frictionless copy-paste handoff to Zed with zero disk-race bugs and instant reverse hot-reload sync into VEd.

---

### Scenario 5: Lazy Inline Asset Pickers, Live Shader/Mesh Swapping & External Editor Handoff

* **Goal & Context:** You created `assets/shaders/wireframe_glow.wesl` in Zed and exported a texture from Krita or a mesh from Blender into `assets/`. You want to test them on `"hero_cube"` live and iterate in your external editor.
* **Preconditions:** `Scene` workspace is open; `"hero_cube"` is selected.
* **Step-by-Step Interaction Flow:**
  1. In the Inspector under `SurfaceAssets` (`792 B`), click the **`frag_shader`** (`InlineStr<128>`) dropdown picker. **Only at that moment**, VEd lazily scans `assets/` for `.wesl`/`.wgsl` files (zero background filesystem polling) and lists `shaders/hologram.wesl` and `shaders/wireframe_glow.wesl`.
  2. Select `shaders/wireframe_glow.wesl` (and optionally pick textures for `tex_paths[0..4]`, bound to `tex0..tex3` at `@binding(101..=108)`). `"hero_cube"` swaps shaders immediately in the viewport.
  3. Under `MeshSource` (`152 B`), switch `kind` across `Cuboid (0)` / `Sphere (1)` / `Plane3d (2)` / `Cylinder (3)` / `External Asset (4)`—when `4` is chosen, click the lazy `path` (`InlineStr<128>`) picker to bind a Blender-exported mesh.
  4. Want to tweak the pulse band width inside `wireframe_glow.wesl`? Click the **Open in External Editor** icon next to `frag_shader` (or next to `scripts/cube.kratu` in `Systems > Loaded Modules`). VEd launches `zed <workspace>/assets/shaders/wireframe_glow.wesl` (or `$EDITOR` / OS default) in the background.
  5. Save in Zed: Bevy's `file_watcher` hot-reloads the shader automatically; any WGSL/WESL compile error appears directly in `Perf > Console` via `LogRingBuffer`.
* **Under-the-Hood Mechanics:**
  * Writing `SurfaceAssets` or `MeshSource` stamps `Changed<SurfaceAssets>` / `Changed<MeshSource>`. In `PostUpdate`, `kalpa_sync` updates `KalpaShaderKey` / `Mesh3d` via `AssetServer` while keeping hot `SurfaceParams` cache-clean.
  * External editor launch spawns a detached `std::process::Command`.
* **Edge Cases & Guardrails:**
  * Asset paths longer than `128` UTF-8 bytes (`InlineStr<128>`) are rejected with a clear warning toast instead of silently truncating.
* **Observable Outcome:** Full-height 3D workspace in `Scene` with instant asset swapping and external-editor handoff, zero duplicate directory watchers.

---

### Scenario 6: Broken `.kratu` Edit & Last-Known-Good (LKG) Rollback Diagnostics

* **Goal & Context:** While editing `cube.kratu` (or an imported dependency in a `use` DAG cascade) in Zed, you save a syntax or type error and want immediate, line-accurate feedback without crashing your live session.
* **Preconditions:** Game is running smoothly.
* **Step-by-Step Interaction Flow:**
  1. In Zed, save `cube.kratu` with a type mismatch on line 122.
  2. At `ModLifecycleFlush`, `process_kratu_asset_events` runs Step 1 (Compile-All) across the topological cascade, catches the error, discards uncommitted `JITModule`s, and **keeps the Last-Known-Good module running uninterrupted**.
  3. Immediately in VEd:
     * Top bar displays a pulsing red **`LKG Active · 1 Error`** pill.
     * In `Systems > Loaded Modules`, `scripts/cube.kratu` shows a red `Error · LKG` badge.
  4. Click **`LKG Active`** (or press **`4`** for `Perf`). The Console pins a rustc-style **`Diagnostic::render`** card showing exact file path, `line:col` (`cube.kratu:122:18`), snippet, and error message (pinpointing the exact failing module even in a multi-file `use` cascade).
  5. Click **`Open at Line in Editor`** -> Zed jumps directly to `cube.kratu:122:18`.
  6. Fix the line in Zed and save. Within `<15 ms`, `ModLifecycleFlush` swaps in the valid module; the red `LKG Active` pill clears and a green toast confirms **`cube.kratu · 8.7 ms JIT`**.
* **Under-the-Hood Mechanics:**
  * `KratuAssetRegistry` exposes `KratuAssetStatus` (`Loaded { compile_ms, mod_id }` vs. `Failed { lkg_active, diagnostics }`) populated during `compile_and_commit_cascade`, paired with `LogRingBuffer` entries (`target: "kalpa::kratu"`).
* **Edge Cases & Guardrails:**
  * Live `SchemaMismatch` errors (e.g., resizing a live `component` field in `.kratu`) also roll back atomically to LKG and explain that a script reload/restart is needed to resize component layouts.
* **Observable Outcome:** Zero crashes, zero lost playtest state, and 1-click navigation straight back to the broken line in Zed.

---

### Scenario 7: System Triage, Lock-Free Muting, Deterministic Tick Stepping & `Once` Verification

* **Goal & Context:** You suspect an unexpected visual hitch or motion bug comes from `orbit_cubes` rather than `hologram.wesl` or `update_shader_uniforms`, and want to isolate systems, step one tick at a time, and run `verify_scene` invariants.
* **Preconditions:** `sandbox` is running with `cube.kratu` loaded.
* **Step-by-Step Interaction Flow:**
  1. Press **`3`** to open **`Systems`**.
  2. Inspect the **Loaded `.kratu` Modules** card (`scripts/cube.kratu · 8.7 ms JIT`) and the **Kalpa Dynamic Schedules** swimlane below it (`FixedUpdate`):
     * `orbit_cubes` (`sandbox::cube` · `@par`) — `42 µs (peak 68 µs)` — `[✓ Active]` toggle
     * `verify_scene` (`sandbox::cube` · `once(post)`) — `[Run Once ⚡]`
  3. Uncheck **`orbit_cubes`** (Mute). Immediately, `"hero_cube"` freezes its orbit and color cycle—while Rust's `update_shader_uniforms` continues animating `hologram.wesl` scanlines.
  4. Re-enable `orbit_cubes`, press **`Space`** to pause `FixedUpdate`, and press **`.`** (`Step +1`) three times while watching `FrameTime::elapsed` and `"hero_cube"`'s `CubeMotion::euler`: each `.` executes **one exact `fixed_dt` step** and re-pauses automatically.
  5. Press **`O`** (or click **`Run Once ⚡`** next to `verify_scene`). Even while paused, `verify_scene` executes once on the permanent `OncePost` anchor with zero Bevy schedule rebuilds.
  6. Press **`4`** (`Perf`) to check `10 Hz` FPS, frame ms, entity/archetype counts, `SurfaceMaterialCache` size, and `LogRingBuffer` output (`verify_scene passed cleanly`).
* **Under-the-Hood Mechanics:**
  * Muting flips `SystemControlEntry::enabled` (`Arc<AtomicBool>`) lock-free inside `KalpaDynamicSystem::run`.
  * `KalpaDynamicSystem::run` records elapsed `Instant` duration into `last_duration_us` / `peak_duration_us` atomics (sampled at `10 Hz` by VEd).
  * Note clearly: `Systems` lists **Kalpa dynamic systems** (`ScheduleControl`); compiled native Rust Bevy systems are intentionally outside `ScheduleControl`.
* **Edge Cases & Guardrails:**
  * `Startup` systems display a `Ran on Load` badge instead of misleading `0 µs` per-frame numbers.
  * Any `assert!(...)` failure inside `once` logs an `ERROR` via `Slot 12` and disarms safely without crashing Bevy.
* **Observable Outcome:** Surgical system isolation, deterministic tick-by-tick debugging, and lightweight runtime performance visibility.

---

### Scenario 8: Live Game State & Substate Machine Verification (`DynamicStates`)

* **Goal & Context:** Your `.kratu` game defines a root `state GamePhase { Menu, Playing, GameOver }` and a dependent `substate PlayMode(GamePhase::Playing) { Active, Paused, Cutscene }` with `DespawnOnExit(GamePhase::Playing)` entities. You want to jump straight between states live.
* **Preconditions:** A `.kratu` module declaring `state` / `substate` machines is loaded; `Systems` workspace is open.
* **Step-by-Step Interaction Flow:**
  1. In **`Systems`**, inspect the bottom-right **`States`** panel showing human-readable variant names captured from `MirModule` during JIT load:
     * `GamePhase` — active: **`Playing`** `[Menu | Playing | GameOver]`
     * `↳ PlayMode` *(requires `GamePhase == Playing`)* — active: **`Active`** `[Active | Paused | Cutscene]`
  2. Click **`Cutscene`** on `PlayMode`. During `StateTransition`, `OnExit(PlayMode::Active)` fires, followed by `OnEnter(PlayMode::Cutscene)`.
  3. Click **`Menu`** on `GamePhase`. `PlayMode` automatically cascades to **`Inactive`**, every entity carrying `KalpaDespawnOnExit(GamePhase::Playing)` despawns cleanly, and `when in_state(GamePhase::Menu)` systems activate.
  4. Click **`Playing`** again (or **`Reload Scripts`** `R`) to jump back into gameplay.
* **Under-the-Hood Mechanics:**
  * Clicking a variant button invokes `DynamicStates::set_next_state(handle, variant_idx, false)`.
  * `kalpa_state_transition_system` in `StateTransition` executes root transitions, fixed-point substate cascades, `KalpaDespawnOnExit` despawns, and `OnExit`/`OnEnter` hooks.
  * For native `.cdylib` states lacking `.kratu` source metadata, VEd gracefully renders `Variant(0)`, `Variant(1)`, etc., without touching the frozen `48 B` `StateDesc` ABI.
* **Edge Cases & Guardrails:**
  * Substate variant buttons render dimmed/disabled with a tooltip (*"Requires `GamePhase::Playing`"*) whenever their parent condition is inactive.
* **Observable Outcome:** Instant live verification of state machines, substates, `OnEnter`/`OnExit`, and `DespawnOnExit` cleanup.

---

### Scenario 9: Zero-Overhead Graduation to Shipping Builds

* **Goal & Context:** Tuning is complete and pasted into `.kratu` in Zed. Now you want to ship a release build with **zero** editor UI, **zero** JIT compiler, and **zero** runtime overhead.
* **Preconditions:** Tuned `.kratu` and `.wesl` files are committed on disk.
* **Step-by-Step Interaction Flow:**
  1. **Option A — Keep Live Modding, Strip Editor:** Gate `ved` in your game's `Cargo.toml` behind a dev feature (`#[cfg(feature = "ved")] app.add_plugins(VedPlugin::default());`). Release builds ship `kalpa_runtime` + `kalpa_sync` 100% UI-free.
  2. **Option B — Graduate to Pure Native Bevy Rust:** Run `kratu-transpile assets/scripts/cube.kratu -o src/cube_plugin.rs`. The transpiler emits `#![forbid(unsafe_code)]` idiomatic Bevy `0.20.1` Rust (`Query`, `par_iter_mut`, `Res<Time>`, `States`/`SubStates`, `DespawnOnExit`, plus `use kalpa_sync::...`).
  3. Compile with `DefaultPlugins` + `KalpaSyncPlugin` + `CubePlugin`: zero `ved`, zero `kalpa_runtime`, zero `kratu`, and zero `cranelift-jit`.
* **Under-the-Hood Mechanics:**
  * Strict acyclic crate boundaries (`ved -> kalpa_runtime -> kalpa_sync -> kalpa_abi`) guarantee zero UI or compiler dependencies leak downward.
* **Observable Outcome:** What you tuned live in VEd ships at 100% native Bevy performance with zero editor footprint.

---

## 4. Concrete Implementation Contracts & Frame Schedule Architecture

### 4.1 Crate Graph & Strict Isolation (`ADR-09`)

```text
examples/sandbox (Default UI = VedPlugin)
  └──► crates/ved            (#![forbid(unsafe_code)], bevy_feathers + bsn! + picking + gizmos;
                              ZERO bevy_egui, ZERO kratu/Cranelift dep, 100% read-only on disk!)
         └──► crates/kalpa_runtime   (100% UI-free! Cached KalpaTypeMeta, zero-alloc POD read/write,
                                      EMA/peak µs timing, State/Enum labels, KratuAssetStatus)
                ├──► crates/kalpa_sync      (100% UI-free! Hot/cold PBR & WESL COW sync)
                └──► crates/kalpa_abi       (#![no_std], 0 deps, FROZEN 13 slots 0..=12)
```

* **`kalpa_abi`:** Zero changes. Frozen at 13 `KalpaHostApi` slots (`0..=12`).
* **`kalpa_sync`:** Zero changes. Remains 100% UI-free.
* **`crates/ved`:** Enforces `#![forbid(unsafe_code)]`, zero non-test panics, zero `bevy_egui`, and **zero `kratu`/`cranelift-*` dependency**. Uses Bevy `0.20.1` `bevy_feathers` + `bsn!`, `bevy_ui`, `bevy_picking`, `bevy_gizmos`, and `custom_cursor`.

### 4.2 Frame Timeline Integration

```text
PreUpdate
  ├─ kalpa_runtime::refresh_input_snapshot
  ├─ ved::input::ved_arbitrate_input_focus   (masks InputSnapshot when VedInputFocus != ViewportGame)
  ├─ ved::viewport::ved_handle_editor_camera_input
  └─ KalpaDynamicSet

Update
  ├─ ved::telemetry::ved_refresh_10hz        (throttled 10 Hz metrics, O(archetypes) Outliner diff, Console tail)
  ├─ ved::inspector::ved_sync_inspector_ui   (60 Hz active drag only; Driven-field detection)
  └─ KalpaDynamicSet

PostUpdate
  ├─ kalpa_sync::{sync_surface_materials, sync_meshes, sync_lights, sync_cameras}
  ├─ ved::viewport::ved_apply_viewport_camera (.after(sync_cameras); updates Camera::is_active + Camera::viewport)
  └─ ved::gizmo::ved_draw_and_drag_gizmos

ModLifecycleFlush (after Last)
  ├─ kalpa_runtime::run_mod_lifecycle_flush
  └─ kalpa_runtime::process_kratu_asset_events (updates KratuAssetStatus + KalpaRegistryRevision + State/Enum labels)
```

### 4.3 Minimal Zero-Alloc Contracts in `crates/kalpa_runtime`

All additions stay inside `kalpa_runtime` with zero UI dependencies and expose a clean `#![forbid(unsafe_code)]` public API:

```rust
/// Extended field metadata preserving ABI `type_tag` (`0..=21`) for UI widget mapping.
#[derive(Clone, Debug)]
pub struct KalpaFieldMeta {
    pub name: String,
    pub type_hash: u64,
    pub type_tag: u32,
    pub offset: u32,
    pub size: u32,
}

/// Cached metadata snapshot for one registered Kalpa component, resource, or curated built-in.
#[derive(Clone, Debug)]
pub struct KalpaTypeMeta {
    pub handle: HandleId,
    pub name: String,
    pub is_resource: bool,
    pub is_tag: bool, // size == 0
    pub schema_hash: u64,
    pub size: usize,
    pub align: usize,
    pub fields: Vec<KalpaFieldMeta>,
    pub default_bytes: Vec<u8>,
    /// Human-readable variant names captured from `MirModule` under `kratu-jit` (empty for `.cdylib`).
    pub enum_variants: Vec<String>,
}

/// Monotonic counter incremented whenever `KalpaHostRegistry` registers or reloads types.
#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct KalpaRegistryRevision(pub u64);

/// Per-asset live compile/LKG status exposed on `KratuAssetRegistry`.
#[derive(Clone, Debug)]
pub struct KratuModuleDiagnostic {
    pub path: String,
    pub message: String,
    pub rendered: String,
    pub line: Option<u32>,
    pub col: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum KratuAssetStatus {
    Loaded { compile_ms: f64, mod_id: ModId },
    Failed { lkg_active: bool, diagnostics: Vec<KratuModuleDiagnostic> },
}

/// Read-only view of a registered dynamic state machine.
#[derive(Clone, Debug)]
pub struct DynamicStateInfo {
    pub handle: HandleId,
    pub name: String,
    pub parent: Option<(HandleId, u32)>,
    pub variant_count: u32,
    pub default_variant: u32,
    pub current_variant: Option<u32>,
    /// Variant names captured from `MirModule` under `kratu-jit` (empty for `.cdylib` -> `Variant(i)`).
    pub variant_names: Vec<String>,
}

/// Zero-allocation World extension trait powering VEd without exposing `ffi` internals.
pub trait KalpaInspectorExt {
    /// Returns cached type metadata slice (rebuilt only when `KalpaRegistryRevision` advances).
    fn kalpa_types(&self) -> &[KalpaTypeMeta];
    /// Appends `HandleId`s present on `entity` into `out` (reusing buffer capacity).
    fn entity_kalpa_handles_into(&self, entity: Entity, out: &mut Vec<HandleId>);
    /// Copies POD bytes into `buf` and returns Bevy's `changed_tick` (zero alloc once warmed).
    fn read_pod_component_into(&self, entity: Entity, handle: HandleId, buf: &mut Vec<u8>) -> Option<u32>;
    /// Writes POD bytes back and stamps Bevy `changed_ticks` + dense `Column::get_summary_tick()`.
    fn write_pod_component(&mut self, entity: Entity, handle: HandleId, bytes: &[u8]) -> Result<u32, KalpaResult>;
    /// Copies POD resource bytes into `buf` (zero alloc once warmed).
    fn read_pod_resource_into(&self, handle: HandleId, buf: &mut Vec<u8>) -> bool;
    /// Writes POD resource bytes back.
    fn write_pod_resource(&mut self, handle: HandleId, bytes: &[u8]) -> Result<(), KalpaResult>;
    fn list_dynamic_states(&self) -> Vec<DynamicStateInfo>;
}
```

Additional minor additions to existing `kalpa_runtime` structs:
* `RegisteredField` stores `type_tag: u32` from `FieldDesc::type_tag`.
* `SystemControlEntry` adds `pub last_duration_us: Arc<AtomicU64>` and `pub peak_duration_us: Arc<AtomicU64>` updated around `KalpaDynamicSystem::run`.
* `KratuAssetRegistry` exposes `pub fn statuses(&self) -> impl Iterator<Item = (&AssetId<KalpaModuleAsset>, &KratuAssetStatus)>` and path lookup.

### 4.4 `crates/ved` Internal Module Map (`#![forbid(unsafe_code)]`)

| Module | Responsibility |
|---|---|
| `src/lib.rs` | `VedPlugin` (`initial_workspace`, `external_editor`), `VedWorkspace`, `VedPlugin::build` schedule wiring |
| `src/theme.rs` | `ved_blender_theme()` (`UiTheme` + Blender Dark-Slate color/spacing tokens) |
| `src/input.rs` | `VedInputFocus` 4-state arbitration + `PreUpdate` `InputSnapshot` masking |
| `src/topbar.rs` | Workspace switcher (`Play`/`Scene`/`Systems`/`Perf`), `SimTransport`, `Reload Scripts`, `LKG Active`, FPS, `F12` whisper |
| `src/viewport.rs` | `VedViewportSlot` physical rect calculation, `Editor Free-Cam` (`MMB`/`RMB+WASD`/`F`) vs. `Game Cam` (`C`), `ved_apply_viewport_camera` |
| `src/gizmo.rs` | Constant-screen-size clickable RGB Translate/Rotate/Scale `Gizmos` (`W`/`E`/`R`, `Ctrl` snap, Global/Local) + `bevy_picking` selection |
| `src/outliner.rs` | `O(archetypes)` `world.archetypes()` scan, consecutive batch folding (`Pillar ×12`), virtualized ~40-row `bevy_ui` pool, query filters (`tag:`, `comp:`, `dirty:`) |
| `src/inspector.rs` | Retained built-in & flat `FieldDesc` widgets (`bevy_feathers`), lazy inline asset pickers, `InspectorEulerCache`, `Driven` pulse detection, orange-dot single-field revert, `Copy as .kratu` (OS clipboard pipe + fallback) |
| `src/systems_view.rs` | Loaded `.kratu` Modules card (status, Reload, Open in Editor), Kalpa dynamic `ScheduleControl` swimlanes (Mute, EMA/peak µs, `Run Once`), `Resources` POD editor, `DynamicStates` switcher |
| `src/perf_view.rs` | `10 Hz` FPS/frame-ms/entity/archetype/`SurfaceMaterialCache` telemetry + filterable `LogRingBuffer` + `Diagnostic::render` LKG cards + Open at Line |

---

## 5. Explicit Non-Goals (Anti-Creep Guardrails)

To keep VEd sleek, fast to build, and faithful to Kalpa's architecture, the following are **explicitly out of scope**:

* **No built-in code, shader, texture, or 3D mesh editors** (use Zed + `kratu-lsp`, Blender, Krita, Aseprite, etc.).
* **No disk writes to `.kratu` files** (100% read-only on disk via `Copy as .kratu`; zero `kratu` / Cranelift dependency in `crates/ved`).
* **No world snapshot/restore engine** (rely on `Space` Pause, `.` Step, single-field orange-dot revert, and `R` / `reload_kratu_assets`).
* **No 2D node graph canvas** and **no collapsible bottom asset browser panel** (lazy inline pickers + `Systems > Loaded Modules` keep `Scene` full-height).
* **No parallel modal `G`/`R`/`S` transform engine** (clickable RGB 3D Gizmos `W`/`E`/`R` only) and **no Undo/Redo stack**.
* **No entity spawning, despawning, reparenting, or component add/remove surgery** in VEd (`Scene` inspects and tweaks existing entities spawned by scripts/Rust).
* **No `bevy_reflect` traversal** (Kalpa POD + curated built-ins only) and **no recursive `MirType` reflection mirror** (flat `FieldDesc` editable; nested `Struct`/`Array`/non-Entity `Option` read-only summaries).
* **No live schedule drag-reorder, manual Event/Message firing, or custom-panel `VedAppExt` plugin hook** in v1.
* **No proprietary `.ved` scene formats, no `arboard` dependency, and zero `bevy_egui` anywhere**.

---

## 6. Quantitative Performance/Size Budgets & Verification Gates

| Metric | Target / Hard Budget | How Verified |
|---|---|---|
| **Idle VEd UI CPU Overhead** | **`< 0.5 ms` / frame** (`10 Hz` telemetry refresh; 0 per-frame widget respawns; 0 alloc `KalpaInspectorExt`) | `[profile.profiling]` / `Perf` frame timing in `sandbox` |
| **Archetype-First Outliner at 10k–100k Entities** | **`< 0.2 ms` / frame** (`O(archetypes)` + `<= 48` live row nodes) | Stress fixture test / bench |
| **Dependency Isolation** | **`0` UI crates** in `kalpa_runtime`/`kalpa_sync`; **`0` `kratu`/`cranelift-*`** in `crates/ved`; **`0` `bevy_egui`** in workspace | `cargo tree -p kalpa_runtime` & `cargo tree -p ved` |
| **Safety & ABI Discipline** | **`0` `unsafe` LOC** in `crates/ved` (`#![forbid(unsafe_code)]`), **`13` frozen slots** in `kalpa_abi` | Workspace clippy + `#![forbid(unsafe_code)]` |
| **Zero Non-Test Panics** | **`0`** `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unreachable!()` outside tests | Source audit + clippy gate |
| **Workspace Hygiene** | `cargo clippy --workspace --lib --tests -- -D warnings` clean; single shared `target/` | Phase gate verification command |

---

## 7. Phased Implementation Roadmap (3 Lean Vertical Slices)

| Phase | Scope & Target Modules | Key Deliverables & Verification Gate |
|---|---|---|
| **Ved-1: `kalpa_runtime` Hooks & Blender Tiled Shell** | `kalpa_runtime` zero-alloc introspection + `crates/ved/src/{lib,theme,input,topbar,viewport,outliner,inspector}.rs` + `examples/sandbox` default UI | Persist `FieldDesc::type_tag`, expose cached `kalpa_types()`, buffer-reuse `read_pod_*_into`, `KalpaRegistryRevision`, `ScheduleControl` µs timing, and `DynamicStates`/`KratuAssetRegistry` status (+ `MirModule` variant labels under `kratu-jit`); build `VedPlugin`, `ved_blender_theme()`, true `Camera::viewport` tiling, 4-state `VedInputFocus` `InputSnapshot` masking, `F12` collapse + whisper, `SimTransport` + `Reload Scripts`, `O(archetypes)` virtualized Outliner with batch folding, and Inspector (built-ins + flat `FieldDesc` widgets + orange-dot revert + `Copy as .kratu`) wired as default UI in `examples/sandbox`.<br>**Gate:** Headless ECS tests in `kalpa_runtime` for zero-alloc POD read/write & `changed_ticks`/`summary_tick` + `cargo tree -p ved` (0 `kratu`/`bevy_egui`) + `cargo clippy --workspace --lib --tests -- -D warnings` + live `cargo run -p sandbox --features dev-dylib,kratu-jit`. |
| **Ved-2: 3D Viewport Ergonomics & Clickable RGB Gizmos** | `crates/ved/src/{viewport,gizmo}.rs` | `Editor Free-Cam` (`MMB`/`RMB+WASD`/`F`) ↔ `Game Cam` (`C`) ordered `.after(sync_cameras)`, `bevy_picking` selection, constant-screen-size clickable RGB Translate/Rotate/Scale Gizmos (`W`/`E`/`R`, `Ctrl` snap, Global/Local, `ChildOf` inverse transform), and `InspectorEulerCache`.<br>**Gate:** Unit tests for `ChildOf` gizmo local-transform projection & Euler drag continuity + live `sandbox` manipulation of `"hero_cube"` & `"orbit_light"`. |
| **Ved-3: Lazy Pickers, `Systems` & `Perf` Workspaces** | `crates/ved/src/{systems_view,perf_view}.rs` + lazy pickers in `inspector.rs` | On-demand `assets/` inline dropdown pickers on `SurfaceAssets` / `MeshSource` + 1-click Open in External Editor; `Systems` workspace (Loaded `.kratu` Modules card, Kalpa `ScheduleControl` swimlanes with Mute + EMA/peak µs + `Run Once`, `Resources` POD editor, `DynamicStates` switcher); `Perf` workspace (`10 Hz` FPS/ms/entity/archetype/`SurfaceMaterialCache` stats, filterable `LogRingBuffer` console, `LKG Active` `Diagnostic::render` cards with Open at Line).<br>**Gate:** Full `cargo test --workspace` + `cargo clippy --workspace --lib --tests -- -D warnings` + `cargo tree -p kalpa_runtime` UI-free check + live `sandbox` walkthrough of Scenarios 1–8. |
