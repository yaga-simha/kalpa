# VEd (Visual Editor) Specification — Kalpa & Kratu

> **Crate Target:** `crates/ved` (`VedPlugin`, `#![forbid(unsafe_code)]`, ~800–1,200 LOC across 6 focused modules; default live overlay in `examples/sandbox`, optional plugin for downstream games)
> **Target Stack:** Bevy `0.20.1` (`bevy_feathers` + `bsn!` + `bevy_ui` + `bevy_picking` + `bevy_gizmos` + `custom_cursor`; zero `bevy_egui`, zero `kratu` / Cranelift, zero `arboard`) · `kalpa_abi` (`0x0001_0000`, frozen 13 slots) · `kalpa_sync` · `kalpa_runtime` (100% UI-free).
> **Mandate:** **Out of the Way, Minimum Job, Defer to Pro Tools** — Boot directly into unobstructed gameplay (`F12` toggles one translucent Blender-slate overlay); never hide the 3D game, never resize the game viewport, and defer code, art, logs, and deep profiling to Zed, Blender/Krita, your terminal, and `xctrace`/`samply`.

---

## 1. Core Mandate & Architecture Decisions

**VEd (Visual Editor)** is a slim, out-of-the-way runtime debugger and state tweaker (`VedPlugin`) for Kalpa/Bevy games. It exists strictly to do the **one job** external tools cannot: **live Bevy `World` inspection and runtime state tweaking while watching the game run.**

### 1.1 Defer to Dedicated Professional Tools

| Responsibility | Dedicated Tool | VEd's Minimal Role |
|---|---|---|
| **Scripting & Architecture** | Zed + `kratu-lsp` (`$EDITOR`) | Read-only on disk; 1-click **`Copy as .kratu`**, manual **Reload**, and automatic **`LKG Active`** compile-error banner with **Open in Editor**. |
| **3D Models, Shaders & Textures** | Blender, Krita, Aseprite, Zed (`.wesl`) | Lazy inline path dropdowns on `SurfaceAssets` / `MeshSource` + 1-click **Open in External Editor**. |
| **Logs & Tracing** | Your real terminal (`tracing` / `RUST_LOG`) | None (no duplicate in-app console); only surface compile failures inline via `LKG Active`. |
| **CPU / Alloc / Frame Profiling** | `[profile.profiling]`, `xctrace`, `samply`, `hotpath` | Tiny `FPS · ms` readout + per-system `µs` timings next to Mute checkboxes. |
| **Live ECS Inspection & Tuning** | **VEd (`VedPlugin`)** | Click-to-select, live POD component/resource editing, dynamic system Mute/`Once`, `DynamicStates` switching, opt-in `Detach Cam`. |

### 1.2 Architecture Decision Log (`VED-ADR-01` .. `VED-ADR-07`)

| ID | Decision | Why & Failure Mode Prevented |
|---|---|---|
| **`VED-ADR-01`** | **Zero-chrome boot + single translucent right drawer (`N`-panel) over full-bleed game** | Full-screen `Systems`/`Perf` dashboards hide the very 3D game you are debugging, and shrinking `Camera::viewport` breaks real games' 2D `bevy_ui` HUDs and aspect ratios. Floating one compact drawer (`~300px`) over the full-bleed viewport keeps both the game and its HUD 100% intact. |
| **`VED-ADR-02`** | **Game Camera default + opt-in `Detach Cam` (`C`)** | Hijacking `MainCamera` on open breaks screen-space UI raycasts and player framing. Keeping the active game camera until you explicitly press `C` makes inspection seamless. |
| **`VED-ADR-03`** | **3-state `VedInputFocus` arbitration in `PreUpdate`** | Masks `InputSnapshot` only while hovering/dragging VEd UI, typing in a text field, or flying `Detach Cam`—zero key/mouse bleed into Kratu gameplay systems. |
| **`VED-ADR-04`** | **Retained `bevy_feathers` widgets + `10 Hz` telemetry vs. `60 Hz` active drag** | Zero per-frame UI widget respawning or layout churn; active slider/numeric drags pause inbound ECS readback for that widget. |
| **`VED-ADR-05`** | **Non-interactive RGB triad + orange bounds (no custom 3D gizmo picking)** | `bevy_gizmos` has no built-in handle picking. Skipping ~1,000 LOC of custom 3D handle ray-casting keeps VEd tiny while Inspector `Transform` scrubbers handle exact edits cleanly. |
| **`VED-ADR-06`** | **100% read-only on disk (`Copy as .kratu` only; zero `kratu` dep in `ved`)** | Eliminates disk-write races with Zed, avoids brittle CST heuristics, and keeps non-JIT builds free of `crates/kratu` and Cranelift. `kalpa_runtime` captures `State`/`Enum` variant names from `MirModule` under `kratu-jit` (falling back to `Variant(i)` for `.cdylib`). |
| **`VED-ADR-07`** | **Zero-alloc `KalpaInspectorExt` + `O(archetypes)` folding + flat `FieldDesc` editing** | Borrowed `&[KalpaTypeMeta]` + buffer-reuse `read_pod_*_into` keep per-frame heap allocs at zero; `world.archetypes()` folding handles 100k entities in microseconds; flat `FieldDesc` avoids recursive reflection bloat. |

---

## 2. UI/UX Architecture — Zero-Chrome Default + Single Live Overlay

### 2.1 Visual Language — Blender Dark-Slate (`ved_blender_theme()`)

Built exclusively on Bevy `0.20.1` `bevy_feathers` (`@FeathersButton`, `@FeathersCheckbox`, `@FeathersSlider`, `@FeathersToggleSwitch`, `bsn!`, `UiTheme`, `tokens`) and `bevy_ui`—with **zero `bevy_egui`**:

* **Surfaces:** Translucent matte dark-slate (`#1D1D1D` / `#282828` at subtle alpha over the live game), `1px` `#181818` hairline borders, `6px` rounded corners, compact `tabular-nums` monospace numeric inputs.
* **Color Discipline:** Primary text `#E5E5E5`, muted labels `#9E9E9E`, Blender cobalt blue (`#4772B3`) for active tabs/toggles, warm orange (`#E87D0D`) for selected entity bounds and `Paused` state, red (`#D94A4A`) for `LKG Active` compile errors, green (`#4CAF78`) for active `DynamicStates` variants, and RGB (`#E05252` / `#66B856` / `#4C88E0`) for X/Y/Z axes.

### 2.2 Two-State Overlay Layout

```text
State 1 — Default on Boot (Collapsed: 100% Unobstructed Gameplay)
┌────────────────────────────────────────────────────────────────────────────┐
│                                                              [120 FPS · F12]
│                                                                            │
│                        100% Full-Bleed Live Game                           │
│                  (native aspect ratio, game HUD 100% intact)               │
│                                                                            │
│  [Automatic only on compile fail: Red LKG Active · cube.kratu:122 · Open]  │
└────────────────────────────────────────────────────────────────────────────┘

State 2 — Open Overlay (F12 or `): Top Transport Pill + Single ~300px Right Drawer
┌────────────────────────────────────────────────────────────────────────────┐
│            [ ⏯ Space │ ⏭ . │ ⚡ O │ ↻ R │ 📷 Detach C │ 120 FPS ]          │
│                                                          ┌────────────────┐│
│                                                          │[Ent][Sys][Wrld]││
│            Live 3D Game (ALWAYS 100% visible!)           ├────────────────┤│
│                                                          │ 🔍 Filter...   ││
│             Click 3D mesh via bevy_picking               │ ▸ hero_cube    ││
│             (orange bounds + visual RGB triad)           │   └ orbit_light││
│                                                          │ ▸ Pillar (×12) ││
│                                                          ├────────────────┤│
│                                                          │ Transform      ││
│                                                          │ SurfaceParams  ││
│                                                          │ SurfaceAssets ↗││
│                                                          │ CubeMotion ·Live││
│                                                          │ [Copy .kratu]  ││
│                                                          └────────────────┘│
└────────────────────────────────────────────────────────────────────────────┘
```

#### Boot & Collapse Behavior
* **Collapsed by Default:** Launching the app drops straight into gameplay with only a subtle corner pill (`120 FPS · F12`).
* **Automatic `LKG Active` Banner (Even When Collapsed):** Appears *only* when a `.kratu` hot-reload fails, showing `file:line:col`, the compiler error headline, and a 1-click **Open in Editor** button; vanishes automatically as soon as the fix compiles.
* **`F12` / `` ` `` Toggle:** Opens/closes the slim top transport pill + right drawer instantaneously.

#### Top Floating Transport Pill
* `Play / Pause` (`Space`) · `Step +1` (`.`) · `Run Once` (`O`) · `Reload` (`R`, triggers `reload_kratu_assets`) · `Detach Cam` (`C`) · `FPS / ms`.

#### Single Translucent Right Drawer (`~300px`) — 3 Compact Tabs
1. **`Entity` Tab:**
   * **Compact Collapsible Entity Picker:** One plain-text filter matching `EntityName` or any attached Kalpa component/tag name. Uses `world.archetypes()` (`O(archetypes)`) to fold consecutive unnamed identical-archetype root entities (`▸ Pillar (×12)`), capping visible rows at `100` (`"+ N more — filter to narrow"`).
   * **3D Selection (`bevy_picking`):** Clicking any mesh selects the entity, draws a **non-interactive orange wireframe bounding box + RGB local orientation triad** via `Gizmos`, and expands it in the picker.
   * **Curated Built-Ins & Flat `FieldDesc` POD Inspector:** Displays every Kalpa/built-in component on the selected entity with a component-level **`Live`** pulse dot whenever `changed_tick` advances while unpaused, plus 1-click **`Copy as .kratu`** (via zero-dep OS clipboard pipe `pbcopy`/`wl-copy`/`xclip`/`clip`, or a selectable `text_input` fallback).
2. **`Systems` Tab:**
   * **Loaded `.kratu` Modules Card:** Lists active/failed `.kratu` modules with path, JIT ms, `Loaded` / `LKG Active` badge, manual **Reload**, and **Open in Editor**.
   * **Kalpa Dynamic Systems (`ScheduleControl`):** Grouped by schedule (`Startup`, `PreUpdate`, `FixedUpdate`, `Update`, `PostUpdate`, `Last`; native Rust Bevy systems omitted). Each row has a lock-free **Mute** checkbox, **EMA smoothed + peak `µs`** timing (`Ran on Load` for `Startup`), and **`Run Once ⚡`** for `once` systems—**all while watching the live 3D game react directly to the left!**
3. **`World` Tab:**
   * **Global POD `Resources`:** Live `FieldDesc` editors for `SandboxConfig` and other registered POD `resource` singletons (+ **`Copy as .kratu`** and read-only `FrameTime` / `InputSnapshot` telemetry).
   * **`DynamicStates` & Substates Switcher:** 1-click variant buttons using human-readable names captured from `MirModule` under `kratu-jit` (falling back to `Variant(i)` for `.cdylib`), with inactive substate buttons dimmed (`Requires Parent::Variant`).
   * **Tiny `10 Hz` Stats Footer:** `Entities · Archetypes · MatCache` (one single status line).

### 2.3 Opt-In `Detach Cam` (`C`) & `kalpa_sync` Ordering

* By default, VEd renders through the game's own active **`CameraParams` / `Camera3d`** so game HUDs, screen-space effects, and player framing stay true.
* Pressing **`C`** (or clicking `Detach Cam`) activates `VedEditorCamera` initialized to the game camera's pose: `MMB` orbit, `Shift+MMB` pan, `Scroll` zoom, `F` focus selected entity, and `RMB + W/A/S/D/Q/E` (+ `Shift` sprint) fly-through.
* `ved_apply_viewport_camera` runs in `PostUpdate.after(kalpa_sync::sync_cameras)` so editing `CameraParams` while detached never steals `Camera::is_active` back from `VedEditorCamera`.

### 2.4 3-State Input Arbitration (`VedInputFocus`)

Evaluated in `PreUpdate` **after** `kalpa_runtime::refresh_input_snapshot` and **before** `KalpaDynamicSet`:

| State | When Active | `InputSnapshot` Behavior |
|---|---|---|
| **`Game`** | Default (collapsed, or open without hovering/typing/detaching) | Passes through untouched to gameplay systems |
| **`VedHoverOrDrag`** | Pointer hovers VEd UI, dragging a slider/number input, or `Detach Cam` active | Masks game `mouse_buttons` / `scroll_delta` (+ `keys_*` during `Detach Cam`) |
| **`VedTextInput`** | Focused inside a VEd `text_input` (filter box, `EntityName`, `InlineStr`) | Masks all `keys_down`, `keys_just_pressed`, `mouse_buttons`, `scroll_delta` |

### 2.5 Inspector Widget Mapping & Micro-Interactions

* **Built-In `bevy_feathers` Controls:** Numeric fields use `number_input` / `slider` (`Shift` = `0.1×` fine precision, `Ctrl`/`Cmd` = discrete snap), colors use `color_input`, enums/pickers use `select`, booleans use `checkbox`. During `VedHoverOrDrag`, inbound readback pauses on the actively dragged widget so `10 Hz` refreshes never fight `60 Hz` drags.
* **Continuous Euler Drag Cache (`InspectorEulerCache`):** Caches `(Entity, [f32; 3] euler_deg)` so `Transform::rotation` scrubbing stays smooth past `±90°` pitch without quaternion flip jumps.

| Type / `type_tag` | VEd Widget |
|---|---|
| **`Transform` (`48 B`)** | X/Y/Z `number_input`s (`translation`, continuous Euler `rotation`, `scale`) |
| **`GlobalTransform` (`64 B`)** | Read-only collapsed summary |
| **`EntityName` (`68 B`)** | Bounded `text_input` (`InlineStr<64>`) |
| **`SurfaceParams` (`48 B`)** | `base_color` & `emissive` `color_input`s, `metallic`, `roughness`, `unlit`, `alpha_mode` (`Opaque`/`Mask(0.5)`/`Blend`/`Add`), `cull_mode` (`Back`/`Front`/`None`), `shader_defs` |
| **`SurfaceAssets` (`792 B`)** | `vert_shader`, `frag_shader`, `tex_paths[0..4]` (`InlineStr<128>`) — **lazy on-demand `assets/` dropdown** + **Open** button |
| **`ShaderUniforms` (`128 B`)** | 8 `vec4<f32>` rows (non-zero rows expanded, zero rows collapsed) |
| **`MeshSource` (`152 B`)** | `kind` (`0=Cuboid`, `1=Sphere`, `2=Plane3d`, `3=Cylinder`, `4=External Asset`), contextual `dims`, lazy `path` (`InlineStr<128>`) picker |
| **`LightParams` (`28 B`)** | `kind` (`Point`/`Directional`/`Spot`), `color`, `intensity` (`lm`/`lux`), `range`, `shadows_enabled` |
| **`CameraParams` (`32 B`)** | `clear_color`, `fov_deg`, `near`, `far`, `active` |
| **`FrameTime` / `InputSnapshot`** | Read-only summary in `World` tab |
| **Generic `FieldDesc` (`0..=17`, `20`, `Option<Entity>`)** | `Bool` (`checkbox`), ints/floats (`number_input`), `Vec2..4` (X/Y/Z/W), `Quat` (Euler), `Mat4` (4×4 grid), `Entity` (clickable jump chip), `InlineStr` (`text_input`), `Enum` (`select`), `Option<Entity>` (`EntityBits(0)` toggle + chip) |
| **Nested `Struct (19)` / `Array (18)` / other `Option (21)`** | Clean **read-only byte/type summary** (zero recursive reflection mirror) |

### 2.6 Minimal 6-Hotkey Table (Low Collision Risk)

| Shortcut | Active When | Action |
|---|---|---|
| **`F12`** or **`` ` ``** | Always | Toggle VEd overlay open / collapsed |
| **`Space`** | VEd open & not typing | `SimTransport` Play / Pause |
| **`.`** | VEd open & not typing | `SimTransport` Step `+1` fixed tick |
| **`O`** | VEd open & not typing | Trigger `Once` verification systems |
| **`R`** | VEd open & not typing | Reload `.kratu` scripts (`reload_kratu_assets`) |
| **`C`** | VEd open & not typing | Toggle `Game Cam` ↔ `Detach Cam` (`MMB`/`RMB+WASD`/`F`) |

---

## 3. Detailed End-to-End Usage Scenarios

---

### Scenario 1: Zero-Chrome Boot → `F12` → 3D Click `"hero_cube"` → Live `SurfaceParams` & `CubeMotion` Tuning

* **Goal & Context:** You boot `examples/sandbox` (`--features kratu-jit`), watch the live cube run full-bleed, pause to tune `"hero_cube"`'s metallic/roughness and `CubeMotion`, then collapse VEd back to zero chrome.
* **Step-by-Step Flow:**
  1. App launches straight into 100% unobstructed gameplay (`120 FPS · F12` in the corner).
  2. Press **`F12`** -> the slim top pill and translucent right drawer (`Entity` tab) slide in over the right edge without resizing the viewport or shifting the game's HUD.
  3. Press **`Space`** to pause `FixedUpdate`; left-click the cube in 3D -> `bevy_picking` selects `"hero_cube"` and `Gizmos` draws a warm orange bounding box + RGB local orientation triad.
  4. Drag `SurfaceParams::roughness` (`0.25` -> `0.58`) and `metallic` (`0.35` -> `0.05`) using `Shift` for `0.1×` fine control. `kalpa_sync` forks COW once via `OwnedMaterialHandle` and updates `Assets<AbstractMaterial>` in-place in `PostUpdate`.
  5. Toggle `CubeMotion::active` or press **`Space`** to resume; notice `SurfaceParams` shows a subtle `Live` pulse dot because `orbit_cubes` updates `base_color` every tick.
  6. Press **`F12`** to collapse back to 100% full-bleed gameplay.
* **Outcome:** Live PBR + Kratu POD tuning with zero viewport resize, zero HUD breakage, and zero recompiles.

---

### Scenario 2: Live System Muting, `SandboxConfig` Tuning & `DynamicStates` Switching Without Hiding the Game

* **Goal & Context:** You want to isolate whether a visual glitch comes from `orbit_cubes` or `hologram.wesl`, tune `SandboxConfig::orbit_speed`, step frame-by-frame, and test `DynamicStates`—**all while watching the 3D scene react live**.
* **Step-by-Step Flow:**
  1. Open VEd (`F12`) and click **`Systems`** in the `~300px` right drawer. The entire left ~75% of the screen remains the live 3D game!
  2. In `FixedUpdate`, uncheck **`orbit_cubes`** (Mute) -> `"hero_cube"` freezes in place immediately while `update_shader_uniforms` keeps animating `hologram.wesl` scanlines right next to the drawer.
  3. Re-enable `orbit_cubes`, press **`Space`** to pause, then press **`.`** three times to step exact `fixed_dt` ticks, and press **`O`** to fire `verify_scene` (`OncePost`)—reading its `INFO` summary in your terminal.
  4. Switch to **`World`**, drag `SandboxConfig::orbit_speed` from `1.4` to `2.1` and watch the orbit speed change live, and click `DynamicStates` variants (e.g., `Playing` → `Menu`) to observe `OnExit`/`OnEnter` and `KalpaDespawnOnExit` live in the viewport.
* **Outcome:** Zero blind tab-flipping; every system, resource, and state change is observed in real time against the live game.

---

### Scenario 3: Opt-In `Detach Cam` (`C`) Inspection Without Breaking `MainCamera` or HUDs

* **Goal & Context:** You want to inspect the 12 `Pillar`s from behind and tweak child `"orbit_light"`'s local `Transform::translation` without moving the player's `MainCamera`.
* **Step-by-Step Flow:**
  1. Open VEd (`F12`) and press **`C`** (`Detach Cam`). `VedEditorCamera` activates at `MainCamera`'s pose.
  2. Hold **`MMB`** to orbit, **`Shift+MMB`** to pan, or **`RMB + WASD`** to fly behind the pillars. Expand `"hero_cube"` in the compact Entity Picker (notice the 12 pillars sit folded as `▸ Pillar (×12)`) and click `"orbit_light"`; press **`F`** to frame it.
  3. Scrub `"orbit_light"`'s `Transform::translation` in the Inspector while watching shadows move live.
  4. Tweak `MainCamera`'s `CameraParams::fov_deg` (`45.0` -> `55.0`): `ved_apply_viewport_camera.after(sync_cameras)` keeps `Detach Cam` active until you press **`C`** again to snap back to `MainCamera`.
* **Outcome:** Non-destructive 3D inspection when needed, while keeping the real game camera as the default.

---

### Scenario 4: Zero-Conflict `Copy as .kratu` → Zed Edit → `<15 ms` Hot-Reload & Reverse Migration

* **Goal & Context:** Persist your tuned `SandboxConfig` (`orbit_speed = 2.1`) and `SurfaceParams` (`metallic = 0.05, roughness = 0.58`) into `cube.kratu` in Zed without VEd ever touching files on disk.
* **Step-by-Step Flow:**
  1. Click **`Copy as .kratu`** on `SandboxConfig` in `World` (or `SurfaceParams` in `Entity`). VEd formats clean `.kratu` syntax and pipes it to the OS clipboard (`pbcopy`/`wl-copy`/`xclip`/`clip`).
  2. Paste into `cube.kratu` in Zed and save. `ModLifecycleFlush` hot-reloads in `<15 ms`.
  3. **Reverse Flow:** Add `bob_freq: f32 = 2.6,` to `resource SandboxConfig` in Zed and save. `KalpaHostRegistry` migrates `orbit_speed = 2.1`, bumps `KalpaRegistryRevision`, and VEd's `World` tab adds the `bob_freq` widget immediately.
* **Outcome:** Zero Zed save conflicts, zero `kratu`/Cranelift dependency in `crates/ved`, and instant bidirectional iteration.

---

### Scenario 5: Lazy Inline `SurfaceAssets` & `MeshSource` Swapping + External Editor Handoff

* **Goal & Context:** Swap a newly authored `.wesl` shader or Blender mesh onto `"hero_cube"` and jump straight into Zed to tweak the shader.
* **Step-by-Step Flow:**
  1. Select `"hero_cube"`, expand `SurfaceAssets` (`792 B`), and click **`frag_shader`** (`InlineStr<128>`). Only on click does VEd scan `assets/` for `.wesl`/`.wgsl` files (zero background polling).
  2. Pick `shaders/wireframe_glow.wesl` (or bind textures to `tex_paths[0..4]`, or switch `MeshSource::kind` across `Cuboid`/`Sphere`/`Plane3d`/`Cylinder`/`External Asset` `path: InlineStr<128>`). Values >128 UTF-8 bytes are cleanly rejected with a warning toast.
  3. Click the **Open** icon next to `frag_shader` (or next to `scripts/cube.kratu` in `Systems > Loaded Modules`) -> launches Zed (`$EDITOR` / OS default) on that exact file. Save in Zed to see Bevy's `file_watcher` hot-reload it live.
* **Outcome:** Fast look-dev iteration with zero background directory watchers or bottom browser panels.

---

### Scenario 6: Automatic `LKG Active` Banner & Zero-Overhead Release Graduation

* **Goal & Context:** Catch a broken `.kratu` edit in Zed immediately (even with VEd collapsed!), fix it, and later ship with zero editor overhead.
* **Step-by-Step Flow:**
  1. Save a broken line in `cube.kratu` in Zed. `ModLifecycleFlush` compile-before-swap keeps the Last-Known-Good module running uninterrupted.
  2. Even with VEd collapsed, a compact red **`LKG Active`** banner pops up at the bottom: `cube.kratu:122:18 — mismatched types [Open in Zed]`. Full multiline compiler output also prints in your terminal via `tracing`.
  3. Click **`Open in Zed`**, fix line 122, and save -> `<15 ms` hot-reload swaps in the fix and the banner vanishes automatically.
  4. **Shipping:** Feature-gate `VedPlugin` (`#[cfg(feature = "ved")]`) or graduate `.kratu` via `kratu-transpile` -> `0` editor code, `0` JIT, and `0` runtime overhead in shipping builds.
* **Outcome:** Unbreakable playtesting with instant external-editor recovery and zero shipping bloat.

---

## 4. Concrete Implementation Contracts & Frame Schedule

### 4.1 Crate Graph & Strict Isolation (`ADR-09`)

```text
examples/sandbox (Default Overlay = VedPlugin)
  └──► crates/ved            (#![forbid(unsafe_code)], ~800-1,200 LOC, 6 modules;
                              bevy_feathers + bsn! + picking + gizmos;
                              ZERO bevy_egui, ZERO kratu/Cranelift, ZERO arboard, read-only on disk!)
         └──► crates/kalpa_runtime   (100% UI-free! Cached KalpaTypeMeta, zero-alloc POD read/write,
                                      EMA/peak µs timing, State/Enum labels, KratuAssetStatus)
                ├──► crates/kalpa_sync      (100% UI-free, unchanged)
                └──► crates/kalpa_abi       (#![no_std], 0 deps, FROZEN 13 slots 0..=12, unchanged)
```

### 4.2 Frame Timeline Integration

```text
PreUpdate
  ├─ kalpa_runtime::refresh_input_snapshot
  ├─ ved::overlay::ved_arbitrate_input_focus   (masks InputSnapshot on VedHoverOrDrag / VedTextInput)
  ├─ ved::camera::ved_handle_detach_cam_input
  └─ KalpaDynamicSet

Update
  ├─ ved::overlay::ved_refresh_10hz              (10 Hz stats, O(archetypes) picker diff, LKG status)
  ├─ ved::entity_tab::ved_sync_inspector_60hz    (active dragged widget + Live dot check)
  └─ KalpaDynamicSet

PostUpdate
  ├─ kalpa_sync::{sync_surface_materials, sync_meshes, sync_lights, sync_cameras}
  ├─ ved::camera::ved_apply_viewport_camera      (.after(sync_cameras); Detach Cam is_active only)
  └─ ved::entity_tab::ved_draw_selection_triad   (non-interactive orange bounds + RGB local triad)

ModLifecycleFlush (after Last)
  ├─ kalpa_runtime::run_mod_lifecycle_flush
  └─ kalpa_runtime::process_kratu_asset_events   (updates KratuAssetStatus + KalpaRegistryRevision + MirModule labels)
```

### 4.3 Zero-Alloc Contracts in `crates/kalpa_runtime`

Exposed strictly through `#![forbid(unsafe_code)]` public items with zero UI crate dependencies:

```rust
#[derive(Clone, Debug)]
pub struct KalpaFieldMeta {
    pub name: String,
    pub type_hash: u64,
    pub type_tag: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Clone, Debug)]
pub struct KalpaTypeMeta {
    pub handle: HandleId,
    pub name: String,
    pub is_resource: bool,
    pub is_tag: bool,
    pub schema_hash: u64,
    pub size: usize,
    pub align: usize,
    pub fields: Vec<KalpaFieldMeta>,
    pub default_bytes: Vec<u8>,
    /// Captured from `MirModule` under `kratu-jit` (empty for `.cdylib`).
    pub enum_variants: Vec<String>,
}

#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct KalpaRegistryRevision(pub u64);

#[derive(Clone, Debug)]
pub struct KratuModuleDiagnostic {
    pub path: String,
    pub message: String,
    pub line: Option<u32>,
    pub col: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum KratuAssetStatus {
    Loaded { compile_ms: f64, mod_id: ModId },
    Failed { lkg_active: bool, diagnostics: Vec<KratuModuleDiagnostic> },
}

#[derive(Clone, Debug)]
pub struct DynamicStateInfo {
    pub handle: HandleId,
    pub name: String,
    pub parent: Option<(HandleId, u32)>,
    pub variant_count: u32,
    pub default_variant: u32,
    pub current_variant: Option<u32>,
    /// Captured from `MirModule` under `kratu-jit` (empty for `.cdylib` -> `Variant(i)`).
    pub variant_names: Vec<String>,
}

pub trait KalpaInspectorExt {
    fn kalpa_types(&self) -> &[KalpaTypeMeta];
    fn entity_kalpa_handles_into(&self, entity: Entity, out: &mut Vec<HandleId>);
    fn read_pod_component_into(&self, entity: Entity, handle: HandleId, buf: &mut Vec<u8>) -> Option<u32>;
    fn write_pod_component(&mut self, entity: Entity, handle: HandleId, bytes: &[u8]) -> Result<u32, KalpaResult>;
    fn read_pod_resource_into(&self, handle: HandleId, buf: &mut Vec<u8>) -> bool;
    fn write_pod_resource(&mut self, handle: HandleId, bytes: &[u8]) -> Result<(), KalpaResult>;
    fn list_dynamic_states(&self) -> Vec<DynamicStateInfo>;
}
```

Plus minor additions to existing `kalpa_runtime` types:
* `RegisteredField` persists `type_tag: u32` from `FieldDesc::type_tag`.
* `SystemControlEntry` adds `pub last_duration_us: Arc<AtomicU64>` and `pub peak_duration_us: Arc<AtomicU64>`.
* `KratuAssetRegistry` exposes `pub fn statuses(&self) -> impl Iterator<Item = (&AssetId<KalpaModuleAsset>, &KratuAssetStatus)>` and asset path lookup.

### 4.4 Slim 6-Module Map for `crates/ved` (`#![forbid(unsafe_code)]`, ~800–1,200 LOC)

| Module | Responsibility |
|---|---|
| `src/lib.rs` | `VedPlugin` (`start_open: bool`, `external_editor: Option<String>`), `VedTab`, schedule wiring |
| `src/theme.rs` | `ved_blender_theme()` (`UiTheme` + translucent Blender Dark-Slate color/spacing constants) |
| `src/overlay.rs` | `F12` toggle, `VedInputFocus` 3-state `InputSnapshot` masking, corner FPS pill, top transport pill, automatic `LKG Active` banner + external editor launcher |
| `src/entity_tab.rs` | `O(archetypes)` collapsible Entity Picker, `bevy_picking` + non-interactive orange bounds & RGB triad, curated built-in & flat `FieldDesc` widgets, `InspectorEulerCache`, `Live` pulse dot, lazy inline asset pickers, `Copy as .kratu` (OS pipe + fallback) |
| `src/systems_world_tabs.rs` | `Systems` tab (Loaded `.kratu` Modules card, Kalpa `ScheduleControl` Mute + EMA/peak µs + `Run Once`) & `World` tab (POD `Resources` + `Copy as .kratu`, `DynamicStates` switcher, tiny `10 Hz` stats footer) |
| `src/camera.rs` | Opt-in `C` `Detach Cam` (`MMB`/`RMB+WASD`/`F`) ordered `.after(kalpa_sync::sync_cameras)` |

---

## 5. Explicit Non-Goals (Anti-Creep Guardrails)

* **No permanent IDE chrome or full-screen `Systems`/`Perf` dashboards** (game stays 100% visible always; boot defaults to collapsed).
* **No sub-rect `Camera::viewport` resizing** (native game 2D `bevy_ui` HUDs and aspect ratios never break).
* **No in-app log console UI** (use your real terminal + `tracing`; VEd surfaces only automatic `LKG Active` compile errors).
* **No built-in code, shader, texture, or 3D mesh editors** (use Zed, Blender, Krita, Aseprite).
* **No clickable 3D gizmo handle picking, no modal `G`/`R`/`S` engine, and no Undo/Redo stack**.
* **No world checkpoints/snapshots** and **no per-field override baseline tracker** (rely on `Space`/`R` Reload Scripts and dragging/typing values).
* **No disk writes to `.kratu` files**, **no bottom asset browser panel**, and **no custom Outliner query DSL**.
* **No entity spawning, despawning, reparenting, or component add/remove surgery**.
* **No `bevy_reflect` traversal** and **no recursive `MirType` reflection mirror**.
* **No `kratu`, `cranelift-*`, `arboard`, or `bevy_egui` dependencies** in `crates/ved`.

---

## 6. Quantitative Budgets & 2-Phase Delivery Roadmap

### 6.1 Hard Budgets

| Metric | Hard Budget | How Verified |
|---|---|---|
| **Total `crates/ved` Size** | **`~800–1,200 LOC`** (`0` `unsafe`, `#![forbid(unsafe_code)]`) | `wc -l crates/ved/src/*.rs` + clippy |
| **Idle / Open Overlay CPU Overhead** | **`< 0.3 ms` / frame** (`10 Hz` telemetry, `0` per-frame allocs in `KalpaInspectorExt`) | `[profile.profiling]` / `xctrace` / `samply` |
| **Archetype-First Picker at 100k Entities** | **`< 0.15 ms`** (`O(archetypes)` folding, `<= 100` UI rows) | Stress fixture test |
| **Dependency Isolation** | **`0` UI crates** in `kalpa_runtime`/`kalpa_sync`; **`0` `kratu`/`cranelift`/`arboard`/`bevy_egui`** in `crates/ved` | `cargo tree -p kalpa_runtime` & `cargo tree -p ved` |
| **Zero Non-Test Panics & Clean Lint** | **`0`** `.unwrap()`/`.expect()`/`panic!()` outside tests; `clippy -D warnings` clean | Source audit + `cargo clippy --workspace --lib --tests -- -D warnings` |

### 6.2 Two Lean Implementation Phases

| Phase | Scope | Deliverables & Verification Gate |
|---|---|---|
| **Ved-1: `kalpa_runtime` Hooks, Slim Overlay & `Entity` Tab** | `kalpa_runtime` zero-alloc introspection + `crates/ved/src/{lib,theme,overlay,entity_tab}.rs` + `examples/sandbox` default overlay | Persist `FieldDesc::type_tag`, expose cached `kalpa_types()`, buffer-reuse `read_pod_*_into`, `KalpaRegistryRevision`, `ScheduleControl` µs timing, and `KratuAssetStatus`/`DynamicStateInfo` (+ `MirModule` labels under `kratu-jit`); implement `VedPlugin`, `ved_blender_theme()`, zero-chrome boot (`F12`), 3-state `VedInputFocus` masking, top transport pill (`Space`/`.`/`O`/`R`), automatic `LKG Active` banner + Open in Editor, `O(archetypes)` Entity Picker, `bevy_picking` + visual orange bounds & RGB triad, curated built-in & flat `FieldDesc` widgets (`InspectorEulerCache`, `Live` dot), lazy inline asset pickers, and `Copy as .kratu`, wired into `examples/sandbox`.<br>**Gate:** Headless `kalpa_runtime` tests (`changed_ticks`/`summary_tick` + zero-alloc read/write) + `cargo tree -p ved` (0 `kratu`/`bevy_egui`/`arboard`) + `cargo clippy --workspace --lib --tests -- -D warnings` + live `cargo run -p sandbox --features dev-dylib,kratu-jit`. |
| **Ved-2: `Systems` & `World` Tabs + Opt-In `Detach Cam`** | `crates/ved/src/{systems_world_tabs,camera}.rs` | `Systems` tab (Loaded `.kratu` Modules card, Kalpa `ScheduleControl` Mute + EMA/peak µs + `Run Once`), `World` tab (POD `Resources` + `Copy as .kratu`, `DynamicStates` live switcher, `10 Hz` stats footer), and opt-in `C` `Detach Cam` (`MMB`/`RMB+WASD`/`F`, `.after(sync_cameras)`).<br>**Gate:** Full `cargo test --workspace` + `cargo clippy --workspace --lib --tests -- -D warnings` + `cargo tree -p kalpa_runtime` UI-free check + live `sandbox` walkthrough of Scenarios 1–6. |
