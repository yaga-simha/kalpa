# Kalpa Examples Studio (`sandbox` & `kalpa-arcade`) — Canonical Catalog Guide

`examples/sandbox` hosts **28 canonical `.kratu` scripts** organized into single-feature demonstrations (`features/`), multi-feature combined projects (`combined/`), and runtime/compiler stress suites (`stress/`), all built on `#![forbid(unsafe_code)]`, native `bevy_feathers` HUD, Cranelift JIT hot-reloading, and Bevy `file_watcher` GPU texture/shader hot-swaps.

## Quick Launch

```bash
# Launch the interactive Studio browser covering all features/, combined/, and stress/ examples
cargo run -p sandbox --bin kalpa-arcade --features kratu-jit

# Print the full CLI catalog and launch a specific example directly
cargo run -p sandbox --bin kalpa-arcade --features kratu-jit -- --list
cargo run -p sandbox --bin kalpa-arcade --features kratu-jit -- --example physics_ui_sandbox

# Launch the minimal starter sandbox (or pass any script path under assets/)
cargo run -p sandbox --features kratu-jit
cargo run -p sandbox --features kratu-jit -- --script scripts/features/07_custom_shaders.kratu
```

*(Combine with `--features kratu-jit,dev-dylib` for fast local Bevy relinking.)*

---

## Global Studio Controls (`kalpa-arcade`)

| Key / Button | Action |
|---|---|
| **Feat / Comb / Stress** tabs | Switch catalog category in the left drawer |
| `<` / `>` or `[` / `]` | Page within a category (`<` / `>`) or cycle across all 25 runnable examples (`[` / `]`) |
| `F1` – `F8` | Jump directly to slot `1..=8` on the active catalog page |
| `Tab` | Collapse / expand the native `bevy_feathers` Studio HUD |
| `F9` / **Play / Pause** | Pause or resume `FixedUpdate` simulation (`SimTransport::paused`) |
| `.` / **Step +1** | Pause and step exactly `+1` `FixedUpdate` tick (`SimTransport::step_once`) |
| `O` / **Run Once** | Re-trigger loaded Kratu `once` invariant verification systems |
| `R` / **Reset** | Despawn script entities and cleanly re-run the active example's `Startup` |
| `F10` / **Hot-Patch** | Toggle live disk hot-patch on supported examples (`01_ecs_queries`, `05_parallel_simd`, `physics_ui_sandbox`, `stress_par_swarm`, `stress_observer_cascade`) |
| `F11` / **Disk Assets** | Cycle live `textures/clm_aether.png` + `shaders/live_fx.wesl` presets on disk (`file_watcher` reload) |
| **Test LKG Error** | Inject a syntax error on disk to demonstrate Last-Known-Good rollback |
| **Restore Files** | Restore all snapshotted `.kratu`, `.png`, and `.wesl` files on disk immediately |

---

## 1. Single-Feature Examples (`assets/scripts/features/` — 15 Files)

| # | Script | Module | Features Demonstrated |
|---|---|---|---|
| `01` | `01_ecs_queries.kratu` | `features::ecs_queries` | POD structs/enums/components, `@immutable`, `@no_pad`, `@sparse`, `With`/`Without`/`Changed`/`Added`, `single`, `.entity(id)`, `.reduce`/`.count`/`.any`, `spawn`/`insert`/`remove`/`despawn` |
| `02` | `02_prefabs_hierarchy.kratu` | `features::prefabs_hierarchy` | `@prefab` templates + overrides, nested `children [...]`, `ChildOf` relations, `spawn_batch`, `@sparse` attachment |
| `03` | `03_states_fsm.kratu` | `features::states_fsm` | `state`, `substate`, `OnEnter`/`OnExit`, `DespawnOnExit`, `when (...)` guards, entity `fsm` with `on_enter`/`tick`/`on_exit` hooks (`Space` advances phases) |
| `04` | `04_events_messages.kratu` | `features::events_messages` | `message` + `send`/`messages<M>()`, `global event`, `entity event`, global `on`, per-entity `observe(...)`, `stop_propagation()` |
| `05` | `05_parallel_simd.kratu` | `features::parallel_simd` | `@par` chunks, `vec2`/`vec3`/`vec4`/`quat`/`mat4`, `sin`/`cos`/`mix`/`clamp`/`dot`/`cross`/`length`/`normalize`, `math::quat_from_euler`, deterministic `.reduce` |
| `06` | `06_3d_pbr_camera.kratu` | `features::pbr_camera_3d` | `bevy_pbr`, `bevy_camera`, `bevy_light`, `bevy_post_process`: `SurfaceParams`, `LightParams`, `KalpaNotShadowCaster`, `KalpaHidden` (`V`), `PostProcessParams` (Bloom/AgX/Fog), `AmbientParams` *(note: `FlyCamParams`/`PanOrbitParams` are in `disabled_catalog` unless `bevy_camera_controller` is enabled)* |
| `07` | `07_custom_shaders.kratu` | `features::custom_shaders` | Hot-reloadable `.wesl` `ShaderUniforms` + `SurfaceAssets` across `neon_grid.wesl`, `hologram.wesl`, `plasma_core.wesl`, `toon_rim.wesl`, `live_fx.wesl`, plus `ease::*` curves |
| `08` | `08_2d_sprites_text.kratu` | `features::sprites_text_2d` | `bevy_sprite` + `bevy_text`: 2D camera, `SpriteParams`, `SpriteAssets`, `WorldText`, `FontAsset`, `sprite_2d.wesl` |
| `09` | `09_audio_input_picking.kratu` | `features::audio_input_picking` | `bevy_audio` (`AudioEmitter`, `AudioAsset`, `PlaySound`), `InputSnapshot`, `KalpaPickable`, `pointer_press`/`release`/`click`/`over`/`out` + `stop_propagation()` |
| `10` | `10_physics_avian3d.kratu` | `features::physics_avian3d` | `kalpa_avian3d`: `BodyCollider`, `LinearVelocity`, `AngularVelocity`, `ConstantForce`, `GravityScale`, `Dominance`, `ExternalForce`, `ExternalImpulse`, `CollisionHit`/`CollisionEnded`, `avian::raycast`, `avian::shapecast`, `RayProbe`/`RayProbeHit` |
| `11` | `11_ui_layout.kratu` | `features::ui_layout` | `bevy_ui` + `bevy_input_focus` + `bevy_ui_render`: `UiLayout` flex/grid, `UiPool` text/gradient/shadow handles, `UiShaderParams` + `ui_badge.wesl`, `UiTabStop`, `UiFocusState` |
| `12` | `12_feathers_widgets.kratu` | `features::feathers_widgets` | `bevy_feathers` + `bevy_ui_widgets`: `UiPane`/`UiSlot`, `UiButton`, `UiCheckbox`, `UiToggleSwitch`, `UiRadioGroup`, `UiSlider`, `UiNumberInput`, `UiTextInput`, `UiSelect`, `UiDockGroup`/`UiDockTab`, `UiDialog`, `UiColorSwatch*`, `FeathersTheme`/`UiTheme` tokens, `observe(...)` + `stop_propagation()` |
| `13a` | `13_modules_export.kratu` | `features::modules_export` | Upstream DAG provider spawning `shared_dag_beacon` and driving `ShaderUniforms` *(note: Slot 11 `export fn` is C-ABI/runtime level; Kratu modules compose via `use` + `schedule ... after(...)`)* |
| `13b` | `13_modules_consumer.kratu` | `features::modules_consumer` | Downstream DAG consumer using `features::modules_export`, scheduling `after(features::modules_export::tick_exported_pulse)`, and reacting via `ConsumerTelemetry` |
| `14` | `14_gltf_animation.kratu` | `features::gltf_animation` | `bevy_gltf` (`SceneSource`) + `bevy_animation` (`AnimPlayback`) + `bevy_gilrs` gamepad controls on `InputSnapshot` |

---

## 2. Combined Multi-Feature Projects (`assets/scripts/combined/` — 6 Files)

1. **`physics_ui_sandbox.kratu`** (`combined::physics_ui_sandbox`): 3D PBR + Avian3D physics + `avian::raycast` / `avian::shapecast` + `KalpaPickable` picking + live native Feathers inspector HUD controlling gravity, impulses, PBR roughness/metallic, bloom, and theme tokens.
2. **`tactical_fsm_hud.kratu`** (`combined::tactical_fsm_hud`): `TacticalPhase` / `SkirmishMode` states & substates + `fsm` squad AI + `@prefab` unit rigs + `ChildOf` + `EntityEvent`/`observe`/`stop_propagation` + `Message` combat feed + Feathers tactical HUD + `PlaySound` audio.
3. **`arcade_2d_shader_audio.kratu`** (`combined::arcade_2d_shader_audio`): 2D sprites + `sprite_2d.wesl` / `retro_crt_bg.wesl` shaders + `ArcadeState` + keyboard input + `bevy_ui` HUD (`UiShaderParams` / `UiPool`) + `AudioEmitter` / `PlaySound` + `@sparse` + `spawn_batch`.
4. **3-Module World DAG (`multi_module_world_{core,fx,ui}.kratu`):**
   - `multi_module_world_core.kratu` (`combined::multi_module_world_core`): `@par` + Avian3D physics core simulation (`CorePhysicsSet`).
   - `multi_module_world_fx.kratu` (`combined::multi_module_world_fx`, `use multi_module_world_core;`): Reactive lighting, `PostProcessParams`, and `.wesl` shaders scheduled `after(multi_module_world_core::CorePhysicsSet)`.
   - `multi_module_world_ui.kratu` (`combined::multi_module_world_ui`, `use multi_module_world_core; use multi_module_world_fx;`): Feathers HUD controlling impulses and bloom `after(multi_module_world_fx::FxSync)`.

---

## 3. Stress & Torture Suite (`assets/scripts/stress/` — 7 Files)

1. **`stress_par_swarm.kratu`** (`stress::stress_par_swarm`): 256/512-entity `@par` swarm testing `spawn_batch`, trig/quat/vec math, `ease::*`, reductions, and selective 0%/10%/100% dirty writes.
2. **`stress_cmd_churn.kratu`** (`stress::stress_cmd_churn`): Heavy per-frame `CmdBuf` structural churn (`spawn_batch`, `insert`/`remove`, `@sparse` churn, hierarchical `children` spawn + recursive `despawn`).
3. **`stress_observer_cascade.kratu`** (`stress::stress_observer_cascade`): Deep `ChildOf` `EntityEvent` bubbling chains, mid-tree `stop_propagation()`, FIFO re-entrant observer triggers, and high-volume `Message` queues.
4. **`stress_material_sync_cow.kratu`** (`stress::stress_material_sync_cow`): `kalpa_sync` COW material/light/UI stress (static key dedup vs hot `SurfaceParams` mutations vs cold `AbstractMaterial` key transitions + `UiPool` string churn + dynamic `UiSlot` reparenting).
5. **`stress_physics_queries.kratu`** (`stress::stress_physics_queries`): Dense Avian3D collider grid + continuous `avian::raycast` / `avian::shapecast` sweeps + `CollisionHit` / `CollisionEnded` bursts + sensor toggling + `ExternalImpulse` waves.
6. **`stress_compiler_mega.kratu`** (`stress::stress_compiler_mega`): Compiler/JIT/transpiler torture script (many systems, `ParamSet` conflicts, `when` guards, `fsm` hooks, complex `match`/`let...else`/tuples/`Option`/`InlineStr`/arrays/nested control flow/`@fuel`/Rust-2024 keyword identifiers).
7. **`stress_hotreload_lifecycle.kratu`** (`stress::stress_hotreload_lifecycle`): Rapid `CyclePhase`/`InnerStage` cycling (`DespawnOnExit`), resource migration, `OncePre`/`OncePost` ordering, and dynamic observer cleanup across hot-reloads.

---

## Shaders & Verification

- **`.wesl` Shaders (`examples/sandbox/assets/shaders/`):** `hologram.wesl`, `live_fx.wesl`, `neon_grid.wesl`, `plasma_core.wesl`, `retro_crt_bg.wesl`, `sprite_2d.wesl`, `toon_rim.wesl`, and `ui_badge.wesl` (`@group(1)` UI material).
- **Verify all scripts & parity suites:**
  ```bash
  cargo run -p kratu --bin kratu-transpile -- --check --deny-warnings examples/sandbox/assets/scripts/
  cargo test -p sandbox --all-features --tests --bins
  ```
