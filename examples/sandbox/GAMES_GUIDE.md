# Kalpa Arcade Studio (`kalpa-arcade`) — Games & Live Lab Guide

`kalpa-arcade` is an interactive 8-game live-scripted Bevy `0.20.1` + Kalpa + Kratu showcase built on `#![forbid(unsafe_code)]`, native `bevy_feathers` UI, Cranelift JIT hot-reloading, and Bevy `file_watcher` GPU texture/shader hot-swaps.

## Quick Launch

```bash
cargo run -p sandbox --bin kalpa-arcade --features kratu-jit
```

*(Combine with `--features kratu-jit,dev-dylib` for fast local Bevy relinking. If launched without `--features kratu-jit`, the Studio HUD opens cleanly and explains how to re-launch with JIT enabled.)*

---

## Global Arcade Studio Controls

| Key / Button | Action |
|---|---|
| `F1` – `F8` | Clean-switch between the 8 `.kratu` game cartridges (defaults to `F8` on startup) |
| `Tab` | Collapse / expand the native `bevy_feathers` Studio HUD |
| `F9` / **Play / Pause** | Pause or resume `FixedUpdate` simulation (`SimTransport::paused`) |
| `.` / **Step +1** | Pause and step exactly `+1` `FixedUpdate` tick (`SimTransport::step_once`) |
| `O` / **Run Once** | Re-trigger loaded Kratu `once` invariant verification systems |
| `R` / **Reset** | Despawn game entities and cleanly re-run the active cartridge's `Startup` |
| `F10` / **Hot-Patch** | Toggle live disk hot-patch on the active cartridge's `@hotpatch-anchor` |
| `F11` / **Disk Assets** | Cycle live `clm_aether.png` + `live_fx.wesl` presets on disk (`file_watcher` reload) |
| **Test LKG Error** | Inject a syntax error on disk to demonstrate Last-Known-Good rollback |
| **Restore Files** | Restore all snapshotted `.kratu`, `.png`, and `.wesl` files on disk immediately |

> [!NOTE]
> Every disk edit triggered by `F10`, `F11`, or **Test LKG Error** is guarded by `DiskMutationGuard`, which snapshots original file bytes before mutating and restores them automatically on cartridge switch, **Restore Files**, or application exit.

---

## The 8 Playable `.kratu` Cartridges

### `F1` — 2D Neon Breaker (`games::neon_breaker`)
- **Script:** `examples/sandbox/assets/scripts/games/neon_breaker.kratu`
- **Controls:** `A` / `D` or `Left` / `Right` move paddle · `Space` / `Enter` launch & restart · `T` cycles brick/paddle texture skins (`brk_neon.png` → `brk_retro.png` → `brk_gold.png`)
- **Kalpa Features:** `BrkState`, `spawn_batch` 24-brick layout with armored 2-HP bricks, `BrkBrickCache` collision chain, `@sparse BrkComboBoost`, `entity event BrkBrickHit`, `message BrkScoreMsg`, `debug::gizmo_line` velocity vector, `once brk_verify`.
- **`F10` Hot-Patch:** `BRK_BALL_SPEED: 10.5` ↔ `17.5`.

### `F2` — 2D Cyber Snake (`games::cyber_snake`)
- **Script:** `examples/sandbox/assets/scripts/games/cyber_snake.kratu`
- **Controls:** `WASD` / Arrows steer · `Enter` restart · `T` cycles `snk_cyber.png` ↔ `snk_jade.png`
- **Kalpa Features:** 16×12 grid, `SnkState`, `SnkConfig` fixed segment arrays with `spawn_batch` synced sprites, `fsm SnkDroneAi` (`Patrol` ↔ `Chase` ↔ `Stunned`) crimson hunter drone, `once snk_verify`.
- **`F10` Hot-Patch:** `SNK_WRAP_WALLS: false` ↔ `true` (enables toroidal screen wrapping live!).

### `F3` — 2D Astro Vector (`games::astro_vector`)
- **Script:** `examples/sandbox/assets/scripts/games/astro_vector.kratu`
- **Controls:** `A` / `D` rotate · `W` thrust · `Space` / `J` fire laser bolts · `ShiftLeft` / `K` shield (`@sparse AstShield`) · `Enter` restart · `T` cycles `ast_sheet.png` ↔ `ast_sheet_alt.png`
- **Kalpa Features:** Newtonian drift & screen wrap, `@par` asteroid drift, `AstTargetCache` collision chain, `entity event AstImpact`, `message AstKillMsg`, `once ast_verify`.
- **`F10` Hot-Patch:** `AST_TRIPLE_SHOT: false` ↔ `true` (upgrades laser cannon to a 3-way spread live!).

### `F4` — 2D Dungeon Tactics (`games::dungeon_tactics`)
- **Script:** `examples/sandbox/assets/scripts/games/dungeon_tactics.kratu`
- **Controls:** `WASD` / Arrows step & melee bump · `J` / `Space` cast firebolt · `Enter` advance floor on stairs · `T` toggles `dng_tiles.png` ↔ `dng_tiles_ice.png`
- **Kalpa Features:** 11×9 tile dungeon (`spawn_batch`), `DngPhase` turn-based state machine, `DngBoard` resource, `fsm DngEnemyAi` (`Idle` ↔ `Alert` ↔ `Dead`) for goblins and iron sentinels, potions/relics, `once dng_verify`.
- **`F10` Hot-Patch:** `DNG_BOLT_DAMAGE: 15` ↔ `45`.

### `F5` — 3D Sky Hopper (`games::sky_hopper`)
- **Script:** `examples/sandbox/assets/scripts/games/sky_hopper.kratu`
- **Controls:** `A` / `D` or `Left` / `Right` lane switch (`-2.2, 0.0, +2.2`) · `W` / `Up` / `Space` jump · `Enter` retry · `T` cycles `hop_hull.png` ↔ `hop_hull_alt.png` and craft mesh shape
- **Kalpa Features:** 3D endless runner on scrolling `neon_grid.wesl` track, hierarchical `children [...]` wing/thruster + `LightParams`, `spawn_batch` obstacle & energy ring recycling, `once hop_verify`.
- **`F10` Hot-Patch:** `HOP_GRAVITY: 26.0` ↔ `13.0` (low-gravity moon jumps!).

### `F6` — 3D Orbital TD (`games::orbital_td`)
- **Script:** `examples/sandbox/assets/scripts/games/orbital_td.kratu`
- **Controls:** `WASD` / Arrows move build cursor · `1` / `Enter` place Laser Spire · `2` place Pulse Mortar · `U` upgrade turret · `Space` launch wave · `T` cycles `twd_metal.png` ↔ `twd_gold.png`
- **Kalpa Features:** `TwdState` (`BuildPhase`, `WaveActive`, `Victory`, `Defeat`), `plasma_core.wesl` glowing core crystal, `fsm TwdCreepAi` (`Marching` ↔ `Frozen` ↔ `Breached`), `TwdCreepCache` targeting chain, `entity event TwdZap` + `debug::gizmo_line` beams, `once twd_verify`.
- **`F10` Hot-Patch:** `TWD_FIRE_MULT: 1.0` ↔ `2.5` (rapid-fire turret overdrive).

### `F7` — 3D Marble Labyrinth (`games::marble_labyrinth`)
- **Script:** `examples/sandbox/assets/scripts/games/marble_labyrinth.kratu`
- **Controls:** `WASD` / Arrows apply lateral tilt · `Space` hop impulse · `Enter` restart · `T` cycles `mrb_chrome.png` ↔ `mrb_magma.png` (`toon_rim.wesl` ↔ `plasma_core.wesl`)
- **Kalpa Features:** 3D rolling sphere with child specular light, 10×10 `neon_grid.wesl` arena, rotating bumper pillars, `spawn_batch` collectible gems, `plasma_core.wesl` goal portal, `once mrb_verify`.
- **`F10` Hot-Patch:** `MRB_BOUNCE: 0.45` ↔ `1.15` (super-elastic pinball bumpers!).

### `F8` (Default) — 3D Aether Coliseum (`games::coliseum` + `games::coliseum_fx`)
- **Scripts:** `examples/sandbox/assets/scripts/games/coliseum.kratu` (`use coliseum_fx;`) & `examples/sandbox/assets/scripts/games/coliseum_fx.kratu`
- **Controls:** `WASD` move · `Arrows` / `J` fire bolts · `Space` / `ShiftLeft` phase dash (with i-frames) · `1` Nova Burst · `2` Homing Salvo · `3` Shield Siphon · `Enter` restart · `T` cycles arena themes (`Aether Cyan` → `Solar Forge` → `Void Prism`)
- **Kalpa Features:**
  - **2-File `use`-DAG Cascade:** Editing `coliseum_fx.kratu` automatically recompiles and swaps both modules atomically at `ModLifecycleFlush`.
  - **States, Substates & FSM:** `ClmMatch` + `substate ClmBossPhase` + `fsm ClmBossAi` (`Orbiting` → `Charging` → `Nova` → `Staggered`) with `debug::gizmo_*` attack telegraphs.
  - **Relations, Sparse Shield & Parallel Bolts:** `relation ClmHomingTarget`, `@sparse component ClmBossShield` + `on remove<ClmBossShield>`, `entity event ClmHit`, `message ClmCombatFeed`, `@par sys clm_move_projectiles`, and 3D boss HP bar.
- **`F10` Hot-Patch + POD Migration:** Mutates `CLM_OVERDRIVE` (`1.0` → `2.2`) **and** injects `overdrive_mult: f32 = 2.2` into `resource ClmConfig`, demonstrating live **Resource Field-Wise POD Migration** (your active game keeps running with preserved config fields and upgrades to triple-spread overdrive!).

---

## Shaders & Procedural Textures

### Custom `.wesl` Fragment Shaders (`examples/sandbox/assets/shaders/`)
All shaders follow Bevy `0.20.1` `wesl@0.6.0` (`@group(constants::MATERIAL_BIND_GROUP)` bindings `100..=102`):
- `sprite_2d.wesl` — Unlit crisp pixel-art & sprite-sheet atlas sampler with hit-flash & optional scanlines
- `neon_grid.wesl` — Anti-aliased world XZ synthwave grid with radial pulse ripples
- `plasma_core.wesl` — Domain-warped energy/portal surface with Fresnel rim
- `toon_rim.wesl` — Stepped directional cel-shading + Fresnel rim + hit-flash
- `retro_crt_bg.wesl` — Scrolling arcade starfield & nebula backdrop
- `live_fx.wesl` — Dedicated `F11` live-disk-patchable shader (cycles between **Electric Aether Weave**, **Molten Solar Forge**, and **Void Matrix Grid Pulse**)
- `hologram.wesl` — Translucent Fresnel hologram shader

### Procedural `.png` Textures (`examples/sandbox/assets/textures/`)
Generated cleanly by `generate_textures.py` (Python 3 stdlib only):
- 2D sprite atlases: `brk_neon.png`, `brk_retro.png`, `brk_gold.png`, `snk_cyber.png`, `snk_jade.png`, `ast_sheet.png`, `ast_sheet_alt.png`, `dng_tiles.png`, `dng_tiles_ice.png`
- 3D surface skins: `hop_hull.png`, `hop_hull_alt.png`, `twd_metal.png`, `twd_gold.png`, `mrb_chrome.png`, `mrb_magma.png`, `clm_aether.png`, `clm_solar.png`, `clm_void.png`
- `F11` swap sources under `textures/skins/`: `clm_aether_orig.png`, `clm_solar_skin.png`, `clm_void_skin.png`

---

## Live Lab Demonstrations

### 1. Live Hot-Patch + Resource POD Migration (`F10`)
Press `F10` (or click **Hot-Patch (F10)**) on any cartridge to mutate its `@hotpatch-anchor` on disk. Kalpa recompiles in memory (`<15 ms`) and swaps the live system in-place at `ModLifecycleFlush` without restarting the match. On `F8` (Aether Coliseum), `F10` also adds a new field to `resource ClmConfig`, migrating live POD fields automatically! Press `F10` again to restore exact original bytes.

### 2. Live Disk Texture & Shader Replacement (`F11`)
Press `F11` (or click **Disk Assets (F11)**) while playing `F8` (Aether Coliseum) to overwrite `textures/clm_aether.png` and `shaders/live_fx.wesl` on disk across 3 presets (**Aether Cyan** → **Solar Forge** → **Void Matrix**). Bevy's `file_watcher` reloads both the GPU texture and the compiled `.wesl` pipeline live mid-fight.

### 3. Last-Known-Good (LKG) Error Rollback
Click **Test LKG Error** to append invalid Kratu syntax (`sys __lkg_broken { let x = ; }`) to the active script. Watch the bottom log bar report the compiler diagnostic while the game continues running uninterrupted on its Last-Known-Good JIT module. Click **Test LKG Error** again or **Restore Files** to clean up.
