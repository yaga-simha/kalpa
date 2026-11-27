# Example Rules: `examples/sandbox`

- **Policy:** **`#![forbid(unsafe_code)]`**.
- **Single Workspace Rule:** NEVER add a `[workspace]` table or separate `Cargo.lock` inside `examples/sandbox`—it MUST share the root workspace `Cargo.lock` and `target/` directory to avoid duplicate multi-GB build artifacts.
- **Starter Native `bevy_feathers` UI (Zero `bevy_egui`!):** `examples/sandbox` models the real-world target workflow — a game/app developer builds a compact starter HUD in Bevy using native **`bevy_feathers`** (`@FeathersButton`, `@FeathersSlider`, `bsn!`, dark theme — see `.agents/skills/kalpa-abi-and-runtime/references/bevy_feathers_020.md`) + keyboard shortcuts (`Space` = Pause/Resume, `.` = Step +1 `FixedUpdate` tick, `R` = Reload/Reset, `H` = toggle `.wesl` shader, `O` = trigger `once`) + structured `tracing` stdout logs, while `KalpaPlugin` lets `.kratu` scripts load and augment the live world on top. **NEVER** add `bevy_egui`, and **NEVER** pull `bevy_feathers` back into `kalpa_runtime` or create a standalone `kalpa_workbench` crate.
- **Slice Progression:**
  - **Slice 1:** 3D starter scene + compact native `bevy_feathers` HUD proving `KalpaPlugin`, real `Transform`, hot 48 B `SurfaceParams` + cold `SurfaceAssets` COW `AbstractMaterial`, and live `hologram.wesl` hot-reload.
  - **Slice 2 (`--features kratu-jit`):** Starter `bevy_feathers` HUD + `KalpaPlugin` augmented live by `assets/scripts/cube.kratu` spawning/animating scene entities with `<15 ms` live hot-reload from Zed.
- **Fast Dev Run:** Support `dev-dylib = ["bevy/dynamic_linking"]` for fast local iteration without polluting release builds.
