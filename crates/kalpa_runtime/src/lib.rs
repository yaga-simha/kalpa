#![deny(unsafe_code)]
//! Kalpa Bevy host runtime for live `.kratu` JIT scripts and native `.cdylib` helper modules.
//!
//! # Intent
//!
//! Let a standard Bevy `0.20` [`bevy::prelude::App`] hot-load, execute, pause/step, and safely
//! unload dynamic guest logic (both Cranelift-compiled `.kratu` scripts and native Rust `.cdylib`
//! modules) with **zero UI crate dependencies**, **zero schedule-rebuild flicker on hot-swap**, and
//! a **strict `< 1,000 LOC` `unsafe` quarantine**.
//!
//! # How It Delivers
//!
//! 1. **Safe Bevy integration (`types`, `lifecycle`, `states`, `assets`, `logging`):** All
//!    high-level scheduling, state transitions, `.kratu` / `.blob` asset DAG cascades, and
//!    `tracing` log capture enforce `#![forbid(unsafe_code)]`.
//! 2. **Quarantined 13-slot C-ABI kernel ([`ffi`]):** Guest modules communicate exclusively
//!    through the frozen 13-slot `KalpaHostApi` vtable (`Slots 0..=12`), push-iterating Bevy
//!    archetype columns via `ChunkView`/`ColView`, recording structural mutations into 16 B-aligned
//!    `CmdBuf` slabs, and allocating scratch memory from isolated `talc` v5 `ModHeap` arenas.
//! 3. **Re-exported POD render/camera/light sync (`kalpa_sync`):** Graphics components
//!    (`SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `AbstractMaterial`, `KalpaSyncPlugin`)
//!    live in `#![forbid(unsafe_code)]` sibling crate `kalpa_sync` and are re-exported here.
//!
//! # Constraints & Order of Operations
//!
//! - **UI-free guarantee:** `kalpa_runtime` never depends on `bevy_feathers`, `bevy_ui`,
//!   `bevy_scene`, or `bevy_egui`.
//! - **Frame timeline installed by [`KalpaPlugin`]:**
//!
//! ```text
//! Startup
//!   └─ OncePre ──► KalpaDynamicSet ──► OncePost
//!
//! First
//!   └─ refresh_virtual_frame_time   (Time<Virtual> -> FrameTime + virtual snapshot)
//!
//! PreUpdate
//!   └─ refresh_input_snapshot       (ButtonInput / Window / Mouse -> InputSnapshot)
//!   └─ OncePre ──► KalpaDynamicSet ──► OncePost
//!
//! StateTransition
//!   └─ kalpa_state_transition_system (apply queued SetState, cascade substates,
//!                                     despawn KalpaDespawnOnExit, dispatch OnExit/OnEnter)
//!
//! FixedMain
//!   ├─ FixedFirst  : refresh_fixed_frame_time   (Time<Fixed> -> FrameTime)
//!   ├─ FixedUpdate : OncePre ──► KalpaDynamicSet [run_if(sim_should_run)] ──► OncePost
//!   └─ FixedLast   : restore_virtual_frame_time (restores virtual snapshot -> FrameTime)
//!
//! Update
//!   └─ OncePre ──► KalpaDynamicSet ──► OncePost
//!
//! PostUpdate
//!   └─ sync_entity_names (+ KalpaSyncPlugin render sync)
//!   └─ OncePre ──► KalpaDynamicSet ──► OncePost
//!
//! Last
//!   └─ clear_step_once (resets SimTransport::step_once after one stepped frame)
//!   └─ OncePre ──► KalpaDynamicSet ──► OncePost
//!
//! ModLifecycleFlush   (inserted immediately after Last; zero leased simulation schedules)
//!   ├─ 1. run_mod_lifecycle_flush     (evictions, schedule reorders, ModHeap & DLL/JIT drops)
//!   └─ 2. process_kratu_asset_events  (AssetEvent DAG topo-sort, compile-all, atomic swap/rollback)
//! ```
//!
//! # Outcomes
//!
//! - Installing [`KalpaPlugin`] gives the host deterministic time/input POD snapshots, runtime
//!   state machines, bounded `LogRingBuffer` capture, and safe-point hot-reload/eviction.
//! - Broken `.kratu` edits fail during compile-all validation or pre-commit loading without ever
//!   replacing the last-known-good (LKG) module.
//!
//! # Feature Flags
//!
//! - `kratu-jit`: Enables Cranelift JIT loading (`KalpaWorldExt::load_compiled_kratu`,
//!   `KalpaWorldExt::reload_kratu_source`, `build_host_schema`, `host_api_syms`, and live
//!   `.kratu` asset compilation inside [`assets`]).
//! - `signed-mods`: Enables `TrustMode::Signed` Ed25519 module signature verification.
//! - `profiling`, `profiling-alloc`, `profiling-callgrind`: Opt-in `hotpath` instrumentation.
//!
//! # Examples
//!
//! Minimal headless host app setup:
//!
//! ```no_run
//! use bevy::prelude::App;
//! use kalpa_runtime::KalpaPlugin;
//!
//! let mut app = App::new();
//! app.add_plugins(KalpaPlugin::default());
//! app.update();
//! ```
//!
//! Hot-loading a `.kratu` script at runtime (requires `--features kratu-jit`):
//!
//! ```rust,ignore
//! use kalpa_runtime::{DEFAULT_MOD_HEAP_LIMIT, KalpaWorldExt};
//!
//! let mod_id = app
//!     .world_mut()
//!     .reload_kratu_source(src, "01_ecs_queries.kratu", DEFAULT_MOD_HEAP_LIMIT)?;
//! ```

/// Live `.kratu` DAG cascade loaders and [`BlobAsset`] loader.
pub mod assets;
/// Quarantined FFI boundary (`ChunkView`, `CmdBuf`, `ModHeap`, `libloading`, `JITModule` lifecycle).
#[allow(unsafe_code)]
pub mod ffi;
/// Host plugin wiring, contextual time/input refresh, bidirectional `EntityName` sync, and `Once` anchors.
pub mod lifecycle;
/// Structured `tracing_subscriber::Layer` forwarding host and guest logs into [`LogRingBuffer`].
pub mod logging;
/// Non-generic runtime state/substate machine (`DynamicStates`) executed in `StateTransition`.
pub mod states;
/// Ed25519 authenticity and integrity verification for [`TrustMode::Signed`].
pub mod trust;
/// Safe host types, POD ABI resources, error enums, and extension traits.
pub mod types;

pub use assets::{
    BlobAsset, KalpaModuleAsset, KratuAssetRegistry, reload_kratu_assets, unload_kratu_assets,
};
#[cfg(feature = "kratu-jit")]
pub use ffi::build_host_schema;
#[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
pub use ffi::kalpa_hot_patch_kratu;
#[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
pub use ffi::{host_api_syms, host_api_syms_for_world};
pub use kalpa_sync::*;
pub use lifecycle::sim_should_run;
pub use logging::KalpaLogLayer;
pub use states::{DynamicStates, kalpa_state_transition_system};
pub use types::*;
