#![deny(unsafe_code)]
//! Kalpa Bevy host runtime for live `.kratu` JIT scripts and native `.cdylib` helper modules.
//!
//! `kalpa_runtime` bridges dynamic guest modules into a standard Bevy `0.20` [`bevy::prelude::App`]
//! with **zero UI crate dependencies** and a strict safety quarantine.
//!
//! # Safety Boundary
//!
//! ```text
//! crates/kalpa_runtime/src/
//! ├── lib.rs         (#![deny(unsafe_code)])    Crate map & public re-exports
//! ├── types.rs       (#![forbid(unsafe_code)])  ABI-shared POD resources, handles, error types, traits
//! ├── lifecycle.rs   (#![forbid(unsafe_code)])  KalpaPlugin, frame schedule wiring, input/time/name sync
//! ├── states.rs      (#![forbid(unsafe_code)])  DynamicStates & KalpaDespawnOnExit state machine
//! ├── assets.rs      (#![forbid(unsafe_code)])  .kratu / .blob AssetLoaders, DAG cascade & atomic rollback
//! ├── logging.rs     (#![forbid(unsafe_code)])  tracing_subscriber::Layer -> LogRingBuffer (512 cap)
//! └── ffi/           (quarantined unsafe)       ChunkView push, CmdBuf replay, ModHeap, DLL & JIT lifecycle
//! ```
//!
//! All `unsafe` code is isolated inside [`ffi`]; every other module enforces
//! `#![forbid(unsafe_code)]`. Rendering sync components (`SurfaceParams`, `ShaderUniforms`,
//! `SurfaceAssets`, `AbstractMaterial`, `KalpaSyncPlugin`, etc.) live in the `#![forbid(unsafe_code)]`
//! sibling crate `kalpa_sync` and are re-exported at the root of this crate.
//!
//! # Frame Schedule Timeline
//!
//! Installing [`KalpaPlugin`] wires Kalpa's host systems, permanent one-shot anchors
//! (`OncePre` / `OncePost`), and safe-point [`ModLifecycleFlush`] schedule into Bevy's
//! [`bevy::app::MainScheduleOrder`]:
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
//! # Feature Flags
//!
//! - `kratu-jit`: Enables Cranelift JIT loading (`KalpaWorldExt::load_compiled_kratu`,
//!   `KalpaWorldExt::reload_kratu_source`, `build_host_schema`, `host_api_syms`, and live
//!   `.kratu` asset compilation inside [`assets`]).
//! - `signed-mods`: Enables `TrustMode::Signed` Ed25519 module signature verification.
//! - `profiling`, `profiling-alloc`, `profiling-callgrind`: Opt-in `hotpath` instrumentation.
//!
//! # Quick Start
//!
//! ```no_run
//! use bevy::prelude::App;
//! use kalpa_runtime::KalpaPlugin;
//!
//! let mut app = App::new();
//! app.add_plugins(KalpaPlugin::default());
//! app.update();
//! ```

pub mod assets;
/// Quarantined FFI boundary (`ChunkView`, `CmdBuf`, `ModHeap`, `libloading`, `JITModule` lifecycle).
#[allow(unsafe_code)]
pub mod ffi;
pub mod lifecycle;
pub mod logging;
pub mod states;
pub mod types;

pub use assets::{BlobAsset, KalpaModuleAsset, KratuAssetRegistry, reload_kratu_assets};
#[cfg(feature = "kratu-jit")]
pub use ffi::{build_host_schema, host_api_syms};
pub use kalpa_sync::*;
pub use lifecycle::sim_should_run;
pub use logging::KalpaLogLayer;
pub use states::{DynamicStates, kalpa_state_transition_system};
pub use types::*;
