#![deny(unsafe_code)]
//! Kalpa Bevy host runtime.
//!
//! All `unsafe` code is strictly quarantined inside `src/ffi/`.
//! All other modules MUST enforce `#![forbid(unsafe_code)]`.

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
