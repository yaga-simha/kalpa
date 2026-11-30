#![forbid(unsafe_code)]
//! Lockstep umbrella crate re-exporting Bevy `0.20.1`, Kalpa ABI/sync/runtime, and optional Avian3d.
//!
//! # Intent
//! Provide downstream Bevy games and tools with one lockstep dependency (`kalpa`) whose Cargo
//! features activate matching `bevy/*`, `kalpa_sync/*`, `kalpa_runtime/*`, and `kalpa_avian3d`
//! modules together, keeping `kratu-jit` (`cranelift-*`) strictly opt-in.
//!
//! # How It Delivers
//! - Re-exports [`bevy`], [`abi`], [`sync`], [`runtime`], and optional [`avian3d`].
//! - Provides [`KalpaDefaultPlugins`] (`impl PluginGroup`) combining `bevy::DefaultPlugins`,
//!   `KalpaPlugin`, and optional `KalpaAvian3dPlugin`.
//! - Exposes [`dump_schema_manifest`] (and the `kalpa-dump-schemas` binary) to write
//!   `.kalpa/schema_manifest.json` for `kratu-lsp` and `kratu::analyze`.

use std::io;
use std::path::Path;

use bevy::app::{PluginGroup, PluginGroupBuilder};
use kalpa_runtime::KalpaWorldExt;

pub use bevy;
pub use kalpa_abi as abi;
#[cfg(feature = "avian3d")]
pub use kalpa_avian3d as avian3d;
pub use kalpa_runtime as runtime;
pub use kalpa_sync as sync;

/// Default Bevy + Kalpa plugin group (`DefaultPlugins` + `KalpaPlugin` + optional `KalpaAvianPlugin`).
#[derive(Debug, Default, Copy, Clone)]
pub struct KalpaDefaultPlugins;

impl PluginGroup for KalpaDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        #[allow(unused_mut)]
        let mut group = PluginGroupBuilder::start::<Self>()
            .add_group(bevy::DefaultPlugins)
            .add(kalpa_runtime::KalpaPlugin::default());
        #[cfg(feature = "avian3d")]
        {
            group = group.add(kalpa_avian3d::KalpaAvianPlugin);
        }
        group
    }
}

/// Builds a headless Kalpa `App` with the active feature set and writes `.kalpa/schema_manifest.json`
/// (or any target `path`) via [`KalpaWorldExt::write_schema_manifest`].
pub fn dump_schema_manifest(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut app = bevy::prelude::App::new();
    app.add_plugins((
        bevy::MinimalPlugins,
        bevy::state::app::StatesPlugin,
        kalpa_runtime::KalpaPlugin::default(),
    ));
    #[cfg(feature = "avian3d")]
    app.add_plugins(kalpa_avian3d::KalpaAvianPlugin);
    app.world().write_schema_manifest(path)
}
