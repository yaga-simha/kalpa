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
#[cfg(not(feature = "avian3d"))]
use kalpa_runtime::{KalpaAppExt, KalpaHostItemKind};

pub use bevy;
pub use kalpa_abi as abi;
#[cfg(feature = "avian3d")]
pub use kalpa_avian3d as avian3d;
pub use kalpa_runtime as runtime;
pub use kalpa_sync as sync;

/// Disabled-feature catalog entries for Avian3d when `kalpa/avian3d` is not enabled.
#[cfg(not(feature = "avian3d"))]
const DISABLED_AVIAN3D_SYMBOLS: &[(&str, KalpaHostItemKind)] = &[
    ("BodyCollider", KalpaHostItemKind::Component),
    ("ExternalForce", KalpaHostItemKind::Component),
    ("ExternalImpulse", KalpaHostItemKind::Component),
    ("RayProbe", KalpaHostItemKind::Component),
    ("RayProbeHit", KalpaHostItemKind::Component),
    ("LinearVelocity", KalpaHostItemKind::Component),
    ("AngularVelocity", KalpaHostItemKind::Component),
    ("ConstantForce", KalpaHostItemKind::Component),
    ("GravityScale", KalpaHostItemKind::Component),
    ("Dominance", KalpaHostItemKind::Component),
    ("SpatialWorld", KalpaHostItemKind::OpaqueResource),
    ("CollisionHit", KalpaHostItemKind::EntityEvent),
    ("CollisionEnded", KalpaHostItemKind::EntityEvent),
    ("avian::raycast", KalpaHostItemKind::ExternFn),
    ("avian::shapecast", KalpaHostItemKind::ExternFn),
    ("avian::PhysicsSystems", KalpaHostItemKind::Set),
    ("PhysicsUpdate", KalpaHostItemKind::Set),
];

/// Registers disabled-feature catalog entries for all Avian3d symbols when `kalpa/avian3d` is off.
#[cfg(not(feature = "avian3d"))]
fn register_disabled_avian_catalog(app: &mut bevy::prelude::App) {
    for &(name, kind) in DISABLED_AVIAN3D_SYMBOLS {
        app.register_kalpa_disabled_symbol(name, kind, "kalpa/avian3d");
    }
}

/// Internal plugin registering disabled Avian3d schema hints when `kalpa/avian3d` is not enabled.
#[cfg(not(feature = "avian3d"))]
#[derive(Debug, Default, Copy, Clone)]
struct DisabledAvianCatalogPlugin;

#[cfg(not(feature = "avian3d"))]
impl bevy::app::Plugin for DisabledAvianCatalogPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        register_disabled_avian_catalog(app);
    }
}

/// Default Bevy + Kalpa plugin group (`DefaultPlugins` + `KalpaPlugin` + optional `KalpaAvianPlugin`).
#[derive(Debug, Default, Copy, Clone)]
pub struct KalpaDefaultPlugins;

impl PluginGroup for KalpaDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        let mut group = PluginGroupBuilder::start::<Self>()
            .add_group(bevy::DefaultPlugins)
            .add(kalpa_runtime::KalpaPlugin::default());
        #[cfg(feature = "avian3d")]
        {
            group = group.add(kalpa_avian3d::KalpaAvianPlugin);
        }
        #[cfg(not(feature = "avian3d"))]
        {
            group = group.add(DisabledAvianCatalogPlugin);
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
    #[cfg(not(feature = "avian3d"))]
    register_disabled_avian_catalog(&mut app);
    app.world().write_schema_manifest(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_schema_manifest_reflects_feature_gates() {
        let tmp = std::env::temp_dir().join(format!(
            "kalpa_dump_schema_test_{}_{}.json",
            std::process::id(),
            if cfg!(feature = "avian3d") {
                "avian"
            } else {
                "no_avian"
            }
        ));
        let _ = std::fs::remove_file(&tmp);
        dump_schema_manifest(&tmp).expect("dump_schema_manifest");
        let json = std::fs::read_to_string(&tmp).expect("read manifest");
        let _ = std::fs::remove_file(&tmp);

        let disabled_section = json
            .split("\"disabled_catalog\"")
            .nth(1)
            .expect("disabled_catalog key present");

        #[cfg(feature = "avian3d")]
        {
            for sym in [
                "BodyCollider",
                "SpatialWorld",
                "CollisionHit",
                "avian::raycast",
            ] {
                assert!(
                    !disabled_section.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` NOT in disabled_catalog when avian3d is on"
                );
                assert!(
                    json.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` in enabled schema when avian3d is on"
                );
            }
            assert!(
                json.contains("\"required_feature\": \"kalpa/avian3d\""),
                "expected kalpa/avian3d required_feature on enabled Avian symbols"
            );
        }

        #[cfg(not(feature = "avian3d"))]
        {
            for sym in [
                "BodyCollider",
                "ExternalForce",
                "ExternalImpulse",
                "RayProbe",
                "RayProbeHit",
                "LinearVelocity",
                "AngularVelocity",
                "ConstantForce",
                "GravityScale",
                "Dominance",
                "SpatialWorld",
                "CollisionHit",
                "CollisionEnded",
                "avian::raycast",
                "avian::shapecast",
                "avian::PhysicsSystems",
            ] {
                assert!(
                    disabled_section.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` in disabled_catalog when avian3d is off"
                );
            }
            assert!(
                disabled_section.contains("\"kalpa/avian3d\""),
                "expected kalpa/avian3d required_feature in disabled_catalog"
            );
        }

        #[cfg(not(feature = "bevy_pbr"))]
        {
            assert!(
                disabled_section.contains("\"SurfaceParams\""),
                "expected SurfaceParams in disabled_catalog when bevy_pbr is off"
            );
        }
        #[cfg(not(feature = "bevy_light"))]
        {
            assert!(
                disabled_section.contains("\"LightParams\""),
                "expected LightParams in disabled_catalog when bevy_light is off"
            );
        }
        #[cfg(all(
            not(feature = "bevy_camera"),
            not(feature = "bevy_sprite"),
            not(feature = "bevy_gltf"),
            not(feature = "bevy_camera_controller"),
            not(feature = "bevy_light"),
            not(feature = "bevy_pbr"),
        ))]
        {
            assert!(
                disabled_section.contains("\"CameraParams\""),
                "expected CameraParams in disabled_catalog when camera-requiring features are off"
            );
        }

        #[cfg(feature = "bevy_ui")]
        {
            for sym in ["UiLayout", "UiPool", "ui::px"] {
                assert!(
                    !disabled_section.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` NOT in disabled_catalog when bevy_ui is on"
                );
                assert!(
                    json.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` in enabled schema when bevy_ui is on"
                );
            }
        }
        #[cfg(not(feature = "bevy_ui"))]
        {
            for sym in ["UiLayout", "UiPool", "ui::px"] {
                assert!(
                    disabled_section.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` in disabled_catalog when bevy_ui is off"
                );
            }
        }

        #[cfg(feature = "bevy_feathers")]
        {
            for sym in [
                "UiButton",
                "FeathersTheme",
                "UiActivate",
                "feathers_theme::set_token",
            ] {
                assert!(
                    !disabled_section.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` NOT in disabled_catalog when bevy_feathers is on"
                );
                assert!(
                    json.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` in enabled schema when bevy_feathers is on"
                );
            }
        }
        #[cfg(not(feature = "bevy_feathers"))]
        {
            for sym in ["UiButton", "FeathersTheme", "UiActivate", "feathers_theme::set_token"] {
                assert!(
                    disabled_section.contains(&format!("\"{sym}\"")),
                    "expected `{sym}` in disabled_catalog when bevy_feathers is off"
                );
            }
        }
    }
}
