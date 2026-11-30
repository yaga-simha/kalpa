//! Shared headless Bevy [`App`] test harness and entity-query helpers for `kalpa_runtime`
//! end-to-end integration tests (`helper_dll_e2e` and `kratu_e2e`).
//!
//! # Intent
//!
//! Keep both end-to-end integration test suites concise, deterministic, and `#![forbid(unsafe_code)]`
//! by providing a reusable headless `TestApp` wrapper, RAII temp directory (`TempAssetDir`), and
//! entity/component inspection helpers.
//!
//! # How It Delivers
//!
//! - [`TestApp::bare`], [`TestApp::minimal`], and [`TestApp::with_asset_dir`] assemble headless
//!   Bevy `App` instances with `KalpaPlugin` and optional `AssetPlugin` / `MinimalPlugins`.
//! - [`TempAssetDir`] creates a process-unique folder under `CARGO_TARGET_TMPDIR` and removes it on
//!   drop.
//!
//! # Constraints & Why `#[allow(dead_code)]` Is Present
//!
//! Cargo compiles each `tests/*.rs` file as an independent test crate. Helpers exercised by
//! `kratu_e2e` (such as [`TempAssetDir`] and [`TestApp::with_asset_dir`]) are not called by
//! `helper_dll_e2e`, and vice versa. Allowing `dead_code` at the module root keeps both test
//! binaries warning-free under `-D warnings` without duplicating code.
//!
//! # Outcomes
//!
//! Tests drive frames (`update`, `run_fixed`, `run_flush`) and assert on spawned entities,
//! `Transform`, `SurfaceParams`, and `ShaderUniforms` in a few readable lines.
//!
//! # Examples
//!
//! ```rust,ignore
//! let mut app = TestApp::minimal();
//! app.update();
//! let hero = app.expect_entity("hero_cube");
//! assert_approx_f32(app.translation(hero).y, 1.35, "hero height");
//! ```
#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::Duration;

use bevy::MinimalPlugins;
use bevy::asset::AssetPlugin;
use bevy::math::Vec3;
use bevy::prelude::{App, Entity, FixedUpdate, Name, Transform, TransformPlugin, World};
use bevy::state::app::StatesPlugin;
use bevy::time::TimeUpdateStrategy;
use kalpa_runtime::{EntityName, KalpaPlugin, ModLifecycleFlush, ShaderUniforms, SurfaceParams};

/// RAII temporary directory scoped to a single integration test under `CARGO_TARGET_TMPDIR`.
///
/// The directory is recreated cleanly on construction and deleted automatically on [`Drop`],
/// preventing cross-test asset pollution even if an assertion panics.
pub(crate) struct TempAssetDir {
    path: PathBuf,
}

impl TempAssetDir {
    /// Creates an empty temporary directory tagged with `tag` and the current process ID.
    pub(crate) fn new(tag: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let dir = base.join(format!("kalpa_e2e_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test asset dir");
        Self { path: dir }
    }

    /// Returns the root filesystem path of this temporary asset directory.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Writes `contents` to `rel_path` inside this temporary directory and returns the full path.
    pub(crate) fn write(&self, rel_path: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let full = self.path.join(rel_path);
        std::fs::write(&full, contents).expect("write test asset file");
        full
    }
}

impl Drop for TempAssetDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Reusable headless Bevy [`App`] driver configured with [`KalpaPlugin`].
///
/// Encapsulates schedule stepping (`update`, `run_fixed`, `run_flush`) and entity lookups by
/// either Kalpa's POD [`EntityName`] or Bevy's [`Name`] component.
pub(crate) struct TestApp {
    app: App,
}

impl TestApp {
    /// Creates a minimal headless [`App`] with only [`StatesPlugin`] and [`KalpaPlugin`].
    ///
    /// Used by `.cdylib` E2E tests that drive schedules directly without Bevy's time/task plugins.
    pub(crate) fn bare() -> Self {
        let mut app = App::new();
        app.add_plugins((StatesPlugin, KalpaPlugin::default()));
        Self { app }
    }

    /// Creates a headless [`App`] with [`MinimalPlugins`], [`StatesPlugin`], and [`KalpaPlugin`].
    ///
    /// Uses [`TimeUpdateStrategy::ManualDuration`] (`0`) so wall-clock JIT compilation time
    /// between `app.update()` calls never triggers extra `FixedMain` steps behind tests that
    /// drive `FixedUpdate` explicitly via [`Self::run_fixed`].
    pub(crate) fn minimal() -> Self {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            StatesPlugin,
            KalpaPlugin::default(),
        ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        Self { app }
    }

    /// Creates a headless [`App`] with Bevy's [`AssetPlugin`] rooted at `asset_dir`, enabling live
    /// `.kratu` and `.blob` loading via `AssetServer`.
    pub(crate) fn with_asset_dir(asset_dir: &Path) -> Self {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            AssetPlugin {
                file_path: asset_dir.to_string_lossy().into_owned(),
                ..Default::default()
            },
            StatesPlugin,
            KalpaPlugin::default(),
        ));
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        Self { app }
    }

    /// Borrows the underlying Bevy [`App`].
    pub(crate) fn app(&self) -> &App {
        &self.app
    }

    /// Mutably borrows the underlying Bevy [`App`].
    pub(crate) fn app_mut(&mut self) -> &mut App {
        &mut self.app
    }

    /// Borrows the underlying Bevy [`World`].
    pub(crate) fn world(&self) -> &World {
        self.app.world()
    }

    /// Mutably borrows the underlying Bevy [`World`].
    pub(crate) fn world_mut(&mut self) -> &mut World {
        self.app.world_mut()
    }

    /// Runs one complete Bevy frame (`Main` schedule, including `ModLifecycleFlush` after `Last`).
    pub(crate) fn update(&mut self) {
        self.app.update();
    }

    /// Runs Bevy's [`FixedUpdate`] schedule directly once.
    pub(crate) fn run_fixed(&mut self) {
        self.app.world_mut().run_schedule(FixedUpdate);
    }

    /// Runs Kalpa's [`ModLifecycleFlush`] safe-point schedule directly once.
    pub(crate) fn run_flush(&mut self) {
        self.app.world_mut().run_schedule(ModLifecycleFlush);
    }

    /// Finds the first entity whose [`EntityName`] or [`Name`] matches `target`.
    pub(crate) fn find_entity(&mut self, target: &str) -> Option<Entity> {
        let world = self.app.world_mut();
        let mut q = world.query::<(Entity, Option<&EntityName>, Option<&Name>)>();
        q.iter(world)
            .find_map(|(entity, en, bn)| matches_entity_name(en, bn, target).then_some(entity))
    }

    /// Finds the first entity matching `target` or panics with a diagnostic message.
    pub(crate) fn expect_entity(&mut self, target: &str) -> Entity {
        self.find_entity(target)
            .unwrap_or_else(|| panic!("expected entity named `{target}`"))
    }

    /// Counts all entities whose [`EntityName`] or [`Name`] matches `target`.
    pub(crate) fn count_named(&mut self, target: &str) -> usize {
        let world = self.app.world_mut();
        let mut q = world.query::<(Option<&EntityName>, Option<&Name>)>();
        q.iter(world)
            .filter(|(en, bn)| matches_entity_name(*en, *bn, target))
            .count()
    }

    /// Finds the first named entity carrying [`SurfaceParams`] (and optional [`ShaderUniforms`]).
    pub(crate) fn find_surface(
        &mut self,
        target: &str,
    ) -> Option<(Entity, SurfaceParams, Option<ShaderUniforms>)> {
        let world = self.app.world_mut();
        let mut q = world.query::<(
            Entity,
            Option<&EntityName>,
            Option<&Name>,
            &SurfaceParams,
            Option<&ShaderUniforms>,
        )>();
        q.iter(world).find_map(|(entity, en, bn, surf, uni)| {
            matches_entity_name(en, bn, target).then_some((entity, *surf, uni.copied()))
        })
    }

    /// Returns the current [`Transform::translation`] of `entity`, panicking if absent.
    pub(crate) fn translation(&self, entity: Entity) -> Vec3 {
        self.app
            .world()
            .get::<Transform>(entity)
            .expect("entity missing Transform")
            .translation
    }
}

/// Returns `true` when either Kalpa's POD [`EntityName`] or Bevy's [`Name`] equals `target`.
fn matches_entity_name(en: Option<&EntityName>, bn: Option<&Name>, target: &str) -> bool {
    en.is_some_and(|n| n.0.as_str() == target) || bn.is_some_and(|n| n.as_str() == target)
}

/// Asserts that `actual` is within `1e-6` of `expected` with a descriptive failure message.
pub(crate) fn assert_approx_f32(actual: f32, expected: f32, context: &str) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "{context}: expected {expected}, got {actual}"
    );
}
