//! Bevy asset loaders for `.kratu` scripts ([`KalpaModuleAsset`] with `use` DAG cascade) and raw
//! binary payloads ([`BlobAsset`]), processed atomically at `ModLifecycleFlush`.
//!
//! # Intent
//!
//! Integrate `.kratu` scripts into Bevy's native `AssetServer` hot-reload pipeline so editing any
//! script on disk automatically recompiles and swaps that module **and all transitive `use`
//! dependents** in topological order—while never breaking the running game on syntax, semantic, or
//! runtime schema errors.
//!
//! # How It Delivers
//!
//! ```text
//! Disk edit (.kratu)
//!   │
//!   ▼ (Bevy AssetServer background I/O thread: KalpaModuleLoader::load)
//! Read UTF-8 ──► UseScanner extracts top-level `use <path>;` imports
//!            ──► Resolves relative & flat `<leaf>.kratu` handles via LoadContext::load
//!            ──► Emits AssetEvent::{Added, Modified, LoadedWithDependencies, Removed}
//!   │
//!   ▼ (Main thread, safe-point ModLifecycleFlush, after run_mod_lifecycle_flush)
//! process_kratu_asset_events
//!   ├─ 1. Drain PendingKratuReloads + AssetEvent cursor (Added/Modified vs Removed)
//!   ├─ 2. Unload any removed assets and drop their last-known-good (LKG) sources
//!   ├─ 3. Expand dirty closure transitively:
//!   │       • Pull in unloaded upstream dependencies (so newly-added dependents compile cleanly)
//!   │       • Pull in all reverse dependents (any loaded module whose `use` chain reaches dirty)
//!   ├─ 4. Cycle-safe DFS topological sort (dependencies compiled & loaded BEFORE dependents)
//!   └─ 5. Atomic Compile-Before-Swap Cascade (when built with `--features kratu-jit`):
//!           Step 1 (Compile All) — Parse, analyze, and JIT-compile every module first:
//!             └─ Any error? Log diagnostics, free all newly-compiled JITModules, KEEP LKG!
//!           Step 2 (Atomic Commit) — Load every module under a deferred `Startup` batch:
//!             begin_startup_batch() -> load_compiled_kratu() in topological order
//!             ├─ All succeed? Save new LKG snapshots -> commit_startup_batch()
//!             └─ Any fails (e.g. SchemaMismatch mid-batch)?
//!                  discard_startup_batch() -> free uncommitted JITModules ->
//!                  rollback_cascade_commits() in reverse order (restore LKG or unload new mods)
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - `process_kratu_asset_events` runs in `ModLifecycleFlush` strictly `.after(run_mod_lifecycle_flush)`.
//! - Because newly-added modules' `Startup` systems are deferred behind `begin_startup_batch()`
//!   until the atomic commit step loads every module in the topological batch, a mid-batch
//!   `SchemaMismatch` never leaks half-initialized entities into `World`.
//! - Cyclic `use` edges (`A -> B -> A`) are broken cleanly during DFS using `VisitState::Visiting`.
//!
//! # Outcomes
//!
//! - Valid edits cascade cleanly in dependency order; unchanged topologies swap function pointers
//!   in-place.
//! - Failed edits log rendered diagnostics via `tracing::error!(target: "kalpa::kratu", ...)` and
//!   leave all last-known-good modules running untouched.
//!
//! # Examples
//!
//! Loading a `.kratu` entry script via Bevy's `AssetServer`:
//!
//! ```rust,ignore
//! fn setup(asset_server: Res<AssetServer>, mut keep: Local<Option<Handle<KalpaModuleAsset>>>) {
//!     *keep = Some(asset_server.load::<KalpaModuleAsset>("scripts/features/01_ecs_queries.kratu"));
//! }
//! ```
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use bevy::asset::io::Reader;
use bevy::asset::{
    Asset, AssetApp, AssetEvent, AssetId, AssetLoader, AssetServer, Handle, LoadContext,
};
use bevy::ecs::message::{MessageCursor, Messages};
#[cfg(feature = "kratu-jit")]
use bevy::platform::time::Instant;
use bevy::prelude::{App, Assets, IntoScheduleConfigs, Local, Resource, World};
use bevy::reflect::TypePath;

use crate::ffi::run_mod_lifecycle_flush;
#[cfg(feature = "kratu-jit")]
use crate::ffi::{
    apply_mir_ui_labels, begin_startup_batch, build_host_schema, commit_startup_batch,
    discard_startup_batch, extract_mir_ui_labels,
};
#[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
use crate::ffi::{discard_compiled_kratu, host_api_syms_for_world};
use crate::trust::{DetachedSigMap, sidecar_sig_path};
#[cfg(feature = "kratu-jit")]
use crate::trust::{current_trust_mode, verify_kratu_source, with_verified_load_token};
#[cfg(feature = "kratu-jit")]
use crate::types::{DEFAULT_MOD_HEAP_LIMIT, KratuModuleDiagnostic, TrustMode};
use crate::types::{KalpaWorldExt, KratuAssetStatus, ModId, ModLifecycleFlush};

/// Loaded Kratu source module asset (`.kratu`) with resolved `use` dependency handles.
#[derive(Asset, TypePath, Debug, Clone)]
pub struct KalpaModuleAsset {
    /// Canonical Bevy asset path (e.g. `"scripts/features/01_ecs_queries.kratu"`).
    pub path: String,
    /// Raw UTF-8 Kratu source text.
    pub source: String,
    /// Declared top-level `use <path>;` module imports discovered at load time.
    pub imports: Vec<String>,
    /// Native Bevy `AssetServer` dependency handles for resolved imported `.kratu` modules.
    pub dependencies: Vec<Handle<KalpaModuleAsset>>,
}

/// Raw binary asset payload (`.bin`, `.blob`).
#[derive(Asset, TypePath, Debug, Clone, PartialEq, Eq)]
pub struct BlobAsset {
    /// Raw byte contents loaded from disk.
    pub bytes: Vec<u8>,
}

/// Errors produced while reading or decoding [`KalpaModuleAsset`] or [`BlobAsset`].
#[derive(thiserror::Error, Debug)]
pub enum KalpaAssetError {
    /// Underlying asset reader I/O failure.
    #[error("asset I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// `.kratu` source file was not valid UTF-8.
    #[error("invalid UTF-8 in `.kratu` asset: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
}

/// Bevy [`AssetLoader`] for `.bin` and `.blob` raw byte assets.
#[derive(Default, TypePath)]
pub struct BlobAssetLoader;

impl AssetLoader for BlobAssetLoader {
    type Asset = BlobAsset;
    type Settings = ();
    type Error = KalpaAssetError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(BlobAsset { bytes })
    }

    fn extensions(&self) -> &[&str] {
        &["bin", "blob"]
    }
}

/// Bevy [`AssetLoader`] for `.kratu` scripts, discovering `use` edges for DAG cascade reloads.
#[derive(Default, TypePath)]
pub struct KalpaModuleLoader {
    detached_sigs: DetachedSigMap,
}

impl AssetLoader for KalpaModuleLoader {
    type Asset = KalpaModuleAsset;
    type Settings = ();
    type Error = KalpaAssetError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        let source = String::from_utf8(bytes)?;

        let sig_path = sidecar_sig_path(load_context.path().path());
        let detached_sig = load_context.read_asset_bytes(sig_path).await.ok();
        self.detached_sigs
            .set(&load_context.path().to_string(), detached_sig);

        #[cfg(feature = "kratu-jit")]
        {
            // Exercise `kratu::parse` on load; syntax errors are intentionally deferred to
            // `ModLifecycleFlush` so `diag.render()` logs cleanly and LKG stays intact.
            let _ = kratu::parse(&source);
        }

        let imports = extract_use_imports(&source);
        let base_path = load_context.path().path().to_path_buf();
        let parent_dir = base_path.parent();

        let mut dependencies = Vec::new();
        for imp in &imports {
            if let Some(dep_path) = resolve_import_path(load_context, parent_dir, imp).await {
                dependencies.push(load_context.load::<KalpaModuleAsset>(dep_path));
            }
        }

        Ok(KalpaModuleAsset {
            path: load_context.path().to_string(),
            source,
            imports,
            dependencies,
        })
    }

    fn extensions(&self) -> &[&str] {
        &["kratu"]
    }
}

/// Probes candidate relative paths for a `use` import and returns the first readable asset path.
async fn resolve_import_path(
    load_context: &mut LoadContext<'_>,
    parent_dir: Option<&Path>,
    import_path: &str,
) -> Option<PathBuf> {
    for cand in import_asset_candidates(parent_dir, import_path) {
        if load_context.read_asset_bytes(cand.clone()).await.is_ok() {
            return Some(cand);
        }
    }
    None
}

/// Tracks active [`ModId`]s and last-known-good source snapshots for asset-backed `.kratu` modules.
#[derive(Resource, Default, Debug)]
pub struct KratuAssetRegistry {
    loaded: HashMap<AssetId<KalpaModuleAsset>, ModId>,
    last_good_sources: HashMap<AssetId<KalpaModuleAsset>, (String, String)>,
    last_good_sigs: HashMap<AssetId<KalpaModuleAsset>, Option<Vec<u8>>>,
    statuses: HashMap<AssetId<KalpaModuleAsset>, (String, KratuAssetStatus)>,
}

impl KratuAssetRegistry {
    /// Returns the active [`ModId`] associated with `id`, if loaded.
    pub fn mod_id_for(&self, id: AssetId<KalpaModuleAsset>) -> Option<ModId> {
        self.loaded.get(&id).copied()
    }

    /// Iterates over `(asset_id, path, status)` for all tracked `.kratu` modules.
    pub fn statuses(
        &self,
    ) -> impl Iterator<Item = (AssetId<KalpaModuleAsset>, &str, &KratuAssetStatus)> {
        self.statuses
            .iter()
            .map(|(&id, (path, status))| (id, path.as_str(), status))
    }

    /// Returns `true` when any tracked `.kratu` module has a failed latest compile/load.
    pub fn has_lkg_failure(&self) -> bool {
        self.statuses
            .values()
            .any(|(_, s)| matches!(s, KratuAssetStatus::Failed { .. }))
    }

    /// Number of currently active asset-backed Kratu modules.
    pub fn len(&self) -> usize {
        self.loaded.len()
    }

    /// Returns `true` when no asset-backed Kratu modules are active.
    pub fn is_empty(&self) -> bool {
        self.loaded.is_empty()
    }
}

/// Queued [`KalpaModuleAsset`] IDs awaiting topological compile+swap at [`ModLifecycleFlush`].
#[derive(Resource, Default, Debug)]
pub struct PendingKratuReloads {
    dirty: HashSet<AssetId<KalpaModuleAsset>>,
    removed: HashSet<AssetId<KalpaModuleAsset>>,
}

impl PendingKratuReloads {
    /// Marks `id` for topological recompile/reload at the next [`ModLifecycleFlush`].
    pub fn mark_dirty(&mut self, id: AssetId<KalpaModuleAsset>) {
        self.dirty.insert(id);
    }
}

/// Registers [`KalpaModuleAsset`], [`BlobAsset`], loaders, and `ModLifecycleFlush` reload handling
/// when Bevy's [`AssetServer`] is present in `app`.
pub(crate) fn register_kalpa_assets(app: &mut App) {
    if !app.world().contains_resource::<AssetServer>() {
        return;
    }
    let detached_sigs = DetachedSigMap::default();
    app.init_asset::<KalpaModuleAsset>()
        .init_asset::<BlobAsset>()
        .insert_resource(detached_sigs.clone())
        .register_asset_loader(KalpaModuleLoader { detached_sigs })
        .init_asset_loader::<BlobAssetLoader>()
        .init_resource::<KratuAssetRegistry>()
        .init_resource::<PendingKratuReloads>()
        .add_systems(
            ModLifecycleFlush,
            process_kratu_asset_events.after(run_mod_lifecycle_flush),
        );
}

/// Marks all currently loaded [`KalpaModuleAsset`]s dirty and unloads active asset modules
/// so the next [`ModLifecycleFlush`] performs a clean recompile and re-initialization.
pub fn reload_kratu_assets(world: &mut World) {
    let ids: Vec<AssetId<KalpaModuleAsset>> = world
        .get_resource::<Assets<KalpaModuleAsset>>()
        .map(|assets| assets.ids().collect())
        .unwrap_or_default();
    let old_mods: Vec<ModId> = world
        .get_resource_mut::<KratuAssetRegistry>()
        .map(|mut reg| {
            reg.last_good_sources.clear();
            reg.last_good_sigs.clear();
            reg.statuses.clear();
            reg.loaded.drain().map(|(_, m)| m).collect()
        })
        .unwrap_or_default();
    for mod_id in old_mods {
        let _ = world.unload_mod(mod_id);
    }
    if let Some(mut pending) = world.get_resource_mut::<PendingKratuReloads>() {
        pending.dirty.extend(ids);
    }
}

/// Unloads every asset-backed Kratu module, clears [`KratuAssetRegistry`] snapshots, and
/// discards queued [`PendingKratuReloads`] (used before clean cartridge switches).
pub fn unload_kratu_assets(world: &mut World) {
    let old_mods: Vec<ModId> = world
        .get_resource_mut::<KratuAssetRegistry>()
        .map(|mut reg| {
            reg.last_good_sources.clear();
            reg.last_good_sigs.clear();
            reg.statuses.clear();
            reg.loaded.drain().map(|(_, m)| m).collect()
        })
        .unwrap_or_default();
    for mod_id in old_mods {
        let _ = world.unload_mod(mod_id);
    }
    if let Some(mut pending) = world.get_resource_mut::<PendingKratuReloads>() {
        pending.dirty.clear();
        pending.removed.clear();
    }
}

/// Collected dirty and removed asset sets drained at the start of a [`ModLifecycleFlush`] pass.
#[derive(Default)]
struct AssetChangeBatch {
    dirty: HashSet<AssetId<KalpaModuleAsset>>,
    removed: HashSet<AssetId<KalpaModuleAsset>>,
}

/// Drains [`PendingKratuReloads`] and any newly-arrived `AssetEvent<KalpaModuleAsset>` messages.
fn drain_asset_changes(
    world: &mut World,
    cursor: &mut MessageCursor<AssetEvent<KalpaModuleAsset>>,
) -> AssetChangeBatch {
    let mut batch = world
        .get_resource_mut::<PendingKratuReloads>()
        .map(|mut pending| AssetChangeBatch {
            dirty: core::mem::take(&mut pending.dirty),
            removed: core::mem::take(&mut pending.removed),
        })
        .unwrap_or_default();

    if let Some(events) = world.get_resource::<Messages<AssetEvent<KalpaModuleAsset>>>() {
        for ev in cursor.read(events) {
            match *ev {
                AssetEvent::Added { id }
                | AssetEvent::Modified { id }
                | AssetEvent::LoadedWithDependencies { id } => {
                    batch.removed.remove(&id);
                    batch.dirty.insert(id);
                }
                AssetEvent::Removed { id } => {
                    batch.dirty.remove(&id);
                    batch.removed.insert(id);
                }
                AssetEvent::Unused { .. } => {}
            }
        }
    }

    batch
}

/// Unloads runtime modules whose backing [`KalpaModuleAsset`] was removed.
fn unload_removed_assets(world: &mut World, removed: HashSet<AssetId<KalpaModuleAsset>>) {
    for id in removed {
        let mod_id = world
            .get_resource_mut::<KratuAssetRegistry>()
            .and_then(|mut reg| {
                reg.last_good_sources.remove(&id);
                reg.last_good_sigs.remove(&id);
                reg.statuses.remove(&id);
                reg.loaded.remove(&id)
            });
        if let Some(mid) = mod_id {
            let _ = world.unload_mod(mid);
        }
    }
}

/// Safe-point system running in [`ModLifecycleFlush`] to process `.kratu` asset additions,
/// modifications (with `use` DAG cascade), and removals.
fn process_kratu_asset_events(
    world: &mut World,
    mut cursor: Local<MessageCursor<AssetEvent<KalpaModuleAsset>>>,
) {
    #[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
    enqueue_wasm_hot_patches(world);

    let batch = drain_asset_changes(world, &mut cursor);
    unload_removed_assets(world, batch.removed);

    if batch.dirty.is_empty() {
        return;
    }

    let ordered = collect_dirty_topo_order(world, &batch.dirty);
    if ordered.is_empty() {
        return;
    }

    #[cfg(feature = "kratu-jit")]
    compile_and_commit_cascade(world, &ordered);

    #[cfg(not(feature = "kratu-jit"))]
    {
        let _ = ordered;
        tracing::warn!(
            target: "kalpa::kratu",
            "KalpaModuleAsset loaded/modified, but `kalpa_runtime` was built without `kratu-jit`"
        );
    }
}

/// Holds strong handles for newly-injected WASM hot-patch modules so Bevy's asset store keeps them alive.
#[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
#[derive(Resource, Default)]
struct WasmHotPatchHandles(Vec<Handle<KalpaModuleAsset>>);

/// Applies pending browser JS live hot-patches into `Assets<KalpaModuleAsset>` + `PendingKratuReloads`.
#[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
fn enqueue_wasm_hot_patches(world: &mut World) {
    let patches = crate::ffi::drain_wasm_hot_patches();
    if patches.is_empty() {
        return;
    }
    let mut dirty_ids = Vec::with_capacity(patches.len());
    let mut new_handles = Vec::new();
    world.resource_scope(
        |world, mut assets: bevy::prelude::Mut<Assets<KalpaModuleAsset>>| {
            let asset_server = world.get_resource::<AssetServer>().cloned();
            for (path, source) in patches {
                let imports = extract_use_imports(&source);
                let existing = assets
                    .iter()
                    .find(|(_, a)| a.path == path || a.path.ends_with(&path))
                    .map(|(id, _)| id);
                if let Some(id) = existing {
                    if let Some(mut asset) = assets.get_mut(id) {
                        asset.source = source;
                        asset.imports = imports;
                    }
                    dirty_ids.push(id);
                } else {
                    let mut deps = Vec::new();
                    if let Some(ref server) = asset_server {
                        let parent = Path::new(&path).parent();
                        for imp in &imports {
                            if let Some(cand) =
                                import_asset_candidates(parent, imp).into_iter().next()
                            {
                                deps.push(server.load::<KalpaModuleAsset>(cand));
                            }
                        }
                    }
                    let handle = assets.add(KalpaModuleAsset {
                        path,
                        source,
                        imports,
                        dependencies: deps,
                    });
                    dirty_ids.push(handle.id());
                    new_handles.push(handle);
                }
            }
        },
    );
    if !new_handles.is_empty() {
        let mut store = world.get_resource_or_init::<WasmHotPatchHandles>();
        store.0.extend(new_handles);
    }
    if let Some(mut pending) = world.get_resource_mut::<PendingKratuReloads>() {
        pending.dirty.extend(dirty_ids);
    }
}

/// DFS node color for cycle-safe topological ordering.
#[derive(Copy, Clone, PartialEq, Eq)]
enum VisitState {
    /// Currently on the active recursion stack (re-encountering signals a `use` cycle).
    Visiting,
    /// All transitive dependencies have been emitted to the output list.
    Visited,
}

/// Expands `initial_dirty` transitively to unloaded upstream dependencies and reverse dependents,
/// then returns the resulting set in topological order (dependencies before dependents).
fn collect_dirty_topo_order(
    world: &World,
    initial_dirty: &HashSet<AssetId<KalpaModuleAsset>>,
) -> Vec<AssetId<KalpaModuleAsset>> {
    let Some(assets) = world.get_resource::<Assets<KalpaModuleAsset>>() else {
        return Vec::new();
    };
    let registry = world.get_resource::<KratuAssetRegistry>();
    let dirty = expand_dirty_closure(assets, registry, initial_dirty);
    topo_sort_dirty(assets, &dirty)
}

/// Computes the fixed-point closure of `initial_dirty`:
/// - Forward edge: any dependency not yet loaded in [`KratuAssetRegistry`] must load first.
/// - Reverse edge: any loaded asset whose `use` list reaches a dirty asset must reload too.
fn expand_dirty_closure(
    assets: &Assets<KalpaModuleAsset>,
    registry: Option<&KratuAssetRegistry>,
    initial_dirty: &HashSet<AssetId<KalpaModuleAsset>>,
) -> HashSet<AssetId<KalpaModuleAsset>> {
    let mut dirty = initial_dirty.clone();
    loop {
        let mut added = false;

        // Forward: pull in unloaded upstream dependencies so dependents never load against a gap.
        let snapshot: Vec<AssetId<KalpaModuleAsset>> = dirty.iter().copied().collect();
        for id in snapshot {
            if let Some(asset) = assets.get(id) {
                for dep in &asset.dependencies {
                    let dep_id = dep.id();
                    let dep_unloaded = registry.is_none_or(|reg| reg.mod_id_for(dep_id).is_none());
                    if dep_unloaded && assets.get(dep_id).is_some() && dirty.insert(dep_id) {
                        added = true;
                    }
                }
            }
        }

        // Reverse: cascade changes from any dirty dependency to all assets importing it.
        for (id, asset) in assets.iter() {
            if !dirty.contains(&id)
                && asset
                    .dependencies
                    .iter()
                    .any(|dep| dirty.contains(&dep.id()))
            {
                dirty.insert(id);
                added = true;
            }
        }

        if !added {
            return dirty;
        }
    }
}

/// Sorts `dirty` assets deterministically so every dependency precedes its dependents.
///
/// Cycles (`A -> B -> A`) are broken cleanly without infinite recursion by skipping back-edges
/// targeting nodes currently in [`VisitState::Visiting`].
fn topo_sort_dirty(
    assets: &Assets<KalpaModuleAsset>,
    dirty: &HashSet<AssetId<KalpaModuleAsset>>,
) -> Vec<AssetId<KalpaModuleAsset>> {
    let mut sorted_ids: Vec<AssetId<KalpaModuleAsset>> = dirty.iter().copied().collect();
    sorted_ids.sort_by(|a, b| {
        let path_a = assets.get(*a).map_or("", |asset| asset.path.as_str());
        let path_b = assets.get(*b).map_or("", |asset| asset.path.as_str());
        path_a.cmp(path_b)
    });

    let mut marks = HashMap::with_capacity(sorted_ids.len());
    let mut ordered = Vec::with_capacity(sorted_ids.len());
    for id in sorted_ids {
        topo_visit(id, assets, dirty, &mut marks, &mut ordered);
    }
    ordered
}

/// Post-order DFS helper emitting dependencies before `id`.
fn topo_visit(
    id: AssetId<KalpaModuleAsset>,
    assets: &Assets<KalpaModuleAsset>,
    dirty: &HashSet<AssetId<KalpaModuleAsset>>,
    marks: &mut HashMap<AssetId<KalpaModuleAsset>, VisitState>,
    out: &mut Vec<AssetId<KalpaModuleAsset>>,
) {
    match marks.get(&id) {
        Some(VisitState::Visited) => return,
        Some(VisitState::Visiting) => {
            if let Some(asset) = assets.get(id) {
                tracing::warn!(
                    target: "kalpa::kratu",
                    path = %asset.path,
                    "Circular `use` dependency detected during Kratu cascade; breaking cycle"
                );
            }
            return;
        }
        None => {}
    }

    marks.insert(id, VisitState::Visiting);
    if let Some(asset) = assets.get(id) {
        for dep in &asset.dependencies {
            let dep_id = dep.id();
            if dirty.contains(&dep_id) {
                topo_visit(dep_id, assets, dirty, marks, out);
            }
        }
    }
    marks.insert(id, VisitState::Visited);
    if assets.get(id).is_some() {
        out.push(id);
    }
}

/// Immutable source snapshot captured before entering the JIT compile-all step.
#[cfg(feature = "kratu-jit")]
struct ModuleSnapshot {
    id: AssetId<KalpaModuleAsset>,
    path: String,
    source: String,
    detached_sig: Option<Vec<u8>>,
}

/// Target-appropriate compiled Kratu artifact (`CompiledKratuModule` on native, `CompiledKratuWasm` on `wasm32`).
#[cfg(all(feature = "kratu-jit", not(target_arch = "wasm32")))]
type CompiledKratuArtifact = kratu::CompiledKratuModule;
#[cfg(all(feature = "kratu-jit", target_arch = "wasm32"))]
type CompiledKratuArtifact = kratu::CompiledKratuWasm;

#[cfg(feature = "kratu-jit")]
fn discard_artifact(artifact: CompiledKratuArtifact) {
    #[cfg(not(target_arch = "wasm32"))]
    discard_compiled_kratu(artifact);
    #[cfg(target_arch = "wasm32")]
    drop(artifact);
}

/// Ready-to-commit compiled module paired with its source snapshot, MIR UI labels, and compile timing.
#[cfg(feature = "kratu-jit")]
struct CompiledModuleEntry {
    snapshot: ModuleSnapshot,
    compiled: CompiledKratuArtifact,
    compile_ms: f64,
    state_labels: Vec<(String, Vec<String>)>,
    enum_labels: Vec<(u64, Vec<String>)>,
}

/// Structured compile failure returned from Step 1 before mutating world state.
#[cfg(feature = "kratu-jit")]
struct CompileFailure {
    id: AssetId<KalpaModuleAsset>,
    path: String,
    diagnostics: Vec<KratuModuleDiagnostic>,
}

/// Record of a module committed during the atomic commit step so it can be rolled back if a
/// downstream module fails.
#[cfg(feature = "kratu-jit")]
struct CommittedModule {
    id: AssetId<KalpaModuleAsset>,
    mod_id: ModId,
}

/// Converts a UTF-8 byte offset inside `source` to 1-based `(line, col)` without panicking.
#[cfg(feature = "kratu-jit")]
fn byte_offset_to_line_col(source: &str, byte_off: usize) -> (u32, u32) {
    let mut clamped = byte_off.min(source.len());
    while clamped > 0 && !source.is_char_boundary(clamped) {
        clamped -= 1;
    }
    let prefix = &source[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() as u32 + 1;
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    let col = prefix[line_start..].chars().count() as u32 + 1;
    (line, col)
}

/// Maps `kratu::Diagnostic` items to [`KratuModuleDiagnostic`] records with 1-based `(line, col)`.
#[cfg(feature = "kratu-jit")]
fn collect_kratu_diags(
    path: &str,
    source: &str,
    diags: &[kratu::Diagnostic],
) -> Vec<KratuModuleDiagnostic> {
    diags
        .iter()
        .map(|d| {
            let (line, col) = byte_offset_to_line_col(source, d.span.start);
            KratuModuleDiagnostic {
                path: path.to_owned(),
                message: d.message.clone(),
                line: Some(line),
                col: Some(col),
            }
        })
        .collect()
}

/// Records a [`KratuAssetStatus::Failed`] entry in [`KratuAssetRegistry`], preserving whether an LKG
/// snapshot is currently active for `id`.
#[cfg(feature = "kratu-jit")]
fn record_asset_failure(
    world: &mut World,
    id: AssetId<KalpaModuleAsset>,
    path: String,
    diagnostics: Vec<KratuModuleDiagnostic>,
) {
    if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
        let lkg_active = reg.loaded.contains_key(&id);
        reg.statuses.insert(
            id,
            (
                path,
                KratuAssetStatus::Failed {
                    lkg_active,
                    diagnostics,
                },
            ),
        );
    }
}

/// Executes the two-step atomic cascade reload (Step 1: compile all, Step 2: commit or roll back).
#[cfg(feature = "kratu-jit")]
fn compile_and_commit_cascade(world: &mut World, ordered: &[AssetId<KalpaModuleAsset>]) {
    let snapshots = snapshot_ordered_assets(world, ordered);
    if snapshots.is_empty() {
        return;
    }

    let trust_mode = current_trust_mode(world);
    let schema = build_host_schema(world);
    #[cfg(not(target_arch = "wasm32"))]
    let syms = host_api_syms_for_world(world);
    #[cfg(target_arch = "wasm32")]
    let syms: Vec<(&'static str, *const u8)> = Vec::new();
    let compiled_batch = match compile_cascade_batch(snapshots, &trust_mode, &schema, &syms) {
        Ok(batch) => batch,
        Err(failure) => {
            record_asset_failure(world, failure.id, failure.path, failure.diagnostics);
            return;
        }
    };

    commit_cascade_batch(world, compiled_batch);
}

/// Clones `(id, path, source, detached_sig)` snapshots for all still-present assets in topological order.
#[cfg(feature = "kratu-jit")]
fn snapshot_ordered_assets(
    world: &World,
    ordered: &[AssetId<KalpaModuleAsset>],
) -> Vec<ModuleSnapshot> {
    let Some(assets) = world.get_resource::<Assets<KalpaModuleAsset>>() else {
        return Vec::new();
    };
    let sigs = world.get_resource::<DetachedSigMap>();
    ordered
        .iter()
        .filter_map(|&id| {
            assets.get(id).map(|asset| ModuleSnapshot {
                id,
                path: asset.path.clone(),
                source: asset.source.clone(),
                detached_sig: sigs.and_then(|m| m.get(&asset.path)),
            })
        })
        .collect()
}

/// Verifies signature (under `trust_mode`), parses, analyzes, and JIT-compiles a single `.kratu` snapshot.
#[cfg(feature = "kratu-jit")]
fn compile_single_module(
    snapshot: ModuleSnapshot,
    trust_mode: &TrustMode,
    schema: &kratu::HostSchema,
    syms: &[(&'static str, *const u8)],
) -> Result<CompiledModuleEntry, CompileFailure> {
    let t0 = Instant::now();
    let verified_source = match verify_kratu_source(
        trust_mode,
        &snapshot.source,
        snapshot.detached_sig.as_deref(),
        None,
    ) {
        Ok(src) => src,
        Err(err) => {
            tracing::error!(
                target: "kalpa::kratu",
                path = %snapshot.path,
                error = %err,
                "Kratu signature verification failed; preserving last-known-good module"
            );
            return Err(CompileFailure {
                id: snapshot.id,
                diagnostics: vec![KratuModuleDiagnostic {
                    path: snapshot.path.clone(),
                    message: err.to_string(),
                    line: None,
                    col: None,
                }],
                path: snapshot.path,
            });
        }
    };

    let parsed = kratu::parse(verified_source);
    if parsed
        .diagnostics
        .iter()
        .any(|d| d.severity == kratu::Severity::Error)
    {
        for diag in &parsed.diagnostics {
            tracing::error!(
                target: "kalpa::kratu",
                path = %snapshot.path,
                "{}",
                diag.render(&snapshot.path, verified_source)
            );
        }
        let diagnostics = collect_kratu_diags(&snapshot.path, verified_source, &parsed.diagnostics);
        return Err(CompileFailure {
            id: snapshot.id,
            path: snapshot.path,
            diagnostics,
        });
    }

    let mir = match kratu::analyze(&parsed, schema) {
        Ok(mir) => mir,
        Err(diags) => {
            for diag in &diags {
                tracing::error!(
                    target: "kalpa::kratu",
                    path = %snapshot.path,
                    "{}",
                    diag.render(&snapshot.path, verified_source)
                );
            }
            let diagnostics = collect_kratu_diags(&snapshot.path, verified_source, &diags);
            return Err(CompileFailure {
                id: snapshot.id,
                path: snapshot.path,
                diagnostics,
            });
        }
    };

    let (state_labels, enum_labels) = extract_mir_ui_labels(&mir);
    #[cfg(not(target_arch = "wasm32"))]
    let compile_res = kratu::compile_jit(&mir, syms);
    #[cfg(target_arch = "wasm32")]
    let compile_res = {
        let _ = syms;
        kratu::compile_wasm(&mir)
    };
    let compiled = match compile_res {
        Ok(compiled) => compiled,
        Err(err) => {
            tracing::error!(
                target: "kalpa::kratu",
                path = %snapshot.path,
                error = %err,
                "Kratu JIT compile failed; preserving last-known-good module"
            );
            return Err(CompileFailure {
                id: snapshot.id,
                diagnostics: vec![KratuModuleDiagnostic {
                    path: snapshot.path.clone(),
                    message: err.to_string(),
                    line: None,
                    col: None,
                }],
                path: snapshot.path,
            });
        }
    };

    Ok(CompiledModuleEntry {
        snapshot,
        compiled,
        compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        state_labels,
        enum_labels,
    })
}

/// Step 1 (Compile All): verifies and compiles every module in the DAG cascade before swapping any live module.
///
/// If any module fails signature check, parse, sema, or JIT compilation, every previously compiled `JITModule` in
/// this batch is immediately freed and `Err(failure)` is returned so the live world keeps its LKG modules.
#[cfg(feature = "kratu-jit")]
fn compile_cascade_batch(
    snapshots: Vec<ModuleSnapshot>,
    trust_mode: &TrustMode,
    schema: &kratu::HostSchema,
    syms: &[(&'static str, *const u8)],
) -> Result<Vec<CompiledModuleEntry>, CompileFailure> {
    let mut compiled_batch = Vec::with_capacity(snapshots.len());
    for snapshot in snapshots {
        match compile_single_module(snapshot, trust_mode, schema, syms) {
            Ok(entry) => compiled_batch.push(entry),
            Err(failure) => {
                for entry in compiled_batch {
                    discard_artifact(entry.compiled);
                }
                return Err(failure);
            }
        }
    }
    Ok(compiled_batch)
}

/// Step 2 (Atomic Commit): loads every compiled module in topological order under a deferred
/// `Startup` batch, rolling back all earlier commits atomically if any module fails validation.
#[cfg(feature = "kratu-jit")]
fn commit_cascade_batch(world: &mut World, compiled_batch: Vec<CompiledModuleEntry>) {
    let mut committed = Vec::with_capacity(compiled_batch.len());
    let mut pending_lkg = Vec::with_capacity(compiled_batch.len());
    let mut pending_labels = Vec::with_capacity(compiled_batch.len());
    let mut iter = compiled_batch.into_iter();

    // Defer newly-added modules' `Startup` systems until the entire cascade commits cleanly.
    begin_startup_batch(world);

    while let Some(entry) = iter.next() {
        let mod_name = entry.compiled.metadata.name.clone();
        let compile_ms = entry.compile_ms;
        let state_labels = entry.state_labels;
        let enum_labels = entry.enum_labels;
        let t_load = Instant::now();
        let load_res = with_verified_load_token(world, |w| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                w.load_compiled_kratu(entry.compiled, DEFAULT_MOD_HEAP_LIMIT)
            }
            #[cfg(target_arch = "wasm32")]
            {
                w.load_compiled_kratu_wasm(entry.compiled, DEFAULT_MOD_HEAP_LIMIT)
            }
        });
        match load_res {
            Ok(mod_id) => {
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
                    reg.loaded.insert(entry.snapshot.id, mod_id);
                    reg.statuses.insert(
                        entry.snapshot.id,
                        (
                            entry.snapshot.path.clone(),
                            KratuAssetStatus::Loaded { compile_ms, mod_id },
                        ),
                    );
                }
                tracing::info!(
                    target: "kalpa::kratu",
                    path = %entry.snapshot.path,
                    module = %mod_name,
                    mod_id = mod_id.0,
                    compile_ms = format_args!("{:.2}", compile_ms),
                    total_ms = format_args!("{:.2}", compile_ms + load_ms),
                    "Kratu module loaded/hot-reloaded"
                );
                committed.push(CommittedModule {
                    id: entry.snapshot.id,
                    mod_id,
                });
                pending_lkg.push(entry.snapshot);
                pending_labels.push((state_labels, enum_labels));
            }
            Err(err) => {
                tracing::error!(
                    target: "kalpa::kratu",
                    path = %entry.snapshot.path,
                    module = %mod_name,
                    error = %err,
                    "Kratu module load failed; rolling back cascade to last-known-good state"
                );
                // Discard deferred `Startup` runs and reset `defer_startup` before rolling back.
                discard_startup_batch(world);
                // Free every remaining uncommitted artifact before rolling back upstream modules.
                for remaining in iter {
                    discard_artifact(remaining.compiled);
                }
                rollback_cascade_commits(world, committed);
                record_asset_failure(
                    world,
                    entry.snapshot.id,
                    entry.snapshot.path.clone(),
                    vec![KratuModuleDiagnostic {
                        path: entry.snapshot.path,
                        message: err.to_string(),
                        line: None,
                        col: None,
                    }],
                );
                return;
            }
        }
    }

    if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
        for snap in pending_lkg {
            reg.last_good_sources
                .insert(snap.id, (snap.path, snap.source));
            reg.last_good_sigs.insert(snap.id, snap.detached_sig);
        }
    }
    for (state_labels, enum_labels) in pending_labels {
        apply_mir_ui_labels(world, &state_labels, &enum_labels);
    }
    commit_startup_batch(world);
}

/// Reverts previously committed modules in reverse topological order:
/// - Modules with a recorded last-known-good source are recompiled and restored in-place.
/// - Brand-new modules (no prior LKG) are unloaded cleanly.
#[cfg(feature = "kratu-jit")]
fn rollback_cascade_commits(world: &mut World, committed: Vec<CommittedModule>) {
    let trust_mode = current_trust_mode(world);
    let schema = build_host_schema(world);
    #[cfg(not(target_arch = "wasm32"))]
    let syms = host_api_syms_for_world(world);
    #[cfg(target_arch = "wasm32")]
    let syms: Vec<(&'static str, *const u8)> = Vec::new();
    for prev in committed.into_iter().rev() {
        let lkg = world.get_resource::<KratuAssetRegistry>().and_then(|reg| {
            reg.last_good_sources.get(&prev.id).map(|(p, s)| {
                (
                    p.clone(),
                    s.clone(),
                    reg.last_good_sigs.get(&prev.id).cloned().flatten(),
                )
            })
        });

        let Some((lkg_path, lkg_source, lkg_sig)) = lkg else {
            unload_and_forget(world, prev);
            continue;
        };

        let snap = ModuleSnapshot {
            id: prev.id,
            path: lkg_path.clone(),
            source: lkg_source,
            detached_sig: lkg_sig,
        };
        let Ok(entry) = compile_single_module(snap, &trust_mode, &schema, &syms) else {
            unload_and_forget(world, prev);
            continue;
        };
        let load_res = with_verified_load_token(world, |w| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                w.load_compiled_kratu(entry.compiled, DEFAULT_MOD_HEAP_LIMIT)
            }
            #[cfg(target_arch = "wasm32")]
            {
                w.load_compiled_kratu_wasm(entry.compiled, DEFAULT_MOD_HEAP_LIMIT)
            }
        });
        match load_res {
            Ok(restored_id) => {
                if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
                    reg.loaded.insert(prev.id, restored_id);
                }
            }
            Err(rb_err) => {
                tracing::error!(
                    target: "kalpa::kratu",
                    path = %lkg_path,
                    error = %rb_err,
                    "Failed to restore last-known-good module during cascade rollback; unloading"
                );
                unload_and_forget(world, prev);
            }
        }
    }
}

/// Unloads a module and removes its registry entry during rollback cleanup.
#[cfg(feature = "kratu-jit")]
fn unload_and_forget(world: &mut World, entry: CommittedModule) {
    let _ = world.unload_mod(entry.mod_id);
    if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
        reg.loaded.remove(&entry.id);
    }
}

/// Resolves candidate relative asset paths for a Kratu `use a::b::c;` import.
///
/// Prefers the nested directory layout (`<parent>/a/b/c.kratu`) and falls back to a sibling leaf
/// file (`<parent>/c.kratu`) for flat script directories.
fn import_asset_candidates(parent_dir: Option<&Path>, import_path: &str) -> Vec<PathBuf> {
    let parts: Vec<&str> = import_path.split("::").filter(|s| !s.is_empty()).collect();
    let Some((&leaf_stem, dirs)) = parts.split_last() else {
        return Vec::new();
    };

    let join_parent =
        |rel: PathBuf| parent_dir.map_or_else(|| rel.clone(), |parent| parent.join(&rel));

    let mut nested_rel = PathBuf::new();
    for dir in dirs {
        nested_rel.push(dir);
    }
    nested_rel.push(format!("{leaf_stem}.kratu"));

    let mut candidates = vec![join_parent(nested_rel)];
    if !dirs.is_empty() {
        let flat = join_parent(PathBuf::from(format!("{leaf_stem}.kratu")));
        if !candidates.contains(&flat) {
            candidates.push(flat);
        }
    }
    candidates
}

/// Lightweight byte scanner extracting top-level `use <path>;` imports while skipping line
/// comments, nested block comments (`/* /* */ */`), string literals, and braced item bodies.
struct UseScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    brace_depth: usize,
}

impl<'a> UseScanner<'a> {
    /// Initializes a scanner at byte offset `0` and `brace_depth = 0`.
    fn new(source: &'a str) -> Self {
        Self {
            bytes: source.as_bytes(),
            pos: 0,
            brace_depth: 0,
        }
    }

    /// Returns the unscanned byte suffix starting at `self.pos`.
    fn rest(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    /// Advances past a `// ...` line comment up to `\n` or EOF.
    fn skip_line_comment(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
            self.pos += 1;
        }
    }

    /// Advances past a potentially nested `/* /* ... */ */` block comment.
    fn skip_block_comment(&mut self) {
        self.pos += 2; // consume opening `/*`
        let mut depth = 1usize;
        while self.pos < self.bytes.len() && depth > 0 {
            if self.rest().starts_with(b"/*") {
                depth += 1;
                self.pos += 2;
            } else if self.rest().starts_with(b"*/") {
                depth -= 1;
                self.pos += 2;
            } else {
                self.pos += 1;
            }
        }
    }

    /// Advances past a double-quoted string literal, respecting `\"` escapes.
    fn skip_string_literal(&mut self) {
        self.pos += 1; // consume opening `"`
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'\\' => self.pos = (self.pos + 2).min(self.bytes.len()),
                b'"' => {
                    self.pos += 1;
                    break;
                }
                _ => self.pos += 1,
            }
        }
    }

    /// Returns `true` when `self.pos` sits at a top-level `use` keyword token (`brace_depth == 0`).
    fn at_top_level_use_keyword(&self) -> bool {
        self.brace_depth == 0
            && self.rest().starts_with(b"use")
            && (self.pos == 0 || !is_ident_continue(self.bytes[self.pos - 1]))
            && self
                .bytes
                .get(self.pos + 3)
                .is_some_and(|&next| !is_ident_continue(next))
    }

    /// Reads the import path after `use` up to `;` or `{`, leaving the delimiter unconsumed so an
    /// opening `{` still increments `brace_depth` on the next loop step.
    fn read_import_path(&mut self) -> String {
        self.pos += 3; // consume `use`
        let mut path = String::new();
        while self.pos < self.bytes.len() && !matches!(self.bytes[self.pos], b';' | b'{') {
            let ch = self.bytes[self.pos] as char;
            if !ch.is_ascii_whitespace() {
                path.push(ch);
            }
            self.pos += 1;
        }
        path
    }

    /// Scans the entire source slice and returns deduplicated top-level import paths in order.
    fn collect_imports(mut self) -> Vec<String> {
        let mut imports = Vec::new();
        while self.pos < self.bytes.len() {
            let rest = self.rest();
            if rest.starts_with(b"//") {
                self.skip_line_comment();
            } else if rest.starts_with(b"/*") {
                self.skip_block_comment();
            } else if rest[0] == b'"' {
                self.skip_string_literal();
            } else if rest[0] == b'{' {
                self.brace_depth += 1;
                self.pos += 1;
            } else if rest[0] == b'}' {
                self.brace_depth = self.brace_depth.saturating_sub(1);
                self.pos += 1;
            } else if self.at_top_level_use_keyword() {
                let path = self.read_import_path();
                if !path.is_empty() && path != "kalpa::prelude" && !imports.contains(&path) {
                    imports.push(path);
                }
            } else {
                self.pos += 1;
            }
        }
        imports
    }
}

/// Extracts unique top-level `use <path>;` imports from Kratu source while ignoring comments,
/// string literals, and nested braced bodies.
fn extract_use_imports(source: &str) -> Vec<String> {
    UseScanner::new(source).collect_imports()
}

/// Returns `true` for ASCII identifier continuation bytes (`[A-Za-z0-9_]`).
fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Unit tests covering `use` import scanning, nested/flat path resolution, and cyclic DAG topo-sort.
#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies that `extract_use_imports` ignores line comments, nested block comments, and
    /// string literals inside braced system bodies while deduplicating real top-level imports.
    #[test]
    fn extracts_use_imports_ignoring_comments_and_strings() {
        let src = r#"
            // use fake::commented;
            /* nested /* use fake::nested; */ use still::commented; */
            module demo::main;
            use demo::lighting;
            use physics;
            sys foo {
                let s = "use not::an_import;";
            }
        "#;
        assert_eq!(
            extract_use_imports(src),
            vec!["demo::lighting".to_owned(), "physics".to_owned()]
        );
    }

    /// Verifies nested-path preference and flat-sibling fallback in `import_asset_candidates`.
    #[test]
    fn resolves_nested_and_flat_import_candidates() {
        let cands = import_asset_candidates(Some(Path::new("scripts")), "demo::lighting");
        assert_eq!(
            cands,
            vec![
                PathBuf::from("scripts/demo/lighting.kratu"),
                PathBuf::from("scripts/lighting.kratu"),
            ]
        );
        assert_eq!(
            import_asset_candidates(None, "physics"),
            vec![PathBuf::from("physics.kratu")]
        );
    }

    /// Verifies that `collect_dirty_topo_order` expands reverse dependents, orders dependencies
    /// before dependents in a diamond DAG, and terminates cleanly on cyclic `use` edges.
    #[test]
    fn topo_order_expands_dependents_and_breaks_cycles() {
        let mut world = World::new();
        let mut assets = Assets::<KalpaModuleAsset>::default();
        let base_h = assets.add(KalpaModuleAsset {
            path: "a_base.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: Vec::new(),
        });
        let left_h = assets.add(KalpaModuleAsset {
            path: "b_left.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: vec![base_h.clone()],
        });
        let app_h = assets.add(KalpaModuleAsset {
            path: "c_app.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: vec![left_h.clone(), base_h.clone()],
        });
        world.insert_resource(assets);

        // Editing only `base` must cascade to `left` and `app`, ordered `base -> left -> app`.
        let initial = HashSet::from([base_h.id()]);
        let ordered = collect_dirty_topo_order(&world, &initial);
        assert_eq!(ordered, vec![base_h.id(), left_h.id(), app_h.id()]);

        // Introduce a cycle (`base -> app`) and confirm topological sort still terminates cleanly.
        world
            .resource_mut::<Assets<KalpaModuleAsset>>()
            .get_mut(&base_h)
            .expect("base mut")
            .dependencies
            .push(app_h);
        let cyclic = collect_dirty_topo_order(&world, &initial);
        assert_eq!(cyclic.len(), 3);
    }

    /// Verifies deep fan-out topological ordering, unloaded upstream dependency pull-in, isolation
    /// of unrelated modules, and 3-node cycle termination.
    #[test]
    fn topo_order_fanout_unloaded_upstream_isolation_and_three_cycle() {
        let mut world = World::new();
        let mut assets = Assets::<KalpaModuleAsset>::default();
        let reg = KratuAssetRegistry::default();

        let base_h = assets.add(KalpaModuleAsset {
            path: "0_base.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: Vec::new(),
        });
        let left_h = assets.add(KalpaModuleAsset {
            path: "1_left.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: vec![base_h.clone()],
        });
        let right_h = assets.add(KalpaModuleAsset {
            path: "2_right.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: vec![base_h.clone()],
        });
        let top_h = assets.add(KalpaModuleAsset {
            path: "3_top.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: vec![left_h.clone(), right_h.clone()],
        });
        let isolated_h = assets.add(KalpaModuleAsset {
            path: "4_isolated.kratu".to_owned(),
            source: String::new(),
            imports: Vec::new(),
            dependencies: Vec::new(),
        });
        world.insert_resource(assets);
        world.insert_resource(reg);

        // Editing `base` invalidates `base -> {left, right} -> top` while skipping `isolated`.
        let ordered = collect_dirty_topo_order(&world, &HashSet::from([base_h.id()]));
        assert_eq!(ordered.len(), 4);
        assert!(!ordered.contains(&isolated_h.id()));
        let pos = |id: AssetId<KalpaModuleAsset>| ordered.iter().position(|x| *x == id);
        assert!(pos(base_h.id()) < pos(left_h.id()));
        assert!(pos(base_h.id()) < pos(right_h.id()));
        assert!(pos(left_h.id()) < pos(top_h.id()));
        assert!(pos(right_h.id()) < pos(top_h.id()));

        // Dirtying only `top` while upstream deps are unloaded pulls in `left`, `right`, and `base`.
        let forward = collect_dirty_topo_order(&world, &HashSet::from([top_h.id()]));
        assert_eq!(forward.len(), 4);
        assert_eq!(forward.first(), Some(&base_h.id()));
        assert_eq!(forward.last(), Some(&top_h.id()));

        // 3-node cycle (`base -> top -> left -> base`) terminates with all 4 nodes emitted once.
        world
            .resource_mut::<Assets<KalpaModuleAsset>>()
            .get_mut(&base_h)
            .expect("base mut")
            .dependencies
            .push(top_h);
        let cyclic = collect_dirty_topo_order(&world, &HashSet::from([base_h.id()]));
        assert_eq!(cyclic.len(), 4);
    }
}
