//! Bevy asset loaders for `.kratu` scripts (`KalpaModuleAsset` with `use` DAG cascade)
//! and raw binary blobs (`BlobAsset`), processed atomically at [`crate::ModLifecycleFlush`].
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
#[cfg(feature = "kratu-jit")]
use std::time::Instant;

use bevy::asset::io::Reader;
use bevy::asset::{
    Asset, AssetApp, AssetEvent, AssetId, AssetLoader, AssetServer, Handle, LoadContext,
};
use bevy::ecs::message::{MessageCursor, Messages};
use bevy::prelude::{App, Assets, IntoScheduleConfigs, Local, Resource, World};
use bevy::reflect::TypePath;

use crate::ffi::run_mod_lifecycle_flush;
#[cfg(feature = "kratu-jit")]
use crate::ffi::{
    begin_startup_batch, build_host_schema, commit_startup_batch, discard_compiled_kratu,
    discard_startup_batch, host_api_syms,
};
#[cfg(feature = "kratu-jit")]
use crate::types::DEFAULT_MOD_HEAP_LIMIT;
use crate::types::{KalpaWorldExt, ModId, ModLifecycleFlush};

/// Loaded Kratu source module asset (`.kratu`) with resolved `use` dependency handles.
#[derive(Asset, TypePath, Debug, Clone)]
pub struct KalpaModuleAsset {
    /// Canonical Bevy asset path (e.g. `"scripts/cube.kratu"`).
    pub path: String,
    /// Raw UTF-8 Kratu source text.
    pub source: String,
    /// Declared `use <path>;` module imports.
    pub imports: Vec<String>,
    /// Native Bevy `AssetServer` dependency handles for imported `.kratu` modules.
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
pub struct KalpaModuleLoader;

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
            let candidates = import_asset_candidates(parent_dir, imp);
            let mut resolved = None;
            for cand in &candidates {
                if load_context.read_asset_bytes(cand.clone()).await.is_ok() {
                    resolved = Some(cand.clone());
                    break;
                }
            }
            if let Some(dep_path) = resolved {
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

/// Tracks active [`ModId`]s loaded from [`KalpaModuleAsset`]s for cascade & unload management.
#[derive(Resource, Default, Debug)]
pub struct KratuAssetRegistry {
    loaded: HashMap<AssetId<KalpaModuleAsset>, ModId>,
    last_good_sources: HashMap<AssetId<KalpaModuleAsset>, (String, String)>,
}

impl KratuAssetRegistry {
    /// Returns the active [`ModId`] associated with `id`, if loaded.
    pub fn mod_id_for(&self, id: AssetId<KalpaModuleAsset>) -> Option<ModId> {
        self.loaded.get(&id).copied()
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
/// when Bevy's `AssetServer` is present.
pub(crate) fn register_kalpa_assets(app: &mut App) {
    if !app.world().contains_resource::<AssetServer>() {
        return;
    }
    app.init_asset::<KalpaModuleAsset>()
        .init_asset::<BlobAsset>()
        .init_asset_loader::<KalpaModuleLoader>()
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
            reg.loaded.drain().map(|(_, m)| m).collect()
        })
        .unwrap_or_default();
    for mod_id in old_mods {
        let _ = world.unload_mod(mod_id);
    }
    if let Some(mut pending) = world.get_resource_mut::<PendingKratuReloads>() {
        for id in ids {
            pending.dirty.insert(id);
        }
    }
}

fn process_kratu_asset_events(
    world: &mut World,
    mut cursor: Local<MessageCursor<AssetEvent<KalpaModuleAsset>>>,
) {
    let mut dirty = world
        .get_resource_mut::<PendingKratuReloads>()
        .map(|mut p| core::mem::take(&mut p.dirty))
        .unwrap_or_default();
    let mut removed = world
        .get_resource_mut::<PendingKratuReloads>()
        .map(|mut p| core::mem::take(&mut p.removed))
        .unwrap_or_default();

    if let Some(events) = world.get_resource::<Messages<AssetEvent<KalpaModuleAsset>>>() {
        for ev in cursor.read(events) {
            match *ev {
                AssetEvent::Added { id }
                | AssetEvent::Modified { id }
                | AssetEvent::LoadedWithDependencies { id } => {
                    removed.remove(&id);
                    dirty.insert(id);
                }
                AssetEvent::Removed { id } => {
                    dirty.remove(&id);
                    removed.insert(id);
                }
                AssetEvent::Unused { .. } => {}
            }
        }
    }

    for id in removed {
        let mod_id = world
            .get_resource_mut::<KratuAssetRegistry>()
            .and_then(|mut reg| {
                reg.last_good_sources.remove(&id);
                reg.loaded.remove(&id)
            });
        if let Some(mid) = mod_id {
            let _ = world.unload_mod(mid);
        }
    }

    if dirty.is_empty() {
        return;
    }

    let ordered = collect_dirty_topo_order(world, &dirty);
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

/// Expands `initial_dirty` transitively to reverse dependents (plus any unloaded dependencies)
/// and sorts dependencies before dependents.
fn collect_dirty_topo_order(
    world: &World,
    initial_dirty: &HashSet<AssetId<KalpaModuleAsset>>,
) -> Vec<AssetId<KalpaModuleAsset>> {
    let Some(assets) = world.get_resource::<Assets<KalpaModuleAsset>>() else {
        return Vec::new();
    };
    let registry = world.get_resource::<KratuAssetRegistry>();

    let mut dirty = initial_dirty.clone();
    loop {
        let mut added = false;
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
            break;
        }
    }

    let mut sorted_ids: Vec<AssetId<KalpaModuleAsset>> = dirty.iter().copied().collect();
    sorted_ids.sort_by_key(|id| {
        assets
            .get(*id)
            .map(|a| a.path.as_str())
            .unwrap_or("")
            .to_owned()
    });

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    let mut out = Vec::with_capacity(sorted_ids.len());

    for id in sorted_ids {
        topo_visit(id, assets, &dirty, &mut visiting, &mut visited, &mut out);
    }
    out
}

fn topo_visit(
    id: AssetId<KalpaModuleAsset>,
    assets: &Assets<KalpaModuleAsset>,
    dirty: &HashSet<AssetId<KalpaModuleAsset>>,
    visiting: &mut HashSet<AssetId<KalpaModuleAsset>>,
    visited: &mut HashSet<AssetId<KalpaModuleAsset>>,
    out: &mut Vec<AssetId<KalpaModuleAsset>>,
) {
    if visited.contains(&id) || !visiting.insert(id) {
        return;
    }
    if let Some(asset) = assets.get(id) {
        for dep in &asset.dependencies {
            let dep_id = dep.id();
            if dirty.contains(&dep_id) {
                topo_visit(dep_id, assets, dirty, visiting, visited, out);
            }
        }
    }
    visiting.remove(&id);
    visited.insert(id);
    if assets.get(id).is_some() {
        out.push(id);
    }
}

#[cfg(feature = "kratu-jit")]
fn compile_and_commit_cascade(world: &mut World, ordered: &[AssetId<KalpaModuleAsset>]) {
    let snapshots: Vec<(AssetId<KalpaModuleAsset>, String, String)> = {
        let Some(assets) = world.get_resource::<Assets<KalpaModuleAsset>>() else {
            return;
        };
        ordered
            .iter()
            .filter_map(|&id| {
                assets
                    .get(id)
                    .map(|a| (id, a.path.clone(), a.source.clone()))
            })
            .collect()
    };

    if snapshots.is_empty() {
        return;
    }

    let schema = build_host_schema(world);
    let syms = host_api_syms();
    let mut compiled_batch: Vec<(
        AssetId<KalpaModuleAsset>,
        String,
        String,
        kratu::CompiledKratuModule,
        f64,
    )> = Vec::with_capacity(snapshots.len());

    // Compile every module in the DAG cascade before swapping any live module (atomic LKG rollback).
    for (id, path, source) in &snapshots {
        let t0 = Instant::now();
        let parsed = kratu::parse(source);
        if parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error)
        {
            for diag in &parsed.diagnostics {
                tracing::error!(
                    target: "kalpa::kratu",
                    path = %path,
                    "{}",
                    diag.render(path, source)
                );
            }
            for (_, _, _, m, _) in compiled_batch {
                discard_compiled_kratu(m);
            }
            return;
        }

        let mir = match kratu::analyze(&parsed, &schema) {
            Ok(m) => m,
            Err(diags) => {
                for diag in &diags {
                    tracing::error!(
                        target: "kalpa::kratu",
                        path = %path,
                        "{}",
                        diag.render(path, source)
                    );
                }
                for (_, _, _, m, _) in compiled_batch {
                    discard_compiled_kratu(m);
                }
                return;
            }
        };

        let compiled = match kratu::compile_jit(&mir, &syms) {
            Ok(c) => c,
            Err(err) => {
                tracing::error!(
                    target: "kalpa::kratu",
                    path = %path,
                    error = %err,
                    "Kratu JIT compile failed; preserving last-known-good module"
                );
                for (_, _, _, m, _) in compiled_batch {
                    discard_compiled_kratu(m);
                }
                return;
            }
        };

        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        compiled_batch.push((*id, path.clone(), source.clone(), compiled, compile_ms));
    }

    let mut committed_in_batch: Vec<(AssetId<KalpaModuleAsset>, ModId)> =
        Vec::with_capacity(compiled_batch.len());
    let mut pending_lkg: Vec<(AssetId<KalpaModuleAsset>, String, String)> =
        Vec::with_capacity(compiled_batch.len());
    let mut iter = compiled_batch.into_iter();

    // Defer newly-added modules' `Startup` systems until the entire cascade commits cleanly.
    begin_startup_batch(world);

    while let Some((id, path, source, compiled, compile_ms)) = iter.next() {
        let mod_name = compiled.metadata.name.clone();
        let t_load = Instant::now();
        match world.load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT) {
            Ok(mod_id) => {
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
                    reg.loaded.insert(id, mod_id);
                }
                committed_in_batch.push((id, mod_id));
                pending_lkg.push((id, path.clone(), source));
                tracing::info!(
                    target: "kalpa::kratu",
                    path = %path,
                    module = %mod_name,
                    mod_id = mod_id.0,
                    compile_ms = format_args!("{compile_ms:.2}"),
                    total_ms = format_args!("{:.2}", compile_ms + load_ms),
                    "Kratu module loaded/hot-reloaded"
                );
            }
            Err(err) => {
                tracing::error!(
                    target: "kalpa::kratu",
                    path = %path,
                    module = %mod_name,
                    error = %err,
                    "Kratu module load failed; rolling back cascade to last-known-good state"
                );
                // Discard deferred `Startup` runs and reset `defer_startup` before rolling back.
                discard_startup_batch(world);
                // Free every remaining uncommitted JITModule before rolling back upstream modules.
                for (_, _, _, rem_compiled, _) in iter {
                    discard_compiled_kratu(rem_compiled);
                }
                rollback_cascade_commits(world, committed_in_batch);
                return;
            }
        }
    }

    if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
        for (id, path, source) in pending_lkg {
            reg.last_good_sources.insert(id, (path, source));
        }
    }
    commit_startup_batch(world);
}

#[cfg(feature = "kratu-jit")]
fn rollback_cascade_commits(
    world: &mut World,
    committed_in_batch: Vec<(AssetId<KalpaModuleAsset>, ModId)>,
) {
    for (prev_id, prev_mod_id) in committed_in_batch.into_iter().rev() {
        let lkg = world
            .get_resource::<KratuAssetRegistry>()
            .and_then(|reg| reg.last_good_sources.get(&prev_id).cloned());
        if let Some((lkg_path, lkg_source)) = lkg {
            match world.reload_kratu_source(&lkg_source, &lkg_path, DEFAULT_MOD_HEAP_LIMIT) {
                Ok(restored_id) => {
                    if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
                        reg.loaded.insert(prev_id, restored_id);
                    }
                }
                Err(rb_err) => {
                    tracing::error!(
                        target: "kalpa::kratu",
                        path = %lkg_path,
                        error = %rb_err,
                        "Failed to restore last-known-good module during cascade rollback; unloading"
                    );
                    let _ = world.unload_mod(prev_mod_id);
                    if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
                        reg.loaded.remove(&prev_id);
                    }
                }
            }
        } else {
            let _ = world.unload_mod(prev_mod_id);
            if let Some(mut reg) = world.get_resource_mut::<KratuAssetRegistry>() {
                reg.loaded.remove(&prev_id);
            }
        }
    }
}

fn import_asset_candidates(
    parent_dir: Option<&std::path::Path>,
    import_path: &str,
) -> Vec<PathBuf> {
    let parts: Vec<&str> = import_path.split("::").filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return Vec::new();
    }

    let mut rel_nested = PathBuf::new();
    for (i, part) in parts.iter().enumerate() {
        if i + 1 == parts.len() {
            rel_nested.push(format!("{part}.kratu"));
        } else {
            rel_nested.push(part);
        }
    }
    let full_nested = parent_dir.map_or_else(|| rel_nested.clone(), |p| p.join(&rel_nested));

    let mut candidates = vec![full_nested];
    if parts.len() > 1 {
        let leaf = format!("{}.kratu", parts[parts.len() - 1]);
        let leaf_path = parent_dir.map_or_else(|| PathBuf::from(&leaf), |p| p.join(&leaf));
        if !candidates.contains(&leaf_path) {
            candidates.push(leaf_path);
        }
    }
    candidates
}

/// Extracts top-level `use <path>;` imports from Kratu source while skipping comments and string literals.
fn extract_use_imports(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut imports = Vec::new();

    while i < len {
        let b = bytes[i];
        if block_depth > 0 {
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if b == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0
            && bytes[i..].starts_with(b"use")
            && (i == 0 || !is_ident_continue(bytes[i - 1]))
            && i + 3 < len
            && !is_ident_continue(bytes[i + 3])
        {
            i += 3;
            let mut path = String::new();
            while i < len && bytes[i] != b';' && bytes[i] != b'{' {
                let ch = bytes[i] as char;
                if !ch.is_ascii_whitespace() {
                    path.push(ch);
                }
                i += 1;
            }
            if !path.is_empty() && !imports.contains(&path) {
                imports.push(path);
            }
            continue;
        }
        i += 1;
    }

    imports
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
