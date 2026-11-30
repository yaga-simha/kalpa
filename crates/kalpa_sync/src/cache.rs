//! Shared weak `AssetId` deduplication cache for GPU assets (`Mesh`, `AbstractMaterial`,
//! `TextureAtlasLayout`).
#![forbid(unsafe_code)]

use core::hash::Hash;
use std::collections::HashMap;

use bevy_asset::{Asset, AssetId, Assets, Handle};

/// Shared weak-reference `AssetId` cache with geometric-backoff opportunistic stale pruning.
#[derive(Debug)]
pub(crate) struct WeakAssetCache<K, A: Asset> {
    entries: HashMap<K, AssetId<A>>,
    prune_threshold: usize,
}

impl<K, A: Asset> Default for WeakAssetCache<K, A> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            prune_threshold: 64,
        }
    }
}

impl<K: Eq + Hash, A: Asset> WeakAssetCache<K, A> {
    #[inline]
    pub(crate) fn get_handle(&self, key: &K, assets: &mut Assets<A>) -> Option<Handle<A>> {
        self.entries
            .get(key)
            .copied()
            .and_then(|id| assets.get_strong_handle(id))
    }

    #[cfg(feature = "bevy_pbr")]
    #[inline]
    pub(crate) fn matches_id(&self, key: &K, id: AssetId<A>) -> bool {
        self.entries.get(key).copied() == Some(id)
    }

    #[inline]
    pub(crate) fn get_or_insert_by_ref(
        &mut self,
        key: &K,
        assets: &mut Assets<A>,
        to_owned: impl FnOnce() -> K,
        build: impl FnOnce() -> A,
    ) -> Handle<A> {
        if let Some(handle) = self.get_handle(key, assets) {
            return handle;
        }
        if self.entries.len() >= self.prune_threshold {
            self.prune_stale(assets);
        }
        let handle = assets.add(build());
        // Overwrites any stale AssetId left behind after Bevy freed an unreferenced asset.
        self.entries.insert(to_owned(), handle.id());
        handle
    }

    #[cfg(feature = "bevy_pbr")]
    pub(crate) fn insert_id(&mut self, key: K, id: AssetId<A>, assets: &Assets<A>) {
        if self.entries.len() >= self.prune_threshold {
            self.prune_stale(assets);
        }
        self.entries.insert(key, id);
    }

    pub(crate) fn prune_stale(&mut self, assets: &Assets<A>) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, id| assets.contains(*id));
        self.prune_threshold = self.entries.len().saturating_mul(2).max(64);
        before.saturating_sub(self.entries.len())
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
