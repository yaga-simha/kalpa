//! Shared weak `AssetId` + `Weak<StrongHandle>` deduplication cache for GPU assets
//! (`Mesh`, `AbstractMaterial`, `TextureAtlasLayout`).
#![forbid(unsafe_code)]

use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash, Hasher};
use std::collections::HashMap;
use std::sync::{Arc, Weak};

use bevy_asset::{Asset, AssetId, Assets, Handle, StrongHandle};

/// Fast non-cryptographic FxHash-style hasher for small POD cache keys (`MeshKey`,
/// `SurfaceOnlyKey`, `SurfaceMaterialKey`, `AtlasLayoutKey`). Zero external dependencies.
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.add_word(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.add_word(u64::from_ne_bytes(tail));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

/// Zero-size [`BuildHasher`] constructing [`FxHasher`].
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher { hash: 0 }
    }
}

/// Cached entry holding the asset's [`AssetId`] alongside a [`Weak<StrongHandle>`] so cache hits
/// upgrade directly via `Weak::upgrade` with **zero** heap allocations and zero
/// `Assets::duplicate_handles` HashMap churn.
#[derive(Debug)]
struct WeakAssetEntry<A: Asset> {
    id: AssetId<A>,
    weak: Option<Weak<StrongHandle>>,
}

impl<A: Asset> WeakAssetEntry<A> {
    #[inline]
    fn from_handle(handle: &Handle<A>) -> Self {
        let weak = match handle {
            Handle::Strong(arc) => Some(Arc::downgrade(arc)),
            Handle::Uuid(..) => None,
        };
        Self {
            id: handle.id(),
            weak,
        }
    }
}

/// Shared weak-reference `AssetId` + `Weak<StrongHandle>` cache with geometric-backoff
/// opportunistic stale pruning.
#[derive(Debug)]
pub(crate) struct WeakAssetCache<K, A: Asset> {
    entries: HashMap<K, WeakAssetEntry<A>, FxBuildHasher>,
    prune_threshold: usize,
}

impl<K, A: Asset> Default for WeakAssetCache<K, A> {
    fn default() -> Self {
        Self {
            entries: HashMap::with_hasher(FxBuildHasher),
            prune_threshold: 64,
        }
    }
}

impl<K: Eq + Hash, A: Asset> WeakAssetCache<K, A> {
    /// Looks up a live [`Handle<A>`] by borrowed key `Q` with zero heap allocations on hit.
    #[inline]
    pub(crate) fn get_handle<Q>(&mut self, key: &Q, assets: &mut Assets<A>) -> Option<Handle<A>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let entry = self.entries.get_mut(key)?;
        if let Some(weak) = &entry.weak
            && let Some(arc) = weak.upgrade()
        {
            if assets.contains(entry.id) {
                return Some(Handle::Strong(arc));
            }
            return None;
        }
        // Fallback when weak expired (before `Assets::track_assets` ran) or Uuid handle.
        let handle = assets.get_strong_handle(entry.id)?;
        if let Handle::Strong(arc) = &handle {
            entry.weak = Some(Arc::downgrade(arc));
        }
        Some(handle)
    }

    #[cfg(feature = "bevy_pbr")]
    #[inline]
    pub(crate) fn matches_id<Q>(&self, key: &Q, id: AssetId<A>) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.entries.get(key).map(|e| e.id) == Some(id)
    }

    #[inline]
    pub(crate) fn get_or_insert_by_ref<Q>(
        &mut self,
        key: &Q,
        assets: &mut Assets<A>,
        to_owned: impl FnOnce() -> K,
        build: impl FnOnce() -> A,
    ) -> Handle<A>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if let Some(handle) = self.get_handle(key, assets) {
            return handle;
        }
        if self.entries.len() >= self.prune_threshold {
            self.prune_stale(assets);
        }
        let handle = assets.add(build());
        // Overwrites any stale entry left behind after Bevy freed an unreferenced asset.
        self.entries
            .insert(to_owned(), WeakAssetEntry::from_handle(&handle));
        handle
    }

    #[cfg(feature = "bevy_pbr")]
    pub(crate) fn insert_handle(&mut self, key: K, handle: &Handle<A>, assets: &Assets<A>) {
        if self.entries.len() >= self.prune_threshold {
            self.prune_stale(assets);
        }
        self.entries
            .insert(key, WeakAssetEntry::from_handle(handle));
    }

    pub(crate) fn prune_stale(&mut self, assets: &Assets<A>) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, entry| assets.contains(entry.id));
        self.prune_threshold = self.entries.len().saturating_mul(2).max(64);
        before.saturating_sub(self.entries.len())
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
