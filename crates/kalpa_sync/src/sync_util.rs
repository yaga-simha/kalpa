//! Shared panic-free ECS sync helpers used across all `kalpa_sync` domain modules.
#![forbid(unsafe_code)]

use bevy_asset::{Asset, AssetServer, Handle};
use bevy_ecs::bundle::NoBundleEffect;
use bevy_ecs::change_detection::{ContiguousComponentTicksRef, ContiguousMut};
use bevy_ecs::prelude::*;
use kalpa_abi::InlineStr;

/// Accumulates component inserts, staying zero-alloc for 0 or 1 entity and batching via
/// `Commands::insert_batch` with a single upfront capacity reservation when 2+ entities
/// are updated in the same frame.
#[allow(dead_code)]
pub(crate) struct DeferredInserts<B> {
    single: Option<(Entity, B)>,
    batch: Vec<(Entity, B)>,
    capacity_hint: usize,
}

impl<B> Default for DeferredInserts<B> {
    #[inline]
    fn default() -> Self {
        Self {
            single: None,
            batch: Vec::new(),
            capacity_hint: 16,
        }
    }
}

#[allow(dead_code)]
impl<B: Bundle<Effect: NoBundleEffect>> DeferredInserts<B> {
    /// Sets a capacity hint applied only if 2+ inserts occur (stays 0-alloc for 0 or 1 entity).
    #[inline]
    pub(crate) fn set_capacity_hint(&mut self, hint: usize) {
        if hint > self.capacity_hint {
            self.capacity_hint = hint;
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, entity: Entity, bundle: B) {
        if !self.batch.is_empty() {
            self.batch.push((entity, bundle));
        } else if let Some(first) = self.single.take() {
            self.batch.reserve(self.capacity_hint.max(16));
            self.batch.push(first);
            self.batch.push((entity, bundle));
        } else {
            self.single = Some((entity, bundle));
        }
    }

    #[inline]
    pub(crate) fn flush(self, commands: &mut Commands) {
        if let Some((entity, bundle)) = self.single {
            commands.entity(entity).insert(bundle);
        } else if !self.batch.is_empty() {
            commands.insert_batch(self.batch);
        }
    }
}

/// Returns `true` if a table column's summary tick indicates any row may have changed since the
/// last run (or if no summary tick is available). Returns `false` in O(1) for untouched tables.
#[allow(dead_code)]
#[inline]
pub(crate) fn table_has_changes(ticks: &ContiguousComponentTicksRef<'_>) -> bool {
    ticks.summary_tick_is_changed() != Some(false)
}

/// Mutates a single element inside a [`ContiguousMut`] slice and marks only that row's change
/// tick as modified, avoiding O(n) `mark_all_as_changed()` on sparse updates.
#[allow(dead_code)]
#[inline]
pub(crate) fn mutate_contiguous_at<T>(
    cm: &mut ContiguousMut<'_, T>,
    idx: usize,
    f: impl FnOnce(&mut T),
) {
    let this_run = cm.this_run_tick();
    if let Some(slot) = cm.bypass_change_detection().get_mut(idx) {
        f(slot);
    }
    if let Some(tick) = cm.changed_ticks_slice_mut().get_mut(idx) {
        *tick = this_run;
    }
}

/// Loads an optional asset path via `AssetServer` using a borrowed `&str` path (zero `String`
/// allocation on lookup/cache hit), returning `None` for empty strings or headless apps.
#[allow(dead_code)]
#[inline]
pub(crate) fn load_opt_asset<A: Asset>(
    server: Option<&AssetServer>,
    path: &InlineStr<128>,
) -> Option<Handle<A>> {
    let path_str = path.as_str();
    if path_str.is_empty() {
        return None;
    }
    server.map(|srv| srv.load::<A>(path_str.to_owned()))
}

/// Mutates an existing component in-place, or constructs a default instance, applies `configure`,
/// and inserts it via `commands` when absent.
#[allow(dead_code)]
#[inline]
pub(crate) fn apply_or_insert<C: Component + Default>(
    commands: &mut Commands,
    entity: Entity,
    existing: Option<Mut<'_, C>>,
    configure: impl FnOnce(&mut C),
) {
    if let Some(mut comp) = existing {
        configure(&mut comp);
    } else {
        let mut comp = C::default();
        configure(&mut comp);
        commands.entity(entity).insert(comp);
    }
}

/// Inserts marker `M` onto newly tagged entities and removes `M` when tag `T` is removed.
#[allow(dead_code)]
pub(crate) fn sync_tag_component<T: Component, M: Component + Default>(
    commands: &mut Commands,
    added: &Query<Entity, (With<T>, Without<M>)>,
    removed: &mut RemovedComponents<T>,
) {
    if !added.is_empty() {
        let mut inserts = DeferredInserts::<M>::default();
        inserts.set_capacity_hint(added.iter().len());
        for entity in added {
            inserts.push(entity, M::default());
        }
        inserts.flush(commands);
    }
    if !removed.is_empty() {
        for entity in removed.read() {
            commands.entity(entity).try_remove::<M>();
        }
    }
}
