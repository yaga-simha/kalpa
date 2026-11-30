//! Shared panic-free ECS sync helpers used across all `kalpa_sync` domain modules.
#![forbid(unsafe_code)]

use bevy_asset::{Asset, AssetServer, Handle};
use bevy_ecs::bundle::NoBundleEffect;
use bevy_ecs::prelude::*;
use kalpa_abi::InlineStr;

/// Accumulates component inserts, staying zero-alloc for 0 or 1 entity and batching via
/// `Commands::insert_batch` when 2+ entities are updated in the same frame.
#[allow(dead_code)]
pub(crate) struct DeferredInserts<B> {
    single: Option<(Entity, B)>,
    batch: Vec<(Entity, B)>,
}

impl<B> Default for DeferredInserts<B> {
    fn default() -> Self {
        Self {
            single: None,
            batch: Vec::new(),
        }
    }
}

#[allow(dead_code)]
impl<B: Bundle<Effect: NoBundleEffect>> DeferredInserts<B> {
    #[inline]
    pub(crate) fn push(&mut self, entity: Entity, bundle: B) {
        if !self.batch.is_empty() {
            self.batch.push((entity, bundle));
        } else if let Some(first) = self.single.take() {
            self.batch.reserve(16);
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

/// Loads an optional asset path via `AssetServer`, returning `None` for empty strings or headless apps.
#[allow(dead_code)]
#[inline]
pub(crate) fn load_opt_asset<A: Asset>(
    server: Option<&AssetServer>,
    path: &InlineStr<128>,
) -> Option<Handle<A>> {
    let path_str = Some(path.as_str()).filter(|s| !s.is_empty())?;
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
    mut commands: Commands,
    added: Query<Entity, (With<T>, Without<M>)>,
    mut removed: RemovedComponents<T>,
) {
    for entity in &added {
        commands.entity(entity).insert(M::default());
    }
    for entity in removed.read() {
        commands.entity(entity).try_remove::<M>();
    }
}
