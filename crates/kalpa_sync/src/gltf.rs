//! glTF scene asset synchronization (`bevy_gltf`).
#![forbid(unsafe_code)]

use bevy_asset::AssetServer;
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
use bevy_gltf::GltfAssetLabel;
use bevy_world_serialization::WorldAssetRoot;
use kalpa_abi::InlineStr;

use crate::sync_util::{DeferredInserts, mutate_contiguous_at, table_has_changes};

/// glTF scene asset descriptor (`136 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`WorldAssetRoot`] when `AssetServer` is available.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[component(summary_tick)]
pub struct SceneSource {
    /// Zero-based glTF scene index (`GltfAssetLabel::Scene(scene_index)`).
    pub scene_index: u32,
    /// Asset path to `.gltf` / `.glb` file (empty = no-op).
    pub path: InlineStr<128>,
}

/// Bundled `SystemParam` for glTF scene synchronization.
#[derive(SystemParam)]
pub(crate) struct GltfSyncParams<'w, 's> {
    query: Query<
        'w,
        's,
        (
            Entity,
            Ref<'static, SceneSource>,
            Option<&'static mut WorldAssetRoot>,
        ),
    >,
}

impl GltfSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands, server: Option<&AssetServer>) {
        let Some(server) = server else {
            return;
        };
        let Ok(iter) = self.query.contiguous_iter_mut() else {
            return;
        };
        let mut new_roots = DeferredInserts::<WorldAssetRoot>::default();

        for (entities, src_ref, mut existing_opt) in iter {
            let (srcs, ticks) = ContiguousRef::split(src_ref);
            if !table_has_changes(&ticks) {
                continue;
            }
            let changed = ticks.changed();
            let last_run = ticks.last_run();
            let this_run = ticks.this_run();
            if existing_opt.is_none() {
                new_roots.set_capacity_hint(srcs.len());
            }

            for i in 0..srcs.len() {
                if !changed[i].is_newer_than(last_run, this_run) {
                    continue;
                }
                let src = &srcs[i];
                let path_str = src.path.as_str();
                if path_str.is_empty() {
                    continue;
                }
                let handle = server.load(
                    GltfAssetLabel::Scene(src.scene_index as usize).from_asset(path_str.to_owned()),
                );
                if let Some(ref mut roots) = existing_opt {
                    mutate_contiguous_at(roots, i, |r| r.0 = handle);
                } else {
                    new_roots.push(entities[i], WorldAssetRoot(handle));
                }
            }
        }

        new_roots.flush(commands);
    }
}

const _: () = {
    assert!(core::mem::size_of::<SceneSource>() == 136);
    assert!(core::mem::align_of::<SceneSource>() == 4);
};
