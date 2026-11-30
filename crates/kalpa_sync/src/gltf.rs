//! glTF scene asset synchronization (`bevy_gltf`).
#![forbid(unsafe_code)]

use bevy_asset::AssetServer;
use bevy_ecs::prelude::*;
use bevy_gltf::GltfAssetLabel;
use bevy_world_serialization::WorldAssetRoot;
use kalpa_abi::InlineStr;

use crate::sync_util::DeferredInserts;

/// glTF scene asset descriptor (`136 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to [`WorldAssetRoot`] when `AssetServer` is available.
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SceneSource {
    /// Zero-based glTF scene index (`GltfAssetLabel::Scene(scene_index)`).
    pub scene_index: u32,
    /// Asset path to `.gltf` / `.glb` file (empty = no-op).
    pub path: InlineStr<128>,
}

/// Synchronizes changed [`SceneSource`] components into [`WorldAssetRoot`].
pub(crate) fn sync_scenes(
    mut commands: Commands,
    asset_server: Option<Res<AssetServer>>,
    mut query: Query<(Entity, &SceneSource, Option<&mut WorldAssetRoot>), Changed<SceneSource>>,
) {
    if query.is_empty() {
        return;
    }
    let Some(server) = asset_server.as_deref() else {
        return;
    };
    let mut new_roots = DeferredInserts::<WorldAssetRoot>::default();

    for (entity, src, existing) in &mut query {
        let path_str = src.path.as_str();
        if path_str.is_empty() {
            continue;
        }
        let handle =
            server.load(GltfAssetLabel::Scene(src.scene_index as usize).from_asset(path_str.to_owned()));
        if let Some(mut root) = existing {
            root.0 = handle;
        } else {
            new_roots.push(entity, WorldAssetRoot(handle));
        }
    }

    new_roots.flush(&mut commands);
}

const _: () = {
    assert!(core::mem::size_of::<SceneSource>() == 136);
    assert!(core::mem::align_of::<SceneSource>() == 4);
};
