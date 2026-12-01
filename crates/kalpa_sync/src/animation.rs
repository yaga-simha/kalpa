//! Skeletal / curve animation playback synchronization (`bevy_animation`).
#![forbid(unsafe_code)]

use core::time::Duration;

use bevy_animation::{
    AnimationPlayer, RepeatAnimation,
    graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex, AnimationNodeType},
    transition::AnimationTransitions,
};
use bevy_asset::Assets;
#[cfg(feature = "bevy_gltf")]
use bevy_asset::{AssetServer, Handle};
use bevy_ecs::change_detection::ContiguousRef;
#[cfg(feature = "bevy_gltf")]
use bevy_ecs::hierarchy::Children;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;
#[cfg(feature = "bevy_gltf")]
use bevy_gltf::Gltf;
#[cfg(feature = "bevy_gltf")]
use kalpa_abi::InlineStr;

#[cfg(feature = "bevy_gltf")]
use crate::gltf::SceneSource;
use crate::sync_util::{mutate_contiguous_at, table_has_changes};

/// Animation clip playback state (`16 B`, align `4`, zero implicit padding).
///
/// Synced in `PostUpdate` to Bevy's [`AnimationPlayer`] and [`AnimationTransitions`].
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, PartialEq)]
#[component(summary_tick)]
pub struct AnimPlayback {
    /// Zero-based index of the clip node inside the attached [`AnimationGraph`].
    pub clip_index: u32,
    /// Playback speed multiplier (default `1.0`).
    pub speed: f32,
    /// Cross-fade transition duration in seconds (default `0.2`).
    pub transition_secs: f32,
    /// Non-zero plays/resumes the selected clip; `0` pauses playback (`1` = playing).
    pub playing: u8,
    /// Non-zero repeats the clip forever; `0` plays once (`1` = repeat).
    pub repeat: u8,
    /// Explicit zero padding (`16 B`).
    pub _pad: [u8; 2],
}

impl Default for AnimPlayback {
    fn default() -> Self {
        Self {
            clip_index: 0,
            speed: 1.0,
            transition_secs: 0.2,
            playing: 1,
            repeat: 1,
            _pad: [0; 2],
        }
    }
}

/// Maximum cross-fade transition duration (in seconds) accepted from scripts.
const MAX_TRANSITION_SECS: f32 = 3600.0;

/// Converts a script-supplied transition duration in seconds into a safe finite [`Duration`].
#[inline]
fn safe_transition_duration(secs: f32) -> Duration {
    if !secs.is_finite() || secs <= 0.0 {
        return Duration::ZERO;
    }
    Duration::try_from_secs_f32(secs.min(MAX_TRANSITION_SECS)).unwrap_or(Duration::ZERO)
}

/// Resolves the [`AnimationNodeIndex`] corresponding to `clip_index`, inspecting the attached
/// [`AnimationGraph`] when available or falling back to `clip_index + 1` (after graph root `0`).
fn resolve_clip_node(
    clip_index: u32,
    graph_handle: Option<&AnimationGraphHandle>,
    graphs: Option<&Assets<AnimationGraph>>,
) -> AnimationNodeIndex {
    if let (Some(handle), Some(graphs)) = (graph_handle, graphs)
        && let Some(graph) = graphs.get(&handle.0)
        && let Some(node) = graph
            .nodes()
            .filter(|idx| {
                graph
                    .get(*idx)
                    .is_some_and(|n| matches!(n.node_type, AnimationNodeType::Clip(_)))
            })
            .nth(clip_index as usize)
    {
        return node;
    }
    AnimationNodeIndex::new(clip_index as usize + 1)
}

#[cfg(feature = "bevy_gltf")]
type AnimSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, AnimPlayback>,
        Option<&'static mut AnimationPlayer>,
        Option<&'static mut AnimationTransitions>,
        Option<&'static AnimationGraphHandle>,
    ),
    Without<SceneSource>,
>;

#[cfg(not(feature = "bevy_gltf"))]
type AnimSyncQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, AnimPlayback>,
        Option<&'static mut AnimationPlayer>,
        Option<&'static mut AnimationTransitions>,
        Option<&'static AnimationGraphHandle>,
    ),
>;

/// Bundled `SystemParam` for animation playback synchronization.
#[derive(SystemParam)]
pub(crate) struct AnimSyncParams<'w, 's> {
    graphs: Option<Res<'w, Assets<AnimationGraph>>>,
    query: AnimSyncQuery<'w, 's>,
}

impl AnimSyncParams<'_, '_> {
    #[inline]
    pub(crate) fn sync(&mut self, commands: &mut Commands) {
        let Ok(iter) = self.query.contiguous_iter_mut() else {
            return;
        };
        let graphs_ref = self.graphs.as_deref();

        for (entities, ap_ref, mut player_opt, mut transitions_opt, graph_opt) in iter {
            let (aps, ticks) = ContiguousRef::split(ap_ref);
            if !table_has_changes(&ticks) {
                continue;
            }
            let changed = ticks.changed();
            let last_run = ticks.last_run();
            let this_run = ticks.this_run();

            for i in 0..aps.len() {
                if !changed[i].is_newer_than(last_run, this_run) {
                    continue;
                }
                let entity = entities[i];
                let ap = &aps[i];
                let graph_handle = graph_opt.map(|g| &g[i]);
                let node = resolve_clip_node(ap.clip_index, graph_handle, graphs_ref);
                let repeat = if ap.repeat != 0 {
                    RepeatAnimation::Forever
                } else {
                    RepeatAnimation::Never
                };
                let transition_dur = safe_transition_duration(ap.transition_secs);

                match (&mut player_opt, &mut transitions_opt) {
                    (Some(players), Some(transitions)) => {
                        mutate_contiguous_at(players, i, |player| {
                            mutate_contiguous_at(transitions, i, |trans| {
                                let is_different_main = trans.get_main_animation() != Some(node);
                                let active = if is_different_main {
                                    trans.play(player, node, transition_dur)
                                } else {
                                    player.play(node)
                                };
                                active.set_speed(ap.speed).set_repeat(repeat);
                                if ap.playing != 0 {
                                    active.resume();
                                } else {
                                    active.pause();
                                }
                            });
                        });
                    }
                    (Some(players), None) => {
                        let mut trans = AnimationTransitions::new();
                        mutate_contiguous_at(players, i, |player| {
                            let active = trans.play(player, node, transition_dur);
                            active.set_speed(ap.speed).set_repeat(repeat);
                            if ap.playing != 0 {
                                active.resume();
                            } else {
                                active.pause();
                            }
                        });
                        commands.entity(entity).insert(trans);
                    }
                    (None, existing_transitions) => {
                        let mut player = AnimationPlayer::default();
                        let mut trans = existing_transitions
                            .as_ref()
                            .map(|ts| ts[i].clone())
                            .unwrap_or_default();
                        let active = trans.play(&mut player, node, transition_dur);
                        active.set_speed(ap.speed).set_repeat(repeat);
                        if ap.playing != 0 {
                            active.resume();
                        } else {
                            active.pause();
                        }
                        commands.entity(entity).insert((player, trans));
                    }
                }
            }
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<AnimPlayback>() == 16);
    assert!(core::mem::align_of::<AnimPlayback>() == 4);
};

/// Internal bookkeeping component attaching a glTF [`AnimationGraph`] to a [`SceneSource`] entity's
/// descendant [`AnimationPlayer`] once Bevy finishes instantiating the glTF scene.
#[cfg(feature = "bevy_gltf")]
#[derive(Component, Clone, Debug)]
pub(crate) struct GltfAnimBinding {
    path: InlineStr<128>,
    gltf: Handle<Gltf>,
    graph: Option<Handle<AnimationGraph>>,
    nodes: Vec<AnimationNodeIndex>,
    bound_player: Option<Entity>,
}

#[cfg(feature = "bevy_gltf")]
fn find_descendant_animation_player(
    root: Entity,
    children_q: &Query<&Children>,
    players_q: &Query<(&mut AnimationPlayer, Option<&mut AnimationTransitions>)>,
) -> Option<Entity> {
    let mut stack = vec![root];
    let mut hops = 0usize;
    while let Some(curr) = stack.pop() {
        hops += 1;
        if hops > 1024 {
            break;
        }
        if curr != root && players_q.contains(curr) {
            return Some(curr);
        }
        if let Ok(children) = children_q.get(curr) {
            for child in children.iter() {
                stack.push(child);
            }
        }
    }
    None
}

/// Bridges [`SceneSource`] + [`AnimPlayback`] onto the spawned glTF scene's descendant
/// [`AnimationPlayer`], automatically constructing an [`AnimationGraph`] from the glTF's clips.
#[cfg(feature = "bevy_gltf")]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_gltf_scene_animations(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    mut graphs: Option<ResMut<Assets<AnimationGraph>>>,
    mut roots: Query<(
        Entity,
        Ref<SceneSource>,
        Ref<AnimPlayback>,
        Option<&mut GltfAnimBinding>,
    )>,
    children_q: Query<&Children>,
    mut players_q: Query<(&mut AnimationPlayer, Option<&mut AnimationTransitions>)>,
) {
    let (Some(server), Some(gltfs), Some(graphs)) =
        (server.as_deref(), gltfs.as_deref(), graphs.as_deref_mut())
    else {
        return;
    };

    for (root_ent, src, ap, binding_opt) in &mut roots {
        let path_str = src.path.as_str();
        if path_str.is_empty() {
            continue;
        }

        let Some(mut binding) = binding_opt else {
            let gltf_handle = server.load::<Gltf>(path_str.to_owned());
            commands.entity(root_ent).insert(GltfAnimBinding {
                path: src.path,
                gltf: gltf_handle,
                graph: None,
                nodes: Vec::new(),
                bound_player: None,
            });
            continue;
        };

        if binding.path != src.path {
            binding.path = src.path;
            binding.gltf = server.load::<Gltf>(path_str.to_owned());
            binding.graph = None;
            binding.nodes.clear();
            binding.bound_player = None;
            continue;
        }

        if binding.graph.is_none() {
            let Some(gltf_asset) = gltfs.get(&binding.gltf) else {
                continue;
            };
            if gltf_asset.animations.is_empty() {
                continue;
            }
            let (graph, nodes) =
                AnimationGraph::from_clips(gltf_asset.animations.iter().cloned());
            binding.graph = Some(graphs.add(graph));
            binding.nodes = nodes;
        }

        if binding.nodes.is_empty() {
            continue;
        }

        let mut just_bound = false;
        let player_ent = match binding.bound_player {
            Some(p) if players_q.contains(p) => p,
            _ => {
                let Some(found) =
                    find_descendant_animation_player(root_ent, &children_q, &players_q)
                else {
                    continue;
                };
                if let Some(ref graph_handle) = binding.graph {
                    commands
                        .entity(found)
                        .insert(AnimationGraphHandle(graph_handle.clone()));
                }
                binding.bound_player = Some(found);
                just_bound = true;
                found
            }
        };

        if !just_bound && !ap.is_changed() {
            continue;
        }

        let clip_idx = (ap.clip_index as usize) % binding.nodes.len();
        let node = binding.nodes[clip_idx];
        let repeat = if ap.repeat != 0 {
            RepeatAnimation::Forever
        } else {
            RepeatAnimation::Never
        };
        let transition_dur = if just_bound {
            Duration::ZERO
        } else {
            safe_transition_duration(ap.transition_secs)
        };

        if let Ok((mut player, transitions_opt)) = players_q.get_mut(player_ent) {
            if let Some(mut transitions) = transitions_opt {
                let is_different = transitions.get_main_animation() != Some(node);
                let active = if is_different {
                    transitions.play(&mut player, node, transition_dur)
                } else {
                    player.play(node)
                };
                active.set_speed(ap.speed).set_repeat(repeat);
                if ap.playing != 0 {
                    active.resume();
                } else {
                    active.pause();
                }
            } else {
                let mut transitions = AnimationTransitions::new();
                let active = transitions.play(&mut player, node, transition_dur);
                active.set_speed(ap.speed).set_repeat(repeat);
                if ap.playing != 0 {
                    active.resume();
                } else {
                    active.pause();
                }
                commands.entity(player_ent).insert(transitions);
            }
        }
    }
}
