//! Skeletal / curve animation playback synchronization (`bevy_animation`).
#![forbid(unsafe_code)]

use core::time::Duration;

use bevy_animation::{
    AnimationPlayer, RepeatAnimation,
    graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex, AnimationNodeType},
    transition::AnimationTransitions,
};
use bevy_asset::Assets;
use bevy_ecs::change_detection::ContiguousRef;
use bevy_ecs::prelude::*;
use bevy_ecs::system::SystemParam;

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
