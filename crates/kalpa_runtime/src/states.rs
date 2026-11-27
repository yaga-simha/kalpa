//! Non-generic dynamic state & substate runtime executed in Bevy `StateTransition`.
#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy::prelude::{Entity, Resource, World};
use kalpa_abi::HandleId;

use crate::types::KalpaDespawnOnExit;

type TransitionPairs = (Vec<(HandleId, u32)>, Vec<(HandleId, u32)>);

#[derive(Debug)]
struct StateEntry {
    current_variant: Option<u32>,
    pending_variant: Option<(u32, bool)>,
    parent: Option<(HandleId, u32)>,
    variant_count: u32,
    default_variant: u32,
    pod_slot: Box<u32>,
}

/// Runtime registry of dynamic `StateDesc` state machines and pending transitions.
#[derive(Resource, Default, Debug)]
pub struct DynamicStates {
    entries: HashMap<HandleId, StateEntry>,
}

impl DynamicStates {
    /// Registers a dynamic state or substate machine with its initial default variant.
    pub fn register_state(
        &mut self,
        handle: HandleId,
        parent: Option<(HandleId, u32)>,
        variant_count: u32,
        default_variant: u32,
    ) {
        if let Some(existing) = self.entries.get_mut(&handle) {
            existing.parent = parent;
            existing.variant_count = variant_count;
            existing.default_variant = default_variant;
            return;
        }

        let parent_active = parent.is_some_and(|(p_handle, p_var)| {
            self.entries
                .get(&p_handle)
                .is_some_and(|p| p.current_variant == Some(p_var))
        });

        let pending_variant = if parent.is_none() || parent_active {
            Some((default_variant, true))
        } else {
            None
        };

        self.entries.insert(
            handle,
            StateEntry {
                current_variant: None,
                pending_variant,
                parent,
                variant_count,
                default_variant,
                pod_slot: Box::new(u32::MAX),
            },
        );
    }

    /// Queues a transition for `handle` (`forced == false` matches `set_if_different`).
    pub fn set_next_state(&mut self, handle: HandleId, next_variant: u32, forced: bool) {
        let Some(entry) = self.entries.get_mut(&handle) else {
            return;
        };
        if entry.variant_count > 0 && next_variant >= entry.variant_count {
            return;
        }
        entry.pending_variant = Some((next_variant, forced));
    }

    /// Returns `true` when `handle` is active and in `variant`.
    pub fn is_in_state(&self, handle: HandleId, variant: u32) -> bool {
        self.entries
            .get(&handle)
            .is_some_and(|e| e.current_variant == Some(variant))
    }

    /// Returns the active variant discriminant for `handle`, or `None` if inactive/unknown.
    pub fn current_variant(&self, handle: HandleId) -> Option<u32> {
        self.entries.get(&handle).and_then(|e| e.current_variant)
    }

    /// Returns a stable read-only pointer to the `u32` POD variant slot (`u32::MAX` when inactive).
    pub fn pod_slot_ptr(&self, handle: HandleId) -> Option<*const u32> {
        self.entries
            .get(&handle)
            .map(|e| (&*e.pod_slot) as *const u32)
    }

    fn apply_transitions(&mut self) -> TransitionPairs {
        let mut exited = Vec::new();
        let mut entered = Vec::new();
        let mut handles: Vec<HandleId> = self.entries.keys().copied().collect();
        handles.sort_by_key(|h| h.0);

        // 1. Apply root state transitions first.
        for &handle in &handles {
            let Some(entry) = self.entries.get_mut(&handle) else {
                continue;
            };
            if entry.parent.is_some() {
                continue;
            }
            if let Some((next, forced)) = entry.pending_variant.take()
                && (forced || entry.current_variant != Some(next))
            {
                if let Some(old) = entry.current_variant {
                    exited.push((handle, old));
                }
                entry.current_variant = Some(next);
                *entry.pod_slot = next;
                entered.push((handle, next));
            }
        }

        // 2. Cascade substates & apply active substate transitions until fixed point.
        for _ in 0..=handles.len() {
            let mut progress = false;
            for &handle in &handles {
                let Some((p_handle, p_var)) = self.entries.get(&handle).and_then(|e| e.parent)
                else {
                    continue;
                };
                let (parent_active, parent_pending) = self
                    .entries
                    .get(&p_handle)
                    .map(|p| {
                        (
                            p.current_variant == Some(p_var),
                            p.pending_variant.is_some(),
                        )
                    })
                    .unwrap_or((false, false));
                if parent_pending {
                    continue;
                }
                let Some(entry) = self.entries.get_mut(&handle) else {
                    continue;
                };
                if !parent_active {
                    entry.pending_variant = None;
                    if let Some(old) = entry.current_variant.take() {
                        *entry.pod_slot = u32::MAX;
                        exited.push((handle, old));
                        progress = true;
                    }
                } else if entry.current_variant.is_none() {
                    let next = entry
                        .pending_variant
                        .take()
                        .map(|(v, _)| v)
                        .unwrap_or(entry.default_variant);
                    entry.current_variant = Some(next);
                    *entry.pod_slot = next;
                    entered.push((handle, next));
                    progress = true;
                } else if let Some((next, forced)) = entry.pending_variant.take()
                    && (forced || entry.current_variant != Some(next))
                {
                    if let Some(old) = entry.current_variant {
                        exited.push((handle, old));
                    }
                    entry.current_variant = Some(next);
                    *entry.pod_slot = next;
                    entered.push((handle, next));
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }

        (exited, entered)
    }
}

/// Applies queued `SetState` transitions, cascades substates, despawns `KalpaDespawnOnExit`,
/// and dispatches dynamic `OnExit` / `OnEnter` systems.
pub fn kalpa_state_transition_system(world: &mut World) {
    let (exited, entered) = {
        let Some(mut states) = world.get_resource_mut::<DynamicStates>() else {
            return;
        };
        states.apply_transitions()
    };

    if !exited.is_empty() {
        let mut to_despawn = Vec::new();
        let mut query = world.query::<(Entity, &KalpaDespawnOnExit)>();
        for (entity, marker) in query.iter(world) {
            if exited.contains(&(marker.state, marker.variant)) {
                to_despawn.push(entity);
            }
        }
        for entity in to_despawn {
            let _ = world.despawn(entity);
        }
    }

    if !exited.is_empty() || !entered.is_empty() {
        crate::ffi::dispatch_state_transition_systems(world, &exited, &entered);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_initial_enter_hot_reload_and_substate_cascade() {
        let mut world = World::new();
        let mut states = DynamicStates::default();

        let game = HandleId(1);
        let pause = HandleId(2);
        states.register_state(game, None, 2, 0);
        states.register_state(pause, Some((game, 1)), 2, 0);

        let game_slot = states.pod_slot_ptr(game).expect("game slot");
        let pause_slot = states.pod_slot_ptr(pause).expect("pause slot");
        world.insert_resource(states);

        // First transition enters default root variant 0; substate remains inactive.
        kalpa_state_transition_system(&mut world);
        {
            let st = world.resource::<DynamicStates>();
            assert!(st.is_in_state(game, 0));
            assert_eq!(st.current_variant(pause), None);
            assert_eq!(st.pod_slot_ptr(game), Some(game_slot));
            assert_eq!(st.pod_slot_ptr(pause), Some(pause_slot));
            assert_eq!(*st.entries[&game].pod_slot, 0);
            assert_eq!(*st.entries[&pause].pod_slot, u32::MAX);
        }

        // Spawn entity with KalpaDespawnOnExit(game, 0) and transition game 0 -> 1.
        let doomed = world
            .spawn(KalpaDespawnOnExit {
                state: game,
                variant: 0,
            })
            .id();
        world
            .resource_mut::<DynamicStates>()
            .set_next_state(game, 1, false);
        kalpa_state_transition_system(&mut world);

        assert!(
            world.get_entity(doomed).is_err(),
            "entity should despawn on exit"
        );
        {
            let st = world.resource::<DynamicStates>();
            assert!(st.is_in_state(game, 1));
            assert!(st.is_in_state(pause, 0));
        }

        // Hot-reload preserves current_variant; new SubState while parent is in parent_variant activates.
        let hud = HandleId(3);
        {
            let mut st = world.resource_mut::<DynamicStates>();
            st.register_state(game, None, 3, 0);
            assert!(st.is_in_state(game, 1));
            st.register_state(hud, Some((game, 1)), 2, 1);
            // Register extra states to force HashMap reallocation; Box<u32> slot pointer remains stable.
            for i in 10..64 {
                st.register_state(HandleId(i), None, 2, 0);
            }
            assert_eq!(st.pod_slot_ptr(game), Some(game_slot));
        }
        kalpa_state_transition_system(&mut world);
        assert!(world.resource::<DynamicStates>().is_in_state(hud, 1));

        // Transition game 1 -> 0 deactivates both pause and hud substates.
        world
            .resource_mut::<DynamicStates>()
            .set_next_state(game, 0, false);
        kalpa_state_transition_system(&mut world);
        let st = world.resource::<DynamicStates>();
        assert!(st.is_in_state(game, 0));
        assert_eq!(st.current_variant(pause), None);
        assert_eq!(st.current_variant(hud), None);
    }
}
