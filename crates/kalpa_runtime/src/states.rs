//! Non-generic dynamic state & substate runtime executed inside Bevy's `StateTransition` schedule.
//!
//! # Intent
//!
//! Give `.kratu` scripts and native `.cdylib` modules Bevy-style `state`, `substate`, `OnEnter`,
//! `OnExit`, `in_state(...)`, and `DespawnOnExit(...)` semantics even though guest types are
//! discovered at runtime rather than Rust compile time.
//!
//! # How It Delivers
//!
//! ```text
//! Guest CmdBuf::SetState(handle, next, forced)
//!   └─► DynamicStates::set_next_state(...)       (queues PendingTransition)
//!
//! StateTransition :: kalpa_state_transition_system(world)
//!   ├─ 1. Apply root state transitions           (sorted deterministically by HandleId)
//!   ├─ 2. Fixed-point cascade across substates:
//!   │      • parent inactive -> deactivate substate (pod_slot = u32::MAX, record exit)
//!   │      • parent active & substate inactive -> enter pending or default variant
//!   │      • parent active & substate active -> apply pending transition if different/forced
//!   ├─ 3. Despawn entities carrying KalpaDespawnOnExit matching any (state, variant) in `exited`
//!   └─ 4. Dispatch dynamic OnExit / OnEnter systems via crate::ffi::dispatch_state_transition_systems
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Deterministic ordering:** Root transitions execute before substates, sorted by `HandleId`.
//! - **Bounded cascade:** Substate cascading runs at most `handles.len() + 1` iterations so even
//!   a malformed parent cycle terminates cleanly.
//! - **Pointer stability for FFI / JIT reads:** Each state's live discriminant is mirrored into a
//!   heap-allocated `Box<u32>` (`u32::MAX` when inactive). Re-allocating [`DynamicStates`]'s
//!   `HashMap` on hot-reload or new state registration never moves the boxed `u32`, so pointers
//!   returned by [`DynamicStates::pod_slot_ptr`] stay valid for Slot 4 (`res_ptr`) reads.
//! - **Hot-reload preservation:** Re-registering an existing `HandleId` updates metadata while
//!   preserving `current_variant` and `pod_slot` pointer identity.
//!
//! # Outcomes
//!
//! - Exiting a state cleanly cascades deactivation to nested substates, despawns scoped
//!   [`KalpaDespawnOnExit`] entities, and runs `OnExit` hooks before `OnEnter` hooks.
//!
//! # Examples
//!
//! ```rust,ignore
//! let mut states = DynamicStates::default();
//! states.register_state(game_h, None, 2, 0);
//! states.register_state(pause_h, Some((game_h, 1)), 2, 0);
//! states.set_next_state(game_h, 1, false);
//! // Inside StateTransition: kalpa_state_transition_system(&mut world) activates Game::1 and Pause::0.
//! ```
#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy::ecs::query::QueryState;
use bevy::prelude::{Entity, Resource, World};
use kalpa_abi::HandleId;

use crate::types::{DynamicStateInfo, KalpaDespawnOnExit};

/// Sentinel stored in [`StateEntry::pod_slot`] whenever a state or substate is inactive.
const INACTIVE_POD_VARIANT: u32 = u32::MAX;

/// Queued state transition waiting for the next `StateTransition` schedule pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PendingTransition {
    variant: u32,
    /// When `false`, transitioning to the currently active variant is a no-op (`set_if_different`).
    forced: bool,
}

/// Parent state activation requirement for a dynamic substate (`parent == variant`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ParentCondition {
    /// Parent state [`HandleId`].
    state: HandleId,
    /// Required active variant discriminant on `state`.
    variant: u32,
}

/// Ordered lists of `(state_handle, variant)` exits and entries produced in one transition tick.
#[derive(Default, Debug)]
struct TransitionLog {
    /// Variants exited during this `StateTransition` pass (`OnExit` + `KalpaDespawnOnExit`).
    exited: Vec<(HandleId, u32)>,
    /// Variants entered during this `StateTransition` pass (`OnEnter`).
    entered: Vec<(HandleId, u32)>,
}

impl TransitionLog {
    /// Returns `true` when neither exits nor entries occurred in this tick.
    #[inline]
    fn is_empty(&self) -> bool {
        self.exited.is_empty() && self.entered.is_empty()
    }

    /// Clears recorded transitions while retaining allocated `Vec` capacity for reuse.
    #[inline]
    fn clear(&mut self) {
        self.exited.clear();
        self.entered.clear();
    }
}

/// Internal runtime record for one dynamic state or substate machine.
#[derive(Debug)]
struct StateEntry {
    name: String,
    variant_names: Vec<String>,
    current_variant: Option<u32>,
    pending: Option<PendingTransition>,
    parent: Option<ParentCondition>,
    variant_count: u32,
    default_variant: u32,
    /// Heap-boxed POD mirror (`u32::MAX` when inactive) giving FFI/JIT a stable `*const u32`.
    pod_slot: Box<u32>,
}

impl StateEntry {
    /// Transitions into `next`, syncing `pod_slot` and recording exit/enter events.
    fn enter_variant(&mut self, handle: HandleId, next: u32, log: &mut TransitionLog) {
        if let Some(old) = self.current_variant.replace(next) {
            log.exited.push((handle, old));
        }
        *self.pod_slot = next;
        log.entered.push((handle, next));
    }

    /// Applies `self.pending` if present and either `forced` or targeting a new variant.
    fn apply_pending(&mut self, handle: HandleId, log: &mut TransitionLog) -> bool {
        let Some(req) = self.pending.take() else {
            return false;
        };
        if req.forced || self.current_variant != Some(req.variant) {
            self.enter_variant(handle, req.variant, log);
            true
        } else {
            false
        }
    }

    /// Deactivates a substate whose parent exited its required variant, clearing pending work.
    fn deactivate(&mut self, handle: HandleId, log: &mut TransitionLog) -> bool {
        self.pending = None;
        let Some(old) = self.current_variant.take() else {
            return false;
        };
        *self.pod_slot = INACTIVE_POD_VARIANT;
        log.exited.push((handle, old));
        true
    }
}

#[derive(Default)]
struct DespawnQueryCache(Option<QueryState<(Entity, &'static KalpaDespawnOnExit)>>);

impl core::fmt::Debug for DespawnQueryCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("DespawnQueryCache")
            .field(&self.0.is_some())
            .finish()
    }
}

/// Runtime registry of dynamic `StateDesc` state machines, substate links, and queued transitions.
#[derive(Resource, Default, Debug)]
pub struct DynamicStates {
    entries: HashMap<HandleId, StateEntry>,
    sorted_handles: Vec<HandleId>,
    has_pending: bool,
    has_substates: bool,
    transition_log: TransitionLog,
    despawn_scratch: Vec<Entity>,
    despawn_query: DespawnQueryCache,
}

impl DynamicStates {
    /// Registers (or updates on hot-reload) a dynamic state or substate machine.
    ///
    /// - Re-registering an existing `handle` updates its metadata (`parent`, `variant_count`,
    ///   `default_variant`) while **preserving** `current_variant` and `pod_slot` pointer identity.
    /// - Registering a brand-new root state (or a substate whose parent is already active in its
    ///   required variant) queues an initial forced entry into `default_variant`.
    pub fn register_state(
        &mut self,
        handle: HandleId,
        parent: Option<(HandleId, u32)>,
        variant_count: u32,
        default_variant: u32,
    ) {
        let parent_cond = parent.map(|(state, variant)| ParentCondition { state, variant });
        if parent_cond.is_some() {
            self.has_substates = true;
        }
        if let Some(existing) = self.entries.get_mut(&handle) {
            existing.parent = parent_cond;
            existing.variant_count = variant_count;
            existing.default_variant = default_variant;
            self.has_pending = true;
            return;
        }

        let should_activate = parent_cond.is_none_or(|p| self.is_in_state(p.state, p.variant));
        let pending = should_activate.then_some(PendingTransition {
            variant: default_variant,
            forced: true,
        });
        if pending.is_some() || parent_cond.is_some() {
            self.has_pending = true;
        }

        self.entries.insert(
            handle,
            StateEntry {
                name: String::new(),
                variant_names: Vec::new(),
                current_variant: None,
                pending,
                parent: parent_cond,
                variant_count,
                default_variant,
                pod_slot: Box::new(INACTIVE_POD_VARIANT),
            },
        );
        if let Err(pos) = self.sorted_handles.binary_search_by_key(&handle.0, |h| h.0) {
            self.sorted_handles.insert(pos, handle);
        }
    }

    /// Stores human-readable state and variant names on an existing state entry.
    ///
    /// When `variant_names` is empty, any previously recorded variant names are preserved.
    pub fn set_state_metadata(
        &mut self,
        handle: HandleId,
        name: impl Into<String>,
        variant_names: Vec<String>,
    ) {
        let Some(entry) = self.entries.get_mut(&handle) else {
            return;
        };
        let next_name = name.into();
        if !next_name.is_empty() {
            entry.name = next_name;
        }
        if !variant_names.is_empty() {
            entry.variant_names = variant_names;
        }
    }

    /// Returns all registered state and substate machines sorted deterministically by [`HandleId`].
    pub fn list_states(&self) -> Vec<DynamicStateInfo> {
        let mut out: Vec<DynamicStateInfo> = self
            .entries
            .iter()
            .map(|(&handle, entry)| DynamicStateInfo {
                handle,
                name: if entry.name.is_empty() {
                    format!("State({})", handle.0)
                } else {
                    entry.name.clone()
                },
                parent: entry.parent.map(|p| (p.state, p.variant)),
                variant_count: entry.variant_count,
                default_variant: entry.default_variant,
                current_variant: entry.current_variant,
                variant_names: entry.variant_names.clone(),
            })
            .collect();
        out.sort_by_key(|s| s.handle.0);
        out
    }

    /// Queues a transition for `handle` to execute on the next `StateTransition` pass.
    ///
    /// Unknown handles or out-of-range variant discriminants (`>= variant_count`) are ignored.
    /// Setting `forced == false` matches Bevy's `NextState::set_if_different`.
    pub fn set_next_state(&mut self, handle: HandleId, next_variant: u32, forced: bool) {
        let Some(entry) = self.entries.get_mut(&handle) else {
            return;
        };
        if entry.variant_count > 0 && next_variant >= entry.variant_count {
            return;
        }
        if !forced && entry.pending.is_none() && entry.current_variant == Some(next_variant) {
            return;
        }
        entry.pending = Some(PendingTransition {
            variant: next_variant,
            forced,
        });
        self.has_pending = true;
    }

    /// Returns `true` when `handle` is currently active and in `variant`.
    pub fn is_in_state(&self, handle: HandleId, variant: u32) -> bool {
        self.entries
            .get(&handle)
            .is_some_and(|e| e.current_variant == Some(variant))
    }

    /// Returns the active variant discriminant for `handle`, or `None` if inactive or unknown.
    pub fn current_variant(&self, handle: HandleId) -> Option<u32> {
        self.entries.get(&handle).and_then(|e| e.current_variant)
    }

    /// Returns a stable read-only pointer to the `u32` POD variant slot (`u32::MAX` when inactive).
    ///
    /// Because the backing `u32` is heap-boxed per state, this pointer remains valid across
    /// `HashMap` resizes and hot-reloads for the lifetime of the [`DynamicStates`] resource.
    pub fn pod_slot_ptr(&self, handle: HandleId) -> Option<*const u32> {
        self.entries
            .get(&handle)
            .map(|e| (&*e.pod_slot) as *const u32)
    }

    /// Applies root transitions first, then cascades substates until reaching a fixed point,
    /// reusing the internal [`TransitionLog`] scratch vectors to avoid per-tick heap churn.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn apply_transitions(&mut self) -> TransitionLog {
        let mut log = core::mem::take(&mut self.transition_log);
        log.clear();
        if !self.has_pending || self.sorted_handles.is_empty() {
            return log;
        }
        self.has_pending = false;

        // Pass 1: Root state machines (no parent condition), in deterministic HandleId order.
        for &handle in &self.sorted_handles {
            if let Some(entry) = self.entries.get_mut(&handle)
                && entry.parent.is_none()
            {
                entry.apply_pending(handle, &mut log);
            }
        }

        // Pass 2: Fixed-point cascade across nested substates (skipped completely when no
        // substates are registered; bounded by `sorted_handles.len() + 1` iterations otherwise).
        if self.has_substates {
            let max_iters = self.sorted_handles.len();
            for _ in 0..=max_iters {
                let mut progress = false;
                for i in 0..self.sorted_handles.len() {
                    let handle = self.sorted_handles[i];
                    progress |= self.step_substate(handle, &mut log);
                }
                if !progress {
                    break;
                }
            }
        }

        log
    }

    /// Advances a single substate by one step once its parent has no pending transition.
    fn step_substate(&mut self, handle: HandleId, log: &mut TransitionLog) -> bool {
        let Some(parent) = self.entries.get(&handle).and_then(|e| e.parent) else {
            return false;
        };

        let (parent_active, parent_pending) =
            self.entries.get(&parent.state).map_or((false, false), |p| {
                (
                    p.current_variant == Some(parent.variant),
                    p.pending.is_some(),
                )
            });

        // Wait until the parent settles in an earlier pass/iteration.
        if parent_pending {
            return false;
        }

        let Some(entry) = self.entries.get_mut(&handle) else {
            return false;
        };

        if !parent_active {
            entry.deactivate(handle, log)
        } else if entry.current_variant.is_none() {
            let next = entry
                .pending
                .take()
                .map_or(entry.default_variant, |req| req.variant);
            entry.enter_variant(handle, next, log);
            true
        } else {
            entry.apply_pending(handle, log)
        }
    }
}

/// Exclusive Bevy system running in `StateTransition` that drives dynamic state lifecycles.
///
/// 1. Applies queued transitions in [`DynamicStates`] and cascades all substates.
/// 2. Despawns every entity tagged with [`KalpaDespawnOnExit`] whose `(state, variant)` exited.
/// 3. Dispatches registered dynamic `OnExit` and `OnEnter` guest systems.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn kalpa_state_transition_system(world: &mut World) {
    let (mut log, cached_qs, mut scratch) = {
        let Some(mut states) = world.get_resource_mut::<DynamicStates>() else {
            return;
        };
        let log = states.apply_transitions();
        if log.is_empty() {
            states.transition_log = log;
            return;
        }
        let qs = if log.exited.is_empty() {
            None
        } else {
            states.despawn_query.0.take()
        };
        let scratch = if log.exited.is_empty() {
            Vec::new()
        } else {
            core::mem::take(&mut states.despawn_scratch)
        };
        (log, qs, scratch)
    };

    if !log.exited.is_empty() {
        let mut qs =
            cached_qs.unwrap_or_else(|| world.query::<(Entity, &'static KalpaDespawnOnExit)>());
        scratch.clear();
        if log.exited.len() == 1 {
            let target = log.exited[0];
            for (entity, marker) in qs.iter(world) {
                if (marker.state, marker.variant) == target {
                    scratch.push(entity);
                }
            }
        } else {
            for (entity, marker) in qs.iter(world) {
                if log.exited.contains(&(marker.state, marker.variant)) {
                    scratch.push(entity);
                }
            }
        }
        // Despawn in reverse order so Bevy table swap-remove pops from the tail without copying rows.
        for entity in scratch.drain(..).rev() {
            let _ = world.despawn(entity);
        }
        if let Some(mut states) = world.get_resource_mut::<DynamicStates>() {
            states.despawn_query.0 = Some(qs);
            states.despawn_scratch = scratch;
        }
    }

    if !log.is_empty() {
        crate::ffi::dispatch_state_transition_systems(world, &log.exited, &log.entered);
    }

    log.clear();
    if let Some(mut states) = world.get_resource_mut::<DynamicStates>() {
        states.transition_log = log;
    }
}

/// Unit tests verifying [`DynamicStates`] root entry, substate cascade, `KalpaDespawnOnExit`,
/// hot-reload preservation, and `Box<u32>` POD slot pointer stability.
#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies root initial entry, `KalpaDespawnOnExit` despawn, substate activation/deactivation
    /// cascading, hot-reload state preservation, and `Box<u32>` POD slot pointer stability across
    /// `HashMap` reallocations.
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
            assert_eq!(*st.entries[&pause].pod_slot, INACTIVE_POD_VARIANT);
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

    /// Verifies non-forced same-variant no-op, forced re-transition, out-of-range variant/unknown
    /// handle safety, multi-level substate cascade + multi-state `KalpaDespawnOnExit`, and cycle termination.
    #[test]
    fn forced_transitions_nested_substates_multi_despawn_and_cycles() {
        let mut world = World::new();
        let mut states = DynamicStates::default();

        let root = HandleId(10);
        let sub1 = HandleId(11);
        let sub2 = HandleId(12);
        states.register_state(root, None, 3, 0);
        states.register_state(sub1, Some((root, 1)), 2, 0);
        states.register_state(sub2, Some((sub1, 1)), 2, 0);
        states.set_state_metadata(root, "RootState", vec!["A".into(), "B".into(), "C".into()]);
        world.insert_resource(states);

        // Initial enter -> RootState(0).
        kalpa_state_transition_system(&mut world);
        assert!(world.resource::<DynamicStates>().is_in_state(root, 0));

        // Non-forced same-variant transition is a no-op (does NOT despawn KalpaDespawnOnExit).
        let keep_on_noop = world
            .spawn(KalpaDespawnOnExit {
                state: root,
                variant: 0,
            })
            .id();
        {
            let mut st = world.resource_mut::<DynamicStates>();
            st.set_next_state(root, 0, false);
            // Out-of-range variant and unknown handle are safely ignored.
            st.set_next_state(root, 99, true);
            st.set_next_state(HandleId(999), 0, true);
        }
        kalpa_state_transition_system(&mut world);
        assert!(world.get_entity(keep_on_noop).is_ok());

        // Forced same-variant transition re-exits and re-enters, despawning `keep_on_noop`.
        world
            .resource_mut::<DynamicStates>()
            .set_next_state(root, 0, true);
        kalpa_state_transition_system(&mut world);
        assert!(world.get_entity(keep_on_noop).is_err());

        // Enter root(1) -> sub1(0); then sub1(1) -> sub2(0).
        world
            .resource_mut::<DynamicStates>()
            .set_next_state(root, 1, false);
        kalpa_state_transition_system(&mut world);
        world
            .resource_mut::<DynamicStates>()
            .set_next_state(sub1, 1, false);
        kalpa_state_transition_system(&mut world);
        {
            let st = world.resource::<DynamicStates>();
            assert!(st.is_in_state(root, 1));
            assert!(st.is_in_state(sub1, 1));
            assert!(st.is_in_state(sub2, 0));
        }

        // Spawn entities scoped to root(1), sub1(1), sub2(0), and unaffected root(2).
        let d_root = world
            .spawn(KalpaDespawnOnExit {
                state: root,
                variant: 1,
            })
            .id();
        let d_sub1 = world
            .spawn(KalpaDespawnOnExit {
                state: sub1,
                variant: 1,
            })
            .id();
        let d_sub2 = world
            .spawn(KalpaDespawnOnExit {
                state: sub2,
                variant: 0,
            })
            .id();
        let survivor = world
            .spawn(KalpaDespawnOnExit {
                state: root,
                variant: 2,
            })
            .id();

        // Transition root 1 -> 2 cascades deactivation through sub1 and sub2 and despawns all 3.
        world
            .resource_mut::<DynamicStates>()
            .set_next_state(root, 2, false);
        kalpa_state_transition_system(&mut world);
        assert!(world.get_entity(d_root).is_err());
        assert!(world.get_entity(d_sub1).is_err());
        assert!(world.get_entity(d_sub2).is_err());
        assert!(world.get_entity(survivor).is_ok());

        let list = world.resource::<DynamicStates>().list_states();
        assert_eq!(list[0].handle, root);
        assert_eq!(list[0].name, "RootState");
        assert_eq!(list[1].name, "State(11)");

        // Malformed cyclic substate parents terminate cleanly within bounded iterations.
        let cyc_a = HandleId(100);
        let cyc_b = HandleId(101);
        {
            let mut st = world.resource_mut::<DynamicStates>();
            st.register_state(cyc_a, Some((cyc_b, 0)), 2, 0);
            st.register_state(cyc_b, Some((cyc_a, 0)), 2, 0);
        }
        kalpa_state_transition_system(&mut world);
        assert_eq!(
            world.resource::<DynamicStates>().current_variant(cyc_a),
            None
        );
        assert_eq!(
            world.resource::<DynamicStates>().current_variant(cyc_b),
            None
        );
    }
}
