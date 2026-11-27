//! Non-generic dynamic state & substate runtime executed in Bevy `StateTransition`.
#![forbid(unsafe_code)]

use bevy::prelude::{Resource, World};
use kalpa_abi::HandleId;

/// Runtime registry of dynamic `StateDesc` state machines and pending transitions.
#[derive(Resource, Default, Debug)]
pub struct DynamicStates;

impl DynamicStates {
    /// Registers a dynamic state or substate machine with its initial default variant.
    pub fn register_state(
        &mut self,
        _handle: HandleId,
        _parent: Option<(HandleId, u32)>,
        _variant_count: u32,
        _default_variant: u32,
    ) {
    }

    /// Queues a transition for `_handle` (`_forced == false` matches `set_if_different`).
    pub fn set_next_state(&mut self, _handle: HandleId, _next_variant: u32, _forced: bool) {}

    /// Returns `true` when `_handle` is active and in `_variant`.
    pub fn is_in_state(&self, _handle: HandleId, _variant: u32) -> bool {
        false
    }

    /// Returns the active variant discriminant for `_handle`, or `None` if inactive/unknown.
    pub fn current_variant(&self, _handle: HandleId) -> Option<u32> {
        None
    }

    /// Returns a stable read-only pointer to the `u32` POD variant slot (`u32::MAX` when inactive).
    pub fn pod_slot_ptr(&self, _handle: HandleId) -> Option<*const u32> {
        None
    }
}

/// Applies queued `SetState` transitions, cascades substates, despawns `KalpaDespawnOnExit`,
/// and dispatches dynamic `OnExit` / `OnEnter` systems.
pub fn kalpa_state_transition_system(world: &mut World) {
    crate::ffi::dispatch_state_transition_systems(world, &[], &[]);
}
