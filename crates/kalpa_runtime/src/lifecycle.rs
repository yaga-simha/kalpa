//! Plugin lifecycle, `ModLifecycleFlush`, `OncePre`/`OncePost` anchors, and `SimTransport` gating.
#![forbid(unsafe_code)]

use bevy::ecs::schedule::SystemSet;
use bevy::prelude::{App, IntoScheduleConfigs, Plugin, Res, Update};
use kalpa_sync::KalpaSyncPlugin;

use crate::ffi::{
    init_ffi_resources, once_queue_non_empty, run_mod_lifecycle_flush, run_once_queue,
};
use crate::states::{DynamicStates, kalpa_state_transition_system};
use crate::types::{
    ExternalSetRegistry, FrameTime, InputSnapshot, KalpaAppExt, KalpaPlugin, LogRingBuffer,
    ModLifecycleFlush, OncePhase, ScheduleControl, SimTransport, TransformLayoutRes,
};

impl Plugin for KalpaPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(KalpaSyncPlugin)
            .init_resource::<DynamicStates>()
            .init_resource::<SimTransport>()
            .init_resource::<ScheduleControl>()
            .init_resource::<LogRingBuffer>()
            .init_resource::<FrameTime>()
            .init_resource::<InputSnapshot>()
            .init_resource::<TransformLayoutRes>()
            .init_resource::<ExternalSetRegistry>();

        init_ffi_resources(app);

        app.add_systems(ModLifecycleFlush, run_mod_lifecycle_flush)
            .add_systems(
                Update,
                (|world: &mut bevy::prelude::World| {
                    run_once_queue(world, "Update", OncePhase::Post);
                })
                .run_if(|world: &bevy::prelude::World| {
                    once_queue_non_empty(world, "Update", OncePhase::Post)
                }),
            );

        let _ = kalpa_state_transition_system as fn(&mut bevy::prelude::World);
    }
}

impl KalpaAppExt for App {
    fn register_kalpa_external_set<S: SystemSet + Clone>(
        &mut self,
        schedule_name: &'static str,
        name: &'static str,
        set: S,
    ) -> &mut Self {
        self.world_mut()
            .get_resource_or_init::<ExternalSetRegistry>()
            .insert(schedule_name, name, set.intern());
        self
    }
}

/// Run condition gating `FixedUpdate` / simulation schedules via [`SimTransport`].
pub fn sim_should_run(transport: Res<SimTransport>) -> bool {
    !transport.paused || transport.step_once
}
