//! Plugin lifecycle, `ModLifecycleFlush`, `OncePre`/`OncePost` anchors, contextual
//! `FrameTime` / `InputSnapshot` refresh, `EntityName` sync, and `SimTransport` gating.
#![forbid(unsafe_code)]

use bevy::app::{FixedFirst, FixedLast, MainScheduleOrder};
use bevy::ecs::message::{MessageCursor, Messages};
use bevy::ecs::schedule::{ScheduleLabel, SystemSet};
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::input::mouse::{MouseButton, MouseMotion, MouseWheel};
use bevy::prelude::{
    App, Changed, Commands, DetectChanges, Entity, First, Fixed, FixedUpdate, IntoScheduleConfigs,
    Last, Local, Name, Or, Plugin, PostUpdate, PreUpdate, Query, Res, ResMut, Resource, Startup,
    StateTransition, Time, Update, Virtual, Window, World,
};
use kalpa_abi::InlineStr;
use kalpa_sync::KalpaSyncPlugin;

use crate::ffi::{
    init_ffi_resources, once_queue_non_empty, run_mod_lifecycle_flush, run_once_queue,
};
use crate::states::{DynamicStates, kalpa_state_transition_system};
use crate::types::{
    EntityName, ExternalSetRegistry, FrameTime, InputSnapshot, KalpaAppExt, KalpaDynamicSet,
    KalpaPlugin, LogRingBuffer, ModLifecycleFlush, OncePhase, ScheduleControl, SimTransport,
    TransformLayoutRes,
};

#[derive(Resource, Default, Copy, Clone)]
struct VirtualFrameTimeSnapshot(FrameTime);

fn register_once_anchors<L: ScheduleLabel + Clone>(
    app: &mut App,
    schedule: L,
    sched_name: &'static str,
) {
    app.add_systems(
        schedule.clone(),
        (move |world: &mut World| run_once_queue(world, sched_name, OncePhase::Pre))
            .before(KalpaDynamicSet)
            .run_if(move |world: &World| once_queue_non_empty(world, sched_name, OncePhase::Pre)),
    )
    .add_systems(
        schedule,
        (move |world: &mut World| run_once_queue(world, sched_name, OncePhase::Post))
            .after(KalpaDynamicSet)
            .run_if(move |world: &World| once_queue_non_empty(world, sched_name, OncePhase::Post)),
    );
}

impl Plugin for KalpaPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(KalpaSyncPlugin)
            .init_resource::<DynamicStates>()
            .init_resource::<SimTransport>()
            .init_resource::<ScheduleControl>()
            .init_resource::<LogRingBuffer>()
            .init_resource::<FrameTime>()
            .init_resource::<VirtualFrameTimeSnapshot>()
            .init_resource::<InputSnapshot>()
            .init_resource::<TransformLayoutRes>()
            .init_resource::<ExternalSetRegistry>();

        init_ffi_resources(app);
        crate::assets::register_kalpa_assets(app);

        if let Some(mut order) = app.world_mut().get_resource_mut::<MainScheduleOrder>() {
            order.insert_after(Last, ModLifecycleFlush);
        } else {
            let mut order = MainScheduleOrder::default();
            order.insert_after(Last, ModLifecycleFlush);
            app.insert_resource(order);
        }
        app.init_schedule(ModLifecycleFlush);

        app.add_systems(ModLifecycleFlush, run_mod_lifecycle_flush)
            .add_systems(StateTransition, kalpa_state_transition_system)
            .add_systems(First, refresh_virtual_frame_time)
            .add_systems(FixedFirst, refresh_fixed_frame_time)
            .add_systems(FixedLast, restore_virtual_frame_time)
            .add_systems(PreUpdate, refresh_input_snapshot)
            .add_systems(PostUpdate, sync_entity_names)
            .add_systems(Last, clear_step_once)
            .configure_sets(FixedUpdate, KalpaDynamicSet.run_if(sim_should_run));

        register_once_anchors(app, Startup, "Startup");
        register_once_anchors(app, PreUpdate, "PreUpdate");
        register_once_anchors(app, Update, "Update");
        register_once_anchors(app, FixedUpdate, "FixedUpdate");
        register_once_anchors(app, PostUpdate, "PostUpdate");
        register_once_anchors(app, Last, "Last");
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

fn clear_step_once(mut transport: ResMut<SimTransport>) {
    if transport.step_once {
        transport.step_once = false;
    }
}

fn refresh_virtual_frame_time(
    mut frame_time: ResMut<FrameTime>,
    mut snapshot: ResMut<VirtualFrameTimeSnapshot>,
    virtual_time: Option<Res<Time<Virtual>>>,
    fixed_time: Option<Res<Time<Fixed>>>,
) {
    if let Some(vt) = virtual_time {
        frame_time.dt = vt.delta_secs();
        frame_time.elapsed = vt.elapsed_secs_f64();
    }
    if let Some(ft) = fixed_time {
        frame_time.fixed_dt = ft.timestep().as_secs_f32();
    }
    frame_time.frame = frame_time.frame.wrapping_add(1);
    snapshot.0 = *frame_time;
}

fn refresh_fixed_frame_time(
    mut frame_time: ResMut<FrameTime>,
    fixed_time: Option<Res<Time<Fixed>>>,
) {
    if let Some(ft) = fixed_time {
        frame_time.dt = ft.delta_secs();
        frame_time.fixed_dt = ft.timestep().as_secs_f32();
        frame_time.elapsed = ft.elapsed_secs_f64();
    }
}

fn restore_virtual_frame_time(
    mut frame_time: ResMut<FrameTime>,
    snapshot: Res<VirtualFrameTimeSnapshot>,
) {
    *frame_time = snapshot.0;
}

fn key_code_bit(key: KeyCode) -> Option<usize> {
    use KeyCode::*;
    let idx = match key {
        KeyA => 0,
        KeyB => 1,
        KeyC => 2,
        KeyD => 3,
        KeyE => 4,
        KeyF => 5,
        KeyG => 6,
        KeyH => 7,
        KeyI => 8,
        KeyJ => 9,
        KeyK => 10,
        KeyL => 11,
        KeyM => 12,
        KeyN => 13,
        KeyO => 14,
        KeyP => 15,
        KeyQ => 16,
        KeyR => 17,
        KeyS => 18,
        KeyT => 19,
        KeyU => 20,
        KeyV => 21,
        KeyW => 22,
        KeyX => 23,
        KeyY => 24,
        KeyZ => 25,
        Digit0 => 26,
        Digit1 => 27,
        Digit2 => 28,
        Digit3 => 29,
        Digit4 => 30,
        Digit5 => 31,
        Digit6 => 32,
        Digit7 => 33,
        Digit8 => 34,
        Digit9 => 35,
        ArrowUp => 36,
        ArrowDown => 37,
        ArrowLeft => 38,
        ArrowRight => 39,
        Space => 40,
        Enter => 41,
        Escape => 42,
        Backspace => 43,
        Tab => 44,
        ShiftLeft => 45,
        ShiftRight => 46,
        ControlLeft => 47,
        ControlRight => 48,
        AltLeft => 49,
        AltRight => 50,
        SuperLeft => 51,
        SuperRight => 52,
        F1 => 53,
        F2 => 54,
        F3 => 55,
        F4 => 56,
        F5 => 57,
        F6 => 58,
        F7 => 59,
        F8 => 60,
        F9 => 61,
        F10 => 62,
        F11 => 63,
        F12 => 64,
        Minus => 65,
        Equal => 66,
        BracketLeft => 67,
        BracketRight => 68,
        Backslash => 69,
        Semicolon => 70,
        Quote => 71,
        Backquote => 72,
        Comma => 73,
        Period => 74,
        Slash => 75,
        Delete => 76,
        Home => 77,
        End => 78,
        PageUp => 79,
        PageDown => 80,
        CapsLock => 81,
        _ => return None,
    };
    Some(idx)
}

fn mouse_button_bit(btn: MouseButton) -> Option<u32> {
    match btn {
        MouseButton::Left => Some(0),
        MouseButton::Right => Some(1),
        MouseButton::Middle => Some(2),
        MouseButton::Back => Some(3),
        MouseButton::Forward => Some(4),
        MouseButton::Other(n) if n < 27 => Some(5 + u32::from(n)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn refresh_input_snapshot(
    mut snapshot: ResMut<InputSnapshot>,
    keys: Option<Res<ButtonInput<KeyCode>>>,
    mouse_buttons: Option<Res<ButtonInput<MouseButton>>>,
    windows: Query<&Window>,
    motion_msgs: Option<Res<Messages<MouseMotion>>>,
    mut motion_cursor: Local<MessageCursor<MouseMotion>>,
    wheel_msgs: Option<Res<Messages<MouseWheel>>>,
    mut wheel_cursor: Local<MessageCursor<MouseWheel>>,
) {
    snapshot.keys_down = [0; 4];
    snapshot.keys_just_pressed = [0; 4];
    if let Some(keys) = keys {
        for &key in keys.get_pressed() {
            if let Some(bit) = key_code_bit(key) {
                snapshot.keys_down[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        for &key in keys.get_just_pressed() {
            if let Some(bit) = key_code_bit(key) {
                snapshot.keys_just_pressed[bit / 64] |= 1u64 << (bit % 64);
            }
        }
    }

    snapshot.mouse_buttons = 0;
    if let Some(buttons) = mouse_buttons {
        for &btn in buttons.get_pressed() {
            if let Some(bit) = mouse_button_bit(btn) {
                snapshot.mouse_buttons |= 1u32 << bit;
            }
        }
    }

    if let Some(pos) = windows.iter().find_map(Window::cursor_position) {
        snapshot.cursor_pos = [pos.x, pos.y];
    }

    let mut delta = [0.0f32; 2];
    if let Some(msgs) = motion_msgs {
        for ev in motion_cursor.read(&msgs) {
            delta[0] += ev.delta.x;
            delta[1] += ev.delta.y;
        }
    }
    snapshot.cursor_delta = delta;

    let mut scroll = [0.0f32; 2];
    if let Some(msgs) = wheel_msgs {
        for ev in wheel_cursor.read(&msgs) {
            scroll[0] += ev.x;
            scroll[1] += ev.y;
        }
    }
    snapshot.scroll_delta = scroll;
}

#[allow(clippy::type_complexity)]
fn sync_entity_names(
    mut commands: Commands,
    mut query: Query<
        (Entity, Option<&mut EntityName>, Option<&mut Name>),
        Or<(Changed<EntityName>, Changed<Name>)>,
    >,
) {
    for (entity, ent_name, bevy_name) in &mut query {
        match (ent_name, bevy_name) {
            (Some(mut en), Some(mut bn)) => {
                if en.0.as_str() == bn.as_str() {
                    continue;
                }
                if bn.is_changed() && !en.is_changed() {
                    let trunc = InlineStr::<64>::from_str_trunc(bn.as_str());
                    if en.0 != trunc {
                        en.0 = trunc;
                    }
                } else {
                    *bn = Name::new(en.0.as_str().to_owned());
                }
            }
            (Some(en), None) => {
                commands
                    .entity(entity)
                    .insert(Name::new(en.0.as_str().to_owned()));
            }
            (None, Some(bn)) => {
                commands
                    .entity(entity)
                    .insert(EntityName(InlineStr::from_str_trunc(bn.as_str())));
            }
            (None, None) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::time::Duration;

    #[test]
    fn sim_transport_gates_and_clears_step_once() {
        let mut app = App::new();
        app.add_plugins(KalpaPlugin::default());

        app.world_mut().insert_resource(SimTransport {
            paused: true,
            step_once: true,
        });
        assert!(
            app.world_mut()
                .run_system_cached(sim_should_run)
                .expect("run")
        );

        app.world_mut().run_schedule(Last);
        let t = app.world().resource::<SimTransport>();
        assert!(t.paused);
        assert!(!t.step_once);
        assert!(
            !app.world_mut()
                .run_system_cached(sim_should_run)
                .expect("run")
        );
    }

    #[test]
    fn frame_time_refreshes_contextually_across_first_fixed_first_and_fixed_last() {
        let mut app = App::new();
        app.add_plugins(KalpaPlugin::default());

        let mut vt = Time::<Virtual>::default();
        vt.advance_by(Duration::from_millis(16));
        let mut ft = Time::<Fixed>::from_hz(60.0);
        ft.advance_by(ft.timestep());
        app.insert_resource(vt);
        app.insert_resource(ft);

        app.world_mut().run_schedule(First);
        let after_first = *app.world().resource::<FrameTime>();
        assert!((after_first.dt - 0.016).abs() < 1e-5);
        assert_eq!(after_first.frame, 1);

        app.world_mut().run_schedule(FixedFirst);
        let after_fixed = *app.world().resource::<FrameTime>();
        assert!((after_fixed.dt - (1.0 / 60.0)).abs() < 1e-5);

        app.world_mut().run_schedule(FixedLast);
        let restored = *app.world().resource::<FrameTime>();
        assert_eq!(restored, after_first);
    }

    #[test]
    fn entity_name_syncs_bidirectionally_without_ping_pong() {
        let mut app = App::new();
        app.add_plugins(KalpaPlugin::default());

        let e1 = app
            .world_mut()
            .spawn(EntityName(InlineStr::from_str_trunc("Alpha")))
            .id();
        let e2 = app.world_mut().spawn(Name::new("Beta")).id();

        app.world_mut().run_schedule(PostUpdate);
        assert_eq!(
            app.world().get::<Name>(e1).expect("e1 Name").as_str(),
            "Alpha"
        );
        assert_eq!(
            app.world()
                .get::<EntityName>(e2)
                .expect("e2 EntityName")
                .0
                .as_str(),
            "Beta"
        );

        // Mutate Bevy Name on e1 -> propagates back to EntityName.
        *app.world_mut().get_mut::<Name>(e1).expect("e1 Name") = Name::new("Gamma");
        app.world_mut().run_schedule(PostUpdate);
        assert_eq!(
            app.world()
                .get::<EntityName>(e1)
                .expect("e1 EntityName")
                .0
                .as_str(),
            "Gamma"
        );

        // Second tick without edits keeps values stable.
        app.world_mut().run_schedule(PostUpdate);
        assert_eq!(
            app.world().get::<Name>(e1).expect("e1 Name").as_str(),
            "Gamma"
        );
        assert_eq!(
            app.world()
                .get::<EntityName>(e1)
                .expect("e1 EntityName")
                .0
                .as_str(),
            "Gamma"
        );
    }
}
