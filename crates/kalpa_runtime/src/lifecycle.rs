//! Plugin lifecycle wiring, `ModLifecycleFlush`, permanent `OncePre`/`OncePost` anchors,
//! contextual [`FrameTime`] / [`InputSnapshot`] refresh, bidirectional [`EntityName`] sync, and
//! [`SimTransport`] simulation gating.
//!
//! # Intent
//!
//! Wire Kalpa's host systems and safe-point schedules into a standard Bevy `App` once at startup
//! so dynamic guest scripts can execute inside `Startup`, `PreUpdate`, `FixedUpdate`, `Update`,
//! `PostUpdate`, and `Last` without ever mutating Bevy's schedule graph mid-frame.
//!
//! # How It Delivers
//!
//! ```text
//!  Startup         │ OncePre ──► KalpaDynamicSet ──► OncePost
//!  First           │ refresh_virtual_frame_time (Time<Virtual> -> FrameTime + snapshot)
//!  PreUpdate       │ refresh_input_snapshot     (ButtonInput/Window/Mouse -> InputSnapshot)
//!                  │ OncePre ──► KalpaDynamicSet ──► OncePost
//!  StateTransition │ kalpa_state_transition_system
//!  FixedFirst      │ refresh_fixed_frame_time   (Time<Fixed> -> FrameTime)
//!  FixedUpdate     │ OncePre ──► KalpaDynamicSet [run_if(sim_should_run)] ──► OncePost
//!  FixedLast       │ restore_virtual_frame_time (snapshot -> FrameTime)
//!  Update          │ OncePre ──► KalpaDynamicSet ──► OncePost
//!  PostUpdate      │ sync_entity_names (+ KalpaSyncPlugin render sync)
//!                  │ OncePre ──► KalpaDynamicSet ──► OncePost
//!  Last            │ clear_step_once (clears SimTransport::step_once after 1 stepped frame)
//!                  │ OncePre ──► KalpaDynamicSet ──► OncePost
//!  ModLifecycleFlush (after Last)
//!                  │ 1. run_mod_lifecycle_flush     (evictions, schedule reorders, heap drops)
//!                  │ 2. process_kratu_asset_events  (AssetServer .kratu DAG compile/swap/rollback)
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Permanent `Once` anchors:** Adding or removing a one-shot system dynamically would force
//!   Bevy to rebuild the schedule graph mid-run. Instead, [`KalpaPlugin`] installs two permanent
//!   anchor systems (`OncePhase::Pre` before [`KalpaDynamicSet`] and `OncePhase::Post` after
//!   [`KalpaDynamicSet`]) on each of the 6 main schedules, each gated by `run_if(once_queue_non_empty)`
//!   so idle frames pay zero exclusive `&mut World` access overhead.
//! - **Safe-point after `Last`:** [`ModLifecycleFlush`] runs strictly after `Last` when no
//!   simulation schedule is leased.
//! - **Contextual `FrameTime`:** `First` captures `Time<Virtual>`, `FixedFirst` swaps in
//!   `Time<Fixed>`, and `FixedLast` restores the virtual snapshot so guest scripts read `time.dt`
//!   uniformly in both `Update` and `FixedUpdate`.
//! - **ABI key bit stability:** `KEY_CODE_BITS` (`0..=81`) is frozen to match `crates/kratu`'s
//!   `Key::*` bit indices.
//!
//! # Outcomes
//!
//! - Headless tests (with missing `ButtonInput`/`Window`/`Time` resources) degrade cleanly to zeroed
//!   snapshots without panicking.
//! - Host and guest name edits sync bidirectionally in `PostUpdate` without write ping-pong.
//!
//! # Examples
//!
//! Registering a host `SystemSet` so `.kratu` scripts can order systems `before` or `after` it:
//!
//! ```rust,ignore
//! #[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
//! struct PhysicsSet;
//!
//! app.add_plugins(KalpaPlugin::default())
//!    .register_kalpa_external_set("FixedUpdate", "PhysicsSet", PhysicsSet);
//! ```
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
    KalpaInputSet, KalpaPlugin, LogRingBuffer, ModLifecycleFlush, OncePhase, ScheduleControl,
    SimTransport, TransformLayoutRes,
};

/// Saved `Time<Virtual>` snapshot captured in `First` and restored in `FixedLast`.
#[derive(Resource, Default, Copy, Clone)]
struct VirtualFrameTimeSnapshot(FrameTime);

/// Ordered ABI key-bit assignments (`0..=81`) backing [`InputSnapshot::keys_down`] and
/// [`InputSnapshot::keys_just_pressed`].
///
/// **ABI invariant:** Never reorder existing entries; `crates/kratu` lowers `Key::*` lookups to
/// these exact bit indices.
const KEY_CODE_BITS: [KeyCode; 82] = {
    use KeyCode::*;
    [
        // 0..=25: Latin alphabet
        KeyA,
        KeyB,
        KeyC,
        KeyD,
        KeyE,
        KeyF,
        KeyG,
        KeyH,
        KeyI,
        KeyJ,
        KeyK,
        KeyL,
        KeyM,
        KeyN,
        KeyO,
        KeyP,
        KeyQ,
        KeyR,
        KeyS,
        KeyT,
        KeyU,
        KeyV,
        KeyW,
        KeyX,
        KeyY,
        KeyZ,
        // 26..=35: Top-row digits
        Digit0,
        Digit1,
        Digit2,
        Digit3,
        Digit4,
        Digit5,
        Digit6,
        Digit7,
        Digit8,
        Digit9,
        // 36..=44: Arrows & common control keys
        ArrowUp,
        ArrowDown,
        ArrowLeft,
        ArrowRight,
        Space,
        Enter,
        Escape,
        Backspace,
        Tab,
        // 45..=52: Modifiers
        ShiftLeft,
        ShiftRight,
        ControlLeft,
        ControlRight,
        AltLeft,
        AltRight,
        SuperLeft,
        SuperRight,
        // 53..=64: Function keys
        F1,
        F2,
        F3,
        F4,
        F5,
        F6,
        F7,
        F8,
        F9,
        F10,
        F11,
        F12,
        // 65..=81: Punctuation & navigation cluster
        Minus,
        Equal,
        BracketLeft,
        BracketRight,
        Backslash,
        Semicolon,
        Quote,
        Backquote,
        Comma,
        Period,
        Slash,
        Delete,
        Home,
        End,
        PageUp,
        PageDown,
        CapsLock,
    ]
};

/// Installs the permanent `OncePre` and `OncePost` anchor systems on a single schedule.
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

/// Registers `OncePre`/`OncePost` anchor pairs for every listed schedule using its type name.
macro_rules! register_once_schedules {
    ($app:expr, $($schedule:ident),+ $(,)?) => {
        $(register_once_anchors($app, $schedule, stringify!($schedule));)+
    };
}

impl Plugin for KalpaPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(KalpaSyncPlugin)
            .insert_resource(self.trust_mode.clone())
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

        // Place ModLifecycleFlush strictly after `Last` so reloads/evictions never run while a
        // simulation schedule is leased.
        app.world_mut()
            .get_resource_or_init::<MainScheduleOrder>()
            .insert_after(Last, ModLifecycleFlush);
        app.init_schedule(ModLifecycleFlush);

        app.add_systems(ModLifecycleFlush, run_mod_lifecycle_flush)
            .add_systems(StateTransition, kalpa_state_transition_system)
            .add_systems(First, refresh_virtual_frame_time)
            .add_systems(FixedFirst, refresh_fixed_frame_time)
            .add_systems(FixedLast, restore_virtual_frame_time)
            .add_systems(PreUpdate, refresh_input_snapshot.in_set(KalpaInputSet))
            .add_systems(PostUpdate, sync_entity_names)
            .add_systems(Last, clear_step_once)
            .configure_sets(FixedUpdate, KalpaDynamicSet.run_if(sim_should_run));

        register_once_schedules!(
            app,
            Startup,
            PreUpdate,
            Update,
            FixedUpdate,
            PostUpdate,
            Last
        );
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

/// Bevy run condition gating `FixedUpdate` / simulation schedules via [`SimTransport`].
///
/// Returns `true` when unpaused or when a single-step pulse (`step_once`) is active for this frame.
pub fn sim_should_run(transport: Res<SimTransport>) -> bool {
    !transport.paused || transport.step_once
}

/// Resets [`SimTransport::step_once`] in `Last` after one stepped frame has completed.
fn clear_step_once(mut transport: ResMut<SimTransport>) {
    if transport.step_once {
        transport.step_once = false;
    }
}

/// Updates [`FrameTime`] from `Time<Virtual>` at the start of each frame (`First`) and saves a
/// snapshot so `FixedLast` can restore virtual clock values after `FixedMain`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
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

/// Temporarily switches [`FrameTime`] to `Time<Fixed>` while `FixedUpdate` runs (`FixedFirst`).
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

/// Restores the virtual [`FrameTime`] snapshot when leaving `FixedMain` (`FixedLast`).
fn restore_virtual_frame_time(
    mut frame_time: ResMut<FrameTime>,
    snapshot: Res<VirtualFrameTimeSnapshot>,
) {
    *frame_time = snapshot.0;
}

/// Maps a Bevy [`KeyCode`] to its stable `0..=81` bit position in [`InputSnapshot`].
fn key_code_bit(key: KeyCode) -> Option<usize> {
    KEY_CODE_BITS.iter().position(|&candidate| candidate == key)
}

/// Packs an iterator of [`KeyCode`]s into the 256-bit `[u64; 4]` ABI bitset layout.
fn pack_key_bits<'a>(keys: impl IntoIterator<Item = &'a KeyCode>) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for &key in keys {
        if let Some(bit) = key_code_bit(key) {
            mask[bit / 64] |= 1u64 << (bit % 64);
        }
    }
    mask
}

/// Maps a Bevy [`MouseButton`] to its bit position (`0..=31`) in [`InputSnapshot::mouse_buttons`].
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

/// Refreshes the POD [`InputSnapshot`] once per frame in `PreUpdate` from Bevy's input resources
/// and message queues. Missing input resources (e.g. in headless tests) degrade cleanly to zeros.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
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
    (snapshot.keys_down, snapshot.keys_just_pressed) = keys.map_or(([0; 4], [0; 4]), |k| {
        (
            pack_key_bits(k.get_pressed()),
            pack_key_bits(k.get_just_pressed()),
        )
    });

    snapshot.mouse_buttons = mouse_buttons.map_or(0, |buttons| {
        buttons
            .get_pressed()
            .filter_map(|&btn| mouse_button_bit(btn))
            .fold(0u32, |mask, bit| mask | (1u32 << bit))
    });

    if let Some(pos) = windows.iter().find_map(Window::cursor_position) {
        snapshot.cursor_pos = [pos.x, pos.y];
    }

    snapshot.cursor_delta = motion_msgs.map_or([0.0; 2], |msgs| {
        motion_cursor.read(&msgs).fold([0.0f32; 2], |[dx, dy], ev| {
            [dx + ev.delta.x, dy + ev.delta.y]
        })
    });

    snapshot.scroll_delta = wheel_msgs.map_or([0.0; 2], |msgs| {
        wheel_cursor
            .read(&msgs)
            .fold([0.0f32; 2], |[sx, sy], ev| [sx + ev.x, sy + ev.y])
    });
}

/// Bidirectionally synchronizes Kalpa's POD [`EntityName`] and Bevy's [`Name`] in `PostUpdate`.
///
/// Change detection (`Changed<EntityName>` / `Changed<Name>`) plus equality short-circuiting
/// prevents write ping-pong across frames while keeping both host and guest queries consistent.
#[allow(clippy::type_complexity)]
#[cfg_attr(feature = "profiling", hotpath::measure)]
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

/// Unit tests covering [`SimTransport`] stepping, contextual [`FrameTime`] switching,
/// bidirectional [`EntityName`] <-> `Name` sync, and [`KEY_CODE_BITS`] ABI indices.
#[cfg(test)]
mod tests {
    use super::*;
    use core::time::Duration;

    /// Verifies that `SimTransport::step_once` permits one paused simulation tick and clears
    /// automatically in `Last`.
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

    /// Verifies that `FrameTime` switches to `Time<Fixed>` during `FixedFirst..FixedLast` and
    /// restores the exact `First` virtual snapshot afterward.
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

    /// Verifies bidirectional `EntityName` <-> `Name` creation and mutation sync without ping-pong.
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

    /// Guards the frozen ABI bit indices in `KEY_CODE_BITS` against accidental reordering.
    #[test]
    fn key_code_bit_landmarks_match_abi_table() {
        assert_eq!(key_code_bit(KeyCode::KeyA), Some(0));
        assert_eq!(key_code_bit(KeyCode::KeyF), Some(5));
        assert_eq!(key_code_bit(KeyCode::KeyZ), Some(25));
        assert_eq!(key_code_bit(KeyCode::Digit0), Some(26));
        assert_eq!(key_code_bit(KeyCode::ArrowUp), Some(36));
        assert_eq!(key_code_bit(KeyCode::Space), Some(40));
        assert_eq!(key_code_bit(KeyCode::Enter), Some(41));
        assert_eq!(key_code_bit(KeyCode::ShiftLeft), Some(45));
        assert_eq!(key_code_bit(KeyCode::F1), Some(53));
        assert_eq!(key_code_bit(KeyCode::F12), Some(64));
        assert_eq!(key_code_bit(KeyCode::Minus), Some(65));
        assert_eq!(key_code_bit(KeyCode::CapsLock), Some(81));
    }

    /// Verifies `SimTransport` pause/single-step/resume gating on `FixedUpdate` and
    /// `ScheduleControl::pending_reorder` flush at `ModLifecycleFlush`.
    #[test]
    fn schedule_control_pending_reorder_and_sim_transport_gating() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Resource, Default)]
        struct FixedHits(Arc<AtomicUsize>);

        fn fixed_dyn_sys(hits: Res<FixedHits>) {
            hits.0.fetch_add(1, Ordering::Relaxed);
        }

        let mut app = App::new();
        app.add_plugins(KalpaPlugin::default());
        let hits = Arc::new(AtomicUsize::new(0));
        app.insert_resource(FixedHits(Arc::clone(&hits)));
        app.add_systems(FixedUpdate, fixed_dyn_sys.in_set(KalpaDynamicSet));

        // Pause simulation -> FixedUpdate skips `KalpaDynamicSet`.
        app.world_mut().resource_mut::<SimTransport>().paused = true;
        app.world_mut().run_schedule(FixedUpdate);
        assert_eq!(hits.load(Ordering::Relaxed), 0);

        // Single-step -> runs FixedUpdate once and clears `step_once` in `Last`.
        app.world_mut().resource_mut::<SimTransport>().step_once = true;
        app.world_mut().run_schedule(FixedUpdate);
        assert_eq!(hits.load(Ordering::Relaxed), 1);
        app.world_mut().run_schedule(Last);
        assert!(!app.world().resource::<SimTransport>().step_once);
        app.world_mut().run_schedule(FixedUpdate);
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        // Resume -> FixedUpdate runs normally again.
        app.world_mut().resource_mut::<SimTransport>().paused = false;
        app.world_mut().run_schedule(FixedUpdate);
        assert_eq!(hits.load(Ordering::Relaxed), 2);

        // `ScheduleControl::pending_reorder` is consumed and cleared at `ModLifecycleFlush`.
        app.world_mut()
            .resource_mut::<ScheduleControl>()
            .pending_reorder = true;
        app.world_mut().run_schedule(ModLifecycleFlush);
        assert!(!app.world().resource::<ScheduleControl>().pending_reorder);
    }

    /// Verifies `refresh_input_snapshot` packs keyboard bits, mouse buttons, cursor motion,
    /// and scroll deltas, and clears per-frame deltas on the following frame.
    #[test]
    fn refresh_input_snapshot_captures_and_clears_per_frame_events() {
        let mut app = App::new();
        app.add_plugins(KalpaPlugin::default());

        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::KeyA); // bit 0
        keys.press(KeyCode::Space); // bit 40
        keys.press(KeyCode::CapsLock); // bit 81
        app.insert_resource(keys);

        let mut btns = ButtonInput::<MouseButton>::default();
        btns.press(MouseButton::Left); // bit 0
        btns.press(MouseButton::Right); // bit 1
        btns.press(MouseButton::Other(2)); // bit 7
        app.insert_resource(btns);

        let mut motion = Messages::<MouseMotion>::default();
        motion.write(MouseMotion {
            delta: bevy::math::Vec2::new(3.5, -2.0),
        });
        motion.write(MouseMotion {
            delta: bevy::math::Vec2::new(1.5, 4.0),
        });
        app.insert_resource(motion);

        let mut wheel = Messages::<MouseWheel>::default();
        wheel.write(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: -1.0,
            y: 2.5,
            phase: bevy::input::touch::TouchPhase::Moved,
            window: Entity::PLACEHOLDER,
        });
        app.insert_resource(wheel);

        app.world_mut().run_schedule(PreUpdate);
        let snap = *app.world().resource::<InputSnapshot>();
        assert_ne!(snap.keys_down[0] & (1u64 << 0), 0);
        assert_ne!(snap.keys_down[0] & (1u64 << 40), 0);
        assert_ne!(snap.keys_down[1] & (1u64 << (81 - 64)), 0);
        assert_eq!(snap.keys_just_pressed, snap.keys_down);
        assert_eq!(snap.mouse_buttons, (1 << 0) | (1 << 1) | (1 << 7));
        assert_eq!(snap.cursor_delta, [5.0, 2.0]);
        assert_eq!(snap.scroll_delta, [-1.0, 2.5]);

        // Next frame without new motion/wheel events resets deltas to zero.
        app.world_mut().run_schedule(PreUpdate);
        let snap2 = *app.world().resource::<InputSnapshot>();
        assert_eq!(snap2.cursor_delta, [0.0, 0.0]);
        assert_eq!(snap2.scroll_delta, [0.0, 0.0]);
    }
}
