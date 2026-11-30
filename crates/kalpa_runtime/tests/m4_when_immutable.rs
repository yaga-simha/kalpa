//! Live Bevy `App` + Cranelift JIT E2E tests for Milestone M4:
//! - P1 Composable `when` Boolean Conditions (`||`, `&&`, `!`, `()`)
//! - P2 `@immutable` Component Attribute
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use bevy::prelude::{ButtonInput, KeyCode, Transform, World};
use common::TestApp;
use kalpa_abi::HandleId;
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, DynamicStates, KalpaInspectorExt, KalpaWorldExt, KratuLoadError,
};

fn find_pod_field(world: &World, type_name: &str, field_name: &str) -> (HandleId, usize) {
    let meta = world
        .kalpa_types()
        .iter()
        .find(|t| t.name == type_name)
        .unwrap_or_else(|| panic!("missing Kalpa type `{type_name}`"));
    let field = meta
        .fields
        .iter()
        .find(|f| f.name == field_name)
        .unwrap_or_else(|| panic!("missing field `{type_name}.{field_name}`"));
    (meta.handle, field.offset as usize)
}

fn read_res_u32(world: &World, res_name: &str, field_name: &str) -> u32 {
    let (h, off) = find_pod_field(world, res_name, field_name);
    let mut buf = Vec::new();
    assert!(world.read_pod_resource_into(h, &mut buf));
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

fn read_comp_u32(world: &World, entity: bevy::prelude::Entity, comp: &str, field: &str) -> u32 {
    let (h, off) = find_pod_field(world, comp, field);
    let mut buf = Vec::new();
    assert!(world.read_pod_component_into(entity, h, &mut buf).is_some());
    u32::from_le_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

fn pulse_key(app: &mut TestApp, key: KeyCode) {
    let mut keys = ButtonInput::<KeyCode>::default();
    keys.press(key);
    app.world_mut().insert_resource(keys);
    app.update();
    app.world_mut()
        .insert_resource(ButtonInput::<KeyCode>::default());
}

#[test]
fn jit_executes_composable_when_and_multi_schedule_context() {
    let mut app = TestApp::minimal();
    let src = r#"
module m4::live_when;
use kalpa::prelude;

state Match { @default Lobby, Playing, Victory, Defeat }
state Pause { @default Unpaused, Paused }
state Mode { @default Normal, Hard }

resource Counts {
    or_cnt: u32 = 0,
    and_not_cnt: u32 = 0,
    nested_cnt: u32 = 0,
    dup_cnt: u32 = 0,
    body_instate_hits: u32 = 0,
}

sys on_end(c: &mut Counts) {
    c.or_cnt += 1_u32;
}

sys on_play(c: &mut Counts) {
    c.and_not_cnt += 1_u32;
}

sys nested_fn(c: &mut Counts) {
    c.nested_cnt += 1_u32;
    if in_state(Mode::Hard) {
        c.body_instate_hits += 1_u32;
    }
}

sys dup_sys(c: &mut Counts) {
    c.dup_cnt += 1_u32;
}

sys controls(input: &InputSnapshot) {
    if input.just_pressed(Key::Digit1) { set_state(Match::Playing); }
    if input.just_pressed(Key::Digit2) { set_state(Match::Victory); }
    if input.just_pressed(Key::Digit3) { set_state(Match::Defeat); }
    if input.just_pressed(Key::Digit4) { set_state(Pause::Paused); }
    if input.just_pressed(Key::Digit5) { set_state(Pause::Unpaused); }
    if input.just_pressed(Key::Digit6) { set_state(Mode::Hard); }
}

schedule Update { controls }
schedule FixedUpdate when in_state(Match::Victory) || in_state(Match::Defeat) {
    on_end,
    dup_sys,
}
schedule FixedUpdate when in_state(Match::Playing) && !in_state(Pause::Paused) {
    on_play,
    chain inner when (in_state(Mode::Normal) || in_state(Mode::Hard)) {
        nested_fn when !in_state(Match::Lobby),
        dup_sys when in_state(Mode::Hard),
    }
}
"#;
    app.world_mut()
        .reload_kratu_source(src, "m4_live_when.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m4_live_when");
    app.update();

    // Lobby + Unpaused + Normal: nothing runs
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counts", "or_cnt"), 0);
    assert_eq!(read_res_u32(app.world(), "Counts", "and_not_cnt"), 0);
    assert_eq!(read_res_u32(app.world(), "Counts", "nested_cnt"), 0);
    assert_eq!(read_res_u32(app.world(), "Counts", "dup_cnt"), 0);

    // Switch to Playing (still Unpaused, Normal)
    pulse_key(&mut app, KeyCode::Digit1);
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counts", "or_cnt"), 0);
    assert_eq!(read_res_u32(app.world(), "Counts", "and_not_cnt"), 1);
    assert_eq!(read_res_u32(app.world(), "Counts", "nested_cnt"), 1);
    assert_eq!(read_res_u32(app.world(), "Counts", "dup_cnt"), 0);
    assert_eq!(read_res_u32(app.world(), "Counts", "body_instate_hits"), 0);

    // Switch to Mode::Hard (while Playing + Unpaused): nested_fn sees body in_state(Mode::Hard), dup_sys runs via 2nd schedule
    pulse_key(&mut app, KeyCode::Digit6);
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counts", "and_not_cnt"), 2);
    assert_eq!(read_res_u32(app.world(), "Counts", "nested_cnt"), 2);
    assert_eq!(read_res_u32(app.world(), "Counts", "dup_cnt"), 1);
    assert_eq!(read_res_u32(app.world(), "Counts", "body_instate_hits"), 1);

    // Pause: Playing && !Paused becomes false
    pulse_key(&mut app, KeyCode::Digit4);
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counts", "and_not_cnt"), 2);
    assert_eq!(read_res_u32(app.world(), "Counts", "nested_cnt"), 2);
    assert_eq!(read_res_u32(app.world(), "Counts", "dup_cnt"), 1);

    // Switch to Victory: `on_end` and first `dup_sys` run
    pulse_key(&mut app, KeyCode::Digit2);
    app.update();
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Counts", "or_cnt"), 1);
    assert_eq!(read_res_u32(app.world(), "Counts", "dup_cnt"), 2);

    // Verify DynamicStates stays healthy
    assert!(app.world().contains_resource::<DynamicStates>());
}

#[test]
fn jit_executes_immutable_components_and_lkg_rollback() {
    let mut app = TestApp::minimal();
    let good_src = r#"
module m4::live_immutable;
use kalpa::prelude;

@immutable @sparse @no_pad component Card require(Transform) {
    id: u32 = 1,
    cost: u32 = 2,
}
resource Out { sum: u32 = 0 }

sys setup {
    spawn { EntityName("card"), Card { id: 10_u32, cost: 3_u32 } };
}

sys sum_cards(out: &mut Out) {
    if let Some(c) = single(c: &Card) {
        out.sum = c.id + c.cost;
    }
}

sys upgrade(input: &InputSnapshot) {
    if input.just_pressed(Key::U) {
        query(e: Entity).named("card").for_each(|c| {
            insert(c.e, { Card { id: 50_u32, cost: 5_u32 } });
        });
    }
}

schedule Startup { setup }
schedule Update { upgrade }
schedule FixedUpdate { sum_cards }
"#;
    app.world_mut()
        .reload_kratu_source(good_src, "m4_imm.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m4_imm");
    app.update();
    app.run_fixed();

    let card = app.expect_entity("card");
    assert!(app.world().get::<Transform>(card).is_some());
    assert_eq!(read_comp_u32(app.world(), card, "Card", "id"), 10);
    assert_eq!(read_res_u32(app.world(), "Out", "sum"), 13);

    // Attempt hot-reload with invalid `&mut Card` -> must fail cleanly & preserve LKG
    let bad_src = r#"
module m4::live_immutable;
@immutable component Card { id: u32 = 1, cost: u32 = 2 }
sys bad { query(c: &mut Card).update(|r| { r.c.id = 99_u32; }); }
schedule FixedUpdate { bad }
"#;
    let err = app
        .world_mut()
        .reload_kratu_source(bad_src, "m4_imm.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect_err("expected E0302 failure");
    assert!(matches!(err, KratuLoadError::Diagnostics { .. }));

    // LKG module still runs `upgrade` + `sum_cards`
    pulse_key(&mut app, KeyCode::KeyU);
    app.run_fixed();
    assert_eq!(read_comp_u32(app.world(), card, "Card", "id"), 50);
    assert_eq!(read_res_u32(app.world(), "Out", "sum"), 55);
}

#[test]
fn jit_executes_on_enter_exit_with_single_and_compound_when_and_hot_reload() {
    let mut app = TestApp::minimal();
    let src_v1 = r#"
module m4::on_enter_exit_when;
use kalpa::prelude;

state Phase { @default Boot, Play }
state Gate { @default Closed, Open }

resource R {
    enter_compound: u32 = 0,
    enter_single: u32 = 0,
    enter_sched: u32 = 0,
    exit_single: u32 = 0,
    once_inherited: u32 = 0,
}

sys on_play_compound(r: &mut R) { r.enter_compound += 1_u32; }
sys on_play_single(r: &mut R) { r.enter_single += 1_u32; }
sys on_play_sched(r: &mut R) { r.enter_sched += 1_u32; }
sys on_exit_single(r: &mut R) { r.exit_single += 1_u32; }
sys init_inherited(r: &mut R) { r.once_inherited += 1_u32; }

sys controls(input: &InputSnapshot) {
    if input.just_pressed(Key::Digit1) { set_state(Phase::Play); }
    if input.just_pressed(Key::Digit2) { set_state(Phase::Boot); }
    if input.just_pressed(Key::Digit3) { set_state(Gate::Open); }
    if input.just_pressed(Key::Digit4) { set_state(Gate::Closed); }
}

schedule Update when !in_state(Gate::Closed) {
    once init_inherited,
}
schedule Update { controls }
schedule OnEnter(Phase::Play) {
    on_play_compound when in_state(Gate::Open) || !in_state(Gate::Closed),
    on_play_single when in_state(Gate::Open),
}
schedule OnEnter(Phase::Play) when in_state(Gate::Open) {
    on_play_sched,
}
schedule OnExit(Phase::Boot) {
    on_exit_single when in_state(Gate::Open),
}
"#;
    app.world_mut()
        .reload_kratu_source(
            src_v1,
            "m4_on_enter_exit_when.kratu",
            DEFAULT_MOD_HEAP_LIMIT,
        )
        .expect("load src_v1");
    app.update();

    // Gate == Closed: transitioning Phase Boot -> Play must NOT run any gated OnEnter/OnExit hooks,
    // while `once init_inherited` inside `schedule Update when !in_state(Gate::Closed)` already ran once on load.
    assert_eq!(read_res_u32(app.world(), "R", "once_inherited"), 1);
    pulse_key(&mut app, KeyCode::Digit1);
    app.update();
    assert_eq!(read_res_u32(app.world(), "R", "enter_compound"), 0);
    assert_eq!(read_res_u32(app.world(), "R", "enter_single"), 0);
    assert_eq!(read_res_u32(app.world(), "R", "enter_sched"), 0);
    assert_eq!(read_res_u32(app.world(), "R", "exit_single"), 0);
    assert_eq!(read_res_u32(app.world(), "R", "once_inherited"), 1);

    // Return to Boot, open Gate, then transition Boot -> Play: all gated hooks fire once.
    pulse_key(&mut app, KeyCode::Digit2);
    pulse_key(&mut app, KeyCode::Digit3);
    pulse_key(&mut app, KeyCode::Digit1);
    app.update();
    assert_eq!(read_res_u32(app.world(), "R", "enter_compound"), 1);
    assert_eq!(read_res_u32(app.world(), "R", "enter_single"), 1);
    assert_eq!(read_res_u32(app.world(), "R", "enter_sched"), 1);
    assert_eq!(read_res_u32(app.world(), "R", "exit_single"), 1);

    // Hot-swap (same topology: identical Gate state handle in resources) changing single `when`
    // to `!in_state(Gate::Closed)` and body increments `+1 -> +10`.
    let src_v2 = r#"
module m4::on_enter_exit_when;
use kalpa::prelude;

state Phase { @default Boot, Play }
state Gate { @default Closed, Open }

resource R {
    enter_compound: u32 = 0,
    enter_single: u32 = 0,
    enter_sched: u32 = 0,
    exit_single: u32 = 0,
    once_inherited: u32 = 0,
}

sys on_play_compound(r: &mut R) { r.enter_compound += 10_u32; }
sys on_play_single(r: &mut R) { r.enter_single += 10_u32; }
sys on_play_sched(r: &mut R) { r.enter_sched += 10_u32; }
sys on_exit_single(r: &mut R) { r.exit_single += 10_u32; }
sys init_inherited(r: &mut R) { r.once_inherited += 10_u32; }

sys controls(input: &InputSnapshot) {
    if input.just_pressed(Key::Digit1) { set_state(Phase::Play); }
    if input.just_pressed(Key::Digit2) { set_state(Phase::Boot); }
    if input.just_pressed(Key::Digit3) { set_state(Gate::Open); }
    if input.just_pressed(Key::Digit4) { set_state(Gate::Closed); }
}

schedule Update when !in_state(Gate::Closed) {
    once init_inherited,
}
schedule Update { controls }
schedule OnEnter(Phase::Play) {
    on_play_compound when in_state(Gate::Open) || !in_state(Gate::Closed),
    on_play_single when !in_state(Gate::Closed),
}
schedule OnEnter(Phase::Play) when !in_state(Gate::Closed) {
    on_play_sched,
}
schedule OnExit(Phase::Boot) {
    on_exit_single when in_state(Gate::Open),
}
"#;
    app.world_mut()
        .reload_kratu_source(
            src_v2,
            "m4_on_enter_exit_when.kratu",
            DEFAULT_MOD_HEAP_LIMIT,
        )
        .expect("hot-swap src_v2");
    app.update();

    // Reset Phase -> Boot, Gate -> Closed, then transition Boot -> Play: still blocked (counts stay 1).
    pulse_key(&mut app, KeyCode::Digit2);
    pulse_key(&mut app, KeyCode::Digit4);
    pulse_key(&mut app, KeyCode::Digit1);
    app.update();
    assert_eq!(read_res_u32(app.world(), "R", "enter_compound"), 1);
    assert_eq!(read_res_u32(app.world(), "R", "enter_single"), 1);
    assert_eq!(read_res_u32(app.world(), "R", "enter_sched"), 1);
    assert_eq!(read_res_u32(app.world(), "R", "exit_single"), 1);

    // Return to Boot, open Gate, transition Boot -> Play: hot-swapped +10 hooks execute.
    pulse_key(&mut app, KeyCode::Digit2);
    pulse_key(&mut app, KeyCode::Digit3);
    pulse_key(&mut app, KeyCode::Digit1);
    app.update();
    assert_eq!(read_res_u32(app.world(), "R", "enter_compound"), 11);
    assert_eq!(read_res_u32(app.world(), "R", "enter_single"), 11);
    assert_eq!(read_res_u32(app.world(), "R", "enter_sched"), 11);
    assert_eq!(read_res_u32(app.world(), "R", "exit_single"), 11);
}
