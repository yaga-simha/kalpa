//! Opt-in `hotpath` CPU and allocation profiling harness for `kalpa_runtime`.
#![cfg(all(feature = "kratu-jit", feature = "profiling"))]
#![forbid(unsafe_code)]

#[cfg(feature = "profiling-alloc")]
#[global_allocator]
static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

use bevy::MinimalPlugins;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::{Fixed, TimeUpdateStrategy};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, DynamicStates, KalpaPlugin, KalpaWorldExt, build_host_schema,
    host_api_syms,
};

fn setup_jit_app(src: &str, name: &str) -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));

    let schema = build_host_schema(app.world());
    let parsed = kratu::parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "{name}: {:?}",
        parsed.diagnostics
    );
    let mir = kratu::analyze(&parsed, &schema).expect("sema");
    let compiled = kratu::compile_jit(&mir, &host_api_syms()).expect("compile_jit");
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .expect("load_compiled_kratu");
    app.update();
    app
}

fn despawn_all_with_transform(world: &mut World) {
    let mut q = world.query_filtered::<Entity, With<Transform>>();
    let ents: Vec<Entity> = q.iter(world).collect();
    for e in ents {
        world.despawn(e);
    }
}

#[test]
fn hotpath_profile_runtime_hotspots() {
    // Prepare apps outside the guard so compile/setup isn't mixed into steady-state runtime ticks.
    let mut spawn_app = setup_jit_app(
        r#"
module prof::spawn_1000;
extern component Transform;
tag SpawnTag;
component Vel { v: vec3 = vec3(1.0, 0.0, 0.0) }
sys spawn_1000 {
    spawn_batch(0..1000, |i| {
        SpawnTag,
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
        Vel {},
    });
}
schedule Update { spawn_1000 }
"#,
        "spawn_1000",
    );
    despawn_all_with_transform(spawn_app.world_mut());

    let mut ins_app = setup_jit_app(
        r#"
module prof::insert_1000;
extern component Transform;
tag BaseTag;
component ExtraTag { v: f32 = 2.0 }
sys setup_1000 {
    spawn_batch(0..1000, |i| {
        BaseTag,
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
    });
}
sys insert_1000 {
    query(e: Entity).with<BaseTag>().without<ExtraTag>().for_each(|c| {
        insert(c.e, { ExtraTag { v: 2.0 } });
    });
}
sys remove_1000 {
    query(e: Entity).with<ExtraTag>().for_each(|c| {
        remove<ExtraTag>(c.e);
    });
}
schedule Startup { setup_1000 }
schedule Update { insert_1000 }
schedule FixedUpdate { remove_1000 }
"#,
        "insert_1000",
    );
    ins_app.world_mut().run_schedule(FixedUpdate);

    let mut obs_app = setup_jit_app(
        r#"
module prof::entity_event_256;
component TargetHp { cur: f32 = 10000.0 }
entity event Hit { dmg: f32 }
sys spawn_targets {
    spawn_batch(0..256, |_i| {
        TargetHp { cur: 10000.0 },
    });
}
sys fire_hits {
    query(hp: &TargetHp, e: Entity).for_each(|c| {
        trigger(c.e, Hit { dmg: 1.0 });
    });
}
on Hit(ev, target: Entity) {
    query(hp: &mut TargetHp).entity(target).update(|c| {
        c.hp.cur -= ev.dmg;
    });
}
schedule Startup { spawn_targets }
schedule FixedUpdate { fire_hits }
"#,
        "entity_event_256",
    );

    let mut msg_app = setup_jit_app(
        r#"
module prof::messages_1000;
tag MsgSource;
message ScoreMsg { points: i32 }
resource ScoreTotal { total: i32 = 0 }
sys setup_sources {
    spawn_batch(0..1000, |_i| { MsgSource, });
}
sys emit_scores {
    query(e: Entity).with<MsgSource>().for_each(|_c| {
        send(ScoreMsg { points: 1 });
    });
}
sys read_scores(res: &mut ScoreTotal) {
    let delta = messages<ScoreMsg>().reduce(0, |acc, m| acc + m.points);
    res.total += delta;
}
schedule Startup { setup_sources }
schedule FixedUpdate {
    chain MsgTick { emit_scores, read_scores }
}
"#,
        "messages_1000",
    );

    let mut state_app = setup_jit_app(
        r#"
module prof::state_despawn_1000;
extern component Transform, DespawnOnExit;
state Phase { @default Idle, Active }
tag ScopedTag;
resource PhaseCtrl { want_active: bool = true }
sys spawn_scoped {
    spawn_batch(0..1000, |i| {
        ScopedTag,
        DespawnOnExit(Phase::Active),
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
    });
}
sys enter_active(ctrl: &mut PhaseCtrl) {
    if ctrl.want_active {
        ctrl.want_active = false;
        set_state(Phase::Active);
    }
}
sys exit_active {
    set_state(Phase::Idle);
}
schedule OnEnter(Phase::Active) { spawn_scoped }
schedule Update when in_state(Phase::Idle) { enter_active }
schedule Update when in_state(Phase::Active) { exit_active }
"#,
        "state_despawn_1000",
    );
    state_app.world_mut().run_schedule(Update);
    state_app.world_mut().run_schedule(StateTransition);
    let st_handle = state_app
        .world_mut()
        .query::<&kalpa_runtime::KalpaDespawnOnExit>()
        .iter(state_app.world())
        .next()
        .expect("KalpaDespawnOnExit")
        .state;
    state_app.world_mut().run_schedule(Update);
    state_app.world_mut().run_schedule(StateTransition);

    let _guard = hotpath::HotpathGuardBuilder::new("kalpa_runtime_hotspots")
        .functions_limit(30)
        .build();

    for _ in 0..10 {
        spawn_app.world_mut().run_schedule(Update);
        despawn_all_with_transform(spawn_app.world_mut());

        ins_app.world_mut().run_schedule(Update);
        ins_app.world_mut().run_schedule(FixedUpdate);

        obs_app.world_mut().run_schedule(FixedUpdate);

        msg_app.update();

        state_app
            .world_mut()
            .resource_mut::<DynamicStates>()
            .set_next_state(st_handle, 1, false);
        state_app.world_mut().run_schedule(StateTransition);
        state_app.world_mut().run_schedule(Update);
        state_app.world_mut().run_schedule(StateTransition);
    }
}
