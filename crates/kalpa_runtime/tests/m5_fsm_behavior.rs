//! Live Bevy `App` + Cranelift JIT E2E tests for Milestone M5:
//! - P2 Self-Contained `fsm` Behavior (`on_enter`, `tick`, `on_exit` — Remedy 4)
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use bevy::prelude::World;
use common::TestApp;
use kalpa_abi::HandleId;
use kalpa_runtime::{DEFAULT_MOD_HEAP_LIMIT, KalpaInspectorExt, KalpaWorldExt, KratuLoadError};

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

fn read_comp_u8(world: &World, entity: bevy::prelude::Entity, comp: &str, field: &str) -> u8 {
    let (h, off) = find_pod_field(world, comp, field);
    let mut buf = Vec::new();
    assert!(world.read_pod_component_into(entity, h, &mut buf).is_some());
    buf[off]
}

#[test]
fn jit_fsm_hook_execution_order_and_default_spawn_semantics() {
    let mut app = TestApp::minimal();
    let src = r#"
module m5::order;

component Trace { seq: u32 = 0, enter_default_hits: u32 = 0, go: bool = false }

fsm SeqFsm for entity query(t: &mut Trace) {
    @default StateA {
        on_enter |(t)| {
            t.enter_default_hits += 1_u32;
        }
        tick |(t)| {
            t.seq = t.seq * 10_u32 + 1_u32;
        }
        on_exit |(t)| {
            t.seq = t.seq * 10_u32 + 2_u32;
        }
    },
    StateB {
        on_enter |(t)| {
            t.seq = t.seq * 10_u32 + 3_u32;
        }
        tick |(t)| {
            t.seq = t.seq * 10_u32 + 4_u32;
        }
    },
    transition StateA -> StateB
        when |(t)| t.go
        do |(t)| {
            t.seq = t.seq * 10_u32 + 9_u32;
        };
}

sys setup {
    spawn { SeqFsm::StateA, Trace { seq: 0_u32, go: true } };
}

schedule Startup { setup }
schedule FixedUpdate { SeqFsm }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m5_order.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m5_order");
    app.update();

    let ent = app
        .world()
        .iter_entities()
        .map(|er| er.id())
        .find(|&e| read_comp_u32_opt(app.world(), e, "Trace", "seq").is_some())
        .expect("spawned Trace entity");

    // @default StateA's on_enter must NOT run on spawn.
    assert_eq!(
        read_comp_u32(app.world(), ent, "Trace", "enter_default_hits"),
        0
    );

    // Tick 1: StateA.tick(1) -> StateA.on_exit(12) -> state=StateB -> do(129) -> StateB.on_enter(1293).
    // StateB.tick must NOT run on the same tick!
    app.run_fixed();
    assert_eq!(read_comp_u32(app.world(), ent, "Trace", "seq"), 1293);
    assert_eq!(read_comp_u8(app.world(), ent, "SeqFsm", "state"), 1);

    // Tick 2: StateB.tick(12934).
    app.run_fixed();
    assert_eq!(read_comp_u32(app.world(), ent, "Trace", "seq"), 12934);
}

fn read_comp_u32_opt(
    world: &World,
    entity: bevy::prelude::Entity,
    comp: &str,
    field: &str,
) -> Option<u32> {
    let meta = world.kalpa_types().iter().find(|t| t.name == comp)?;
    let f = meta.fields.iter().find(|f| f.name == field)?;
    let off = f.offset as usize;
    let mut buf = Vec::new();
    world.read_pod_component_into(entity, meta.handle, &mut buf)?;
    Some(u32::from_le_bytes(buf[off..off + 4].try_into().ok()?))
}

#[test]
fn jit_fsm_return_isolation_self_transition_and_terminal_tick() {
    let mut app = TestApp::minimal();
    let src = r#"
module m5::ret_isolation;

component StateLog {
    tick_early_after: u32 = 0,
    loop_iters: u32 = 0,
    loop_after: u32 = 0,
    exit_after: u32 = 0,
    do_after: u32 = 0,
    enter_hits: u32 = 0,
    self_count: u32 = 0,
    terminal_ticks: u32 = 0,
}

fsm IsoFsm for entity query(l: &mut StateLog) {
    @default Start {
        tick |(l)| {
            if true {
                return;
            }
            l.tick_early_after += 1_u32;
        }
        on_exit |(l)| {
            for i in 0..5 {
                l.loop_iters += 1_u32;
                if i == 1 {
                    return;
                }
            }
            l.exit_after += 1_u32;
        }
    },
    SelfLoop {
        on_enter |(l)| {
            l.enter_hits += 1_u32;
        }
        tick |(l)| {
            for i in 0..4 {
                if i == 2 {
                    return;
                }
                l.loop_after += 1_u32;
            }
            l.loop_after += 100_u32;
        }
        on_exit |(l)| {
            l.self_count += 1_u32;
        }
    },
    Terminal {
        on_enter |(l)| {
            l.enter_hits += 10_u32;
        }
        tick |(l)| {
            l.terminal_ticks += 1_u32;
        }
    },
    transition Start -> SelfLoop
        when |_| true
        do |(l)| {
            if true {
                return;
            }
            l.do_after += 1_u32;
        };
    transition SelfLoop -> SelfLoop when |(l)| l.self_count < 1_u32;
    transition SelfLoop -> Terminal when |(l)| l.self_count >= 1_u32;
}

sys setup {
    spawn { IsoFsm::Start, StateLog {} };
}

schedule Startup { setup }
schedule FixedUpdate { IsoFsm }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m5_ret.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m5_ret");
    app.update();

    let ent = app
        .world()
        .iter_entities()
        .map(|er| er.id())
        .find(|&e| read_comp_u32_opt(app.world(), e, "StateLog", "enter_hits").is_some())
        .expect("spawned StateLog entity");

    // Tick 1: Start.tick returns early (tick_early_after == 0), transition still fires,
    // Start.on_exit runs loop iterations 0..=1 (loop_iters == 2) then returns early (exit_after == 0),
    // state becomes SelfLoop(1), do returns early (do_after == 0), SelfLoop.on_enter still runs (enter_hits == 1).
    app.run_fixed();
    assert_eq!(read_comp_u8(app.world(), ent, "IsoFsm", "state"), 1);
    assert_eq!(
        read_comp_u32(app.world(), ent, "StateLog", "tick_early_after"),
        0
    );
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "loop_iters"), 2);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "exit_after"), 0);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "do_after"), 0);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "enter_hits"), 1);

    // Tick 2: SelfLoop.tick runs i=0,1 then returns from inner loop (loop_after == 2, NOT 102),
    // self-transition SelfLoop -> SelfLoop runs once: SelfLoop.on_exit (self_count=1) -> SelfLoop.on_enter (enter_hits=2).
    app.run_fixed();
    assert_eq!(read_comp_u8(app.world(), ent, "IsoFsm", "state"), 1);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "loop_after"), 2);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "self_count"), 1);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "enter_hits"), 2);

    // Tick 3: SelfLoop.tick (+2 -> loop_after == 4), transitions SelfLoop -> Terminal(2):
    // SelfLoop.on_exit (self_count=2) -> Terminal.on_enter (enter_hits=12, terminal_ticks=0).
    app.run_fixed();
    assert_eq!(read_comp_u8(app.world(), ent, "IsoFsm", "state"), 2);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "loop_after"), 4);
    assert_eq!(read_comp_u32(app.world(), ent, "StateLog", "self_count"), 2);
    assert_eq!(
        read_comp_u32(app.world(), ent, "StateLog", "enter_hits"),
        12
    );
    assert_eq!(
        read_comp_u32(app.world(), ent, "StateLog", "terminal_ticks"),
        0
    );

    // Tick 4 & 5: Transition-less Terminal.tick keeps running every tick!
    app.run_fixed();
    app.run_fixed();
    assert_eq!(
        read_comp_u32(app.world(), ent, "StateLog", "terminal_ticks"),
        2
    );
}

#[test]
fn jit_fsm_hooks_commands_resources_and_hot_reload_lkg() {
    let mut app = TestApp::minimal();
    let v1 = r#"
module m5::reload;
use kalpa::prelude;

tag Marked;
component Brain { ticks: u32 = 0, flag: bool = false }
resource Stats { score: u32 = 0, events: u32 = 0, msgs: u32 = 0 }
entity event Ping { pts: u32 }
message Notice { code: u32 }

fsm BotFsm(stats: &mut Stats) for entity require(Transform) query(tf: &mut Transform, b: &mut Brain) {
    @default Patrol {
        tick |(tf, b)| {
            tf.translation.x += 1.0;
            b.ticks += 1_u32;
            stats.score += 1_u32;
        }
        on_exit |(_, b)| {
            b.flag = true;
            send(Notice { code: 4_u32 });
        }
    },
    Alert {
        on_enter |c| {
            insert(c.entity, { Marked });
            trigger(c.entity, Ping { pts: 5_u32 });
        }
        tick |c| {
            stats.score += 10_u32;
        }
    },
    transition Patrol -> Alert when |(_, b)| b.ticks >= 2_u32;
}

sys setup {
    spawn { BotFsm::Patrol, Transform {}, Brain {} };
}

sys read_msgs(stats: &mut Stats) {
    stats.msgs += messages<Notice>().reduce(0_u32, |acc, m| acc + m.code);
}

on Ping(ev, _t: Entity, stats: &mut Stats) {
    stats.events += ev.pts;
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { BotFsm, read_msgs } }
"#;
    app.world_mut()
        .reload_kratu_source(v1, "m5_reload.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load v1");
    app.update();

    // Tick 1: Patrol.tick -> ticks=1, score=1
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Stats", "score"), 1);

    // Tick 2: Patrol.tick (ticks=2, score=2) -> Patrol.on_exit (send Notice(4)) -> Alert.on_enter (insert Marked + trigger Ping(5)) -> read_msgs sees Notice(4)
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Stats", "score"), 2);
    assert_eq!(read_res_u32(app.world(), "Stats", "msgs"), 4);
    assert_eq!(read_res_u32(app.world(), "Stats", "events"), 5);

    // Hot-reload v2: change Alert.tick increment from +10 to +100 (topology unchanged -> in-place swap)
    let v2 = v1.replace("stats.score += 10_u32;", "stats.score += 100_u32;");
    app.world_mut()
        .reload_kratu_source(&v2, "m5_reload.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload v2");
    app.run_fixed();
    assert_eq!(read_res_u32(app.world(), "Stats", "score"), 102);

    // Attempt invalid reload (duplicate `tick` hook -> E0303): LKG v2 MUST stay alive!
    let bad = v2.replace(
        "stats.score += 100_u32;",
        "stats.score += 100_u32;\n        }\n        tick |c| {",
    );
    let err = app
        .world_mut()
        .reload_kratu_source(&bad, "m5_reload.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect_err("duplicate hook must fail");
    assert!(matches!(err, KratuLoadError::Diagnostics { .. }), "{err:?}");

    app.run_fixed();
    assert_eq!(
        read_res_u32(app.world(), "Stats", "score"),
        202,
        "LKG module must remain active after failed reload"
    );
}

#[test]
fn jit_fsm_exhaustive_divergence_and_if_expr_return_parity() {
    let mut app = TestApp::minimal();
    let src = r#"
module m5::iter2_jit_div;

component FsmData { cond: bool = true, mode: u32 = 0, hit: u32 = 0, v: u32 = 0 }

fsm DivFsm for entity query(f: &mut FsmData) {
    @default P1a {
        tick |(f)| {
            if f.cond {
                return;
            } else {
                return;
            }
            f.hit += 1_u32;
        }
    },
    P1b {
        on_enter |(f)| {
            match f.mode {
                0_u32 => { return; }
                _ => { return; }
            }
            f.hit += 1_u32;
        }
        tick |(f)| {
            let x = if f.cond { return; 1_u32 } else { 2_u32 };
            f.v += x;
        }
    },
    P1c {
        on_enter |(f)| {
            let y = if f.cond { return; 10_u32 } else { return; 20_u32 };
            f.hit += y;
        }
        tick |(f)| {
            f.v += 100_u32;
        }
    },
    transition P1a -> P1b when |(f)| f.mode == 1_u32;
    transition P1b -> P1c when |(f)| f.mode == 2_u32;
}

sys setup {
    // e1: P1a with mode=1, cond=true -> P1a.tick returns (hit=0), transitions P1a->P1b, P1b.on_enter returns (hit=0).
    spawn { DivFsm::P1a, FsmData { cond: true, mode: 1_u32, hit: 0_u32, v: 0_u32 } };
    // e2: P1b with cond=false, mode=2 -> P1b.tick adds x=2 (v=2), transitions P1b->P1c, P1c.on_enter returns (hit=0).
    spawn { DivFsm::P1b, FsmData { cond: false, mode: 2_u32, hit: 0_u32, v: 0_u32 } };
    // e3: P1b with cond=true, mode=0 -> P1b.tick returns early (v=0).
    spawn { DivFsm::P1b, FsmData { cond: true, mode: 0_u32, hit: 0_u32, v: 0_u32 } };
}

schedule Startup { setup }
schedule FixedUpdate { DivFsm }
"#;
    app.world_mut()
        .reload_kratu_source(src, "m5_iter2_div.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load m5_iter2_div");
    app.update();
    app.run_fixed();

    let mut rows: Vec<(u32, u32, u32, u8)> = app
        .world()
        .iter_entities()
        .filter_map(|er| {
            let e = er.id();
            let mode = read_comp_u32_opt(app.world(), e, "FsmData", "mode")?;
            let hit = read_comp_u32(app.world(), e, "FsmData", "hit");
            let v = read_comp_u32(app.world(), e, "FsmData", "v");
            let st = read_comp_u8(app.world(), e, "DivFsm", "state");
            Some((mode, hit, v, st))
        })
        .collect();
    rows.sort_by_key(|r| r.0);
    assert_eq!(
        rows,
        vec![
            (0, 0, 0, 1), // e3 stayed in P1b, v=0 (returned early from IfExpr)
            (1, 0, 0, 1), // e1 transitioned P1a->P1b, hit=0 (trailing stmts never ran)
            (2, 0, 2, 2), // e2 took else branch x=2 -> v=2, transitioned P1b->P1c, hit=0
        ]
    );
}
