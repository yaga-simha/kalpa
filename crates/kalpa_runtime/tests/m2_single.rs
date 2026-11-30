//! Live Bevy `App` + Cranelift JIT E2E tests for Milestone M2 (Google Doc Remedy 2):
//! - `single(...)` across `0`, `1`, and `2+` entities, plus dynamic `0 -> 1 -> 2 -> 1`
//!   archetype transitions across frames (verifying `CHUNK_STOP` early exit & `None` reset).
//! - `.named(...)`, `.filter(...)`, `.with<T>()`, `.without<T>()`, `Option<&T>`, `Entity`, and
//!   niche/enum `Option<Fsm>` inside `single(...)`.
//! - Destructured query closures `|(a, b)|`, `|(tf)|`, `|(tf,)|`, `_` wildcards,
//!   `.reduce(init, |acc, (a, b)| ...)`, `messages<M>().reduce(init, |acc, (m,)| ...)`,
//!   `Option<&mut T>` narrowing, and `fsm` `transition ... when |(a, b)| ... do |(a, b)|`.
#![cfg(feature = "kratu-jit")]
#![forbid(unsafe_code)]

mod common;

use common::{TestApp, assert_approx_f32};
use kalpa_runtime::{DEFAULT_MOD_HEAP_LIMIT, KalpaWorldExt};

#[test]
fn jit_executes_single_across_zero_one_two_and_dynamic_transitions() {
    let mut app = TestApp::minimal();
    let src = r#"
module m2::live_single_e2e;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Shield { hp: f32 = 0.0 }
tag Boss;
tag Marker;
tag PhaseToken;
tag SpawnerCtrl;

fsm BossAi for entity query(p: &Pos) {
    @default Dormant,
    Enraged,
    transition Dormant -> Enraged when |(p,)| p.x > 5.0;
}

resource Phase { step: i32 = 0 }

sys setup {
    // Result marker entity for Bevy-side assertions
    spawn {
        EntityName("marker"),
        Marker,
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys drive_phases(phase: &mut Phase) {
    phase.step += 1;
    let st = phase.step;

    if st == 2 {
        // 0 -> 1 Boss entity
        spawn {
            EntityName("boss_alpha"),
            Boss,
            BossAi::Enraged,
            Pos { x: 10.0, y: 3.0 },
            Shield { hp: 42.0 },
        };
    } else if st == 3 {
        // 1 -> 2 Boss entities (multiple matches -> single must return None)
        spawn {
            EntityName("boss_beta"),
            Boss,
            BossAi::Dormant,
            Pos { x: 20.0, y: 7.0 },
        };
    } else if st == 4 {
        // 2 -> 1 Boss entity (despawn boss_beta -> single returns Some(boss_alpha) again)
        query(p: &Pos).with<Boss>().named("boss_beta").despawn();
    }
}

sys inspect_single(phase: &Phase) {
    // 1. single(1 term) -> Option<Pos>
    let pos_only = single(p: &Pos).with<Boss>();
    let px = match pos_only {
        Some(p) => p.x,
        None => -1.0,
    };

    // 2. single(Entity, &Pos, ?&Shield, &BossAi) -> Option<(Entity, Pos, Option<Shield>, BossAi)>
    let tuple_res = single(e: Entity, p: &Pos, sh: ?&Shield, ai: &BossAi).with<Boss>();
    let mut ty_sum = -1.0;
    if let Some((ent, p, sh, ai)) = tuple_res {
        let _e = ent;
        let bonus = match sh {
            Some(s) => s.hp,
            None => 0.0,
        };
        let ai_bonus = if ai == BossAi::Enraged { 100.0 } else { 0.0 };
        ty_sum = p.y + bonus + ai_bonus;
    }

    // 3. single with .named(...) and .filter(...) fallback + let ... else
    let filtered_val = {
        let mut out = -1.0;
        let _unused = phase.step;
        for _i in 0..1 {
            let Some((fp, _)) = single(p: &Pos, sh: ?&Shield)
                .with<Boss>()
                .named("boss_alpha")
                .filter(|(p, _)| p.x > 5.0)
            else {
                out = -99.0;
                break;
            };
            out = fp.x + fp.y;
        }
        out
    };

    query(tf: &mut Transform).with<Marker>().update(|(tf,)| {
        tf.translation.x = px;
        tf.translation.y = ty_sum;
        tf.translation.z = filtered_val;
    });
}

schedule Startup { setup }
schedule FixedUpdate {
    chain single_flow {
        drive_phases,
        inspect_single,
    }
}
"#;

    app.world_mut()
        .reload_kratu_source(src, "m2_single_e2e.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload m2_single_e2e");

    // Frame 1: Startup + Phase 1 (0 Boss entities)
    app.update();
    app.run_fixed();
    let marker = app.expect_entity("marker");
    let tr1 = app.translation(marker);
    assert_approx_f32(tr1.x, -1.0, "phase 1 (0 entities): px");
    assert_approx_f32(tr1.y, -1.0, "phase 1 (0 entities): ty_sum");
    assert_approx_f32(tr1.z, -99.0, "phase 1 (0 entities): filtered let..else");

    // Frame 2: Phase 2 (1 Boss entity: boss_alpha, x=10, y=3, sh=42, ai=Enraged(100))
    app.run_fixed();
    let tr2 = app.translation(marker);
    assert_approx_f32(tr2.x, 10.0, "phase 2 (1 entity): px");
    assert_approx_f32(tr2.y, 145.0, "phase 2 (1 entity): 3 + 42 + 100");
    assert_approx_f32(tr2.z, 13.0, "phase 2 (1 entity): named+filter 10+3");

    // Frame 3: Phase 3 (2 Boss entities -> single(p) and single(e, p, sh, ai) MUST return None;
    // `.named("boss_alpha")` still uniquely matches boss_alpha!)
    app.run_fixed();
    let tr3 = app.translation(marker);
    assert_approx_f32(tr3.x, -1.0, "phase 3 (2 entities): px must reset to None");
    assert_approx_f32(
        tr3.y,
        -1.0,
        "phase 3 (2 entities): ty_sum must reset to None",
    );
    assert_approx_f32(
        tr3.z,
        13.0,
        "phase 3 (2 entities): named boss_alpha still 1",
    );

    // Frame 4: Phase 4 (despawn boss_beta -> back to 1 Boss entity!)
    app.run_fixed();
    let tr4 = app.translation(marker);
    assert_approx_f32(tr4.x, 10.0, "phase 4 (2->1 entity): px recovers Some");
    assert_approx_f32(tr4.y, 145.0, "phase 4 (2->1 entity): ty_sum recovers Some");
    assert_approx_f32(tr4.z, 13.0, "phase 4 (2->1 entity): named boss_alpha");
}

#[test]
fn jit_executes_destructured_closures_fsm_reduce_and_opt_narrowing() {
    let mut app = TestApp::minimal();
    let src = r#"
module m2::live_destructured;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { dx: f32 = 0.0 }
component Shield { hp: f32 = 0.0 }
message Bonus { pts: f32 = 0.0 }
tag Item;
tag Marker;

fsm GuardAi for entity query(p: &Pos, s: ?&mut Shield) {
    @default Calm,
    Active,
    transition Calm -> Active when |(p, _)| p.x > 4.0 do |(_, sh)| {
        if sh.is_some() {
            sh.hp += 5.0;
        }
    };
}

sys setup {
    spawn {
        EntityName("marker"),
        Marker,
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
    spawn {
        Item,
        GuardAi::Calm,
        Pos { x: 5.0, y: 1.0 },
        Vel { dx: 2.0 },
        Shield { hp: 10.0 },
    };
    spawn {
        Item,
        GuardAi::Calm,
        Pos { x: 1.0, y: 1.0 },
        Vel { dx: 3.0 },
    };
    send(Bonus { pts: 7.0 });
    send(Bonus { pts: 13.0 });
}

sys step_m2 {
    // 1. 1-term |(p)| and 2-term |(p, v)| destructuring
    query(p: &mut Pos, v: &Vel).with<Item>().update(|(p, v)| {
        p.x += v.dx;
    });

    // 2. Destructured Option<&mut Shield> narrowing + wildcard
    query(_e: Entity, sh: ?&mut Shield).with<Item>().update(|(_, sh)| {
        if sh.is_some() {
            sh.hp += 1.0;
        }
    });

    // 3. Destructured reduce on query and messages
    let total_x = query(p: &Pos).with<Item>().reduce(0.0, |acc, (p,)| acc + p.x);
    let total_sh = query(s: &Shield, ai: &GuardAi).reduce(0.0, |acc, (s, ai)| {
        if ai == GuardAi::Active { acc + s.hp } else { acc }
    });
    let total_msg = messages<Bonus>().reduce(0.0, |acc, (m)| acc + m.pts);

    query(tf: &mut Transform).with<Marker>().update(|(tf)| {
        tf.translation.x = total_x;
        tf.translation.y = total_sh;
        tf.translation.z = total_msg;
    });
}

schedule Startup { setup }
schedule FixedUpdate {
    chain all {
        GuardAi,
        step_m2,
    }
}
"#;

    app.world_mut()
        .reload_kratu_source(src, "m2_destructured.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload m2_destructured");

    app.update();
    app.run_fixed();

    let marker = app.expect_entity("marker");
    let tr = app.translation(marker);
    // Item 1: x: 5 + 2 = 7; Item 2: x: 1 + 3 = 4 -> sum = 11
    assert_approx_f32(tr.x, 11.0, "destructured update + reduce sum x");
    // GuardAi ran before step_m2: Item 1 transitioned Calm->Active (x=5>4), sh.hp: 10 + 5 = 15, then + 1 in step_m2 = 16
    assert_approx_f32(tr.y, 16.0, "fsm when/do destructured + opt narrowing");
    // Bonus messages: 7 + 13 = 20
    assert_approx_f32(tr.z, 20.0, "messages reduce destructured");
}

#[test]
fn jit_executes_iter2_paren_pattern_let_none_and_narrowed_global_transform() {
    let mut app = TestApp::minimal();
    let src = r#"
module m2::live_iter2_regressions;
use kalpa::prelude;

tag Marker;
tag HasGtf;
enum Kind { A, B }

fn add_paren(x: (f32)) -> (f32,) {
    (x,)
}

sys setup {
    spawn {
        EntityName("marker"),
        Marker,
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
    spawn {
        HasGtf,
        Transform { translation: vec3(1.0, 2.0, 3.0) },
    };
}

sys verify_iter2 {
    // Fix 1: `let (a) = 42.0;` + `Some((x))`
    let (a) = 42.0;
    let (a_tup,) = add_paren(a);
    let opt_f: Option<f32> = Some(8.0);
    let bonus = match opt_f {
        Some((v)) => v,
        None => 0.0,
    };

    // Fix 2 & 5: nested/enum tuple match + `let () = ();`
    let () = ();
    let score = match (Kind::B, true) {
        (Kind::A, _) => 1.0,
        (Kind::B, true) => 5.0,
        (Kind::B, false) => 2.0,
    };

    // Fix 3: `let None = opt else { return; };`
    let empty: Option<i32> = None;
    let None = empty else {
        return;
    };

    // Fix 4: narrowed destructured `Option<&GlobalTransform>` `.forward()`
    let mut gtf_z = 0.0;
    query(gtf: Option<&GlobalTransform>).with<HasGtf>().for_each(|(gtf)| {
        if gtf.is_some() {
            let f = gtf.forward();
            gtf_z += f.z;
        }
    });

    query(tf: &mut Transform).with<Marker>().update(|(tf)| {
        tf.translation.x = a_tup;
        tf.translation.y = bonus + score;
        tf.translation.z = gtf_z;
    });
}

schedule Startup { setup }
schedule FixedUpdate { verify_iter2 }
"#;

    app.world_mut()
        .reload_kratu_source(src, "m2_iter2.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload m2_iter2");

    app.update();
    app.run_fixed();

    let marker = app.expect_entity("marker");
    let tr = app.translation(marker);
    assert_approx_f32(tr.x, 42.0, "let (a) = 42.0 must preserve 42.0");
    assert_approx_f32(tr.y, 13.0, "Some((8.0)) + enum tuple match (5.0) = 13.0");
    assert_approx_f32(tr.z, -1.0, "GlobalTransform::IDENTITY.forward().z = -1.0");
}

#[test]
fn jit_lexical_locals_scoping_adv8_for_match_let_else_and_exprs() {
    let mut app = TestApp::minimal();
    let src = r#"
module m2::live_iter8_lexical_locals;
use kalpa::prelude;

component Out { a: i32 = 0, r: i32 = 0 }
tag TAdv0;
tag TAdv1;
tag TFor;
tag TMatch;
tag TExpr;
tag TLetElse;
tag TForEach;

sys setup {
    spawn { EntityName("adv8_0"), TAdv0, Out { a: 0, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
    spawn { EntityName("adv8_1"), TAdv1, Out { a: 1, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
    spawn { EntityName("for_sh"), TFor, Out { a: 0, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
    spawn { EntityName("match_sh"), TMatch, Out { a: 0, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
    spawn { EntityName("expr_sh"), TExpr, Out { a: 0, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
    spawn { EntityName("letelse_sh"), TLetElse, Out { a: 0, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
    spawn { EntityName("foreach_sh"), TForEach, Out { a: 0, r: 0 }, Transform { translation: vec3(0.0, 0.0, 0.0) } };
}

sys run_scoping {
    // Adv8_a0: init a = 0 -> takes else { let r = 2; } -> (a=2, r=0)
    query(o: &mut Out, tf: &mut Transform).with<TAdv0>().update(|(o, tf)| {
        let mut r: i32 = 0;
        if o.a > 0 {
            r = 1;
        } else {
            let r: i32 = 2;
            o.a = r;
        }
        o.r = r;
        tf.translation.x = o.a as f32;
        tf.translation.y = o.r as f32;
    });

    // Adv8_a1: init a = 1 -> takes then { r = 1; } -> (a=1, r=1)
    query(o: &mut Out, tf: &mut Transform).with<TAdv1>().update(|(o, tf)| {
        let mut r: i32 = 0;
        if o.a > 0 {
            r = 1;
        } else {
            let r: i32 = 2;
            o.a = r;
        }
        o.r = r;
        tf.translation.x = o.a as f32;
        tf.translation.y = o.r as f32;
    });

    // for_shadow: inner `let r = 99` must not clobber outer `r = 5`
    query(o: &mut Out, tf: &mut Transform).with<TFor>().update(|(o, tf)| {
        let mut r: i32 = 5;
        for _i in 0..1 {
            let r: i32 = 99;
            o.a = r;
        }
        o.r = r;
        tf.translation.x = o.a as f32;
        tf.translation.y = o.r as f32;
    });

    // match_shadow: inner `let r = 99` in arm must not clobber outer `r = 5`
    query(o: &mut Out, tf: &mut Transform).with<TMatch>().update(|(o, tf)| {
        let mut r: i32 = 5;
        match o.a {
            0 => {
                let r: i32 = 99;
                o.a = r;
            }
            _ => {}
        }
        o.r = r;
        tf.translation.x = o.a as f32;
        tf.translation.y = o.r as f32;
    });

    // if-expr and match-expr block-scoped `let` must not clobber outer `r = 5`
    query(o: &mut Out, tf: &mut Transform).with<TExpr>().update(|(o, tf)| {
        let mut r: i32 = 5;
        let x = if o.a == 0 {
            let r: i32 = 12;
            r
        } else {
            let r: i32 = 99;
            r
        };
        let y = match o.a {
            0 => {
                let r: i32 = 34;
                r
            }
            _ => 0,
        };
        o.a = x + y;
        o.r = r;
        tf.translation.x = o.a as f32;
        tf.translation.y = o.r as f32;
    });

    // let...else `else` block `let` must not clobber outer `r = 5`
    query(o: &mut Out, tf: &mut Transform).with<TLetElse>().update(|(o, tf)| {
        let mut r: i32 = 5;
        let opt: Option<i32> = None;
        for _i in 0..1 {
            let Some(v) = opt else {
                let r: i32 = 77;
                o.a = r;
                break;
            };
            o.a = v;
        }
        o.r = r;
        tf.translation.x = o.a as f32;
        tf.translation.y = o.r as f32;
    });

    // inner .for_each closure `let` must not clobber outer `r = 5`
    let mut outer_r: i32 = 5;
    let mut got_a: i32 = 0;
    query(o: &Out).with<TForEach>().for_each(|(o)| {
        let _unused = o.a;
        let outer_r: i32 = 88;
        got_a = outer_r;
    });
    query(tf: &mut Transform).with<TForEach>().update(|(tf)| {
        tf.translation.x = got_a as f32;
        tf.translation.y = outer_r as f32;
    });
    let _touch = outer_r;
    outer_r = 0;
    let _ = outer_r;
}

schedule Startup { setup }
schedule FixedUpdate { run_scoping }
"#;

    app.world_mut()
        .reload_kratu_source(src, "m2_iter8_lexical.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload m2_iter8_lexical");

    app.update();
    app.run_fixed();

    let e_adv0 = app.expect_entity("adv8_0");
    let adv0 = app.translation(e_adv0);
    assert_approx_f32(adv0.x, 2.0, "Adv8_a0 o.a");
    assert_approx_f32(adv0.y, 0.0, "Adv8_a0 o.r");

    let e_adv1 = app.expect_entity("adv8_1");
    let adv1 = app.translation(e_adv1);
    assert_approx_f32(adv1.x, 1.0, "Adv8_a1 o.a");
    assert_approx_f32(adv1.y, 1.0, "Adv8_a1 o.r");

    let e_for = app.expect_entity("for_sh");
    let for_sh = app.translation(e_for);
    assert_approx_f32(for_sh.x, 99.0, "for_shadow o.a");
    assert_approx_f32(for_sh.y, 5.0, "for_shadow o.r");

    let e_match = app.expect_entity("match_sh");
    let match_sh = app.translation(e_match);
    assert_approx_f32(match_sh.x, 99.0, "match_shadow o.a");
    assert_approx_f32(match_sh.y, 5.0, "match_shadow o.r");

    let e_expr = app.expect_entity("expr_sh");
    let expr_sh = app.translation(e_expr);
    assert_approx_f32(expr_sh.x, 46.0, "if_expr + match_expr o.a");
    assert_approx_f32(expr_sh.y, 5.0, "if_expr + match_expr o.r");

    let e_letelse = app.expect_entity("letelse_sh");
    let letelse_sh = app.translation(e_letelse);
    assert_approx_f32(letelse_sh.x, 77.0, "let_else_shadow o.a");
    assert_approx_f32(letelse_sh.y, 5.0, "let_else_shadow o.r");

    let e_foreach = app.expect_entity("foreach_sh");
    let foreach_sh = app.translation(e_foreach);
    assert_approx_f32(foreach_sh.x, 88.0, "for_each_shadow o.a");
    assert_approx_f32(foreach_sh.y, 5.0, "for_each_shadow o.r");
}

#[test]
fn jit_executes_tier5_let_some_else_on_opt_mut_in_query_and_fsm() {
    let mut app = TestApp::minimal();
    let src = r#"
module m2::live_tier5_opt_let_else;
use kalpa::prelude;

component C { x: u32 = 1 }
component OptMut { acc: u32 = 0 }
tag HasC;
tag Marker;

fsm OptFsm for entity query(om: Option<&mut OptMut>, ro: Option<&C>) {
    @default Idle {
        tick |(om, ro)| {
            let Some(m) = om else {
                return;
            };
            m.acc += 5_u32;
            let Some(_) = ro else {
                return;
            };
            m.acc += 1_u32;
        }
    },
}

sys setup {
    spawn {
        EntityName("marker"),
        Marker,
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
    spawn {
        HasC,
        C { x: 10_u32 },
        OptFsm::Idle,
        OptMut { acc: 0_u32 },
    };
    // Entity without C or OptMut to verify `else { return; }` skips safely.
    spawn {
        HasC,
        OptFsm::Idle,
    };
}

sys step {
    query(c: Option<&mut C>).with<HasC>().update(|(opt_c,)| {
        let Some(c) = opt_c else {
            return;
        };
        c.x += 5_u32;
    });
    let mut c_val: u32 = 0_u32;
    if let Some(c) = single(c: &C).with<HasC>() {
        c_val = c.x;
    }
    let mut m_val: u32 = 0_u32;
    if let Some(m) = single(m: &OptMut) {
        m_val = m.acc;
    }
    query(tf: &mut Transform).with<Marker>().update(|(tf,)| {
        tf.translation.x = c_val as f32;
        tf.translation.y = m_val as f32;
    });
}

schedule Startup { setup }
schedule FixedUpdate {
    chain All {
        OptFsm,
        step,
    }
}
"#;

    app.world_mut()
        .reload_kratu_source(src, "m2_tier5_opt_let_else.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("reload m2_tier5_opt_let_else");

    app.update();
    app.run_fixed();

    let marker = app.expect_entity("marker");
    let tr = app.translation(marker);
    assert_approx_f32(tr.x, 15.0, "let Some(c) = opt_c else { return; }; c.x += 5");
    assert_approx_f32(
        tr.y,
        6.0,
        "fsm tick let Some(m) = om else { return; }; m.acc += 5 + 1",
    );
}
