#![forbid(unsafe_code)]
//! Expanded coverage suite for `kratu::fmt`, `kratu::lint`, `kratu::sema::const_eval`,
//! `kratu::mir::passes`, `kratu::sema::expr`, `kratu::syntax::lexer`, and `kratu::diagnostic`.

mod common;

use std::fmt::Write as _;

use kratu::fmt::{FormatConfig, check_formatted, format_kratu_with_config};
use kratu::lint::{ALL_LINTS, LintConfig, LintLevel, find_lint_rule};
use kratu::mir::{BuildProfile, MirExpr, MirSink, MirStmt, passes};
use kratu::{
    Diagnostic, HostSchema, Severity, analyze, format_kratu, lint_kratu, parse,
    standard_host_schema,
};

const CUBE_FILE: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
const ARENA_FILE: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const COLISEUM_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/coliseum.kratu");
const COLISEUM_FX_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/coliseum_fx.kratu");
const ORBITAL_TD_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/orbital_td.kratu");
const DUNGEON_TACTICS_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/dungeon_tactics.kratu");
const ASTRO_VECTOR_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/astro_vector.kratu");
const CYBER_SNAKE_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/cyber_snake.kratu");
const MARBLE_LABYRINTH_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/marble_labyrinth.kratu");
const NEON_BREAKER_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/neon_breaker.kratu");
const SKY_HOPPER_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/sky_hopper.kratu");

// ============================================================================
// 1. `kratu::fmt` Coverage
// ============================================================================

#[test]
fn fmt_idempotency_and_meta_comment_preservation_across_all_fixtures() {
    let fixtures = [
        ("cube.kratu", CUBE_FILE),
        ("arena.kratu", ARENA_FILE),
        ("coliseum.kratu", COLISEUM_FILE),
        ("coliseum_fx.kratu", COLISEUM_FX_FILE),
        ("orbital_td.kratu", ORBITAL_TD_FILE),
        ("dungeon_tactics.kratu", DUNGEON_TACTICS_FILE),
        ("astro_vector.kratu", ASTRO_VECTOR_FILE),
        ("cyber_snake.kratu", CYBER_SNAKE_FILE),
        ("marble_labyrinth.kratu", MARBLE_LABYRINTH_FILE),
        ("neon_breaker.kratu", NEON_BREAKER_FILE),
        ("sky_hopper.kratu", SKY_HOPPER_FILE),
    ];

    for (name, src) in fixtures {
        let once = format_kratu(src).unwrap_or_else(|e| panic!("{name} format failed: {e:?}"));
        let twice = format_kratu(&once).unwrap_or_else(|e| panic!("{name} reformat failed: {e:?}"));
        assert_eq!(once, twice, "{name} not idempotent");
        assert_eq!(check_formatted(&once), Ok(true), "{name} check_formatted");

        // Every `@meta(...)` and `//` comment line token payload survives formatting.
        for line in src.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("@meta(") {
                let prefix = &trimmed[..6];
                assert!(once.contains(prefix), "{name} dropped @meta");
            }
            if let Some(pos) = trimmed.find("//") {
                let comment = trimmed[pos..].trim();
                assert!(once.contains(comment), "{name} dropped comment `{comment}`");
            }
        }
        let reparsed = parse(&once);
        assert!(
            !reparsed
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error),
            "{name} formatted output has parse errors: {:?}",
            reparsed.diagnostics
        );
    }
}

#[test]
fn fmt_edge_constructs_and_malformed_input_errors() {
    let messy = r#"
// top comment
@meta(title: "FSM & Generics", tags: ["a", "b"])
module   demo::fmt_edges;

/* outer /* inner */ comment */
component Hp{val:f32=10.0,flag:bool=true,}
component OptComp{target:Option<Entity> = None,name:InlineStr<32> = "hi",}
relation Follow;

fsm Ai for entity require(Hp)
query(h:&mut Hp,opt:?&OptComp)
{
@default Idle,Active,
transition Idle->Active
when |c| c.h.val>0.0&&!c.h.flag
do |c|{
c.h.val=-c.h.val;
};
}

sys tick {
let mut arr=[1,2,3];
let x=arr[0];
let y:Option<bool> = Some(!false);
if x>=1&&x<=3{
info!("x={} y={}",x,y.is_some());
}
query(e:Entity,h:&mut Hp)
.with<OptComp>()
.without<Follow>()
.update(|c|{
c.h.val+=1.0;
});
remove<OptComp>(Entity::from_raw(0_u32));
}
"#;
    let once = format_kratu(messy).expect("valid edge script formats");
    assert!(once.contains("// top comment"));
    assert!(once.contains("/* outer /* inner */ comment */"));
    assert!(once.contains("@meta(title: \"FSM & Generics\", tags: [\"a\", \"b\"])"));
    assert!(once.contains("Option<Entity>"));
    assert!(once.contains("InlineStr<32>"));
    assert!(once.contains("arr[0]"));
    assert!(once.contains("info!(\"x={} y={}\", x, y.is_some())"));
    let twice = format_kratu(&once).expect("reformat succeeds");
    assert_eq!(once, twice);

    let custom = format_kratu_with_config(
        "module a;\n\n\nsys s {\nlet x = 1;\n}\n",
        &FormatConfig {
            indent_width: 2,
            max_blank_lines: 0,
        },
    )
    .expect("custom config formats");
    assert_eq!(custom, "module a;\nsys s {\n  let x = 1;\n}\n");

    // Empty input has no `module` header and fails gracefully with E0002.
    assert!(format_kratu("").is_err());
    assert!(check_formatted("").is_err());

    // Malformed inputs return Err without panicking.
    for broken in [
        "module bad;\nsys broken( { }\n",
        "module bad;\n/* unclosed\n",
        "module bad;\nconst S = \"unterminated;\n",
        "module bad;\nsys s { loop { break; } }\n",
    ] {
        let err = format_kratu(broken).expect_err("malformed input must error");
        assert!(!err.is_empty());
        assert!(check_formatted(broken).is_err());
    }
}

// ============================================================================
// 2. `kratu::lint` Coverage (All 14 Rules + Config Overrides)
// ============================================================================

#[test]
fn lint_covers_all_14_rules_overrides_and_broken_syntax() {
    assert_eq!(ALL_LINTS.len(), 14);
    for rule in ALL_LINTS {
        assert_eq!(find_lint_rule(rule.code), Some(rule));
        assert_eq!(find_lint_rule(&rule.code.to_ascii_lowercase()), Some(rule));
        assert_eq!(find_lint_rule(rule.name), Some(rule));
    }
    assert!(find_lint_rule("W9999").is_none());

    // W0101 (>300 lines), W0102 (unused decl), W0103 (spawn in for loop), W0104 (>64B dense comp)
    let mut long_src = String::from(
        "module demo::w01xx;\n\
         component UnusedComp { a: f32 = 1.0 }\n\
         component Small { v: f32 = 1.0 }\n\
         component HugeDense { buf: [f32; 20] = [0.0; 20] }\n\
         fn unused_helper() -> i32 { 1 }\n\
         sys touch {\n\
             for _i in 0..2 { spawn { Small { v: 1.0 } }; }\n\
             query(h: &HugeDense).count();\n\
         }\n\
         schedule Update { touch }\n",
    );
    for i in 0..305 {
        let _ = writeln!(long_src, "// pad {i}");
    }
    let w01_rep = lint_kratu(&long_src, &HostSchema::default(), &LintConfig::default());
    let w01_codes: Vec<&str> = w01_rep.diagnostics.iter().map(|d| d.code).collect();
    assert!(w01_codes.contains(&"W0101"), "{w01_codes:?}");
    assert!(w01_codes.contains(&"W0102"), "{w01_codes:?}");
    assert!(w01_codes.contains(&"W0103"), "{w01_codes:?}");
    assert!(w01_codes.contains(&"W0104"), "{w01_codes:?}");

    // W0201..W0207, W0209, W0210 in a valid module script
    let w02_src = r#"
module demo::w02_lints;
extern component Transform;
const bad_const: i32 = 1;
component bad_comp { x: f32 = 0.0 }
entity event bad_event { v: f32 }

@par
sys BadSys {
    let _c = bad_const;
    let a = true;
    let _b = a == true;
    let _s = a == a;
    let mut unused_mut = 1;
    let _v = unused_mut;
    query(c: &bad_comp).count();
    return;
    let _dead = 2;
}

@par
sys no_par {
    let _x = 1;
}

sys EmptyOrphan {}
on bad_event(_ev, _target: Entity) {}
schedule Update { BadSys, no_par }
"#;
    let rep = lint_kratu(w02_src, &standard_host_schema(), &LintConfig::default());
    assert_eq!(rep.error_count, 0, "{:#?}", rep.diagnostics);
    for expected in [
        "W0201", "W0202", "W0203", "W0204", "W0205", "W0206", "W0207", "W0209", "W0210",
    ] {
        assert!(
            rep.diagnostics.iter().any(|d| d.code == expected),
            "missing {expected} in {:#?}",
            rep.diagnostics
        );
    }

    // `--deny-warnings` promotes all warnings to errors
    let deny_cfg = LintConfig {
        deny_warnings: true,
        ..LintConfig::default()
    };
    let deny_rep = lint_kratu(w02_src, &standard_host_schema(), &deny_cfg);
    assert_eq!(deny_rep.warning_count, 0);
    assert_eq!(deny_rep.error_count, deny_rep.diagnostics.len());
    assert!(deny_rep.error_count >= 9);

    // Clean suppression of every triggered lint yields zero errors & zero warnings
    let mut suppress_cfg = LintConfig {
        deny_warnings: true,
        ..LintConfig::default()
    };
    for rule in ALL_LINTS {
        suppress_cfg.allow(rule.name);
    }
    let suppressed = lint_kratu(w02_src, &standard_host_schema(), &suppress_cfg);
    assert_eq!(suppressed.error_count, 0);
    assert_eq!(suppressed.warning_count, 0);

    // `warn` override restores warning when default or previously allowed
    let mut warn_cfg = LintConfig::default();
    warn_cfg.allow("W0202");
    warn_cfg.warn("W0202");
    assert_eq!(warn_cfg.effective_level("W0202"), LintLevel::Warn);

    // W0208 (`missing_module_header`) + broken script still emits W0208 alongside parse/sema errors
    let broken_rep = lint_kratu(
        "sys bad { while true {} }\n",
        &HostSchema::default(),
        &LintConfig::default(),
    );
    assert!(broken_rep.error_count >= 1);
    assert!(broken_rep.diagnostics.iter().any(|d| d.code == "W0208"));
}

// ============================================================================
// 3. `sema::const_eval` & `sema::expr` Coverage
// ============================================================================

#[test]
fn sema_const_eval_expressions_casts_vectors_structs_and_repeat_edges() {
    let src = r#"
module test::const_eval;

enum Mode { Off = 0, On = 3 }

struct VecPair {
    a: vec2 = vec2(1.0),
    b: vec3 = vec3::UP,
    c: vec4 = vec4(1.0),
    q: quat = quat(0.0, 0.0, 0.0, 1.0),
    m: mat4 = mat4::IDENTITY,
    flag: Option<bool> = Some(true),
    mode: Option<Mode> = Some(Mode::On),
    ent: Option<Entity> = None,
}

const B_LOGIC: bool = (true && !false) || (false == true) || (true != false);
const F32_MATH: f32 = -(1.0 + 2.0 - 0.5) * 4.0 / 2.0 % 3.0;
const F32_CMP: bool = (1.0 < 2.0) && (2.0 <= 2.0) && (3.0 > 2.0) && (3.0 >= 3.0) && (1.0 == 1.0) && (1.0 != 2.0);
const F64_MATH: f64 = 1.0 + 2.0_f64 - 0.5_f64 * 2.0_f64 / 2.0_f64 % 1.5_f64;
const F64_CMP: bool = (1.0_f64 < 2.0_f64) && (2.0_f64 <= 2.0_f64) && (3.0_f64 > 2.0_f64) && (3.0_f64 >= 3.0_f64);
const INT_MATH: u32 = ((1 + 2_u32) * 4_u32 - 2_u32) / 2_u32 % 5_u32 | (1_u32 & 3_u32) ^ (1_u32 << 2_u32 >> 1_u32);
const SIGNED_NEG: i32 = ~(-5_i32);
const INT_CMP: bool = (1_i32 < 2_i32) && (2_i32 <= 2_i32) && (3_i32 > 2_i32) && (3_i32 >= 3_i32);
const VEC_SPLATS: vec4 = vec4(1.0);
const VEC_OPS: vec3 = -(vec3(1.0, 2.0, 3.0) + vec3(0.5)) * 2.0 / 2.0 - vec3::ZERO;
const VEC_EQ: bool = (vec2(1.0) == vec2::ONE) && (vec3::UP != vec3::ZERO);
const CASTS_1: u8 = true as u8;
const CASTS_2: f64 = (42_i32 as f32) as f64;
const CASTS_3: i32 = (3.5_f64 as f32) as i32;
const CASTS_4: u32 = true as u32;
const CASTS_5: i32 = true as i32;
const STRUCT_C: VecPair = VecPair { a: vec2(2.0, 3.0) };
const N_SHIFT: u32 = ((1 << 2) + (8 >> 1)) ^ 0;
const ARR_REP: [f32; N_SHIFT] = [1.25; (1 + 7)];

component Holder {
    pair: VecPair = STRUCT_C,
    arr: [f32; 8] = ARR_REP,
    opt_pair: Option<VecPair> = Some(VecPair {}),
    opt_none_bool: Option<bool> = None,
    opt_none_mode: Option<Mode> = None,
    label: InlineStr<8> = "ok",
}

sys use_all {
    let _b = B_LOGIC && F32_CMP && F64_CMP && INT_CMP && VEC_EQ;
    let _n = (F32_MATH as f64) + F64_MATH + (INT_MATH as f64) + (SIGNED_NEG as f64);
    let _v = VEC_SPLATS.x + VEC_OPS.y + (CASTS_1 as f32) + (CASTS_2 as f32) + (CASTS_3 as f32) + (CASTS_4 as f32) + (CASTS_5 as f32);
    query(h: &Holder).count();
}

schedule Update { use_all }
"#;
    let parsed = parse(src);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let mir = analyze(&parsed, &HostSchema::default()).expect("const eval script analyzes");
    assert!(!mir.components[0].default_bytes.is_empty());

    // Error cases in const_eval: repeat overflow, negative/local-shadowed repeat, length mismatch, InlineStr overflow.
    for (bad, code) in [
        (
            "module e;\nsys s { let _a = [0_u8; 1 << 64]; }\nschedule Update { s }\n",
            "E0104",
        ),
        (
            "module e;\nsys s { let _a = [0_u8; -1]; }\nschedule Update { s }\n",
            "E0102",
        ),
        ("module e;\nconst A: [u8; 3] = [0_u8; 2];\n", "E0111"),
        (
            "module e;\nconst A: [u8; 2] = [1_u8, 2_u8, 3_u8];\n",
            "E0111",
        ),
        (
            "module e;\ncomponent C { s: InlineStr<4> = \"too_long\", }\n",
            "E0111",
        ),
        (
            "module e;\nconst N: u32 = 4;\nsys s { let N = 2; let _a = [0_u8; N]; }\nschedule Update { s }\n",
            "E0102",
        ),
    ] {
        let diags = analyze(&parse(bad), &HostSchema::default()).unwrap_err();
        assert!(
            diags.iter().any(|d| d.code == code),
            "expected {code} for `{bad}`, got {diags:#?}"
        );
    }
}

#[test]
fn sema_expr_lvalue_borrows_swizzles_opt_aliases_and_match_errors() {
    // Valid `if let Some(sh) = c.opt_col` in-place mutation + InputSnapshot + GlobalTransform + Option methods.
    let ok_src = r#"
module test::sema_expr_ok;

extern resource InputSnapshot;
extern component GlobalTransform;

enum StateTag { A, B }
component Shield { hp: f32 = 10.0 }

@par
sys read_only_par(gt_res: &InputSnapshot) {
    let _k = gt_res.is_pressed(Key::W) || gt_res.just_pressed(Key::Space) || gt_res.mouse_pressed(MouseButton::Left);
    query(gt: &GlobalTransform, sh: ?&Shield).update(|c| {
        let _f = c.gt.forward() + c.gt.right() + c.gt.up() + c.gt.translation();
        if let Some(s) = c.sh {
            let _v = s.hp;
        }
    });
}

sys mut_opt_alias {
    query(sh: ?&mut Shield).update(|c| {
        if let Some(s) = c.sh {
            s.hp -= 1.0;
        }
    });
    let mut v = vec3(1.0, 2.0, 3.0);
    v.y = 5.0;
    let opt: Option<bool> = Some(true);
    let _ = opt.is_some() && !opt.is_none() && opt.unwrap_or(false);
    let _m = match StateTag::A {
        StateTag::A => 1,
        StateTag::B => 2,
    };
}

schedule Update { read_only_par, mut_opt_alias }
"#;
    let parsed = parse(ok_src);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    analyze(&parsed, &standard_host_schema()).expect("valid sema::expr script");

    // Error paths in sema::expr
    let err_cases = [
        (
            "module e;\nsys s { 1 = 2; }\nschedule Update { s }\n",
            "E0302",
        ),
        (
            "module e;\nsys s { let x = 1; x = 2; }\nschedule Update { s }\n",
            "E0302",
        ),
        (
            "module e;\ncomponent C { v: f32 = 0.0 }\nsys s { query(c: &C).update(|r| { r.c.v = 1.0; }); }\nschedule Update { s }\n",
            "E0302",
        ),
        (
            "module e;\ncomponent C { v: f32 = 0.0 }\nsys s { query(c: ?&C).update(|r| { if let Some(x) = r.c { x.v = 1.0; } }); }\nschedule Update { s }\n",
            "E0302",
        ),
        (
            "module e;\ncomponent C { x: f32 = 0.0 }\nresource R { v: f32 = 0.0 }\n@par sys s(r: &mut R) { query(c: &mut C).update(|_| { r.v = 1.0; }); }\nschedule Update { s }\n",
            "E0202",
        ),
        (
            "module e;\nextern resource FrameTime;\nsys s(t: &FrameTime) { t.dt = 1.0; }\nschedule Update { s }\n",
            "E0302",
        ),
        (
            "module e;\nsys s { missing_var = 1; }\nschedule Update { s }\n",
            "E0301",
        ),
        (
            "module e;\nsys s { let mut a = [1, 2]; a[true] = 3; }\nschedule Update { s }\n",
            "E0102",
        ),
        (
            "module e;\nsys s { let mut x = 1; x[0] = 2; }\nschedule Update { s }\n",
            "E0102",
        ),
        (
            "module e;\nsys s { let mut v = vec3::ZERO; v.xy = vec2::ONE; }\nschedule Update { s }\n",
            "E0106",
        ),
        (
            "module e;\nsys s { let mut x = 1; x.foo = 2; }\nschedule Update { s }\n",
            "E0106",
        ),
        (
            "module e;\nsys s { let b = true; let _ = match b { true => 1 }; }\nschedule Update { s }\n",
            "E0112",
        ),
        (
            "module e;\nenum E { A, B }\nsys s { let e = E::A; let _ = match e { E::A => 1 }; }\nschedule Update { s }\n",
            "E0112",
        ),
        (
            "module e;\nsys s { let o: Option<bool> = None; let _ = match o { Some(_x) => 1 }; }\nschedule Update { s }\n",
            "E0112",
        ),
    ];
    for (bad, code) in err_cases {
        let diags = analyze(&parse(bad), &standard_host_schema()).unwrap_err();
        assert!(
            diags.iter().any(|d| d.code == code),
            "expected {code} for `{bad}`, got {diags:#?}"
        );
    }
}

// ============================================================================
// 4. `mir::passes` Coverage
// ============================================================================

#[test]
fn mir_passes_release_strip_hoist_par_dirty_paramset_and_coalesce() {
    let src = r#"
module test::mir_passes;

extern resource FrameTime;
extern component Transform;

tag TagA, TagB;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { vx: f32 = 1.0 }
resource Tuning { scale: f32 = 2.0 }

fn helper_with_gizmo(p: vec3) {
    debug::gizmo_sphere(p, 0.5, vec4::ONE);
}

sys pipeline_test(time: &FrameTime, tuning: &Tuning) {
    // Coalesced into SpawnBatch (no children)
    for i in 0..4 {
        spawn { Pos { x: i as f32, y: 0.0 } };
    }
    // NOT coalesced (has children) -> assigned TempSlot(1)
    for _j in 0..2 {
        spawn {
            Pos {},
            children [ spawn { Vel {} } ],
        };
    }

    helper_with_gizmo(vec3::ZERO);
    debug::gizmo_line(vec3::ZERO, vec3::UP, vec4::ONE);

    // Conflicting queries on Pos -> Pass 3 marks needs_param_set = true, parallel = false
    query(p: &mut Pos, v: &Vel)
        .with<TagA>()
        .probe("positions")
        .filter(|c| c.p.x > tuning.scale)
        .update(|c| {
            c.p.x += c.v.vx * time.dt;
        });

    query(p: &Pos).with<TagA>().count();
}

sys disjoint_test {
    // Disjoint query (Without<TagB> vs With<TagB>) does not need ParamSet
    query(p: &mut Pos).without<TagB>().update(|c| {
        c.p.y += 1.0;
    });
    query(p: &Pos).with<TagB>().count();
}

sys lazy_entity_test {
    let mut target: Option<Entity> = None;
    query(e: Entity).with<TagA>().for_each(|c| {
        target = Some(c.e);
    });
    if let Some(t) = target {
        query(p: &mut Pos, v: &mut Vel).entity(t).update(|inner| {
            if inner.v.vx > 0.0 {
                inner.p.x += inner.v.vx;
            }
        });
    }
}

schedule Update { pipeline_test, disjoint_test, lazy_entity_test }
"#;

    let parsed = parse(src);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let mut mir = analyze(&parsed, &standard_host_schema()).expect("analyze succeeds");

    // Verify Pass 4 coalescing & TempSlot
    let sys0 = &mir.systems[0];
    assert!(
        matches!(sys0.body[0], MirStmt::SpawnBatch { .. }),
        "expected child-free ForRange spawn coalesced into SpawnBatch, got {:?}",
        sys0.body[0]
    );
    let has_temp_slot_1 = matches!(
        &sys0.body[1],
        MirStmt::ForRange { body, .. }
            if matches!(&body[0], MirStmt::Spawn(sp) if sp.temp_slot == Some(1))
    );
    assert!(has_temp_slot_1, "expected TempSlot(1) on parent spawn");

    // Verify Pass 1 hoisting (`__kratu_hoist_`) & Pass 3 `needs_param_set`
    let has_hoist = sys0
        .body
        .iter()
        .any(|s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_hoist_")));
    assert!(has_hoist, "expected Pass 1 hoisted resource read");
    assert!(sys0.queries[0].needs_param_set);
    assert!(sys0.queries[1].needs_param_set);
    assert!(!sys0.queries[0].parallel);
    let sys_disjoint = &mir.systems[1];
    assert!(!sys_disjoint.queries[0].needs_param_set);
    assert!(!sys_disjoint.queries[1].needs_param_set);
    assert!(sys_disjoint.queries[0].parallel);

    // Verify Pass 2 selective dirty cols & lazy_mut
    let inner_q = &mir.systems[2].queries[1];
    assert!(inner_q.terms[0].lazy_mut);
    assert!(!inner_q.terms[1].lazy_mut);
    assert!(matches!(
        &inner_q.sink,
        MirSink::Update { selective_dirty_cols, .. } if selective_dirty_cols == &[0]
    ));

    // Verify Release stripping removes DebugGizmo & probe labels across systems and helper_fns.
    passes::run_passes_with_profile(&mut mir, BuildProfile::Release).expect("release pass");
    assert!(mir.helper_fns[0].body.is_empty());
    assert!(
        !mir.systems[0]
            .body
            .iter()
            .any(|s| matches!(s, MirStmt::DebugGizmo { .. }))
    );
    assert!(mir.systems[0].queries[0].probe_label.is_none());

    // Pass 3 rejects nested .entity(id) aliasing outer mutable query component (`E0201`).
    let alias_err = r#"
module test::nested_alias;
component Pos { x: f32 = 0.0 }
sys bad {
    query(e: Entity, p: &mut Pos).for_each(|c| {
        query(p2: &Pos).entity(c.e).count();
    });
}
schedule Update { bad }
"#;
    let diags = analyze(&parse(alias_err), &HostSchema::default()).unwrap_err();
    assert!(diags.iter().any(|d| d.code == "E0201"), "{diags:#?}");
    let _ = MirExpr::Literal(kratu::mir::MirConst::Unit);
}

// ============================================================================
// 5. `syntax::lexer` & `diagnostic` Coverage
// ============================================================================

#[test]
fn lexer_edge_tokens_error_recovery_and_lossless_cst() {
    let valid = "module lex;\nconst A: u32 = 0xdead_beef_u32 + 0b1010_u32 + 0o755_u32;\nconst B: f64 = 1.5e-3_f64;\n/* a /* b */ c */\nconst S: InlineStr<16> = \"a\\\"b\\\\c\\n\\r\\t\\0\\'d\";\n";
    let p_ok = parse(valid);
    assert!(p_ok.diagnostics.is_empty(), "{:?}", p_ok.diagnostics);
    assert_eq!(p_ok.source, valid);

    let broken_inputs = [
        "/* unclosed /* nested */",
        "\"unterminated",
        "\"bad\\qescape\"",
        "\"trailing\\",
        "let x = 1.;",
        "let x = 1e;",
        "let x = 0X10;",
        "let x = 0B10;",
        "let x = 0O10;",
        "let x = 0b102;",
        "let x = 0x;",
        "let x = 0x10_f32;",
        "let x = 16u32;",
        "let x = 16_u128;",
        "let x = 1.5_u32;",
        "let x = $;",
    ];
    for bad in broken_inputs {
        let p = parse(bad);
        assert!(
            p.diagnostics.iter().any(|d| d.code == "E0001"),
            "expected E0001 for `{bad}`, got {:?}",
            p.diagnostics
        );
        // Lossless CST invariant: full source text is preserved byte-for-byte.
        assert_eq!(p.source, bad);
    }
}

#[test]
fn diagnostic_renders_multispan_elision_and_unicode_safely() {
    // 1. Secondary span on a much earlier line triggers `... |` elision before primary.
    let src = "let first = 1;\n// line 2\n// line 3\nlet second = \"🦀日本語é\";\n";
    let first_off = src.find('1').expect("1");
    let crab_off = src.find('🦀').expect("crab");
    let jp_off = src.find('日').expect("jp");
    let diag_early_sec = Diagnostic {
        code: "E0102",
        severity: Severity::Error,
        span: (crab_off + 1)..(jp_off + 2), // mid-codepoint start and end
        message: "unicode span mismatch".into(),
        label: "problem here".into(),
        secondary: Some((first_off..first_off + 1, "first defined here".into())),
        help: Some("align types".into()),
    };
    let rendered = diag_early_sec.render("uni.kratu", src);
    assert!(rendered.contains("error[E0102]: unicode span mismatch"));
    assert!(rendered.contains("... |"));
    assert!(rendered.contains("- first defined here"));
    assert!(rendered.contains("^ problem here"));
    assert!(rendered.contains("= help: align types"));

    // 2. Secondary span on a much later line triggers `... |` elision after primary.
    let diag_late_sec = Diagnostic {
        code: "W0201",
        severity: Severity::Warning,
        span: first_off..first_off + 1,
        message: "early primary".into(),
        label: "primary label".into(),
        secondary: Some((crab_off..crab_off + 4, "later secondary".into())),
        help: None,
    };
    let rendered_late = diag_late_sec.render("uni.kratu", src);
    assert!(rendered_late.contains("warning[W0201]: early primary"));
    assert!(rendered_late.contains("... |"));
    assert!(rendered_late.contains("- later secondary"));

    // 3. Same-line pair where secondary appears AFTER primary.
    let same_line = "sys pair(a: &mut Foo, b: &Foo) {}\n";
    let a_pos = same_line.find("&mut Foo").expect("a");
    let b_pos = same_line.find("&Foo").expect("b");
    let diag_same = Diagnostic {
        code: "E0201",
        severity: Severity::Error,
        span: a_pos..a_pos + 8,
        message: "conflicting borrow".into(),
        label: "mutable borrow here".into(),
        secondary: Some((b_pos..b_pos + 4, "conflicting immutable borrow".into())),
        help: None,
    };
    let rendered_same = diag_same.render("pair.kratu", same_line);
    assert!(rendered_same.contains("^^^^^^^^"));
    assert!(rendered_same.contains("---- conflicting immutable borrow"));
    assert!(rendered_same.contains("mutable borrow here"));
}
