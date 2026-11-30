#![forbid(unsafe_code)]
//! Comprehensive integration tests for `kratu::wasm` (`compile_wasm`) coverage across
//! canonical fixtures, all Kratu ECS & expression features, and graceful error paths.

mod common;

use std::collections::HashSet;

use kratu::mir::{
    BinOp, MirExpr, MirModule, MirQueryAccess, MirSink, MirStmt, MirType, OptionMethodKind, UnaryOp,
};
use kratu::{HostSchema, KratuError, Severity, analyze, compile_wasm, parse, standard_host_schema};

use common::{MirModuleBuilder, QueryBuilder, SystemBuilder, lit};

const ECS_QUERIES_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
const ARENA_FILE: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const PHYSICS_UI_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/combined/physics_ui_sandbox.kratu");
const TACTICAL_HUD_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/combined/tactical_fsm_hud.kratu");
const COMPILER_MEGA_FILE: &str =
    include_str!("../../../examples/sandbox/assets/scripts/stress/stress_compiler_mega.kratu");

#[derive(Debug)]
struct WasmInspect {
    section_ids: Vec<u8>,
    custom_names: Vec<String>,
    imports: Vec<(String, String)>,
    exports: Vec<String>,
    func_count: u64,
    code_count: u64,
    has_dylink_mem_info: bool,
}

fn read_uleb128(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        let p = *pos;
        assert!(p < bytes.len(), "truncated uleb128 at {p}");
        let b = bytes[*pos];
        *pos += 1;
        res |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return res;
        }
        shift += 7;
    }
}

fn read_str(bytes: &[u8], pos: &mut usize) -> String {
    let len = read_uleb128(bytes, pos) as usize;
    assert!(*pos + len <= bytes.len(), "truncated wasm string");
    let s = std::str::from_utf8(&bytes[*pos..*pos + len]).expect("valid utf8 wasm name");
    *pos += len;
    s.to_owned()
}

fn inspect_wasm(wasm: &[u8]) -> WasmInspect {
    assert!(wasm.len() >= 8, "wasm too short");
    assert_eq!(&wasm[..4], b"\0asm", "invalid WASM magic");
    assert_eq!(&wasm[4..8], &[1, 0, 0, 0], "invalid WASM version 1");

    let mut pos = 8usize;
    let mut section_ids = Vec::new();
    let mut custom_names = Vec::new();
    let mut imports = Vec::new();
    let mut exports = Vec::new();
    let mut func_count = 0u64;
    let mut code_count = 0u64;
    let mut has_dylink_mem_info = false;
    let mut prev_non_custom = 0u8;

    while pos < wasm.len() {
        let sec_id = wasm[pos];
        pos += 1;
        let sec_len = read_uleb128(wasm, &mut pos) as usize;
        assert!(
            pos + sec_len <= wasm.len(),
            "section {sec_id} out of bounds"
        );
        let payload = &wasm[pos..pos + sec_len];
        pos += sec_len;

        if sec_id != 0 {
            assert!(
                sec_id > prev_non_custom,
                "WASM sections out of order: {sec_id} after {prev_non_custom}"
            );
            prev_non_custom = sec_id;
        }
        section_ids.push(sec_id);

        let mut sp = 0usize;
        match sec_id {
            0 => {
                let cname = read_str(payload, &mut sp);
                if cname == "dylink.0" && sp < payload.len() && payload[sp] == 1 {
                    has_dylink_mem_info = true;
                }
                custom_names.push(cname);
            }
            2 => {
                let count = read_uleb128(payload, &mut sp);
                for _ in 0..count {
                    let mod_name = read_str(payload, &mut sp);
                    let sym_name = read_str(payload, &mut sp);
                    let kind = payload[sp];
                    sp += 1;
                    match kind {
                        0x00 => {
                            let _tidx = read_uleb128(payload, &mut sp);
                        }
                        0x01 => {
                            let _elem = payload[sp];
                            let flags = payload[sp + 1];
                            sp += 2;
                            let _min = read_uleb128(payload, &mut sp);
                            if (flags & 1) != 0 {
                                let _max = read_uleb128(payload, &mut sp);
                            }
                        }
                        0x02 => {
                            let flags = payload[sp];
                            sp += 1;
                            let _min = read_uleb128(payload, &mut sp);
                            if (flags & 1) != 0 {
                                let _max = read_uleb128(payload, &mut sp);
                            }
                        }
                        0x03 => {
                            sp += 2; // valtype + mutability
                        }
                        other => panic!("unexpected import kind {other}"),
                    }
                    imports.push((mod_name, sym_name));
                }
            }
            3 => {
                func_count = read_uleb128(payload, &mut sp);
            }
            7 => {
                let count = read_uleb128(payload, &mut sp);
                for _ in 0..count {
                    let ename = read_str(payload, &mut sp);
                    let _kind = payload[sp];
                    sp += 1;
                    let _idx = read_uleb128(payload, &mut sp);
                    exports.push(ename);
                }
            }
            10 => {
                code_count = read_uleb128(payload, &mut sp);
            }
            _ => {}
        }
    }
    assert_eq!(pos, wasm.len(), "trailing bytes after final WASM section");

    WasmInspect {
        section_ids,
        custom_names,
        imports,
        exports,
        func_count,
        code_count,
        has_dylink_mem_info,
    }
}

fn validate_with_node_if_present(label: &str, wasm: &[u8]) {
    let Ok(ver) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !ver.status.success() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "kratu_wasm_cov_{}_{}.wasm",
        std::process::id(),
        label.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    std::fs::write(&tmp, wasm).expect("write temp wasm");
    let out = std::process::Command::new("node")
        .args([
            "-e",
            "new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));",
        ])
        .arg(&tmp)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "V8 WebAssembly validation failed for `{label}`:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn compile_src_to_wasm(label: &str, src: &str, schema: &HostSchema) -> WasmInspect {
    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error),
        "{label} parse errors: {:#?}",
        parsed.diagnostics
    );
    let mir = analyze(&parsed, schema).unwrap_or_else(|e| panic!("{label} sema failed: {e:#?}"));
    let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("{label} compile_wasm failed: {e}"));
    assert_eq!(wasm.metadata.name, mir.name);
    let info = inspect_wasm(&wasm.wasm_bytes);
    assert!(
        info.has_dylink_mem_info,
        "{label} missing dylink.0 MEM_INFO"
    );
    assert!(
        info.custom_names.contains(&"dylink.0".to_owned()),
        "{label} missing dylink.0 custom section"
    );
    assert_eq!(
        info.func_count, info.code_count,
        "{label} func/code count mismatch"
    );
    assert!(
        info.exports.contains(&"kalpa_module_init".to_owned()),
        "{label} missing kalpa_module_init export"
    );
    assert!(
        info.exports
            .contains(&"__wasm_apply_data_relocs".to_owned()),
        "{label} missing __wasm_apply_data_relocs export"
    );
    for req_import in [
        ("env", "__memory_base"),
        ("env", "__table_base"),
        ("env", "__stack_pointer"),
        ("env", "memory"),
        ("env", "__indirect_function_table"),
        ("env", "host_sinf"),
        ("env", "host_cosf"),
        ("env", "host_quat_from_euler"),
    ] {
        assert!(
            info.imports
                .iter()
                .any(|(m, n)| m == req_import.0 && n == req_import.1),
            "{label} missing import {req_import:?}"
        );
    }
    validate_with_node_if_present(label, &wasm.wasm_bytes);
    info
}

#[test]
fn wasm_arena_and_flagship_fixtures_valid_sections_and_exports() {
    let schema = HostSchema::from_manifest_json(include_str!(
        "../../../.kalpa/schema_manifest.json"
    ))
    .expect("parse schema_manifest.json");
    for (name, src) in [
        ("01_ecs_queries.kratu", ECS_QUERIES_FILE),
        ("arena.kratu", ARENA_FILE),
        ("physics_ui_sandbox.kratu", PHYSICS_UI_FILE),
        ("tactical_fsm_hud.kratu", TACTICAL_HUD_FILE),
        ("stress_compiler_mega.kratu", COMPILER_MEGA_FILE),
    ] {
        let info = compile_src_to_wasm(name, src, &schema);
        assert!(info.section_ids.contains(&1)); // Type
        assert!(info.section_ids.contains(&2)); // Import
        assert!(info.section_ids.contains(&3)); // Function
        assert!(info.section_ids.contains(&7)); // Export
        assert!(info.section_ids.contains(&9)); // Element
        assert!(info.section_ids.contains(&10)); // Code
        assert!(info.section_ids.contains(&11)); // Data
        let unique_exports: HashSet<&str> = info.exports.iter().map(String::as_str).collect();
        assert_eq!(unique_exports.len(), info.exports.len());
    }
}

#[test]
fn wasm_empty_module_produces_minimal_valid_image() {
    let src = "module test::empty_wasm;\n";
    let info = compile_src_to_wasm("empty_wasm", src, &HostSchema::default());
    assert_eq!(info.func_count, 2); // __wasm_apply_data_relocs + kalpa_module_init
    assert!(!info.section_ids.contains(&9)); // no element table entries needed
}

#[test]
fn wasm_comprehensive_ecs_features_and_query_sinks() {
    let src = r#"
@meta(title: "WASM ECS Coverage")
module test::wasm_ecs;

extern resource FrameTime, InputSnapshot;
extern component Transform, GlobalTransform, EntityName;
extern message AppExit;

struct Stats {
    hp: f32 = 10.0,
    tag_id: u16 = 3_u16,
    active: bool = true,
}

enum Faction {
    Neutral = 0,
    Ally = 2,
    Foe = 5,
}

tag Marker, Dead, Ignored;
relation Follow;

component UnitData require(Transform) {
    stats: Stats = Stats { hp: 25.0 },
    faction: Faction = Faction::Ally,
    label: InlineStr<16> = "unit",
    leader: Option<Entity> = None,
}

@sparse component Shield {
    points: f32 = 50.0,
}

resource WorldClock {
    ticks: u64 = 0_u64,
    sum_hp: f32 = 0.0,
    last_target: Option<Entity> = None,
}

state Phase { @default Boot, Play, Over }
substate CombatRound of Phase::Play { @default Wave1, Boss }

event GlobalBell { intensity: f32 }
entity event HitEvent { amount: f32, crit: bool }
message ScoreMsg { delta: i32 }

fsm PatrolAi for entity require(Transform, UnitData)
    query(tf: &Transform, ud: &mut UnitData, rel: ?&Follow)
{
    @default Idle,
    Moving,
    transition Idle -> Moving
        when |c| c.ud.stats.active
        do |c| {
            c.ud.stats.hp += 1.0;
            if let Some(r) = c.rel {
                trigger(r.target, HitEvent { amount: 2.5, crit: true });
            }
        };
    transition Moving -> Idle
        when |c| !c.ud.stats.active;
}

sys spawn_world {
    spawn {
        EntityName("leader"),
        Transform { translation: vec3(1.0, 2.0, 3.0) },
        UnitData { faction: Faction::Foe, label: "boss_lead" },
        Shield { points: 80.0 },
        children [
            spawn {
                Marker,
                Transform { translation: vec3(0.0, 1.0, 0.0) },
                UnitData {},
            },
        ],
    };
    spawn_batch(0..=3, |i| {
        Marker,
        Transform { translation: vec3(i as f32, 0.0, 0.0) },
        UnitData {},
    });
    // Empty batch range exercises runtime empty-range skip branch.
    spawn_batch(5..2, |j| {
        Marker,
        Transform { translation: vec3(j as f32, 0.0, 0.0) },
        UnitData {},
    });
    // u32 range spawn_batch
    spawn_batch(0_u32..2_u32, |k| {
        Marker,
        Transform { translation: vec3(k as f32, 1.0, 0.0) },
        UnitData {},
    });
}

on add<Marker>(ent: Entity, clock: &mut WorldClock) {
    clock.last_target = Some(ent);
    query(lead: Entity).named("leader").for_each(|c| {
        add_relation<Follow>(ent, c.lead);
    });
}

on remove<Shield>(target: Entity) {
    info!("shield removed from {}", target);
}

on GlobalBell(ev) {
    info!("bell intensity={}", ev.intensity);
}

on HitEvent(ev, target: Entity) {
    query(ud: &mut UnitData, sh: ?&mut Shield)
        .entity(target)
        .named("leader")
        .filter(|c| c.ud.stats.hp > 0.0)
        .update(|c| {
            c.ud.stats.hp -= ev.amount;
            if let Some(s) = c.sh {
                s.points -= 1.0;
                if s.points <= 0.0 {
                    remove<Shield>(target);
                }
            }
        });

    let _ecnt = query(ud: &UnitData).entity(target).count();
    let _eany = query(ud: &UnitData).entity(target).any(|c| c.ud.stats.active);
    let _ered = query(ud: &UnitData).entity(target).reduce(0.0, |acc, c| acc + c.ud.stats.hp);
    query(ud: &UnitData).entity(target).for_each(|c| {
        if !c.ud.stats.active {
            send(ScoreMsg { delta: 1 });
        }
    });
    if ev.crit {
        query(e: Entity).entity(target).with<Dead>().despawn();
    }
}

sys query_matrix(clock: &mut WorldClock, input: &InputSnapshot) {
    clock.ticks += 1_u64;
    if input.just_pressed(Key::Space) {
        set_state(Phase::Play);
    }
    if input.is_pressed(Key::Enter) && input.mouse_pressed(MouseButton::Left) {
        set_state(CombatRound::Boss);
    }

    let c_cnt = query(tf: &Transform)
        .with<Marker>()
        .without<Ignored>()
        .changed<Transform>()
        .added<UnitData>()
        .count();

    let total_hp = query(ud: &UnitData)
        .with<Marker>()
        .without<Dead>()
        .reduce(0.0, |acc, c| acc + c.ud.stats.hp);
    clock.sum_hp = total_hp + (c_cnt as f32);

    let has_zero = query(ud: &UnitData)
        .with<Marker>()
        .any(|c| c.ud.stats.hp <= 0.0);
    if has_zero {
        trigger(GlobalBell { intensity: 1.0 });
    }

    query(e: Entity, gt: &GlobalTransform, rel: ?&Follow)
        .with<Marker>()
        .for_each(|c| {
            let _r = c.gt.right();
            let _u = c.gt.up();
            let _f = c.gt.forward();
            let _t = c.gt.translation();
            if let Some(rel) = c.rel {
                remove_relation<Follow>(c.e, rel.target);
            }
            insert(c.e, { Dead });
        });

    query(e: Entity).with<Dead>().trigger(|_c| GlobalBell { intensity: 1.0 });
    query(ud: &UnitData).with<Dead>().send(|c| ScoreMsg { delta: c.ud.stats.tag_id as i32 });
    query(ud: &UnitData).with<Dead>().spawn(|c| {
        Transform { translation: vec3(c.ud.stats.hp, 0.0, 0.0) },
    });
    query(e: Entity).with<Dead>().despawn();

    debug::gizmo_line(vec3::ZERO, vec3::UP, vec4::ONE);
    debug::gizmo_sphere(vec3::ZERO, 1.0, vec4::ONE);
    debug::gizmo_aabb(vec3(-1.0, -1.0, -1.0), vec3(1.0, 1.0, 1.0), vec4::ONE);
}

sys read_messages {
    let msg_count = messages<ScoreMsg>().count();
    let msg_sum = messages<ScoreMsg>().reduce(0, |acc, m| acc + m.delta);
    if msg_count > 0 && msg_sum < 0 {
        send(AppExit { code: 0_u8 });
    }
}

schedule Startup { spawn_world }
schedule Update when in_state(Phase::Boot) { chain Turn { query_matrix, read_messages } }
schedule FixedUpdate when in_state(CombatRound::Wave1) { PatrolAi }
"#;

    let info = compile_src_to_wasm("wasm_ecs", src, &standard_host_schema());
    assert!(info.func_count >= 6);
}

#[test]
fn wasm_types_math_intrinsics_strings_options_and_control_flow() {
    let mut schema = standard_host_schema();
    schema.extern_fns.push(kratu::HostFnSig {
        path: "custom::ext_leaf".into(),
        symbol: "custom_ext_leaf".into(),
        params: vec![MirType::F32],
        ret: MirType::F32,
        ..kratu::HostFnSig::default()
    });

    let src = r#"
module test::wasm_exprs;

extern fn math::quat_from_euler(v: vec3) -> quat;
extern fn custom::ext_leaf(x: f32) -> f32;

struct Pair {
    a: f32 = 1.0,
    b: f32 = 2.0,
}

enum Color {
    Red = 0,
    Green = 1,
    Blue = 2,
}

fn void_helper(x: i32) {
    if x < 0 {
        return;
    }
    let _y = x + 1;
}

fn agg_helper(v: vec3, early: bool) -> Pair {
    if early {
        return Pair { a: v.x, b: v.y };
    }
    Pair { a: v.y, b: v.z }
}

fn str_helper(s: InlineStr<16>) -> InlineStr<16> {
    if s.is_empty() {
        return "empty";
    }
    s
}

sys test_all_exprs {
    // Scalars & casts across i8/u8/i16/u16/i32/u32/i64/u64/f32/f64/bool
    let a_i8: i8 = -3_i8;
    let b_u8: u8 = 4_u8;
    let c_i16: i16 = -5_i16;
    let d_u16: u16 = 6_u16;
    let mut e_i32: i32 = (a_i8 as i32) + (c_i16 as i32);
    let mut f_u32: u32 = (b_u8 as u32) + (d_u16 as u32);
    let mut g_i64: i64 = e_i32 as i64;
    let mut h_u64: u64 = f_u32 as u64;
    let mut fl32: f32 = (e_i32 as f32) + (f_u32 as f32) + (g_i64 as f32) + (h_u64 as f32);
    let mut fl64: f64 = (fl32 as f64) + (e_i32 as f64) + (f_u32 as f64) + (g_i64 as f64) + (h_u64 as f64);

    // Int ops & guarded div/rem + compound assigns
    e_i32 += 2;
    e_i32 -= 1;
    e_i32 *= 3;
    e_i32 /= 2;
    e_i32 %= 5;
    e_i32 &= 7;
    e_i32 |= 1;
    e_i32 ^= 2;
    e_i32 <<= 1;
    e_i32 >>= 1;
    e_i32 = -e_i32;
    e_i32 = ~e_i32;

    f_u32 /= 2_u32;
    f_u32 %= 3_u32;
    f_u32 >>= 1_u32;

    g_i64 = (g_i64 + 10_i64 - 2_i64) * 3_i64 / 2_i64 % 7_i64;
    g_i64 = (g_i64 & 15_i64) | (1_i64 ^ 2_i64) << 1_i64 >> 1_i64;
    g_i64 = -g_i64;
    g_i64 = ~g_i64;
    h_u64 = h_u64 / 2_u64 % 3_u64 >> 1_u64;

    // Float ops & float remainder
    fl32 = (fl32 + 1.5 - 0.5) * 2.0 / 3.0 % 1.7;
    fl32 = -fl32;
    fl64 = (fl64 + 1.5_f64 - 0.5_f64) * 2.0_f64 / 3.0_f64 % 1.7_f64;
    fl64 = -fl64;

    // Casts back from floats
    let _c1: i32 = fl32 as i32;
    let _c2: u32 = fl32 as u32;
    let _c3: i32 = fl64 as i32;
    let _c4: u32 = fl64 as u32;
    let _c5: i64 = fl32 as i64;
    let _c6: u64 = fl32 as u64;
    let _c7: i64 = fl64 as i64;
    let _c8: u64 = fl64 as u64;
    let _c9: f32 = fl64 as f32;
    let _c10: i32 = g_i64 as i32;

    // Vector, Quat, Mat4, Swizzles, Math intrinsics
    let v2 = vec2(1.0, 2.0);
    let mut v3 = vec3(1.0, 2.0, 3.0);
    v3.x = 4.0;
    v3 += vec3::UP;
    let v3_neg = -v3;
    let v2_swiz = v3.zy;
    let _veq = v2 == v2_swiz && v3 != v3_neg;
    let q1 = math::quat_from_euler(v3);
    let q2 = quat::IDENTITY;
    let q3 = q1 * q2;
    let rot_v = q3 * v3;
    let m4: mat4 = mat4::IDENTITY;
    let v4 = m4 * vec4(rot_v, 1.0);

    let _m1 = abs(fl32) + abs(fl64) as f32 + (abs(e_i32) as f32) + (abs(g_i64) as f32);
    let _m2 = abs(v3) + min(v3, v3_neg) + max(v3, v3_neg) + clamp(v3, vec3::ZERO, vec3::ONE);
    let _m3 = min(1.0, 2.0) + max(1.0_f64, 2.0_f64) as f32 + clamp(0.5, 0.0, 1.0) + clamp(0.5_f64, 0.0_f64, 1.0_f64) as f32;
    let _m4 = min(e_i32, 10) + max(f_u32 as i32, 0) + clamp(e_i32, -10, 10) + clamp(f_u32, 0_u32, 10_u32) as i32;
    let _m5 = min(g_i64, 10_i64) + max(h_u64 as i64, 0_i64) + clamp(g_i64, -5_i64, 5_i64) + clamp(h_u64, 0_u64, 5_u64) as i64;
    let _m6 = mix(0.0, 10.0, 0.5) + mix(0.0_f64, 10.0_f64, 0.5_f64) as f32;
    let _m7 = mix(v3, v3_neg, 0.5) + mix(v3, v3_neg, vec3(0.2, 0.4, 0.6));
    let _m8 = sqrt(4.0) + sqrt(9.0_f64) as f32 + sin(0.5) + cos(0.5) + dot(v4, vec4::ONE) + length(v3);
    let _m9 = normalize(v3) + cross(v3, vec3::UP);
    let _ext = custom::ext_leaf(1.0);

    // InlineStr, UTF-8, Arrays, OOB guard
    let s1: InlineStr<16> = "hello🦀";
    let s2 = str_helper(s1);
    let _seq = s1 == s2 && s1.len() > 0_u32 && !s2.is_empty();

    let mut arr: [f32; 4] = [1.5; 4];
    arr[1] = 2.5;
    arr[2] += 1.0;
    let _oob = arr[99];

    // Options: Entity, bool, Enum, PodTag
    let oe: Option<Entity> = None;
    let ob: Option<bool> = Some(true);
    let oc: Option<Color> = Some(Color::Green);
    let op: Option<Pair> = Some(agg_helper(v3, false));
    let _b1 = oe.is_none() && ob.is_some() && oc.is_some() && op.is_some();
    let _b2 = ob.unwrap_or(false);
    if let Some(c) = oc {
        match c {
            Color::Red => { void_helper(-1); }
            Color::Green => { void_helper(1); }
            Color::Blue => {}
        }
    }
    let mval: i32 = match ob {
        Some(true) => 1,
        Some(false) => 2,
        None => 0,
    };
    let m64: i32 = match g_i64 {
        0_i64 => 10,
        _ => 20,
    };

    // Loops with inclusive, i64, break, continue
    for i in 0..=5 {
        if i == 1 { continue; }
        if i == 4 { break; }
    }
    for j in 0..3 {
        let _k = (j as i64) + 1_i64;
    }

    let if_expr: i32 = if mval == 1 || m64 == 20 { 1 } else { 2 };
    assert!(if_expr == 1, "if_expr should be 1");
    info!(
        "bool={} str={} f32={} f64={} i32={} u32={} i64={} u64={} vec={}",
        true, s1, fl32, fl64, e_i32, f_u32, g_i64, h_u64, v3
    );
    warn!("static warn without args");
}

schedule Startup { test_all_exprs }
"#;

    let info = compile_src_to_wasm("wasm_exprs", src, &schema);
    assert!(info.func_count >= 5);
}

#[test]
fn wasm_error_diagnostics_and_malformed_mir_return_errors_without_panics() {
    // 1. Frontend parse & sema errors never panic and return structured diagnostics.
    for bad in [
        "module bad;\nsys f() { while true {} }\n",
        "module bad;\ncomponent C { x: String }\n",
        "module bad;\nconst N: i32 = 1 / 0;\n",
        "module bad;\nsys s { let x: i32 = true; }\nschedule Update { s }\n",
    ] {
        let parsed = parse(bad);
        let res = analyze(&parsed, &standard_host_schema());
        assert!(res.is_err(), "expected error for: {bad}");
    }

    // 2. Hand-constructed invalid MirModule inputs trigger KratuError::Codegen cleanly.
    let cases: Vec<(&str, MirModule)> = vec![
        (
            "unbound_local",
            MirModuleBuilder::new("err::unbound")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "x".into(),
                    ty: MirType::I32,
                    mutable: false,
                    expr: MirExpr::Local {
                        name: "missing".into(),
                        ty: MirType::I32,
                    },
                }))
                .build(),
        ),
        (
            "res_read_in_helper",
            MirModuleBuilder::new("err::helper_res")
                .helper_fn(
                    "h",
                    vec![],
                    MirType::I32,
                    vec![MirStmt::Return(Some(MirExpr::ResRead {
                        res_idx: 0,
                        ty: MirType::I32,
                    }))],
                )
                .build(),
        ),
        (
            "inactive_query",
            MirModuleBuilder::new("err::inactive_q")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "e".into(),
                    ty: MirType::Entity,
                    mutable: false,
                    expr: MirExpr::QueryEntity(99),
                }))
                .build(),
        ),
        (
            "invalid_float_binop",
            MirModuleBuilder::new("err::float_bitand")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "v".into(),
                    ty: MirType::F32,
                    mutable: false,
                    expr: MirExpr::Binary {
                        op: BinOp::BitAnd,
                        lhs: Box::new(lit(kratu::mir::MirConst::F32(1.0))),
                        rhs: Box::new(lit(kratu::mir::MirConst::F32(2.0))),
                        ty: MirType::F32,
                    },
                }))
                .build(),
        ),
        (
            "invalid_vec_binop",
            MirModuleBuilder::new("err::vec_mod")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "v".into(),
                    ty: MirType::Vec3,
                    mutable: false,
                    expr: MirExpr::Binary {
                        op: BinOp::Rem,
                        lhs: Box::new(lit(kratu::mir::MirConst::Vec3([1.0; 3]))),
                        rhs: Box::new(lit(kratu::mir::MirConst::Vec3([2.0; 3]))),
                        ty: MirType::Vec3,
                    },
                }))
                .build(),
        ),
        (
            "unsupported_neg_unit",
            MirModuleBuilder::new("err::neg_unit")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "v".into(),
                    ty: MirType::Unit,
                    mutable: false,
                    expr: MirExpr::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(lit(kratu::mir::MirConst::Unit)),
                        ty: MirType::Unit,
                    },
                }))
                .build(),
        ),
        (
            "unwrap_or_missing_default",
            MirModuleBuilder::new("err::unwrap_or")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "v".into(),
                    ty: MirType::I32,
                    mutable: false,
                    expr: MirExpr::OptionMethod {
                        kind: OptionMethodKind::UnwrapOr,
                        expr: Box::new(MirExpr::OptionNone {
                            inner_ty: MirType::I32,
                        }),
                        default: None,
                        inner_ty: MirType::I32,
                    },
                }))
                .build(),
        ),
        (
            "unbound_assign_local",
            MirModuleBuilder::new("err::assign_unbound")
                .system(SystemBuilder::new("s").stmt(MirStmt::Assign {
                    target: kratu::mir::MirLValue::Local {
                        name: "ghost_var".into(),
                        ty: MirType::I32,
                    },
                    op: kratu::mir::AssignOp::Assign,
                    expr: lit(kratu::mir::MirConst::I32(1)),
                }))
                .build(),
        ),
        (
            "schedule_unknown_sys",
            MirModuleBuilder::new("err::sched")
                .schedule(common::ScheduleBuilder::new("ghost", "Update"))
                .build(),
        ),
        (
            "missing_in_state_in_helper",
            MirModuleBuilder::new("err::in_state")
                .helper_fn(
                    "h_state",
                    vec![],
                    MirType::Bool,
                    vec![MirStmt::Return(Some(MirExpr::InState {
                        state: "GhostState".into(),
                        variant: 0,
                    }))],
                )
                .build(),
        ),
        (
            "direct_res_lvalue",
            MirModuleBuilder::new("err::res_lv")
                .system(SystemBuilder::new("s").stmt(MirStmt::Assign {
                    target: kratu::mir::MirLValue::Res {
                        res_idx: 0,
                        ty: MirType::I32,
                    },
                    op: kratu::mir::AssignOp::Assign,
                    expr: lit(kratu::mir::MirConst::I32(1)),
                }))
                .build(),
        ),
        (
            "unknown_helper",
            MirModuleBuilder::new("err::helper")
                .system(SystemBuilder::new("s").stmt(MirStmt::Let {
                    name: "v".into(),
                    ty: MirType::I32,
                    mutable: false,
                    expr: MirExpr::HelperFnCall {
                        name: "ghost_fn".into(),
                        args: vec![],
                        ret: MirType::I32,
                    },
                }))
                .build(),
        ),
    ];

    for (label, mir) in cases {
        let err = compile_wasm(&mir).expect_err(&format!("expected KratuError for `{label}`"));
        assert!(
            matches!(err, KratuError::Codegen(_)),
            "{label}: unexpected error variant {err:?}"
        );
    }

    // Sanity check QueryBuilder usage for MirQueryAccess::Read + MirSink::Count
    let q_mir = MirModuleBuilder::new("ok::query_sanity")
        .dense_comp("Pos", 4, 4, vec![], vec![0; 4], &[])
        .system(
            SystemBuilder::new("s").query_stmt(
                QueryBuilder::new()
                    .term(Some("p"), "Pos", MirQueryAccess::Read, MirType::F32)
                    .sink(MirSink::Count),
            ),
        )
        .build();
    let ok_wasm = compile_wasm(&q_mir).expect("valid query MIR compiles");
    let info = inspect_wasm(&ok_wasm.wasm_bytes);
    assert!(info.has_dylink_mem_info);
}
