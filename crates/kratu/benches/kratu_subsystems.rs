#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Stage-by-stage Criterion benchmarks for every `kratu` compiler subsystem across
//! small (`ecs_queries`), medium (`arena`, `hologram`), and flagship large example scripts
//! (`physics_ui_sandbox`, `tactical_fsm_hud`, `stress_compiler_mega`).

use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use kratu::jit::{HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM};
use kratu::lint::LintConfig;
use kratu::mir::{HostFnSig, HostSchema, MirType};
use kratu::sema::analyze_with_warnings;
use kratu::transpile::transpile_rust_unformatted;
use kratu::{
    compile_jit, compile_wasm, format_kratu, lint_kratu, parse, transpile_rust,
};

const ECS_QUERIES_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const PHYSICS_UI_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/combined/physics_ui_sandbox.kratu");
const TACTICAL_HUD_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/combined/tactical_fsm_hud.kratu");
const COMPILER_MEGA_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/stress/stress_compiler_mega.kratu");

const HOLOGRAM_SCRIPT: &str = r##"
module bench::hologram_field;

extern resource FrameTime, InputSnapshot;
extern component Transform, SurfaceParams, ShaderUniforms, SurfaceAssets, MeshSource;
extern fn noise::fbm3(p: vec3, octaves: u32) -> f32;

tag HoloTile;

component TileSeed require(Transform, SurfaceParams, ShaderUniforms) {
    phase: f32 = 0.0,
}

resource FieldTuning {
    frequency: f32 = 0.35,
    height_scale: f32 = 1.25,
    frozen: bool = false,
}

sys spawn_grid {
    spawn_batch(0..64, |i| {
        HoloTile,
        TileSeed { phase: (i as f32) * 0.17 },
        Transform { translation: vec3((i % 8) as f32 * 1.1 - 3.85, 0.0, (i / 8) as f32 * 1.1 - 3.85) },
        MeshSource { kind: 1, dims: vec4(0.45, 0.15, 0.45, 0.0) },
        SurfaceParams { base_color: vec4(0.2, 0.85, 1.0, 1.0), metallic: 0.2, roughness: 0.2 },
        ShaderUniforms {},
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    });
}

@par
sys animate_field(time: &FrameTime, tuning: &FieldTuning) {
    if tuning.frozen {
        return;
    }
    let t = time.elapsed as f32;
    let freq = tuning.frequency;
    let amp = tuning.height_scale;
    query(seed: &TileSeed, tf: &mut Transform, uni: &mut ShaderUniforms)
        .with<HoloTile>()
        .update(|c| {
            let sample_p = vec3(c.tf.translation.x * freq, t * 0.45 + c.seed.phase, c.tf.translation.z * freq);
            let h = noise::fbm3(sample_p, 4_u32);
            c.tf.translation.y = h * amp;
            c.uni.params[0] = vec4(t, h, c.seed.phase, amp);
        });
}

schedule Startup { spawn_grid }
schedule FixedUpdate { animate_field }
"##;

extern "C" fn bench_sinf(x: f32) -> f32 {
    x.sin()
}

extern "C" fn bench_cosf(x: f32) -> f32 {
    x.cos()
}

extern "C" fn bench_quat_from_euler(x: f32, y: f32, z: f32, out: *mut [f32; 4]) {
    let (sx, cx) = (x * 0.5).sin_cos();
    let (sy, cy) = (y * 0.5).sin_cos();
    let (sz, cz) = (z * 0.5).sin_cos();
    let q = [
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    ];
    black_box((q, out));
}

extern "C" fn bench_fbm3(px: f32, py: f32, pz: f32, _octaves: u32) -> f32 {
    (px + py + pz) * 0.1
}

fn bench_schema() -> &'static HostSchema {
    static SCHEMA: OnceLock<HostSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let json = include_str!("../../../.kalpa/schema_manifest.json");
        let mut schema =
            HostSchema::from_manifest_json(json).expect("parse .kalpa/schema_manifest.json");
        schema.extern_fns.push(HostFnSig {
            path: "noise::fbm3".into(),
            symbol: "noise_fbm3".into(),
            params: vec![MirType::Vec3, MirType::U32],
            ret: MirType::F32,
            ..HostFnSig::default()
        });
        schema
    })
}

extern "C" fn bench_stub_fn() {}

fn leaf_syms(schema: &'static HostSchema) -> Vec<(&'static str, *const u8)> {
    let mut syms: Vec<(&'static str, *const u8)> = vec![
        (HOST_SINF_SYM, bench_sinf as *const u8),
        (HOST_COSF_SYM, bench_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, bench_quat_from_euler as *const u8),
        ("noise_fbm3", bench_fbm3 as *const u8),
    ];
    for f in &schema.extern_fns {
        let sym = f.symbol.as_str();
        if !syms.iter().any(|&(k, _)| k == sym) {
            syms.push((sym, bench_stub_fn as *const u8));
        }
    }
    syms
}

const FIXTURES: [(&str, &str); 6] = [
    ("ecs_queries", ECS_QUERIES_SCRIPT),
    ("arena", ARENA_SCRIPT),
    ("hologram", HOLOGRAM_SCRIPT),
    ("physics_ui_sandbox", PHYSICS_UI_SCRIPT),
    ("tactical_fsm_hud", TACTICAL_HUD_SCRIPT),
    ("stress_compiler_mega", COMPILER_MEGA_SCRIPT),
];

fn stress_50_sys_script() -> String {
    use std::fmt::Write as _;
    let mut s = String::from(
        "module bench::stress_50_sys;\n\
         extern resource FrameTime;\n\
         extern component Transform;\n\
         resource StressCfg { scale: f32 = 1.0 }\n\
         fn step_helper(v: f32, dt: f32) -> f32 {\n\
             let k = sin(v) * 0.25 + cos(v) * 0.25;\n\
             clamp(v + k * dt, -100.0, 100.0)\n\
         }\n",
    );
    for i in 0..50usize {
        let _ = writeln!(
            s,
            "component StressC{i} {{ a: f32 = {i}.0, b: f32 = 1.0, flag: bool = true }}\n\
             sys stress_sys_{i}(time: &FrameTime, cfg: &StressCfg) {{\n\
                 let dt = time.fixed_dt * cfg.scale;\n\
                 let mut acc = 0.0;\n\
                 for k in 0..4 {{\n\
                     acc += (k as f32) * 0.1;\n\
                 }}\n\
                 query(c: &mut StressC{i}, tf: &mut Transform)\n\
                     .filter(|r| r.c.flag)\n\
                     .update(|r| {{\n\
                         let nxt = step_helper(r.c.a + acc, dt);\n\
                         r.c.a = nxt;\n\
                         r.c.b = max(0.0, r.c.b + dt);\n\
                         r.tf.translation.x += r.c.a * 0.01;\n\
                         r.tf.translation.y += r.c.b * 0.01;\n\
                     }});\n\
             }}",
        );
    }
    s.push_str("schedule FixedUpdate {\n");
    for i in 0..50usize {
        let _ = writeln!(s, "    stress_sys_{i},");
    }
    s.push_str("}\n");
    s
}

fn bench_kratu_subsystems(c: &mut Criterion) {
    let schema = bench_schema();
    let syms = leaf_syms(schema);
    let lint_cfg = LintConfig::default();
    let stress_src = stress_50_sys_script();

    let mut fixtures: Vec<(&str, &str)> = FIXTURES.to_vec();
    fixtures.push(("stress_50_sys", stress_src.as_str()));

    let analyzed: Vec<(&str, &str, kratu::ParseOutput, kratu::MirModule)> = fixtures
        .iter()
        .map(|&(name, src)| {
            let parsed = parse(src);
            let (mir, _) = analyze_with_warnings(&parsed, schema).expect("analyze fixture");
            (name, src, parsed, mir)
        })
        .collect();

    {
        let mut grp = c.benchmark_group("kratu_subsystems_parse");
        for &(name, src, _, _) in &analyzed {
            grp.bench_function(name, |b| b.iter(|| black_box(parse(black_box(src)))));
        }
        grp.finish();
    }
    {
        let mut grp = c.benchmark_group("kratu_subsystems_sema_and_mir");
        for (name, _, parsed, _) in &analyzed {
            grp.bench_function(*name, |b| {
                b.iter(|| {
                    let res = analyze_with_warnings(black_box(parsed), schema).expect("analyze");
                    black_box(res);
                });
            });
        }
        grp.finish();
    }
    {
        let mut grp = c.benchmark_group("kratu_subsystems_compile_jit");
        for (name, _, _, mir) in &analyzed {
            grp.bench_function(*name, |b| {
                b.iter(|| {
                    let compiled = compile_jit(black_box(mir), &syms).expect("compile_jit");
                    black_box(compiled);
                });
            });
        }
        grp.finish();
    }
    {
        // Incremental 1-fn edit JIT recompile benchmark (tracks per-fn MIR-hash cache wins)
        let mut grp = c.benchmark_group("kratu_subsystems_incremental_1fn_edit_jit");
        let edited_stress = stress_src.replacen("0.25 + cos(v) * 0.25", "0.35 + cos(v) * 0.15", 1);
        let parsed_a = parse(&stress_src);
        let (mir_a, _) = analyze_with_warnings(&parsed_a, schema).expect("analyze stress a");
        let parsed_b = parse(&edited_stress);
        let (mir_b, _) = analyze_with_warnings(&parsed_b, schema).expect("analyze stress b");
        let mut flip = false;
        grp.bench_function("stress_50_sys_1fn_edit", |b| {
            b.iter(|| {
                flip = !flip;
                let m = if flip { &mir_b } else { &mir_a };
                let compiled = compile_jit(black_box(m), &syms).expect("compile_jit");
                black_box(compiled);
            });
        });
        grp.finish();
    }
    {
        let mut grp = c.benchmark_group("kratu_subsystems_compile_wasm");
        for (name, _, _, mir) in &analyzed {
            grp.bench_function(*name, |b| {
                b.iter(|| {
                    let wasm = compile_wasm(black_box(mir)).expect("compile_wasm");
                    black_box(wasm);
                });
            });
        }
        grp.finish();
    }
    {
        let mut grp = c.benchmark_group("kratu_subsystems_transpile_rust_raw");
        for (name, _, _, mir) in &analyzed {
            grp.bench_function(*name, |b| {
                b.iter(|| {
                    let rust_src =
                        transpile_rust_unformatted(black_box(mir)).expect("raw transpile");
                    black_box(rust_src);
                });
            });
        }
        grp.finish();
    }
    {
        let mut grp = c.benchmark_group("kratu_subsystems_format_kratu");
        for &(name, src, _, _) in &analyzed {
            grp.bench_function(name, |b| {
                b.iter(|| {
                    let formatted = format_kratu(black_box(src)).expect("format_kratu");
                    black_box(formatted);
                });
            });
        }
        grp.finish();
    }
    {
        let mut grp = c.benchmark_group("kratu_subsystems_lint_kratu");
        for &(name, src, _, _) in &analyzed {
            grp.bench_function(name, |b| {
                b.iter(|| {
                    let report = lint_kratu(black_box(src), schema, &lint_cfg);
                    black_box(report);
                });
            });
        }
        grp.finish();
    }

    // Formatted `transpile_rust` invokes `rustfmt` subprocess per call; use smaller sample size.
    let mut fmt_tr_grp = c.benchmark_group("kratu_subsystems_transpile_rust_formatted");
    fmt_tr_grp.sample_size(10);
    fmt_tr_grp.measurement_time(Duration::from_secs(2));
    for (name, _, _, mir) in &analyzed {
        fmt_tr_grp.bench_function(*name, |b| {
            b.iter(|| {
                let rust_src = transpile_rust(black_box(mir)).expect("transpile_rust");
                black_box(rust_src);
            });
        });
    }
    fmt_tr_grp.finish();

    // Dedicated Milestone M1 (Google Doc Remedy 6) compile-time benchmark group:
    // covers `use kalpa::prelude;`, `Option<&T>`/`.is_some()`/`.is_none()`,
    // sparse `[0: ..., ..]` + 64K sparse array, and bidirectional integer literal inference.
    let m1_src = r#"
module bench::m1_remedy6;
use kalpa::prelude;

component Health { hp: f32 = 100.0 }
component Shield { power: f32 = 5.0 }
@sparse component Sparse64k { buf: [u8; 65536] = [0: 1_u8, 65000: 2_u8, ..], quats: [quat; 3] = [..] }
component Score { pts: u32 = 10 }

sys setup {
    spawn {
        EntityName("m1_actor"),
        Transform { translation: vec3(0.0, 1.0, 0.0) },
        ShaderUniforms { params: [0: vec4(1.0, 0.5, 0.25, 1.0), ..] },
        Health {},
        Shield {},
        Sparse64k {},
        Score {},
    };
}

sys step(time: &FrameTime) {
    let count: u32 = 8;
    let mut sum = 0;
    for i in 0..count {
        sum += i;
    }
    let total = query(s: &Score).reduce(0, |acc, s| acc + s.s.pts);
    let _ = sum + total;
    query(tf: &mut Transform, sh: Option<&mut Shield>, sb: Option<&Sparse64k>).update(|c| {
        if c.sh.is_some() {
            c.sh.power += time.dt;
        }
        if c.sb.is_none() {
            c.tf.translation.y += 0.1;
        }
        c.tf.rotation = math::quat_from_euler(vec3(0.0, time.dt, 0.0));
    });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    let m1_parsed = parse(m1_src);
    let (m1_mir, _) = analyze_with_warnings(&m1_parsed, schema).expect("analyze m1_remedy6");
    let mut m1_grp = c.benchmark_group("kratu_m1_remedy6");
    // Bound JIT module `mmap` accumulation (`crates/kratu` is `#![forbid(unsafe_code)]` and
    // therefore leaves `JITModule::free_memory()` to `kalpa_runtime`), keeping AArch64 `adrp`
    // relocations well within 2 GB across repeated Criterion iterations.
    m1_grp.warm_up_time(Duration::from_millis(500));
    m1_grp.measurement_time(Duration::from_secs(1));
    m1_grp.sample_size(25);
    m1_grp.bench_function("parse", |b| b.iter(|| black_box(parse(black_box(m1_src)))));
    m1_grp.bench_function("sema_and_mir", |b| {
        b.iter(|| black_box(analyze_with_warnings(black_box(&m1_parsed), schema).expect("analyze")))
    });
    m1_grp.bench_function("compile_jit", |b| {
        b.iter(|| black_box(compile_jit(black_box(&m1_mir), &syms).expect("compile_jit")))
    });
    m1_grp.bench_function("compile_wasm", |b| {
        b.iter(|| black_box(compile_wasm(black_box(&m1_mir)).expect("compile_wasm")))
    });
    m1_grp.bench_function("transpile_rust_raw", |b| {
        b.iter(|| black_box(transpile_rust_unformatted(black_box(&m1_mir)).expect("raw transpile")))
    });
    m1_grp.bench_function("format_kratu", |b| {
        b.iter(|| black_box(format_kratu(black_box(m1_src)).expect("format_kratu")))
    });
    m1_grp.bench_function("lint_kratu", |b| {
        b.iter(|| black_box(lint_kratu(black_box(m1_src), schema, &lint_cfg)))
    });
    m1_grp.finish();

    // Dedicated Milestone M2 (Google Doc Remedy 2) compile-time benchmark group:
    // covers destructured closures `|(a, b)|` / `|(tf)|`, `single(...)` native & fallback,
    // `let ... else`, and tuple destructuring/matching.
    let m2_src = r#"
module bench::m2_remedy2;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { dx: f32 = 1.0, dy: f32 = 0.0 }
component Shield { hp: f32 = 10.0 }
tag Hero;
resource Out { score: f32 = 0.0 }

fsm PatrolAi for entity query(p: &Pos, s: ?&Shield) {
    @default Calm,
    Alert,
    transition Calm -> Alert when |(p, _)| p.x > 5.0 do |(_, sh)| {
        if sh.is_some() {
            info!("alert");
        }
    };
}

sys setup {
    spawn {
        EntityName("hero"),
        Hero,
        PatrolAi::Calm,
        Pos { x: 1.0, y: 2.0 },
        Vel { dx: 0.5, dy: 0.0 },
        Shield { hp: 25.0 },
    };
}

sys step(out: &mut Out, time: &FrameTime) {
    let dt = time.dt;
    let Some((hero_p, hero_sh)) = single(p: &Pos, sh: ?&Shield).with<Hero>() else {
        return;
    };
    let Some(named_p) = single(p: &Pos).named("hero").filter(|(p,)| p.y > 0.0) else {
        return;
    };
    query(p: &mut Pos, v: &Vel).update(|(p, v)| {
        p.x += v.dx * dt;
    });
    let bonus = match hero_sh {
        Some(s) => s.hp,
        None => 0.0,
    };
    out.score = hero_p.x + named_p.y + bonus;
}

schedule Startup { setup }
schedule FixedUpdate { PatrolAi, step }
"#;
    let m2_parsed = parse(m2_src);
    let (m2_mir, _) = analyze_with_warnings(&m2_parsed, schema).expect("analyze m2_remedy2");
    let mut m2_grp = c.benchmark_group("kratu_m2_remedy2");
    m2_grp.warm_up_time(Duration::from_millis(500));
    m2_grp.measurement_time(Duration::from_secs(1));
    m2_grp.sample_size(25);
    m2_grp.bench_function("parse", |b| b.iter(|| black_box(parse(black_box(m2_src)))));
    m2_grp.bench_function("sema_and_mir", |b| {
        b.iter(|| black_box(analyze_with_warnings(black_box(&m2_parsed), schema).expect("analyze")))
    });
    m2_grp.bench_function("compile_jit", |b| {
        b.iter(|| black_box(compile_jit(black_box(&m2_mir), &syms).expect("compile_jit")))
    });
    m2_grp.bench_function("compile_wasm", |b| {
        b.iter(|| black_box(compile_wasm(black_box(&m2_mir)).expect("compile_wasm")))
    });
    m2_grp.bench_function("transpile_rust_raw", |b| {
        b.iter(|| black_box(transpile_rust_unformatted(black_box(&m2_mir)).expect("raw transpile")))
    });
    m2_grp.bench_function("format_kratu", |b| {
        b.iter(|| black_box(format_kratu(black_box(m2_src)).expect("format_kratu")))
    });
    m2_grp.bench_function("lint_kratu", |b| {
        b.iter(|| black_box(lint_kratu(black_box(m2_src), schema, &lint_cfg)))
    });
    m2_grp.finish();

    // Dedicated Milestone M3 (Google Doc Remedy 1) compile-time benchmark group:
    // covers `prefab Name(params...) { ... }`, zero-param & field shorthand, nested `..Base(...)`,
    // sparse-array field override, `children [...]`, `DespawnOnExit` + `fsm::Var`, `spawn_batch`,
    // and `.spawn(|c| ...)`.
    let m3_src = r#"
module bench::m3_remedy1;
use kalpa::prelude;

tag Spawner;
tag BossTag;
tag Homing;

state Match { @default Active, End }

fsm Ai for entity {
    @default Idle,
    Alert,
    transition Idle -> Alert when false;
}

component Stats { hp: f32 = 10.0, max_hp: f32 = 10.0, dmg: f32 = 1.0 }

prefab Marker() {
    Homing,
}

prefab BaseActor(hp: f32) {
    Stats { hp: hp, max_hp: hp, dmg: 12.0 },
    Transform {},
    DespawnOnExit(Match::Active),
    Ai::Idle,
}

prefab BossActor(translation: vec3, dmg: f32, tint: vec4) {
    ..BaseActor(500.0),
    ..Marker(),
    Transform { translation },
    Stats { dmg: dmg },
    ShaderUniforms { params: [0: tint, 3: vec4::ONE, ..] },
    BossTag,
    children [
        spawn {
            EntityName("crown"),
            Transform { translation: vec3(0.0, 2.0, 0.0) },
        },
    ],
}

sys setup {
    spawn {
        EntityName("boss"),
        ..BossActor(vec3(5.0, 1.0, 0.0), 75.0, vec4(1.0, 0.0, 0.0, 1.0)),
        ShaderUniforms { params: [0: vec4(0.0, 1.0, 0.0, 1.0), ..] },
    };
    spawn { Spawner, Transform { translation: vec3(9.0, 0.0, 0.0) } };
    spawn_batch(0_u32..4_u32, |i| {
        ..BaseActor((i as f32) * 10.0 + 50.0),
        EntityName("minion"),
    });
}

sys emit_spawns {
    query(tf: &Transform).with<Spawner>().spawn(|c| {
        ..BaseActor(c.tf.translation.x),
        Transform { translation: c.tf.translation },
        EntityName("emitted"),
    });
}

schedule OnEnter(Match::Active) { setup }
schedule Update { emit_spawns }
schedule FixedUpdate { Ai }
"#;
    let m3_parsed = parse(m3_src);
    let (m3_mir, _) = analyze_with_warnings(&m3_parsed, schema).expect("analyze m3_remedy1");
    let mut m3_grp = c.benchmark_group("kratu_m3_remedy1");
    m3_grp.warm_up_time(Duration::from_millis(500));
    m3_grp.measurement_time(Duration::from_secs(1));
    m3_grp.sample_size(25);
    m3_grp.bench_function("parse", |b| b.iter(|| black_box(parse(black_box(m3_src)))));
    m3_grp.bench_function("sema_and_mir", |b| {
        b.iter(|| black_box(analyze_with_warnings(black_box(&m3_parsed), schema).expect("analyze")))
    });
    m3_grp.bench_function("compile_jit", |b| {
        b.iter(|| black_box(compile_jit(black_box(&m3_mir), &syms).expect("compile_jit")))
    });
    m3_grp.bench_function("compile_wasm", |b| {
        b.iter(|| black_box(compile_wasm(black_box(&m3_mir)).expect("compile_wasm")))
    });
    m3_grp.bench_function("transpile_rust_raw", |b| {
        b.iter(|| black_box(transpile_rust_unformatted(black_box(&m3_mir)).expect("raw transpile")))
    });
    m3_grp.bench_function("format_kratu", |b| {
        b.iter(|| black_box(format_kratu(black_box(m3_src)).expect("format_kratu")))
    });
    m3_grp.bench_function("lint_kratu", |b| {
        b.iter(|| black_box(lint_kratu(black_box(m3_src), schema, &lint_cfg)))
    });
    m3_grp.finish();

    // Dedicated Milestone M4 (Remedies 3a + 5a) compile-time benchmark group:
    // covers composable `when` conditions (`||`, `&&`, `!`, `()`, nested `set`/`chain`,
    // duplicate scheduling) and `@immutable` / `@immutable @sparse @no_pad` components.
    let m4_src = r#"
module bench::m4_when_immutable;
use kalpa::prelude;

state Match { @default Lobby, Playing, Victory, Defeat }
state Pause { @default Unpaused, Paused }
state Mode { @default Normal, Hard }

@immutable
component Stats { power: u32 = 10, crit: f32 = 0.25 }

@immutable
@sparse
@no_pad
component Card require(Transform) {
    id: u32 = 1,
    cost: u32 = 2,
}

resource Out { total: u32 = 0 }

sys setup {
    spawn { EntityName("hero"), Stats { power: 40_u32 }, Card { id: 7_u32, cost: 3_u32 } };
}

sys read_all(out: &mut Out) {
    query(s: &Stats, c: &Card).for_each(|r| {
        out.total += r.s.power + r.c.id;
    });
    if let Some(s) = single(s: &Stats) {
        out.total += s.power;
    }
}

sys end_tally(out: &mut Out) {
    out.total += 1_u32;
}

schedule OnEnter(Match::Playing) { setup }
schedule Update when (in_state(Match::Playing) || in_state(Mode::Hard)) && !in_state(Pause::Paused) {
    set logic when !in_state(Match::Lobby) {
        read_all when !(in_state(Match::Victory) && in_state(Match::Defeat)),
    }
}
schedule FixedUpdate when in_state(Match::Victory) || (!in_state(Pause::Paused) && in_state(Match::Defeat)) {
    end_tally,
}
"#;
    let m4_parsed = parse(m4_src);
    let (m4_mir, _) = analyze_with_warnings(&m4_parsed, schema).expect("analyze m4_when_immutable");
    let mut m4_grp = c.benchmark_group("kratu_m4_when_immutable");
    m4_grp.warm_up_time(Duration::from_millis(500));
    m4_grp.measurement_time(Duration::from_secs(1));
    m4_grp.sample_size(25);
    m4_grp.bench_function("parse", |b| b.iter(|| black_box(parse(black_box(m4_src)))));
    m4_grp.bench_function("sema_and_mir", |b| {
        b.iter(|| black_box(analyze_with_warnings(black_box(&m4_parsed), schema).expect("analyze")))
    });
    m4_grp.bench_function("compile_jit", |b| {
        b.iter(|| black_box(compile_jit(black_box(&m4_mir), &syms).expect("compile_jit")))
    });
    m4_grp.bench_function("compile_wasm", |b| {
        b.iter(|| black_box(compile_wasm(black_box(&m4_mir)).expect("compile_wasm")))
    });
    m4_grp.bench_function("transpile_rust_raw", |b| {
        b.iter(|| black_box(transpile_rust_unformatted(black_box(&m4_mir)).expect("raw transpile")))
    });
    m4_grp.bench_function("format_kratu", |b| {
        b.iter(|| black_box(format_kratu(black_box(m4_src)).expect("format_kratu")))
    });
    m4_grp.bench_function("lint_kratu", |b| {
        b.iter(|| black_box(lint_kratu(black_box(m4_src), schema, &lint_cfg)))
    });
    m4_grp.finish();

    // 14. Milestone M5 (Google Doc Remedy 4: self-contained fsm on_enter / tick / on_exit)
    let m5_src = r#"
module bench::m5_fsm_behavior;
use kalpa::prelude;

tag Marked;
@sparse component Shield { pts: f32 = 10.0 }
component AiState { timer: f32 = 1.0, ticks: u32 = 0, exit_count: u32 = 0 }
resource MatchStats { transitions: u32 = 0, pings: u32 = 0 }
entity event Ping { code: u32 }
message Notice { code: u32 }

fsm GuardAi(stats: &mut MatchStats) for entity require(Transform) query(tf: &mut Transform, sh: Option<&Shield>, ai: &mut AiState) {
    @default Patrol {
        on_enter || {
            stats.transitions += 1_u32;
        }
        tick |(tf, sh, ai)| {
            if sh.is_some() {
                tf.translation.x += 0.5;
            }
            if ai.ticks > 100_u32 {
                return;
            }
            ai.ticks += 1_u32;
        }
        on_exit |(_, _, ai)| {
            ai.exit_count += 1_u32;
            send(Notice { code: 2_u32 });
        }
    }
    Staggered {
        on_enter |c| {
            c.ai.timer = 1.0;
            insert(c.entity, { Marked });
            trigger(c.entity, Ping { code: 5_u32 });
        }
        tick |(tf, _, ai)| {
            tf.translation.y = 0.25;
            ai.timer -= 0.1;
        }
        on_exit |c| {
            remove<Marked>(c.entity);
        }
    },
    Idle,
    Terminal {
        tick {
            stats.transitions += 0_u32;
        }
    },
    transition Patrol -> Staggered
        when |(_, sh, _)| sh.is_none()
        do |(_, _, _)| {
            stats.transitions += 1_u32;
        };
    transition Staggered -> Staggered when |(_, _, ai)| ai.timer > 0.5;
    transition Staggered -> Patrol when |(_, _, ai)| ai.timer <= 0.0;
}

sys setup {
    spawn { GuardAi::Patrol, Transform {}, Shield {}, AiState {} };
}

sys tally_notices(stats: &mut MatchStats) {
    stats.pings += messages<Notice>().count() as u32;
}

on Ping(ev, _t: Entity, stats: &mut MatchStats) {
    stats.pings += ev.code;
}

schedule Startup { setup }
schedule FixedUpdate { chain Loop { GuardAi, tally_notices } }
"#;
    let m5_parsed = parse(m5_src);
    let (m5_mir, _) = analyze_with_warnings(&m5_parsed, schema).expect("analyze m5_fsm_behavior");
    let mut m5_grp = c.benchmark_group("kratu_m5_fsm_behavior");
    m5_grp.warm_up_time(Duration::from_millis(500));
    m5_grp.measurement_time(Duration::from_secs(1));
    m5_grp.sample_size(25);
    m5_grp.bench_function("parse", |b| b.iter(|| black_box(parse(black_box(m5_src)))));
    m5_grp.bench_function("sema_and_mir", |b| {
        b.iter(|| black_box(analyze_with_warnings(black_box(&m5_parsed), schema).expect("analyze")))
    });
    m5_grp.bench_function("compile_jit", |b| {
        b.iter(|| black_box(compile_jit(black_box(&m5_mir), &syms).expect("compile_jit")))
    });
    m5_grp.bench_function("compile_wasm", |b| {
        b.iter(|| black_box(compile_wasm(black_box(&m5_mir)).expect("compile_wasm")))
    });
    m5_grp.bench_function("transpile_rust_raw", |b| {
        b.iter(|| black_box(transpile_rust_unformatted(black_box(&m5_mir)).expect("raw transpile")))
    });
    m5_grp.bench_function("format_kratu", |b| {
        b.iter(|| black_box(format_kratu(black_box(m5_src)).expect("format_kratu")))
    });
    m5_grp.bench_function("lint_kratu", |b| {
        b.iter(|| black_box(lint_kratu(black_box(m5_src), schema, &lint_cfg)))
    });
    m5_grp.finish();
}

criterion_group!(benches, bench_kratu_subsystems);
criterion_main!(benches);
