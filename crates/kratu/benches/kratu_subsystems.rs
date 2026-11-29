#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Stage-by-stage Criterion benchmarks for every `kratu` compiler subsystem across
//! small (`cube`), medium (`arena`, `hologram`), and flagship large game scripts
//! (`coliseum`, `orbital_td`, `dungeon_tactics`).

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
    compile_jit, compile_wasm, format_kratu, lint_kratu, parse, standard_host_schema,
    transpile_rust,
};

const CUBE_SCRIPT: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const COLISEUM_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/coliseum.kratu");
const ORBITAL_TD_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/orbital_td.kratu");
const DUNGEON_TACTICS_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/dungeon_tactics.kratu");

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
        let mut schema = standard_host_schema();
        schema.extern_fns.push(HostFnSig {
            path: "noise::fbm3".into(),
            symbol: "noise_fbm3".into(),
            params: vec![MirType::Vec3, MirType::U32],
            ret: MirType::F32,
        });
        schema
    })
}

fn leaf_syms() -> [(&'static str, *const u8); 4] {
    [
        (HOST_SINF_SYM, bench_sinf as *const u8),
        (HOST_COSF_SYM, bench_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, bench_quat_from_euler as *const u8),
        ("noise_fbm3", bench_fbm3 as *const u8),
    ]
}

const FIXTURES: [(&str, &str); 6] = [
    ("cube", CUBE_SCRIPT),
    ("arena", ARENA_SCRIPT),
    ("hologram", HOLOGRAM_SCRIPT),
    ("coliseum", COLISEUM_SCRIPT),
    ("orbital_td", ORBITAL_TD_SCRIPT),
    ("dungeon_tactics", DUNGEON_TACTICS_SCRIPT),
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
    let syms = leaf_syms();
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
}

criterion_group!(benches, bench_kratu_subsystems);
criterion_main!(benches);
