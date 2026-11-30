#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for the `kratu` compiler pipeline:
//! parse + analyze + `cranelift-jit` (`< 15 ms` live-reload target) and `transpile_rust`.

use std::hint::black_box;
use std::sync::OnceLock;

use criterion::{Criterion, criterion_group, criterion_main};
use kratu::jit::{HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM};
use kratu::mir::{HostFnSig, HostSchema, MirType};
use kratu::sema::analyze_with_warnings;
use kratu::{compile_jit, parse, standard_host_schema, transpile_rust};

const ECS_QUERIES_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");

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
            ..HostFnSig::default()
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

fn bench_kratu_pipeline(c: &mut Criterion) {
    let schema = bench_schema();
    let syms = leaf_syms();
    let scripts = [
        ("ecs_queries", ECS_QUERIES_SCRIPT),
        ("arena", ARENA_SCRIPT),
        ("hologram", HOLOGRAM_SCRIPT),
    ];

    let mut group = c.benchmark_group("kratu_compile_pipeline");
    for &(name, src) in &scripts {
        group.bench_function(format!("{name}_e2e_parse_analyze_jit"), |b| {
            b.iter(|| {
                let parsed = parse(black_box(src));
                let (mir, _) = analyze_with_warnings(&parsed, schema).expect("analyze");
                let compiled = compile_jit(&mir, &syms).expect("compile_jit");
                black_box(compiled);
            });
        });

        let parsed = parse(src);
        let (mir, _) = analyze_with_warnings(&parsed, schema).expect("analyze");
        group.bench_function(format!("{name}_jit_only"), |b| {
            b.iter(|| {
                let compiled = compile_jit(black_box(&mir), &syms).expect("compile_jit");
                black_box(compiled);
            });
        });

        group.bench_function(format!("{name}_transpile_rust"), |b| {
            b.iter(|| {
                let rust_src = transpile_rust(black_box(&mir)).expect("transpile_rust");
                black_box(rust_src);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_kratu_pipeline);
criterion_main!(benches);
