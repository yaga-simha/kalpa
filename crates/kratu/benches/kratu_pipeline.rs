#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for the `kratu` compiler pipeline:
//! parse + analyze + `cranelift-jit` (`< 15 ms` live-reload target) and `transpile_rust`.

use std::hint::black_box;
use std::sync::OnceLock;

use criterion::{Criterion, criterion_group, criterion_main};
use kratu::jit::{HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM};
use kratu::mir::{HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirType};
use kratu::sema::analyze_with_warnings;
use kratu::{compile_jit, parse, transpile_rust};

const CUBE_SCRIPT: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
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
    if !out.is_null() {
        // Unreachable in `kratu` benchmarks since `#![forbid(unsafe_code)]`; stub suffices for compilation timing.
        let _ = q;
    }
}

extern "C" fn bench_fbm3(px: f32, py: f32, pz: f32, _octaves: u32) -> f32 {
    (px + py + pz) * 0.1
}

struct TypeSpec(&'static str, u64, u32, u32, bool);

fn make_type(
    spec: TypeSpec,
    fields: Vec<(&'static str, MirType, u32, u32)>,
    f32_defaults: &[(usize, &[f32])],
) -> HostTypeSchema {
    let TypeSpec(name, schema_hash, size, align, readonly) = spec;
    let mut default_bytes = vec![0u8; size as usize];
    for &(off, vals) in f32_defaults {
        for (i, &v) in vals.iter().enumerate() {
            default_bytes[off + i * 4..off + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    HostTypeSchema {
        name: name.into(),
        schema_hash,
        size,
        align,
        readonly,
        fields: fields
            .into_iter()
            .map(|(fname, ty, offset, falign)| {
                let (fsize, _) = ty.layout();
                HostFieldSchema {
                    name: fname.into(),
                    ty,
                    offset,
                    size: fsize,
                    align: falign,
                    readonly,
                }
            })
            .collect(),
        default_bytes,
    }
}

fn bench_schema() -> &'static HostSchema {
    static SCHEMA: OnceLock<HostSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let vec4_arr8 = MirType::Array(Box::new(MirType::Vec4), 8);
        let str128_arr4 = MirType::Array(Box::new(MirType::InlineStr(128)), 4);
        HostSchema {
            components: vec![
                make_type(
                    TypeSpec("Transform", 1, 48, 16, false),
                    vec![
                        ("translation", MirType::Vec3, 0, 4),
                        ("rotation", MirType::Quat, 16, 16),
                        ("scale", MirType::Vec3, 32, 4),
                    ],
                    &[(28, &[1.0, 1.0, 1.0, 1.0])],
                ),
                make_type(TypeSpec("GlobalTransform", 2, 64, 16, true), vec![], &[]),
                make_type(
                    TypeSpec("SurfaceParams", 3, 48, 4, false),
                    vec![
                        ("base_color", MirType::Vec4, 0, 4),
                        ("emissive", MirType::Vec4, 16, 4),
                        ("metallic", MirType::F32, 32, 4),
                        ("roughness", MirType::F32, 36, 4),
                        ("unlit", MirType::U8, 40, 1),
                        ("alpha_mode", MirType::U8, 41, 1),
                        ("cull_mode", MirType::U8, 42, 1),
                        ("shader_defs", MirType::U32, 44, 4),
                    ],
                    &[(0, &[1.0, 1.0, 1.0, 1.0]), (36, &[0.5])],
                ),
                make_type(
                    TypeSpec("ShaderUniforms", 4, 128, 4, false),
                    vec![("params", vec4_arr8, 0, 4)],
                    &[],
                ),
                make_type(
                    TypeSpec("SurfaceAssets", 5, 792, 4, false),
                    vec![
                        ("vert_shader", MirType::InlineStr(128), 0, 4),
                        ("frag_shader", MirType::InlineStr(128), 132, 4),
                        ("tex_paths", str128_arr4, 264, 4),
                    ],
                    &[],
                ),
                make_type(
                    TypeSpec("MeshSource", 6, 152, 4, false),
                    vec![
                        ("kind", MirType::U8, 0, 1),
                        ("dims", MirType::Vec4, 4, 4),
                        ("path", MirType::InlineStr(128), 20, 4),
                    ],
                    &[],
                ),
                make_type(
                    TypeSpec("LightParams", 7, 28, 4, false),
                    vec![
                        ("color", MirType::Vec4, 0, 4),
                        ("intensity", MirType::F32, 16, 4),
                        ("range", MirType::F32, 20, 4),
                        ("shadows_enabled", MirType::U8, 24, 1),
                        ("kind", MirType::U8, 25, 1),
                    ],
                    &[(0, &[1.0, 1.0, 1.0, 1.0, 1000.0, 20.0])],
                ),
                make_type(
                    TypeSpec("EntityName", 8, 68, 4, false),
                    vec![("value", MirType::InlineStr(64), 0, 4)],
                    &[],
                ),
                make_type(
                    TypeSpec("DespawnOnExit", 9, 8, 4, false),
                    vec![
                        ("state", MirType::U32, 0, 4),
                        ("variant", MirType::U32, 4, 4),
                    ],
                    &[],
                ),
            ],
            resources: vec![
                make_type(
                    TypeSpec("FrameTime", 11, 24, 8, true),
                    vec![
                        ("dt", MirType::F32, 0, 4),
                        ("fixed_dt", MirType::F32, 4, 4),
                        ("elapsed", MirType::F64, 8, 8),
                        ("frame", MirType::U64, 16, 8),
                    ],
                    &[],
                ),
                make_type(
                    TypeSpec("InputSnapshot", 12, 96, 8, true),
                    vec![
                        ("cursor_pos", MirType::Vec2, 72, 4),
                        ("cursor_delta", MirType::Vec2, 80, 4),
                        ("scroll_delta", MirType::Vec2, 88, 4),
                    ],
                    &[],
                ),
            ],
            events: Vec::new(),
            messages: vec![make_type(
                TypeSpec("AppExit", 13, 1, 1, false),
                vec![("code", MirType::U8, 0, 1)],
                &[],
            )],
            extern_fns: vec![
                HostFnSig {
                    path: "math::quat_from_euler".into(),
                    symbol: HOST_QUAT_FROM_EULER_SYM.into(),
                    params: vec![MirType::Vec3],
                    ret: MirType::Quat,
                },
                HostFnSig {
                    path: "noise::fbm3".into(),
                    symbol: "noise_fbm3".into(),
                    params: vec![MirType::Vec3, MirType::U32],
                    ret: MirType::F32,
                },
            ],
            extern_systems: Vec::new(),
            extern_sets: Vec::new(),
        }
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
        ("cube", CUBE_SCRIPT),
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
