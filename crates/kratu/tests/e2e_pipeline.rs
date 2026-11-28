#![forbid(unsafe_code)]
//! Merged end-to-end `kratu::parse -> kratu::analyze -> kratu::compile_jit` pipeline tests.

use std::time::Instant;

use kratu::jit::{HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, compile_jit_with_clif};
use kratu::mir::{
    HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirExpr, MirModule, MirStmt, MirSystem,
    MirType,
};
use kratu::sema::analyze_with_warnings;
use kratu::{compile_jit, parse};

extern "C" fn stub_sinf(x: f32) -> f32 {
    x.sin()
}

extern "C" fn stub_cosf(x: f32) -> f32 {
    x.cos()
}

extern "C" fn stub_quat_from_euler(_x: f32, _y: f32, _z: f32, _out: *mut [f32; 4]) {}

extern "C" fn stub_fbm3(_px: f32, _py: f32, _pz: f32, _octaves: u32) -> f32 {
    0.5
}

fn host_syms() -> Vec<(&'static str, *const u8)> {
    vec![
        (HOST_SINF_SYM, stub_sinf as *const u8),
        (HOST_COSF_SYM, stub_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, stub_quat_from_euler as *const u8),
        ("noise_fbm3", stub_fbm3 as *const u8),
    ]
}

fn host_schema() -> HostSchema {
    let mut tf_default = vec![0u8; 48];
    tf_default[28..32].copy_from_slice(&1.0_f32.to_le_bytes());
    tf_default[32..36].copy_from_slice(&1.0_f32.to_le_bytes());
    tf_default[36..40].copy_from_slice(&1.0_f32.to_le_bytes());
    tf_default[40..44].copy_from_slice(&1.0_f32.to_le_bytes());

    let mut sp_default = vec![0u8; 48];
    for i in 0..4 {
        sp_default[i * 4..(i + 1) * 4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    sp_default[36..40].copy_from_slice(&0.5_f32.to_le_bytes());

    let mut lp_default = vec![0u8; 28];
    for i in 0..4 {
        lp_default[i * 4..(i + 1) * 4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    lp_default[16..20].copy_from_slice(&1000.0_f32.to_le_bytes());
    lp_default[20..24].copy_from_slice(&20.0_f32.to_le_bytes());
    lp_default[24] = 1;

    HostSchema {
        components: vec![
            HostTypeSchema {
                name: "Transform".into(),
                schema_hash: 1,
                size: 48,
                align: 16,
                readonly: false,
                fields: vec![
                    HostFieldSchema {
                        name: "translation".into(),
                        ty: MirType::Vec3,
                        offset: 0,
                        size: 12,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "rotation".into(),
                        ty: MirType::Quat,
                        offset: 16,
                        size: 16,
                        align: 16,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "scale".into(),
                        ty: MirType::Vec3,
                        offset: 32,
                        size: 12,
                        align: 4,
                        readonly: false,
                    },
                ],
                default_bytes: tf_default,
            },
            HostTypeSchema {
                name: "GlobalTransform".into(),
                schema_hash: 2,
                size: 64,
                align: 16,
                readonly: true,
                fields: vec![],
                default_bytes: vec![0; 64],
            },
            HostTypeSchema {
                name: "SurfaceParams".into(),
                schema_hash: 3,
                size: 48,
                align: 4,
                readonly: false,
                fields: vec![
                    HostFieldSchema {
                        name: "base_color".into(),
                        ty: MirType::Vec4,
                        offset: 0,
                        size: 16,
                        align: 16,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "emissive".into(),
                        ty: MirType::Vec4,
                        offset: 16,
                        size: 16,
                        align: 16,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "metallic".into(),
                        ty: MirType::F32,
                        offset: 32,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "roughness".into(),
                        ty: MirType::F32,
                        offset: 36,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "unlit".into(),
                        ty: MirType::U8,
                        offset: 40,
                        size: 1,
                        align: 1,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "alpha_mode".into(),
                        ty: MirType::U8,
                        offset: 41,
                        size: 1,
                        align: 1,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "cull_mode".into(),
                        ty: MirType::U8,
                        offset: 42,
                        size: 1,
                        align: 1,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "shader_defs".into(),
                        ty: MirType::U32,
                        offset: 44,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                ],
                default_bytes: sp_default,
            },
            HostTypeSchema {
                name: "ShaderUniforms".into(),
                schema_hash: 4,
                size: 128,
                align: 4,
                readonly: false,
                fields: vec![HostFieldSchema {
                    name: "params".into(),
                    ty: MirType::Array(Box::new(MirType::Vec4), 8),
                    offset: 0,
                    size: 128,
                    align: 4,
                    readonly: false,
                }],
                default_bytes: vec![0; 128],
            },
            HostTypeSchema {
                name: "SurfaceAssets".into(),
                schema_hash: 5,
                size: 792,
                align: 4,
                readonly: false,
                fields: vec![
                    HostFieldSchema {
                        name: "vert_shader".into(),
                        ty: MirType::InlineStr(128),
                        offset: 0,
                        size: 132,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "frag_shader".into(),
                        ty: MirType::InlineStr(128),
                        offset: 132,
                        size: 132,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "tex_paths".into(),
                        ty: MirType::Array(Box::new(MirType::InlineStr(128)), 4),
                        offset: 264,
                        size: 528,
                        align: 4,
                        readonly: false,
                    },
                ],
                default_bytes: vec![0; 792],
            },
            HostTypeSchema {
                name: "MeshSource".into(),
                schema_hash: 6,
                size: 152,
                align: 4,
                readonly: false,
                fields: vec![
                    HostFieldSchema {
                        name: "kind".into(),
                        ty: MirType::U8,
                        offset: 0,
                        size: 1,
                        align: 1,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "dims".into(),
                        ty: MirType::Vec4,
                        offset: 4,
                        size: 16,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "path".into(),
                        ty: MirType::InlineStr(128),
                        offset: 20,
                        size: 132,
                        align: 4,
                        readonly: false,
                    },
                ],
                default_bytes: vec![0; 152],
            },
            HostTypeSchema {
                name: "LightParams".into(),
                schema_hash: 7,
                size: 28,
                align: 4,
                readonly: false,
                fields: vec![
                    HostFieldSchema {
                        name: "color".into(),
                        ty: MirType::Vec4,
                        offset: 0,
                        size: 16,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "intensity".into(),
                        ty: MirType::F32,
                        offset: 16,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "range".into(),
                        ty: MirType::F32,
                        offset: 20,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "shadows_enabled".into(),
                        ty: MirType::U8,
                        offset: 24,
                        size: 1,
                        align: 1,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "kind".into(),
                        ty: MirType::U8,
                        offset: 25,
                        size: 1,
                        align: 1,
                        readonly: false,
                    },
                ],
                default_bytes: lp_default,
            },
            HostTypeSchema {
                name: "EntityName".into(),
                schema_hash: 8,
                size: 68,
                align: 4,
                readonly: false,
                fields: vec![HostFieldSchema {
                    name: "value".into(),
                    ty: MirType::InlineStr(64),
                    offset: 0,
                    size: 68,
                    align: 4,
                    readonly: false,
                }],
                default_bytes: vec![0; 68],
            },
            HostTypeSchema {
                name: "DespawnOnExit".into(),
                schema_hash: 9,
                size: 8,
                align: 4,
                readonly: false,
                fields: vec![
                    HostFieldSchema {
                        name: "state".into(),
                        ty: MirType::U32,
                        offset: 0,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                    HostFieldSchema {
                        name: "variant".into(),
                        ty: MirType::U32,
                        offset: 4,
                        size: 4,
                        align: 4,
                        readonly: false,
                    },
                ],
                default_bytes: vec![0; 8],
            },
            HostTypeSchema {
                name: "ChildOf".into(),
                schema_hash: 10,
                size: 8,
                align: 8,
                readonly: true,
                fields: vec![HostFieldSchema {
                    name: "parent".into(),
                    ty: MirType::Entity,
                    offset: 0,
                    size: 8,
                    align: 8,
                    readonly: true,
                }],
                default_bytes: vec![0; 8],
            },
        ],
        resources: vec![
            HostTypeSchema {
                name: "FrameTime".into(),
                schema_hash: 11,
                size: 24,
                align: 8,
                readonly: true,
                fields: vec![
                    HostFieldSchema {
                        name: "dt".into(),
                        ty: MirType::F32,
                        offset: 0,
                        size: 4,
                        align: 4,
                        readonly: true,
                    },
                    HostFieldSchema {
                        name: "fixed_dt".into(),
                        ty: MirType::F32,
                        offset: 4,
                        size: 4,
                        align: 4,
                        readonly: true,
                    },
                    HostFieldSchema {
                        name: "elapsed".into(),
                        ty: MirType::F64,
                        offset: 8,
                        size: 8,
                        align: 8,
                        readonly: true,
                    },
                    HostFieldSchema {
                        name: "frame".into(),
                        ty: MirType::U64,
                        offset: 16,
                        size: 8,
                        align: 8,
                        readonly: true,
                    },
                ],
                default_bytes: vec![0; 24],
            },
            HostTypeSchema {
                name: "InputSnapshot".into(),
                schema_hash: 12,
                size: 96,
                align: 8,
                readonly: true,
                fields: vec![],
                default_bytes: vec![0; 96],
            },
        ],
        events: vec![],
        messages: vec![HostTypeSchema {
            name: "AppExit".into(),
            schema_hash: 13,
            size: 1,
            align: 1,
            readonly: false,
            fields: vec![HostFieldSchema {
                name: "code".into(),
                ty: MirType::U8,
                offset: 0,
                size: 1,
                align: 1,
                readonly: false,
            }],
            default_bytes: vec![0],
        }],
        extern_fns: vec![
            HostFnSig {
                path: "math::quat_from_euler".into(),
                symbol: "host_quat_from_euler".into(),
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
        extern_systems: vec!["host::sync_bounds".into()],
        extern_sets: vec![],
    }
}

fn assert_clif_clean(clif: &str) {
    for line in clif.lines() {
        let trimmed = line.trim();
        assert!(
            !trimmed.contains(" trap ")
                && !trimmed.starts_with("trap ")
                && !trimmed.contains("trapz")
                && !trimmed.contains("trapnz"),
            "forbidden trap instruction in CLIF:\n{trimmed}"
        );
        for libcall in [
            "memcpy", "memset", "memmove", "fmaf", "ceilf", "floorf", "truncf", "nearestf", "fmodf",
        ] {
            assert!(
                !trimmed.contains(libcall),
                "forbidden libc/libcall `{libcall}` in CLIF:\n{trimmed}"
            );
        }
    }
}

fn run_full_pipeline(label: &str, src: &str) -> (kratu::CompiledKratuModule, String) {
    let t_parse = Instant::now();
    let parsed = parse(src);
    let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
    assert!(
        parsed.diagnostics.is_empty(),
        "{label}: parse errors: {:?}",
        parsed.diagnostics
    );

    let t_analyze = Instant::now();
    let (mir, warnings) = analyze_with_warnings(&parsed, &host_schema())
        .unwrap_or_else(|e| panic!("{label}: sema errors: {e:#?}"));
    let analyze_ms = t_analyze.elapsed().as_secs_f64() * 1000.0;
    assert!(warnings.is_empty(), "{label}: warnings: {warnings:#?}");

    let t_jit = Instant::now();
    let (compiled, clif) = compile_jit_with_clif(&mir, &host_syms())
        .unwrap_or_else(|e| panic!("{label}: JIT compile error: {e}"));
    let jit_ms = t_jit.elapsed().as_secs_f64() * 1000.0;

    let total_ms = parse_ms + analyze_ms + jit_ms;
    println!(
        "[{label}] parse={parse_ms:.3} ms, analyze={analyze_ms:.3} ms, compile_jit={jit_ms:.3} ms, total={total_ms:.3} ms"
    );
    assert_clif_clean(&clif);
    (compiled, clif)
}

const BLUEPRINT_1: &str = r##"
@meta(title: "Kalpa Live Cube Sandbox", color: "#38bdf8")
module sandbox::cube;

extern resource FrameTime;
extern component Transform, SurfaceParams, SurfaceAssets, MeshSource, LightParams, EntityName;
extern fn math::quat_from_euler(v: vec3) -> quat;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag Cube, Frozen, Pillar;

component CubeMotion require(Transform) {
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}

resource SandboxConfig {
    orbit_speed: f32 = 1.4,
    pulse_amp: f32 = 0.28,
}

fn pulse_01(t: f32, freq: f32) -> f32 {
    0.5 + 0.5 * sin(t * freq)
}

@meta(pos: [40, 120])
sys setup_scene {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 1, dims: vec4(0.5, 0.5, 0.5, 0.0) },
        SurfaceParams { base_color: COLOR_CYAN, metallic: 0.35, roughness: 0.25 },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
        children [
            spawn {
                EntityName("orbit_light"),
                Transform { translation: vec3(1.8, 1.5, 1.8) },
                LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
            },
        ],
    };

    spawn_batch(0..12, |i| {
        Pillar,
        Transform { translation: vec3((i as f32 - 5.5) * 1.4, 0.5, -4.0) },
        MeshSource { kind: 1, dims: vec4(0.25, 0.5, 0.25, 0.0) },
        SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
    });
}

@meta(pos: [320, 120], group: "motion")
@par
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;

    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .without<Frozen>()
        .filter(|c| c.m.active)
        .probe("active_cubes")
        .update(|c| {
            c.tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * amp, sin(t * speed) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
            c.surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, pulse_01(t, 1.8));
            debug::gizmo_sphere(c.tf.translation, 0.08, COLOR_CYAN);
        });
}

sys verify_scene {
    let clamped = query(e: Entity, tf: &mut Transform)
        .with<Cube>()
        .filter(|c| c.tf.translation.y < 0.0)
        .update(|c| {
            warn!("Clamping cube {} above floor (y={})", c.e, c.tf.translation.y);
            c.tf.translation.y = 1.35;
        });

    assert!(clamped == 0, "Detected cubes below floor plane!");
    info!("verify_scene passed cleanly");
}

schedule Startup {
    setup_scene,
}

schedule FixedUpdate {
    set Motion { orbit_cubes }
    once verify_scene,
}
"##;

const BLUEPRINT_2: &str = r##"
@meta(title: "Combat Arena", color: "#f97316")
module demo::arena;

extern resource FrameTime, InputSnapshot;
extern component Transform, EntityName, DespawnOnExit;

state MatchState { @default Ready, Active }
substate WavePhase of MatchState::Active { @default Fighting }

tag Raider, Defeated;
relation TargetOf;

component Health { current: f32 = 100.0, max: f32 = 100.0 }
@sparse component Shield { points: f32 = 30.0 }
component TargetPos { pos: vec3 = vec3::ZERO }
component AttackCooldown { remaining: f32 = 0.0 }
resource ArenaScore { points: i32 = 0, eliminations: u32 = 0 }

entity event Damaged { amount: f32 }
message ScoreDelta { points: i32 }

@meta(visual: "state_diagram")
fsm AiState for entity require(Transform, Health)
    query(tf: &Transform, target: &TargetPos, rel: ?&TargetOf, cd: ?&AttackCooldown)
{
    @default Idle,
    Chase,
    Attack,

    transition Idle -> Chase
        when |c| length(c.target.pos - c.tf.translation) < 12.0;

    transition Chase -> Attack
        when |c| length(c.target.pos - c.tf.translation) < 2.2
        do |c| {
            if let Some(r) = c.rel {
                trigger(r.target, Damaged { amount: 15.0 });
            }
            insert(c.entity, { AttackCooldown { remaining: 0.75 } });
        };

    transition Attack -> Idle
        when |c| if let Some(timer) = c.cd { timer.remaining <= 0.0 } else { true };
}

sys spawn_wave {
    spawn {
        EntityName("arena_boss"),
        DespawnOnExit(MatchState::Active),
        Transform { translation: vec3::ZERO },
        Health { current: 250.0, max: 250.0 },
        Shield { points: 40.0 },
    };
    spawn_batch(0..4, |i| {
        Raider,
        DespawnOnExit(MatchState::Active),
        AiState::Idle,
        TargetPos { pos: vec3::ZERO },
        Transform { translation: vec3((i as f32) * 0.5, 0.0, 1.5) },
        Health { current: 40.0, max: 40.0 },
    });
}

on add<Raider>(raider: Entity) {
    query(boss: Entity).named("arena_boss").for_each(|c| {
        add_relation<TargetOf>(raider, c.boss);
    });
}

sys begin_match(input: &InputSnapshot) {
    if input.just_pressed(Key::Enter) {
        set_state(MatchState::Active);
    }
}

sys tick_cooldowns(time: &FrameTime) {
    let dt = time.fixed_dt;
    query(cd: &mut AttackCooldown)
        .filter(|c| c.cd.remaining > 0.0)
        .update(|c| { c.cd.remaining = max(0.0, c.cd.remaining - dt); });
}

on Damaged(ev, target: Entity) {
    query(hp: &mut Health, sh: ?&mut Shield)
        .entity(target)
        .update(|c| {
            let mut dmg = ev.amount;
            if let Some(shield) = c.sh {
                if dmg > 0.0 && shield.points > 0.0 {
                    let absorbed = min(shield.points, dmg);
                    shield.points -= absorbed;
                    dmg -= absorbed;
                    if shield.points <= 0.0 {
                        remove<Shield>(target);
                    }
                }
            }
            if dmg > 0.0 {
                c.hp.current = max(0.0, c.hp.current - dmg);
                if c.hp.current <= 0.0 {
                    insert(target, { Defeated });
                }
            }
        });
}

on remove<Shield>(target: Entity) {
    info!("Shield shattered on entity {}", target);
}

sys reap_defeated(score: &mut ArenaScore) {
    let removed = query(e: Entity)
        .with<Raider>()
        .with<Defeated>()
        .for_each(|c| {
            send(ScoreDelta { points: 50 });
            despawn(c.e);
        });
    if removed > 0 {
        score.eliminations += removed as u32;
    }
}

sys tally_scores(score: &mut ArenaScore) {
    let delta = messages<ScoreDelta>().reduce(0, |acc, m| acc + m.points);
    if delta != 0 {
        score.points += delta;
        info!("Score updated: {}", score.points);
    }
}

schedule OnEnter(MatchState::Active) { spawn_wave }
schedule Update when in_state(MatchState::Ready) { begin_match }
schedule FixedUpdate when in_state(WavePhase::Fighting) {
    chain CombatTick {
        tick_cooldowns,
        AiState,
        reap_defeated,
        tally_scores,
    }
}
"##;

const BLUEPRINT_3: &str = r##"
@meta(title: "Procedural Hologram Field", color: "#a855f7")
module demo::hologram_field;

extern resource FrameTime, InputSnapshot;
extern component Transform, SurfaceParams, ShaderUniforms, SurfaceAssets, MeshSource;
extern sys host::sync_bounds;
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

sys toggle_freeze(input: &InputSnapshot, tuning: &mut FieldTuning) {
    if input.just_pressed(Key::F) {
        tuning.frozen = !tuning.frozen;
        info!("Hologram field frozen = {}", tuning.frozen);
    }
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

sys reset_heights {
    let n = query(tf: &mut Transform)
        .with<HoloTile>()
        .update(|c| { c.tf.translation.y = 0.0; });
    info!("Reset {} hologram tiles via OncePre", n);
}

schedule Startup { spawn_grid }
schedule Update { toggle_freeze }
schedule FixedUpdate {
    once(pre) reset_heights,
    chain FieldUpdate {
        animate_field,
        host::sync_bounds,
    }
}
"##;

#[test]
fn e2e_blueprints_1_2_3_parse_analyze_compile_jit() {
    let (bp1, _) = run_full_pipeline("blueprint1_cube", BLUEPRINT_1);
    assert_eq!(bp1.metadata.name, "sandbox::cube");
    assert_eq!(
        bp1.metadata.system_names,
        vec!["setup_scene", "orbit_cubes", "verify_scene"]
    );

    let (bp2, _) = run_full_pipeline("blueprint2_arena", BLUEPRINT_2);
    assert_eq!(bp2.metadata.name, "demo::arena");
    assert!(bp2.metadata.system_names.contains(&"AiState".to_owned()));
    assert_eq!(bp2.metadata.observer_names.len(), 3);

    let (bp3, _) = run_full_pipeline("blueprint3_hologram_field", BLUEPRINT_3);
    assert_eq!(bp3.metadata.name, "demo::hologram_field");
    assert_eq!(
        bp3.metadata.system_names,
        vec![
            "spawn_grid",
            "toggle_freeze",
            "animate_field",
            "reset_heights"
        ]
    );
}

#[test]
fn e2e_large_repeat_array_zst_and_empty_compile_under_15ms() {
    let src = r#"
module test::repeat_arrays;

struct Empty {}

sys fill_arrays {
    let bytes: [u8; 65536] = [0_u8; 65536];
    let zsts: [Empty; 65536] = [Empty {}; 65536];
    let small: [u32; 4] = [7_u32; 4];
    let b0 = bytes[65535];
    let s2 = small[2];
    info!("b0={} s2={} zst_len={}", b0, s2, 65536);
}

schedule Startup { fill_arrays }
"#;
    let parsed = parse(src);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let mir = kratu::analyze(&parsed, &host_schema()).expect("sema");

    let t = Instant::now();
    let (compiled, clif) = compile_jit_with_clif(&mir, &host_syms()).expect("jit");
    let elapsed_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("[large_repeat_65536] compile_jit={elapsed_ms:.3} ms");
    assert!(
        elapsed_ms < 15.0,
        "large repeat array JIT compile exceeded 15 ms: {elapsed_ms:.3} ms"
    );
    assert_eq!(compiled.metadata.name, "test::repeat_arrays");
    assert_clif_clean(&clif);

    let sys_sec = clif
        .split("; fn fill_arrays")
        .nth(1)
        .expect("fill_arrays CLIF");
    assert!(
        sys_sec.contains("65536"),
        "expected loop upper bound 65536 in CLIF:\n{sys_sec}"
    );
    let store_count = sys_sec
        .lines()
        .filter(|l| l.trim_start().starts_with("store "))
        .count();
    assert!(
        store_count < 128,
        "expected IR loop rather than unrolled stores, got {store_count} store instructions"
    );

    // Also verify MIR edge cases: `elems: vec![]` with `repeat: Some(65536)` and `repeat: Some(0)`.
    let edge_mir = MirModule {
        name: "test::repeat_mir_edges".into(),
        systems: vec![MirSystem {
            name: "edges".into(),
            is_par: false,
            params: vec![],
            queries: vec![],
            body: vec![
                MirStmt::Let {
                    name: "empty_rep".into(),
                    ty: MirType::Array(Box::new(MirType::U8), 65536),
                    mutable: false,
                    expr: MirExpr::ConstructArray {
                        elem_ty: MirType::U8,
                        elems: vec![],
                        repeat: Some(65536),
                    },
                },
                MirStmt::Let {
                    name: "zero_rep".into(),
                    ty: MirType::Array(Box::new(MirType::U32), 0),
                    mutable: false,
                    expr: MirExpr::ConstructArray {
                        elem_ty: MirType::U32,
                        elems: vec![MirExpr::Literal(kratu::mir::MirConst::U32(9))],
                        repeat: Some(0),
                    },
                },
            ],
        }],
        ..MirModule::default()
    };
    let t_edge = Instant::now();
    let (_edge_compiled, edge_clif) =
        compile_jit_with_clif(&edge_mir, &host_syms()).expect("edge repeat MIR");
    let edge_ms = t_edge.elapsed().as_secs_f64() * 1000.0;
    assert!(edge_ms < 15.0, "edge MIR took {edge_ms:.3} ms");
    assert_clif_clean(&edge_clif);
}

#[test]
fn e2e_child_of_add_and_remove_relation_and_query() {
    let src = r#"
module test::child_of_rel;

extern component EntityName, ChildOf;
tag ChildTag;

sys attach_children {
    spawn { EntityName("parent") };
    spawn { EntityName("child"), ChildTag };

    let mut parent: Option<Entity> = None;
    query(p: Entity).named("parent").for_each(|pc| {
        parent = Some(pc.p);
    });
    if let Some(p) = parent {
        query(c: Entity).with<ChildTag>().for_each(|cc| {
            add_relation<ChildOf>(cc.c, p);
        });
    }
}

sys detach_children {
    query(c: Entity, rel: &ChildOf).with<ChildTag>().for_each(|cc| {
        remove_relation<ChildOf>(cc.c, cc.rel.parent);
    });
}

schedule Startup { attach_children }
schedule Update { detach_children }
"#;
    let (compiled, clif) = run_full_pipeline("child_of_relation", src);
    assert_eq!(
        compiled.metadata.system_names,
        vec!["attach_children", "detach_children"]
    );
    assert!(
        clif.contains("kalpa_module_init"),
        "expected init_func in CLIF"
    );
    // Also exercise the top-level `kratu::compile_jit` entry point directly.
    let parsed = parse(src);
    let mir = kratu::analyze(&parsed, &host_schema()).expect("analyze");
    let c2 = compile_jit(&mir, &host_syms()).expect("compile_jit");
    assert_eq!(c2.metadata.name, "test::child_of_rel");
}
