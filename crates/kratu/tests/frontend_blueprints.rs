//! Integration tests for Blueprints 1–3, POD layout, `Option<T>` niches, diagnostics, and MIR passes.

use kratu::mir::{
    BuildProfile, HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirConst, MirExpr,
    MirModule, MirOncePhase, MirPattern, MirSink, MirStmt, MirType, OptionLayout, passes,
};
use kratu::parse;
use kratu::sema::analyze_with_warnings;

fn host_schema() -> HostSchema {
    let mut tf_default = vec![0u8; 48];
    // Transform::IDENTITY: translation = [0,0,0], rotation = [0,0,0,1], scale = [1,1,1]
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
            // Seam 1: MeshSource 152 B / align 4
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
            // Seam 2: DespawnOnExit + ChildOf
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
                fields: vec![
                    HostFieldSchema {
                        name: "cursor_pos".into(),
                        ty: MirType::Vec2,
                        offset: 72,
                        size: 8,
                        align: 4,
                        readonly: true,
                    },
                    HostFieldSchema {
                        name: "cursor_delta".into(),
                        ty: MirType::Vec2,
                        offset: 80,
                        size: 8,
                        align: 4,
                        readonly: true,
                    },
                    HostFieldSchema {
                        name: "scroll_delta".into(),
                        ty: MirType::Vec2,
                        offset: 88,
                        size: 8,
                        align: 4,
                        readonly: true,
                    },
                ],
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

fn compile_clean(src: &str) -> MirModule {
    let p = parse(src);
    assert!(
        p.diagnostics.is_empty(),
        "unexpected parse diagnostics: {:?}",
        p.diagnostics
    );
    let (mir, warnings) = analyze_with_warnings(&p, &host_schema())
        .unwrap_or_else(|e| panic!("unexpected sema errors: {e:#?}"));
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:#?}");
    verify_query_sync(&mir);
    mir
}

fn verify_query_sync(mir: &MirModule) {
    for sys in &mir.systems {
        check_stmts_query_sync(&sys.body, &sys.queries);
    }
    for obs in &mir.observers {
        check_stmts_query_sync(&obs.body, &obs.queries);
    }
}

fn check_stmts_query_sync(stmts: &[MirStmt], queries: &[kratu::mir::MirQueryChain]) {
    for s in stmts {
        match s {
            MirStmt::QueryChain(q) => {
                assert_eq!(
                    &queries[q.query_idx as usize],
                    q.as_ref(),
                    "queries[{}] out of sync",
                    q.query_idx
                );
                if let Some(f) = &q.filter {
                    check_expr_query_sync(f, queries);
                }
                if let MirSink::Update { body, .. } | MirSink::ForEach { body } = &q.sink {
                    check_stmts_query_sync(body, queries);
                }
            }
            MirStmt::Let { expr, .. }
            | MirStmt::Assign { expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Assert { cond: expr, .. } => check_expr_query_sync(expr, queries),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                check_expr_query_sync(cond, queries);
                check_stmts_query_sync(then_body, queries);
                check_stmts_query_sync(else_body, queries);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                check_expr_query_sync(scrutinee, queries);
                for (_, b) in arms {
                    check_stmts_query_sync(b, queries);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                check_expr_query_sync(start, queries);
                check_expr_query_sync(end, queries);
                check_stmts_query_sync(body, queries);
            }
            _ => {}
        }
    }
}

fn check_expr_query_sync(expr: &MirExpr, queries: &[kratu::mir::MirQueryChain]) {
    match expr {
        MirExpr::QueryExpr(q) => {
            assert_eq!(
                &queries[q.query_idx as usize],
                q.as_ref(),
                "queries[{}] out of sync",
                q.query_idx
            );
            if let Some(f) = &q.filter {
                check_expr_query_sync(f, queries);
            }
            if let MirSink::Update { body, .. } | MirSink::ForEach { body } = &q.sink {
                check_stmts_query_sync(body, queries);
            }
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            check_expr_query_sync(cond, queries);
            check_stmts_query_sync(then_body, queries);
            if let Some(v) = then_val {
                check_expr_query_sync(v, queries);
            }
            check_stmts_query_sync(else_body, queries);
            if let Some(v) = else_val {
                check_expr_query_sync(v, queries);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            check_expr_query_sync(scrutinee, queries);
            for (_, b, tv) in arms {
                check_stmts_query_sync(b, queries);
                if let Some(v) = tv {
                    check_expr_query_sync(v, queries);
                }
            }
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            check_expr_query_sync(lhs, queries);
            check_expr_query_sync(rhs, queries);
        }
        MirExpr::Field { base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => check_expr_query_sync(base, queries),
        _ => {}
    }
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

    // Hot loop touches ONLY 48B SurfaceParams + 48B Transform + 16B CubeMotion (zero 792B SurfaceAssets!)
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
fn blueprints_1_2_3_compile_with_zero_errors_and_zero_warnings() {
    let m1 = compile_clean(BLUEPRINT_1);
    assert_eq!(m1.name, "sandbox::cube");
    let setup = m1.systems.iter().find(|s| s.name == "setup_scene").unwrap();
    if let MirStmt::Spawn(sp) = &setup.body[0] {
        assert_eq!(sp.temp_slot, Some(1));
        assert_eq!(sp.children.len(), 1);
        let tf_comp = sp
            .comps
            .iter()
            .find(|c| c.comp_name == "Transform")
            .unwrap();
        assert_eq!(tf_comp.default_bytes[28..32], 1.0_f32.to_le_bytes());
        let ms_comp = sp
            .comps
            .iter()
            .find(|c| c.comp_name == "MeshSource")
            .unwrap();
        assert!(
            ms_comp
                .field_writes
                .iter()
                .any(|(off, expr)| *off == 0 && *expr == MirExpr::Literal(MirConst::U8(1))),
            "MeshSource.kind must lower as MirConst::U8(1): {:?}",
            ms_comp.field_writes
        );
        let lp_comp = sp.children[0]
            .comps
            .iter()
            .find(|c| c.comp_name == "LightParams")
            .unwrap();
        assert!(
            lp_comp
                .field_writes
                .iter()
                .any(|(off, expr)| *off == 24 && *expr == MirExpr::Literal(MirConst::U8(1))),
            "LightParams.shadows_enabled must lower as MirConst::U8(1): {:?}",
            lp_comp.field_writes
        );
    } else {
        panic!("expected Spawn in setup_scene");
    }
    if let MirStmt::SpawnBatch { start, end, .. } = &setup.body[1] {
        assert_eq!(*start, MirExpr::Literal(MirConst::U32(0)));
        assert_eq!(*end, MirExpr::Literal(MirConst::U32(12)));
    } else {
        panic!("expected SpawnBatch in setup_scene");
    }
    let orbit = m1.systems.iter().find(|s| s.name == "orbit_cubes").unwrap();
    assert!(orbit.is_par);
    assert!(orbit.queries[0].parallel);
    assert_eq!(
        orbit.queries[0].probe_label.as_deref(),
        Some("active_cubes")
    );
    if let MirSink::Update {
        selective_dirty_cols,
        ..
    } = &orbit.queries[0].sink
    {
        assert_eq!(selective_dirty_cols, &[0, 1, 2]);
    }
    let verify_sched = m1
        .schedules
        .iter()
        .find(|s| s.system == "verify_scene")
        .unwrap();
    assert_eq!(verify_sched.once_phase, Some(MirOncePhase::Post));

    // Release stripping test
    let mut m1_rel = m1.clone();
    passes::run_passes_with_profile(&mut m1_rel, BuildProfile::Release).unwrap();
    let orbit_rel = m1_rel
        .systems
        .iter()
        .find(|s| s.name == "orbit_cubes")
        .unwrap();
    assert_eq!(orbit_rel.queries[0].probe_label, None);
    if let MirSink::Update { body, .. } = &orbit_rel.queries[0].sink {
        assert!(!body.iter().any(|s| matches!(s, MirStmt::DebugGizmo { .. })));
    }

    // Blueprint 2
    let m2 = compile_clean(BLUEPRINT_2);
    assert_eq!(m2.name, "demo::arena");
    let ai_comp = m2.components.iter().find(|c| c.name == "AiState").unwrap();
    assert_eq!((ai_comp.size, ai_comp.align), (1, 1));
    assert_eq!(ai_comp.required_comps, vec!["Transform", "Health"]);
    let ai_sys = m2.systems.iter().find(|s| s.name == "AiState").unwrap();
    assert_eq!(ai_sys.queries.len(), 1);
    let damaged_obs = m2
        .observers
        .iter()
        .find(|o| o.target_name == "Damaged")
        .unwrap();
    assert!(damaged_obs.queries[0].entity_target.is_some());
    assert!(damaged_obs.queries[0].terms[0].lazy_mut);
    assert!(damaged_obs.queries[0].terms[1].lazy_mut);
    let add_raider = m2
        .observers
        .iter()
        .find(|o| o.target_name == "Raider")
        .unwrap();
    assert!(
        add_raider.queries[0]
            .terms
            .iter()
            .any(|t| t.comp_name == "EntityName")
    );
    let tally = m2
        .systems
        .iter()
        .find(|s| s.name == "tally_scores")
        .unwrap();
    assert!(tally.queries[0].is_message);

    // Blueprint 3
    let m3 = compile_clean(BLUEPRINT_3);
    assert_eq!(m3.name, "demo::hologram_field");
    let anim = m3
        .systems
        .iter()
        .find(|s| s.name == "animate_field")
        .unwrap();
    assert!(anim.is_par);
    let reset_sched = m3
        .schedules
        .iter()
        .find(|s| s.system == "reset_heights")
        .unwrap();
    assert_eq!(reset_sched.once_phase, Some(MirOncePhase::Pre));
    let anim_sched = m3
        .schedules
        .iter()
        .find(|s| s.system == "animate_field")
        .unwrap();
    assert_eq!(anim_sched.before_set.as_deref(), Some("host::sync_bounds"));
}

#[test]
fn pod_layout_no_pad_schema_hash_and_option_niches() {
    // @meta invariance on schema_hash
    let a = compile_clean(
        r#"
        @meta(title: "A")
        module t::a;
        component Foo {
            @meta(pos: [1, 2])
            flag: bool = true,
            val: f32 = 2.0,
        }
        sys use_foo { query(f: &Foo).for_each(|c| { info!("{}", c.f.val); }); }
        schedule Update { use_foo }
        "#,
    );
    let b = compile_clean(
        r##"
        /* nested /* comment */ */
        @meta(title: "B", color: "#fff")
        module t::a;
        component Foo {
            flag: bool = true,
            val: f32 = 2.0,
        }
        sys use_foo { query(f: &Foo).for_each(|c| { info!("{}", c.f.val); }); }
        schedule Update { use_foo }
        "##,
    );
    assert_eq!(a.components[0].schema_hash, b.components[0].schema_hash);
    assert_eq!(a.components[0].size, 8);
    assert!(
        a.components[0]
            .fields
            .iter()
            .any(|f| f.is_padding && f.name == "_kalpa_pad_0")
    );

    // @no_pad rejects padding gap with E0104
    let no_pad = analyze_with_warnings(
        &parse("module t;\n@no_pad component Bad { flag: bool, val: f32 }\n"),
        &HostSchema::default(),
    )
    .unwrap_err();
    assert!(no_pad.iter().any(|d| d.code == "E0104"));

    // Option<Enum> rejecting discriminant 255 -> E0105
    let bad_opt = analyze_with_warnings(
        &parse("module t;\nenum E { A = 0, Bad = 255 }\ncomponent C { o: Option<E> }\n"),
        &HostSchema::default(),
    )
    .unwrap_err();
    assert!(bad_opt.iter().any(|d| d.code == "E0105"));

    // Option niches check
    let opt_mod = compile_clean(
        r#"
        module t::opt;
        enum Mode { Idle = 0, Run = 1 }
        component Opts {
            e: Option<Entity>,
            b: Option<bool>,
            m: Option<Mode>,
            v: Option<vec3>,
        }
        sys s {
            query(o: &Opts).for_each(|c| {
                if let Some(m) = c.o.m {
                    let _ok = c.o.b.is_some();
                    let _v = c.o.v.unwrap_or(vec3::ZERO);
                    match m {
                        Mode::Idle => {}
                        Mode::Run => {}
                    }
                }
            });
        }
        schedule Update { s }
        "#,
    );
    let opts = opt_mod
        .components
        .iter()
        .find(|c| c.name == "Opts")
        .unwrap();
    assert_eq!(
        opts.fields[0].ty.option_layout(),
        Some(OptionLayout::EntityNiche)
    );
    assert_eq!(
        opts.fields[1].ty.option_layout(),
        Some(OptionLayout::BoolNiche)
    );
    assert_eq!(
        opts.fields[2].ty.option_layout(),
        Some(OptionLayout::EnumNiche)
    );
    let v_field = opts.fields.iter().find(|f| f.name == "v").unwrap();
    assert!(matches!(
        v_field.ty.option_layout(),
        Some(OptionLayout::PodTag {
            size: 16,
            align: 4,
            value_offset: 4
        })
    ));
}

#[test]
fn diagnostics_catalog_and_passes_coverage() {
    let hs = host_schema();

    // E0001: unterminated block comment, 1., 16u32
    assert!(
        parse("module t;\n/* /* */\n")
            .diagnostics
            .iter()
            .any(|d| d.code == "E0001")
    );
    assert!(
        parse("module t;\nconst X: f32 = 1.;\n")
            .diagnostics
            .iter()
            .any(|d| d.code == "E0001")
    );
    assert!(
        parse("module t;\nconst X: u32 = 16u32;\n")
            .diagnostics
            .iter()
            .any(|d| d.code == "E0001")
    );
    assert!(
        parse("module t;\nsys s { for i in 0..12 {} }\n")
            .diagnostics
            .is_empty()
    );

    // E0002: bare ?T
    assert!(
        parse("module t;\nsys s { query(a: ?Foo).count(); }\n")
            .diagnostics
            .iter()
            .any(|d| d.code == "E0002")
    );

    // E0205: while / loop
    assert!(
        parse("module t;\nsys s { while true {} }\n")
            .diagnostics
            .iter()
            .any(|d| d.code == "E0205")
    );

    // E0206: fn recursion
    let rec = analyze_with_warnings(
        &parse("module t;\nfn a(x: i32) -> i32 { b(x) }\nfn b(x: i32) -> i32 { a(x) }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(rec.iter().any(|d| d.code == "E0206"));

    // E0204: ECS in fn
    let ecs_fn =
        analyze_with_warnings(&parse("module t;\nfn f() { despawn(Entity); }\n"), &hs).unwrap_err();
    assert!(ecs_fn.iter().any(|d| d.code == "E0204"));

    // E0207: chained sinks & missing sink
    let two_sinks = analyze_with_warnings(
        &parse("module t;\ntag A;\nsys s { query(e: Entity).with<A>().update(|c| {}).despawn(); }\nschedule Update { s }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(two_sinks.iter().any(|d| d.code == "E0207"));

    // E0208: once in chain & once with modifier
    let bad_once = analyze_with_warnings(
        &parse("module t;\nsys s {}\nschedule Update { chain C { once s } }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(bad_once.iter().any(|d| d.code == "E0208"));

    // E0302: readonly GlobalTransform / ChildOf / FrameTime
    let ro = analyze_with_warnings(
        &parse("module t;\nextern resource FrameTime;\nextern component GlobalTransform;\nsys s(t: &mut FrameTime) { query(g: &mut GlobalTransform).update(|c| {}); }\nschedule Update { s }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(ro.iter().filter(|d| d.code == "E0302").count() >= 2);

    // E0201: send + read same message in one sys, and header borrow conflict
    let msg_conflict = analyze_with_warnings(
        &parse("module t;\nmessage M { x: i32 }\nsys s { send(M { x: 1 }); let _n = messages<M>().count(); }\nschedule Update { s }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(msg_conflict.iter().any(|d| d.code == "E0201"));

    // E0202: @par + send
    let bad_par = analyze_with_warnings(
        &parse("module t;\nmessage M { x: i32 }\n@par sys s { send(M { x: 1 }); }\nschedule Update { s }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(bad_par.iter().any(|d| d.code == "E0202"));

    // E0111 & E0112 & E0402 & E0403
    let misc_errs = analyze_with_warnings(
        &parse(
            r#"
            module t;
            enum E { A, B }
            entity event Hit { dmg: f32 }
            component C { s: InlineStr<4> = "toolong" }
            sys s {
                let e = E::A;
                match e { E::A => {} }
                trigger(Hit { dmg: 1.0 });
                info!("a={} b={}", 1);
            }
            schedule Update { s }
            "#,
        ),
        &hs,
    )
    .unwrap_err();
    for code in ["E0111", "E0112", "E0403", "E0402"] {
        assert!(
            misc_errs.iter().any(|d| d.code == code),
            "missing {code} in {misc_errs:#?}"
        );
    }

    // W0101, W0102, W0103, W0104
    let mut long_src = String::from(
        "module t;\ntag Unused;\ncomponent Big { a: [vec4; 5] }\nsys s {\n    for _i in 0..4 {\n        spawn { Big {} };\n    }\n}\nschedule Update { s }\n",
    );
    for _ in 0..305 {
        long_src.push_str("// pad line\n");
    }
    let (_, warns) = analyze_with_warnings(&parse(&long_src), &hs).unwrap();
    for w in ["W0101", "W0102", "W0103", "W0104"] {
        assert!(
            warns.iter().any(|d| d.code == w),
            "missing {w} in {warns:#?}"
        );
    }

    // Pass 3 ParamSet + Pass 4 SpawnBatch coalescing
    let (p34, p34_warns) = analyze_with_warnings(
        &parse(
            r#"
        module t::p34;
        component Pos { v: vec3 }
        sys run_both {
            let _a = query(p: &mut Pos).update(|c| { c.p.v = vec3::ZERO; });
            let _b = query(p: &Pos).count();
            for _i in 0..4 {
                spawn { Pos { v: vec3::UP } };
            }
        }
        schedule Update { run_both }
        "#,
        ),
        &hs,
    )
    .unwrap();
    assert!(p34_warns.iter().any(|w| w.code == "W0103"));
    let rb = &p34.systems[0];
    assert!(rb.queries[0].needs_param_set);
    assert!(rb.queries[1].needs_param_set);
    assert!(!rb.queries[0].parallel);
    assert!(
        rb.body
            .iter()
            .any(|s| matches!(s, MirStmt::SpawnBatch { .. }))
    );

    // Additional diagnostic codes + CST lossless round-trip + .changed/.added + splats + hoisting
    for src in [BLUEPRINT_1, BLUEPRINT_2, BLUEPRINT_3] {
        let parsed = parse(src);
        assert!(parsed.diagnostics.is_empty());
        assert_eq!(parsed.source, src);
    }

    let extra_errs = analyze_with_warnings(
        &parse(
            r#"
            module t;
            use t;
            extern fn math::quat_from_euler(v: vec2) -> quat;
            extern component GlobalTransform, ChildOf;
            state S { @default A, @default B }
            substate Sub of S::Missing { X }
            enum E { X = 0, Y = 0 }
            relation Rel;
            @no_pad struct Pad { a: u8, b: f32 }
            component Bad { s: String, n: InlineStr<5>, u: UnknownType }
            fsm F for entity {
                @default Idle,
                transition Idle -> Ghost when true;
            }
            sys dup {}
            sys dup {}
            sys bad_queries(a: &mut UnknownRes) {
                query(g: &GlobalTransform, c: &mut ChildOf, r: &mut Rel).for_each(|x| {
                    let _bad = x.g.missing;
                    let _sw = vec3::ZERO.xyzw;
                    let mut v = vec2::ONE;
                    v.xy = vec2::ZERO;
                    let _arr: [f32; 2] = [1.0, 2.0, 3.0];
                    query(inner: &mut Bad).entity(Entity).for_each(|_| {});
                });
                query(x: &Bad).update(|_| {});
                debug::gizmo_sphere(vec3::ZERO, 1.0);
                let _u = missing_var;
            }
            schedule Update { dup }
            "#,
        ),
        &hs,
    )
    .unwrap_err();
    for code in [
        "E0301", "E0401", "E0109", "E0107", "E0105", "E0104", "E0103", "E0101", "E0108", "E0303",
        "E0302", "E0106", "E0111", "E0201", "E0402",
    ] {
        assert!(
            extra_errs.iter().any(|d| d.code == code),
            "missing {code} in {extra_errs:#?}"
        );
    }

    // Changed/Added separate MirQueryTerms, splat vector ctors, Pass 1 hoisting, Transform dynamic offset
    let feat = compile_clean(
        r#"
        module t::features;
        extern component Transform;
        resource Tunables { scale: f32 = 2.0 }
        component Vel { v: vec2 = vec2::ZERO }
        sys tick(tun: &Tunables) {
            let _v3 = vec3(vec2(1.0), 3.0);
            let _m = mat4::IDENTITY;
            query(tf: &mut Transform, vel: &Vel)
                .changed<Vel>()
                .added<Transform>()
                .update(|c| {
                    c.tf.translation.y = c.vel.v.x * tun.scale;
                    c.tf.rotation = quat::IDENTITY;
                });
        }
        schedule FixedUpdate { tick }
        "#,
    );
    let tick = &feat.systems[0];
    // Pass 1 hoisted `tun.scale` before the query
    assert!(
        tick.body
            .iter()
            .any(|s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_hoist_")))
    );
    let q = &tick.queries[0];
    assert_eq!(q.terms.len(), 4);
    assert_eq!(q.terms[2].access, kratu::mir::MirQueryAccess::Changed);
    assert_eq!(q.terms[3].access, kratu::mir::MirQueryAccess::Added);
    // Transform::rotation offset 16 from HostSchema
    if let MirSink::Update { body, .. } = &q.sink
        && let MirStmt::Assign {
            target: kratu::mir::MirLValue::Field { offset, .. },
            ..
        } = &body[1]
    {
        assert_eq!(*offset, 16);
    } else {
        panic!("expected Assign to Transform.rotation");
    }
}

#[test]
fn regression_unsuffixed_literal_types_and_expr_no_struct_unary() {
    let m = compile_clean(
        r#"
        module t::literals;
        extern resource FrameTime;
        struct Pair { b: u8, d: f64 }
        fn take_u8(v: u8) -> u8 { v }
        fn take_f64(v: f64) -> f64 { v }
        fn ret_u8() -> u8 { 9 }
        sys check_all(time: &FrameTime) {
            let x: u8 = 5;
            let _y: f64 = 1.0;
            let _s: InlineStr<16> = "hi";
            let _o: Option<u8> = Some(3);
            let _a: [u8; 2] = [4, 5];
            let _p = Pair { b: 7, d: 2.5 };
            let _r1 = take_u8(7);
            let _r2 = take_f64(2.5);
            let _r3 = ret_u8();
            let u: u32 = 1;
            let d = time.elapsed;
            let mut paused = false;
            if !paused {
                paused = u == 1 && 1 == u && d > 0.0 && 0.0 < d;
            }
            let signed_x: i8 = -3;
            if -signed_x < 0 && -1 == signed_x {
                let _z = 0;
            }
            match !paused {
                true => { let _a1 = x; }
                false => { let _a2 = 0; }
            }
        }
        schedule Update { check_all }
        "#,
    );

    let ret_fn = m.helper_fns.iter().find(|f| f.name == "ret_u8").unwrap();
    assert_eq!(
        ret_fn.body[0],
        MirStmt::Return(Some(MirExpr::Literal(MirConst::U8(9))))
    );

    let sys = m.systems.iter().find(|s| s.name == "check_all").unwrap();
    // let x: u8 = 5;
    assert_eq!(
        sys.body[0],
        MirStmt::Let {
            name: "x".into(),
            ty: MirType::U8,
            mutable: false,
            expr: MirExpr::Literal(MirConst::U8(5)),
        }
    );
    // let _y: f64 = 1.0;
    assert_eq!(
        sys.body[1],
        MirStmt::Let {
            name: "_y".into(),
            ty: MirType::F64,
            mutable: false,
            expr: MirExpr::Literal(MirConst::F64(1.0)),
        }
    );
    // let _s: InlineStr<16> = "hi";
    assert!(matches!(
        &sys.body[2],
        MirStmt::Let {
            ty: MirType::InlineStr(16),
            ..
        }
    ));
    // let _o: Option<u8> = Some(3);
    assert_eq!(
        sys.body[3],
        MirStmt::Let {
            name: "_o".into(),
            ty: MirType::Option(Box::new(MirType::U8)),
            mutable: false,
            expr: MirExpr::OptionSome {
                expr: Box::new(MirExpr::Literal(MirConst::U8(3))),
                inner_ty: MirType::U8,
            },
        }
    );
    // let _a: [u8; 2] = [4, 5];
    assert_eq!(
        sys.body[4],
        MirStmt::Let {
            name: "_a".into(),
            ty: MirType::Array(Box::new(MirType::U8), 2),
            mutable: false,
            expr: MirExpr::ConstructArray {
                elem_ty: MirType::U8,
                elems: vec![
                    MirExpr::Literal(MirConst::U8(4)),
                    MirExpr::Literal(MirConst::U8(5)),
                ],
                repeat: None,
            },
        }
    );
    // Pair { b: 7, d: 2.5 }
    if let MirStmt::Let {
        expr: MirExpr::ConstructStruct { field_writes, .. },
        ..
    } = &sys.body[5]
    {
        assert_eq!(field_writes[0].1, MirExpr::Literal(MirConst::U8(7)));
        assert_eq!(field_writes[1].1, MirExpr::Literal(MirConst::F64(2.5)));
    } else {
        panic!("expected ConstructStruct for Pair");
    }
    // take_u8(7) and take_f64(2.5)
    assert!(matches!(
        &sys.body[6],
        MirStmt::Let {
            expr: MirExpr::HelperFnCall { args, .. },
            ..
        } if args == &[MirExpr::Literal(MirConst::U8(7))]
    ));
    assert!(matches!(
        &sys.body[7],
        MirStmt::Let {
            expr: MirExpr::HelperFnCall { args, .. },
            ..
        } if args == &[MirExpr::Literal(MirConst::F64(2.5))]
    ));
    // Verify `u == 1 && 1 == u && d > 0.0 && 0.0 < d` inside `if !paused`
    let rendered = format!("{:?}", sys.body[12]);
    assert!(
        rendered.contains("U32(1)") && !rendered.contains("I32(1)"),
        "expected U32(1) in {rendered}"
    );
    assert!(
        rendered.contains("F64(0.0)") && !rendered.contains("F32(0.0)"),
        "expected F64(0.0) in {rendered}"
    );
}

#[test]
fn regression_passes_hoisting_match_void_fn_fsm_and_spawn_batch_scopes() {
    let m = compile_clean(
        r#"
        module t::passes;
        extern component Transform;
        enum Mode { A = 0, B = 1 }
        component Item { val: f32 = 0.0 }
        resource Cfg { scale: f32 = 3.0 }

        fn void_helper(flag: bool, m: Mode) {
            if flag {
                let _x = 1;
            }
            match m {
                Mode::A => { let _a = 2; }
                Mode::B => { let _b = 3; }
            }
        }

        fsm Behavior for entity query(tf: &Transform) {
            @default Idle,
            Active,
            Done,
            transition Done -> Idle when |c| c.tf.translation.x > 1.0;
            transition Idle -> Active when |c| length(vec3(c.tf.translation.x) - c.tf.translation) < 1.0;
        }

        sys driver(cfg: &Cfg) {
            let m = Mode::A;
            void_helper(true, m);
            let n = query(it: &mut Item).update(|c| {
                if true {
                    c.it.val = c.it.val * cfg.scale;
                }
            });
            let _sum = query(it: &Item).reduce(0.0, |acc, c| acc + length(vec3(c.it.val)));
            match m {
                Mode::A => query(it: &mut Item).update(|c| { c.it.val = 1.0; }),
                Mode::B => {}
            }
            match m {
                Mode::A => query(it: &Item).for_each(|c| { info!("{}", c.it.val); }),
                Mode::B => {}
            };
            let _cond_q = if n > 0 {
                query(it: &mut Item).update(|c| {
                    let _v = if true {
                        c.it.val = 2.0;
                        1.0
                    } else {
                        0.0
                    };
                })
            } else {
                0 as usize
            };
            spawn_batch(0..4, |i| {
                Transform { translation: vec3(i as f32) },
            });
        }

        schedule Update { driver, Behavior }
        "#,
    );

    // 1. void_helper tail `if` and `match` lowered as MirStmt::If / MirStmt::Match
    let vh = m
        .helper_fns
        .iter()
        .find(|f| f.name == "void_helper")
        .unwrap();
    assert!(matches!(vh.body.last(), Some(MirStmt::Match { .. })));

    // 2. `let n = query(...).update(...)` preserves `__kratu_hoist_*` before `let n`
    let drv = m.systems.iter().find(|s| s.name == "driver").unwrap();
    let hoist_pos = drv
        .body
        .iter()
        .position(|s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_hoist_")))
        .expect("hoisted resource binding must exist in driver.body");
    let let_n_pos = drv
        .body
        .iter()
        .position(|s| matches!(s, MirStmt::Let { name, .. } if name == "n"))
        .expect("let n must exist in driver.body");
    assert!(hoist_pos < let_n_pos);

    // 3. `match m { Mode::A => query(...).update(...) }` and `match ...;` lower as Match with QueryChain arm
    let match_count = drv
        .body
        .iter()
        .filter(|s| {
            matches!(
                s,
                MirStmt::Match { arms, .. }
                    if matches!(arms[0].1.as_slice(), [MirStmt::QueryChain(_)])
            )
        })
        .count();
    assert_eq!(match_count, 2);

    // 4. `_cond_q` query inside `IfExpr` was updated by Pass 2 (`selective_dirty_cols`) & Pass 3 (`ParamSet`) and synced!
    let cond_q = &drv.queries[4];
    assert!(cond_q.needs_param_set);
    if let MirSink::Update {
        selective_dirty_cols,
        ..
    } = &cond_q.sink
    {
        assert_eq!(selective_dirty_cols, &[0]);
    } else {
        panic!("expected Update sink on cond_q");
    }

    // 5. `.reduce(...)` splat temp is wrapped in `MirExpr::IfExpr` (not discarded)
    if let MirSink::Reduce { expr, .. } = &drv.queries[1].sink {
        let dbg = format!("{expr:#?}");
        assert!(dbg.contains("__kratu_tmp_"));
    } else {
        panic!("expected Reduce sink");
    }

    // 6. `spawn_batch(0..4, |i| { Transform { translation: vec3(i as f32) } })` did NOT hoist temp outside `SpawnBatch`
    assert!(
        !drv.body
            .iter()
            .any(|s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_tmp_"))),
        "spawn_batch loop temp must not be hoisted outside SpawnBatch scope: {:#?}",
        drv.body
    );
    if let Some(MirStmt::SpawnBatch { item, .. }) = drv.body.last() {
        assert!(matches!(
            &item.comps[0].field_writes[0].1,
            MirExpr::IfExpr { then_body, .. } if !then_body.is_empty()
        ));
    } else {
        panic!("expected SpawnBatch as last statement in driver");
    }

    // 7. FSM `Behavior` arms ordered deterministically (Idle=0 before Done=2) and splat `when` temp wrapped in IfExpr
    let beh = m.systems.iter().find(|s| s.name == "Behavior").unwrap();
    if let MirSink::Update { body, .. } = &beh.queries[0].sink
        && let MirStmt::Match { arms, .. } = &body[0]
    {
        assert_eq!(arms[0].0, MirPattern::EnumVariant(0));
        assert_eq!(arms[1].0, MirPattern::EnumVariant(2));
        if let MirStmt::If { cond, .. } = &arms[0].1[0] {
            assert!(matches!(cond, MirExpr::IfExpr { then_body, .. } if !then_body.is_empty()));
        } else {
            panic!("expected If in Idle arm");
        }
    } else {
        panic!("expected Match in Behavior fsm");
    }
}

#[test]
fn regression_child_of_hex_underscores_consts_and_lvalue_field_error() {
    let hs = host_schema();

    // ChildOf works WITHOUT `extern component ChildOf;` and keeps `is_relation == false`
    let m_no_ext = compile_clean(
        r#"
        module t::rel_no_ext;
        relation CustomRel;
        sys s {
            query(e: Entity, c: &ChildOf, r: &CustomRel).for_each(|row| {
                remove_relation<ChildOf>(row.e, row.c.parent);
                add_relation<CustomRel>(row.e, row.r.target);
            });
        }
        schedule Update { s }
        "#,
    );
    let q_no_ext = &m_no_ext.systems[0].queries[0];
    assert!(!q_no_ext.terms[1].is_relation);
    assert!(q_no_ext.terms[2].is_relation);

    // ChildOf ALSO works WITH `extern component ChildOf;` and still keeps `is_relation == false`
    let m_with_ext = compile_clean(
        r#"
        module t::rel_with_ext;
        extern component ChildOf;
        sys s {
            query(e: Entity, c: &ChildOf).for_each(|row| {
                add_relation<ChildOf>(row.e, row.c.parent);
            });
        }
        schedule Update { s }
        "#,
    );
    let q_with_ext = &m_with_ext.systems[0].queries[0];
    assert!(!q_with_ext.terms[1].is_relation);

    // Hex underscores (`0xDEAD_BEEF`) & radix float suffix rejection (`E0001`)
    let hex_mod = compile_clean(
        r#"
        module t::hex;
        const MASK: u32 = 0xDEAD_BEEF_u32;
        const UNSUF: u32 = 0xDEAD_BEEF;
        sys s {
            let _a = MASK;
            let _b = UNSUF;
        }
        schedule Update { s }
        "#,
    );
    assert_eq!(hex_mod.name, "t::hex");
    for bad in [
        "module t;\nconst X: f32 = 0x10_f32;\n",
        "module t;\nconst X: f32 = 0b10_f32;\n",
        "module t;\nconst X: f64 = 0o10_f64;\n",
    ] {
        assert!(
            parse(bad).diagnostics.iter().any(|d| d.code == "E0001"),
            "expected E0001 for `{bad}`"
        );
    }

    // Const before component `[T; N]`, rich const eval, & accurate `default_bytes`
    let const_mod = compile_clean(
        r#"
        module t::consts;
        enum Choice { Alpha = 0, Beta = 7 }
        struct Pair { x: f32 = 1.5, y: i16 = -4 }
        component Rich {
            arr: [f32; N] = [1.0, 2.0, 3.0, 4.0],
            ob: Option<bool> = Some(true),
            oe: Option<Choice> = Some(Choice::Beta),
            of: Option<f32> = Some(2.5),
            p: Pair = Pair { x: 3.0 },
            neg_v: vec3 = -vec3(1.0, 2.0, 3.0),
            neg_i8: i8 = -5,
        }
        const N: u32 = 2_u32 + 2_u32;
        const ARR_CONST: [f32; 2] = [1.0, 2.0];
        const OPT_CONST: Option<bool> = Some(true);
        sys s {
            let _a = ARR_CONST;
            let _o = OPT_CONST;
            query(r: &Rich).for_each(|c| {
                let _v = c.r.neg_v;
            });
        }
        schedule Update { s }
        "#,
    );
    let rich = const_mod
        .components
        .iter()
        .find(|c| c.name == "Rich")
        .unwrap();
    let f_arr = rich.fields.iter().find(|f| f.name == "arr").unwrap();
    assert_eq!(
        &rich.default_bytes[f_arr.offset as usize..f_arr.offset as usize + 16],
        &[1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>()[..]
    );
    let f_ob = rich.fields.iter().find(|f| f.name == "ob").unwrap();
    assert_eq!(rich.default_bytes[f_ob.offset as usize], 1);
    let f_oe = rich.fields.iter().find(|f| f.name == "oe").unwrap();
    assert_eq!(rich.default_bytes[f_oe.offset as usize], 7);
    let f_of = rich.fields.iter().find(|f| f.name == "of").unwrap();
    assert_eq!(rich.default_bytes[f_of.offset as usize], 1);
    assert_eq!(
        &rich.default_bytes[f_of.offset as usize + 4..f_of.offset as usize + 8],
        &2.5_f32.to_le_bytes()
    );
    let f_p = rich.fields.iter().find(|f| f.name == "p").unwrap();
    assert_eq!(
        &rich.default_bytes[f_p.offset as usize..f_p.offset as usize + 4],
        &3.0_f32.to_le_bytes()
    );
    assert_eq!(
        &rich.default_bytes[f_p.offset as usize + 4..f_p.offset as usize + 6],
        &(-4_i16).to_le_bytes()
    );
    let f_nv = rich.fields.iter().find(|f| f.name == "neg_v").unwrap();
    assert_eq!(
        &rich.default_bytes[f_nv.offset as usize..f_nv.offset as usize + 4],
        &(-1.0_f32).to_le_bytes()
    );
    let f_ni8 = rich.fields.iter().find(|f| f.name == "neg_i8").unwrap();
    assert_eq!(rich.default_bytes[f_ni8.offset as usize], (-5_i8) as u8);

    // Unevaluable const expression emits error (no silent zeroing)
    let bad_const =
        analyze_with_warnings(&parse("module t;\nconst Z: i32 = 1 / 0;\n"), &hs).unwrap_err();
    assert!(bad_const.iter().any(|d| d.code == "E0102"));

    // Primitive field assignment emits E0106
    let bad_lval = analyze_with_warnings(
        &parse("module t;\nsys s { let mut x: i32 = 1; x.foo = 2; }\nschedule Update { s }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(bad_lval.iter().any(|d| d.code == "E0106"));
}

#[test]
fn regression_r3_array_dos_query_spawn_cursor_and_lvalue_index() {
    let hs = host_schema();

    // 1. Unbounded array & POD size caps reject huge declarations cleanly in <50ms (no OOM/hang)
    let start = std::time::Instant::now();
    for bad in [
        "module a;\nconst X: [f32; 999999999] = [1.0; 999999999];\n",
        "module a;\nconst X: [f32; 4294967296] = [1.0; 4294967296];\n",
        "module a;\nconst X: [f32; 99999999999999999999999] = [1.0; 1];\n",
        "module a;\ncomponent Big { data: [[f32; 1000]; 1000] }\n",
        "module a;\ncomponent BigStr { txt: InlineStr<1000000000> }\n",
        "module a;\nsys s { let _x = [1.0; 999999999]; }\nschedule Update { s }\n",
    ] {
        let errs = analyze_with_warnings(&parse(bad), &hs).unwrap_err();
        assert!(
            errs.iter().any(|d| d.code == "E0104"),
            "expected E0104 for `{bad}`, got: {errs:#?}"
        );
    }
    assert!(
        start.elapsed().as_millis() < 200,
        "array cap checks took too long: {:?}",
        start.elapsed()
    );

    // 2. `query(...).spawn(|c| ...)` binds `c` as typed query cursor and scopes field temps in IfExpr
    let qs_mod = compile_clean(
        r#"
        module t::qspawn;
        extern component Transform;
        component Item { val: f32 = 0.0 }
        sys s {
            query(it: &Item).spawn(|c| {
                Transform { translation: vec3(c.it.val) },
            });
        }
        schedule Update { s }
        "#,
    );
    let q = &qs_mod.systems[0].queries[0];
    if let MirSink::SpawnBatch { var, item } = &q.sink {
        assert_eq!(var, "c");
        assert_eq!(item.comps.len(), 1);
        assert_eq!(item.comps[0].comp_name, "Transform");
        let (_, fw_expr) = &item.comps[0].field_writes[0];
        let dbg = format!("{fw_expr:?}");
        assert!(
            dbg.contains("QueryColRead"),
            "expected QueryColRead inside SpawnBatch field write, got: {dbg}"
        );
        assert!(
            matches!(fw_expr, MirExpr::IfExpr { then_body, .. } if !then_body.is_empty()),
            "expected splat temp scoped inside IfExpr, got: {fw_expr:#?}"
        );
    } else {
        panic!("expected MirSink::SpawnBatch, got: {:#?}", q.sink);
    }

    // Invalid field access on cursor in `.spawn(|c| ...)` emits E0106
    let bad_qspawn = analyze_with_warnings(
        &parse(
            r#"
            module t::qspawn_bad;
            extern component Transform;
            component Item { val: f32 = 0.0 }
            sys s {
                query(it: &Item).spawn(|c| {
                    Transform { translation: vec3(c.it.nope) },
                });
            }
            schedule Update { s }
            "#,
        ),
        &hs,
    )
    .unwrap_err();
    assert!(bad_qspawn.iter().any(|d| d.code == "E0106"));

    // 3. `check_lvalue` non-array indexing emits E0102
    let bad_idx = analyze_with_warnings(
        &parse("module t;\nsys s { let mut x: i32 = 1; x[0] = 2; }\nschedule Update { s }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(
        bad_idx.iter().any(|d| d.code == "E0102"),
        "expected E0102 for non-array lvalue indexing, got: {bad_idx:#?}"
    );

    // Valid array indexing lvalue compiles cleanly
    let _ok_idx = compile_clean(
        "module t::arr_idx;\nsys s { let mut arr: [i32; 2] = [0; 2]; arr[0] = 2; }\nschedule Update { s }\n",
    );
}

#[test]
fn regression_r4_zst_nested_arrays_and_option_pod_bounds() {
    let hs = host_schema();

    // 1. All 4 ZST nested array cases (plus local `let` ZST repeat) reject immediately with E0104 in <50ms
    for bad in [
        "module a;\ncomponent Z { a: [[[u8; 0]; 65536]; 65536] }\n",
        "module a;\nstruct Empty {}\ncomponent Z { a: [[Empty; 65536]; 65536] }\n",
        "module a;\nconst Z: [[[u8; 0]; 65536]; 65536] = [[[]; 65536]; 65536];\n",
        "module a;\nstruct Empty {}\nconst Z: [[Empty; 65536]; 65536] = [[Empty {}; 65536]; 65536];\n",
        "module a;\nsys s { let _x = [[[0_u8; 0]; 65536]; 65536]; }\nschedule Update { s }\n",
        "module a;\nstruct Empty {}\nsys s { let _x = [[Empty {}; 65536]; 65536]; }\nschedule Update { s }\n",
        "module a;\nstruct Empty {}\ncomponent Z { f0: [Empty; 65536], f1: [Empty; 65536], f2: [Empty; 65536], f3: [Empty; 65536], f4: [Empty; 65536], f5: [Empty; 65536], f6: [Empty; 65536], f7: [Empty; 65536], f8: [Empty; 65536], f9: [Empty; 65536], f10: [Empty; 65536], f11: [Empty; 65536], f12: [Empty; 65536], f13: [Empty; 65536], f14: [Empty; 65536], f15: [Empty; 65536], f16: [Empty; 65536] }\n",
    ] {
        let start = std::time::Instant::now();
        let errs = analyze_with_warnings(&parse(bad), &hs).unwrap_err();
        let elapsed = start.elapsed();
        assert!(
            errs.iter().any(|d| d.code == "E0104"),
            "expected E0104 for `{bad}`, got: {errs:#?}"
        );
        assert!(
            elapsed.as_millis() < 50,
            "ZST nested array rejection took too long ({elapsed:?}) for `{bad}`"
        );
    }

    // 2. Valid 1 MB boundary components compile cleanly & fast (<50ms)
    let start_3d = std::time::Instant::now();
    let m_3d =
        compile_clean("module t::b3d;\n@sparse component _B { a: [[[u8; 1]; 1024]; 1024] }\n");
    assert!(
        start_3d.elapsed().as_millis() < 50,
        "[[[u8; 1]; 1024]; 1024] took too long: {:?}",
        start_3d.elapsed()
    );
    assert_eq!(m_3d.components[0].default_bytes.len(), 1_048_576);

    let start_vec4 = std::time::Instant::now();
    let m_vec4 = compile_clean("module t::bvec4;\n@sparse component _Big { a: [vec4; 65536] }\n");
    assert!(
        start_vec4.elapsed().as_millis() < 50,
        "[vec4; 65536] took too long: {:?}",
        start_vec4.elapsed()
    );
    assert_eq!(m_vec4.components[0].default_bytes.len(), 1_048_576);

    // Non-zero repeat default_bytes populated accurately via ConstVal::Repeat
    let m_rep = compile_clean("module t::rep_bytes;\ncomponent _Rep { a: [f32; 4] = [2.5; 4] }\n");
    assert_eq!(
        m_rep.components[0].default_bytes,
        [2.5_f32; 4]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>()
    );

    // Over-boundary `[vec4; 65537]` rejects with E0104
    let over_vec4 = analyze_with_warnings(
        &parse("module a;\n@sparse component Big { a: [vec4; 65537] }\n"),
        &hs,
    )
    .unwrap_err();
    assert!(over_vec4.iter().any(|d| d.code == "E0104"));

    // 3. `Option<[vec4; 65536]>` (`1_048_592 B > MAX_POD_BYTES`) rejects with E0104 in all contexts
    for bad in [
        "module a;\nconst X: Option<[vec4; 65536]> = None;\n",
        "module a;\nconst X: Option<[vec4; 65536]> = Some([vec4(1.0); 65536]);\n",
        "module a;\nsys s { let _x: Option<[vec4; 65536]> = None; }\nschedule Update { s }\n",
        "module a;\nsys s { let _x = Some([vec4(1.0); 65536]); }\nschedule Update { s }\n",
        "module a;\nfn f(_x: Option<[vec4; 65536]>) {}\nsys s { f(None); }\nschedule Update { s }\n",
        "module a;\n@sparse component Big { a: Option<[vec4; 65536]> }\n",
        "module a;\nstruct Big { a: [vec4; 65536] }\nconst X: Option<Big> = None;\n",
        "module a;\nconst X: Option<Option<[vec4; 65536]> > = None;\n",
        "module a;\nconst X: Option<[Option<[u8; 65536]>; 16]> = None;\n",
    ] {
        let errs = analyze_with_warnings(&parse(bad), &hs).unwrap_err();
        assert!(
            errs.iter().any(|d| d.code == "E0104"),
            "expected E0104 for `{bad}`, got: {errs:#?}"
        );
    }
}

#[test]
fn regression_r5_array_repeat_count_const_eval_and_dag_weight() {
    let hs = host_schema();

    // 1. Valid constant-expression repeat count evaluates and lowers with exact type & repeat len
    let m_ok = compile_clean(
        "module t::rep_ok;\nconst N: u32 = 2;\nconst M: i32 = 2;\nsys s { let _a = [1_u8; 2 + 2]; let _b = [1_u8; N + 2]; let _c = [1_u8; 2 + M]; }\nschedule Update { s }\n",
    );
    for (idx, expected_len) in [(0, 4u32), (1, 4u32), (2, 4u32)] {
        match &m_ok.systems[0].body[idx] {
            MirStmt::Let { ty, expr, .. } => {
                assert_eq!(*ty, MirType::Array(Box::new(MirType::U8), expected_len));
                assert!(matches!(
                    expr,
                    MirExpr::ConstructArray {
                        repeat: Some(len),
                        ..
                    } if *len == expected_len
                ));
            }
            other => panic!("expected MirStmt::Let, got: {other:#?}"),
        }
    }

    // 2. Annotated length mismatch with constant expression emits E0111/E0102 (never Ok)
    let mismatch = analyze_with_warnings(
        &parse(
            "module a;\nsys _s { let _a: [u8; 4] = [1_u8; 10 + 10]; }\nschedule Update { _s }\n",
        ),
        &hs,
    )
    .unwrap_err();
    assert!(
        mismatch
            .iter()
            .any(|d| d.code == "E0111" || d.code == "E0102"),
        "expected E0111/E0102, got: {mismatch:#?}"
    );

    // 3. Runtime variables, shadowed constants, negative literals, negative constants, and div-by-zero emit E0102
    for bad in [
        "module a;\nsys _s { let n: u32 = 5; let _a = [1_u8; n]; }\nschedule Update { _s }\n",
        "module a;\nsys _s { let n: u32 = 5; let _a: [u8; 4] = [1_u8; n]; }\nschedule Update { _s }\n",
        "module a;\nconst N: u32 = 4;\nsys _s { let N: u32 = 5; let _a = [1_u8; N]; }\nschedule Update { _s }\n",
        "module a;\nsys _s { let _a = [1_u8; -1]; }\nschedule Update { _s }\n",
        "module a;\nconst N: i32 = -1;\nsys _s { let _a = [1_u8; N]; }\nschedule Update { _s }\n",
        "module a;\nsys _s { let _a = [1_u8; 1 / 0]; }\nschedule Update { _s }\n",
        "module a;\nsys _s { let _a = [1_u8; 1.5]; }\nschedule Update { _s }\n",
    ] {
        let errs = analyze_with_warnings(&parse(bad), &hs).unwrap_err();
        assert!(
            errs.iter().any(|d| d.code == "E0102"),
            "expected E0102 for `{bad}`, got: {errs:#?}"
        );
    }

    // 4. Constant-expression bounds & multiplication overflows emit E0104 (never wrap to 0)
    for bad in [
        "module a;\nsys _s { let _a = [1_u8; 65536 + 1]; }\nschedule Update { _s }\n",
        "module a;\nstruct Empty {}\nsys _s { let _z = [Empty {}; 65536 * 65536]; }\nschedule Update { _s }\n",
        "module a;\nstruct Empty {}\nconst _Z: [Empty; 0] = [Empty {}; 65536 * 65536];\n",
        "module a;\nsys _s { let _a = [1_u8; 1 << 64]; }\nschedule Update { _s }\n",
    ] {
        let errs = analyze_with_warnings(&parse(bad), &hs).unwrap_err();
        assert!(
            errs.iter().any(|d| d.code == "E0104"),
            "expected E0104 for `{bad}`, got: {errs:#?}"
        );
    }

    // 5. Memoized `checked_type_weight` rejects a 21-level binary struct DAG with E0104 cleanly
    let mut dag_src = String::from("module a;\nstruct D0 {}\n");
    for i in 1..=21 {
        dag_src.push_str(&format!(
            "struct D{i} {{ a: D{prev}, b: D{prev} }}\n",
            prev = i - 1
        ));
    }
    dag_src.push_str("component Root { d: D21 }\n");
    let start = std::time::Instant::now();
    let dag_errs = analyze_with_warnings(&parse(&dag_src), &hs).unwrap_err();
    let elapsed = start.elapsed();
    assert!(
        dag_errs.iter().any(|d| d.code == "E0104"),
        "expected E0104 for D21 DAG, got: {dag_errs:#?}"
    );
    assert!(
        elapsed.as_millis() < 2500,
        "D21 DAG check took too long: {elapsed:?}"
    );

    let mut dag_u64_src = String::from("module a;\nstruct D0 { x: u64 }\n");
    for i in 1..=21 {
        dag_u64_src.push_str(&format!(
            "struct D{i} {{ a: D{prev}, b: D{prev} }}\n",
            prev = i - 1
        ));
    }
    dag_u64_src.push_str("component Root { d: D21 }\n");
    let start_u64 = std::time::Instant::now();
    let dag_u64_errs = analyze_with_warnings(&parse(&dag_u64_src), &hs).unwrap_err();
    let elapsed_u64 = start_u64.elapsed();
    assert!(
        dag_u64_errs.iter().any(|d| d.code == "E0104"),
        "expected E0104 for D21 u64 DAG, got: {dag_u64_errs:#?}"
    );
    assert!(
        elapsed_u64.as_millis() < 1000,
        "D21 u64 DAG check took too long: {elapsed_u64:?}"
    );
}
