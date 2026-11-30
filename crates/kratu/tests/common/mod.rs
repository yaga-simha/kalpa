#![forbid(unsafe_code)]
#![allow(dead_code, unused_macros)]
//! Shared test harness, canonical showcase scripts, and fluent MIR builders
//! for the `kratu` integration test suite.
//!
//! # Intent
//!
//! Provide one single-source-of-truth test harness (`standard_host_schema`,
//! `CUBE_SANDBOX_SCRIPT`, `COMBAT_ARENA_SCRIPT`, `HOLOGRAM_FIELD_SCRIPT`,
//! safe `CmdBufCapture`/`LogCapture`, CLIF auditors, and fluent MIR builders) shared across
//! all four `kratu` integration test binaries without duplicating schema boilerplate or
//! introducing `unsafe` code.
//!
//! # How It Delivers
//!
//! ```text
//!  .kratu source ──▶ [frontend_blueprints.rs] ──▶ MirModule ──▶ [jit_codegen.rs] ──▶ CLIF + Machine Code
//!                         │  parse (lossless CST)           │        │  cranelift-jit codegen
//!                         │  sema (types, POD, ECS rules)   │        │  zero-trap & zero-libc CLIF audit
//!                         │  4 ECS MIR optimization passes  │        │  < 15 ms compile latency budget
//!                         │                                 ▼
//!                         │                       [transpile_blueprints.rs] ──▶ Standalone Bevy 0.20.1 Rust
//!                         │
//!                         └─────────────── [e2e_pipeline.rs] ──────────┘
//!                                  full parse -> analyze -> compile_jit
//! ```
//!
//! # Constraints & Order of Operations
//!
//! - **Zero `unsafe` & zero `bevy*`:** Per `crates/kratu/GEMINI.md`, the entire `kratu` crate
//!   and its test harness keep `#![forbid(unsafe_code)]` and zero Bevy dependencies.
//! - **MIR query sync invariant:** `SystemBuilder` and `verify_query_sync` enforce that
//!   `MirSystem::queries[q.query_idx]` stays identical to embedded `MirStmt::QueryChain` /
//!   `MirExpr::QueryExpr` nodes before `compile_jit_with_clif` runs.
//! - **CLIF audit order:** `compile_clean_clif` compiles via `compile_jit_with_clif` and
//!   runs `assert_clif_clean` (zero `trap`/`trapz`/`trapnz`, zero `libc` libcalls) before
//!   returning CLIF IR to any test.
//!
//! # Outcomes
//!
//! Keeps host schemas, showcase scripts, and wire-framing assertions synchronized across the
//! frontend, JIT, transpiler, and end-to-end test suites.
//!
//! # Examples
//!
//! Adding a new test in any integration binary:
//!
//! ```rust,ignore
//! // 1. Syntax / sema / layout / MIR passes -> `frontend_blueprints.rs`:
//! let mir = assert_compiles_clean!(src);
//!
//! // 2. Cranelift IR / JIT invariants -> `jit_codegen.rs`:
//! let mir = MirModuleBuilder::new("test::my_case")
//!     .system(SystemBuilder::new("s").stmt(let_val("x", lit(MirConst::F32(1.0)))))
//!     .build();
//! let (compiled, clif, elapsed_ms) = compile_clean_clif(&mir);
//! assert_clif_has!(clif_fn_section(&clif, "s"), "f32const", "expected float constant");
//!
//! // 3. End-to-end script compilation -> `e2e_pipeline.rs`:
//! let (compiled, clif) = run_full_pipeline("my_label", src);
//! ```

use std::sync::OnceLock;
use std::time::Instant;

use kalpa_abi::{
    COMP_FLAG_DENSE, COMP_FLAG_SPARSE, CmdHeader, CmdOpcode, CmdWriter, KALPA_HOST_API_SLOT_COUNT,
    KalpaCmd, KalpaHostApi, KalpaResult,
};
use kratu::jit::{
    CompiledKratuModule, HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, JIT_STACK_LOG_CAP,
    compile_jit_with_clif,
};
use kratu::mir::{
    AssignOp, BinOp, GlobalTransformMethodKind, HostFieldSchema, HostFnSig, HostSchema,
    HostTypeSchema, IntrinsicKind, MirComponent, MirConst, MirEvent, MirExpr, MirField,
    MirHelperFn, MirLValue, MirModule, MirObserver, MirObserverKind, MirOncePhase, MirQueryAccess,
    MirQueryChain, MirQueryTerm, MirResParam, MirResource, MirScheduleEntry, MirSink, MirSpawn,
    MirSpawnComp, MirState, MirStmt, MirSystem, MirType, compute_schema_hash,
};
use kratu::sema::analyze_with_warnings;
use kratu::{Diagnostic, parse};

// ============================================================================
// Section 1: Assertion Macros
// ============================================================================

/// Asserts that `diags` contains at least one [`Diagnostic`] with `code`.
macro_rules! assert_has_diag_code {
    ($diags:expr, $code:expr $(,)?) => {{
        let diags = &$diags;
        assert!(diags.iter().any(|d| d.code == $code), "expected `{}` in:\n{diags:#?}", $code);
    }};
    ($diags:expr, $code:expr, $($arg:tt)+) => {{
        let diags = &$diags;
        assert!(
            diags.iter().any(|d| d.code == $code),
            "expected `{}` ({}):\n{diags:#?}",
            $code,
            format_args!($($arg)+)
        );
    }};
}

/// Asserts that `diags` contains every diagnostic code listed in `codes`.
macro_rules! assert_has_all_diag_codes {
    ($diags:expr, $codes:expr $(,)?) => {{
        let diags = &$diags;
        for code in $codes {
            assert!(
                diags.iter().any(|d| d.code == code),
                "missing expected diagnostic `{code}` in:\n{diags:#?}"
            );
        }
    }};
}

/// Parses and analyzes a Kratu script against [`standard_host_schema`],
/// asserting zero parse errors, zero sema errors, zero warnings, and MIR query sync.
macro_rules! assert_compiles_clean {
    ($src:expr $(,)?) => {{ $crate::common::compile_clean($src) }};
}

/// Asserts that a CLIF text section contains `needle`, printing the section on failure.
macro_rules! assert_clif_has {
    ($clif:expr, $needle:expr, $msg:expr $(,)?) => {{
        let (clif, needle) = ($clif, $needle);
        assert!(
            clif.contains(needle),
            "{} (expected `{needle}`):\n{clif}",
            $msg
        );
    }};
}

#[allow(unused_imports)]
pub(crate) use {
    assert_clif_has, assert_compiles_clean, assert_has_all_diag_codes, assert_has_diag_code,
};

// ============================================================================
// Section 2: Canonical Showcase Scripts (Single Source of Truth)
// ============================================================================

/// **Cube Sandbox (`sandbox::cube`):**
/// `@meta`, `require(Transform)`, nested `spawn { children [...] }`, `spawn_batch(0..12)`,
/// hot/cold `SurfaceParams` vs. `SurfaceAssets`, `@par`, `.probe`, `debug::gizmo_sphere`,
/// `assert!`, and `OncePost`.
pub(crate) const CUBE_SANDBOX_SCRIPT: &str = r##"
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

/// **Combat Arena (`demo::arena`):**
/// `state`/`substate`, `@sparse`, `relation`, `entity event`, `message`, `fsm`
/// desugaring, lifecycle observers (`on add`/`on remove`), lazy `.entity(target)`,
/// and `OnEnter` / `when in_state`.
pub(crate) const COMBAT_ARENA_SCRIPT: &str = r##"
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

/// **Procedural Hologram Field (`demo::hologram_field`):**
/// Direct-linked `extern fn noise::fbm3`, `ShaderUniforms` array indexing,
/// `InputSnapshot` toggle, `OncePre` (`once(pre)`), and `extern sys` ordering.
pub(crate) const HOLOGRAM_FIELD_SCRIPT: &str = r##"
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

// ============================================================================
// Section 3: Reusable HostSchema Builder & Standard Kalpa/Bevy Host Schema
// ============================================================================

/// Fluent builder for a single host-provided [`HostTypeSchema`].
pub(crate) struct HostTypeBuilder(HostTypeSchema);

impl HostTypeBuilder {
    /// Creates a mutable host type schema with zeroed `default_bytes`.
    pub(crate) fn new(name: &str, schema_hash: u64, size: u32, align: u32) -> Self {
        Self(HostTypeSchema {
            name: name.into(),
            schema_hash,
            size,
            align,
            readonly: false,
            fields: Vec::new(),
            default_bytes: vec![0; size as usize],
            ..HostTypeSchema::default()
        })
    }

    /// Marks the type (and subsequently added fields) read-only.
    pub(crate) fn readonly(mut self) -> Self {
        self.0.readonly = true;
        self
    }

    /// Appends a field using `ty.layout()` for `(size, align)`.
    pub(crate) fn field(self, name: &str, ty: MirType, offset: u32) -> Self {
        let (_, align) = ty.layout();
        self.field_aligned(name, ty, offset, align)
    }

    /// Appends a field with an explicit ABI alignment override (e.g. `4` for `[f32; 4]` in `kalpa_sync`).
    pub(crate) fn field_aligned(
        mut self,
        name: &str,
        ty: MirType,
        offset: u32,
        align: u32,
    ) -> Self {
        let (size, _) = ty.layout();
        self.0.fields.push(HostFieldSchema {
            name: name.into(),
            ty,
            offset,
            size,
            align,
            readonly: self.0.readonly,
        });
        self
    }

    /// Writes a slice of little-endian `f32` values into `default_bytes` starting at `offset`.
    pub(crate) fn default_f32s(mut self, offset: usize, vals: &[f32]) -> Self {
        for (i, &v) in vals.iter().enumerate() {
            self.0.default_bytes[offset + i * 4..offset + (i + 1) * 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        self
    }

    /// Writes a single byte into `default_bytes` at `offset`.
    pub(crate) fn default_u8(mut self, offset: usize, value: u8) -> Self {
        self.0.default_bytes[offset] = value;
        self
    }

    /// Finalizes the [`HostTypeSchema`].
    pub(crate) fn build(self) -> HostTypeSchema {
        self.0
    }
}

/// Canonical Bevy/Kalpa [`HostSchema`] cached once per test process via [`OnceLock`].
pub(crate) fn standard_host_schema() -> &'static HostSchema {
    static SCHEMA: OnceLock<HostSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| HostSchema {
        components: vec![
            // Transform::IDENTITY: rotation.w=1.0 (@28), scale=[1,1,1] (@32..44)
            HostTypeBuilder::new("Transform", 1, 48, 16)
                .field("translation", MirType::Vec3, 0)
                .field("rotation", MirType::Quat, 16)
                .field("scale", MirType::Vec3, 32)
                .default_f32s(28, &[1.0, 1.0, 1.0, 1.0])
                .build(),
            HostTypeBuilder::new("GlobalTransform", 2, 64, 16)
                .readonly()
                .build(),
            // SurfaceParams::default(): base_color=[1,1,1,1], roughness=0.5
            HostTypeBuilder::new("SurfaceParams", 3, 48, 4)
                .field("base_color", MirType::Vec4, 0)
                .field("emissive", MirType::Vec4, 16)
                .field("metallic", MirType::F32, 32)
                .field("roughness", MirType::F32, 36)
                .field("unlit", MirType::U8, 40)
                .field("alpha_mode", MirType::U8, 41)
                .field("cull_mode", MirType::U8, 42)
                .field("shader_defs", MirType::U32, 44)
                .default_f32s(0, &[1.0, 1.0, 1.0, 1.0])
                .default_f32s(36, &[0.5])
                .build(),
            HostTypeBuilder::new("ShaderUniforms", 4, 128, 4)
                .field_aligned("params", arr_ty(MirType::Vec4, 8), 0, 4)
                .build(),
            HostTypeBuilder::new("SurfaceAssets", 5, 792, 4)
                .field("vert_shader", MirType::InlineStr(128), 0)
                .field("frag_shader", MirType::InlineStr(128), 132)
                .field("tex_paths", arr_ty(MirType::InlineStr(128), 4), 264)
                .build(),
            HostTypeBuilder::new("MeshSource", 6, 152, 4)
                .field("kind", MirType::U8, 0)
                .field_aligned("dims", MirType::Vec4, 4, 4)
                .field("path", MirType::InlineStr(128), 20)
                .build(),
            HostTypeBuilder::new("LightParams", 7, 28, 4)
                .field_aligned("color", MirType::Vec4, 0, 4)
                .field("intensity", MirType::F32, 16)
                .field("range", MirType::F32, 20)
                .field("shadows_enabled", MirType::U8, 24)
                .field("kind", MirType::U8, 25)
                .default_f32s(0, &[1.0, 1.0, 1.0, 1.0, 1000.0, 20.0])
                .default_u8(24, 1)
                .build(),
            HostTypeBuilder::new("EntityName", 8, 68, 4)
                .field("value", MirType::InlineStr(64), 0)
                .build(),
            HostTypeBuilder::new("DespawnOnExit", 9, 8, 4)
                .field("state", MirType::U32, 0)
                .field("variant", MirType::U32, 4)
                .build(),
            HostTypeBuilder::new("ChildOf", 10, 8, 8)
                .readonly()
                .field("parent", MirType::Entity, 0)
                .build(),
        ],
        resources: vec![
            HostTypeBuilder::new("FrameTime", 11, 24, 8)
                .readonly()
                .field("dt", MirType::F32, 0)
                .field("fixed_dt", MirType::F32, 4)
                .field("elapsed", MirType::F64, 8)
                .field("frame", MirType::U64, 16)
                .build(),
            HostTypeBuilder::new("InputSnapshot", 12, 96, 8)
                .readonly()
                .field("cursor_pos", MirType::Vec2, 72)
                .field("cursor_delta", MirType::Vec2, 80)
                .field("scroll_delta", MirType::Vec2, 88)
                .build(),
        ],
        events: Vec::new(),
        messages: vec![
            HostTypeBuilder::new("AppExit", 13, 1, 1)
                .field("code", MirType::U8, 0)
                .build(),
        ],
        extern_fns: vec![
            HostFnSig {
                path: "math::quat_from_euler".into(),
                symbol: HOST_QUAT_FROM_EULER_SYM.into(),
                params: vec![MirType::Vec3],
                ret: MirType::Quat,
                ..HostFnSig::default()
            },
            HostFnSig {
                path: "noise::fbm3".into(),
                symbol: "noise_fbm3".into(),
                params: vec![MirType::Vec3, MirType::U32],
                ret: MirType::F32,
                ..HostFnSig::default()
            },
        ],
        extern_systems: vec!["host::sync_bounds".into()],
        extern_sets: Vec::new(),
        structs: Vec::new(),
        disabled_catalog: Vec::new(),
    })
}

// ============================================================================
// Section 4: Host Leaf Symbols & Safe ABI / CmdBuf / Log-Capture Harness
// ============================================================================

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

/// Direct-linked pure leaf symbol table passed to `compile_jit` (never links `libc`).
pub(crate) struct HostSymTable(Vec<(&'static str, *const u8)>);

impl HostSymTable {
    /// Standard leaves: `host_sinf`, `host_cosf`, `host_quat_from_euler`, `noise_fbm3`.
    pub(crate) fn standard() -> Self {
        Self(vec![
            (HOST_SINF_SYM, stub_sinf as *const u8),
            (HOST_COSF_SYM, stub_cosf as *const u8),
            (HOST_QUAT_FROM_EULER_SYM, stub_quat_from_euler as *const u8),
            ("noise_fbm3", stub_fbm3 as *const u8),
        ])
    }

    /// Registers an additional test-local `extern "C"` leaf symbol.
    pub(crate) fn with(mut self, name: &'static str, ptr: *const u8) -> Self {
        self.0.push((name, ptr));
        self
    }

    /// Borrows the slice expected by `compile_jit` / `compile_jit_with_clif`.
    pub(crate) fn as_slice(&self) -> &[(&'static str, *const u8)] {
        &self.0
    }
}

/// Frozen `kalpa_abi::KalpaHostApi` byte size (`112 B`).
pub(crate) const HOST_API_BYTE_SIZE: usize = core::mem::size_of::<KalpaHostApi>();
/// Frozen `kalpa_abi::KalpaHostApi` function-table slot count (`13`).
pub(crate) const HOST_API_SLOT_COUNT: usize = KALPA_HOST_API_SLOT_COUNT;

/// 16-byte-aligned backing slab for safe `CmdBuf` capture in tests.
#[repr(align(16))]
struct AlignedSlab<const N: usize>([u8; N]);

/// Decoded 16-byte `CmdHeader` record extracted by [`CmdBufCapture::decode_headers`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodedCmdRecord {
    /// 16-byte-aligned byte offset inside the captured `CmdBuf` slab.
    pub(crate) offset: usize,
    /// Decoded `kalpa_abi::CmdOpcode`.
    pub(crate) opcode: CmdOpcode,
    /// `CmdHeader.flags` byte (`ENTITY_REF_*` or `0`).
    pub(crate) flags: u8,
    /// Unpadded payload byte length stored in `CmdHeader.payload_len`.
    pub(crate) payload_len: u32,
}

/// Safe (`#![forbid(unsafe_code)]`) `CmdBuf` capture & 16 B framing verifier built on `kalpa_abi::CmdWriter`.
pub(crate) struct CmdBufCapture<const N: usize = 1024> {
    slab: AlignedSlab<N>,
    written: usize,
}

impl<const N: usize> CmdBufCapture<N> {
    /// Creates an empty zeroed `CmdBufCapture` slab.
    pub(crate) fn new() -> Self {
        Self {
            slab: AlignedSlab([0u8; N]),
            written: 0,
        }
    }

    /// Encodes `cmds` sequentially through `kalpa_abi::CmdWriter`.
    pub(crate) fn record_all(&mut self, cmds: &[KalpaCmd<'_>]) -> Result<(), KalpaResult> {
        let mut writer = CmdWriter::new(&mut self.slab.0[self.written..])?;
        for &cmd in cmds {
            writer.write(cmd)?;
        }
        self.written += writer.cursor();
        Ok(())
    }

    /// Total written bytes (always a multiple of 16).
    pub(crate) const fn written_len(&self) -> usize {
        self.written
    }

    /// Walks all captured 16 B-aligned `CmdHeader` records and verifies exact framing.
    pub(crate) fn decode_headers(&self) -> Vec<DecodedCmdRecord> {
        let bytes = &self.slab.0[..self.written];
        assert!(
            bytes.len().is_multiple_of(16),
            "unaligned CmdBuf length {}",
            bytes.len()
        );
        let (mut out, mut off) = (Vec::new(), 0);
        while off < bytes.len() {
            assert!(off.is_multiple_of(16), "unaligned record offset {off}");
            assert!(
                off + core::mem::size_of::<CmdHeader>() <= bytes.len(),
                "truncated header"
            );
            let opcode = CmdOpcode::from_u8(bytes[off])
                .unwrap_or_else(|| panic!("invalid CmdOpcode {} at {off}", bytes[off]));
            let flags = bytes[off + 1];
            let payload_len =
                u32::from_ne_bytes(bytes[off + 4..off + 8].try_into().expect("4 bytes"));
            out.push(DecodedCmdRecord {
                offset: off,
                opcode,
                flags,
                payload_len,
            });
            off += 16 + ((payload_len as usize + 15) & !15);
        }
        assert_eq!(off, bytes.len(), "CmdBuf cursor drift");
        out
    }
}

/// Safe bounded log sink mirroring JIT's zero-heap `JIT_STACK_LOG_CAP` (`512 B`) UTF-8 truncation.
#[derive(Default)]
pub(crate) struct LogCapture(Vec<(u8, String)>);

impl LogCapture {
    /// Creates an empty log capture buffer.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Appends a log message truncated cleanly on a UTF-8 char boundary `<= JIT_STACK_LOG_CAP`.
    pub(crate) fn push(&mut self, level: u8, msg: &str) {
        let mut end = msg.len().min(JIT_STACK_LOG_CAP);
        while end > 0 && !msg.is_char_boundary(end) {
            end -= 1;
        }
        self.0.push((level, msg[..end].to_owned()));
    }

    /// Returns all captured `(level, truncated_utf8_message)` entries.
    pub(crate) fn entries(&self) -> &[(u8, String)] {
        &self.0
    }
}

// ============================================================================
// Section 5: Pipeline Helpers, Query-Sync Verification, and CLIF Audit
// ============================================================================

/// Parses and analyzes `src` against [`standard_host_schema`], asserting zero
/// errors, zero warnings, and MIR query-list sync.
pub(crate) fn compile_clean(src: &str) -> MirModule {
    let (mir, warnings) = analyze_ok_with_warnings(src);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:#?}");
    mir
}

/// Parses and analyzes `src` against [`standard_host_schema`], asserting zero
/// parse/sema errors and MIR query sync while returning warnings.
pub(crate) fn analyze_ok_with_warnings(src: &str) -> (MirModule, Vec<Diagnostic>) {
    let parsed = parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse errors: {:#?}",
        parsed.diagnostics
    );
    let (mir, warnings) = analyze_with_warnings(&parsed, standard_host_schema())
        .unwrap_or_else(|e| panic!("unexpected sema errors: {e:#?}"));
    verify_query_sync(&mir);
    (mir, warnings)
}

/// Asserts semantic failure against [`standard_host_schema`] and returns diagnostics.
pub(crate) fn analyze_err(src: &str) -> Vec<Diagnostic> {
    analyze_with_warnings(&parse(src), standard_host_schema()).unwrap_err()
}

/// Asserts semantic failure against an empty [`HostSchema::default`].
pub(crate) fn analyze_err_no_host(src: &str) -> Vec<Diagnostic> {
    analyze_with_warnings(&parse(src), &HostSchema::default()).unwrap_err()
}

/// Compiles a `MirModule` with [`HostSymTable::standard`], audits CLIF cleanliness,
/// and returns `(CompiledKratuModule, clif_ir, elapsed_ms)`.
pub(crate) fn compile_clean_clif(mir: &MirModule) -> (CompiledKratuModule, String, f64) {
    let syms = HostSymTable::standard();
    let t0 = Instant::now();
    let (compiled, clif) = compile_jit_with_clif(mir, syms.as_slice()).expect("JIT compile");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_clif_clean(&clif);
    (compiled, clif, elapsed_ms)
}

/// Runs the full `parse -> analyze -> verify_query_sync -> compile_jit_with_clif`
/// pipeline, printing per-step timings and auditing zero-trap/zero-libc CLIF.
pub(crate) fn run_full_pipeline(label: &str, src: &str) -> (CompiledKratuModule, String) {
    let t_parse = Instant::now();
    let parsed = parse(src);
    let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
    assert!(
        parsed.diagnostics.is_empty(),
        "{label}: parse errors: {:#?}",
        parsed.diagnostics
    );

    let t_analyze = Instant::now();
    let (mir, warnings) = analyze_with_warnings(&parsed, standard_host_schema())
        .unwrap_or_else(|e| panic!("{label}: sema errors: {e:#?}"));
    let analyze_ms = t_analyze.elapsed().as_secs_f64() * 1000.0;
    assert!(
        warnings
            .iter()
            .all(|w| label == "combat_arena" && w.code == "W0105"),
        "{label}: warnings: {warnings:#?}"
    );
    verify_query_sync(&mir);

    let (compiled, clif, jit_ms) = compile_clean_clif(&mir);
    let total_ms = parse_ms + analyze_ms + jit_ms;
    println!(
        "[{label}] parse={parse_ms:.3} ms, analyze={analyze_ms:.3} ms, compile_jit={jit_ms:.3} ms, total={total_ms:.3} ms"
    );
    (compiled, clif)
}

/// Audits Cranelift CLIF for zero trap instructions and zero `libc` libcalls.
pub(crate) fn assert_clif_clean(clif: &str) {
    const FORBIDDEN_LIBCALLS: &[&str] = &[
        "memcpy", "memset", "memmove", "fmaf", "ceilf", "floorf", "truncf", "nearestf", "fmodf",
    ];
    for line in clif.lines() {
        let trimmed = line.trim();
        assert!(
            !trimmed.contains(" trap ")
                && !trimmed.starts_with("trap ")
                && !trimmed.contains("trapz")
                && !trimmed.contains("trapnz"),
            "forbidden trap instruction in CLIF:\n{trimmed}"
        );
        for libcall in FORBIDDEN_LIBCALLS {
            assert!(
                !trimmed.contains(libcall),
                "forbidden libc/libcall `{libcall}` in CLIF:\n{trimmed}"
            );
        }
    }
}

/// Extracts the CLIF IR text for a single function (`; fn <fn_name>`).
pub(crate) fn clif_fn_section<'a>(clif: &'a str, fn_name: &str) -> &'a str {
    let header = format!("; fn {fn_name}");
    clif.split(&header)
        .nth(1)
        .unwrap_or_else(|| panic!("missing CLIF section `{header}`"))
        .split("; fn ")
        .next()
        .expect("split yields at least one item")
}

/// Verifies every embedded `MirStmt::QueryChain` and `MirExpr::QueryExpr` in every
/// system/observer body stays identical to `queries[q.query_idx]`.
pub(crate) fn verify_query_sync(mir: &MirModule) {
    for sys in &mir.systems {
        check_stmts_query_sync(&sys.body, &sys.queries);
    }
    for obs in &mir.observers {
        check_stmts_query_sync(&obs.body, &obs.queries);
    }
}

fn check_stmts_query_sync(stmts: &[MirStmt], queries: &[MirQueryChain]) {
    for stmt in stmts {
        match stmt {
            MirStmt::QueryChain(q) => check_chain_sync(q, queries),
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
                for (_, body) in arms {
                    check_stmts_query_sync(body, queries);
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

fn check_chain_sync(q: &MirQueryChain, queries: &[MirQueryChain]) {
    assert_eq!(
        &queries[q.query_idx as usize], q,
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

fn check_expr_query_sync(expr: &MirExpr, queries: &[MirQueryChain]) {
    match expr {
        MirExpr::QueryExpr(q) => check_chain_sync(q, queries),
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
            for (_, body, tail) in arms {
                check_stmts_query_sync(body, queries);
                if let Some(v) = tail {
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

// ============================================================================
// Section 6: Compact Type-Inferred MIR Expression & Fixture Builders
// ============================================================================

/// Builds a non-padding [`MirField`] using `ty.layout()`, `type_hash()`, and ABI tag.
pub(crate) fn mir_field(name: &str, ty: MirType, offset: u32) -> MirField {
    let (size, align) = ty.layout();
    MirField {
        name: name.into(),
        type_hash: ty.type_hash(),
        type_tag: ty.abi_field_tag().unwrap_or(0),
        ty,
        offset,
        size,
        align,
        is_padding: false,
    }
}

/// Constructs a `MirType::Struct` descriptor from pre-solved layout fields.
pub(crate) fn struct_ty(name: &str, size: u32, align: u32, fields: Vec<MirField>) -> MirType {
    MirType::Struct {
        name: name.into(),
        size,
        align,
        fields,
    }
}

/// Constructs a `MirType::Enum` from `(variant_name, discriminant)` pairs.
pub(crate) fn enum_ty(name: &str, variants: &[(&str, u8)]) -> MirType {
    MirType::Enum {
        name: name.into(),
        variants: variants.iter().map(|&(v, d)| (v.into(), d)).collect(),
    }
}

/// Wraps `inner` in `MirType::Option`.
pub(crate) fn opt_ty(inner: MirType) -> MirType {
    MirType::Option(Box::new(inner))
}

/// Wraps `elem` in a fixed-length `MirType::Array`.
pub(crate) fn arr_ty(elem: MirType, len: u32) -> MirType {
    MirType::Array(Box::new(elem), len)
}

/// Shorthand for `MirExpr::Literal`.
pub(crate) fn lit(c: MirConst) -> MirExpr {
    MirExpr::Literal(c)
}

/// Shorthand for `MirExpr::Local`.
pub(crate) fn local(name: &str, ty: MirType) -> MirExpr {
    MirExpr::Local {
        name: name.into(),
        ty,
    }
}

/// Shorthand for `MirLValue::Local`.
pub(crate) fn lv_local(name: &str, ty: MirType) -> MirLValue {
    MirLValue::Local {
        name: name.into(),
        ty,
    }
}

/// Immutable `let name: ty = expr;` inferring `ty` directly from `expr.ty()`.
pub(crate) fn let_val(name: &str, expr: MirExpr) -> MirStmt {
    let ty = expr.ty();
    MirStmt::Let {
        name: name.into(),
        ty,
        mutable: false,
        expr,
    }
}

/// Mutable `let mut name: ty = expr;` inferring `ty` directly from `expr.ty()`.
pub(crate) fn let_mut(name: &str, expr: MirExpr) -> MirStmt {
    let ty = expr.ty();
    MirStmt::Let {
        name: name.into(),
        ty,
        mutable: true,
        expr,
    }
}

/// Explicit-typed `let name: ty = expr;` (needed for e.g. `InlineStr(cap)` widening).
pub(crate) fn let_typed(name: &str, ty: MirType, expr: MirExpr) -> MirStmt {
    MirStmt::Let {
        name: name.into(),
        ty,
        mutable: false,
        expr,
    }
}

/// Shorthand for `MirStmt::Assign`.
pub(crate) fn assign(target: MirLValue, op: AssignOp, expr: MirExpr) -> MirStmt {
    MirStmt::Assign { target, op, expr }
}

/// Shorthand for `MirExpr::Binary`.
pub(crate) fn bin(op: BinOp, lhs: MirExpr, rhs: MirExpr, ty: MirType) -> MirExpr {
    MirExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
        ty,
    }
}

/// Type-inferred `expr as to` cast (`from` comes from `expr.ty()`).
pub(crate) fn cast(expr: MirExpr, to: MirType) -> MirExpr {
    let from = expr.ty();
    MirExpr::Cast {
        expr: Box::new(expr),
        from,
        to,
    }
}

/// Shorthand for `MirExpr::Field`.
pub(crate) fn field_get(base: MirExpr, offset: u32, ty: MirType) -> MirExpr {
    MirExpr::Field {
        base: Box::new(base),
        offset,
        ty,
    }
}

/// Shorthand for `MirExpr::MathIntrinsic`.
pub(crate) fn intrinsic(kind: IntrinsicKind, args: Vec<MirExpr>, ty: MirType) -> MirExpr {
    MirExpr::MathIntrinsic { kind, args, ty }
}

/// Shorthand for a repeat-array `MirExpr::ConstructArray` (`[elem; len]`).
pub(crate) fn arr_repeat(elem: MirExpr, len: u32) -> MirExpr {
    let elem_ty = elem.ty();
    MirExpr::ConstructArray {
        elem_ty,
        elems: vec![elem],
        repeat: Some(len),
    }
}

/// Shorthand for `MirExpr::OptionSome` inferring `inner_ty` from `expr.ty()`.
pub(crate) fn opt_some(expr: MirExpr) -> MirExpr {
    let inner_ty = expr.ty();
    MirExpr::OptionSome {
        expr: Box::new(expr),
        inner_ty,
    }
}

/// Shorthand for `MirExpr::GlobalTransformMethod`.
pub(crate) fn gt_method(expr: MirExpr, kind: GlobalTransformMethodKind) -> MirExpr {
    MirExpr::GlobalTransformMethod {
        expr: Box::new(expr),
        kind,
    }
}

/// Shorthand for `MirStmt::Log`.
pub(crate) fn log_stmt(level: u32, fmt: &str, args: Vec<MirExpr>) -> MirStmt {
    MirStmt::Log {
        level: level as u8,
        fmt: fmt.into(),
        args,
    }
}

/// Shorthand for `MirExpr::QueryColRead`.
pub(crate) fn query_col_read(
    query_idx: u32,
    term_idx: u32,
    col_idx: u32,
    is_opt: bool,
    sparse: bool,
    ty: MirType,
) -> MirExpr {
    MirExpr::QueryColRead {
        query_idx,
        term_idx,
        col_idx,
        is_opt,
        sparse,
        ty,
    }
}

/// Shorthand for `MirLValue::QueryCol`.
pub(crate) fn query_col_lv(
    query_idx: u32,
    term_idx: u32,
    col_idx: u32,
    is_opt: bool,
    sparse: bool,
    ty: MirType,
) -> MirLValue {
    MirLValue::QueryCol {
        query_idx,
        term_idx,
        col_idx,
        is_opt,
        sparse,
        ty,
    }
}

/// Shorthand for a zero-sized tag [`MirSpawnComp`].
pub(crate) fn spawn_tag(comp_name: &str) -> MirSpawnComp {
    MirSpawnComp {
        comp_name: comp_name.into(),
        is_extern: false,
        size: 0,
        align: 1,
        default_bytes: Vec::new(),
        field_writes: Vec::new(),
    }
}

/// Fluent builder for [`MirSpawn`] trees (including nested `children` & `TempSlot`).
pub(crate) struct SpawnBuilder(MirSpawn);

impl SpawnBuilder {
    pub(crate) fn new() -> Self {
        Self(MirSpawn {
            comps: Vec::new(),
            observers: Vec::new(),
            children: Vec::new(),
            temp_slot: None,
        })
    }

    /// Adds a component initializer with zeroed `default_bytes` of `size` bytes.
    pub(crate) fn comp(
        mut self,
        comp_name: &str,
        is_extern: bool,
        size: u32,
        align: u32,
        field_writes: Vec<(u32, MirExpr)>,
    ) -> Self {
        self.0.comps.push(MirSpawnComp {
            comp_name: comp_name.into(),
            is_extern,
            size,
            align,
            default_bytes: vec![0; size as usize],
            field_writes,
        });
        self
    }

    /// Adds a zero-sized tag component.
    pub(crate) fn tag(mut self, comp_name: &str) -> Self {
        self.0.comps.push(spawn_tag(comp_name));
        self
    }

    /// Attaches a child entity (`ChildOf` linked via parent `TempSlot`).
    pub(crate) fn child(mut self, child: SpawnBuilder) -> Self {
        self.0.children.push(child.0);
        self
    }

    /// Assigns the explicit 1-based `TempSlot` index.
    pub(crate) fn temp_slot(mut self, slot: u32) -> Self {
        self.0.temp_slot = Some(slot);
        self
    }

    pub(crate) fn build(self) -> MirSpawn {
        self.0
    }
}

/// Fluent builder for [`MirQueryChain`], auto-assigning `term_idx` and `col_idx`.
pub(crate) struct QueryBuilder {
    chain: MirQueryChain,
    next_term: u32,
    next_col: u32,
}

impl QueryBuilder {
    /// Creates an ECS `query(...)` builder defaulting to [`MirSink::Count`].
    pub(crate) fn new() -> Self {
        Self {
            chain: MirQueryChain {
                query_idx: 0,
                is_message: false,
                terms: Vec::new(),
                named_target: None,
                entity_target: None,
                relation_target: None,
                filter: None,
                probe_label: None,
                parallel: false,
                needs_param_set: false,
                sink: MirSink::Count,
                bind_result: None,
            },
            next_term: 0,
            next_col: 0,
        }
    }

    /// Creates a `messages<M>()` (`QUERY_KIND_MESSAGE`) builder.
    pub(crate) fn message(comp_name: &str, binding: &str, ty: MirType) -> Self {
        let mut qb = Self::new();
        qb.chain.is_message = true;
        qb.term(Some(binding), comp_name, MirQueryAccess::Read, ty)
    }

    /// Appends a local dense term.
    pub(crate) fn term(
        self,
        binding: Option<&str>,
        comp_name: &str,
        access: MirQueryAccess,
        ty: MirType,
    ) -> Self {
        self.push_term(binding, comp_name, false, access, ty, false, false)
    }

    /// Appends an `extern` component term.
    pub(crate) fn extern_term(
        self,
        binding: Option<&str>,
        comp_name: &str,
        access: MirQueryAccess,
        ty: MirType,
    ) -> Self {
        self.push_term(binding, comp_name, true, access, ty, false, false)
    }

    /// Appends a `@sparse` component term.
    pub(crate) fn sparse_term(
        self,
        binding: Option<&str>,
        comp_name: &str,
        access: MirQueryAccess,
        ty: MirType,
    ) -> Self {
        self.push_term(binding, comp_name, false, access, ty, true, false)
    }

    /// Appends a lazy-mutable (`.entity(target)` Slot 5) term.
    pub(crate) fn lazy_mut_term(
        self,
        binding: Option<&str>,
        comp_name: &str,
        access: MirQueryAccess,
        ty: MirType,
    ) -> Self {
        self.push_term(binding, comp_name, false, access, ty, false, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_term(
        mut self,
        binding: Option<&str>,
        comp_name: &str,
        is_extern: bool,
        access: MirQueryAccess,
        ty: MirType,
        sparse: bool,
        lazy_mut: bool,
    ) -> Self {
        let term_idx = (access != MirQueryAccess::Entity).then(|| {
            let i = self.next_term;
            self.next_term += 1;
            i
        });
        let col_idx = (!matches!(
            access,
            MirQueryAccess::Entity | MirQueryAccess::With | MirQueryAccess::Without
        ))
        .then(|| {
            let i = self.next_col;
            self.next_col += 1;
            i
        });
        self.chain.terms.push(MirQueryTerm {
            binding: binding.map(str::to_owned),
            comp_name: comp_name.into(),
            is_extern,
            is_relation: false,
            access,
            ty,
            sparse,
            term_idx,
            col_idx,
            lazy_mut,
        });
        self
    }

    pub(crate) fn named(mut self, target: MirExpr) -> Self {
        self.chain.named_target = Some(target);
        self
    }
    pub(crate) fn entity(mut self, target: MirExpr) -> Self {
        self.chain.entity_target = Some(target);
        self
    }
    pub(crate) fn filter(mut self, pred: MirExpr) -> Self {
        self.chain.filter = Some(pred);
        self
    }
    pub(crate) fn probe(mut self, label: &str) -> Self {
        self.chain.probe_label = Some(label.into());
        self
    }
    pub(crate) fn par(mut self) -> Self {
        self.chain.parallel = true;
        self
    }
    pub(crate) fn bind(mut self, name: &str) -> Self {
        self.chain.bind_result = Some(name.into());
        self
    }
    pub(crate) fn sink(mut self, sink: MirSink) -> Self {
        self.chain.sink = sink;
        self
    }

    pub(crate) fn build(mut self, query_idx: u32) -> MirQueryChain {
        self.chain.query_idx = query_idx;
        self.chain
    }
}

/// Fluent builder for [`MirSystem`], keeping `queries` and `body` synchronized.
pub(crate) struct SystemBuilder(MirSystem);

impl SystemBuilder {
    pub(crate) fn new(name: &str) -> Self {
        Self(MirSystem {
            name: name.into(),
            is_par: false,
            fuel_limit: None,
            params: Vec::new(),
            queries: Vec::new(),
            body: Vec::new(),
        })
    }

    pub(crate) fn par(mut self) -> Self {
        self.0.is_par = true;
        self
    }

    pub(crate) fn res_param(
        mut self,
        name: &str,
        res_name: &str,
        mutable: bool,
        is_extern: bool,
        size: u32,
        align: u32,
    ) -> Self {
        self.0.params.push(MirResParam {
            name: name.into(),
            res_name: res_name.into(),
            mutable,
            is_extern,
            is_opaque: false,
            size,
            align,
            fields: Vec::new(),
        });
        self
    }

    /// Registers `qb` in `self.queries` AND pushes `MirStmt::QueryChain` to `self.body`.
    pub(crate) fn query_stmt(mut self, qb: QueryBuilder) -> Self {
        let q = self.register_query(qb);
        self.0.body.push(MirStmt::QueryChain(Box::new(q)));
        self
    }

    /// Registers `qb` in `self.queries` and returns it for custom placement.
    pub(crate) fn register_query(&mut self, qb: QueryBuilder) -> MirQueryChain {
        let q = qb.build(self.0.queries.len() as u32);
        self.0.queries.push(q.clone());
        q
    }

    pub(crate) fn stmt(mut self, stmt: MirStmt) -> Self {
        self.0.body.push(stmt);
        self
    }

    pub(crate) fn stmts(mut self, stmts: impl IntoIterator<Item = MirStmt>) -> Self {
        self.0.body.extend(stmts);
        self
    }

    pub(crate) fn build(self) -> MirSystem {
        self.0
    }
}

/// Fluent builder for [`MirObserver`].
pub(crate) struct ObserverBuilder(MirObserver);

impl ObserverBuilder {
    pub(crate) fn new(name: &str, kind: MirObserverKind, target_name: &str) -> Self {
        Self(MirObserver {
            name: name.into(),
            is_template: false,
            kind,
            target_name: target_name.into(),
            target_is_extern: false,
            event_binding: None,
            target_binding: None,
            event_ty: MirType::Unit,
            params: Vec::new(),
            queries: Vec::new(),
            fuel_limit: None,
            body: Vec::new(),
        })
    }

    pub(crate) fn event(mut self, binding: &str, ty: MirType) -> Self {
        self.0.event_binding = Some(binding.into());
        self.0.event_ty = ty;
        self
    }

    pub(crate) fn target(mut self, binding: &str) -> Self {
        self.0.target_binding = Some(binding.into());
        self
    }

    pub(crate) fn query_stmt(mut self, qb: QueryBuilder) -> Self {
        let q = qb.build(self.0.queries.len() as u32);
        self.0.queries.push(q.clone());
        self.0.body.push(MirStmt::QueryChain(Box::new(q)));
        self
    }

    pub(crate) fn stmt(mut self, stmt: MirStmt) -> Self {
        self.0.body.push(stmt);
        self
    }

    pub(crate) fn build(self) -> MirObserver {
        self.0
    }
}

/// Fluent builder for [`MirScheduleEntry`].
pub(crate) struct ScheduleBuilder(MirScheduleEntry);

impl ScheduleBuilder {
    pub(crate) fn new(system: &str, schedule: &str) -> Self {
        Self(MirScheduleEntry {
            system: system.into(),
            is_extern_sys: false,
            schedule: schedule.into(),
            set_name: None,
            before_set: None,
            after_set: None,
            schedule_state: None,
            when_state: None,
            when_cond: None,
            once_phase: None,
        })
    }

    pub(crate) fn extern_sys(mut self) -> Self {
        self.0.is_extern_sys = true;
        self
    }
    pub(crate) fn set(mut self, name: &str) -> Self {
        self.0.set_name = Some(name.into());
        self
    }
    pub(crate) fn after(mut self, set: &str) -> Self {
        self.0.after_set = Some(set.into());
        self
    }
    pub(crate) fn schedule_state(mut self, state: &str, variant: u32) -> Self {
        self.0.schedule_state = Some((state.into(), variant));
        self
    }
    pub(crate) fn when_state(mut self, state: &str, variant: u32) -> Self {
        self.0.when_state = Some((state.into(), variant));
        self
    }
    pub(crate) fn once(mut self, phase: MirOncePhase) -> Self {
        self.0.once_phase = Some(phase);
        self
    }

    pub(crate) fn build(self) -> MirScheduleEntry {
        self.0
    }
}

/// Fluent top-level builder for [`MirModule`] fixtures.
pub(crate) struct MirModuleBuilder(MirModule);

impl MirModuleBuilder {
    pub(crate) fn new(name: &str) -> Self {
        Self(MirModule {
            name: name.into(),
            ..MirModule::default()
        })
    }

    /// Adds a local dense component with canonical FNV-1a `schema_hash`.
    pub(crate) fn dense_comp(
        mut self,
        name: &str,
        size: u32,
        align: u32,
        fields: Vec<MirField>,
        default_bytes: Vec<u8>,
        required_comps: &[&str],
    ) -> Self {
        let schema_hash = compute_schema_hash(name, size, align, COMP_FLAG_DENSE, &fields);
        self.0.components.push(MirComponent {
            name: name.into(),
            is_extern: false,
            size,
            align,
            flags: COMP_FLAG_DENSE,
            schema_hash,
            fields,
            default_bytes,
            required_comps: required_comps.iter().map(|&s| s.into()).collect(),
            enum_variants: None,
            tagged_variants: None,
            immutable: false,
        });
        self
    }

    /// Adds a single-field zero-defaulted local dense component (deriving `size`/`align` from `ty`).
    pub(crate) fn scalar_comp(self, name: &str, field_name: &str, ty: MirType) -> Self {
        let (size, align) = ty.layout();
        self.dense_comp(
            name,
            size,
            align,
            vec![mir_field(field_name, ty, 0)],
            vec![0; size as usize],
            &[],
        )
    }

    /// Adds a local `@sparse` component.
    pub(crate) fn sparse_comp(
        mut self,
        name: &str,
        size: u32,
        align: u32,
        fields: Vec<MirField>,
        default_bytes: Vec<u8>,
    ) -> Self {
        let schema_hash = compute_schema_hash(name, size, align, COMP_FLAG_SPARSE, &fields);
        self.0.components.push(MirComponent {
            name: name.into(),
            is_extern: false,
            size,
            align,
            flags: COMP_FLAG_SPARSE,
            schema_hash,
            fields,
            default_bytes,
            required_comps: Vec::new(),
            enum_variants: None,
            tagged_variants: None,
            immutable: false,
        });
        self
    }

    /// Adds a zero-sized local tag component.
    pub(crate) fn tag(self, name: &str) -> Self {
        self.dense_comp(name, 0, 1, Vec::new(), Vec::new(), &[])
    }

    /// Adds an `extern` host component (`schema_hash = 0`).
    pub(crate) fn extern_comp(
        mut self,
        name: &str,
        size: u32,
        align: u32,
        fields: Vec<MirField>,
    ) -> Self {
        self.0.components.push(MirComponent {
            name: name.into(),
            is_extern: true,
            size,
            align,
            flags: COMP_FLAG_DENSE,
            schema_hash: 0,
            fields,
            default_bytes: vec![0; size as usize],
            required_comps: Vec::new(),
            enum_variants: None,
            tagged_variants: None,
            immutable: false,
        });
        self
    }

    /// Adds an `extern` singleton resource (`schema_hash = 0`).
    pub(crate) fn extern_res(mut self, name: &str, size: u32, align: u32, readonly: bool) -> Self {
        self.0.resources.push(MirResource {
            name: name.into(),
            is_extern: true,
            is_opaque: false,
            readonly,
            size,
            align,
            schema_hash: 0,
            fields: Vec::new(),
            default_bytes: vec![0; size as usize],
        });
        self
    }

    /// Adds a local mutable singleton resource.
    pub(crate) fn local_res(
        mut self,
        name: &str,
        size: u32,
        align: u32,
        fields: Vec<MirField>,
        default_bytes: Vec<u8>,
    ) -> Self {
        let schema_hash = compute_schema_hash(name, size, align, COMP_FLAG_DENSE, &fields);
        self.0.resources.push(MirResource {
            name: name.into(),
            is_extern: false,
            is_opaque: false,
            readonly: false,
            size,
            align,
            schema_hash,
            fields,
            default_bytes,
        });
        self
    }

    /// Adds a root `state` declaration.
    pub(crate) fn state(mut self, name: &str, variants: &[&str], default_variant: u32) -> Self {
        self.0.states.push(MirState {
            name: name.into(),
            parent: None,
            variants: variants.iter().map(|&v| v.into()).collect(),
            default_variant,
        });
        self
    }

    /// Adds a `substate` scoped to `parent::parent_variant`.
    pub(crate) fn substate(
        mut self,
        name: &str,
        parent: &str,
        parent_variant: u32,
        variants: &[&str],
        default_variant: u32,
    ) -> Self {
        self.0.states.push(MirState {
            name: name.into(),
            parent: Some((parent.into(), parent_variant)),
            variants: variants.iter().map(|&v| v.into()).collect(),
            default_variant,
        });
        self
    }

    pub(crate) fn relation(mut self, name: &str) -> Self {
        self.0.relations.push(name.into());
        self
    }

    pub(crate) fn event(
        mut self,
        name: &str,
        is_entity_event: bool,
        size: u32,
        align: u32,
        fields: Vec<MirField>,
    ) -> Self {
        let schema_hash = compute_schema_hash(name, size, align, 0, &fields);
        self.0.events.push(MirEvent {
            name: name.into(),
            is_extern: false,
            is_entity_event,
            size,
            align,
            schema_hash,
            fields,
            default_bytes: vec![0; size as usize],
        });
        self
    }

    pub(crate) fn message(
        mut self,
        name: &str,
        size: u32,
        align: u32,
        fields: Vec<MirField>,
    ) -> Self {
        let schema_hash = compute_schema_hash(name, size, align, 0, &fields);
        self.0.messages.push(MirComponent {
            name: name.into(),
            is_extern: false,
            size,
            align,
            flags: 0,
            schema_hash,
            fields,
            default_bytes: vec![0; size as usize],
            required_comps: Vec::new(),
            enum_variants: None,
            tagged_variants: None,
            immutable: false,
        });
        self
    }

    pub(crate) fn extern_fn(
        mut self,
        path: &str,
        symbol: &str,
        params: Vec<MirType>,
        ret: MirType,
    ) -> Self {
        self.0.extern_fns.push(HostFnSig {
            path: path.into(),
            symbol: symbol.into(),
            params,
            ret,
            ..HostFnSig::default()
        });
        self
    }

    pub(crate) fn helper_fn(
        mut self,
        name: &str,
        params: Vec<(&str, MirType)>,
        ret: MirType,
        body: Vec<MirStmt>,
    ) -> Self {
        self.0.helper_fns.push(MirHelperFn {
            name: name.into(),
            params: params.into_iter().map(|(n, t)| (n.into(), t)).collect(),
            ret,
            body,
        });
        self
    }

    pub(crate) fn system(mut self, sys: SystemBuilder) -> Self {
        self.0.systems.push(sys.build());
        self
    }

    pub(crate) fn observer(mut self, obs: ObserverBuilder) -> Self {
        self.0.observers.push(obs.build());
        self
    }

    pub(crate) fn schedule(mut self, sched: ScheduleBuilder) -> Self {
        self.0.schedules.push(sched.build());
        self
    }

    pub(crate) fn build(self) -> MirModule {
        self.0
    }
}
