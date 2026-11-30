#![forbid(unsafe_code)]
//! Cranelift JIT codegen tests: MIR fixtures, zero-trap & zero-libc CLIF audits,
//! `<15 ms` compile-latency budgets, and `kalpa_abi` `CmdBuf` framing parity.
//!
//! # Intent
//!
//! Verify every invariant of the `kratu::jit` backend—ABI table initialization, direct-linked
//! leaf validation, zero-trap/zero-heap/fuel-bounded safety guards, showcase script codegen
//! latency, and 16-byte `CmdBuf` wire framing—while keeping `#![forbid(unsafe_code)]`.
//!
//! # How It Delivers
//!
//! ```text
//!  MirModule (fluent builders) ──▶ kratu::jit::compile_jit_with_clif ──▶ Verified CLIF + Machine Code
//!                                          │
//!                                          ├─ zero `trap`/`trapz`/`trapnz` (zero-trap guarantee)
//!                                          ├─ zero `libc` libcalls (explicit leaf symbols only)
//!                                          ├─ < 15 ms per-module compile latency
//!                                          └─ safe `CmdBuf` 16 B framing & 512 B log cap parity
//! ```
//!
//! Tests construct minimal `MirModule` fixtures via `common`'s fluent builders
//! (`MirModuleBuilder`, `SystemBuilder`, `ObserverBuilder`, `QueryBuilder`,
//! `SpawnBuilder`, `ScheduleBuilder`) and type-inferred expression constructors
//! (`let_val`, `let_mut`, `cast`, `bin`, `arr_repeat`, `opt_some`), then compile
//! and audit the verified Cranelift CLIF via `compile_clean_clif` and `clif_fn_section`.
//!
//! # Constraints & Order of Operations
//!
//! - Every compiled CLIF output passes `common::assert_clif_clean` (zero trap instructions,
//!   zero `libc` libcalls).
//! - Showcase latency tests enforce `< 15.0 ms` compile time per module.
//! - `abi_framing` validates `kalpa_abi::CmdWriter` 16 B alignment and `512 B` UTF-8 log
//!   truncation without calling raw JIT function pointers from inside `crates/kratu`.
//!
//! # Outcomes
//!
//! Catches Cranelift IR verification failures, missing null/bounds/div guards, ABI size/offset
//! drift, and compile-time regressions immediately under `cargo test -p kratu --test jit_codegen`.
//!
//! # Examples
//!
//! ```rust,ignore
//! let mir = MirModuleBuilder::new("test::my_guard")
//!     .system(SystemBuilder::new("s").stmt(let_val("x", lit(MirConst::I32(1)))))
//!     .build();
//! let (compiled, clif, elapsed_ms) = compile_clean_clif(&mir);
//! assert!(clif_fn_section(&clif, "s").contains("iconst.i32 1"));
//! ```

mod common;

use std::ptr;

use common::{
    CmdBufCapture, DecodedCmdRecord, HOST_API_BYTE_SIZE, HOST_API_SLOT_COUNT, HostSymTable,
    LogCapture, MirModuleBuilder, ObserverBuilder, QueryBuilder, ScheduleBuilder, SpawnBuilder,
    SystemBuilder, arr_repeat, arr_ty, assert_clif_clean, assert_clif_has, assign, bin, cast,
    clif_fn_section, compile_clean_clif, enum_ty, field_get, gt_method, intrinsic, let_mut,
    let_typed, let_val, lit, local, log_stmt, lv_local, mir_field, opt_some, opt_ty, query_col_lv,
    query_col_read, spawn_tag, struct_ty,
};
use kalpa_abi::{
    CmdBatchComp, CmdComp, CmdOpcode, ENTITY_REF_EXISTING, ENTITY_REF_ROOT, ENTITY_REF_TEMP,
    EntityBits, EntityTarget, GIZMO_KIND_SPHERE, HandleId, KalpaCmd, LOG_LEVEL_ERROR,
    LOG_LEVEL_INFO, LOG_LEVEL_WARN,
};
use kratu::jit::{
    HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, JIT_LOOP_FUEL, JIT_STACK_LOG_CAP,
    KratuError, compile_jit, compile_jit_with_clif,
};
use kratu::mir::{
    AssignOp, BinOp, GlobalTransformMethodKind, InlineStrMethodKind, InputMethodKind,
    IntrinsicKind, MirConst, MirExpr, MirLValue, MirObserverKind, MirOncePhase, MirPattern,
    MirQueryAccess, MirSink, MirStmt, MirType, UnaryOp,
};

// ============================================================================
// Section 1: Module Initialization & Host Symbol Validation
// ============================================================================

/// Tests verifying `kalpa_module_init` ABI copy and `MissingHostSymbol` error handling.
mod module_init {
    use super::*;

    /// **What:** An empty `MirModule` compiles cleanly, exports `kalpa_module_init`,
    /// copies the frozen `112 B` `KalpaHostApi` table, and emits zero traps/libcalls.
    ///
    /// **Why:** Every Kratu module—even a minimal stub—must initialize its local
    /// copy of the frozen 13-slot (`112 B`) `KalpaHostApi` before invoking host
    /// registration Slot 0.
    ///
    /// **How:** Builds an empty `test::empty` module, compiles via
    /// `compile_clean_clif`, and checks `system_funcs`, `kalpa_module_init`, and
    /// `HOST_API_BYTE_SIZE` (`112`).
    #[test]
    fn compiles_empty_module_with_abi_copy_and_init_func() {
        let mir = MirModuleBuilder::new("test::empty").build();
        let (compiled, clif, _) = compile_clean_clif(&mir);

        assert_eq!(compiled.metadata.name, "test::empty");
        assert!(compiled.system_funcs.is_empty());
        assert_clif_has!(&clif, "kalpa_module_init", "expected init function export");
        assert_clif_has!(
            &clif,
            &HOST_API_BYTE_SIZE.to_string(),
            "expected 112 B KalpaHostApi table copy in init"
        );
    }

    /// **What:** `compile_jit` returns `Err(KratuError::MissingHostSymbol)` when
    /// a required direct-linked leaf (`noise_fbm3`) is omitted or bound to `null`.
    ///
    /// **Why:** Direct-linked host leaf calls bypass dynamic symbol lookup and
    /// `libc`; failing at compile time prevents jumping to address `0` at runtime.
    ///
    /// **How:** Builds a 1-statement system calling `noise::fbm3` (`noise_fbm3`), then
    /// compiles with `&[]` and `[("noise_fbm3", ptr::null())]`, asserting both
    /// fail with `MissingHostSymbol("noise_fbm3")`.
    #[test]
    fn missing_or_null_host_symbol_returns_error() {
        let mir = MirModuleBuilder::new("test::missing_sym")
            .system(SystemBuilder::new("s").stmt(let_val(
                "h",
                MirExpr::ExternFnCall {
                    path: "noise::fbm3".into(),
                    symbol: "noise_fbm3".into(),
                    params: vec![MirType::Vec3, MirType::U32],
                    param_modes: Vec::new(),
                    ret: MirType::F32,
                    args: vec![lit(MirConst::Vec3([0.0, 1.0, 0.0])), lit(MirConst::U32(4))],
                },
            )))
            .build();

        let err = compile_jit(&mir, &[])
            .err()
            .expect("expected MissingHostSymbol");
        assert!(matches!(err, KratuError::MissingHostSymbol(s) if s == "noise_fbm3"));

        let err2 = compile_jit(&mir, &[("noise_fbm3", ptr::null())])
            .err()
            .expect("expected MissingHostSymbol for null pointer");
        assert!(matches!(err2, KratuError::MissingHostSymbol(s) if s == "noise_fbm3"));
    }
}

// ============================================================================
// Section 2: Zero-Trap, Bounds, Loop-Fuel & Null-Pointer Safety Guards
// ============================================================================

/// Tests auditing zero-trap division/bounds/cast guards, `loop_fuel`, stack logs, and null checks.
mod safety_guards {
    use super::*;

    /// **What:** Verifies Kratu JIT's 100% zero-trap & zero-heap IR invariants
    /// across integer division/remainder (`i32::MIN / -1`, `x / 0`, `x % 0`),
    /// saturating float-to-int casts, out-of-bounds array reads/writes (`arr[999]`,
    /// `arr[-3]`), nested `ForRange` loops sharing one `65_536` `loop_fuel`,
    /// `512 B` stack-only logging (`umulhi` integer formatting, zero `udiv`),
    /// and non-crashing `assert!`.
    ///
    /// **Why:** Guest scripts run in-process inside the host Bevy app—any CPU
    /// `SIGFPE`/`SIGILL` trap or stack overflow would crash the entire editor.
    ///
    /// **How:** Compiles `guarded_ops` exercising every hazardous op and inspects
    /// the verified CLIF for zero traps/libcalls, `fcvt_to_uint_sat`,
    /// `fcvt_to_sint_sat`, `JIT_LOOP_FUEL`, `explicit_slot 512`, and `umulhi`.
    #[test]
    fn zero_trap_guards_div_rem_casts_bounds_and_loop_fuel() {
        let arr_f32_4 = arr_ty(MirType::F32, 4);
        let mir = MirModuleBuilder::new("test::zero_trap")
            .system(SystemBuilder::new("guarded_ops").stmts([
                let_mut(
                    "a",
                    bin(
                        BinOp::Div,
                        lit(MirConst::I32(i32::MIN)),
                        lit(MirConst::I32(-1)),
                        MirType::I32,
                    ),
                ),
                let_val(
                    "div_zero",
                    bin(
                        BinOp::Div,
                        lit(MirConst::I32(17)),
                        lit(MirConst::I32(0)),
                        MirType::I32,
                    ),
                ),
                let_val(
                    "b",
                    bin(
                        BinOp::Rem,
                        lit(MirConst::U32(42)),
                        lit(MirConst::U32(0)),
                        MirType::U32,
                    ),
                ),
                let_val("c8", cast(lit(MirConst::F32(999.0)), MirType::U8)),
                let_val("ci16", cast(lit(MirConst::F64(-99999.0)), MirType::I16)),
                let_mut("arr", arr_repeat(lit(MirConst::F32(1.0)), 4)),
                assign(
                    MirLValue::Index {
                        base: Box::new(lv_local("arr", arr_f32_4.clone())),
                        index: Box::new(lit(MirConst::U32(999))),
                        elem_size: 4,
                        len: 4,
                        elem_ty: MirType::F32,
                    },
                    AssignOp::Assign,
                    lit(MirConst::F32(7.0)),
                ),
                let_val(
                    "elem",
                    MirExpr::Index {
                        base: Box::new(local("arr", arr_f32_4)),
                        index: Box::new(lit(MirConst::I32(-3))),
                        elem_size: 4,
                        len: 4,
                        elem_ty: MirType::F32,
                    },
                ),
                MirStmt::ForRange {
                    var: "i".into(),
                    start: lit(MirConst::U32(0)),
                    end: lit(MirConst::U32(500)),
                    inclusive: false,
                    static_trip_count: None,
                    body: vec![MirStmt::ForRange {
                        var: "j".into(),
                        start: lit(MirConst::U32(0)),
                        end: lit(MirConst::U32(500)),
                        inclusive: true,
                        static_trip_count: None,
                        body: vec![assign(
                            lv_local("a", MirType::I32),
                            AssignOp::AddAssign,
                            lit(MirConst::I32(1)),
                        )],
                    }],
                },
                log_stmt(
                    LOG_LEVEL_INFO,
                    "vals={} {} {} {}",
                    vec![
                        local("a", MirType::I32),
                        local("elem", MirType::F32),
                        lit(MirConst::Bool(true)),
                        lit(MirConst::Str("hello🚀".into())),
                    ],
                ),
                MirStmt::Assert {
                    cond: bin(
                        BinOp::Gt,
                        local("b", MirType::U32),
                        lit(MirConst::U32(0)),
                        MirType::Bool,
                    ),
                    msg: "assertion failed softly".into(),
                },
            ]))
            .build();

        let (compiled, clif, _) = compile_clean_clif(&mir);
        assert_eq!(compiled.system_funcs.len(), 1);
        assert_clif_has!(&clif, "fcvt_to_uint_sat", "must use saturating float->uint");
        assert_clif_has!(&clif, "fcvt_to_sint_sat", "must use saturating float->sint");
        assert!(
            clif.contains(&format!("{JIT_LOOP_FUEL}")) || clif.contains("0x0001_0000"),
            "expected loop_fuel = {JIT_LOOP_FUEL} in CLIF"
        );
        assert_clif_has!(
            &clif,
            &format!("explicit_slot {JIT_STACK_LOG_CAP}"),
            "expected 512 B stack log scratch slot"
        );
        assert_clif_has!(&clif, "umulhi", "expected division-free umulhi formatting");
    }

    /// **What:** Observer entry points (`on Event(ev)`) branch on `event_ptr == null`
    /// (`v2`) before dereferencing scalar or aggregate event payloads.
    ///
    /// **Why:** Host lifecycle or zero-sized event dispatches may pass a null
    /// `event_ptr`; guarding `v2` prevents null-deref crashes in JIT code.
    ///
    /// **How:** Compiles scalar (`i32`) and aggregate (`16 B` `BigHit`) observers
    /// and asserts `icmp eq v2,` + `brif` precede the scalar `load.i32`.
    #[test]
    fn observer_event_binding_checks_event_ptr_null_before_load() {
        let hit_fields = vec![mir_field("dmg", MirType::F32, 0)];
        let hit_ty = struct_ty("BigHit", 16, 4, hit_fields.clone());

        let mir = MirModuleBuilder::new("test::obs_null_check")
            .event("ScalarEvt", false, 4, 4, vec![])
            .event("BigHit", true, 16, 4, hit_fields)
            .observer(
                ObserverBuilder::new("on_scalar", MirObserverKind::Global, "ScalarEvt")
                    .event("ev", MirType::I32)
                    .stmt(log_stmt(
                        LOG_LEVEL_INFO,
                        "ev={}",
                        vec![local("ev", MirType::I32)],
                    )),
            )
            .observer(
                ObserverBuilder::new("on_agg", MirObserverKind::Entity, "BigHit")
                    .event("ev", hit_ty.clone())
                    .stmt(let_val(
                        "d",
                        field_get(local("ev", hit_ty), 0, MirType::F32),
                    )),
            )
            .build();

        let (_, clif, _) = compile_clean_clif(&mir);
        for fn_name in ["on_scalar", "on_agg"] {
            let fn_sec = clif_fn_section(&clif, fn_name);
            let icmp_pos = fn_sec
                .find("icmp eq v2,")
                .expect("expected event_ptr (v2) null check");
            let brif_pos = fn_sec[icmp_pos..]
                .find("brif")
                .expect("expected null-check branch");
            if fn_name == "on_scalar" {
                let load_pos = fn_sec.find("load.i32").expect("expected scalar load");
                assert!(
                    icmp_pos + brif_pos < load_pos,
                    "load.i32 must occur after event_ptr null branch:\n{fn_sec}"
                );
            }
        }
    }

    /// **What:** `.named("hero")` filtering over an optional (`OptRead`)
    /// `EntityName` column emits a non-null pointer check (`icmp ne`) before
    /// reading the `InlineStr<64>` length header.
    ///
    /// **Why:** Archetypes lacking `EntityName` supply a null column pointer in
    /// `ColView.ptr`; reading `len` unchecked would segfault.
    ///
    /// **How:** Compiles a `Count` query with `OptRead` `EntityName` +
    /// `.named("hero")` and asserts `icmp ne` inside `chunk_cb_0`.
    #[test]
    fn named_filter_with_opt_read_entity_name_checks_null_pointer() {
        let mir = MirModuleBuilder::new("test::named_opt")
            .extern_comp("EntityName", 68, 4, vec![])
            .system(
                SystemBuilder::new("find_hero").query_stmt(
                    QueryBuilder::new()
                        .extern_term(
                            None,
                            "EntityName",
                            MirQueryAccess::OptRead,
                            MirType::InlineStr(64),
                        )
                        .named(lit(MirConst::Str("hero".into())))
                        .bind("hits")
                        .sink(MirSink::Count),
                ),
            )
            .build();

        let (_, clif, _) = compile_clean_clif(&mir);
        assert_clif_has!(
            clif_fn_section(&clif, "chunk_cb_0"),
            "icmp ne",
            "expected en_ptr != 0 check in .named OptRead"
        );
    }
}

// ============================================================================
// Section 3: Showcase MIR Fixtures & `<15 ms` Compile-Latency Budget
// ============================================================================

/// Tests compiling representative gameplay MIR fixtures within the `< 15 ms` live-reload budget.
mod showcase_fixtures {
    use super::*;

    /// **What:** Cube sandbox MIR fixture (`setup` with nested `TempSlot` spawn,
    /// `SpawnBatch`, `DebugGizmo` + `@par spin` with `.named`, `.probe`, `sin`,
    /// `quat_from_euler`, and `extern sys` schedule) compiles in `< 15 ms`.
    ///
    /// **Why:** Enforces Kalpa's live-reload interactivity SLA (`< 15 ms`) and
    /// verifies two-pass init + direct-linked math leaves.
    ///
    /// **How:** Builds the `sandbox::cube` MIR module, compiles via
    /// `compile_clean_clif`, and asserts `< 15 ms`, 2 exported systems, and leaf calls.
    #[test]
    fn cube_sandbox_compiles_under_15ms_with_two_pass_init() {
        let tf_ty = struct_ty("Transform", 48, 16, vec![]);
        let cube_ty = struct_ty("Cube", 8, 4, vec![]);
        let ft_ty = struct_ty("FrameTime", 24, 8, vec![]);

        let mir = MirModuleBuilder::new("sandbox::cube")
            .dense_comp(
                "Cube",
                8,
                4,
                vec![
                    mir_field("speed", MirType::F32, 0),
                    mir_field("angle_offset", MirType::F32, 4),
                ],
                vec![0; 8],
                &["Transform"],
            )
            .extern_comp(
                "Transform",
                48,
                16,
                vec![
                    mir_field("translation", MirType::Vec3, 0),
                    mir_field("rotation", MirType::Quat, 16),
                    mir_field("scale", MirType::Vec3, 32),
                ],
            )
            .extern_comp("EntityName", 68, 4, vec![])
            .extern_comp("ChildOf", 8, 8, vec![])
            .extern_res("FrameTime", 24, 8, true)
            .local_res(
                "Pulse",
                4,
                4,
                vec![mir_field("rate", MirType::F32, 0)],
                2.0f32.to_le_bytes().to_vec(),
            )
            .extern_fn(
                "math::quat_from_euler",
                HOST_QUAT_FROM_EULER_SYM,
                vec![MirType::Vec3],
                MirType::Quat,
            )
            .system(
                SystemBuilder::new("setup").stmts([
                    MirStmt::Spawn(
                        SpawnBuilder::new()
                            .temp_slot(1)
                            .comp("Cube", false, 8, 4, vec![(0, lit(MirConst::F32(1.5)))])
                            .comp(
                                "EntityName",
                                true,
                                68,
                                4,
                                vec![(0, lit(MirConst::Str("hero_cube".into())))],
                            )
                            .child(SpawnBuilder::new().comp("Transform", true, 48, 16, vec![]))
                            .build(),
                    ),
                    MirStmt::SpawnBatch {
                        var: "i".into(),
                        start: lit(MirConst::U32(0)),
                        end: lit(MirConst::U32(8)),
                        inclusive: false,
                        item: SpawnBuilder::new()
                            .comp(
                                "Cube",
                                false,
                                8,
                                4,
                                vec![(4, cast(local("i", MirType::U32), MirType::F32))],
                            )
                            .build(),
                    },
                    MirStmt::DebugGizmo {
                        kind: GIZMO_KIND_SPHERE,
                        args: vec![
                            lit(MirConst::Vec3([0.0, 1.0, 0.0])),
                            lit(MirConst::F32(0.5)),
                            lit(MirConst::Vec4([1.0, 0.5, 0.0, 1.0])),
                        ],
                    },
                ]),
            )
            .system(
                SystemBuilder::new("spin")
                    .par()
                    .res_param("time", "FrameTime", false, true, 24, 8)
                    .query_stmt(
                        QueryBuilder::new()
                            .extern_term(
                                Some("tf"),
                                "Transform",
                                MirQueryAccess::Write,
                                tf_ty.clone(),
                            )
                            .term(Some("c"), "Cube", MirQueryAccess::Read, cube_ty)
                            .extern_term(
                                None,
                                "EntityName",
                                MirQueryAccess::Read,
                                MirType::InlineStr(64),
                            )
                            .named(lit(MirConst::Str("hero_cube".into())))
                            .probe("active_cubes")
                            .par()
                            .sink(MirSink::Update {
                                body: vec![assign(
                                    MirLValue::Field {
                                        base: Box::new(query_col_lv(0, 0, 0, false, false, tf_ty)),
                                        offset: 16,
                                        ty: MirType::Quat,
                                    },
                                    AssignOp::Assign,
                                    MirExpr::ExternFnCall {
                                        path: "math::quat_from_euler".into(),
                                        symbol: HOST_QUAT_FROM_EULER_SYM.into(),
                                        params: vec![MirType::Vec3],
                                        param_modes: Vec::new(),
                                        ret: MirType::Quat,
                                        args: vec![MirExpr::ConstructVec {
                                            ty: MirType::Vec3,
                                            elems: vec![
                                                lit(MirConst::F32(0.0)),
                                                intrinsic(
                                                    IntrinsicKind::Sin,
                                                    vec![field_get(
                                                        MirExpr::ResRead {
                                                            res_idx: 0,
                                                            ty: ft_ty,
                                                        },
                                                        0,
                                                        MirType::F32,
                                                    )],
                                                    MirType::F32,
                                                ),
                                                lit(MirConst::F32(0.0)),
                                            ],
                                        }],
                                    },
                                )],
                                selective_dirty_cols: vec![0],
                            }),
                    ),
            )
            .schedule(ScheduleBuilder::new("setup", "Startup"))
            .schedule(
                ScheduleBuilder::new("spin", "Update")
                    .set("SpinChain")
                    .after("setup"),
            )
            .schedule(ScheduleBuilder::new("host::sync_bounds", "PostUpdate").extern_sys())
            .build();

        // Warm up Cranelift ISA/JIT allocator so cold-start contention under parallel `cargo test`
        // does not skew the live-reload compile latency measurement.
        let _ = compile_clean_clif(&mir);

        let (compiled, clif, elapsed_ms) = compile_clean_clif(&mir);
        println!("Cube sandbox JIT compile latency: {elapsed_ms:.3} ms");
        assert!(
            elapsed_ms < 15.0,
            "Cube sandbox took {elapsed_ms:.2} ms (budget < 15 ms)"
        );
        assert_eq!(compiled.system_funcs.len(), 2);
        assert_clif_has!(
            &clif,
            "nearest",
            "expected inline minimax sin range reduction in CLIF"
        );
        assert!(
            !clif.contains(HOST_SINF_SYM),
            "inline minimax sin must not emit host_sinf leaf call"
        );
        assert!(
            !clif.contains(HOST_QUAT_FROM_EULER_SYM) && clif.contains("f32x4"),
            "expected inline f32x4 SIMD quaternion lowering without host_quat_from_euler leaf call:\n{clif}"
        );
    }

    /// **What:** Combat arena MIR fixture (states/substates, `@sparse`, `relation`,
    /// `messages<ScoreDelta>().count()`, `.any()` setting `CHUNK_STOP` bit `63`,
    /// `HelperFnCall`, entity observer with lazy `.entity(EventTarget)` write,
    /// `AddRelation`, and `Remove`) compiles cleanly in `< 15 ms`.
    ///
    /// **Why:** Verifies Slot 2 `CHUNK_STOP` early exit, Slot 5 lazy mutable
    /// entity fetch, and state/observer descriptor planning under the 15 ms SLA.
    ///
    /// **How:** Builds the `demo::arena` MIR module, compiles with timing, and
    /// checks `< 15 ms`, 2 exported funcs, and `CHUNK_STOP` (`1 << 63`).
    #[test]
    fn combat_arena_fsm_observer_relations_and_lazy_entity_get() {
        let fsm_enum = enum_ty("EnemyFsm", &[("Patrol", 0), ("Chase", 1)]);
        let hit_fields = vec![mir_field("dmg", MirType::F32, 0)];
        let hit_ty = struct_ty("Hit", 4, 4, hit_fields.clone());
        let score_ty = struct_ty("ScoreDelta", 4, 4, hit_fields.clone());

        let mut combat_sys = SystemBuilder::new("combat_tick")
            .res_param("input", "InputSnapshot", false, true, 96, 8)
            .query_stmt(QueryBuilder::message("ScoreDelta", "m", score_ty).bind("msg_cnt"));
        let mut any_q = combat_sys.register_query(
            QueryBuilder::new()
                .term(Some("hp"), "Health", MirQueryAccess::Write, MirType::F32)
                .sparse_term(Some("sh"), "Shield", MirQueryAccess::OptRead, MirType::F32)
                .filter(MirExpr::InState {
                    state: "CombatTurn".into(),
                    variant: 0,
                })
                .bind("has_hit")
                .sink(MirSink::Any {
                    expr: MirExpr::InputMethod {
                        res_idx: 0,
                        kind: InputMethodKind::IsPressed,
                        code: 40,
                    },
                }),
        );
        any_q.bind_result = None;
        combat_sys = combat_sys
            .stmt(MirStmt::If {
                cond: MirExpr::QueryExpr(Box::new(any_q)),
                then_body: vec![MirStmt::SetState {
                    state: "CombatTurn".into(),
                    variant: 1,
                }],
                else_body: vec![],
            })
            .stmt(MirStmt::Spawn(
                SpawnBuilder::new()
                    .comp(
                        "EnemyFsm",
                        false,
                        1,
                        1,
                        vec![(
                            0,
                            lit(MirConst::EnumVariant {
                                enum_name: "EnemyFsm".into(),
                                discriminant: 1,
                                ty: fsm_enum.clone(),
                            }),
                        )],
                    )
                    .build(),
            ));

        let mir = MirModuleBuilder::new("demo::arena")
            .dense_comp(
                "Health",
                4,
                4,
                vec![mir_field("hp", MirType::F32, 0)],
                100.0f32.to_le_bytes().to_vec(),
                &[],
            )
            .dense_comp(
                "EnemyFsm",
                1,
                1,
                vec![mir_field("state", fsm_enum, 0)],
                vec![0],
                &[],
            )
            .sparse_comp(
                "Shield",
                4,
                4,
                vec![mir_field("val", MirType::F32, 0)],
                vec![0; 4],
            )
            .state("GameState", &["Menu", "Playing"], 0)
            .substate("CombatTurn", "GameState", 1, &["Combat", "Paused"], 0)
            .relation("Targeting")
            .event("Hit", true, 4, 4, hit_fields.clone())
            .message("ScoreDelta", 4, 4, hit_fields)
            .helper_fn(
                "clamp_hp",
                vec![("v", MirType::F32)],
                MirType::F32,
                vec![MirStmt::Return(Some(intrinsic(
                    IntrinsicKind::Clamp,
                    vec![
                        local("v", MirType::F32),
                        lit(MirConst::F32(0.0)),
                        lit(MirConst::F32(100.0)),
                    ],
                    MirType::F32,
                )))],
            )
            .system(combat_sys)
            .schedule(
                ScheduleBuilder::new("combat_tick", "Update")
                    .when_state("GameState", 1)
                    .once(MirOncePhase::Post),
            )
            .observer(
                ObserverBuilder::new("on_hit", MirObserverKind::Entity, "Hit")
                    .event("ev", hit_ty)
                    .target("target")
                    .query_stmt(
                        QueryBuilder::new()
                            .lazy_mut_term(
                                Some("hp"),
                                "Health",
                                MirQueryAccess::Write,
                                MirType::F32,
                            )
                            .entity(MirExpr::EventTarget)
                            .sink(MirSink::Update {
                                body: vec![assign(
                                    query_col_lv(0, 0, 0, false, false, MirType::F32),
                                    AssignOp::Assign,
                                    MirExpr::HelperFnCall {
                                        name: "clamp_hp".into(),
                                        args: vec![bin(
                                            BinOp::Sub,
                                            query_col_read(0, 0, 0, false, false, MirType::F32),
                                            field_get(
                                                MirExpr::EventPayload(struct_ty(
                                                    "Hit",
                                                    4,
                                                    4,
                                                    vec![],
                                                )),
                                                0,
                                                MirType::F32,
                                            ),
                                            MirType::F32,
                                        )],
                                        ret: MirType::F32,
                                    },
                                )],
                                selective_dirty_cols: vec![0],
                            }),
                    )
                    .stmt(MirStmt::AddRelation {
                        rel: "Targeting".into(),
                        src: MirExpr::EventTarget,
                        dst: MirExpr::EventTarget,
                    })
                    .stmt(MirStmt::Remove {
                        entity: MirExpr::EventTarget,
                        comps: vec!["Shield".into()],
                    }),
            )
            .build();

        let (compiled, clif, elapsed_ms) = compile_clean_clif(&mir);
        println!("Combat arena JIT compile latency: {elapsed_ms:.3} ms");
        assert!(
            elapsed_ms < 15.0,
            "Combat arena took {elapsed_ms:.2} ms (budget < 15 ms)"
        );
        assert_eq!(compiled.system_funcs.len(), 2);
        // CHUNK_STOP (1 << 63 as i64 = -9223372036854775808) present in `.any()` callback.
        assert!(
            clif.contains("-9223372036854775808") || clif.contains("0x8000"),
            "expected CHUNK_STOP bit 63 in CLIF"
        );
    }

    /// **What:** Hologram field MIR fixture exercising flattened `vec3` `extern fn`
    /// calls (`noise_fbm3`), `Quat * Vec3`, `Normalize`, `Swizzle`, `Mat4 * Vec4`,
    /// `GlobalTransform::forward()`, `Option<Entity>` niche, `Option<Vec3>` POD
    /// tag, `MatchExpr` with `UnaryOp::Neg`, and `InlineStr::is_empty()` compiles
    /// cleanly in `< 15 ms`.
    ///
    /// **Why:** Covers all aggregate expression lowering paths (`vec2`/`vec3`/
    /// `vec4`/`quat`/`mat4`, `PodOption`, `InlineStr`) in one fast smoke fixture.
    ///
    /// **How:** Builds `field_step`, compiles via `compile_clean_clif`, and
    /// asserts `< 15 ms` and direct `noise_fbm3` linkage.
    #[test]
    fn hologram_field_and_all_expr_variants() {
        let opt_ent = opt_ty(MirType::Entity);
        let gt_ty = struct_ty("GlobalTransform", 64, 16, vec![]);

        let mir = MirModuleBuilder::new("demo::hologram_field")
            .extern_fn(
                "noise::fbm3",
                "noise_fbm3",
                vec![MirType::Vec3, MirType::U32],
                MirType::F32,
            )
            .system(SystemBuilder::new("field_step").stmts([
                let_val(
                    "n",
                    MirExpr::ExternFnCall {
                        path: "noise::fbm3".into(),
                        symbol: "noise_fbm3".into(),
                        params: vec![MirType::Vec3, MirType::U32],
                        param_modes: Vec::new(),
                        ret: MirType::F32,
                        args: vec![lit(MirConst::Vec3([1.0, 2.0, 3.0])), lit(MirConst::U32(4))],
                    },
                ),
                let_val(
                    "v",
                    intrinsic(
                        IntrinsicKind::Normalize,
                        vec![bin(
                            BinOp::Mul,
                            lit(MirConst::Quat([0.0, 0.0, 0.0, 1.0])),
                            lit(MirConst::Vec3([0.0, 1.0, 0.0])),
                            MirType::Vec3,
                        )],
                        MirType::Vec3,
                    ),
                ),
                let_val(
                    "v2",
                    MirExpr::Swizzle {
                        base: Box::new(local("v", MirType::Vec3)),
                        src_lanes: 3,
                        indices: vec![0, 2],
                        ty: MirType::Vec2,
                    },
                ),
                let_val(
                    "m4",
                    MirExpr::ConstructMat {
                        elems: (0..16).map(|i| lit(MirConst::F32(i as f32))).collect(),
                    },
                ),
                let_val(
                    "mv",
                    bin(
                        BinOp::Mul,
                        local("m4", MirType::Mat4),
                        lit(MirConst::Vec4([1.0, 0.0, 0.0, 1.0])),
                        MirType::Vec4,
                    ),
                ),
                let_val(
                    "gt_fwd",
                    gt_method(
                        MirExpr::ConstructStruct {
                            ty: gt_ty,
                            default_bytes: vec![0; 64],
                            field_writes: vec![],
                        },
                        GlobalTransformMethodKind::Forward,
                    ),
                ),
                let_val(
                    "oe",
                    MirExpr::OptionNone {
                        inner_ty: MirType::Entity,
                    },
                ),
                let_val("ov", opt_some(local("gt_fwd", MirType::Vec3))),
                let_val(
                    "picked",
                    MirExpr::MatchExpr {
                        scrutinee: Box::new(local("oe", opt_ent.clone())),
                        scrutinee_ty: opt_ent,
                        arms: vec![
                            (
                                MirPattern::None,
                                vec![],
                                Some(Box::new(MirExpr::Unary {
                                    op: UnaryOp::Neg,
                                    expr: Box::new(local("n", MirType::F32)),
                                    ty: MirType::F32,
                                })),
                            ),
                            (
                                MirPattern::Wildcard,
                                vec![],
                                Some(Box::new(lit(MirConst::F32(1.0)))),
                            ),
                        ],
                        ty: MirType::F32,
                    },
                ),
                let_typed(
                    "s",
                    MirType::InlineStr(32),
                    lit(MirConst::Str("hologram".into())),
                ),
                MirStmt::If {
                    cond: MirExpr::InlineStrMethod {
                        kind: InlineStrMethodKind::IsEmpty,
                        expr: Box::new(local("s", MirType::InlineStr(32))),
                        cap: 32,
                    },
                    then_body: vec![log_stmt(LOG_LEVEL_WARN, "empty", vec![])],
                    else_body: vec![],
                },
            ]))
            .build();

        let (_, clif, elapsed_ms) = compile_clean_clif(&mir);
        println!("Hologram field JIT compile latency: {elapsed_ms:.3} ms");
        assert!(
            elapsed_ms < 15.0,
            "Hologram field took {elapsed_ms:.2} ms (budget < 15 ms)"
        );
        assert_clif_has!(
            &clif,
            "noise_fbm3",
            "expected direct-linked noise_fbm3 call"
        );
    }
}

// ============================================================================
// Section 4: Comprehensive Codegen Coverage & Edge-Case Regressions
// ============================================================================

/// Tests covering remaining MIR sinks, access modes, commands, intrinsics, ZSTs, and edge regressions.
mod coverage {
    use super::*;

    /// **What:** Exercises remaining MIR sinks (`Reduce`, `ForEach`, `Despawn`),
    /// query access modes (`OptWrite`, `Changed`, `Added`, `With`, `Without`),
    /// commands (`Trigger`, `SendMsg`, `RemoveRelation`, `Insert`, `Despawn`),
    /// math intrinsics (`Length`, `Cos`, `Mix`, `Cross`, `Sqrt`, `Abs`),
    /// `GlobalTransform` (`Translation`, `Right`, `Up`), `InputSnapshot`
    /// (`JustPressed`, `MousePressed`), `StateHandle`, `Option<bool>`,
    /// `Option<Enum>` nested matching, `OnEnter` + `OncePre`, and `OnAdd` / `OnRemove`.
    ///
    /// **Why:** Guarantees every MIR variant has live codegen test coverage so
    /// refactors cannot break rarely used branches silently.
    ///
    /// **How:** Builds `test::full_coverage` with synchronized queries and bodies,
    /// compiles it via `compile_clean_clif`, and asserts 3 exported funcs + `host_cosf`.
    #[test]
    fn all_sinks_access_modes_commands_and_intrinsics() {
        let tag_ty = struct_ty("Marker", 0, 1, vec![]);
        let team_enum = enum_ty("Team", &[("Red", 0), ("Blue", 1)]);
        let opt_enum = opt_ty(team_enum.clone());
        let gt_ty = struct_ty("GlobalTransform", 64, 16, vec![]);

        let mir = MirModuleBuilder::new("test::full_coverage")
            .scalar_comp("Pos", "v", MirType::Vec3)
            .tag("Marker")
            .state("Mode", &["A", "B"], 0)
            .relation("Link")
            .event("Ping", false, 0, 1, vec![])
            .message("Note", 4, 4, vec![mir_field("v", MirType::I32, 0)])
            .system(
                SystemBuilder::new("exercise_all")
                    .res_param("input", "InputSnapshot", false, true, 96, 8)
                    .query_stmt(
                        QueryBuilder::new()
                            .term(Some("p"), "Pos", MirQueryAccess::OptWrite, MirType::Vec3)
                            .term(None, "Pos", MirQueryAccess::Changed, MirType::Vec3)
                            .term(None, "Pos", MirQueryAccess::Added, MirType::Vec3)
                            .term(None, "Marker", MirQueryAccess::With, tag_ty.clone())
                            .term(None, "Marker", MirQueryAccess::Without, tag_ty)
                            .bind("sum_len")
                            .sink(MirSink::Reduce {
                                init: lit(MirConst::F32(0.0)),
                                acc_name: "acc".into(),
                                expr: bin(
                                    BinOp::Add,
                                    intrinsic(
                                        IntrinsicKind::Cos,
                                        vec![local("acc", MirType::F32)],
                                        MirType::F32,
                                    ),
                                    intrinsic(
                                        IntrinsicKind::Length,
                                        vec![query_col_read(0, 0, 0, true, false, MirType::Vec3)],
                                        MirType::F32,
                                    ),
                                    MirType::F32,
                                ),
                            }),
                    )
                    .query_stmt(
                        QueryBuilder::new()
                            .term(Some("p"), "Pos", MirQueryAccess::Read, MirType::Vec3)
                            .sink(MirSink::ForEach {
                                body: vec![
                                    MirStmt::Trigger {
                                        target: None,
                                        event: "Ping".into(),
                                        payload: lit(MirConst::Unit),
                                    },
                                    MirStmt::SendMsg {
                                        message: "Note".into(),
                                        payload: lit(MirConst::I32(1)),
                                    },
                                    MirStmt::RemoveRelation {
                                        rel: "Link".into(),
                                        src: MirExpr::QueryEntity(1),
                                        dst: MirExpr::QueryEntity(1),
                                    },
                                    MirStmt::Insert {
                                        entity: MirExpr::QueryEntity(1),
                                        comps: vec![spawn_tag("Marker")],
                                        observers: Vec::new(),
                                    },
                                    MirStmt::Despawn {
                                        entity: MirExpr::QueryEntity(1),
                                    },
                                ],
                            }),
                    )
                    .query_stmt(
                        QueryBuilder::new()
                            .term(None, "Marker", MirQueryAccess::With, MirType::Unit)
                            .sink(MirSink::Despawn),
                    )
                    .stmts([
                        let_val("sh", MirExpr::StateHandle("Mode".into())),
                        let_val("ob", opt_some(lit(MirConst::Bool(true)))),
                        let_val(
                            "oenum",
                            MirExpr::OptionNone {
                                inner_ty: team_enum.clone(),
                            },
                        ),
                        MirStmt::Match {
                            scrutinee: local("oenum", opt_enum.clone()),
                            scrutinee_ty: opt_enum,
                            arms: vec![
                                (
                                    MirPattern::Some {
                                        binding: Some("t".into()),
                                        inner: Box::new(MirPattern::EnumVariant(0)),
                                    },
                                    vec![log_stmt(
                                        LOG_LEVEL_INFO,
                                        "team={}",
                                        vec![local("t", team_enum)],
                                    )],
                                ),
                                (MirPattern::Wildcard, vec![]),
                            ],
                        },
                        let_val(
                            "gt",
                            MirExpr::ConstructStruct {
                                ty: gt_ty.clone(),
                                default_bytes: vec![0; 64],
                                field_writes: vec![],
                            },
                        ),
                        let_val(
                            "tpos",
                            intrinsic(
                                IntrinsicKind::Mix,
                                vec![
                                    gt_method(
                                        local("gt", gt_ty.clone()),
                                        GlobalTransformMethodKind::Translation,
                                    ),
                                    intrinsic(
                                        IntrinsicKind::Cross,
                                        vec![
                                            gt_method(
                                                local("gt", gt_ty.clone()),
                                                GlobalTransformMethodKind::Right,
                                            ),
                                            gt_method(
                                                local("gt", gt_ty),
                                                GlobalTransformMethodKind::Up,
                                            ),
                                        ],
                                        MirType::Vec3,
                                    ),
                                    intrinsic(
                                        IntrinsicKind::Sqrt,
                                        vec![intrinsic(
                                            IntrinsicKind::Abs,
                                            vec![lit(MirConst::F32(0.25))],
                                            MirType::F32,
                                        )],
                                        MirType::F32,
                                    ),
                                ],
                                MirType::Vec3,
                            ),
                        ),
                        MirStmt::If {
                            cond: MirExpr::InputMethod {
                                res_idx: 0,
                                kind: InputMethodKind::JustPressed,
                                code: 1,
                            },
                            then_body: vec![],
                            else_body: vec![],
                        },
                        MirStmt::If {
                            cond: MirExpr::InputMethod {
                                res_idx: 0,
                                kind: InputMethodKind::MousePressed,
                                code: 0,
                            },
                            then_body: vec![],
                            else_body: vec![],
                        },
                    ]),
            )
            .schedule(
                ScheduleBuilder::new("exercise_all", "OnEnter")
                    .schedule_state("Mode", 0)
                    .once(MirOncePhase::Pre),
            )
            .observer(ObserverBuilder::new("on_add_pos", MirObserverKind::OnAdd, "Pos").target("e"))
            .observer(
                ObserverBuilder::new("on_rem_pos", MirObserverKind::OnRemove, "Pos").target("e"),
            )
            .build();

        let (compiled, clif, _) = compile_clean_clif(&mir);
        assert_eq!(compiled.system_funcs.len(), 3);
        assert_clif_has!(
            &clif,
            "nearest",
            "expected inline minimax cos range reduction in CLIF"
        );
        assert!(
            !clif.contains(HOST_COSF_SYM),
            "inline minimax cos must not emit host_cosf leaf call"
        );
    }

    /// **What:** Under `@par`, a bound `.update(...)` emits `atomic_rmw` to sum
    /// matched counts across workers; an unbound `.update(...)` skips the atomic
    /// and `user_data` store; and `@par` `.reduce(...)` returns `KratuError::Codegen`.
    ///
    /// **Why:** Prevents race conditions on parallel counters, avoids pointless
    /// atomic traffic when unbound, and rejects non-associative parallel folds.
    ///
    /// **How:** Compiles three `@par` module variants and audits `chunk_cb_0`
    /// CLIF (or expected `KratuError::Codegen`).
    #[test]
    fn par_update_atomic_rmw_bound_vs_unbound_and_par_reduce_error() {
        let make_module = |bind: Option<&str>, sink: MirSink| {
            let mut qb = QueryBuilder::new()
                .term(Some("p"), "Pos", MirQueryAccess::Write, MirType::F32)
                .par()
                .sink(sink);
            if let Some(b) = bind {
                qb = qb.bind(b);
            }
            MirModuleBuilder::new("test::par_sinks")
                .scalar_comp("Pos", "x", MirType::F32)
                .system(SystemBuilder::new("par_sys").par().query_stmt(qb))
                .build()
        };

        let (_, clif_bound, _) = compile_clean_clif(&make_module(
            Some("cnt"),
            MirSink::Update {
                body: vec![],
                selective_dirty_cols: vec![],
            },
        ));
        assert_clif_has!(
            &clif_bound,
            "atomic_rmw",
            "expected atomic_rmw in bound @par Update"
        );

        let (_, clif_unbound, _) = compile_clean_clif(&make_module(
            None,
            MirSink::Update {
                body: vec![],
                selective_dirty_cols: vec![],
            },
        ));
        let cb_sec = clif_fn_section(&clif_unbound, "chunk_cb_0");
        assert!(
            !cb_sec.contains("atomic_rmw"),
            "unexpected atomic_rmw:\n{cb_sec}"
        );
        assert!(
            !cb_sec.contains("store.i64") || !cb_sec.contains(", v1"),
            "unexpected ud_ptr store in unbound @par Update:\n{cb_sec}"
        );

        let par_reduce = make_module(
            Some("sum"),
            MirSink::Reduce {
                init: lit(MirConst::F32(0.0)),
                acc_name: "acc".into(),
                expr: local("acc", MirType::F32),
            },
        );
        let syms = HostSymTable::standard();
        let err = compile_jit(&par_reduce, syms.as_slice())
            .err()
            .expect("expected Err for @par Reduce");
        assert!(matches!(err, KratuError::Codegen(_)));
    }

    /// **What:** A nested `QueryChain` inside an outer `ForEach` generates
    /// distinct chunk callback symbols (`chunk_cb_0` and `chunk_cb_1`).
    ///
    /// **Why:** Prevents Cranelift duplicate-symbol errors when callback
    /// emission queues an inner query while lowering an outer callback.
    ///
    /// **How:** Registers outer + inner queries on one system and verifies both
    /// `; fn chunk_cb_0` and `; fn chunk_cb_1` exist in clean CLIF.
    #[test]
    fn nested_query_chain_inside_for_each_avoids_symbol_collision() {
        let mut sys = SystemBuilder::new("nested");
        let inner_qb = || {
            QueryBuilder::new()
                .term(Some("b"), "TagB", MirQueryAccess::Read, MirType::F32)
                .bind("inner_cnt")
                .sink(MirSink::Count)
        };
        let outer = sys.register_query(
            QueryBuilder::new()
                .term(Some("a"), "TagA", MirQueryAccess::Read, MirType::F32)
                .sink(MirSink::ForEach {
                    body: vec![MirStmt::QueryChain(Box::new(inner_qb().build(1)))],
                }),
        );
        let _ = sys.register_query(inner_qb());
        sys = sys.stmt(MirStmt::QueryChain(Box::new(outer)));

        let mir = MirModuleBuilder::new("test::nested_query")
            .scalar_comp("TagA", "v", MirType::F32)
            .scalar_comp("TagB", "v", MirType::F32)
            .system(sys)
            .build();

        let (_, clif, _) = compile_clean_clif(&mir);
        assert_clif_has!(&clif, "; fn chunk_cb_0", "missing outer chunk callback");
        assert_clif_has!(&clif, "; fn chunk_cb_1", "missing inner chunk callback");
    }

    /// **What:** Zero-sized struct components (`Marker`, `size == 0`) flowing
    /// through `.entity(1)` `OptRead`, `IfExpr`, and `MatchExpr` pass Cranelift
    /// IR verification cleanly.
    ///
    /// **Why:** Zero-sized stack slots or 0-byte loads fail Cranelift IR
    /// verification; ZSTs must lower as no-op values.
    ///
    /// **How:** Compiles `zst_sys` piping `Marker` through `QueryColRead` ->
    /// `IfExpr` -> `MatchExpr` via `compile_clean_clif`.
    #[test]
    fn zst_struct_in_if_match_and_entity_query_verifies_cleanly() {
        let zst_ty = struct_ty("Marker", 0, 1, vec![]);
        let mir = MirModuleBuilder::new("test::zst_clif")
            .tag("Marker")
            .system(
                SystemBuilder::new("zst_sys").query_stmt(
                    QueryBuilder::new()
                        .term(Some("m"), "Marker", MirQueryAccess::OptRead, zst_ty.clone())
                        .entity(lit(MirConst::U64(1)))
                        .sink(MirSink::ForEach {
                            body: vec![
                                let_val(
                                    "from_if",
                                    MirExpr::IfExpr {
                                        cond: Box::new(lit(MirConst::Bool(true))),
                                        then_body: vec![],
                                        then_val: Some(Box::new(query_col_read(
                                            0,
                                            0,
                                            0,
                                            true,
                                            false,
                                            zst_ty.clone(),
                                        ))),
                                        else_body: vec![],
                                        else_val: None,
                                        ty: zst_ty.clone(),
                                    },
                                ),
                                let_val(
                                    "from_match",
                                    MirExpr::MatchExpr {
                                        scrutinee: Box::new(lit(MirConst::I32(1))),
                                        scrutinee_ty: MirType::I32,
                                        arms: vec![(
                                            MirPattern::Int(1),
                                            vec![],
                                            Some(Box::new(local("from_if", zst_ty.clone()))),
                                        )],
                                        ty: zst_ty,
                                    },
                                ),
                            ],
                        }),
                ),
            )
            .build();

        let _ = compile_clean_clif(&mir);
    }

    /// **What:** Short string literals (`"hi"`) materialize into a full
    /// destination `InlineStr<64>` (`68 B` zero-padded) stack slot across helper
    /// calls (including leading `Unit` params), extern leaf calls, repeat arrays,
    /// and `Option<InlineStr<64>>`.
    ///
    /// **Why:** If `"hi"` allocated only `8 B`, a callee expecting
    /// `*const InlineStr<64>` would read 60 bytes out of bounds.
    ///
    /// **How:** Compiles `caller` passing `"hi"` in all four contexts and
    /// checks `explicit_slot 68` inside `caller`'s CLIF section.
    #[test]
    fn short_str_literal_materializes_to_dst_cap_and_unit_helper_param() {
        extern "C" fn dummy_take_str(_s: *const u8) -> u32 {
            0
        }
        let syms = HostSymTable::standard().with("host_take_str", dummy_take_str as *const u8);
        let str64 = MirType::InlineStr(64);

        let mir = MirModuleBuilder::new("test::str_cap_and_unit")
            .extern_fn(
                "host::take_str",
                "host_take_str",
                vec![str64.clone()],
                MirType::U32,
            )
            .helper_fn(
                "copy_name",
                vec![("u", MirType::Unit), ("s", str64.clone())],
                str64.clone(),
                vec![MirStmt::Return(Some(local("s", str64.clone())))],
            )
            .system(SystemBuilder::new("caller").stmts([
                let_val(
                    "out",
                    MirExpr::HelperFnCall {
                        name: "copy_name".into(),
                        args: vec![lit(MirConst::Unit), lit(MirConst::Str("hi".into()))],
                        ret: str64.clone(),
                    },
                ),
                let_val(
                    "ext_len",
                    MirExpr::ExternFnCall {
                        path: "host::take_str".into(),
                        symbol: "host_take_str".into(),
                        params: vec![str64.clone()],
                        param_modes: Vec::new(),
                        ret: MirType::U32,
                        args: vec![lit(MirConst::Str("hi".into()))],
                    },
                ),
                let_typed(
                    "arr",
                    arr_ty(str64.clone(), 2),
                    MirExpr::ConstructArray {
                        elem_ty: str64.clone(),
                        elems: vec![lit(MirConst::Str("hi".into()))],
                        repeat: Some(2),
                    },
                ),
                let_typed(
                    "opt",
                    opt_ty(str64.clone()),
                    MirExpr::OptionSome {
                        expr: Box::new(lit(MirConst::Str("hi".into()))),
                        inner_ty: str64,
                    },
                ),
            ]))
            .build();

        let (_, clif) = compile_jit_with_clif(&mir, syms.as_slice()).expect("str_cap_and_unit");
        assert_clif_has!(
            clif_fn_section(&clif, "caller"),
            "explicit_slot 68",
            "expected >=68 B stack slot for InlineStr(64) arg in caller"
        );
        assert_clif_clean(&clif);
    }

    /// **What:** Verifies three edge-case regressions:
    /// 1. Full-width `SpawnBatch` (`i64::MIN..=i64::MAX`) guards `diff == -1`.
    /// 2. Float logging (`1.9999`) emits the `>= 1000` fractional rounding carry check.
    /// 3. `InState` nested inside an `Assign` LHS `MirLValue::Index` registers cleanly.
    ///
    /// **Why:** Prevents range-wrap overflow, `1.1000` float-formatting bugs,
    /// and missing state-resource bindings in `ModuleData`.
    ///
    /// **How:** Compiles `edge_cases` and checks `icmp eq` + `-1` and `icmp uge`
    /// + `1000` in its CLIF section.
    #[test]
    fn spawn_batch_full_range_log_carry_and_lvalue_index_in_state() {
        let flags_ty = arr_ty(MirType::U32, 2);
        let mir = MirModuleBuilder::new("test::minor_fixes")
            .tag("Marker")
            .state("TurnStep", &["Init", "Run"], 0)
            .system(SystemBuilder::new("edge_cases").stmts([
                MirStmt::SpawnBatch {
                    var: "i".into(),
                    start: lit(MirConst::I64(i64::MIN)),
                    end: lit(MirConst::I64(i64::MAX)),
                    inclusive: true,
                    item: SpawnBuilder::new().tag("Marker").build(),
                },
                log_stmt(LOG_LEVEL_INFO, "f={}", vec![lit(MirConst::F64(1.9999))]),
                let_mut("flags", arr_repeat(lit(MirConst::U32(0)), 2)),
                assign(
                    MirLValue::Index {
                        base: Box::new(lv_local("flags", flags_ty)),
                        index: Box::new(MirExpr::IfExpr {
                            cond: Box::new(MirExpr::InState {
                                state: "TurnStep".into(),
                                variant: 1,
                            }),
                            then_body: vec![],
                            then_val: Some(Box::new(lit(MirConst::U32(1)))),
                            else_body: vec![],
                            else_val: Some(Box::new(lit(MirConst::U32(0)))),
                            ty: MirType::U32,
                        }),
                        elem_size: 4,
                        len: 2,
                        elem_ty: MirType::U32,
                    },
                    AssignOp::Assign,
                    lit(MirConst::U32(42)),
                ),
            ]))
            .build();

        let (_, clif, _) = compile_clean_clif(&mir);
        let sys_sec = clif_fn_section(&clif, "edge_cases");
        assert!(
            sys_sec.contains("icmp eq") && sys_sec.contains("-1"),
            "expected diff == -1 guard in SpawnBatch:\n{sys_sec}"
        );
        let fmt_f64_sec = clif_fn_section(&clif, "__kalpa_fmt_f64");
        assert!(
            fmt_f64_sec.contains("icmp uge") && fmt_f64_sec.contains("1000"),
            "expected f_int >= 1000 carry check in __kalpa_fmt_f64:\n{fmt_f64_sec}"
        );
    }
}

// ============================================================================
// Section 5: ABI Framing & Log-Cap Parity (`kalpa_abi` <-> `kratu::jit`)
// ============================================================================

/// Tests verifying `kalpa_abi::CmdWriter` 16-byte framing and `512 B` UTF-8 log truncation parity.
mod abi_framing {
    use super::*;

    /// **What:** Verifies frozen `KalpaHostApi` dimensions (`13` slots, `112 B`),
    /// 16-byte-aligned `CmdBuf` framing across core ECS opcodes via [`CmdBufCapture`],
    /// and UTF-8-safe `512 B` log truncation via [`LogCapture`].
    ///
    /// **Why:** `kratu::jit::cmd` encodes raw bytes matching `kalpa_abi::CmdWriter`
    /// verbatim; keeping a safe wire-framing check in `jit_codegen` catches ABI
    /// constant or alignment drift immediately.
    ///
    /// **How:** Encodes 8 representative `KalpaCmd` variants into `CmdBufCapture`,
    /// verifies every decoded 16 B header offset/opcode/flags/payload_len, and
    /// checks `LogCapture` truncates an 800-byte emoji string cleanly to `512 B`.
    #[test]
    fn cmd_buf_16b_alignment_and_log_cap_parity() {
        assert_eq!(HOST_API_SLOT_COUNT, 13);
        assert_eq!(HOST_API_BYTE_SIZE, 112);

        let payload_4b = [1u8, 2, 3, 4];
        let batch_8b = [0u8; 8];
        let mut capture: CmdBufCapture<1024> = CmdBufCapture::new();
        capture
            .record_all(&[
                KalpaCmd::Spawn {
                    parent: EntityTarget::Root,
                    temp_slot: 1,
                    comps: &[CmdComp {
                        comp: HandleId(1),
                        align: 4,
                        bytes: &payload_4b,
                    }],
                },
                KalpaCmd::Spawn {
                    parent: EntityTarget::Temp(1),
                    temp_slot: 0,
                    comps: &[],
                },
                KalpaCmd::SpawnBatch {
                    count: 2,
                    comps: &[CmdBatchComp {
                        comp: HandleId(1),
                        stride: 4,
                        align: 4,
                        bytes: &batch_8b,
                    }],
                },
                KalpaCmd::SetState {
                    state: HandleId(2),
                    next_variant: 1,
                    force: false,
                },
                KalpaCmd::SendMsg {
                    msg: HandleId(3),
                    bytes: &payload_4b,
                },
                KalpaCmd::AddRelation {
                    source: EntityTarget::Existing(EntityBits(7)),
                    target: EntityTarget::Temp(1),
                    rel: HandleId(4),
                },
                KalpaCmd::Despawn {
                    target: EntityTarget::Existing(EntityBits(7)),
                },
                KalpaCmd::DebugGizmo {
                    kind: GIZMO_KIND_SPHERE,
                    radius: 0.5,
                    p0: [0.0, 1.0, 0.0],
                    p1: [0.0; 3],
                    color: [1.0, 0.5, 0.0, 1.0],
                },
            ])
            .expect("CmdBufCapture encoding must succeed");

        assert!(capture.written_len().is_multiple_of(16));
        assert_eq!(
            capture.decode_headers(),
            vec![
                DecodedCmdRecord {
                    offset: 0,
                    opcode: CmdOpcode::Spawn,
                    flags: ENTITY_REF_ROOT,
                    payload_len: 48
                },
                DecodedCmdRecord {
                    offset: 64,
                    opcode: CmdOpcode::Spawn,
                    flags: ENTITY_REF_TEMP,
                    payload_len: 16
                },
                DecodedCmdRecord {
                    offset: 96,
                    opcode: CmdOpcode::SpawnBatch,
                    flags: 0,
                    payload_len: 48
                },
                DecodedCmdRecord {
                    offset: 160,
                    opcode: CmdOpcode::SetState,
                    flags: 0,
                    payload_len: 16
                },
                DecodedCmdRecord {
                    offset: 192,
                    opcode: CmdOpcode::SendMsg,
                    flags: 0,
                    payload_len: 20
                },
                DecodedCmdRecord {
                    offset: 240,
                    opcode: CmdOpcode::AddRelation,
                    flags: 0,
                    payload_len: 32
                },
                DecodedCmdRecord {
                    offset: 288,
                    opcode: CmdOpcode::Despawn,
                    flags: ENTITY_REF_EXISTING,
                    payload_len: 16
                },
                DecodedCmdRecord {
                    offset: 320,
                    opcode: CmdOpcode::DebugGizmo,
                    flags: 0,
                    payload_len: 48
                },
            ]
        );

        let mut logs = LogCapture::new();
        logs.push(LOG_LEVEL_ERROR as u8, &"🦀".repeat(200));
        let (lvl, msg) = &logs.entries()[0];
        assert_eq!(*lvl, LOG_LEVEL_ERROR as u8);
        assert_eq!(msg.len(), JIT_STACK_LOG_CAP);
    }
}

#[test]
fn track_b_observe_template_stop_propagation_and_extern_struct_parity() {
    use kratu::mir::MirType;
    use kratu::{HostItemKind, HostTypeSchema, analyze, parse, transpile_rust};

    let mut schema = kratu::HostSchema::standard();
    schema.structs.push(HostTypeSchema {
        name: "TestVal".to_owned(),
        kind: HostItemKind::Struct,
        schema_hash: 0,
        size: 8,
        align: 4,
        readonly: false,
        fields: vec![kratu::HostFieldSchema {
            name: "v".to_owned(),
            ty: MirType::F32,
            offset: 0,
            size: 4,
            align: 4,
            readonly: false,
        }],
        default_bytes: vec![0; 8],
        rust_import_path: "test_ui::TestVal".to_owned(),
        rust_plugin_path: None,
        required_feature: None,
        ..HostTypeSchema::default()
    });

    // 1. Valid script with `extern struct`, template `on`, `observe(...)` in nested spawn & insert,
    //    and `stop_propagation()`.
    let src = r#"
module track_b_ui;
extern struct TestVal;
tag Pane, Btn;
entity event UiClick { val: TestVal }
resource Hits { count: u32 = 0 }

on on_btn(ev: UiClick, target: Entity, hits: &mut Hits) {
    hits.count += 1;
    let _x: f32 = ev.val.v;
    let _e: Entity = target;
    stop_propagation();
}

on on_pane(ev: UiClick, hits: &mut Hits) {
    hits.count += 10;
}

sys build_ui {
    spawn {
        Pane,
        observe(on_pane),
        children [
            spawn { Btn, observe(on_btn) },
        ],
    };
}

sys attach_late {
    query(e: Entity).with<Pane>().for_each(|r| {
        insert(r.e, { observe(on_pane) });
    });
}

schedule Startup { build_ui }
schedule Update { attach_late }
"#;

    let parsed = parse(src);
    assert!(
        parsed.diagnostics.is_empty(),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let mir = analyze(&parsed, &schema).expect("track B sema must succeed");

    // MIR checks: both observers are templates with assigned temp slots on parent & child.
    assert_eq!(mir.observers.len(), 2);
    assert!(mir.observers[0].is_template);
    assert!(mir.observers[1].is_template);

    let (_compiled, clif) =
        compile_jit_with_clif(&mir, HostSymTable::standard().as_slice()).expect("compile_jit");
    assert_clif_clean(&clif);
    let btn_clif = clif_fn_section(&clif, "on_btn");
    assert!(
        btn_clif.contains("bor ") && btn_clif.contains("store "),
        "expected OBS_CTX_STOP_PROPAGATE bit-or store in on_btn CLIF:\n{btn_clif}"
    );
    let build_clif = clif_fn_section(&clif, "build_ui");
    assert!(
        build_clif.contains("iconst.i8 11"),
        "expected CmdOpcode::Observe (11) in build_ui CLIF:\n{build_clif}"
    );

    // Rust transpilation checks.
    let rust = transpile_rust(&mir).expect("transpile_rust");
    assert!(
        !rust.contains("app.add_observer(on_btn)"),
        "template observer must NOT register globally:\n{rust}"
    );
    assert!(
        rust.contains("fn on_btn(mut "),
        "template using stop_propagation() must take mut On<...>:\n{rust}"
    );
    assert!(
        rust.contains(".propagate(false);"),
        "expected ev.propagate(false):\n{rust}"
    );
    assert!(
        rust.contains(".observe(on_btn)") && rust.contains(".observe(on_pane)"),
        "expected .observe(...) wiring on spawn & insert:\n{rust}"
    );
    assert!(
        rust.contains("use test_ui::TestVal;"),
        "expected extern struct import without duplicate struct def:\n{rust}"
    );
    assert!(!rust.contains("pub struct TestVal"));

    // 2. Reject `stop_propagation()` inside `sys` (`E0204`) and `observe(...)` inside `spawn_batch` (`E0201`).
    let bad = r#"
module bad_ui;
tag Btn;
entity event UiClick {}
on on_btn(ev: UiClick) {}
sys s {
    stop_propagation();
    spawn_batch(0_u32..2_u32, |i| { Btn, observe(on_btn) });
}
schedule Update { s }
"#;
    let errs = analyze(&parse(bad), &schema)
        .expect_err("must reject invalid stop_propagation & spawn_batch observe");
    assert!(
        errs.iter().any(|d| d.code == "E0204"),
        "expected E0204: {errs:?}"
    );
    assert!(
        errs.iter().any(|d| d.code == "E0201"),
        "expected E0201: {errs:?}"
    );
}
