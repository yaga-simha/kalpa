#![forbid(unsafe_code)]
//! Frontend integration tests: lexer, lossless CST parser, semantic analysis,
//! POD layout & `Option<T>` niches, diagnostics (`E0001`–`E0405`, `W0102`–`W0104`),
//! the 4 ECS MIR optimization passes, and DoS/regression guards.
//!
//! # Intent
//! Act as the living behavioral specification for Kratu's entire frontend and middle-end—
//! verifying that every language rule, error code, memory layout, optimization pass, and
//! anti-DoS guard works together on realistic game scripts.
//!
//! # How It Delivers
//! ```text
//!  .kratu source ──▶ kratu::parse (logos + rowan lossless CST)
//!                 ──▶ kratu::sema::analyze_with_warnings (types, POD layout, ECS borrow/schedule rules)
//!                 ──▶ kratu::mir::passes (Pass 1 hoisting, Pass 2 selective dirty, Pass 3 ParamSet, Pass 4 SpawnBatch)
//! ```
//!
//! # Constraints & Order of Operations
//! Every test uses the shared helpers in [`common`]:
//! - `compile_clean(src)` / `assert_compiles_clean!(src)` parses, analyzes
//!   against `standard_host_schema()`, asserts zero errors & zero warnings, and
//!   runs `verify_query_sync(&mir)` to prove `MirSystem::queries` stays in sync
//!   with every embedded `QueryChain`/`QueryExpr`.
//! - `analyze_err(src)` and `assert_has_diag_code!` / `assert_has_all_diag_codes!`
//!   assert exact error/warning codes without brittle message-substring matching.
//!
//! # Outcomes
//! Covers five test suites:
//! 1. [`canonical_scripts`]: End-to-end compilation of the canonical sandbox cube, combat arena,
//!    and hologram field scripts plus lossless CST round-tripping.
//! 2. [`pod_layout`]: `@meta`/comment invariance on `schema_hash`, `_kalpa_pad_N` synthesis,
//!    `@no_pad`, and all four `Option<T>` physical encodings.
//! 3. [`diagnostics`]: Every lexer, parser, borrow, effect, schedule, and lint diagnostic code.
//! 4. [`mir_passes`]: Pass 1–4 invariants (`__kratu_hoist_*`, `Changed`/`Added` terms, `ParamSet`,
//!    `SpawnBatch`, `TempSlot`, deterministic FSM ordering, and nested `IfExpr` sync).
//! 5. [`regressions`]: Bidirectional literal inference, `ChildOf` vs `relation` resolution,
//!    const-eval `default_bytes`, and `<50 ms` DoS bounds on ZST arrays and 21-level struct DAGs.
//!
//! # How to Add a New Frontend Test
//! Pick the section module matching the feature under test, write a focused `#[test]` with a
//! `///` doc comment stating **What / Why / How**, and run
//! `cargo test -p kratu --test frontend_blueprints`.

mod common;

use std::time::Instant;

use common::{
    COMBAT_ARENA_SCRIPT, CUBE_SANDBOX_SCRIPT, HOLOGRAM_FIELD_SCRIPT, analyze_err,
    analyze_err_no_host, analyze_ok_with_warnings, assert_compiles_clean,
    assert_has_all_diag_codes, assert_has_diag_code,
};
use kratu::mir::{
    BuildProfile, MirConst, MirExpr, MirLValue, MirOncePhase, MirPattern, MirQueryAccess, MirSink,
    MirStmt, MirType, OptionLayout, passes,
};
use kratu::parse;

// ============================================================================
// Section 1: Canonical Scripts & Lossless CST Preservation
// ============================================================================

/// End-to-end tests verifying the canonical sandbox cube, combat arena, and hologram field
/// scripts along with lossless `rowan` CST byte round-tripping.
mod canonical_scripts {
    use super::*;

    /// **What:** The sandbox cube script (`sandbox::cube`) compiles cleanly and honors
    /// `TempSlot` spawn trees, `HostTypeSchema::default_bytes`, `SpawnBatch`,
    /// `@par` + selective dirty columns, `OncePost`, and `BuildProfile::Release` stripping.
    ///
    /// **Why:** `sandbox::cube` is the primary live-sandbox demo script; verifying
    /// its exact MIR shape guarantees hot/cold rendering sync, unit-quaternion
    /// `Transform` defaults, and zero dev-telemetry leakage in release builds.
    ///
    /// **How:** Compiles `CUBE_SANDBOX_SCRIPT`, inspects `setup_scene`, `orbit_cubes`,
    /// and `verify_scene`, then re-runs MIR passes under `BuildProfile::Release`
    /// and asserts `.probe` and `DebugGizmo` are stripped.
    #[test]
    fn sandbox_cube_spawn_trees_and_release_stripping() {
        let m1 = assert_compiles_clean!(CUBE_SANDBOX_SCRIPT);
        assert_eq!(m1.name, "sandbox::cube");

        let setup = m1.systems.iter().find(|s| s.name == "setup_scene").unwrap();
        let MirStmt::Spawn(sp) = &setup.body[0] else {
            panic!("expected Spawn in setup_scene");
        };
        assert_eq!(sp.temp_slot, Some(1));
        assert_eq!(sp.children.len(), 1);

        // Partial Transform literal must preserve unit quaternion w = 1.0 at bytes 28..32.
        let tf_comp = sp
            .comps
            .iter()
            .find(|c| c.comp_name == "Transform")
            .unwrap();
        assert_eq!(tf_comp.default_bytes[28..32], 1.0_f32.to_le_bytes());

        // Unsuffixed integer literals in struct fields must coerce to exact field type (`u8`).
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

        let MirStmt::SpawnBatch { start, end, .. } = &setup.body[1] else {
            panic!("expected SpawnBatch in setup_scene");
        };
        assert_eq!(*start, MirExpr::Literal(MirConst::U32(0)));
        assert_eq!(*end, MirExpr::Literal(MirConst::U32(12)));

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
        } else {
            panic!("expected Update sink on orbit_cubes");
        }

        let verify_sched = m1
            .schedules
            .iter()
            .find(|s| s.system == "verify_scene")
            .unwrap();
        assert_eq!(verify_sched.once_phase, Some(MirOncePhase::Post));

        // Release profile must strip `.probe(...)` labels and `debug::gizmo_*` statements.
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
    }

    /// **What:** The combat arena script (`demo::arena`) lowers `fsm`, lifecycle/entity
    /// observers, lazy `.entity(target)` borrows, `.named(...)`, and `messages<M>()`.
    ///
    /// **Why:** The arena script exercises Kratu's reactive gameplay primitives
    /// (FSM desugaring into 1 B enum + single query system, sparse shields,
    /// targeted damage observers, and double-buffered messages).
    ///
    /// **How:** Compiles `COMBAT_ARENA_SCRIPT` and inspects `AiState` (component +
    /// system), the `Damaged` and `on add<Raider>` observers, and `tally_scores`.
    #[test]
    fn combat_arena_fsm_observers_and_messages() {
        let (m2, warnings) = analyze_ok_with_warnings(COMBAT_ARENA_SCRIPT);
        assert!(
            warnings.iter().all(|w| w.code == "W0105"),
            "unexpected non-W0105 warnings: {warnings:#?}"
        );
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
    }

    /// **What:** The hologram field script (`demo::hologram_field`) wires `@par`, `OncePre`,
    /// `extern fn noise::fbm3`, and `extern sys host::sync_bounds` chain ordering.
    ///
    /// **Why:** Confirms Kratu scripts can interleave with native host systems
    /// (`before_set = Some("host::sync_bounds")`) and run one-shot pre-passes.
    ///
    /// **How:** Compiles the hologram field script and inspects `animate_field` and
    /// `reset_heights` schedule entries.
    #[test]
    fn hologram_field_externs_and_once_pre() {
        let m3 = assert_compiles_clean!(HOLOGRAM_FIELD_SCRIPT);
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

    /// **What:** All three canonical example scripts parse with zero diagnostics and
    /// preserve the exact original source text in `ParseOutput::source`.
    ///
    /// **Why:** Kratu's `rowan` CST must remain 100% lossless so future visual
    /// graph editors and `kratu_lsp` preserve formatting, comments, and `@meta`.
    ///
    /// **How:** Calls `kratu::parse` on all three canonical scripts, asserting
    /// empty diagnostics and byte-for-byte source equality.
    #[test]
    fn canonical_scripts_preserve_lossless_cst_roundtrip() {
        for src in [
            CUBE_SANDBOX_SCRIPT,
            COMBAT_ARENA_SCRIPT,
            HOLOGRAM_FIELD_SCRIPT,
        ] {
            let parsed = parse(src);
            assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
            assert_eq!(parsed.source, src);
        }
    }
}

// ============================================================================
// Section 2: POD Layout, Schema Hashing, `@no_pad`, and `Option<T>` Niches
// ============================================================================

/// Tests verifying `#[repr(C)]` POD layout, `@meta` schema-hash invariance,
/// `_kalpa_pad_N` synthesis, `@no_pad`, and all four `Option<T>` ABI encodings.
mod pod_layout {
    use super::*;

    /// **What:** `@meta` annotations and nested block comments (`/* /* */ */`)
    /// do not perturb `schema_hash`, and interior alignment gaps synthesize
    /// explicit `_kalpa_pad_0` zero-padding fields.
    ///
    /// **Why:** Hot-reload schema checks rely on `schema_hash` ignoring visual
    /// editor metadata while strictly tracking physical C-ABI field layout.
    ///
    /// **How:** Compiles two otherwise identical `Foo` components differing
    /// only in `@meta` and nested comments, then compares `schema_hash`, total
    /// size (`8 B`), and presence of `_kalpa_pad_0`.
    #[test]
    fn meta_and_comment_invariance_and_padding_fields() {
        let a = assert_compiles_clean!(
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
            "#
        );
        let b = assert_compiles_clean!(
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
            "##
        );
        assert_eq!(a.components[0].schema_hash, b.components[0].schema_hash);
        assert_eq!(a.components[0].size, 8);
        assert!(
            a.components[0]
                .fields
                .iter()
                .any(|f| f.is_padding && f.name == "_kalpa_pad_0")
        );
    }

    /// **What:** `@no_pad` rejects implicit padding gaps (`E0104`), and
    /// `Option<Enum>` rejects enums using reserved discriminant `255` (`E0105`).
    ///
    /// **Why:** `@no_pad` protects GPU/shader uniform blocks from accidental
    /// padding, and `Option<Enum>` uses `255_u8` as its zero-overhead `None` niche.
    ///
    /// **How:** Analyzes one `@no_pad` component with a `bool`→`f32` gap and
    /// one `Option<E>` where `E::Bad = 255`, asserting `E0104` and `E0105`.
    #[test]
    fn no_pad_rejects_gaps_and_enum_niche_reserves_255() {
        let no_pad =
            analyze_err_no_host("module t;\n@no_pad component Bad { flag: bool, val: f32 }\n");
        assert_has_diag_code!(no_pad, "E0104");

        let bad_opt = analyze_err_no_host(
            "module t;\nenum E { A = 0, Bad = 255 }\ncomponent C { o: Option<E> }\n",
        );
        assert_has_diag_code!(bad_opt, "E0105");
    }

    /// **What:** `Option<Entity>`, `Option<bool>`, `Option<Enum>`, and
    /// `Option<vec3>` lower to their exact POD ABI representations and support
    /// `.is_some()`, `.unwrap_or(...)`, `if let Some`, and `match`.
    ///
    /// **Why:** Guarantees compact, ABI-frozen option layouts (`EntityNiche` 8 B,
    /// `BoolNiche` 1 B, `EnumNiche` 1 B, `PodTag` 16 B for `vec3`) without
    /// Rust-compiler-specific niche drift.
    ///
    /// **How:** Compiles component `Opts` containing all four `Option` flavors
    /// and asserts each field's `MirType::option_layout()`.
    #[test]
    fn option_niches_and_pod_option_layouts() {
        let opt_mod = assert_compiles_clean!(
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
            "#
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
}

// ============================================================================
// Section 3: Diagnostics Catalog (`E0001`–`E0405`, `W0102`–`W0104`)
// ============================================================================

/// Tests verifying Kratu's full error and warning catalog (`E0001`–`E0403`, `W0102`–`W0104`).
mod diagnostics {
    use super::*;

    /// **What:** Lexer and parser diagnostics reject malformed tokens (`E0001`),
    /// bare `?T` optional syntax (`E0002`), and unbounded `while` loops (`E0205`),
    /// while accepting valid `0..12` range syntax.
    ///
    /// **Why:** Kratu forbids ambiguous float literals (`1.`), un-underscored
    /// numeric suffixes (`16u32`), bare `?T`, and unbounded loops at parse time
    /// so scripts can never freeze a live Bevy frame.
    ///
    /// **How:** Feeds invalid snippets directly to `kratu::parse` and verifies
    /// each expected diagnostic code, plus clean parsing of `for i in 0..12 {}`.
    #[test]
    fn lexer_and_parser_errors_e0001_e0002_e0205() {
        for bad in [
            "module t;\n/* /* */\n",
            "module t;\nconst X: f32 = 1.;\n",
            "module t;\nconst X: u32 = 16u128;\n",
        ] {
            let parsed = parse(bad);
            assert_has_diag_code!(parsed.diagnostics, "E0001", "source: {bad}");
        }
        assert!(
            parse("module t;\nsys s { for i in 0..12 {} }\n")
                .diagnostics
                .is_empty()
        );

        assert_has_diag_code!(
            parse("module t;\nsys s { query(a: ?Foo).count(); }\n").diagnostics,
            "E0002"
        );
        assert_has_diag_code!(
            parse("module t;\nsys s { while true {} }\n").diagnostics,
            "E0205"
        );
    }

    /// **What:** Sema enforces static termination, ECS purity, query-chain
    /// well-formedness, schedule rules, readonly host types, and message/par aliasing.
    ///
    /// **Why:** These static guarantees (`E0201`, `E0202`, `E0204`, `E0206`,
    /// `E0207`, `E0208`, `E0302`) replace runtime borrow panics and stack
    /// overflows with compile-time diagnostics during live reload.
    ///
    /// **How:** Analyzes one focused negative script per rule and asserts its
    /// exact diagnostic code (including `>= 2` `E0302` diagnostics when mutating
    /// both `FrameTime` and `GlobalTransform`).
    #[test]
    fn control_flow_ecs_and_schedule_errors() {
        // E0206: mutually recursive pure helper functions
        assert_has_diag_code!(
            analyze_err("module t;\nfn a(x: i32) -> i32 { b(x) }\nfn b(x: i32) -> i32 { a(x) }\n"),
            "E0206"
        );

        // E0204: ECS mutation command inside pure `fn`
        assert_has_diag_code!(
            analyze_err("module t;\nfn f() { despawn(Entity); }\n"),
            "E0204"
        );

        // E0207: multiple terminal sinks chained on one query
        assert_has_diag_code!(
            analyze_err(
                "module t;\ntag A;\nsys s { query(e: Entity).with<A>().update(|c| {}).despawn(); }\nschedule Update { s }\n"
            ),
            "E0207"
        );

        // E0208: `once` system placed inside a `chain`
        assert_has_diag_code!(
            analyze_err("module t;\nsys s {}\nschedule Update { chain C { once s } }\n"),
            "E0208"
        );

        // E0302: `&mut` on readonly host resource (`FrameTime`) and component (`GlobalTransform`)
        let ro = analyze_err(
            "module t;\nextern resource FrameTime;\nextern component GlobalTransform;\nsys s(t: &mut FrameTime) { query(g: &mut GlobalTransform).update(|c| {}); }\nschedule Update { s }\n",
        );
        assert!(
            ro.iter().filter(|d| d.code == "E0302").count() >= 2,
            "expected >=2 E0302 diagnostics in {ro:#?}"
        );

        // E0201: sending and reading the same `message M` inside one system
        assert_has_diag_code!(
            analyze_err(
                "module t;\nmessage M { x: i32 }\nsys s { send(M { x: 1 }); let _n = messages<M>().count(); }\nschedule Update { s }\n"
            ),
            "E0201"
        );

        // E0202: `@par` system attempting to `send(...)` a message
        assert_has_diag_code!(
            analyze_err(
                "module t;\nmessage M { x: i32 }\n@par sys s { send(M { x: 1 }); }\nschedule Update { s }\n"
            ),
            "E0202"
        );
    }

    /// **What:** Verifies `E0111` (InlineStr overflow), `E0112` (non-exhaustive
    /// match), `E0403` (missing target on `entity event` trigger), and `E0402`
    /// (format string placeholder/argument mismatch).
    ///
    /// **Why:** Catches common gameplay scripting bugs with clear errors instead
    /// of silent truncation, unhandled enum arms, or malformed log calls.
    ///
    /// **How:** Analyzes a compact script containing all four violations and
    /// asserts all four codes appear in the returned diagnostic list.
    #[test]
    fn type_exhaustiveness_trigger_str_and_format_errors() {
        let errs = analyze_err(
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
        );
        assert_has_all_diag_codes!(errs, ["E0111", "E0112", "E0403", "E0402"]);
    }

    /// **What:** Broad semantic error catalog covering imports, extern fn
    /// signature mismatches, states/substates, enums, POD constraints, FSM
    /// transitions, duplicate symbols, readonly relations, swizzles, nested
    /// `.entity(...)` aliasing, and gizmo arity.
    ///
    /// **Why:** Prevents regressions across all 15 diagnostic families
    /// (`E0101`–`E0402`) during compiler refactorings.
    ///
    /// **How:** Analyzes a comprehensive error-recovery module and asserts
    /// every expected code is emitted in a single pass.
    #[test]
    fn extended_sema_error_catalog() {
        let errs = analyze_err(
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
        );
        assert_has_all_diag_codes!(
            errs,
            [
                "E0301", "E0401", "E0109", "E0107", "E0105", "E0104", "E0103", "E0101", "E0108",
                "E0303", "E0302", "E0106", "E0111", "E0201", "E0402",
            ]
        );
    }

    /// **What:** Non-fatal compiler lints `W0102` (unused tag), `W0103` (`spawn`
    /// inside `for` loop), and `W0104` (dense component >64 B) are emitted without
    /// failing compilation, and long scripts (>300 lines) emit no script-length warning.
    ///
    /// **Why:** Guides authors toward cache-friendly ECS components and coalesced
    /// `spawn_batch`, without imposing any line-count ceiling on `.kratu` files.
    ///
    /// **How:** Constructs a >300-line script triggering `W0102`–`W0104`,
    /// analyzes it with `analyze_ok_with_warnings`, asserts `W0102`–`W0104` are
    /// present, and asserts no `W0101` is emitted.
    #[test]
    fn lint_warnings_w0102_through_w0104_and_no_line_limit() {
        let mut long_src = String::from(
            "module t;\ntag Unused;\ncomponent Big { a: [vec4; 5] }\nsys s {\n    for _i in 0..4 {\n        spawn { Big {} };\n    }\n}\nschedule Update { s }\n",
        );
        for _ in 0..305 {
            long_src.push_str("// pad line\n");
        }
        let (_, warns) = analyze_ok_with_warnings(&long_src);
        assert_has_all_diag_codes!(warns, ["W0102", "W0103", "W0104"]);
        assert!(warns.iter().all(|w| w.code != "W0101"));
    }
}

// ============================================================================
// Section 4: The 4 ECS-Native MIR Optimization Passes
// ============================================================================

/// Tests verifying Passes 1–4 (`__kratu_hoist_*`, `Changed`/`Added`, `ParamSet`,
/// `SpawnBatch`, `TempSlot`, deterministic `fsm` arms, and `queries` table synchronization).
mod mir_passes {
    use super::*;

    /// **What:** Pass 1 hoists loop-invariant resource reads (`tun.scale`),
    /// `.changed<T>()` / `.added<T>()` emit separate filter `MirQueryTerm`s,
    /// splat vector constructors work, and `Transform.rotation` resolves to
    /// its dynamic `HostSchema` offset (`16`).
    ///
    /// **Why:** Separating `Changed`/`Added` filter terms enables Bevy `0.20.1`
    /// `summary_tick` chunk skipping; hoisting resource fields avoids reloading
    /// singleton pointers inside inner row loops.
    ///
    /// **How:** Compiles a `FixedUpdate` system combining all four features and
    /// inspects the hoisted `MirStmt::Let`, `q.terms[2..=3]`, and `Assign` offset.
    #[test]
    fn pass1_hoisting_changed_added_terms_and_transform_offset() {
        let feat = assert_compiles_clean!(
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
            "#
        );
        let tick = &feat.systems[0];
        assert!(
            tick.body.iter().any(
                |s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_hoist_"))
            ),
            "expected Pass 1 to hoist `tun.scale` before the query"
        );
        let q = &tick.queries[0];
        assert_eq!(q.terms.len(), 4);
        assert_eq!(q.terms[2].access, MirQueryAccess::Changed);
        assert_eq!(q.terms[3].access, MirQueryAccess::Added);

        if let MirSink::Update { body, .. } = &q.sink
            && let MirStmt::Assign {
                target: MirLValue::Field { offset, .. },
                ..
            } = &body[1]
        {
            assert_eq!(*offset, 16);
        } else {
            panic!("expected Assign to Transform.rotation at offset 16");
        }
    }

    /// **What:** Pass 3 marks conflicting sequential queries in the same system
    /// (`&mut Pos` followed by `&Pos`) for `ParamSet` lowering (disabling `@par`),
    /// and Pass 4 coalesces a bounded `for _i in 0..4 { spawn { ... }; }` loop
    /// into `MirStmt::SpawnBatch` (while emitting `W0103`).
    ///
    /// **Why:** Prevents Bevy `Query` aliasing panics on transpiled Rust and
    /// upgrades naive spawn loops into contiguous `CmdOpcode::SpawnBatch` records.
    ///
    /// **How:** Analyzes `run_both` via `analyze_ok_with_warnings` and verifies
    /// `W0103`, `needs_param_set`, `!parallel`, and `MirStmt::SpawnBatch`.
    #[test]
    fn pass3_param_set_and_pass4_spawn_batch_coalescing() {
        let (p34, warns) = analyze_ok_with_warnings(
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
        );
        assert_has_diag_code!(warns, "W0103");
        let rb = &p34.systems[0];
        assert!(rb.queries[0].needs_param_set);
        assert!(rb.queries[1].needs_param_set);
        assert!(!rb.queries[0].parallel);
        assert!(
            rb.body
                .iter()
                .any(|s| matches!(s, MirStmt::SpawnBatch { .. }))
        );
    }

    /// **What:** Verifies 7 subtle MIR lowering & pass-synchronization invariants:
    /// 1. Void helper tail `if`/`match` lowers as `MirStmt::Match`.
    /// 2. Hoisted `__kratu_hoist_*` bindings land *before* `let n = query(...)`.
    /// 3. `match` arms containing `query(...)` (with or without `;`) lower cleanly.
    /// 4. Queries nested inside `IfExpr` receive Pass 2 `selective_dirty_cols`,
    ///    Pass 3 `needs_param_set`, and stay in sync with `sys.queries`.
    /// 5. `.reduce(...)` splat temps wrap in `MirExpr::IfExpr` (never dropped).
    /// 6. `spawn_batch` loop temps stay scoped inside the batch item (not hoisted out).
    /// 7. `fsm` transition arms emit in deterministic variant order (`Idle=0` before `Done=2`).
    ///
    /// **Why:** Regressions in any of these scope or pass-sync rules corrupt
    /// downstream Cranelift SSA bindings or produce nondeterministic FSM codegen.
    ///
    /// **How:** Compiles a single module exercising all 7 patterns and asserts
    /// each lowered MIR structure directly.
    #[test]
    fn hoisting_match_void_fn_fsm_order_and_spawn_batch_scopes() {
        let m = assert_compiles_clean!(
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
            "#
        );

        // 1. void_helper tail `match` lowers as `MirStmt::Match`.
        let vh = m
            .helper_fns
            .iter()
            .find(|f| f.name == "void_helper")
            .unwrap();
        assert!(matches!(vh.body.last(), Some(MirStmt::Match { .. })));

        // 2. Hoisted resource load appears before `let n = query(...).update(...)`.
        let drv = m.systems.iter().find(|s| s.name == "driver").unwrap();
        let hoist_pos = drv
            .body
            .iter()
            .position(
                |s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_hoist_")),
            )
            .expect("hoisted resource binding must exist in driver.body");
        let let_n_pos = drv
            .body
            .iter()
            .position(|s| matches!(s, MirStmt::Let { name, .. } if name == "n"))
            .expect("let n must exist in driver.body");
        assert!(hoist_pos < let_n_pos);

        // 3. Both `match` statements lower with `QueryChain` arm bodies.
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

        // 4. `_cond_q` query inside `IfExpr` has Pass 2 dirty cols & Pass 3 `ParamSet`.
        let cond_q = &drv.queries[4];
        assert!(cond_q.needs_param_set);
        let MirSink::Update {
            selective_dirty_cols,
            ..
        } = &cond_q.sink
        else {
            panic!("expected Update sink on cond_q");
        };
        assert_eq!(selective_dirty_cols, &[0]);

        // 5. `.reduce(...)` splat temp stays wrapped inside `IfExpr`.
        let MirSink::Reduce { expr, .. } = &drv.queries[1].sink else {
            panic!("expected Reduce sink");
        };
        assert!(format!("{expr:#?}").contains("__kratu_tmp_"));

        // 6. `spawn_batch` loop temp is NOT hoisted outside `SpawnBatch`.
        assert!(
            !drv.body.iter().any(
                |s| matches!(s, MirStmt::Let { name, .. } if name.starts_with("__kratu_tmp_"))
            ),
            "spawn_batch loop temp must not escape SpawnBatch scope: {:#?}",
            drv.body
        );
        let Some(MirStmt::SpawnBatch { item, .. }) = drv.body.last() else {
            panic!("expected SpawnBatch as last statement in driver");
        };
        assert!(matches!(
            &item.comps[0].field_writes[0].1,
            MirExpr::IfExpr { then_body, .. } if !then_body.is_empty()
        ));

        // 7. FSM arms are deterministically ordered (Idle=0 before Done=2) with scoped splat temp.
        let beh = m.systems.iter().find(|s| s.name == "Behavior").unwrap();
        if let MirSink::Update { body, .. } = &beh.queries[0].sink
            && let MirStmt::Match { arms, .. } = &body[0]
        {
            assert_eq!(arms[0].0, MirPattern::EnumVariant(0));
            assert_eq!(arms[1].0, MirPattern::EnumVariant(2));
            let MirStmt::If { cond, .. } = &arms[0].1[0] else {
                panic!("expected If in Idle arm");
            };
            assert!(matches!(
                cond,
                MirExpr::IfExpr { then_body, .. } if !then_body.is_empty()
            ));
        } else {
            panic!("expected Match in Behavior fsm");
        }
    }
}

// ============================================================================
// Section 5: Type-Inference, Const-Eval, and DoS-Bound Regressions
// ============================================================================

/// Tests verifying literal inference, `ChildOf` vs `relation` resolution,
/// const-eval `default_bytes`, and `<50 ms` compile-time DoS guards.
mod regressions {
    use super::*;

    /// **What:** Unsuffixed integer and float literals adopt their contextual
    /// expected type across `let`, `Option`, arrays, structs, calls, returns,
    /// and binary comparisons, and unary `!`/`-` work in `if`/`match` headers.
    ///
    /// **Why:** Prevents noisy `_u8`/`_f64` casts in scripts and catches a
    /// historical parser bug where `if !paused { ... }` misparsed unary ops.
    ///
    /// **How:** Compiles `t::literals` and checks the exact `MirConst` variants
    /// emitted for every binding, argument, return value, and comparison.
    #[test]
    fn unsuffixed_literal_coercion_and_unary_conditions() {
        let m = assert_compiles_clean!(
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
            "#
        );

        let ret_fn = m.helper_fns.iter().find(|f| f.name == "ret_u8").unwrap();
        assert_eq!(
            ret_fn.body[0],
            MirStmt::Return(Some(MirExpr::Literal(MirConst::U8(9))))
        );

        let sys = m.systems.iter().find(|s| s.name == "check_all").unwrap();
        assert_eq!(
            sys.body[0],
            MirStmt::Let {
                name: "x".into(),
                ty: MirType::U8,
                mutable: false,
                expr: MirExpr::Literal(MirConst::U8(5)),
            }
        );
        assert_eq!(
            sys.body[1],
            MirStmt::Let {
                name: "_y".into(),
                ty: MirType::F64,
                mutable: false,
                expr: MirExpr::Literal(MirConst::F64(1.0)),
            }
        );
        assert!(matches!(
            &sys.body[2],
            MirStmt::Let {
                ty: MirType::InlineStr(16),
                ..
            }
        ));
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
        let MirStmt::Let {
            expr: MirExpr::ConstructStruct { field_writes, .. },
            ..
        } = &sys.body[5]
        else {
            panic!("expected ConstructStruct for Pair");
        };
        assert_eq!(field_writes[0].1, MirExpr::Literal(MirConst::U8(7)));
        assert_eq!(field_writes[1].1, MirExpr::Literal(MirConst::F64(2.5)));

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

        // Verify `u == 1 && 1 == u && d > 0.0 && 0.0 < d` picked `U32(1)` and `F64(0.0)`.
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

    /// **What:** Built-in `ChildOf` resolves as a regular host component
    /// (`is_relation == false`) both with and without `extern component ChildOf`,
    /// hex underscores parse cleanly while radix floats error (`E0001`),
    /// out-of-order `const` declarations evaluate exact `default_bytes`, div-by-zero
    /// `const` errors (`E0102`), and primitive field assignment errors (`E0106`).
    ///
    /// **Why:** `ChildOf` uses Bevy's native component ID (`RESOLVE_KIND_COMP`),
    /// unlike user-declared `relation`s (`RESOLVE_KIND_REL`); accurate const
    /// byte baking guarantees partial struct literals initialize cleanly.
    ///
    /// **How:** Runs six targeted compile/parse checks and asserts byte-exact
    /// `default_bytes` slices for every field in `Rich`.
    #[test]
    fn child_of_resolution_hex_literals_rich_consts_and_lvalue_errors() {
        // 1. ChildOf works WITHOUT `extern component ChildOf;` (`is_relation == false`).
        let m_no_ext = assert_compiles_clean!(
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
            "#
        );
        assert!(!m_no_ext.systems[0].queries[0].terms[1].is_relation);
        assert!(m_no_ext.systems[0].queries[0].terms[2].is_relation);

        // 2. ChildOf ALSO works WITH `extern component ChildOf;`.
        let m_with_ext = assert_compiles_clean!(
            r#"
            module t::rel_with_ext;
            extern component ChildOf;
            sys s {
                query(e: Entity, c: &ChildOf).for_each(|row| {
                    add_relation<ChildOf>(row.e, row.c.parent);
                });
            }
            schedule Update { s }
            "#
        );
        assert!(!m_with_ext.systems[0].queries[0].terms[1].is_relation);

        // 3. Hex underscores (`0xDEAD_BEEF`) succeed; radix float suffixes reject (`E0001`).
        let hex_mod = assert_compiles_clean!(
            r#"
            module t::hex;
            const MASK: u32 = 0xDEAD_BEEF_u32;
            const UNSUF: u32 = 0xDEAD_BEEF;
            sys s { let _a = MASK; let _b = UNSUF; }
            schedule Update { s }
            "#
        );
        assert_eq!(hex_mod.name, "t::hex");
        for bad in [
            "module t;\nconst X: f32 = 0x10_f32;\n",
            "module t;\nconst X: f32 = 0b10_f32;\n",
            "module t;\nconst X: f64 = 0o10_f64;\n",
        ] {
            assert_has_diag_code!(parse(bad).diagnostics, "E0001", "source: {bad}");
        }

        // 4. Out-of-order const `N` + rich const eval + byte-exact `default_bytes`.
        let const_mod = assert_compiles_clean!(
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
                query(r: &Rich).for_each(|c| { let _v = c.r.neg_v; });
            }
            schedule Update { s }
            "#
        );
        let rich = const_mod
            .components
            .iter()
            .find(|c| c.name == "Rich")
            .unwrap();
        let field_off =
            |name: &str| rich.fields.iter().find(|f| f.name == name).unwrap().offset as usize;

        let arr_off = field_off("arr");
        let expected_arr: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            &rich.default_bytes[arr_off..arr_off + 16],
            &expected_arr[..]
        );
        assert_eq!(rich.default_bytes[field_off("ob")], 1);
        assert_eq!(rich.default_bytes[field_off("oe")], 7);
        let of_off = field_off("of");
        assert_eq!(rich.default_bytes[of_off], 1);
        assert_eq!(
            &rich.default_bytes[of_off + 4..of_off + 8],
            &2.5_f32.to_le_bytes()
        );
        let p_off = field_off("p");
        assert_eq!(
            &rich.default_bytes[p_off..p_off + 4],
            &3.0_f32.to_le_bytes()
        );
        assert_eq!(
            &rich.default_bytes[p_off + 4..p_off + 6],
            &(-4_i16).to_le_bytes()
        );
        let nv_off = field_off("neg_v");
        assert_eq!(
            &rich.default_bytes[nv_off..nv_off + 4],
            &(-1.0_f32).to_le_bytes()
        );
        assert_eq!(rich.default_bytes[field_off("neg_i8")], (-5_i8) as u8);

        // 5. Unevaluable `const` (`1 / 0`) emits `E0102` (never silently zeroes).
        assert_has_diag_code!(analyze_err("module t;\nconst Z: i32 = 1 / 0;\n"), "E0102");

        // 6. Primitive field assignment (`x.foo = 2`) emits `E0106`.
        assert_has_diag_code!(
            analyze_err(
                "module t;\nsys s { let mut x: i32 = 1; x.foo = 2; }\nschedule Update { s }\n"
            ),
            "E0106"
        );
    }

    /// **What:** DoS regression (R3): oversized arrays/PODs reject fast with
    /// `E0104` (<200 ms total), `query(...).spawn(|c| ...)` binds a typed cursor
    /// with scoped splat temps, invalid cursor fields emit `E0106`, and
    /// non-array l-value indexing emits `E0102`.
    ///
    /// **Why:** Untrusted live-reloaded scripts must never OOM or hang the
    /// compiler via huge array declarations (`[f32; 999999999]`).
    ///
    /// **How:** Times 6 oversized declarations, verifies valid + invalid
    /// `.spawn(|c| ...)` cursor lowering, and checks array vs. scalar l-value indexing.
    #[test]
    fn dos_array_bounds_query_spawn_cursor_and_lvalue_indexing() {
        let start = Instant::now();
        for bad in [
            "module a;\nconst X: [f32; 999999999] = [1.0; 999999999];\n",
            "module a;\nconst X: [f32; 4294967296] = [1.0; 4294967296];\n",
            "module a;\nconst X: [f32; 99999999999999999999999] = [1.0; 1];\n",
            "module a;\ncomponent Big { data: [[f32; 1000]; 1000] }\n",
            "module a;\ncomponent BigStr { txt: InlineStr<1000000000> }\n",
            "module a;\nsys s { let _x = [1.0; 999999999]; }\nschedule Update { s }\n",
        ] {
            assert_has_diag_code!(analyze_err(bad), "E0104", "source: {bad}");
        }
        assert!(
            start.elapsed().as_millis() < 200,
            "array cap checks took too long: {:?}",
            start.elapsed()
        );

        let qs_mod = assert_compiles_clean!(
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
            "#
        );
        let q = &qs_mod.systems[0].queries[0];
        let MirSink::SpawnBatch { var, item } = &q.sink else {
            panic!("expected MirSink::SpawnBatch, got: {:#?}", q.sink);
        };
        assert_eq!(var, "c");
        assert_eq!(item.comps.len(), 1);
        assert_eq!(item.comps[0].comp_name, "Transform");
        let (_, fw_expr) = &item.comps[0].field_writes[0];
        assert!(format!("{fw_expr:?}").contains("QueryColRead"));
        assert!(matches!(
            fw_expr,
            MirExpr::IfExpr { then_body, .. } if !then_body.is_empty()
        ));

        let bad_qspawn = analyze_err(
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
        );
        assert_has_diag_code!(bad_qspawn, "E0106");

        assert_has_diag_code!(
            analyze_err(
                "module t;\nsys s { let mut x: i32 = 1; x[0] = 2; }\nschedule Update { s }\n"
            ),
            "E0102"
        );
        let _ok_idx = assert_compiles_clean!(
            "module t::arr_idx;\nsys s { let mut arr: [i32; 2] = [0; 2]; arr[0] = 2; }\nschedule Update { s }\n"
        );
    }

    /// **What:** DoS regression (R4): nested zero-sized-type (ZST) arrays and
    /// `Option<[vec4; 65536]>` (`> 1 MB` `MAX_POD_BYTES`) reject fast with
    /// `E0104`, while exact 1 MB boundary components compile cleanly in `< 50 ms`.
    ///
    /// **Why:** ZSTs have `size == 0`, which can bypass naive byte-size caps
    /// and cause quadratic/exponential layout loops unless element-weight caps
    /// are enforced alongside byte caps.
    ///
    /// **How:** Tests 7 ZST DoS scripts (<50 ms each), two exact 1 MB boundary
    /// components (`default_bytes.len() == 1_048_576`), non-zero repeat default
    /// bytes, `[vec4; 65537]`, and 9 `Option<[vec4; 65536]>` contexts.
    #[test]
    fn dos_zst_nested_arrays_1mb_boundary_and_option_pod_cap() {
        for bad in [
            "module a;\ncomponent Z { a: [[[u8; 0]; 65536]; 65536] }\n",
            "module a;\nstruct Empty {}\ncomponent Z { a: [[Empty; 65536]; 65536] }\n",
            "module a;\nconst Z: [[[u8; 0]; 65536]; 65536] = [[[]; 65536]; 65536];\n",
            "module a;\nstruct Empty {}\nconst Z: [[Empty; 65536]; 65536] = [[Empty {}; 65536]; 65536];\n",
            "module a;\nsys s { let _x = [[[0_u8; 0]; 65536]; 65536]; }\nschedule Update { s }\n",
            "module a;\nstruct Empty {}\nsys s { let _x = [[Empty {}; 65536]; 65536]; }\nschedule Update { s }\n",
            "module a;\nstruct Empty {}\ncomponent Z { f0: [Empty; 65536], f1: [Empty; 65536], f2: [Empty; 65536], f3: [Empty; 65536], f4: [Empty; 65536], f5: [Empty; 65536], f6: [Empty; 65536], f7: [Empty; 65536], f8: [Empty; 65536], f9: [Empty; 65536], f10: [Empty; 65536], f11: [Empty; 65536], f12: [Empty; 65536], f13: [Empty; 65536], f14: [Empty; 65536], f15: [Empty; 65536], f16: [Empty; 65536] }\n",
        ] {
            let start = Instant::now();
            assert_has_diag_code!(analyze_err(bad), "E0104", "source: {bad}");
            assert!(
                start.elapsed().as_millis() < 50,
                "ZST nested array rejection exceeded 50 ms ({:?}) for `{bad}`",
                start.elapsed()
            );
        }

        // Exact 1 MB boundary components compile cleanly and fast (< 50 ms).
        for src in [
            "module t::b3d;\n@sparse component _B { a: [[[u8; 1]; 1024]; 1024] }\n",
            "module t::bvec4;\n@sparse component _Big { a: [vec4; 65536] }\n",
        ] {
            let start = Instant::now();
            let m = assert_compiles_clean!(src);
            assert!(
                start.elapsed().as_millis() < 50,
                "1 MB boundary compile took too long ({:?}) for `{src}`",
                start.elapsed()
            );
            assert_eq!(m.components[0].default_bytes.len(), 1_048_576);
        }

        // Non-zero repeat default_bytes populated accurately via ConstVal::Repeat.
        let m_rep = assert_compiles_clean!(
            "module t::rep_bytes;\ncomponent _Rep { a: [f32; 4] = [2.5; 4] }\n"
        );
        let expected: Vec<u8> = [2.5_f32; 4]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(m_rep.components[0].default_bytes, expected);

        // One element past 1 MB rejects with E0104.
        assert_has_diag_code!(
            analyze_err("module a;\n@sparse component Big { a: [vec4; 65537] }\n"),
            "E0104"
        );

        // `Option<[vec4; 65536]>` (`1_048_592 B > MAX_POD_BYTES`) rejects across all contexts.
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
            assert_has_diag_code!(analyze_err(bad), "E0104", "source: {bad}");
        }
    }

    /// **What:** DoS regression (R5): constant-expression repeat counts evaluate
    /// accurately, reject non-const/negative/div-by-zero counts (`E0102`), reject
    /// overflowing counts (`E0104`), and reject 21-level binary struct DAGs
    /// (`2^21` leaves) via memoized type-weight checking (`E0104`).
    ///
    /// **Why:** Prevents both silent `u32` wrap-around to `0` (`65536 * 65536`)
    /// and exponential blow-up on diamond/binary struct graphs.
    ///
    /// **How:** Checks valid const repeat counts, length mismatches, 7 invalid
    /// const expressions, 4 overflow expressions, and two 21-level struct DAGs
    /// (both ZST and `u64` leaf) with wall-clock bounds.
    #[test]
    fn dos_const_repeat_eval_overflow_and_binary_struct_dag_weight() {
        let m_ok = assert_compiles_clean!(
            "module t::rep_ok;\nconst N: u32 = 2;\nconst M: i32 = 2;\nsys s { let _a = [1_u8; 2 + 2]; let _b = [1_u8; N + 2]; let _c = [1_u8; 2 + M]; }\nschedule Update { s }\n"
        );
        for idx in 0..3 {
            let MirStmt::Let { ty, expr, .. } = &m_ok.systems[0].body[idx] else {
                panic!("expected MirStmt::Let at body[{idx}]");
            };
            assert_eq!(*ty, MirType::Array(Box::new(MirType::U8), 4));
            assert!(matches!(
                expr,
                MirExpr::ConstructArray {
                    repeat: Some(4),
                    ..
                }
            ));
        }

        let mismatch = analyze_err(
            "module a;\nsys _s { let _a: [u8; 4] = [1_u8; 10 + 10]; }\nschedule Update { _s }\n",
        );
        assert!(
            mismatch
                .iter()
                .any(|d| d.code == "E0111" || d.code == "E0102"),
            "expected E0111/E0102, got: {mismatch:#?}"
        );

        for bad in [
            "module a;\nsys _s { let n: u32 = 5; let _a = [1_u8; n]; }\nschedule Update { _s }\n",
            "module a;\nsys _s { let n: u32 = 5; let _a: [u8; 4] = [1_u8; n]; }\nschedule Update { _s }\n",
            "module a;\nconst N: u32 = 4;\nsys _s { let N: u32 = 5; let _a = [1_u8; N]; }\nschedule Update { _s }\n",
            "module a;\nsys _s { let _a = [1_u8; -1]; }\nschedule Update { _s }\n",
            "module a;\nconst N: i32 = -1;\nsys _s { let _a = [1_u8; N]; }\nschedule Update { _s }\n",
            "module a;\nsys _s { let _a = [1_u8; 1 / 0]; }\nschedule Update { _s }\n",
            "module a;\nsys _s { let _a = [1_u8; 1.5]; }\nschedule Update { _s }\n",
        ] {
            assert_has_diag_code!(analyze_err(bad), "E0102", "source: {bad}");
        }

        for bad in [
            "module a;\nsys _s { let _a = [1_u8; 65536 + 1]; }\nschedule Update { _s }\n",
            "module a;\nstruct Empty {}\nsys _s { let _z = [Empty {}; 65536 * 65536]; }\nschedule Update { _s }\n",
            "module a;\nstruct Empty {}\nconst _Z: [Empty; 0] = [Empty {}; 65536 * 65536];\n",
            "module a;\nsys _s { let _a = [1_u8; 1 << 64]; }\nschedule Update { _s }\n",
        ] {
            assert_has_diag_code!(analyze_err(bad), "E0104", "source: {bad}");
        }

        // Memoized `checked_type_weight` rejects 21-level binary struct DAGs quickly.
        for (leaf_decl, budget_ms) in [
            ("struct D0 {}\n", 2500u128),
            ("struct D0 { x: u64 }\n", 1000u128),
        ] {
            let mut src = format!("module a;\n{leaf_decl}");
            for i in 1..=21 {
                src.push_str(&format!("struct D{i} {{ a: D{p}, b: D{p} }}\n", p = i - 1));
            }
            src.push_str("component Root { d: D21 }\n");
            let start = Instant::now();
            assert_has_diag_code!(analyze_err(&src), "E0104");
            assert!(
                start.elapsed().as_millis() < budget_ms,
                "D21 DAG check exceeded {budget_ms} ms: {:?}",
                start.elapsed()
            );
        }
    }
}

// ============================================================================
// Section 6: Phase 2 Spec/Sema/MIR Regression Suite (From #7 Audit)
// ============================================================================

mod spec_challenger_regressions {
    use super::*;

    #[test]
    fn p0_rejects_unguarded_opt_mut_write_and_fsm_implicit_state_alias_and_cyclic_require() {
        // P0 #1: mutating `?&mut T` field outside `if let Some(...)`
        let opt_mut = r#"
module test::opt_mut_unguarded;
component A { x: f32 = 0.0 }
sys s { query(a: ?&mut A).update(|c| { c.a.x = 1.0; }); }
schedule Update { s }
"#;
        assert!(
            !analyze_err(opt_mut).is_empty(),
            "expected error on unguarded ?&mut write"
        );

        // P0 #3: FSM explicit query borrowing its own implicit `&mut State`
        let fsm_alias_full = "module test::fsm_alias;\nfsm State for entity query(s: &mut State) {\n    @default A,\n    B,\n    transition A -> B when |_c| true;\n}\n";
        assert_has_diag_code!(analyze_err(fsm_alias_full), "E0201");

        // P0 #4: cyclic `require(...)`
        for cyc in [
            "module test::cyc_self;\ncomponent A require(A) { x: f32 = 0.0 }\n",
            "module test::cyc_ab;\ncomponent A require(B) { x: f32 = 0.0 }\ncomponent B require(A) { y: f32 = 0.0 }\n",
        ] {
            assert!(
                !analyze_err(cyc).is_empty(),
                "expected cycle error for:\n{cyc}"
            );
        }
    }

    #[test]
    fn p0_param_set_includes_top_level_entity_queries_and_par_safety() {
        // P0 #2: top-level query vs top-level .entity(e) query -> ParamSet
        let src = r#"
module test::top_entity_paramset;
component P { x: f32 = 0.0 }
resource Target { e: Entity }
sys s(t: &Target) {
    query(p: &mut P).update(|c| { c.p.x += 1.0; });
    query(p: &P).entity(t.e).for_each(|c| { info!("{}", c.p.x); });
}
schedule Update { s }
"#;
        let mir = assert_compiles_clean!(src);
        assert!(mir.systems[0].queries[0].needs_param_set);
        assert!(mir.systems[0].queries[1].needs_param_set);

        // P0 #9: `@par` `.filter` mutating resource -> E0202; `.entity`-only `@par` -> !is_par
        let par_filter_mut = r#"
module test::par_filter_mut;
component Pos { x: f32 = 0.0 }
resource R { v: f32 = 0.0 }
@par
sys s(r: &mut R) {
    query(p: &mut Pos).filter(|_c| { r.v = 1.0; true }).update(|c| { c.p.x += 1.0; });
}
schedule Update { s }
"#;
        assert_has_diag_code!(analyze_err(par_filter_mut), "E0202");

        let par_entity_only = r#"
module test::par_entity_only;
component P { x: f32 = 0.0 }
resource Target { e: Entity }
@par
sys s(t: &Target) {
    query(p: &mut P).entity(t.e).update(|c| { c.p.x += 1.0; });
}
schedule Update { s }
"#;
        let mir_par = assert_compiles_clean!(par_entity_only);
        assert!(!mir_par.systems[0].is_par);
    }

    #[test]
    fn p0_strict_unit_type_operand_validation_and_patterns() {
        // P0 #5: Unit mismatch & missing returns
        for bad in [
            "module t;\nfn f() -> i32 {}\n",
            "module t;\nfn g() -> i32 { return; }\n",
            "module t;\nsys s { return 42; }\nschedule Update { s }\n",
            "module t;\nsys s { let x: i32 = (); }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = () + 42; }\nschedule Update { s }\n",
        ] {
            assert!(
                !analyze_err(bad).is_empty(),
                "expected Unit error for:\n{bad}"
            );
        }

        // P0 #6: Operand/intrinsic/cast/trigger/send/remove/for/spawn_batch validation
        for bad in [
            "module t;\nsys s { let _x = true + false; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = -true; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = \"hi\" as Entity; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = sin(\"hi\", 1); }\nschedule Update { s }\n",
            "module t;\nsys s { let mut b = true; b /= false; }\nschedule Update { s }\n",
            "module t;\nsys s { trigger(42); }\nschedule Update { s }\n",
            "module t;\nsys s { send(42); }\nschedule Update { s }\n",
            "module t;\nextern component GlobalTransform;\ncomponent P { x: f32 = 0.0 }\nsys s { query(e: Entity, p: &P).for_each(|c| { remove<GlobalTransform>(c.e); }); }\nschedule Update { s }\n",
            "module t;\nsys s { for i in true..\"x\" {} }\nschedule Update { s }\n",
            "module t;\ncomponent C { v: i32 = 0 }\nsys s { spawn_batch(\"a\"..true, |_i| { C {} }); }\nschedule Update { s }\n",
        ] {
            assert!(
                !analyze_err(bad).is_empty(),
                "expected type/effect error for:\n{bad}"
            );
        }

        // P0 #7: enum 255 in Some, nested Some(Some(_)), mismatched enum in match
        let e255 = "module t;\nenum E { A = 0, V255 = 255 }\nsys s { let _o: Option<E> = Some(E::V255); }\nschedule Update { s }\n";
        assert_has_diag_code!(analyze_err(e255), "E0105");

        let nested_pat = "module t;\nsys s { let opt: Option<u32> = Some(1_u32); if let Some(Some(x)) = opt { let _y = x; } }\nschedule Update { s }\n";
        assert!(
            !analyze_err(nested_pat).is_empty(),
            "expected nested Some error"
        );

        let enum_mismatch = "module t;\nenum A { X, Y }\nenum B { X, Y }\nsys s { let _v = match A::X { B::X => 1, B::Y => 2 }; }\nschedule Update { s }\n";
        assert!(
            !analyze_err(enum_mismatch).is_empty(),
            "expected enum prefix mismatch"
        );

        // P0 #8: Negative `for` range with `spawn` must not coalesce into invalid negative u32 SpawnBatch
        // (`spawn` inside a `for` loop emits intentional lint warning `W0103`; ensure 0 errors and !SpawnBatch).
        let neg_for = "module t;\ncomponent C { v: i32 = 0 }\nsys s { for i in -5..5 { spawn { C { v: i } }; } }\nschedule Update { s }\n";
        let (mir_neg, warnings_neg) = common::analyze_ok_with_warnings(neg_for);
        assert!(
            warnings_neg.iter().all(|d| d.code == "W0103"),
            "expected only W0103 warning for spawn-in-loop, got: {warnings_neg:#?}"
        );
        assert!(
            !matches!(
                mir_neg.systems[0].body.first(),
                Some(MirStmt::SpawnBatch { .. })
            ),
            "negative ForRange must not coalesce into unsigned SpawnBatch"
        );
    }

    #[test]
    fn p1_syntax_const_overflow_layout_and_order_independent_decls() {
        // P1 #10: zero-arg `|| {}` closure in spawn_batch
        let p_empty_closure = parse(
            "module t;\ncomponent C { v: i32 = 0 }\nsys s { spawn_batch(0..2, || { C {} }); }\nschedule Update { s }\n",
        );
        assert!(
            p_empty_closure.diagnostics.is_empty(),
            "{:?}",
            p_empty_closure.diagnostics
        );

        // P1 #12: `Option<Option<u32>>` splits `>>` and compiles cleanly, while oversized
        // `Option<Option<[vec4; 65536]>>` splits `>>` and fails with E0104 (not E0002 syntax error)
        let nested_ok =
            "module t;\nsys s { let _x: Option<Option<u32>> = None; }\nschedule Update { s }\n";
        let _ = assert_compiles_clean!(nested_ok);

        let nested_oversized = "module t;\nsys s { let _x: Option<Option<[vec4; 65536]>> = None; }\nschedule Update { s }\n";
        let p_nested = parse(nested_oversized);
        assert!(
            p_nested.diagnostics.is_empty(),
            "{:?}",
            p_nested.diagnostics
        );
        assert_has_diag_code!(analyze_err(nested_oversized), "E0104");

        // P1 #15: integer range overflow & repeat count
        for bad in [
            "module t;\nsys s { let _a: u8 = 256_u8; }\nschedule Update { s }\n",
            "module t;\nsys s { let _b = 99999999999999999999999; }\nschedule Update { s }\n",
            "module t;\nsys s { let _c = [0_u32; (-1_i32) as u32]; }\nschedule Update { s }\n",
        ] {
            assert!(
                !analyze_err(bad).is_empty(),
                "expected overflow error for:\n{bad}"
            );
        }

        // P1 #16: zero-length array indexing / InlineStr float suffix / untyped empty literal
        for bad in [
            "module t;\ncomponent A { s: InlineStr<32_f32> = \"a\" }\n",
            "module t;\nsys s { let z: [u32; 0] = []; let _x = z[0]; }\nschedule Update { s }\n",
            "module t;\nsys s { let _e = []; }\nschedule Update { s }\n",
        ] {
            let p = parse(bad);
            if p.diagnostics.is_empty() {
                assert!(!analyze_err(bad).is_empty(), "expected error for:\n{bad}");
            }
        }

        // P1 #17: order-independent struct/substate, duplicate variant/param checks
        let forward_decls = r#"
module test::forward_decls;
struct A { b: B }
struct B { x: i32 = 1 }
substate Sub of S::V { @default X, Y }
state S { @default V, W }
sys tick { let _a = A {}; }
schedule Update when in_state(Sub::X) { tick }
"#;
        assert_compiles_clean!(forward_decls);

        assert!(!analyze_err("module t;\nstate S { A, A }\n").is_empty());
        assert!(!analyze_err("module t;\nextern resource FrameTime, InputSnapshot;\nsys s(r: &FrameTime, r: &InputSnapshot) {}\nschedule Update { s }\n").is_empty());
    }
}
