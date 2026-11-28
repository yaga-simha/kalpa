#![forbid(unsafe_code)]
//! End-to-end `kratu::parse -> kratu::analyze -> kratu::compile_jit` pipeline tests.
//!
//! # Compiler Layers Verified Here
//!
//! Unlike `frontend_blueprints.rs` (CST/sema/MIR only) and `jit_codegen.rs`
//! (hand-built MIR -> Cranelift), every test here feeds real `.kratu` source
//! text all the way through parsing, semantic analysis, the 4 ECS MIR passes,
//! and `cranelift-jit` machine-code generation:
//!
//! ```text
//!  .kratu text ─▶ parse ─▶ analyze_with_warnings ─▶ verify_query_sync ─▶ compile_jit_with_clif ─▶ CLIF audit
//! ```
//!
//! # How the Harness Works
//!
//! All tests share `common::run_full_pipeline`, `common::standard_host_schema`,
//! `common::HostSymTable::standard`, and `common::BLUEPRINT_{1,2,3}` so changes
//! to the host schema or blueprints stay in one place.
//!
//! # How to Add a New E2E Test
//!
//! Call `common::run_full_pipeline("my_label", src)` with a self-contained
//! `.kratu` module, assert on `compiled.metadata` and any targeted CLIF
//! section (`common::clif_fn_section`), and run `cargo test -p kratu --test e2e_pipeline`.

mod common;

use common::{
    BLUEPRINT_1, BLUEPRINT_2, BLUEPRINT_3, HostSymTable, MirModuleBuilder, SystemBuilder, arr_ty,
    assert_clif_has, clif_fn_section, compile_clean_clif, let_typed, lit, run_full_pipeline,
    standard_host_schema,
};
use kratu::mir::{MirConst, MirExpr, MirType};
use kratu::{analyze, compile_jit, parse};

// ============================================================================
// Section 1: Canonical Blueprints 1–3 Full Pipeline
// ============================================================================

mod blueprints {
    use super::*;

    /// **What:** All three canonical Kratu blueprints (`sandbox::cube`,
    /// `demo::arena`, `demo::hologram_field`) pass the entire pipeline from
    /// source text to verified machine code with zero errors, zero warnings,
    /// synced MIR queries, and zero-trap / zero-libc CLIF.
    ///
    /// **Why:** Proves the frontend, MIR passes, and JIT backend agree on every
    /// language construct used by the three flagship showcase scripts.
    ///
    /// **How:** Runs `run_full_pipeline` on `BLUEPRINT_1`, `BLUEPRINT_2`, and
    /// `BLUEPRINT_3`, asserting module names, exported system lists, and
    /// observer counts in `CompiledKratuModule::metadata`.
    #[test]
    fn blueprints_1_2_3_full_pipeline_parse_analyze_compile_jit() {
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
}

// ============================================================================
// Section 2: Large Repeat-Array Loop Lowering & Compile-Latency Budget
// ============================================================================

mod repeat_arrays {
    use super::*;

    /// **What:** Large repeat arrays (`[0_u8; 65536]`), ZST repeat arrays
    /// (`[Empty {}; 65536]`), and empty/zero-repeat MIR edge cases emit an IR
    /// loop rather than 65,536 unrolled stores and compile in `< 15 ms`.
    ///
    /// **Why:** Unrolling a 65,536-element repeat initializer explodes Cranelift
    /// IR size and breaks the `< 15 ms` live-reload latency budget.
    ///
    /// **How:** Compiles a Kratu script with `65536`-element `u8` and ZST repeat
    /// arrays, verifies `< 15 ms` latency, `65536` loop bound, and `< 128`
    /// `store ` instructions in `fill_arrays`; then compiles a synthetic edge
    /// MIR module testing `elems: []` with `repeat: Some(65536)` and `repeat: Some(0)`.
    #[test]
    fn large_repeat_array_zst_and_edge_mir_compile_under_15ms() {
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
        assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
        let mir = analyze(&parsed, standard_host_schema()).expect("sema");

        let (compiled, clif, elapsed_ms) = compile_clean_clif(&mir);
        println!("[large_repeat_65536] compile_jit={elapsed_ms:.3} ms");
        assert!(
            elapsed_ms < 15.0,
            "large repeat array JIT compile exceeded 15 ms: {elapsed_ms:.3} ms"
        );
        assert_eq!(compiled.metadata.name, "test::repeat_arrays");

        let sys_sec = clif_fn_section(&clif, "fill_arrays");
        assert_clif_has!(sys_sec, "65536", "expected loop upper bound 65536 in CLIF");
        let store_count = sys_sec
            .lines()
            .filter(|l| l.trim_start().starts_with("store "))
            .count();
        assert!(
            store_count < 128,
            "expected IR loop rather than unrolled stores, got {store_count} store instructions"
        );

        // Edge MIR cases: `elems: []` with `repeat: Some(65536)` and `repeat: Some(0)`.
        let edge_mir = MirModuleBuilder::new("test::repeat_mir_edges")
            .system(SystemBuilder::new("edges").stmts([
                let_typed(
                    "empty_rep",
                    arr_ty(MirType::U8, 65536),
                    MirExpr::ConstructArray {
                        elem_ty: MirType::U8,
                        elems: vec![],
                        repeat: Some(65536),
                    },
                ),
                let_typed(
                    "zero_rep",
                    arr_ty(MirType::U32, 0),
                    MirExpr::ConstructArray {
                        elem_ty: MirType::U32,
                        elems: vec![lit(MirConst::U32(9))],
                        repeat: Some(0),
                    },
                ),
            ]))
            .build();
        let (_, _, edge_ms) = compile_clean_clif(&edge_mir);
        assert!(edge_ms < 15.0, "edge MIR took {edge_ms:.3} ms");
    }
}

// ============================================================================
// Section 3: Built-In `ChildOf` Hierarchy Relations & Top-Level `compile_jit`
// ============================================================================

mod relations {
    use super::*;

    /// **What:** Built-in `ChildOf` parenting (`add_relation<ChildOf>`,
    /// `remove_relation<ChildOf>`, `&ChildOf` query with `.parent` access, and
    /// `Option<Entity>` parent lookup) compiles end-to-end through both
    /// `compile_jit_with_clif` and the top-level `kratu::compile_jit` API.
    ///
    /// **Why:** `ChildOf` is a native host component with special relation
    /// command lowering; testing both entry points ensures the production
    /// `kratu::compile_jit` facade stays exercised end-to-end.
    ///
    /// **How:** Runs `run_full_pipeline` on `test::child_of_rel`, checks
    /// `system_names` and `kalpa_module_init` in CLIF, and compiles again
    /// directly via `kratu::compile_jit`.
    #[test]
    fn child_of_add_remove_relation_and_top_level_compile_jit() {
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
        assert_clif_has!(&clif, "kalpa_module_init", "expected init_func in CLIF");

        // Also exercise the top-level production `kratu::compile_jit` facade directly.
        let parsed = parse(src);
        let mir = analyze(&parsed, standard_host_schema()).expect("analyze");
        let syms = HostSymTable::standard();
        let c2 = compile_jit(&mir, syms.as_slice()).expect("compile_jit");
        assert_eq!(c2.metadata.name, "test::child_of_rel");
    }
}
