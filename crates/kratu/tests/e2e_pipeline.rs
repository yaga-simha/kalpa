#![forbid(unsafe_code)]
//! End-to-end `kratu::parse -> kratu::analyze -> kratu::compile_jit` pipeline tests.
//!
//! # Intent
//!
//! Verify the complete vertical compiler pipeline from raw `.kratu` source text through
//! CST parsing, semantic analysis, the 4 zero-magic ECS MIR passes, and `cranelift-jit`
//! machine code generation.
//!
//! # How It Delivers
//!
//! Unlike the frontend suite (CST/sema/MIR only) and `jit_codegen.rs`
//! (hand-built MIR -> Cranelift), every test here feeds real `.kratu` source
//! text all the way through parsing, semantic analysis, the 4 ECS MIR passes,
//! and `cranelift-jit` machine-code generation:
//!
//! ```text
//!  .kratu text ─▶ parse ─▶ analyze_with_warnings ─▶ verify_query_sync ─▶ compile_jit_with_clif ─▶ CLIF audit
//! ```
//!
//! All tests share `common::run_full_pipeline`, `common::standard_host_schema`,
//! `common::HostSymTable::standard`, and the showcase scripts in `common` so changes
//! to the host schema or showcase scripts stay in one place.
//!
//! # Constraints & Order of Operations
//!
//! - Zero parse errors, zero sema errors, and zero warnings are enforced before JIT compilation.
//! - `common::verify_query_sync` verifies MIR query tables match embedded statements/expressions.
//! - `common::assert_clif_clean` audits every generated function for zero traps and zero `libc`.
//! - Large repeat-array compilation must stay under `< 15.0 ms` (using IR loops instead of unrolling).
//!
//! # Outcomes
//!
//! Proves the frontend, MIR optimization passes, and Cranelift JIT backend agree end-to-end
//! on the showcase scripts, large stack arrays, and built-in `ChildOf` relationships.
//!
//! # Examples
//!
//! ```rust,ignore
//! let (compiled, clif) = common::run_full_pipeline("my_label", src);
//! assert_eq!(compiled.metadata.name, "my::module");
//! assert_clif_has!(&clif, "kalpa_module_init", "expected init export");
//! ```

mod common;

use common::{
    COMBAT_ARENA_SCRIPT, CUBE_SANDBOX_SCRIPT, HOLOGRAM_FIELD_SCRIPT, HostSymTable,
    MirModuleBuilder, SystemBuilder, arr_ty, assert_clif_has, clif_fn_section, compile_clean_clif,
    let_typed, lit, run_full_pipeline, standard_host_schema,
};
use kratu::mir::{MirConst, MirExpr, MirType};
use kratu::{analyze, compile_jit, parse};

// ============================================================================
// Section 1: Showcase Scripts Full Pipeline
// ============================================================================

/// End-to-end compilation tests for the showcase `.kratu` scripts from source text.
mod showcase_scripts {
    use super::*;

    /// **What:** All three showcase Kratu scripts (`sandbox::cube`,
    /// `demo::arena`, `demo::hologram_field`) pass the entire pipeline from
    /// source text to verified machine code with zero errors, zero warnings,
    /// synced MIR queries, and zero-trap / zero-libc CLIF.
    ///
    /// **Why:** Proves the frontend, MIR passes, and JIT backend agree on every
    /// language construct used by the three flagship showcase scripts.
    ///
    /// **How:** Runs `run_full_pipeline` on the cube sandbox, combat arena, and
    /// hologram field fixtures, asserting module names, exported system lists, and
    /// observer counts in `CompiledKratuModule::metadata`.
    #[test]
    fn showcase_scripts_full_pipeline_parse_analyze_compile_jit() {
        let (cube, _) = run_full_pipeline("cube_sandbox", CUBE_SANDBOX_SCRIPT);
        assert_eq!(cube.metadata.name, "sandbox::cube");
        assert_eq!(
            cube.metadata.system_names,
            vec!["setup_scene", "orbit_cubes", "verify_scene"]
        );

        let (arena, _) = run_full_pipeline("combat_arena", COMBAT_ARENA_SCRIPT);
        assert_eq!(arena.metadata.name, "demo::arena");
        assert!(arena.metadata.system_names.contains(&"AiState".to_owned()));
        assert_eq!(arena.metadata.observer_names.len(), 3);

        let (field, _) = run_full_pipeline("hologram_field", HOLOGRAM_FIELD_SCRIPT);
        assert_eq!(field.metadata.name, "demo::hologram_field");
        assert_eq!(
            field.metadata.system_names,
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

/// End-to-end tests ensuring large `[T; N]` repeat arrays emit IR loops in `< 15 ms`.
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

/// End-to-end tests for built-in `ChildOf` relationships and the top-level `kratu::compile_jit` API.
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
