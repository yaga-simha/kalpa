//! `hotpath` CPU and allocation profiling harness for flagship Kratu fixtures.

#![cfg(feature = "profiling")]
#![forbid(unsafe_code)]

mod common;

#[global_allocator]
static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

const ECS_QUERIES_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const PHYSICS_UI_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/combined/physics_ui_sandbox.kratu");
const COMPILER_MEGA_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/stress/stress_compiler_mega.kratu");

extern "C" fn stub_leaf() {}

#[test]
fn profile_flagship_fixtures() {
    let manifest_schema = kratu::HostSchema::from_manifest_json(include_str!(
        "../../../.kalpa/schema_manifest.json"
    ))
    .expect("parse schema_manifest.json");
    let schema = &manifest_schema;
    let base_syms = common::HostSymTable::standard();
    let mut syms: Vec<(&str, *const u8)> = base_syms.as_slice().to_vec();
    for fn_sig in &manifest_schema.extern_fns {
        if !fn_sig.symbol.is_empty() && syms.iter().all(|(name, _)| *name != fn_sig.symbol) {
            syms.push((fn_sig.symbol.as_str(), stub_leaf as *const u8));
        }
    }
    let lint_cfg = kratu::lint::LintConfig::default();

    let fixtures = [
        ("ecs_queries", ECS_QUERIES_SCRIPT),
        ("arena", ARENA_SCRIPT),
        ("physics_ui_sandbox", PHYSICS_UI_SCRIPT),
        ("stress_compiler_mega", COMPILER_MEGA_SCRIPT),
    ];

    // Warm up one-time initialization if any? No — measure cold-to-steady flagship iterations directly.
    let _guard = hotpath::HotpathGuardBuilder::new("kratu_flagship_profile")
        .functions_limit(40)
        .build();

    for &(name, src) in &fixtures {
        for _ in 0..5 {
            let parsed = kratu::parse(src);
            assert!(
                parsed
                    .diagnostics
                    .iter()
                    .all(|d| d.severity != kratu::Severity::Error),
                "{name} parse errors: {:?}",
                parsed.diagnostics
            );
            let (mir, _warns) = kratu::sema::analyze_with_warnings(&parsed, schema)
                .unwrap_or_else(|e| panic!("{name} sema errors: {e:?}"));
            let _jit = kratu::compile_jit(&mir, syms.as_slice())
                .unwrap_or_else(|e| panic!("{name} jit failed: {e:?}"));
            let _wasm =
                kratu::compile_wasm(&mir).unwrap_or_else(|e| panic!("{name} wasm failed: {e:?}"));
            let _rs = kratu::transpile::transpile_rust_unformatted(&mir)
                .unwrap_or_else(|e| panic!("{name} transpile failed: {e:?}"));
            let _fmt =
                kratu::format_kratu(src).unwrap_or_else(|e| panic!("{name} format failed: {e:?}"));
            let _lint = kratu::lint_kratu(src, schema, &lint_cfg);
        }
    }
}
