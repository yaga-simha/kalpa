//! `hotpath` CPU and allocation profiling harness for flagship Kratu fixtures (`cube`, `arena`, `orbital_td`, `coliseum`).

#![cfg(feature = "profiling")]
#![forbid(unsafe_code)]

mod common;

#[global_allocator]
static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

const CUBE_SCRIPT: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const ORBITAL_TD_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/orbital_td.kratu");
const COLISEUM_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/coliseum.kratu");

#[test]
fn profile_flagship_fixtures() {
    let mut schema = common::standard_host_schema().clone();
    schema.components.push(
        common::HostTypeBuilder::new("CameraParams", 0xCA3E_AA01, 32, 16)
            .field("clear_color", kratu::mir::MirType::Vec4, 0)
            .field("fov_deg", kratu::mir::MirType::F32, 16)
            .field("near", kratu::mir::MirType::F32, 20)
            .field("far", kratu::mir::MirType::F32, 24)
            .field("active", kratu::mir::MirType::U8, 28)
            .build(),
    );
    let schema = &schema;
    let syms = common::HostSymTable::standard();
    let lint_cfg = kratu::lint::LintConfig::default();

    let fixtures = [
        ("cube", CUBE_SCRIPT),
        ("arena", ARENA_SCRIPT),
        ("orbital_td", ORBITAL_TD_SCRIPT),
        ("coliseum", COLISEUM_SCRIPT),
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
