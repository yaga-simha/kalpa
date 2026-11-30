#![forbid(unsafe_code)]
//! Opt-in `hotpath` CPU & allocation profiling harness for `kratu_lsp`.
//!
//! Run with:
//! `cargo test --profile profiling -p kratu_lsp --features profiling -- --nocapture`
//! `cargo test --profile profiling -p kratu_lsp --features profiling-alloc -- --nocapture`

#[cfg(feature = "profiling")]
mod prof {
    use kratu_lsp::LspState;
    use serde_json::{Value, json};

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

    const ECS_SCRIPT: &str =
        include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
    const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
    const SIMD_SCRIPT: &str =
        include_str!("../../../examples/sandbox/assets/scripts/features/05_parallel_simd.kratu");

    fn cursor_pos(src: &str, needle: &str) -> Value {
        let offset = src
            .find(needle)
            .unwrap_or_else(|| panic!("missing needle `{needle}`"));
        let line_start = src[..offset].rfind('\n').map_or(0, |i| i + 1);
        let line = src[..offset].matches('\n').count();
        let character = src[line_start..offset].encode_utf16().count();
        json!({ "line": line, "character": character })
    }

    #[test]
    fn hotpath_profile_lsp_operations() {
        let _guard = hotpath::HotpathGuardBuilder::new("kratu_lsp").build();

        let mut state = LspState::new();
        for _ in 0..10 {
            let _ = LspState::new();
        }

        for _ in 0..20 {
            let _ = state.upsert("file:///01_ecs_queries.kratu".into(), ECS_SCRIPT.into());
            let _ = state.upsert("file:///arena.kratu".into(), ARENA_SCRIPT.into());
            let _ = state.upsert("file:///05_parallel_simd.kratu".into(), SIMD_SCRIPT.into());
        }

        let ecs_hover = json!({
            "textDocument": { "uri": "file:///01_ecs_queries.kratu" },
            "position": cursor_pos(ECS_SCRIPT, "surf.emissive"),
        });
        let ecs_comp = json!({
            "textDocument": { "uri": "file:///01_ecs_queries.kratu" },
            "position": cursor_pos(ECS_SCRIPT, "with<Mover>()"),
        });
        let ecs_def = json!({
            "textDocument": { "uri": "file:///01_ecs_queries.kratu" },
            "position": cursor_pos(ECS_SCRIPT, "clamp_lane_speed(st.speed, mult)"),
        });
        let ecs_sym = json!({ "textDocument": { "uri": "file:///01_ecs_queries.kratu" } });

        let simd_hover = json!({
            "textDocument": { "uri": "file:///05_parallel_simd.kratu" },
            "position": cursor_pos(SIMD_SCRIPT, "tf.translation"),
        });
        let simd_comp = json!({
            "textDocument": { "uri": "file:///05_parallel_simd.kratu" },
            "position": cursor_pos(SIMD_SCRIPT, "with<SimdParticle>()"),
        });
        let simd_def = json!({
            "textDocument": { "uri": "file:///05_parallel_simd.kratu" },
            "position": cursor_pos(SIMD_SCRIPT, "integrate_simd_ring,"),
        });
        let simd_sym = json!({ "textDocument": { "uri": "file:///05_parallel_simd.kratu" } });

        for _ in 0..200 {
            assert!(
                state
                    .handle_request("textDocument/hover", &ecs_hover)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/completion", &ecs_comp)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/definition", &ecs_def)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/documentSymbol", &ecs_sym)
                    .is_some()
            );

            assert!(
                state
                    .handle_request("textDocument/hover", &simd_hover)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/completion", &simd_comp)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/definition", &simd_def)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/documentSymbol", &simd_sym)
                    .is_some()
            );
        }
    }
}
