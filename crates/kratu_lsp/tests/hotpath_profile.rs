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

    const CUBE_SCRIPT: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
    const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
    const COLISEUM_SCRIPT: &str =
        include_str!("../../../examples/sandbox/assets/scripts/games/coliseum.kratu");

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
            let _ = state.upsert("file:///cube.kratu".into(), CUBE_SCRIPT.into());
            let _ = state.upsert("file:///arena.kratu".into(), ARENA_SCRIPT.into());
            let _ = state.upsert("file:///coliseum.kratu".into(), COLISEUM_SCRIPT.into());
        }

        let cube_hover = json!({
            "textDocument": { "uri": "file:///cube.kratu" },
            "position": cursor_pos(CUBE_SCRIPT, "surf.base_color"),
        });
        let cube_comp = json!({
            "textDocument": { "uri": "file:///cube.kratu" },
            "position": cursor_pos(CUBE_SCRIPT, "with<Cube>()"),
        });
        let cube_def = json!({
            "textDocument": { "uri": "file:///cube.kratu" },
            "position": cursor_pos(CUBE_SCRIPT, "pulse_01(t, 1.8)"),
        });
        let cube_sym = json!({ "textDocument": { "uri": "file:///cube.kratu" } });

        let col_hover = json!({
            "textDocument": { "uri": "file:///coliseum.kratu" },
            "position": cursor_pos(COLISEUM_SCRIPT, "tf.translation"),
        });
        let col_comp = json!({
            "textDocument": { "uri": "file:///coliseum.kratu" },
            "position": cursor_pos(COLISEUM_SCRIPT, "with<ClmPlayer>()"),
        });
        let col_def = json!({
            "textDocument": { "uri": "file:///coliseum.kratu" },
            "position": cursor_pos(COLISEUM_SCRIPT, "clm_aim_yaw(c.ctrl.aim_x"),
        });
        let col_sym = json!({ "textDocument": { "uri": "file:///coliseum.kratu" } });

        for _ in 0..200 {
            assert!(
                state
                    .handle_request("textDocument/hover", &cube_hover)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/completion", &cube_comp)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/definition", &cube_def)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/documentSymbol", &cube_sym)
                    .is_some()
            );

            assert!(
                state
                    .handle_request("textDocument/hover", &col_hover)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/completion", &col_comp)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/definition", &col_def)
                    .is_some()
            );
            assert!(
                state
                    .handle_request("textDocument/documentSymbol", &col_sym)
                    .is_some()
            );
        }
    }
}
