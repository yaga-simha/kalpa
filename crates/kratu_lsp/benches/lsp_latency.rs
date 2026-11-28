#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion latency benchmarks for `kratu_lsp`.
//!
//! Covers:
//! - `didOpen` and `didChange` diagnostic latency on `cube.kratu`, `arena.kratu`, and
//!   `coliseum.kratu` (verifying the `< 1 ms` live-editing KPI).
//! - `hover`, `completion`, `definition`, and `documentSymbol` latency on `cube.kratu` and
//!   `coliseum.kratu`.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use kratu_lsp::LspState;
use serde_json::{Value, json};

const CUBE_SCRIPT: &str = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const COLISEUM_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/games/coliseum.kratu");

fn cursor_pos(src: &str, needle: &str) -> Value {
    let offset = src
        .find(needle)
        .unwrap_or_else(|| panic!("benchmark fixture missing needle `{needle}`"));
    let line_start = src[..offset].rfind('\n').map_or(0, |i| i + 1);
    let line = src[..offset].matches('\n').count();
    let character = src[line_start..offset].encode_utf16().count();
    json!({ "line": line, "character": character })
}

fn bench_diagnostics(c: &mut Criterion) {
    let scripts = [
        ("cube", "file:///cube.kratu", CUBE_SCRIPT),
        ("arena", "file:///arena.kratu", ARENA_SCRIPT),
        ("coliseum", "file:///coliseum.kratu", COLISEUM_SCRIPT),
    ];

    let mut group = c.benchmark_group("lsp_diagnostics");
    for (name, uri, src) in scripts {
        let open_params = json!({
            "textDocument": {
                "uri": uri,
                "languageId": "kratu",
                "version": 1,
                "text": src,
            }
        });
        group.bench_function(format!("didOpen_{name}"), |b| {
            b.iter(|| {
                let mut state = LspState::new();
                let res =
                    state.handle_notification("textDocument/didOpen", black_box(&open_params));
                black_box(res);
            });
        });

        let mut state = LspState::new();
        state.handle_notification("textDocument/didOpen", &open_params);
        let change_params = json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": src }],
        });
        group.bench_function(format!("didChange_{name}"), |b| {
            b.iter(|| {
                let res =
                    state.handle_notification("textDocument/didChange", black_box(&change_params));
                black_box(res);
            });
        });
    }
    group.finish();
}

fn bench_queries(c: &mut Criterion) {
    let mut state = LspState::new();
    for (uri, src) in [
        ("file:///cube.kratu", CUBE_SCRIPT),
        ("file:///coliseum.kratu", COLISEUM_SCRIPT),
    ] {
        state.upsert(uri.into(), src.into());
    }

    let targets = [
        (
            "cube",
            "file:///cube.kratu",
            CUBE_SCRIPT,
            "surf.base_color",
            "with<Cube>()",
            "pulse_01(t, 1.8)",
        ),
        (
            "coliseum",
            "file:///coliseum.kratu",
            COLISEUM_SCRIPT,
            "tf.translation",
            "with<ClmPlayer>()",
            "clm_aim_yaw(c.ctrl.aim_x",
        ),
    ];

    let mut group = c.benchmark_group("lsp_requests");
    for (name, uri, src, hover_needle, comp_needle, def_needle) in targets {
        let hover_params = json!({
            "textDocument": { "uri": uri },
            "position": cursor_pos(src, hover_needle),
        });
        assert!(
            state
                .handle_request("textDocument/hover", &hover_params)
                .is_some(),
            "hover target missing for {name}"
        );
        group.bench_function(format!("hover_{name}"), |b| {
            b.iter(|| {
                let res = state.handle_request("textDocument/hover", black_box(&hover_params));
                black_box(res);
            });
        });

        let comp_params = json!({
            "textDocument": { "uri": uri },
            "position": cursor_pos(src, comp_needle),
        });
        assert!(
            state
                .handle_request("textDocument/completion", &comp_params)
                .is_some(),
            "completion target missing for {name}"
        );
        group.bench_function(format!("completion_{name}"), |b| {
            b.iter(|| {
                let res = state.handle_request("textDocument/completion", black_box(&comp_params));
                black_box(res);
            });
        });

        let def_params = json!({
            "textDocument": { "uri": uri },
            "position": cursor_pos(src, def_needle),
        });
        assert!(
            state
                .handle_request("textDocument/definition", &def_params)
                .is_some(),
            "definition target missing for {name}"
        );
        group.bench_function(format!("definition_{name}"), |b| {
            b.iter(|| {
                let res = state.handle_request("textDocument/definition", black_box(&def_params));
                black_box(res);
            });
        });

        let sym_params = json!({ "textDocument": { "uri": uri } });
        assert!(
            state
                .handle_request("textDocument/documentSymbol", &sym_params)
                .is_some(),
            "documentSymbol missing for {name}"
        );
        group.bench_function(format!("documentSymbol_{name}"), |b| {
            b.iter(|| {
                let res =
                    state.handle_request("textDocument/documentSymbol", black_box(&sym_params));
                black_box(res);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_diagnostics, bench_queries);
criterion_main!(benches);
