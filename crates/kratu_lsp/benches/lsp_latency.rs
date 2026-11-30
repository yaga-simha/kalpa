#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion latency benchmarks for `kratu_lsp`.
//!
//! Covers:
//! - `didOpen` and `didChange` diagnostic latency on `01_ecs_queries.kratu`, `arena.kratu`, and
//!   `05_parallel_simd.kratu` (verifying the `< 1 ms` live-editing KPI).
//! - `hover`, `completion`, `definition`, and `documentSymbol` latency on `01_ecs_queries.kratu` and
//!   `05_parallel_simd.kratu`.

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use kratu_lsp::LspState;
use serde_json::{Value, json};

const ECS_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
const ARENA_SCRIPT: &str = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
const SIMD_SCRIPT: &str =
    include_str!("../../../examples/sandbox/assets/scripts/features/05_parallel_simd.kratu");

fn cursor_pos(src: &str, needle: &str) -> Value {
    let offset = src
        .find(needle)
        .unwrap_or_else(|| panic!("benchmark fixture missing needle `{needle}`"));
    let line_start = src[..offset].rfind('\n').map_or(0, |i| i + 1);
    let line = src[..offset].matches('\n').count();
    let character = src[line_start..offset].encode_utf16().count();
    json!({ "line": line, "character": character })
}

fn large_50kb_script() -> String {
    let mut s = String::from(
        "module bench::large_50kb;\nextern component Transform;\ncomponent Comp0 { v: f32 = 1.0 }\n",
    );
    for i in 0..320 {
        s.push_str(&format!(
            "component Comp_{i} {{ a: f32 = 1.0, b: f32 = 2.0 }}\n\
             sys sys_{i} {{\n\
                 query(c: &mut Comp_{i}, tf: &mut Transform).update(|q| {{\n\
                     q.c.a += q.c.b * 0.016;\n\
                     q.tf.translation.x += q.c.a;\n\
                 }});\n\
             }}\n",
        ));
    }
    s.push_str("schedule Update { sys_0 }\n");
    assert!(s.len() >= 50_000, "large script must be >= 50 KB");
    s
}

fn bench_diagnostics(c: &mut Criterion) {
    let large_src = large_50kb_script();
    let scripts: [(&str, &str, &str); 4] = [
        ("ecs_queries", "file:///01_ecs_queries.kratu", ECS_SCRIPT),
        ("arena", "file:///arena.kratu", ARENA_SCRIPT),
        ("parallel_simd", "file:///05_parallel_simd.kratu", SIMD_SCRIPT),
        ("large_50kb", "file:///large_50kb.kratu", &large_src),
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
            b.iter_batched(
                LspState::new,
                |mut state| {
                    let res =
                        state.handle_notification("textDocument/didOpen", black_box(&open_params));
                    black_box((res, state));
                },
                BatchSize::SmallInput,
            );
        });

        let mut state = LspState::new();
        state.handle_notification("textDocument/didOpen", &open_params);
        let src_v2 = format!("{src}\n// edit tick\n");
        let change_v1 = json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": src }],
        });
        let change_v2 = json!({
            "textDocument": { "uri": uri, "version": 3 },
            "contentChanges": [{ "text": src_v2 }],
        });
        let mut toggle = false;
        group.bench_function(format!("didChange_{name}"), |b| {
            b.iter(|| {
                toggle = !toggle;
                let params = if toggle { &change_v2 } else { &change_v1 };
                let res = state.handle_notification("textDocument/didChange", black_box(params));
                black_box(res);
            });
        });
    }

    // Broken-syntax mid-edit LKG fallback didChange benchmark
    let broken_ecs = format!("{ECS_SCRIPT}\nsys __mid_edit {{ let x = c.tf.; }}\n");
    let mut lkg_state = LspState::new();
    lkg_state.upsert("file:///lkg.kratu".into(), ECS_SCRIPT.into());
    let lkg_change_a = json!({
        "textDocument": { "uri": "file:///lkg.kratu", "version": 2 },
        "contentChanges": [{ "text": broken_ecs }],
    });
    let lkg_change_b = json!({
        "textDocument": { "uri": "file:///lkg.kratu", "version": 3 },
        "contentChanges": [{ "text": format!("{broken_ecs}\n// broken v2\n") }],
    });
    let mut lkg_toggle = false;
    group.bench_function("didChange_broken_syntax_lkg_ecs", |b| {
        b.iter(|| {
            lkg_toggle = !lkg_toggle;
            let params = if lkg_toggle {
                &lkg_change_b
            } else {
                &lkg_change_a
            };
            let res = lkg_state.handle_notification("textDocument/didChange", black_box(params));
            black_box(res);
        });
    });

    group.finish();
}

fn bench_queries(c: &mut Criterion) {
    let large_src = large_50kb_script();
    let broken_ecs = format!("{ECS_SCRIPT}\nsys __mid_edit {{\n    let x = c.\n}}\n");
    let mut state = LspState::new();
    for (uri, src) in [
        ("file:///01_ecs_queries.kratu", ECS_SCRIPT),
        ("file:///arena.kratu", ARENA_SCRIPT),
        ("file:///05_parallel_simd.kratu", SIMD_SCRIPT),
        ("file:///large_50kb.kratu", large_src.as_str()),
    ] {
        state.upsert(uri.into(), src.into());
    }
    // Prime LKG MIR before introducing a mid-edit syntax error on `lkg_ecs`.
    state.upsert("file:///lkg_ecs.kratu".into(), ECS_SCRIPT.into());
    state.upsert("file:///lkg_ecs.kratu".into(), broken_ecs.clone());

    let targets = [
        (
            "ecs_queries",
            "file:///01_ecs_queries.kratu",
            ECS_SCRIPT,
            "surf.emissive",
            "with<Mover>()",
            "clamp_lane_speed(st.speed, mult)",
        ),
        (
            "arena",
            "file:///arena.kratu",
            ARENA_SCRIPT,
            "target.pos",
            "with<Raider>()",
            "spawn_wave }",
        ),
        (
            "parallel_simd",
            "file:///05_parallel_simd.kratu",
            SIMD_SCRIPT,
            "tf.translation",
            "with<SimdParticle>()",
            "integrate_simd_ring,",
        ),
        (
            "large_50kb",
            "file:///large_50kb.kratu",
            large_src.as_str(),
            "tf.translation.x",
            "Comp_0",
            "sys_0 }",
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

    // Broken-syntax LKG hover & completion
    let lkg_hover = json!({
        "textDocument": { "uri": "file:///lkg_ecs.kratu" },
        "position": cursor_pos(&broken_ecs, "surf.emissive"),
    });
    let lkg_comp = json!({
        "textDocument": { "uri": "file:///lkg_ecs.kratu" },
        "position": cursor_pos(&broken_ecs, "let x = c."),
    });
    group.bench_function("hover_broken_lkg_ecs", |b| {
        b.iter(|| black_box(state.handle_request("textDocument/hover", black_box(&lkg_hover))));
    });
    group.bench_function("completion_broken_lkg_ecs", |b| {
        b.iter(|| black_box(state.handle_request("textDocument/completion", black_box(&lkg_comp))));
    });

    group.finish();
}

criterion_group!(benches, bench_diagnostics, bench_queries);
criterion_main!(benches);
