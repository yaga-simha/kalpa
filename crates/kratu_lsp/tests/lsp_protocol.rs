//! End-to-end LSP protocol integration tests for `kratu_lsp`.
//!
//! Exercises [`LspState`] and [`run_server`] over `lsp_server::Connection::memory()` across
//! document lifecycle (`didOpen`, `didChange`, `didSave`, `didClose`), multi-document isolation,
//! last-known-good MIR fallback, Unicode/UTF-16 positions, all completion triggers, go-to-definition
//! for every declaration kind, document symbols + malformed document resilience, hover edge cases,
//! and unknown/malformed JSON-RPC payloads.

use kratu_lsp::{LspState, run_server};
use lsp_server::{Connection, Message, Notification, Request};
use lsp_types::{DiagnosticSeverity, NumberOrString, PublishDiagnosticsParams};
use serde_json::{Value, json};

const FULL_SCRIPT: &str = r#"@meta(title: "Protocol Showcase")
module demo::protocol;

extern resource FrameTime, InputSnapshot;
extern component Transform, GlobalTransform, SurfaceParams, MeshSource, EntityName;
extern fn math::quat_from_euler(v: vec3) -> quat;

/// Compile-time scaling constant.
const SCALE_FACTOR: f32 = 2.0;

struct OrbitSpec {
    radius: f32 = 2.0,
    speed: f32 = 1.5,
}

enum Faction {
    Neutral = 0,
    Solar = 1,
}

tag Hero, Boss;

relation TargetOf;

@sparse
component EnergyShield {
    hp: f32 = 50.0,
    faction: Faction = Faction::Solar,
}

resource MatchRules {
    gravity: f32 = -9.81,
}

state GameMode {
    @default Warmup,
    Live,
}

substate CombatPhase of GameMode::Live {
    @default Skirmish,
    Showdown,
}

event MatchStarted {
    round: u32 = 1,
}

entity event HitEvent {
    dmg: f32 = 10.0,
}

message PointsMsg {
    delta: i32 = 5,
}

fsm SentinelAi for entity query(sh: &EnergyShield) {
    @default Guard,
    Alert,
    transition Guard -> Alert when |c| c.sh.hp < 25.0;
}

/// Computes smooth oscillation.
fn wave_val(t: f32) -> f32 {
    0.5 + 0.5 * sin(t)
}

on add<Hero>(hero: Entity) {
    info!("Hero added: {}", hero);
}

on MatchStarted(ev) {
    warn!("Round {} started", ev.round);
}

sys tick_entities(time: &FrameTime, input: &InputSnapshot, rules: &MatchRules) {
    let local_dt = time.fixed_dt;
    let mut wave = wave_val(time.elapsed as f32) * SCALE_FACTOR;
    if input.just_pressed(Key::Space) {
        trigger(MatchStarted { round: 2_u32 });
    }
    let _mb = input.mouse_pressed(MouseButton::Left);
    let _rot = math::quat_from_euler(vec3(0.0, wave, 0.0));
    let _spec = OrbitSpec { radius: 3.0, speed: 1.0 };
    let _g = rules.gravity;
    let _m = in_state(GameMode::Live);
    let _p = in_state(CombatPhase::Showdown);
    let _f = Faction::Solar;
    let _ai = SentinelAi::Alert;

    query(e: Entity, tf: &mut Transform, sh: &mut EnergyShield)
        .with<Hero>()
        .without<Boss>()
        .filter(|c| c.sh.hp > 0.0)
        .update(|c| {
            c.tf.translation.y += local_dt * 0.5;
            c.sh.hp += 0.25;
        });

    query(rel: &TargetOf).for_each(|c| {
        let _dst = c.rel.target;
    });

    messages<PointsMsg>().for_each(|m| {
        wave += m.delta as f32;
    });
}

schedule OnEnter(GameMode::Live) {
    tick_entities,
}

schedule FixedUpdate when in_state(GameMode::Live) {
    tick_entities,
}
"#;

fn cursor_pos(src: &str, needle: &str) -> Value {
    let offset = src
        .find(needle)
        .unwrap_or_else(|| panic!("missing needle `{needle}`"));
    let line_start = src[..offset].rfind('\n').map_or(0, |i| i + 1);
    json!({
        "line": src[..offset].matches('\n').count(),
        "character": src[line_start..offset].encode_utf16().count(),
    })
}

fn send_note(conn: &Connection, method: &str, params: Value) {
    conn.sender
        .send(Notification::new(method.into(), params).into())
        .unwrap();
}

fn send_raw_request(conn: &Connection, method: &str, params: Value) -> Value {
    conn.sender
        .send(Request::new(1.into(), method.into(), params).into())
        .unwrap();
    let Message::Response(resp) = conn.receiver.recv().unwrap() else {
        panic!("expected Response");
    };
    resp.response_result.unwrap()
}

fn recv_diags(conn: &Connection) -> PublishDiagnosticsParams {
    let Message::Notification(note) = conn.receiver.recv().unwrap() else {
        panic!("expected PublishDiagnostics notification");
    };
    assert_eq!(note.method, "textDocument/publishDiagnostics");
    serde_json::from_value(note.params).unwrap()
}

#[test]
fn lifecycle_did_save_did_close_multi_doc_and_last_good_mir_fallback() {
    let (cli, srv) = Connection::memory();
    let th = std::thread::spawn(move || run_server(&srv).unwrap());

    send_raw_request(&cli, "initialize", json!({}));
    send_note(&cli, "initialized", json!({}));

    let uri_a = "file:///doc_a.kratu";
    let uri_b = "file:///doc_b.kratu";

    // Open doc A and doc B independently
    send_note(
        &cli,
        "textDocument/didOpen",
        json!({"textDocument": {"uri": uri_a, "languageId": "kratu", "version": 1, "text": FULL_SCRIPT}}),
    );
    let da = recv_diags(&cli);
    assert_eq!(da.uri.as_str(), uri_a);
    assert!(
        da.diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)),
        "unexpected errors in FULL_SCRIPT: {:?}",
        da.diagnostics
    );

    let doc_b_src =
        "module doc::b;\ncomponent Solo { val: f32 = 1.0 }\nsys run_b { let x = 1.0; }\n";
    send_note(
        &cli,
        "textDocument/didOpen",
        json!({"textDocument": {"uri": uri_b, "languageId": "kratu", "version": 1, "text": doc_b_src}}),
    );
    let db = recv_diags(&cli);
    assert_eq!(db.uri.as_str(), uri_b);
    assert!(
        db.diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)),
        "unexpected errors in doc_b: {:?}",
        db.diagnostics
    );

    // Multi-document isolation: doc B symbols do not leak into doc A
    let syms_a = send_raw_request(
        &cli,
        "textDocument/documentSymbol",
        json!({"textDocument": {"uri": uri_a}}),
    );
    let syms_b = send_raw_request(
        &cli,
        "textDocument/documentSymbol",
        json!({"textDocument": {"uri": uri_b}}),
    );
    assert!(!syms_a.to_string().contains("Solo"));
    assert!(syms_b.to_string().contains("Solo"));
    assert!(!syms_b.to_string().contains("EnergyShield"));

    // didSave without `text` reuses cached buffer; didSave with `text` updates it
    send_note(
        &cli,
        "textDocument/didSave",
        json!({"textDocument": {"uri": uri_b}}),
    );
    assert!(
        recv_diags(&cli)
            .diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR))
    );

    let doc_b_updated = "module doc::b;\ncomponent SoloV2 { val: f32 = 2.0 }\n";
    send_note(
        &cli,
        "textDocument/didSave",
        json!({"textDocument": {"uri": uri_b}, "text": doc_b_updated}),
    );
    assert!(
        recv_diags(&cli)
            .diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR))
    );
    let syms_b2 = send_raw_request(
        &cli,
        "textDocument/documentSymbol",
        json!({"textDocument": {"uri": uri_b}}),
    );
    assert!(syms_b2.to_string().contains("SoloV2"));

    // Last-known-good MirModule fallback: introduce mid-edit syntax/sema error in doc A
    let broken_a = FULL_SCRIPT.replacen(
        "c.tf.translation.y += local_dt * 0.5;",
        "c.tf.translation.y += unknown_ident_mid_edit;",
        1,
    );
    send_note(
        &cli,
        "textDocument/didChange",
        json!({
            "textDocument": {"uri": uri_a, "version": 2},
            "contentChanges": [{"text": broken_a}],
        }),
    );
    let err_diags = recv_diags(&cli);
    assert!(
        err_diags
            .diagnostics
            .iter()
            .any(|d| d.severity == Some(DiagnosticSeverity::ERROR))
    );

    // Hover and dot-completion still work via retained last-known-good MirModule!
    let hover_mid = send_raw_request(
        &cli,
        "textDocument/hover",
        json!({"textDocument": {"uri": uri_a}, "position": cursor_pos(&broken_a, "sh.hp += 0.25")}),
    );
    assert!(
        hover_mid["contents"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("EnergyShield")
    );
    let comp_mid = send_raw_request(
        &cli,
        "textDocument/completion",
        json!({
            "textDocument": {"uri": uri_a},
            "position": cursor_pos(&broken_a, "translation.y"),
        }),
    );
    assert!(comp_mid.to_string().contains("translation"));

    // didClose clears diagnostics and removes doc A while doc B stays intact
    send_note(
        &cli,
        "textDocument/didClose",
        json!({"textDocument": {"uri": uri_a}}),
    );
    let closed_diags: PublishDiagnosticsParams = recv_diags(&cli);
    assert_eq!(closed_diags.uri.as_str(), uri_a);
    assert!(closed_diags.diagnostics.is_empty());

    assert_eq!(
        send_raw_request(
            &cli,
            "textDocument/hover",
            json!({"textDocument": {"uri": uri_a}, "position": {"line": 0, "character": 0}}),
        ),
        Value::Null
    );
    assert!(
        send_raw_request(
            &cli,
            "textDocument/documentSymbol",
            json!({"textDocument": {"uri": uri_b}}),
        )
        .to_string()
        .contains("SoloV2")
    );

    send_raw_request(&cli, "shutdown", json!(null));
    send_note(&cli, "exit", json!(null));
    th.join().unwrap();
}

#[test]
fn completions_across_all_trigger_contexts() {
    let mut state = LspState::new();
    let uri = "file:///comp.kratu";
    let src = r#"module demo::comp;

extern resource FrameTime, InputSnapshot;
extern component Transform, GlobalTransform;
extern fn math::quat_from_euler(v: vec3) -> quat;

enum Faction { Neutral = 0, Solar = 1 }
state GameMode { @default Warmup, Live }
substate SubMode of GameMode::Live { @default PhaseA, PhaseB }
tag Hero;
component Motion { speed: f32 = 1.0 }
fsm GuardAi for entity query(m: &Motion) { @default Patrol, Alert, transition Patrol -> Alert when |c| c.m.speed > 0.0; }

sys run_all(time: &FrameTime, input: &InputSnapshot) {
    let local_speed = time.fixed_dt;
    let mut local_acc = 0.0;
    if input.just_pressed(Key::Space) {
        let _k = input.is_pressed(Key::Enter);
        let _mb = input.mouse_pressed(MouseButton::Left);
        let _gm = in_state(GameMode::Live);
        let _sm = in_state(SubMode::PhaseB);
        let _fc = Faction::Solar;
        let _ai = GuardAi::Alert;
        let _q = math::quat_from_euler(vec3::ZERO);
        let _id = quat::IDENTITY;
        debug::gizmo_line(vec3::ZERO, vec3::ONE, vec4::ONE);
    }
    query(tf: &mut Transform, m: &Motion)
        .with<Hero>()
        .update(|c| {
            c.tf.translation.x += local_speed + local_acc;
        });
}
schedule FixedUpdate { run_all, GuardAi }
"#;
    let diags = state.upsert(uri.into(), src.into());
    assert!(diags.is_empty(), "unexpected diags: {diags:?}");

    let complete_after = |needle: &str| -> String {
        let mut edited = src.to_owned();
        let pos_idx = edited
            .find(needle)
            .unwrap_or_else(|| panic!("missing `{needle}`"))
            + needle.len();
        // Inject a trailing dot/colons/space expression only where needed, or query right at end of needle.
        let line_start = edited[..pos_idx].rfind('\n').map_or(0, |i| i + 1);
        let pos = json!({
            "line": edited[..pos_idx].matches('\n').count(),
            "character": edited[line_start..pos_idx].encode_utf16().count(),
        });
        let _ = &mut edited;
        state
            .handle_request(
                "textDocument/completion",
                &json!({"textDocument": {"uri": uri}, "position": pos}),
            )
            .unwrap()
            .to_string()
    };

    // 1. Dot completions: `c.tf.`, `c.m.`, `c.`, `input.`, fluent query chain
    let tf_comp = complete_after("c.tf.");
    assert!(
        tf_comp.contains("translation")
            && tf_comp.contains("rotation")
            && tf_comp.contains("scale")
    );

    let input_comp = complete_after("input.");
    assert!(
        input_comp.contains("just_pressed")
            && input_comp.contains("is_pressed")
            && input_comp.contains("mouse_pressed")
            && input_comp.contains("cursor_pos")
    );

    let fluent_comp = complete_after(".with<Hero>()\n        .");
    assert!(fluent_comp.contains("update(|c| { })") && fluent_comp.contains("without<T>()"));

    // 2. `::` namespace / enum / state / fsm / math / vec / quat triggers
    assert!(complete_after("Key::").contains("Space"));
    assert!(complete_after("MouseButton::").contains("Left"));
    assert!(complete_after("debug::").contains("gizmo_sphere"));
    assert!(complete_after("math::").contains("quat_from_euler"));
    assert!(complete_after("vec3::").contains("ZERO"));
    assert!(complete_after("quat::").contains("IDENTITY"));
    let gm = complete_after("GameMode::");
    assert!(gm.contains("Warmup") && gm.contains("Live"));
    let sm = complete_after("SubMode::");
    assert!(sm.contains("PhaseA") && sm.contains("PhaseB"));
    let fc = complete_after("Faction::");
    assert!(fc.contains("Neutral") && fc.contains("Solar"));
    let ai = complete_after("GuardAi::");
    assert!(ai.contains("Patrol") && ai.contains("Alert"));

    // 3. Top-level keywords/declarations + local bindings
    let general = complete_after("local_speed + ");
    for expected in [
        "Transform",
        "math::quat_from_euler",
        "Motion",
        "run_all",
        "time",
        "input",
        "local_speed",
        "local_acc",
        "sin",
        "Key::Space",
        "query",
        "spawn",
    ] {
        assert!(
            general.contains(expected),
            "general completions missing `{expected}`"
        );
    }

    // 4. Mid-edit `c.` and `c.m.` using retained MirModule
    let mut mid = src.replacen("c.tf.translation.x += local_speed + local_acc;", "c.", 1);
    state.upsert(uri.into(), mid.clone());
    assert!(state.has_valid_mir(uri));
    let row_pos = cursor_pos(&mid, "c.\n");
    let row_pos_after =
        json!({"line": row_pos["line"], "character": row_pos["character"].as_u64().unwrap() + 2});
    let row_comp = state
        .handle_request(
            "textDocument/completion",
            &json!({"textDocument": {"uri": uri}, "position": row_pos_after}),
        )
        .unwrap()
        .to_string();
    assert!(row_comp.contains("\"label\":\"tf\"") && row_comp.contains("\"label\":\"m\""));

    mid = src.replacen("c.tf.translation.x += local_speed + local_acc;", "c.m.", 1);
    state.upsert(uri.into(), mid.clone());
    let cm_pos = cursor_pos(&mid, "c.m.");
    let cm_pos_after =
        json!({"line": cm_pos["line"], "character": cm_pos["character"].as_u64().unwrap() + 4});
    let cm_comp = state
        .handle_request(
            "textDocument/completion",
            &json!({"textDocument": {"uri": uri}, "position": cm_pos_after}),
        )
        .unwrap()
        .to_string();
    assert!(cm_comp.contains("\"label\":\"speed\""));
}

#[test]
fn goto_definition_for_every_decl_kind_and_unknown_null() {
    let mut state = LspState::new();
    let uri = "file:///defs.kratu";
    let src = concat!(
        "module demo::defs;\n",
        "const MAX_HP: f32 = 100.0;\n",
        "struct OrbitSpec { r: f32 = 1.0 }\n",
        "enum Faction { Neutral = 0, Solar = 1 }\n",
        "tag Hero;\n",
        "relation TargetOf;\n",
        "component Shield { hp: f32 = 20.0 }\n",
        "resource MatchCfg { speed: f32 = 1.0 }\n",
        "state GameMode { @default Ready, Live }\n",
        "substate WaveMode of GameMode::Live { @default Intro, Boss }\n",
        "event MatchStart { round: u32 = 1 }\n",
        "entity event HitEv { dmg: f32 = 5.0 }\n",
        "message ScoreMsg { pts: i32 = 1 }\n",
        "fsm GuardAi for entity query(s: &Shield) { @default Idle, Chase, transition Idle -> Chase when |c| c.s.hp < 10.0; }\n",
        "fn calc_bonus(x: f32) -> f32 { x + MAX_HP }\n",
        "sys step_world(cfg: &MatchCfg) {\n",
        "    let b = calc_bonus(cfg.speed);\n",
        "    let o = OrbitSpec { r: b };\n",
        "    let f = Faction::Solar;\n",
        "    let g = GameMode::Live;\n",
        "    let w = WaveMode::Boss;\n",
        "    let ai = GuardAi::Chase;\n",
        "    trigger(MatchStart { round: 1_u32 });\n",
        "    send(ScoreMsg { pts: 1 });\n",
        "    query(e: Entity, s: &Shield, r: &TargetOf).with<Hero>().for_each(|c| {\n",
        "        trigger(c.e, HitEv { dmg: c.s.hp });\n",
        "        let _u = unknown_symbol_here;\n",
        "    });\n",
        "}\n",
        "schedule FixedUpdate { step_world }\n",
    );
    state.upsert(uri.into(), src.into());

    let def_at = |needle: &str| -> Value {
        state
            .handle_request(
                "textDocument/definition",
                &json!({"textDocument": {"uri": uri}, "position": cursor_pos(src, needle)}),
            )
            .unwrap_or(Value::Null)
    };

    for (usage_needle, decl_needle) in [
        ("MAX_HP }", "MAX_HP: f32"),
        ("OrbitSpec { r: b", "OrbitSpec { r: f32"),
        ("Faction::Solar", "Faction { Neutral"),
        ("Solar;", "Faction { Neutral"),
        ("Hero>()", "Hero;"),
        ("TargetOf)", "TargetOf;"),
        ("Shield, r:", "Shield { hp:"),
        ("MatchCfg)", "MatchCfg { speed:"),
        ("GameMode::Live", "GameMode { @default"),
        ("WaveMode::Boss", "WaveMode of"),
        ("MatchStart { round", "MatchStart { round: u32"),
        ("HitEv { dmg:", "HitEv { dmg: f32"),
        ("ScoreMsg { pts:", "ScoreMsg { pts: i32"),
        ("GuardAi::Chase", "GuardAi for"),
        ("calc_bonus(cfg", "calc_bonus(x: f32"),
        ("step_world }", "step_world(cfg:"),
    ] {
        let res = def_at(usage_needle);
        assert_eq!(res["uri"], uri, "definition failed for `{usage_needle}`");
        assert_eq!(
            res["range"]["start"],
            cursor_pos(src, decl_needle),
            "wrong definition range for `{usage_needle}`"
        );
    }

    assert_eq!(def_at("unknown_symbol_here"), Value::Null);
}

#[test]
fn document_symbols_all_kinds_and_malformed_resilience() {
    let mut state = LspState::new();
    let uri = "file:///syms.kratu";
    state.upsert(uri.into(), FULL_SCRIPT.into());

    let syms = state
        .handle_request(
            "textDocument/documentSymbol",
            &json!({"textDocument": {"uri": uri}}),
        )
        .unwrap();
    let arr = syms.as_array().unwrap();
    let has_sym = |name: &str, detail: &str| {
        arr.iter()
            .any(|v| v["name"] == name && v["detail"] == detail)
    };
    for (name, detail) in [
        ("demo", "module"),
        ("SCALE_FACTOR", "const"),
        ("OrbitSpec", "struct"),
        ("Faction", "enum"),
        ("Hero", "tag"),
        ("Boss", "tag"),
        ("TargetOf", "relation"),
        ("EnergyShield", "component"),
        ("MatchRules", "resource"),
        ("GameMode", "state"),
        ("CombatPhase", "substate"),
        ("MatchStarted", "event"),
        ("HitEvent", "entity event"),
        ("PointsMsg", "message"),
        ("SentinelAi", "fsm"),
        ("wave_val", "fn"),
        ("tick_entities", "sys"),
        ("Hero", "on"),
        ("MatchStarted", "on"),
        ("OnEnter", "schedule"),
        ("FixedUpdate", "schedule"),
    ] {
        assert!(has_sym(name, detail), "missing symbol `{name}` ({detail})");
    }

    // Malformed documents: empty, unclosed braces/strings/nested comments, raw emoji
    for (idx, broken) in [
        "",
        "module broken;\ncomponent Unclosed { x: f32 = 1.0\n",
        "module broken;\nconst S: InlineStr<8> = \"unterminated\\🦀\ncomponent AfterStr { a: f32 = 0.0 }\n",
        "module broken;\n/* outer /* nested unclosed\n",
        "module broken;\n🦀 sys survived_emoji { let a = 1; }\n",
    ]
    .iter()
    .enumerate()
    {
        let u = format!("file:///malformed_{idx}.kratu");
        let diags = state.upsert(u.clone(), (*broken).into());
        let res = state
            .handle_request(
                "textDocument/documentSymbol",
                &json!({"textDocument": {"uri": u}}),
            )
            .unwrap();
        assert!(res.is_array());
        if idx == 4 {
            assert!(res.to_string().contains("survived_emoji"));
        }
        let _ = diags;
    }
}

#[test]
fn hover_edge_cases_and_unicode_protocol_roundtrip() {
    let mut state = LspState::new();
    let uri = "file:///hover_edges.kratu";
    let src = concat!(
        "// 🦀 中文 café comment with keyword `module`\n",
        "module demo::hover_edges;\n",
        "extern resource FrameTime;\n",
        "extern component Transform, GlobalTransform, EntityName, DespawnOnExit, ChildOf;\n",
        "extern fn math::quat_from_euler(v: vec3) -> quat;\n",
        "const C_VAL: f32 = 1.0;\n",
        "relation LinkedTo;\n",
        "/// Helper doc comment.\n",
        "fn helper_fn(x: f32) -> f32 { sin(x) }\n",
        "/// System doc comment.\n",
        "sys my_sys(time: &FrameTime) {\n",
        "    let dt = time.fixed_dt;\n",
        "    let q = math::quat_from_euler(vec3(0.0, helper_fn(dt), 0.0));\n",
        "    let _s = \"🦀 string with sys\";\n",
        "    query(gtf: &GlobalTransform, rel: &LinkedTo).for_each(|c| {\n",
        "        let _p = c.gtf.translation();\n",
        "        let _t = c.rel.target;\n",
        "    });\n",
        "}\n",
        "schedule Startup { once(post) my_sys }\n",
    );
    let diags = state.upsert(uri.into(), src.into());
    assert!(
        diags.iter().all(|d| d["severity"] != 1),
        "unexpected error diags: {diags:?}"
    );

    let hover_at = |needle: &str| -> Option<String> {
        state
            .handle_request(
                "textDocument/hover",
                &json!({"textDocument": {"uri": uri}, "position": cursor_pos(src, needle)}),
            )
            .and_then(|v| v["contents"]["value"].as_str().map(str::to_owned))
    };

    assert!(hover_at("C_VAL: f32").unwrap().contains("User Constant"));
    assert!(
        hover_at("helper_fn(dt)")
            .unwrap()
            .contains("User Helper Function")
    );
    assert!(
        hover_at("helper_fn(dt)")
            .unwrap()
            .contains("Helper doc comment.")
    );
    assert!(hover_at("my_sys }").unwrap().contains("User ECS System"));
    assert!(
        hover_at("my_sys }")
            .unwrap()
            .contains("System doc comment.")
    );
    assert!(hover_at("time.fixed_dt").unwrap().contains("FrameTime"));
    assert!(
        hover_at("quat_from_euler(vec3")
            .unwrap()
            .contains("Extern Function")
    );
    assert!(
        hover_at("sin(x)")
            .unwrap()
            .contains("Built-in Math Intrinsic")
    );
    assert!(
        hover_at("translation()")
            .unwrap()
            .contains("GlobalTransform")
    );
    assert!(hover_at("target;").unwrap().contains("LinkedTo::target"));
    assert!(
        hover_at("Startup {")
            .unwrap()
            .contains("Built-in Bevy Schedule")
    );
    assert!(hover_at("post) my_sys").unwrap().contains("OncePost"));

    // Hover on comment, string, or whitespace -> None
    assert!(hover_at("comment with keyword").is_none());
    assert!(hover_at("string with sys").is_none());
    assert!(hover_at("  let dt").is_none());

    // Unknown symbol in a document returns None
    let unk_uri = "file:///hover_unknown.kratu";
    let unk_src = "module demo::unk;\nsys f { let x = totally_unknown_xyz; }\n";
    state.upsert(unk_uri.into(), unk_src.into());
    assert!(
        state
            .handle_request(
                "textDocument/hover",
                &json!({"textDocument": {"uri": unk_uri}, "position": cursor_pos(unk_src, "totally_unknown_xyz")}),
            )
            .is_none()
    );
}

#[test]
fn unknown_methods_and_malformed_params_do_not_panic() {
    let (cli, srv) = Connection::memory();
    let th = std::thread::spawn(move || run_server(&srv).unwrap());

    send_raw_request(&cli, "initialize", json!({}));
    send_note(&cli, "initialized", json!({}));

    // Unknown notifications & malformed notification params should be silently ignored
    send_note(&cli, "$/cancelRequest", json!({"id": 1}));
    send_note(&cli, "workspace/didChangeConfiguration", json!({}));
    send_note(
        &cli,
        "textDocument/willSave",
        json!({"textDocument": {"uri": "file:///x.kratu"}}),
    );
    send_note(&cli, "textDocument/didOpen", json!(null));
    send_note(
        &cli,
        "textDocument/didOpen",
        json!({"textDocument": {"uri": "file:///x.kratu"}}),
    );
    send_note(
        &cli,
        "textDocument/didChange",
        json!({"textDocument": {"uri": "file:///x.kratu"}, "contentChanges": []}),
    );
    send_note(
        &cli,
        "textDocument/didSave",
        json!({"textDocument": {"uri": "file:///unopened.kratu"}}),
    );

    // Unknown request methods & malformed request params return Value::Null cleanly
    for (method, params) in [
        ("workspace/symbol", json!({"query": "Cube"})),
        ("textDocument/codeAction", json!({})),
        ("custom/unknownMethod", json!(null)),
        ("textDocument/hover", json!(null)),
        (
            "textDocument/hover",
            json!({"textDocument": {"uri": "file:///missing.kratu"}, "position": {"line": 0, "character": 0}}),
        ),
        (
            "textDocument/definition",
            json!({"textDocument": {"uri": "file:///missing.kratu"}, "position": "bad"}),
        ),
        ("textDocument/completion", json!({"bad": true})),
        ("textDocument/documentSymbol", json!({})),
    ] {
        let res = send_raw_request(&cli, method, params);
        assert_eq!(res, Value::Null, "expected Null for `{method}`");
    }

    // Also verify server stays alive, handles a valid didOpen, and emits exact UTF-16 Diagnostic ranges/codes
    send_note(
        &cli,
        "textDocument/didOpen",
        json!({"textDocument": {"uri": "file:///ok.kratu", "languageId": "kratu", "version": 1, "text": "module ok;"}}),
    );
    assert!(recv_diags(&cli).diagnostics.is_empty());

    // Verify UTF-16 Diagnostic range & code over JSON-RPC after a 4-byte emoji on the same line
    let utf16_err_src =
        "module demo::utf16_diag;\nsys s { let _x = \"🦀\"; let _y = while_not_allowed; }\n";
    send_note(
        &cli,
        "textDocument/didOpen",
        json!({"textDocument": {"uri": "file:///utf16_diag.kratu", "languageId": "kratu", "version": 1, "text": utf16_err_src}}),
    );
    let diag_pub = recv_diags(&cli);
    assert!(!diag_pub.diagnostics.is_empty());
    let first_err = diag_pub
        .diagnostics
        .iter()
        .find(|d| d.severity == Some(DiagnosticSeverity::ERROR))
        .expect("expected ERROR diagnostic");
    assert_eq!(first_err.range.start.line, 1);
    let expected_utf16_col = "sys s { let _x = \"🦀\"; let _y = ".encode_utf16().count() as u32;
    assert_eq!(first_err.range.start.character, expected_utf16_col);
    assert!(matches!(
        first_err.code,
        Some(NumberOrString::String(ref c)) if c.starts_with('E')
    ));

    send_raw_request(&cli, "shutdown", json!(null));
    send_note(&cli, "exit", json!(null));
    th.join().unwrap();
}

#[test]
fn did_change_multi_change_and_fsm_on_spawn_batch_chain_queries() {
    let (cli, srv) = Connection::memory();
    let th = std::thread::spawn(move || run_server(&srv).unwrap());
    send_raw_request(&cli, "initialize", json!({}));
    send_note(&cli, "initialized", json!({}));

    let uri = "file:///rich_queries.kratu";
    let v1 = "module demo::rich;\n\
              component Hp { cur: f32 = 10.0 }\n\
              event Pulse { power: f32 = 1.0 }\n\
              fsm Guard for entity require(Hp) query(h: &Hp) {\n\
                  @default Idle,\n\
                  Alert,\n\
                  transition Idle -> Alert when |c| c.h.cur < 5.0;\n\
              }\n\
              sys step {\n\
                  spawn_batch(0..3, |idx| {\n\
                      Hp { cur: (idx as f32) + 1.0 },\n\
                  });\n\
                  trigger(Pulse { power: 2.0 });\n\
              }\n\
              on Pulse(ev) { let _p = ev.power; }\n\
              schedule Update {\n\
                  chain MainLoop { step, Guard }\n\
              }\n";
    send_note(
        &cli,
        "textDocument/didOpen",
        json!({"textDocument": {"uri": uri, "languageId": "kratu", "version": 1, "text": v1}}),
    );
    let d1 = recv_diags(&cli);
    assert!(
        d1.diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)),
        "unexpected error diags: {:?}",
        d1.diagnostics
    );

    // Multi-change didChange array (TextDocumentSyncKind::FULL uses the last contentChanges entry)
    let broken_mid = "module demo::rich;\nbroken {\n";
    let v2_full = v1.replace("10.0", "20.0").replace("1.0", "3.0");
    send_note(
        &cli,
        "textDocument/didChange",
        json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [
                { "text": broken_mid },
                { "text": v2_full }
            ]
        }),
    );
    let d2 = recv_diags(&cli);
    assert!(
        d2.diagnostics
            .iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)),
        "multi-change didChange error diags: {:?}",
        d2.diagnostics
    );

    // Hover & go-to-definition inside `fsm`, `on`, `spawn_batch`, and `chain`
    let hover_fsm = send_raw_request(
        &cli,
        "textDocument/hover",
        json!({"textDocument": {"uri": uri}, "position": cursor_pos(&v2_full, "h: &Hp")}),
    );
    assert!(
        hover_fsm.is_object(),
        "expected hover inside fsm: {hover_fsm}"
    );

    let def_on = send_raw_request(
        &cli,
        "textDocument/definition",
        json!({"textDocument": {"uri": uri}, "position": cursor_pos(&v2_full, "Pulse(ev)")}),
    );
    assert!(def_on.is_object(), "expected def in on Pulse(ev): {def_on}");

    let comp_spawn_batch = send_raw_request(
        &cli,
        "textDocument/completion",
        json!({"textDocument": {"uri": uri}, "position": cursor_pos(&v2_full, "idx as f32")}),
    );
    assert!(comp_spawn_batch.is_array());

    let def_chain = send_raw_request(
        &cli,
        "textDocument/definition",
        json!({"textDocument": {"uri": uri}, "position": cursor_pos(&v2_full, "step, Guard")}),
    );
    assert!(def_chain.is_object(), "expected def in chain: {def_chain}");

    send_raw_request(&cli, "shutdown", json!(null));
    send_note(&cli, "exit", json!(null));
    th.join().unwrap();
}

struct LspSplitMix64(u64);

impl LspSplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

#[test]
fn lsp_splitmix64_500_step_edit_and_query_fuzz() {
    let mut state = LspState::new();
    let uri = "file:///fuzz_doc.kratu";
    let base = concat!(
        "// 🦀 fuzz header\n",
        "module demo::fuzz;\n",
        "component Pos { x: f32 = 1.0, y: f32 = 2.0 }\n",
        "sys step {\n",
        "    let s = \"🦀日本語\";\n",
        "    query(p: &mut Pos).update(|c| { c.p.x += 1.0; });\n",
        "}\n",
        "schedule Update { step }\n",
    );
    state.upsert(uri.into(), base.into());

    let snippets = [
        "🦀",
        "let ",
        "query(",
        "c.p.",
        "while ",
        "{",
        "}",
        "\n",
        "vec3(",
        "Some(",
        "/* ",
        " */",
        "\"",
        "substate ",
        "fsm ",
    ];
    let mut doc = base.to_owned();
    let mut rng = LspSplitMix64(0x1234_5678_9abc_def0);

    for step in 0..500usize {
        // Mutate document deterministically
        match rng.gen_range(4) {
            0 if !doc.is_empty() => {
                let mut pos = rng.gen_range(doc.len() + 1);
                while pos > 0 && !doc.is_char_boundary(pos) {
                    pos -= 1;
                }
                doc.insert_str(pos, snippets[rng.gen_range(snippets.len())]);
            }
            1 if doc.len() > 8 => {
                let mut a = rng.gen_range(doc.len());
                while a > 0 && !doc.is_char_boundary(a) {
                    a -= 1;
                }
                let mut b = (a + 1 + rng.gen_range(24)).min(doc.len());
                while b < doc.len() && !doc.is_char_boundary(b) {
                    b += 1;
                }
                if a < b {
                    doc.replace_range(a..b, "");
                }
            }
            2 => {
                doc = base.to_owned();
            }
            _ => {
                let mut pos = rng.gen_range(doc.len() + 1);
                while pos > 0 && !doc.is_char_boundary(pos) {
                    pos -= 1;
                }
                doc.insert(pos, '\0');
            }
        }

        let diags = state.handle_notification(
            "textDocument/didChange",
            &json!({
                "textDocument": { "uri": uri, "version": step + 2 },
                "contentChanges": [{ "text": doc }]
            }),
        );
        assert!(diags.is_some());

        // Test line/character including mid-emoji UTF-16 surrogate offsets and OOB coordinates
        let line_count = doc.lines().count().max(1);
        let line = if rng.gen_range(5) == 0 {
            line_count + 50
        } else {
            rng.gen_range(line_count)
        };
        let char_off = if rng.gen_range(4) == 0 {
            9999
        } else {
            rng.gen_range(40)
        };
        let pos_params = json!({
            "textDocument": { "uri": uri },
            "position": { "line": line, "character": char_off }
        });
        let _ = state.handle_request("textDocument/hover", &pos_params);
        let _ = state.handle_request("textDocument/completion", &pos_params);
        let _ = state.handle_request("textDocument/definition", &pos_params);
        let sym = state.handle_request(
            "textDocument/documentSymbol",
            &json!({ "textDocument": { "uri": uri } }),
        );
        assert!(sym.is_some());
    }
}

#[test]
fn lsp_spec_p2_regressions() {
    let mut state = LspState::new();
    let uri = "file:///p2_reg.kratu";
    let src = concat!(
        "module demo::p2;\n",
        "state S { @meta(k: 1) Idle, Active }\n",
        "sys alpha { let same_name = 1_i32; let _a = same_name; }\n",
        "sys beta { let same_name = true; let _b = same_name; }\n",
        "sys key_ctx {\n",
        "    let _k = Key::\n",
        "    let _v = vec3::\n",
        "}\n",
    );
    state.upsert(uri.into(), src.into());

    let pos_after = |text: &str, needle: &str, offset: u64| {
        let p = cursor_pos(text, needle);
        json!({ "line": p["line"], "character": p["character"].as_u64().unwrap() + offset })
    };

    // 1. `@meta(k: 1)` must not appear as a variant completion of `S::`
    let s_comp_src = src.replace("let _k = Key::", "let _s = S::");
    state.upsert("file:///p2_s.kratu".into(), s_comp_src.clone());
    let s_comps = state
        .handle_request(
            "textDocument/completion",
            &json!({"textDocument": {"uri": "file:///p2_s.kratu"}, "position": pos_after(&s_comp_src, "S::\n", 3)}),
        )
        .unwrap();
    let s_json = s_comps.to_string();
    assert!(
        s_json.contains("Idle") && s_json.contains("Active"),
        "{s_json}"
    );
    assert!(
        !s_json.contains("\"k\""),
        "@meta key leaked into state variants: {s_json}"
    );

    // 2. `Key::SuperLeft` & `vec3::X` completions
    let key_comps = state
        .handle_request(
            "textDocument/completion",
            &json!({"textDocument": {"uri": uri}, "position": pos_after(src, "Key::\n", 5)}),
        )
        .unwrap()
        .to_string();
    assert!(
        key_comps.contains("SuperLeft"),
        "missing Key::SuperLeft: {key_comps}"
    );

    let vec_comps = state
        .handle_request(
            "textDocument/completion",
            &json!({"textDocument": {"uri": uri}, "position": pos_after(src, "vec3::\n", 6)}),
        )
        .unwrap()
        .to_string();
    assert!(vec_comps.contains("\"X\""), "missing vec3::X: {vec_comps}");

    // 3. System-scoped hover: hovering `c.same_name` in `beta` must show `CompB`, not `CompA` from `alpha`
    let hover_uri = "file:///p2_hover.kratu";
    let hover_src = concat!(
        "module demo::p2_hover;\n",
        "component CompA { a: i32 = 1 }\n",
        "component CompB { b: bool = true }\n",
        "sys alpha { query(same_name: &CompA).for_each(|c| { let _a = c.same_name.a; }); }\n",
        "sys beta { query(same_name: &CompB).for_each(|c| { let _b = c.same_name.b; }); }\n",
        "schedule Update { alpha, beta }\n",
    );
    state.upsert(hover_uri.into(), hover_src.into());
    let hover_beta = state
        .handle_request(
            "textDocument/hover",
            &json!({"textDocument": {"uri": hover_uri}, "position": pos_after(hover_src, "let _b = c.", 11)}),
        )
        .unwrap()
        .to_string();
    assert!(
        hover_beta.contains("CompB") && !hover_beta.contains("CompA"),
        "cross-system hover leaked alpha's CompA: {hover_beta}"
    );
}

#[test]
fn lsp_tier5_local_tick_on_enter_on_exit_hover_vs_fsm_hooks() {
    let mut state = LspState::new();
    let uri = "file:///tier5_hover.kratu";
    let src = concat!(
        "module demo::tier5_hover;\n",
        "component C { v: u32 = 0 }\n",
        "fsm Machine for entity query(c: &mut C) {\n",
        "    @default Idle {\n",
        "        on_enter |c| { c.c.v += 1_u32; }\n",
        "        tick |c| { c.c.v += 2_u32; }\n",
        "        on_exit |c| { c.c.v += 3_u32; }\n",
        "    },\n",
        "}\n",
        "sys s {\n",
        "    let tick: u32 = 1_u32;\n",
        "    let on_enter: u32 = 2_u32;\n",
        "    let on_exit: u32 = 3_u32;\n",
        "    let _a = tick | 2_u32;\n",
        "    match tick {\n",
        "        1_u32 => {},\n",
        "        _ => {},\n",
        "    }\n",
        "    match on_enter {\n",
        "        2_u32 => {},\n",
        "        _ => {},\n",
        "    }\n",
        "    match on_exit {\n",
        "        3_u32 => {},\n",
        "        _ => {},\n",
        "    }\n",
        "    let _used = _a;\n",
        "}\n",
        "schedule Update { Machine, s }\n",
    );
    state.upsert(uri.into(), src.into());

    let pos_at = |needle: &str, offset: u64| {
        let p = cursor_pos(src, needle);
        json!({ "line": p["line"], "character": p["character"].as_u64().unwrap() + offset })
    };

    // Local variables named `tick`, `on_enter`, `on_exit` before `|` or `{` must show `: u32` hover, not FSM hook docs.
    for (needle, offset, name) in [
        ("let _a = tick | 2_u32;", 9, "tick"),
        ("match tick {", 6, "tick"),
        ("match on_enter {", 6, "on_enter"),
        ("match on_exit {", 6, "on_exit"),
    ] {
        let md = state
            .handle_request(
                "textDocument/hover",
                &json!({"textDocument": {"uri": uri}, "position": pos_at(needle, offset)}),
            )
            .expect("hover response")
            .to_string();
        assert!(
            md.contains(&format!("{name}: u32")) && !md.contains("FSM "),
            "expected local `{name}: u32` hover for `{needle}`, got:\n{md}"
        );
    }

    // Actual FSM hooks inside `fsm` variant bodies must still show FSM keyword docs.
    for (needle, doc_fragment) in [
        ("on_enter |c|", "FSM State Entry Hook"),
        ("tick |c|", "FSM Per-Tick State Hook"),
        ("on_exit |c|", "FSM State Exit Hook"),
    ] {
        let md = state
            .handle_request(
                "textDocument/hover",
                &json!({"textDocument": {"uri": uri}, "position": pos_at(needle, 1)}),
            )
            .expect("fsm hook hover response")
            .to_string();
        assert!(
            md.contains(doc_fragment),
            "expected `{doc_fragment}` for `{needle}`, got:\n{md}"
        );
    }
}
