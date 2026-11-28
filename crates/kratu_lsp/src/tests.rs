//! End-to-end in-memory LSP roundtrip, latency, and hover-coverage tests for `kratu-lsp`.
//!
//! # Intent
//! Verify that the synchronous `kratu-lsp` server delivers responsive IDE support without a
//! real editor process: accurate diagnostics, `< 1 ms` `didChange` turnaround, complete hover
//! documentation, completions, go-to-definition, and document symbols.
//!
//! # How It Delivers
//! Connects a test client to [`run_server`] over `lsp_server::Connection::memory()`, drives
//! standard LSP JSON-RPC messages with [`cursor_pos`], [`send_note`], [`send_request`], and
//! [`publish_diags`], and asserts responses against both `cube.kratu` and synthetic showcase buffers.
//!
//! # Constraints & Order of Operations
//! - Follows strict LSP lifecycle order: `initialize` -> `initialized` -> `didOpen`/`didChange`
//!   -> queries (`hover`/`completion`/`definition`/`documentSymbol`) -> `shutdown` -> `exit`.
//! - Joins the server thread at the end of each test to ensure clean shutdown without hangs.
//!
//! # Outcomes
//! Guarantees sub-millisecond diagnostic latency and rich hover cards across user types, host
//! types, keywords, attributes, macros, and fluent query methods.

use std::time::Instant;

use lsp_server::{Connection, Message, Notification, Request};
use lsp_types::{SymbolKind as S, *};
use serde_json::{Value, json};

use crate::{run_server, schema::default_host_schema};

/// Computes the 0-based LSP `{ line, character }` UTF-16 position of the first occurrence of `n` in `s`.
///
/// # Intent
/// Allows tests to pinpoint cursor locations in `.kratu` fixtures by readable snippet text
/// instead of brittle hardcoded line/column numbers.
fn cursor_pos(s: &str, n: &str) -> Value {
    let o = s.find(n).unwrap();
    let ls = s[..o].rfind('\n').map_or(0, |i| i + 1);
    json!({"line": s[..o].matches('\n').count(), "character": s[ls..o].encode_utf16().count()})
}

/// Sends a one-way LSP JSON-RPC notification over `c`.
fn send_note(c: &Connection, m: &str, p: Value) {
    let nt = Notification::new(m.into(), p);
    c.sender.send(nt.into()).unwrap();
}

/// Sends a synchronous LSP JSON-RPC request over `c` and returns its `response_result` payload.
///
/// # How It Delivers
/// Prefixes `textDocument/` automatically for document requests while leaving lifecycle methods
/// (`initialize`, `shutdown`) unprefixed.
fn send_request(c: &Connection, m: &str, p: Value) -> Value {
    let td = format!("textDocument/{m}");
    let nm = [&td, m][usize::from(m == "initialize" || m == "shutdown")];
    let rq = Request::new(1.into(), nm.into(), p);
    c.sender.send(rq.into()).unwrap();
    let Message::Response(r) = c.receiver.recv().unwrap() else {
        panic!()
    };
    r.response_result.unwrap()
}

/// Sends `textDocument/didOpen` or `textDocument/didChange` and awaits the published `Diagnostic` list.
fn publish_diags(c: &Connection, m: &str, u: &str, t: &str) -> Vec<Diagnostic> {
    let p = json!({"textDocument":{"uri":u,"languageId":"kratu","version":1,"text":t},"contentChanges":[{"text":t}]});
    send_note(c, &format!("textDocument/{m}"), p);
    let Message::Notification(n) = c.receiver.recv().unwrap() else {
        panic!()
    };
    let d: PublishDiagnosticsParams = serde_json::from_value(n.params).unwrap();
    d.diagnostics
}

/// Verifies `default_host_schema()` parity on `cube.kratu`, `< 1 ms` median `didChange` latency,
/// diagnostic codes/secondary spans (`E0201`), hover, completion, go-to-definition, and symbols.
#[test]
fn default_schema_and_lsp_roundtrip() {
    assert_eq!((json!(S::MODULE), json!(S::EVENT)), (json!(2), json!(24)));
    let cube = include_str!("../../../examples/sandbox/assets/scripts/cube.kratu");
    let p = kratu::parse(cube);
    let (m, w) = kratu::sema::analyze_with_warnings(&p, &default_host_schema()).unwrap();
    assert!(p.diagnostics.is_empty() && w.is_empty() && m.name == "sandbox::cube");

    let (cli, srv) = Connection::memory();
    let th = std::thread::spawn(move || run_server(&srv).unwrap());
    let cu = "file:///cube.kratu";
    send_request(&cli, "initialize", json!({}));
    send_note(&cli, "initialized", json!({}));
    assert!(publish_diags(&cli, "didOpen", cu, cube).is_empty());

    let mut ts = [0.0; 11];
    for x in &mut ts {
        let t = Instant::now();
        assert!(publish_diags(&cli, "didChange", cu, cube).is_empty());
        *x = t.elapsed().as_secs_f64() * 1e3;
    }
    ts.sort_by(f64::total_cmp);
    println!("median didChange latency: {:.3} ms", ts[5]);
    assert!(ts[5] < 1.0);

    let td =
        |u: &str, s: &str, n: &str| json!({"textDocument":{"uri":u},"position":cursor_pos(s,n)});
    let (bu, bad) = (
        "file:///bad.kratu",
        "module bad;\nstate S { @default A, B }\nresource R { x: f32 = 1.0 }\nsys s(a: &R, b: &mut R) {}\non add<CompX>(e: Entity) {}\n",
    );
    let bd = publish_diags(&cli, "didOpen", bu, bad);
    assert_eq!(bd[0].code, Some(NumberOrString::String("E0201".into())));
    assert!(!bd[0].related_information.as_ref().unwrap().is_empty());
    assert!(bd[0].message.contains("help:"));
    for (m, u, s, n, k) in [
        ("hover", cu, cube, "CubeMotion {", "size: 16 B"),
        ("hover", cu, cube, "surf.base_color", "SurfaceParams"),
        ("completion", cu, cube, "with<Cube>()", "update(|c| { })"),
        ("hover", bu, bad, "S {", "@default A"),
    ] {
        assert!(send_request(&cli, m, td(u, s, n)).to_string().contains(k));
    }
    let def = send_request(&cli, "definition", td(cu, cube, "pulse_01(t, 1.8)"));
    assert_eq!(def["range"]["start"], cursor_pos(cube, "pulse_01(t: f32"));
    let sym = send_request(&cli, "documentSymbol", json!({"textDocument":{"uri":cu}})).to_string();
    let has = |k: &str| sym.contains(k);
    assert!(has("orbit_cubes") && has("\"kind\":12") && has("FixedUpdate"));
    let bsym = send_request(&cli, "documentSymbol", json!({"textDocument":{"uri":bu}})).to_string();
    assert!(bsym.contains("\"name\":\"CompX\""));
    send_request(&cli, "shutdown", json!(null));
    send_note(&cli, "exit", json!(null));
    th.join().unwrap();
}

/// Verifies rich hover cards across user declarations (including `///` comments), custom/host
/// types, keywords, `@` attributes, `!` macros, and fluent query / `InputSnapshot` methods.
#[test]
fn hover_covers_user_types_custom_types_and_keywords_with_examples() {
    let (cli, srv) = Connection::memory();
    let th = std::thread::spawn(move || run_server(&srv).unwrap());
    send_request(&cli, "initialize", json!({}));
    send_note(&cli, "initialized", json!({}));

    let uri = "file:///hover_rich.kratu";
    let src = r#"@meta(title: "Hover Demo")
module demo::hover;

extern resource FrameTime, InputSnapshot;
extern component Transform, SurfaceParams, MeshSource;

/// Custom orbit parameters shared across entities.
struct OrbitSpec {
    radius: f32 = 2.0,
    label: InlineStr<16> = "ring",
}

/// Faction alignment tag enum.
enum Faction {
    Neutral = 0,
    Solar = 1,
}

/// Zero-byte hero marker.
tag Hero;

/// Tracks lock-on target entity.
relation LockedOnto;

/// Transient energy shield stored in SparseSet.
@sparse
component EnergyShield {
    hp: f32 = 50.0,
    owner: Option<Entity> = None,
}

/// Global match configuration resource.
resource MatchRules {
    gravity: vec3 = vec3(0.0, -9.81, 0.0),
}

state GameMode {
    @default Warmup,
    Live,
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

@par
sys tick_shields(time: &FrameTime, input: &InputSnapshot, rules: &MatchRules) {
    if input.just_pressed(Key::Space) {
        info!("gravity {}", rules.gravity);
    }
    let _dt = time.fixed_dt;
    query(sh: &mut EnergyShield)
        .with<Hero>()
        .filter(|c| c.sh.hp > 0.0)
        .update(|c| { c.sh.hp += 1.0; });
}

schedule FixedUpdate when in_state(GameMode::Live) {
    spawn_batch_dummy,
}

sys spawn_batch_dummy {
    spawn { Hero, Transform {} };
    assert!(true, "ok");
}
"#;
    let ds = publish_diags(&cli, "didOpen", uri, src);
    assert!(
        ds.iter()
            .all(|d| d.severity != Some(DiagnosticSeverity::ERROR)),
        "unexpected error diags: {ds:?}"
    );

    let hover_at = |needle: &str| -> String {
        let p = json!({"textDocument": {"uri": uri}, "position": cursor_pos(src, needle)});
        send_request(&cli, "hover", p)["contents"]["value"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    };

    // 1. User-defined types (including extracted `///` doc comments + Example blocks)
    for (needle, expected_snippet, expected_doc) in [
        ("OrbitSpec {", "User POD Struct", "Custom orbit parameters"),
        ("Faction {", "User POD Enum", "Faction alignment tag enum"),
        ("Hero;", "User Marker Tag", "Zero-byte hero marker"),
        (
            "LockedOnto;",
            "User Entity Relationship",
            "Tracks lock-on target",
        ),
        (
            "EnergyShield {",
            "@sparse component EnergyShield",
            "Transient energy shield",
        ),
        (
            "MatchRules {",
            "User ECS Resource",
            "Global match configuration",
        ),
        ("GameMode {", "User World State", "**Example**"),
        ("HitEvent {", "entity event HitEvent", "**Example**"),
        ("PointsMsg {", "User Message Stream", "**Example**"),
        ("SentinelAi for", "User Entity FSM Component", "**Example**"),
    ] {
        let md = hover_at(needle);
        assert!(
            md.contains(expected_snippet)
                && md.contains(expected_doc)
                && md.contains("**Example**"),
            "hover on `{needle}` missing `{expected_snippet}` or `{expected_doc}`:\n{md}"
        );
    }

    // 2. Custom & built-in host types (`InlineStr`, `Option`, `Entity`, `vec3`, `SurfaceParams`, `MeshSource`, `FrameTime`, `Key::Space`)
    for (needle, expected) in [
        ("InlineStr<16>", "Custom POD Type"),
        ("Option<Entity>", "Custom POD Type"),
        ("Entity> = None", "Built-in ECS Handle"),
        ("vec3 = vec3", "Built-in Math Vector"),
        ("SurfaceParams", "Hot Render Sync Component"),
        ("MeshSource;", "Render Sync Mesh Component"),
        ("FrameTime,", "Read-Only Host Resource"),
        ("Space)", "Built-in Enum"),
        ("f32 = 2.0", "Primitive Scalar Type"),
    ] {
        let md = hover_at(needle);
        assert!(
            md.contains(expected) && md.contains("**Example**"),
            "hover on custom/host type `{needle}` missing `{expected}` or Example:\n{md}"
        );
    }

    // 3. Language keywords, `@` attributes, `!` macros, and `.fluent` methods
    for (needle, expected) in [
        ("module demo", "**Keyword** `module`"),
        ("struct OrbitSpec", "**Keyword** `struct`"),
        ("component EnergyShield", "**Keyword** `component`"),
        ("resource MatchRules", "**Keyword** `resource`"),
        ("relation LockedOnto", "**Keyword** `relation`"),
        ("entity event HitEvent", "**Keyword** `entity event`"),
        ("fsm SentinelAi", "**Keyword** `fsm`"),
        ("schedule FixedUpdate", "**Keyword** `schedule`"),
        ("spawn { Hero", "**Keyword** `spawn`"),
        ("query(sh: &mut", "**Keyword** `query`"),
        ("in_state(GameMode", "**Keyword** `in_state`"),
        ("@meta(title", "**Attribute** `@meta`"),
        ("@sparse", "**Attribute** `@sparse`"),
        ("@par", "**Attribute** `@par`"),
        ("info!(\"gravity", "**Built-in Macro** `info!`"),
        ("assert!(true", "**Built-in Macro** `assert!`"),
        ("with<Hero>()", "**Fluent Query Filter** `.with`"),
        ("filter(|c|", "**Row Predicate Filter** `.filter`"),
        (
            "update(|c|",
            "**Parallel-Capable Mutable Query Sink** `.update`",
        ),
        (
            "just_pressed(Key",
            "**InputSnapshot Keyboard Method** `.just_pressed`",
        ),
    ] {
        let md = hover_at(needle);
        assert!(
            md.contains(expected) && md.contains("**Example**"),
            "hover on keyword/construct `{needle}` missing `{expected}` or Example:\n{md}"
        );
    }

    send_request(&cli, "shutdown", json!(null));
    send_note(&cli, "exit", json!(null));
    th.join().unwrap();
}
