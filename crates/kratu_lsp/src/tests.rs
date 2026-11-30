//! Unit tests for `kratu_lsp` internals: hover cards (`docs.rs`), UTF-8/UTF-16 position
//! mapping, comment/string masking, declaration scanning, and `HostSchema` parity.

use std::time::Instant;

use kratu::mir::{HostSchema, HostTypeSchema};
use lsp_server::{Connection, Message, Notification, Request};
use lsp_types::{SymbolKind as S, *};
use serde_json::{Value, json};

use crate::{
    byte_to_position, code_context_start,
    docs::{
        attr_doc, builtin_symbol_doc, contextual_keyword_doc, hard_keyword_doc, host_type_extra,
        macro_doc, method_doc,
    },
    extract_doc_comment, hover_token, position_to_byte, run_server, scan_decls,
    schema::default_host_schema,
    span_to_range,
};

/// Computes the 0-based LSP `{ line, character }` UTF-16 position of the first occurrence of `n` in `s`.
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
fn send_request(c: &Connection, m: &str, p: Value) -> Value {
    let td = format!("textDocument/{m}");
    let nm = [&td, m][usize::from(m == "initialize" || m == "shutdown")];
    let rq = Request::new(1.into(), nm.into(), p);
    c.sender.send(rq.into()).unwrap();
    let Message::Response(r) = c.receiver.recv().unwrap() else {
        panic!("expected LSP Response")
    };
    r.response_result.unwrap()
}

/// Sends `textDocument/didOpen` or `textDocument/didChange` and awaits the published `Diagnostic` list.
fn publish_diags(c: &Connection, m: &str, u: &str, t: &str) -> Vec<Diagnostic> {
    let p = json!({"textDocument":{"uri":u,"languageId":"kratu","version":1,"text":t},"contentChanges":[{"text":t}]});
    send_note(c, &format!("textDocument/{m}"), p);
    let Message::Notification(n) = c.receiver.recv().unwrap() else {
        panic!("expected PublishDiagnostics notification")
    };
    let d: PublishDiagnosticsParams = serde_json::from_value(n.params).unwrap();
    d.diagnostics
}

fn assert_host_type_eq(lhs: &HostTypeSchema, rhs: &HostTypeSchema) {
    assert_eq!(lhs.name, rhs.name, "host type name mismatch");
    assert_eq!(
        lhs.schema_hash, rhs.schema_hash,
        "schema_hash mismatch for `{}`",
        lhs.name
    );
    assert_eq!(lhs.size, rhs.size, "size mismatch for `{}`", lhs.name);
    assert_eq!(lhs.align, rhs.align, "align mismatch for `{}`", lhs.name);
    assert_eq!(
        lhs.readonly, rhs.readonly,
        "readonly mismatch for `{}`",
        lhs.name
    );
    assert_eq!(
        lhs.default_bytes, rhs.default_bytes,
        "default_bytes mismatch for `{}`",
        lhs.name
    );
    assert_eq!(
        lhs.fields.len(),
        rhs.fields.len(),
        "field count mismatch for `{}`",
        lhs.name
    );
    for (lf, rf) in lhs.fields.iter().zip(&rhs.fields) {
        assert_eq!(lf.name, rf.name, "field name mismatch in `{}`", lhs.name);
        assert_eq!(
            lf.ty, rf.ty,
            "field type mismatch in `{}.{}`",
            lhs.name, lf.name
        );
        assert_eq!(
            lf.offset, rf.offset,
            "field offset mismatch in `{}.{}`",
            lhs.name, lf.name
        );
        assert_eq!(
            lf.size, rf.size,
            "field size mismatch in `{}.{}`",
            lhs.name, lf.name
        );
        assert_eq!(
            lf.align, rf.align,
            "field align mismatch in `{}.{}`",
            lhs.name, lf.name
        );
        assert_eq!(
            lf.readonly, rf.readonly,
            "field readonly mismatch in `{}.{}`",
            lhs.name, lf.name
        );
    }
}

/// Verifies exact structural, hash, field, and default-byte parity between
/// `schema::default_host_schema()` and `kratu::HostSchema::standard()`.
#[test]
fn default_host_schema_matches_kratu_standard_schema() {
    let lsp = default_host_schema();
    let std_schema = HostSchema::standard();

    assert_eq!(lsp.components.len(), std_schema.components.len());
    for (l, r) in lsp.components.iter().zip(&std_schema.components) {
        assert_host_type_eq(l, r);
    }

    assert_eq!(lsp.resources.len(), std_schema.resources.len());
    for (l, r) in lsp.resources.iter().zip(&std_schema.resources) {
        assert_host_type_eq(l, r);
    }

    assert_eq!(lsp.events.len(), std_schema.events.len());
    assert_eq!(lsp.messages.len(), std_schema.messages.len());
    for (l, r) in lsp.messages.iter().zip(&std_schema.messages) {
        assert_host_type_eq(l, r);
    }

    assert_eq!(lsp.extern_fns.len(), std_schema.extern_fns.len());
    for (l, r) in lsp.extern_fns.iter().zip(&std_schema.extern_fns) {
        assert_eq!(l.path, r.path);
        assert_eq!(l.symbol, r.symbol);
        assert_eq!(l.params, r.params);
        assert_eq!(l.ret, r.ret);
    }

    assert_eq!(lsp.extern_systems.len(), std_schema.extern_systems.len());
    assert_eq!(lsp.extern_sets.len(), std_schema.extern_sets.len());
}

/// Verifies `default_host_schema()` parity on `01_ecs_queries.kratu`, `< 1 ms` median `didChange` latency,
/// diagnostic codes/secondary spans (`E0201`), hover, completion, go-to-definition, and symbols.
#[test]
fn default_schema_and_lsp_roundtrip() {
    assert_eq!((json!(S::MODULE), json!(S::EVENT)), (json!(2), json!(24)));
    let ecs = include_str!("../../../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu");
    let p = kratu::parse(ecs);
    let (m, w) = kratu::sema::analyze_with_warnings(&p, &default_host_schema()).unwrap();
    assert!(p.diagnostics.is_empty() && w.is_empty() && m.name == "features::ecs_queries");

    let (cli, srv) = Connection::memory();
    let th = std::thread::spawn(move || run_server(&srv).unwrap());
    let cu = "file:///01_ecs_queries.kratu";
    send_request(&cli, "initialize", json!({}));
    send_note(&cli, "initialized", json!({}));
    assert!(publish_diags(&cli, "didOpen", cu, ecs).is_empty());

    let mut ts = [0.0; 11];
    for x in &mut ts {
        let t = Instant::now();
        assert!(publish_diags(&cli, "didChange", cu, ecs).is_empty());
        *x = t.elapsed().as_secs_f64() * 1e3;
    }
    ts.sort_by(f64::total_cmp);
    println!("median didChange latency: {:.3} ms", ts[5]);
    let budget_ms = if cfg!(debug_assertions) { 3.0 } else { 1.0 };
    assert!(
        ts[5] < budget_ms,
        "median didChange latency {:.3} ms exceeded {budget_ms:.1} ms",
        ts[5]
    );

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
        ("hover", cu, ecs, "MoverState {", "size: 16 B"),
        ("hover", cu, ecs, "surf.emissive", "SurfaceParams"),
        ("completion", cu, ecs, "with<Mover>()", "update(|c| { })"),
        ("hover", bu, bad, "S {", "@default A"),
    ] {
        assert!(send_request(&cli, m, td(u, s, n)).to_string().contains(k));
    }
    let def = send_request(&cli, "definition", td(cu, ecs, "clamp_lane_speed(st.speed, mult)"));
    assert_eq!(def["range"]["start"], cursor_pos(ecs, "clamp_lane_speed(raw: f32"));
    let sym = send_request(&cli, "documentSymbol", json!({"textDocument":{"uri":cu}})).to_string();
    let has = |k: &str| sym.contains(k);
    assert!(has("step_movers") && has("\"kind\":12") && has("FixedUpdate"));
    let bsym = send_request(&cli, "documentSymbol", json!({"textDocument":{"uri":bu}})).to_string();
    assert!(bsym.contains("\"name\":\"CompX\""));
    send_request(&cli, "shutdown", json!(null));
    send_note(&cli, "exit", json!(null));
    th.join().unwrap();
}

/// Verifies UTF-8 / UTF-16 position conversion across multi-byte Unicode, emoji (`🦀`), CJK,
/// accented characters, CRLF lines, empty files, EOF, and out-of-bounds lines/columns.
#[test]
fn utf8_utf16_position_edge_cases() {
    // Empty file
    let empty_ls = vec![0];
    assert_eq!(byte_to_position(&empty_ls, "", 0), Position::new(0, 0));
    assert_eq!(byte_to_position(&empty_ls, "", 99), Position::new(0, 0));
    assert_eq!(position_to_byte(&empty_ls, "", Position::new(0, 0)), 0);
    assert_eq!(position_to_byte(&empty_ls, "", Position::new(5, 12)), 0);

    // Multi-byte text:
    // Line 0: `let s = "🦀"; // 中文`
    //   `🦀` = 4 UTF-8 bytes, 2 UTF-16 code units!
    //   `中`, `文` = 3 UTF-8 bytes each, 1 UTF-16 code unit each.
    // Line 1 (CRLF): `let café = 1;` (`é` = 2 UTF-8 bytes, 1 UTF-16 code unit)
    // Line 2 (EOF without trailing newline): `let x = 2;`
    let text = "let s = \"🦀\"; // 中文\r\nlet café = 1;\r\nlet x = 2;";
    let mut ls = vec![0];
    text.match_indices('\n').for_each(|(i, _)| ls.push(i + 1));

    let crab_byte = text.find('🦀').unwrap();
    let after_crab_byte = crab_byte + '🦀'.len_utf8();
    let cjk_byte = text.find('中').unwrap();
    let cafe_e_byte = text.find('é').unwrap();
    let eof_byte = text.len();

    // `let s = "` is 9 ASCII chars -> UTF-16 col 9; `🦀` occupies cols 9..11.
    assert_eq!(byte_to_position(&ls, text, crab_byte), Position::new(0, 9));
    assert_eq!(
        byte_to_position(&ls, text, after_crab_byte),
        Position::new(0, 11)
    );
    // Mid-emoji byte clamps down to `crab_byte` via `floor_char_boundary` without panicking.
    assert_eq!(
        byte_to_position(&ls, text, crab_byte + 2),
        Position::new(0, 9)
    );
    assert_eq!(position_to_byte(&ls, text, Position::new(0, 9)), crab_byte);
    assert_eq!(
        position_to_byte(&ls, text, Position::new(0, 11)),
        after_crab_byte
    );
    // Mid-surrogate column (10) lands at `after_crab_byte` once `utf16_col` exceeds 10.
    assert_eq!(
        position_to_byte(&ls, text, Position::new(0, 10)),
        after_crab_byte
    );

    // CJK characters on line 0 (`"; // ` is 6 chars -> 11 + 6 = 17)
    let cjk_pos = byte_to_position(&ls, text, cjk_byte);
    assert_eq!(cjk_pos, Position::new(0, 17));
    assert_eq!(position_to_byte(&ls, text, cjk_pos), cjk_byte);

    // Accented char on line 1 (`let caf` is 7 chars)
    let e_pos = byte_to_position(&ls, text, cafe_e_byte);
    assert_eq!(e_pos, Position::new(1, 7));
    assert_eq!(position_to_byte(&ls, text, e_pos), cafe_e_byte);

    // Out-of-bounds column on CRLF line clamps before `\r\n`
    let line1_end = text.find("\r\nlet x").unwrap();
    assert_eq!(
        position_to_byte(&ls, text, Position::new(1, 500)),
        line1_end
    );

    // EOF and out-of-bounds line clamp cleanly
    let eof_pos = byte_to_position(&ls, text, eof_byte);
    assert_eq!(eof_pos, Position::new(2, 10));
    assert_eq!(position_to_byte(&ls, text, Position::new(99, 99)), eof_byte);
    assert_eq!(byte_to_position(&ls, text, eof_byte + 50), eof_pos);

    // Inverted span (`end < start`) clamps end to start
    let range = span_to_range(&ls, text, &(after_crab_byte..crab_byte));
    assert_eq!(range["start"], json!({"line": 0, "character": 11}));
    assert_eq!(range["end"], json!({"line": 0, "character": 11}));
}

/// Verifies `code_context_start`, `hover_token`, `extract_doc_comment`, and `scan_decls`
/// across comments, nested block comments, strings, block doc comments, and raw Unicode.
#[test]
fn lexer_helpers_and_scan_decls_edge_cases() {
    let src = concat!(
        "// --- Banner ---\n",
        "/* outer /* nested module */ still comment */\n",
        "/*\n * Block documented struct.\n * Second line.\n */\n",
        "struct DocBox { label: InlineStr<16> = \"escaped \\\"module\\\" 🦀\" }\n",
        "// trailing line comment\n",
        "tag Alpha, Beta;\n",
        "// 🦀 raw emoji in malformed code below:\n",
        "🦀 component Broken { x: f32\n",
    );

    // Inside line comment -> None
    assert!(code_context_start(src, src.find("Banner").unwrap()).is_none());
    // Inside nested block comment -> None
    assert!(code_context_start(src, src.find("nested").unwrap()).is_none());
    assert!(code_context_start(src, src.find("still comment").unwrap()).is_none());
    // Inside string literal with escaped quotes -> None
    assert!(hover_token(src, src.find("escaped").unwrap()).is_none());
    assert!(hover_token(src, src.find("\\\"module").unwrap() + 2).is_none());
    // Whitespace / punctuation -> None
    assert!(hover_token(src, src.find("{ label").unwrap()).is_none());

    // Block doc comment extracted cleanly; banner skipped
    let struct_pos = src.find("struct DocBox").unwrap();
    let doc = extract_doc_comment(src, struct_pos).unwrap();
    assert_eq!(doc, "Block documented struct.\nSecond line.");

    let decls = scan_decls(src);
    assert!(
        decls
            .iter()
            .any(|d| d.name == "DocBox" && d.kind == "struct")
    );
    assert!(decls.iter().any(|d| d.name == "Alpha" && d.kind == "tag"));
    assert!(decls.iter().any(|d| d.name == "Beta" && d.kind == "tag"));
    assert!(
        decls
            .iter()
            .any(|d| d.name == "Broken" && d.kind == "component")
    );
}

/// Exhaustively exercises every match arm in `docs.rs` (`attr_doc`, `macro_doc`,
/// `hard_keyword_doc`, `contextual_keyword_doc`, `method_doc`, `host_type_extra`, and
/// `builtin_symbol_doc` including math intrinsics, schedules, namespaces, and scalars).
#[test]
fn docs_module_exhaustive_coverage() {
    for attr in ["meta", "default", "sparse", "no_pad", "par", "immutable"] {
        let md = attr_doc(attr).unwrap_or_else(|| panic!("missing attr `{attr}`"));
        assert!(md.contains("**Example**") && md.contains(&format!("@{attr}")));
    }
    assert!(attr_doc("nonexistent_attr").is_none());

    for mac in ["trace", "debug", "info", "warn", "error", "assert"] {
        let md = macro_doc(mac).unwrap_or_else(|| panic!("missing macro `{mac}`"));
        assert!(md.contains("**Example**") && md.contains(&format!("{mac}!")));
    }
    assert!(macro_doc("println").is_none());

    // Multi-word `entity event` from either token
    let ee1 = hard_keyword_doc("entity", None, Some("event")).unwrap();
    let ee2 = hard_keyword_doc("event", Some("entity"), None).unwrap();
    assert_eq!(ee1, ee2);
    assert!(ee1.contains("EntityEvent"));

    for kw in [
        "module",
        "use",
        "extern",
        "const",
        "struct",
        "enum",
        "component",
        "tag",
        "resource",
        "state",
        "substate",
        "fsm",
        "relation",
        "event",
        "message",
        "schedule",
        "sys",
        "on",
        "fn",
        "let",
        "mut",
        "if",
        "else",
        "for",
        "in",
        "match",
        "return",
        "break",
        "continue",
        "as",
        "true",
        "false",
        "spawn",
        "spawn_batch",
        "set_state",
        "once",
        "while",
        "loop",
    ] {
        let md = hard_keyword_doc(kw, None, None)
            .unwrap_or_else(|| panic!("missing hard keyword `{kw}`"));
        assert!(md.contains("**Example**"), "keyword `{kw}` missing example");
    }
    assert!(hard_keyword_doc("entity", None, None).is_none());

    for ckw in [
        "query",
        "messages",
        "require",
        "of",
        "transition",
        "when",
        "do",
        "on_enter",
        "tick",
        "on_exit",
        "set",
        "chain",
        "before",
        "after",
        "pre",
        "post",
        "children",
        "in_state",
        "insert",
        "remove",
        "despawn",
        "add",
        "add_relation",
        "remove_relation",
        "trigger",
        "send",
        "Some",
        "None",
    ] {
        let md = contextual_keyword_doc(ckw)
            .unwrap_or_else(|| panic!("missing contextual keyword `{ckw}`"));
        assert!(
            md.contains("**Example**"),
            "contextual keyword `{ckw}` missing example"
        );
    }
    assert!(contextual_keyword_doc("not_a_keyword").is_none());

    for m in [
        "with",
        "without",
        "changed",
        "added",
        "entity",
        "named",
        "filter",
        "probe",
        "update",
        "for_each",
        "spawn",
        "despawn",
        "trigger",
        "send",
        "reduce",
        "count",
        "any",
        "is_pressed",
        "just_pressed",
        "mouse_pressed",
        "translation",
        "forward",
        "right",
        "up",
        "is_some",
        "is_none",
        "unwrap_or",
        "len",
        "is_empty",
    ] {
        let md = method_doc(m).unwrap_or_else(|| panic!("missing method `{m}`"));
        assert!(md.contains("**Example**"), "method `{m}` missing example");
    }
    assert!(method_doc("unknown_method").is_none());

    for ht in [
        "Transform",
        "GlobalTransform",
        "SurfaceParams",
        "ShaderUniforms",
        "SurfaceAssets",
        "MeshSource",
        "LightParams",
        "CameraParams",
        "EntityName",
        "DespawnOnExit",
        "ChildOf",
        "FrameTime",
        "InputSnapshot",
        "TransformLayout",
        "AppExit",
    ] {
        let (sum, ex) = host_type_extra(ht).unwrap_or_else(|| panic!("missing host type `{ht}`"));
        assert!(!sum.is_empty() && !ex.is_empty());
    }
    assert!(host_type_extra("UnknownHostType").is_none());

    for (sym, ns) in [
        ("Key", None),
        ("Space", Some("Key")),
        ("MouseButton", None),
        ("Left", Some("MouseButton")),
        ("debug", None),
        ("gizmo_line", Some("debug")),
        ("gizmo_sphere", None),
        ("gizmo_aabb", None),
        ("InlineStr", None),
        ("Option", None),
        ("Entity", None),
        ("vec2", None),
        ("vec3", None),
        ("vec4", None),
        ("quat", None),
        ("mat4", None),
        ("Startup", None),
        ("PreUpdate", None),
        ("Update", None),
        ("FixedUpdate", None),
        ("PostUpdate", None),
        ("Last", None),
        ("OnEnter", None),
        ("OnExit", None),
        ("abs", None),
        ("min", None),
        ("max", None),
        ("clamp", None),
        ("mix", None),
        ("sqrt", None),
        ("sin", None),
        ("cos", None),
        ("dot", None),
        ("cross", None),
        ("length", None),
        ("normalize", None),
        ("bool", None),
        ("u8", None),
        ("i8", None),
        ("u16", None),
        ("i16", None),
        ("u32", None),
        ("i32", None),
        ("u64", None),
        ("i64", None),
        ("usize", None),
        ("f32", None),
        ("f64", None),
    ] {
        let md = builtin_symbol_doc(sym, ns)
            .unwrap_or_else(|| panic!("missing builtin `{sym}` ({ns:?})"));
        assert!(
            md.contains("**Example**"),
            "builtin `{sym}` missing example"
        );
    }
    assert!(builtin_symbol_doc("totally_unknown_symbol", None).is_none());
}

#[test]
fn p2_lsp_scan_decls_completions_scoped_hover_and_docs() {
    let src = "\
module test::lsp_p2;
resource R1 { a: f32 = 1.0 }
resource R2 { b: f32 = 2.0 }
state S { @meta(k: 1) Idle, @default Run }
sys first(t: &R1) { let _ = t.a; }
sys second(t: &R2) { let _ = t.b; }
schedule Update { first, second }
";
    let decls = scan_decls(src);
    let s_decl = decls.iter().find(|d| d.name == "S").unwrap();
    assert_eq!(
        s_decl.variants,
        vec![("Idle".into(), false), ("Run".into(), true)]
    );

    assert!(crate::KEY_VARIANTS.split(',').any(|k| k == "SuperLeft"));
    assert!(crate::KEY_VARIANTS.split(',').any(|k| k == "CapsLock"));
    assert!(
        crate::docs::host_type_extra("LightParams")
            .unwrap()
            .0
            .contains("1 = Directional")
    );
    assert!(
        crate::docs::host_type_extra("LightParams")
            .unwrap()
            .0
            .contains("2 = Spot")
    );
    assert!(
        crate::docs::builtin_symbol_doc("gizmo_aabb", Some("debug"))
            .unwrap()
            .contains("min: vec3, max: vec3")
    );

    // Custom HostSchema should not reuse stale global cache entries.
    let mut custom_schema = HostSchema::default();
    custom_schema.components.push(HostTypeSchema {
        name: "CustomCompXYZ".into(),
        size: 4,
        align: 4,
        schema_hash: 0x1234,
        readonly: false,
        fields: Vec::new(),
        default_bytes: vec![0; 4],
        ..HostTypeSchema::default()
    });
    let cached = crate::cached_general_static_completions(&custom_schema);
    assert!(cached.iter().any(|v| v["label"] == "CustomCompXYZ"));

    // System-scoped hover resolves `t` to R2 in `second`, not R1 from `first`.
    let mut lsp = crate::LspState::new();
    lsp.upsert("file:///scoped.kratu".into(), src.to_owned());
    let doc = lsp.docs.get("file:///scoped.kratu").unwrap();
    let byte = src.find("t.b").unwrap();
    let tok = hover_token(src, byte).unwrap();
    let md = crate::hover_md(lsp.active_schema(), doc, &tok, byte).unwrap();
    assert!(md.contains("R2"), "expected R2 hover, got:\n{md}");
    assert!(!md.contains("R1"), "leaked R1 into second():\n{md}");
}

#[test]
fn m1_lsp_prelude_option_sparse_array_and_int_inference() {
    let src = "\
module test::m1_lsp;
use kalpa::prelude;

component Health { hp: f32 = 10.0 }
component Shield { power: f32 = 5.0 }
component Buffer { data: [u8; 64] = [0: 1_u8, 63: 2_u8, ..] }

sys tick(time: &FrameTime) {
    let count: u32 = 4;
    let mut sum = 0;
    for i in 0..count {
        sum += i;
    }
    let _ = sum + (time.dt as u32);
    query(h: &mut Health, sh: Option<&mut Shield>, bf: Option<&Buffer>).update(|c| {
        if c.sh.is_some() {
            c.sh.power = c.sh.power + 1.0;
            if let Some(s) = c.sh {
                let _ = s.power;
            }
            let _ok = c.sh.is_some();
        }
        if c.bf.is_some() {
            let _b = c.bf.data[0];
        }
        if c.bf.is_none() {
            c.h.hp += 1.0;
        }
    });
}

schedule Update { tick }
";
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m1_lsp.kratu".into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m1_lsp.kratu"));

    // Completion after `use kalpa::` suggests `prelude`.
    let partial = "module test::c;\nuse kalpa::";
    lsp.upsert("file:///c.kratu".into(), partial.to_owned());
    let doc_c = lsp.docs.get("file:///c.kratu").unwrap();
    let items = lsp.complete(doc_c, partial.len()).unwrap();
    assert!(
        items.iter().any(|i| i["label"] == "prelude"),
        "expected `prelude` completion after `kalpa::`, got: {items:#?}"
    );

    // Hovering `prelude` and `kalpa` in `use kalpa::prelude;` renders the prelude card with `time.elapsed`.
    let doc = lsp.docs.get("file:///m1_lsp.kratu").unwrap();
    let p_byte = src.find("prelude;").unwrap();
    let p_tok = hover_token(src, p_byte).unwrap();
    let p_md = crate::hover_md(lsp.active_schema(), doc, &p_tok, p_byte).unwrap();
    assert!(p_md.contains("Standard Kalpa Host Prelude"), "{p_md}");
    assert!(
        p_md.contains("time.elapsed") && !p_md.contains("elapsed_f64"),
        "{p_md}"
    );

    let k_byte = src.find("kalpa::prelude;").unwrap();
    let k_tok = hover_token(src, k_byte).unwrap();
    let k_md = crate::hover_md(lsp.active_schema(), doc, &k_tok, k_byte).unwrap();
    assert!(k_md.contains("Standard Kalpa Host Prelude"), "{k_md}");
    assert!(
        k_md.contains("time.elapsed") && !k_md.contains("elapsed_f64"),
        "{k_md}"
    );

    // `query` doc mentions `Option<&T>` / `Option<&mut T>`.
    let q_doc = contextual_keyword_doc("query").unwrap();
    assert!(q_doc.contains("Option<&T>"), "{q_doc}");
}

#[test]
fn m2_lsp_destructured_closures_single_and_let_else() {
    let src = r#"
module m2::lsp_test;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Shield { hp: f32 = 10.0 }
tag Hero;

sys step {
    let Some(hero) = single(p: &Pos).with<Hero>() else {
        return;
    };
    let _hx = hero.x;

    query(tf: &mut Transform, pos: &Pos, sh: ?&Shield).update(|(tf, pos, sh)| {
        tf.translation.x += pos.x;
        if sh.is_some() {
            let _ = sh;
        }
    });
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_lsp.kratu".into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m2_lsp.kratu"));

    let doc = lsp.docs.get("file:///m2_lsp.kratu").unwrap();

    // Hovering `single` renders contextual docs with Example
    let s_byte = src.find("single(p: &Pos)").unwrap();
    let s_tok = hover_token(src, s_byte).unwrap();
    let s_md = crate::hover_md(lsp.active_schema(), doc, &s_tok, s_byte).unwrap();
    assert!(s_md.contains("Singleton Entity Snapshot Query"), "{s_md}");
    assert!(s_md.contains("**Example**"), "{s_md}");

    // Hovering destructured closure binding `pos` shows query term type `Pos`
    let pos_byte = src.find("pos.x").unwrap();
    let pos_tok = hover_token(src, pos_byte).unwrap();
    let pos_md = crate::hover_md(lsp.active_schema(), doc, &pos_tok, pos_byte).unwrap();
    assert!(pos_md.contains("Pos"), "{pos_md}");

    // Hovering `hero.x` (bound via `let Some(hero) = single(p: &Pos) else { ... }`) resolves `Pos.x`
    let hx_dot = src.find("hero.x").unwrap() + "hero.".len();
    let hx_tok = hover_token(src, hx_dot).unwrap();
    let hx_md = crate::hover_md(lsp.active_schema(), doc, &hx_tok, hx_dot).unwrap();
    assert!(hx_md.contains("Pos.x: f32"), "{hx_md}");

    // Dot-completion after `hero.` (even mid-edit with retained MIR) suggests `Pos` fields (`x`, `y`)
    let edited = src.replace("let _hx = hero.x;", "let _hx = hero.");
    lsp.upsert("file:///m2_lsp.kratu".into(), edited.clone());
    let doc_c = lsp.docs.get("file:///m2_lsp.kratu").unwrap();
    let complete_pos = edited.find("let _hx = hero.").unwrap() + "let _hx = hero.".len();
    let items = lsp.complete(doc_c, complete_pos).unwrap();
    assert!(
        items.iter().any(|i| i["label"] == "x") && items.iter().any(|i| i["label"] == "y"),
        "expected Pos field completions for `hero.`, got: {items:#?}"
    );
}

#[test]
fn m2_iter2_lsp_renamed_destructured_single_tuple_and_fsm_scope() {
    let src = r#"
module m2::iter2_lsp;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Shield { hp: f32 = 10.0 }
tag Hero;

fsm Guard for entity query(p: &Pos, sh: ?&Shield) {
    @default Calm,
    Alert,
    transition Calm -> Alert when |(fsm_pos, fsm_sh)| fsm_pos.x > 0.0 do |(do_pos, _)| {
        let _y = do_pos.y;
    };
}

sys step {
    let Some((ent, hp)) = single(e: Entity, p: &Pos).with<Hero>() else {
        return;
    };
    let _ = (ent, hp.x);

    query(p: &Pos, sh: ?&Shield).for_each(|(my_pos, my_sh)| {
        let _x = my_pos.x;
        if my_sh.is_some() {
            let _h = my_sh.hp;
        }
    });
}

schedule Update { Guard, step }
"#;

    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_iter2.kratu".into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m2_iter2.kratu"));

    let doc = lsp.docs.get("file:///m2_iter2.kratu").unwrap();

    // 1. Hovering renamed destructured `my_pos` & `my_sh` inside `|(my_pos, my_sh)|`
    let mp_byte = src.find("my_pos.x").unwrap();
    let mp_tok = hover_token(src, mp_byte).unwrap();
    let mp_md = crate::hover_md(lsp.active_schema(), doc, &mp_tok, mp_byte).unwrap();
    assert!(mp_md.contains("Pos"), "expected Pos hover, got:\n{mp_md}");

    let ms_byte = src.find("my_sh.hp").unwrap();
    let ms_tok = hover_token(src, ms_byte).unwrap();
    let ms_md = crate::hover_md(lsp.active_schema(), doc, &ms_tok, ms_byte).unwrap();
    assert!(
        ms_md.contains("Shield"),
        "expected Shield hover, got:\n{ms_md}"
    );

    // 2. Hovering `hp` and `ent` from `let Some((ent, hp)) = single(e: Entity, p: &Pos)...`
    let hp_byte = src.find("hp.x").unwrap();
    let hp_tok = hover_token(src, hp_byte).unwrap();
    let hp_md = crate::hover_md(lsp.active_schema(), doc, &hp_tok, hp_byte).unwrap();
    assert!(
        hp_md.contains("Pos"),
        "expected Pos hover for `hp`, got:\n{hp_md}"
    );

    let ent_byte = src.find("(ent, hp.x)").unwrap() + 1;
    let ent_tok = hover_token(src, ent_byte).unwrap();
    let ent_md = crate::hover_md(lsp.active_schema(), doc, &ent_tok, ent_byte).unwrap();
    assert!(
        ent_md.contains("Entity"),
        "expected Entity hover for `ent`, got:\n{ent_md}"
    );

    // 3. Hovering `fsm_pos` and `do_pos` inside `fsm Guard` (`enclosing_callable` includes `fsm`)
    let fp_byte = src.find("fsm_pos.x").unwrap();
    let fp_tok = hover_token(src, fp_byte).unwrap();
    let fp_md = crate::hover_md(lsp.active_schema(), doc, &fp_tok, fp_byte).unwrap();
    assert!(
        fp_md.contains("Pos"),
        "expected Pos hover for `fsm_pos`, got:\n{fp_md}"
    );

    let dp_byte = src.find("do_pos.y").unwrap();
    let dp_tok = hover_token(src, dp_byte).unwrap();
    let dp_md = crate::hover_md(lsp.active_schema(), doc, &dp_tok, dp_byte).unwrap();
    assert!(
        dp_md.contains("Pos"),
        "expected Pos hover for `do_pos`, got:\n{dp_md}"
    );

    // 4. Dot-completion after `my_pos.` suggests `Pos` fields (`x`, `y`), NOT cursor terms
    let edited = src.replace("let _x = my_pos.x;", "let _x = my_pos.");
    lsp.upsert("file:///m2_iter2.kratu".into(), edited.clone());
    let doc_c = lsp.docs.get("file:///m2_iter2.kratu").unwrap();
    let complete_pos = edited.find("let _x = my_pos.").unwrap() + "let _x = my_pos.".len();
    let items = lsp.complete(doc_c, complete_pos).unwrap();
    assert!(
        items.iter().any(|i| i["label"] == "x") && items.iter().any(|i| i["label"] == "y"),
        "expected Pos field completions for `my_pos.`, got: {items:#?}"
    );
    assert!(
        !items.iter().any(|i| i["label"] == "sh"),
        "must not leak query term names on renamed destructured binding `my_pos.`, got: {items:#?}"
    );

    // 5. Dot-completion inside `fsm Guard` after `fsm_pos.` suggests `Pos` fields
    let edited_fsm = src.replace("fsm_pos.x > 0.0", "fsm_pos.");
    lsp.upsert("file:///m2_iter2.kratu".into(), edited_fsm.clone());
    let doc_f = lsp.docs.get("file:///m2_iter2.kratu").unwrap();
    let fsm_pos = edited_fsm.find("fsm_pos.").unwrap() + "fsm_pos.".len();
    let fsm_items = lsp.complete(doc_f, fsm_pos).unwrap();
    assert!(
        fsm_items.iter().any(|i| i["label"] == "x") && fsm_items.iter().any(|i| i["label"] == "y"),
        "expected Pos field completions for `fsm_pos.`, got: {fsm_items:#?}"
    );
}

#[test]
fn m2_iter3_lsp_dot_hover_not_hijacked_and_mid_edit_user_field_fallback() {
    // 1. Hovering `x` in `my_pos.x` when another query term is named `x` must resolve `Pos.x`, NOT `Other`
    let src = r#"
module m2::iter3_lsp;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Other { z: f32 = 1.0 }

sys step {
    query(p: &Pos, x: &Other).for_each(|(my_pos, my_other)| {
        let _v = my_pos.x + my_other.z;
    });
    query(p: &Pos, x: &Other).for_each(|c| {
        let _ox = c.x.z;
        let _px = c.p.x;
    });
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_iter3_hover.kratu".into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    let doc = lsp.docs.get("file:///m2_iter3_hover.kratu").unwrap();

    let my_pos_x = src.find("my_pos.x").unwrap() + "my_pos.".len();
    let my_pos_tok = hover_token(src, my_pos_x).unwrap();
    let my_pos_md = crate::hover_md(lsp.active_schema(), doc, &my_pos_tok, my_pos_x).unwrap();
    assert!(
        my_pos_md.contains("Pos.x: f32") && !my_pos_md.contains("Other"),
        "expected `Pos.x` hover without `Other` hijack, got:\n{my_pos_md}"
    );

    let cx_pos = src.find("c.x.z").unwrap() + "c.".len();
    let cx_tok = hover_token(src, cx_pos).unwrap();
    let cx_md = crate::hover_md(lsp.active_schema(), doc, &cx_tok, cx_pos).unwrap();
    assert!(
        cx_md.contains("c.x: Read Other"),
        "expected `c.x: Read Other` hover on cursor term, got:\n{cx_md}"
    );

    let cpx_pos = src.find("c.p.x").unwrap() + "c.p.".len();
    let cpx_tok = hover_token(src, cpx_pos).unwrap();
    let cpx_md = crate::hover_md(lsp.active_schema(), doc, &cpx_tok, cpx_pos).unwrap();
    assert!(
        cpx_md.contains("Pos.x: f32") && !cpx_md.contains("Other"),
        "expected `Pos.x` hover for `c.p.x`, got:\n{cpx_md}"
    );

    // 2. Newly opened incomplete buffer (doc.mir == None): `my_pos.` suggests Pos fields (`x`, `y`), NOT `with<T>()`
    let broken_destructured = r#"
module m2::iter3_incomplete_destr;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Shield { hp: f32 = 10.0 }

sys step {
    query(p: &Pos, sh: ?&Shield).for_each(|(my_pos, my_sh)| {
        my_pos."#;
    let mut lsp2 = crate::LspState::new();
    let _ = lsp2.upsert(
        "file:///m2_iter3_broken1.kratu".into(),
        broken_destructured.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter3_broken1.kratu"));
    let doc_b1 = lsp2.docs.get("file:///m2_iter3_broken1.kratu").unwrap();
    let items_b1 = lsp2.complete(doc_b1, broken_destructured.len()).unwrap();
    assert!(
        items_b1.iter().any(|i| i["label"] == "x") && items_b1.iter().any(|i| i["label"] == "y"),
        "expected Pos fields for mid-edit `my_pos.` when mir is None, got: {items_b1:#?}"
    );
    assert!(
        !items_b1.iter().any(|i| i["label"] == "with<T>()"),
        "must not fall back to fluent query methods on `my_pos.`, got: {items_b1:#?}"
    );

    // 3. Newly opened incomplete buffer (doc.mir == None): `let Some((ent, hp)) = single(...)` -> `hp.` suggests `x`, `y`
    let broken_single = r#"
module m2::iter3_incomplete_single;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
tag Hero;

sys step {
    let Some((ent, hp)) = single(e: Entity, p: &Pos).with<Hero>() else {
        return;
    };
    hp."#;
    let _ = lsp2.upsert(
        "file:///m2_iter3_broken2.kratu".into(),
        broken_single.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter3_broken2.kratu"));
    let doc_b2 = lsp2.docs.get("file:///m2_iter3_broken2.kratu").unwrap();
    let items_b2 = lsp2.complete(doc_b2, broken_single.len()).unwrap();
    assert!(
        items_b2.iter().any(|i| i["label"] == "x") && items_b2.iter().any(|i| i["label"] == "y"),
        "expected Pos fields for mid-edit `hp.` when mir is None, got: {items_b2:#?}"
    );
    assert!(
        !items_b2.iter().any(|i| i["label"] == "with<T>()"),
        "must not fall back to fluent query methods on `hp.`, got: {items_b2:#?}"
    );

    // 4. Hovering `my_pos.x` in a broken buffer (doc.mir == None) still resolves `Pos.x`
    let broken_hover = r#"
module m2::iter3_broken_hover;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Other { z: f32 = 1.0 }

sys step {
    query(p: &Pos, x: &Other).for_each(|(my_pos, my_other)| {
        let _ = my_pos.x"#;
    let _ = lsp2.upsert(
        "file:///m2_iter3_broken3.kratu".into(),
        broken_hover.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter3_broken3.kratu"));
    let doc_b3 = lsp2.docs.get("file:///m2_iter3_broken3.kratu").unwrap();
    let bh_byte = broken_hover.find("my_pos.x").unwrap() + "my_pos.".len();
    let bh_tok = hover_token(broken_hover, bh_byte).unwrap();
    let bh_md = crate::hover_md(lsp2.active_schema(), doc_b3, &bh_tok, bh_byte).unwrap();
    assert!(
        bh_md.contains("Pos.x: f32") && !bh_md.contains("Other"),
        "expected `Pos.x` hover in broken buffer, got:\n{bh_md}"
    );
}

#[test]
fn m2_iter4_lsp_chained_cursor_query_term_not_shadowed_by_res_or_local() {
    // 1. Valid MIR (`mir=true`): `p: &OtherRes` resource param + `query(p: &Pos).for_each(|c| { let _ = c.p.x; })`
    let src = r#"
module m2::iter4_lsp;
use kalpa::prelude;

struct Sub { sub_a: f32 = 1.0 }
resource MyRes { sub: Sub = Sub {} }
resource OtherRes { z: f32 = 1.0 }
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component OtherComp { z: f32 = 1.0 }

sys step(p: &OtherRes, res: &MyRes) {
    let _ = p.z;
    let _ = res.sub.sub_a;
    query(p: &Pos, sub: &OtherComp).for_each(|c| {
        let _ = c.p.x;
        let _ = res.sub.sub_a;
    });
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_iter4_valid.kratu".into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m2_iter4_valid.kratu"));
    let doc = lsp.docs.get("file:///m2_iter4_valid.kratu").unwrap();

    // Hover `x` in `c.p.x` -> `Pos.x: f32`, NOT `OtherRes`
    let cpx_x = src.find("c.p.x").unwrap() + "c.p.".len();
    let cpx_tok = hover_token(src, cpx_x).unwrap();
    let cpx_md = crate::hover_md(lsp.active_schema(), doc, &cpx_tok, cpx_x).unwrap();
    assert!(
        cpx_md.contains("Pos.x: f32") && !cpx_md.contains("Other"),
        "expected `Pos.x: f32` for `c.p.x` even with `p: &OtherRes`, got:\n{cpx_md}"
    );

    // Hover `z` in `p.z` -> `OtherRes.z: f32` (non-chained resource param still works)
    let pz_z = src.find("p.z").unwrap() + "p.".len();
    let pz_tok = hover_token(src, pz_z).unwrap();
    let pz_md = crate::hover_md(lsp.active_schema(), doc, &pz_tok, pz_z).unwrap();
    assert!(
        pz_md.contains("OtherRes.z: f32"),
        "expected `OtherRes.z: f32` for `p.z`, got:\n{pz_md}"
    );

    // Nested struct chain `res.sub.sub_a` inside query with `sub: &OtherComp` still resolves `Sub.sub_a`
    let res_sub_a = src.rfind("res.sub.sub_a").unwrap() + "res.sub.".len();
    let res_tok = hover_token(src, res_sub_a).unwrap();
    let res_md = crate::hover_md(lsp.active_schema(), doc, &res_tok, res_sub_a).unwrap();
    assert!(
        res_md.contains("Sub.sub_a: f32") && !res_md.contains("Other"),
        "expected `Sub.sub_a: f32` for `res.sub.sub_a`, got:\n{res_md}"
    );

    // Completion on `c.p.` with valid MIR (simulating didChange on open doc) -> `["x", "y"]`, NOT `["z"]`
    let comp_valid = src.replace("let _ = c.p.x;", "let _ = c.p.");
    lsp.upsert("file:///m2_iter4_valid.kratu".into(), comp_valid.clone());
    assert!(lsp.has_valid_mir("file:///m2_iter4_valid.kratu"));
    let doc_cv = lsp.docs.get("file:///m2_iter4_valid.kratu").unwrap();
    let pos_cv = comp_valid.find("let _ = c.p.").unwrap() + "let _ = c.p.".len();
    let items_cv = lsp.complete(doc_cv, pos_cv).unwrap();
    assert!(
        items_cv.iter().any(|i| i["label"] == "x") && items_cv.iter().any(|i| i["label"] == "y"),
        "expected Pos fields for `c.p.` with MIR, got: {items_cv:#?}"
    );
    assert!(
        !items_cv.iter().any(|i| i["label"] == "z"),
        "must not return OtherRes.z for `c.p.` when `p: &OtherRes` is in scope, got: {items_cv:#?}"
    );

    // Completion on `res.sub.` inside query with `sub: &OtherComp` -> `["sub_a"]`, NOT `["z"]`
    let comp_res = src.replacen("let _ = res.sub.sub_a;", "let _ = res.sub.", 2);
    lsp.upsert("file:///m2_iter4_valid.kratu".into(), comp_res.clone());
    assert!(lsp.has_valid_mir("file:///m2_iter4_valid.kratu"));
    let doc_cr = lsp.docs.get("file:///m2_iter4_valid.kratu").unwrap();
    let pos_cr = comp_res.rfind("let _ = res.sub.").unwrap() + "let _ = res.sub.".len();
    let items_cr = lsp.complete(doc_cr, pos_cr).unwrap();
    assert!(
        items_cr.iter().any(|i| i["label"] == "sub_a")
            && !items_cr.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `res.sub.` without `sub: &OtherComp` hijack, got: {items_cr:#?}"
    );

    // 2. Newly opened incomplete buffer (`doc.mir == None`): `p: &OtherRes` shadowing `c.p.`
    let broken_res_shadow = r#"
module m2::iter4_broken_res;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
resource OtherRes { z: f32 = 1.0 }

sys step(p: &OtherRes) {
    let _ = p.z;
    query(p: &Pos).for_each(|c| {
        let _ = c.p."#;
    let mut lsp2 = crate::LspState::new();
    let _ = lsp2.upsert(
        "file:///m2_iter4_broken_res.kratu".into(),
        broken_res_shadow.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter4_broken_res.kratu"));
    let doc_br = lsp2.docs.get("file:///m2_iter4_broken_res.kratu").unwrap();
    let items_br = lsp2.complete(doc_br, broken_res_shadow.len()).unwrap();
    assert!(
        items_br.iter().any(|i| i["label"] == "x") && items_br.iter().any(|i| i["label"] == "y"),
        "expected Pos fields for `c.p.` in broken buffer with `p: &OtherRes`, got: {items_br:#?}"
    );
    assert!(
        !items_br.iter().any(|i| i["label"] == "z"),
        "must not return OtherRes.z for `c.p.` in broken buffer, got: {items_br:#?}"
    );

    // 3. Newly opened incomplete buffer (`doc.mir == None`): `let p = Other { ... };` local shadowing `c.p.`
    let broken_local_shadow = r#"
module m2::iter4_broken_local;
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
struct Other { z: f32 = 1.0 }

sys step {
    let p = Other { z: 1.0 };
    let _ = p.z;
    query(p: &Pos).for_each(|c| {
        let _ = c.p."#;
    let _ = lsp2.upsert(
        "file:///m2_iter4_broken_local.kratu".into(),
        broken_local_shadow.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter4_broken_local.kratu"));
    let doc_bl = lsp2
        .docs
        .get("file:///m2_iter4_broken_local.kratu")
        .unwrap();
    let items_bl = lsp2.complete(doc_bl, broken_local_shadow.len()).unwrap();
    assert!(
        items_bl.iter().any(|i| i["label"] == "x") && items_bl.iter().any(|i| i["label"] == "y"),
        "expected Pos fields for `c.p.` in broken buffer with `let p = Other`, got: {items_bl:#?}"
    );
    assert!(
        !items_bl.iter().any(|i| i["label"] == "z"),
        "must not return Other.z for `c.p.` with `let p = Other`, got: {items_bl:#?}"
    );
}

#[test]
fn m2_iter5_lsp_multihop_cursor_chain_and_inner_let_shadowing_res_param() {
    // 1. 3-level cursor chain `c.p.sub.` / `c.p.sub.sub_a` with unrelated query term `sub: &Other`
    let src_chain = r#"
module m2::iter5_chain;
use kalpa::prelude;

struct Sub { sub_a: f32 = 1.0 }
struct Mid { b: Sub = Sub {} }
resource DeepRes { a: Mid = Mid {} }
component Outer { sub: Sub = Sub {} }
component Other { z: f32 = 1.0, sub_a: i32 = 2 }

sys step(res: &DeepRes) {
    query(p: &Outer, sub: &Other, b: &Other).for_each(|c| {
        let _ = c.p.sub.sub_a;
        let _ = res.a.b.sub_a;
    });
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_iter5_chain.kratu".into(), src_chain.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m2_iter5_chain.kratu"));
    let doc = lsp.docs.get("file:///m2_iter5_chain.kratu").unwrap();

    let h_cpx = src_chain.find("c.p.sub.sub_a").unwrap() + "c.p.sub.".len();
    let tok_cpx = hover_token(src_chain, h_cpx).unwrap();
    let md_cpx = crate::hover_md(lsp.active_schema(), doc, &tok_cpx, h_cpx).unwrap();
    assert!(
        md_cpx.contains("Sub.sub_a: f32") && !md_cpx.contains("Other"),
        "expected `Sub.sub_a: f32` for `c.p.sub.sub_a` (mir=true), got:\n{md_cpx}"
    );

    let h_res = src_chain.find("res.a.b.sub_a").unwrap() + "res.a.b.".len();
    let tok_res = hover_token(src_chain, h_res).unwrap();
    let md_res = crate::hover_md(lsp.active_schema(), doc, &tok_res, h_res).unwrap();
    assert!(
        md_res.contains("Sub.sub_a: f32") && !md_res.contains("Other"),
        "expected `Sub.sub_a: f32` for `res.a.b.sub_a` (mir=true), got:\n{md_res}"
    );

    // Completion on `c.p.sub.` with mir=true
    let comp_src = src_chain.replace("let _ = c.p.sub.sub_a;", "let _ = c.p.sub.");
    lsp.upsert("file:///m2_iter5_chain.kratu".into(), comp_src.clone());
    assert!(lsp.has_valid_mir("file:///m2_iter5_chain.kratu"));
    let doc_c = lsp.docs.get("file:///m2_iter5_chain.kratu").unwrap();
    let pos_c = comp_src.find("let _ = c.p.sub.").unwrap() + "let _ = c.p.sub.".len();
    let items_c = lsp.complete(doc_c, pos_c).unwrap();
    assert!(
        items_c.iter().any(|i| i["label"] == "sub_a") && !items_c.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `c.p.sub.` (mir=true), got: {items_c:#?}"
    );

    // Newly opened incomplete buffer (`doc.mir == None`): `c.p.sub.` and `c.p.sub.sub_a`
    let broken_chain = r#"
module m2::iter5_broken_chain;
struct Sub { sub_a: f32 = 1.0 }
component Outer { sub: Sub = Sub {} }
component Other { z: f32 = 1.0, sub_a: i32 = 2 }

sys step {
    query(p: &Outer, sub: &Other).for_each(|c| {
        let _ = c.p.sub.sub_a;
        let _ = c.p.sub."#;
    let mut lsp2 = crate::LspState::new();
    let _ = lsp2.upsert(
        "file:///m2_iter5_broken_chain.kratu".into(),
        broken_chain.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter5_broken_chain.kratu"));
    let doc_bc = lsp2
        .docs
        .get("file:///m2_iter5_broken_chain.kratu")
        .unwrap();
    let bh_pos = broken_chain.find("c.p.sub.sub_a").unwrap() + "c.p.sub.".len();
    let bh_tok = hover_token(broken_chain, bh_pos).unwrap();
    let bh_md = crate::hover_md(lsp2.active_schema(), doc_bc, &bh_tok, bh_pos).unwrap();
    assert!(
        bh_md.contains("Sub.sub_a: f32") && !bh_md.contains("Other"),
        "expected `Sub.sub_a: f32` for `c.p.sub.sub_a` (doc.mir == None), got:\n{bh_md}"
    );
    let items_bc = lsp2.complete(doc_bc, broken_chain.len()).unwrap();
    assert!(
        items_bc.iter().any(|i| i["label"] == "sub_a")
            && !items_bc.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `c.p.sub.` (doc.mir == None), got: {items_bc:#?}"
    );

    // 2. Inner `let` shadowing `sys` resource param `c: &Other` (both `mir=true` and `doc.mir == None`)
    let src_shadow = r#"
module m2::iter5_res_shadow;
struct Pos { x: f32 = 0.0, y: f32 = 0.0 }
resource Other { z: f32 = 1.0 }

sys step(c: &Other) {
    let _z = c.z;
    if true {
        let c = Pos { x: 1.0, y: 2.0 };
        let _x = c.x;
    }
}

schedule Update { step }
"#;
    let diags_s = lsp.upsert(
        "file:///m2_iter5_shadow.kratu".into(),
        src_shadow.to_owned(),
    );
    assert!(
        diags_s.is_empty(),
        "expected 0 diagnostics, got: {diags_s:#?}"
    );
    assert!(lsp.has_valid_mir("file:///m2_iter5_shadow.kratu"));
    let doc_s = lsp.docs.get("file:///m2_iter5_shadow.kratu").unwrap();

    // Outside `if`: `c.z` -> `Other.z: f32`
    let cz_pos = src_shadow.find("c.z").unwrap() + "c.".len();
    let cz_tok = hover_token(src_shadow, cz_pos).unwrap();
    let cz_md = crate::hover_md(lsp.active_schema(), doc_s, &cz_tok, cz_pos).unwrap();
    assert!(
        cz_md.contains("Other.z: f32"),
        "expected `Other.z: f32` outside inner block, got:\n{cz_md}"
    );

    // Inside `if`: `c.x` -> `Pos.x: f32`, hover `c` -> `c: Pos`
    let cx_pos = src_shadow.find("c.x").unwrap() + "c.".len();
    let cx_tok = hover_token(src_shadow, cx_pos).unwrap();
    let cx_md = crate::hover_md(lsp.active_schema(), doc_s, &cx_tok, cx_pos).unwrap();
    assert!(
        cx_md.contains("Pos.x: f32") && !cx_md.contains("Other"),
        "expected `Pos.x: f32` for shadowed `c.x` (mir=true), got:\n{cx_md}"
    );
    let c_var_pos = src_shadow.find("c.x").unwrap();
    let c_var_tok = hover_token(src_shadow, c_var_pos).unwrap();
    let c_var_md = crate::hover_md(lsp.active_schema(), doc_s, &c_var_tok, c_var_pos).unwrap();
    assert!(
        c_var_md.contains("c: Pos") && !c_var_md.contains("Other"),
        "expected `c: Pos` for shadowed `c` hover, got:\n{c_var_md}"
    );

    // Completion inside `if` (`mir=true` and `doc.mir == None`): `["x", "y"]`, NOT `["z"]`
    let comp_shadow = src_shadow.replace("let _x = c.x;", "let _x = c.");
    lsp.upsert("file:///m2_iter5_shadow.kratu".into(), comp_shadow.clone());
    assert!(lsp.has_valid_mir("file:///m2_iter5_shadow.kratu"));
    let doc_cs = lsp.docs.get("file:///m2_iter5_shadow.kratu").unwrap();
    let pos_cs = comp_shadow.find("let _x = c.").unwrap() + "let _x = c.".len();
    let items_cs = lsp.complete(doc_cs, pos_cs).unwrap();
    assert!(
        items_cs.iter().any(|i| i["label"] == "x")
            && items_cs.iter().any(|i| i["label"] == "y")
            && !items_cs.iter().any(|i| i["label"] == "z"),
        "expected Pos fields for shadowed `c.` (mir=true), got: {items_cs:#?}"
    );

    let broken_shadow = r#"
module m2::iter5_broken_shadow;
struct Pos { x: f32 = 0.0, y: f32 = 0.0 }
resource Other { z: f32 = 1.0 }

sys step(c: &Other) {
    let _z = c.z;
    if true {
        let c = Pos { x: 1.0, y: 2.0 };
        let _x = c."#;
    let _ = lsp2.upsert(
        "file:///m2_iter5_broken_shadow.kratu".into(),
        broken_shadow.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter5_broken_shadow.kratu"));
    let doc_bs = lsp2
        .docs
        .get("file:///m2_iter5_broken_shadow.kratu")
        .unwrap();
    let items_bs = lsp2.complete(doc_bs, broken_shadow.len()).unwrap();
    assert!(
        items_bs.iter().any(|i| i["label"] == "x")
            && items_bs.iter().any(|i| i["label"] == "y")
            && !items_bs.iter().any(|i| i["label"] == "z"),
        "expected Pos fields for shadowed `c.` (doc.mir == None), got: {items_bs:#?}"
    );
}

#[test]
fn m2_iter6_lsp_indexed_chains_destructured_and_same_block_shadowing() {
    // 1. Indexed dotted chains: `arr[0].sub.`, `arr[0].`, `q.ac.arr[0].sub.` (both mir=true and doc.mir == None)
    let src_arr = r#"
module m2::iter6_arr;
use kalpa::prelude;

struct Sub { sub_a: f32 = 1.0 }
struct OuterVal { sub: Sub = Sub {} }
component ArrComp { arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}] }
component OtherComp { z: f32 = 1.0, sub_a: i32 = 2 }

sys step {
    let arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}];
    let _a = arr[0].sub.sub_a;
    query(sub: &OtherComp, ac: &ArrComp).for_each(|q| {
        let _b = q.ac.arr[0].sub.sub_a;
    });
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_iter6_arr.kratu".into(), src_arr.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m2_iter6_arr.kratu"));
    let doc = lsp.docs.get("file:///m2_iter6_arr.kratu").unwrap();

    // Hover `arr[0].sub.sub_a` & `q.ac.arr[0].sub.sub_a` (mir=true)
    for needle in ["arr[0].sub.sub_a", "q.ac.arr[0].sub.sub_a"] {
        let prefix = needle.strip_suffix("sub_a").unwrap();
        let pos = src_arr.find(needle).unwrap() + prefix.len();
        let tok = hover_token(src_arr, pos).unwrap();
        let md = crate::hover_md(lsp.active_schema(), doc, &tok, pos).unwrap();
        assert!(
            md.contains("Sub.sub_a: f32") && !md.contains("OtherComp"),
            "expected `Sub.sub_a: f32` for `{needle}` (mir=true), got:\n{md}"
        );
    }

    // Completion `arr[0].sub.`, `arr[0].`, `q.ac.arr[0].sub.` (mir=true)
    let comp1 = src_arr.replace("let _a = arr[0].sub.sub_a;", "let _a = arr[0].sub.");
    lsp.upsert("file:///m2_iter6_arr.kratu".into(), comp1.clone());
    assert!(lsp.has_valid_mir("file:///m2_iter6_arr.kratu"));
    let doc1 = lsp.docs.get("file:///m2_iter6_arr.kratu").unwrap();
    let p1 = comp1.find("arr[0].sub.").unwrap() + "arr[0].sub.".len();
    let items1 = lsp.complete(doc1, p1).unwrap();
    assert!(
        items1.iter().any(|i| i["label"] == "sub_a") && !items1.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `arr[0].sub.` (mir=true), got: {items1:#?}"
    );

    let comp2 = src_arr.replace(
        "let _b = q.ac.arr[0].sub.sub_a;",
        "let _b = q.ac.arr[0].sub.",
    );
    lsp.upsert("file:///m2_iter6_arr.kratu".into(), comp2.clone());
    let doc2 = lsp.docs.get("file:///m2_iter6_arr.kratu").unwrap();
    let p2 = comp2.find("q.ac.arr[0].sub.").unwrap() + "q.ac.arr[0].sub.".len();
    let items2 = lsp.complete(doc2, p2).unwrap();
    assert!(
        items2.iter().any(|i| i["label"] == "sub_a") && !items2.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `q.ac.arr[0].sub.` (mir=true), got: {items2:#?}"
    );

    // Broken buffer (`doc.mir == None`): `arr[0].sub.`, `arr[0].`, `q.ac.arr[0].sub.`
    let broken_arr = r#"
module m2::iter6_broken_arr;
struct Sub { sub_a: f32 = 1.0 }
struct OuterVal { sub: Sub = Sub {} }
component ArrComp { arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}] }
component OtherComp { z: f32 = 1.0, sub_a: i32 = 2 }

sys step {
    let arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}];
    let _a = arr[0].sub.sub_a;
    let _a0 = arr[0]."#;
    let mut lsp2 = crate::LspState::new();
    let _ = lsp2.upsert(
        "file:///m2_iter6_broken_arr1.kratu".into(),
        broken_arr.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter6_broken_arr1.kratu"));
    let doc_ba1 = lsp2.docs.get("file:///m2_iter6_broken_arr1.kratu").unwrap();
    let h_ba1 = broken_arr.find("arr[0].sub.sub_a").unwrap() + "arr[0].sub.".len();
    let tok_ba1 = hover_token(broken_arr, h_ba1).unwrap();
    let md_ba1 = crate::hover_md(lsp2.active_schema(), doc_ba1, &tok_ba1, h_ba1).unwrap();
    assert!(
        md_ba1.contains("Sub.sub_a: f32") && !md_ba1.contains("OtherComp"),
        "expected `Sub.sub_a: f32` for `arr[0].sub.sub_a` (doc.mir == None), got:\n{md_ba1}"
    );
    let items_ba1 = lsp2.complete(doc_ba1, broken_arr.len()).unwrap();
    assert!(
        items_ba1.iter().any(|i| i["label"] == "sub")
            && !items_ba1.iter().any(|i| i["label"] == "with<T>()"),
        "expected OuterVal fields for `arr[0].` (doc.mir == None), got: {items_ba1:#?}"
    );

    let broken_q_arr = r#"
module m2::iter6_broken_q_arr;
struct Sub { sub_a: f32 = 1.0 }
struct OuterVal { sub: Sub = Sub {} }
component ArrComp { arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}] }
component OtherComp { z: f32 = 1.0, sub_a: i32 = 2 }

sys step {
    let arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}];
    let _a = arr[0].sub.;
    query(sub: &OtherComp, ac: &ArrComp).for_each(|q| {
        let _b = q.ac.arr[0].sub.sub_a;
        let _c = q.ac.arr[0].sub."#;
    let _ = lsp2.upsert(
        "file:///m2_iter6_broken_arr2.kratu".into(),
        broken_q_arr.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter6_broken_arr2.kratu"));
    let doc_ba2 = lsp2.docs.get("file:///m2_iter6_broken_arr2.kratu").unwrap();
    let p_a_sub = broken_q_arr.find("arr[0].sub.").unwrap() + "arr[0].sub.".len();
    let items_a_sub = lsp2.complete(doc_ba2, p_a_sub).unwrap();
    assert!(
        items_a_sub.iter().any(|i| i["label"] == "sub_a")
            && !items_a_sub.iter().any(|i| i["label"] == "with<T>()")
            && !items_a_sub.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `arr[0].sub.` (doc.mir == None), got: {items_a_sub:#?}"
    );
    let h_q = broken_q_arr.find("q.ac.arr[0].sub.sub_a").unwrap() + "q.ac.arr[0].sub.".len();
    let tok_q = hover_token(broken_q_arr, h_q).unwrap();
    let md_q = crate::hover_md(lsp2.active_schema(), doc_ba2, &tok_q, h_q).unwrap();
    assert!(
        md_q.contains("Sub.sub_a: f32") && !md_q.contains("OtherComp"),
        "expected `Sub.sub_a: f32` for `q.ac.arr[0].sub.sub_a` (doc.mir == None), got:\n{md_q}"
    );
    let items_q = lsp2.complete(doc_ba2, broken_q_arr.len()).unwrap();
    assert!(
        items_q.iter().any(|i| i["label"] == "sub_a") && !items_q.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for `q.ac.arr[0].sub.` (doc.mir == None), got: {items_q:#?}"
    );

    let broken_arr_eof = r#"
module m2::iter6_broken_arr_eof;
struct Sub { sub_a: f32 = 1.0 }
struct OuterVal { sub: Sub = Sub {} }
component OtherComp { z: f32 = 1.0, sub_a: i32 = 2 }

sys step {
    query(sub: &OtherComp).for_each(|_| {
        let arr: [OuterVal; 2] = [OuterVal {}, OuterVal {}];
        let _a = arr[0].sub."#;
    let _ = lsp2.upsert(
        "file:///m2_iter6_broken_arr_eof.kratu".into(),
        broken_arr_eof.to_owned(),
    );
    assert!(!lsp2.has_valid_mir("file:///m2_iter6_broken_arr_eof.kratu"));
    let doc_eof = lsp2
        .docs
        .get("file:///m2_iter6_broken_arr_eof.kratu")
        .unwrap();
    let items_eof = lsp2.complete(doc_eof, broken_arr_eof.len()).unwrap();
    assert!(
        items_eof.iter().any(|i| i["label"] == "sub_a")
            && !items_eof.iter().any(|i| i["label"] == "with<T>()")
            && !items_eof.iter().any(|i| i["label"] == "z"),
        "expected Sub fields for trailing `arr[0].sub.` (doc.mir == None), got: {items_eof:#?}"
    );

    // 2. Destructured `|(c,)|`, cursor `|c|`, and same-block `let c` shadowing
    let src_sh = r#"
module m2::iter6_shadow;
use kalpa::prelude;

struct PosVal { x: f32 = 0.0, y: f32 = 0.0 }
component OuterComp { z: f32 = 1.0 }
resource OtherRes { z: f32 = 1.0 }

sys same_block_shadow(c: &OtherRes) {
    let _sb_z = c.z;
    let c: PosVal = PosVal { x: 1.0, y: 2.0 };
    let _sb_x = c.x;
}

sys destr_and_cursor_shadow {
    query(p: &OuterComp).for_each(|(c,)| {
        let _oz = c.z;
        if true {
            let c: PosVal = PosVal { x: 1.0, y: 2.0 };
            let _dx = c.x;
        }
    });
    query(p: &OuterComp).for_each(|c| {
        let _qz = c.p.z;
        if true {
            let c: PosVal = PosVal { x: 1.0, y: 2.0 };
            let _kx = c.x;
        }
    });
}

schedule Update { same_block_shadow, destr_and_cursor_shadow }
"#;
    let diags_sh = lsp.upsert("file:///m2_iter6_shadow.kratu".into(), src_sh.to_owned());
    assert!(
        diags_sh.is_empty(),
        "expected 0 diagnostics, got: {diags_sh:#?}"
    );
    assert!(lsp.has_valid_mir("file:///m2_iter6_shadow.kratu"));
    let doc_sh = lsp.docs.get("file:///m2_iter6_shadow.kratu").unwrap();

    // Same-block: `c.z` BEFORE `let c` -> OtherRes.z; `c.x` AFTER `let c` -> PosVal.x; `c` AFTER -> c: PosVal
    let sb_z = src_sh.find("c.z").unwrap() + "c.".len();
    let md_sb_z = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, sb_z).unwrap(),
        sb_z,
    )
    .unwrap();
    assert!(
        md_sb_z.contains("OtherRes.z: f32"),
        "expected `OtherRes.z: f32` before same-block `let c`, got:\n{md_sb_z}"
    );
    let sb_c_before = src_sh.find("c.z").unwrap();
    let md_sb_cb = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, sb_c_before).unwrap(),
        sb_c_before,
    )
    .unwrap();
    assert!(
        md_sb_cb.contains("c: &OtherRes"),
        "expected `c: &OtherRes` before same-block `let c`, got:\n{md_sb_cb}"
    );
    let sb_x = src_sh.find("c.x").unwrap() + "c.".len();
    let md_sb_x = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, sb_x).unwrap(),
        sb_x,
    )
    .unwrap();
    assert!(
        md_sb_x.contains("PosVal.x: f32"),
        "expected `PosVal.x: f32` after same-block `let c`, got:\n{md_sb_x}"
    );

    // Destructured `|(c,)|` shadowed by inner `let c`: hover `c` in `_dx = c.x` -> `c: PosVal`
    let dx_c = src_sh.find("_dx = c.x").unwrap() + "_dx = ".len();
    let md_dx_c = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, dx_c).unwrap(),
        dx_c,
    )
    .unwrap();
    assert!(
        md_dx_c.contains("c: PosVal") && !md_dx_c.contains("OuterComp"),
        "expected `c: PosVal` shadowing `|(c,)|`, got:\n{md_dx_c}"
    );
    let oz_c = src_sh.find("_oz = c.z").unwrap() + "_oz = ".len();
    let md_oz_c = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, oz_c).unwrap(),
        oz_c,
    )
    .unwrap();
    assert!(
        md_oz_c.contains("c: Read OuterComp"),
        "expected `c: Read OuterComp` before inner shadow, got:\n{md_oz_c}"
    );

    // Non-destructured `|c|` shadowed by inner `let c`: hover `c` in `_kx = c.x` -> `c: PosVal`, `_kx = c.x` -> `PosVal.x`
    let kx_c = src_sh.find("_kx = c.x").unwrap() + "_kx = ".len();
    let md_kx_c = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, kx_c).unwrap(),
        kx_c,
    )
    .unwrap();
    assert!(
        md_kx_c.contains("c: PosVal") && !md_kx_c.contains("OuterComp"),
        "expected `c: PosVal` shadowing `|c|`, got:\n{md_kx_c}"
    );
    let kx_x = src_sh.find("_kx = c.x").unwrap() + "_kx = c.".len();
    let md_kx_x = crate::hover_md(
        lsp.active_schema(),
        doc_sh,
        &hover_token(src_sh, kx_x).unwrap(),
        kx_x,
    )
    .unwrap();
    assert!(
        md_kx_x.contains("PosVal.x: f32"),
        "expected `PosVal.x: f32` shadowing `|c|`, got:\n{md_kx_x}"
    );
}

#[test]
fn m2_iter7_lsp_outer_let_c_does_not_leak_onto_query_cursor_hover() {
    let src = r#"
module m2::iter7_cursor_hover;
use kalpa::prelude;

struct PosVal { x: f32 = 0.0, y: f32 = 0.0 }
component OuterComp { p: f32 = 1.0 }

sys step {
    let c: PosVal = PosVal { x: 9.0, y: 8.0 };
    let _outer_x = c.x;

    query(p: &OuterComp).for_each(|c| {
        let _before_p = c.p;
        let c: PosVal = PosVal { x: 1.0, y: 2.0 };
        let _inner_x = c.x;
    });
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///m2_iter7_hover.kratu".into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///m2_iter7_hover.kratu"));
    let doc = lsp.docs.get("file:///m2_iter7_hover.kratu").unwrap();

    // Hovering `c` in `_outer_x = c.x` -> outer `c: PosVal`
    let outer_c = src.find("_outer_x = c.x").unwrap() + "_outer_x = ".len();
    let md_outer = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, outer_c).unwrap(),
        outer_c,
    )
    .unwrap();
    assert!(
        md_outer.contains("c: PosVal"),
        "expected outer `c: PosVal`, got:\n{md_outer}"
    );

    // Hovering `c` in `_before_p = c.p` (active `|c|` query cursor) must NOT leak outer `PosVal`
    let cursor_c = src.find("_before_p = c.p").unwrap() + "_before_p = ".len();
    let md_cursor = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, cursor_c).unwrap(),
        cursor_c,
    )
    .unwrap();
    assert!(
        !md_cursor.contains("PosVal") && md_cursor.contains("OuterComp"),
        "outer `let c: PosVal` leaked onto `|c|` query cursor hover:\n{md_cursor}"
    );

    // Hovering `c` in `_inner_x = c.x` (after inner `let c: PosVal`) -> inner `c: PosVal`
    let inner_c = src.find("_inner_x = c.x").unwrap() + "_inner_x = ".len();
    let md_inner = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, inner_c).unwrap(),
        inner_c,
    )
    .unwrap();
    assert!(
        md_inner.contains("c: PosVal") && !md_inner.contains("OuterComp"),
        "expected inner `c: PosVal`, got:\n{md_inner}"
    );
}

#[test]
fn m2_iter9_lsp_if_let_let_else_match_shadow_and_completions() {
    // Case 1 (`pat_lsp.kratu`): outer `let p: i32 = 10;` shadowed by `if let` & `let ... else` & `match`
    let pat_src = r#"
module m2::pat_lsp;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { vx: f32 = 0.0, vy: f32 = 0.0 }

sys step {
    let res = single(e: Entity, pos: &Pos, vel: &Vel);
    let mut p: i32 = 10;
    let _outer_p = p + 1;
    if let Some((e, p, v)) = res {
        let _iflet_read = p.x + v.vx;
        let _ = e;
    }
    match res {
        Some((_, p, _)) => {
            let _match_read = p.y;
        }
        None => {}
    }
    let _still_outer = p + 2;
    let Some((e2, p, v2)) = res else {
        p = 1;
        return;
    };
    let _letelse_read = p.x + v2.vx;
    let _ = e2;
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///pat_lsp.kratu".into(), pat_src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir("file:///pat_lsp.kratu"));
    let doc = lsp.docs.get("file:///pat_lsp.kratu").unwrap();

    // Hovering outer `p` before `if let` -> `p: i32`
    let outer_byte = pat_src.find("_outer_p = p").unwrap() + "_outer_p = ".len();
    let outer_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(pat_src, outer_byte).unwrap(),
        outer_byte,
    )
    .unwrap();
    assert!(
        outer_md.contains("p: i32") && !outer_md.contains("Pos"),
        "expected outer `p: i32`, got:\n{outer_md}"
    );

    // `h_iflet_shadow`: hovering `p` inside `if let Some((e, p, v)) = res` -> `p: Pos`
    let iflet_byte = pat_src.find("_iflet_read = p.x").unwrap() + "_iflet_read = ".len();
    let iflet_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(pat_src, iflet_byte).unwrap(),
        iflet_byte,
    )
    .unwrap();
    assert!(
        iflet_md.contains("p: Pos") && !iflet_md.contains("p: i32"),
        "h_iflet_shadow failed:\n{iflet_md}"
    );

    // Hovering `p` inside `match` arm -> `p: Pos`
    let match_byte = pat_src.find("_match_read = p.y").unwrap() + "_match_read = ".len();
    let match_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(pat_src, match_byte).unwrap(),
        match_byte,
    )
    .unwrap();
    assert!(
        match_md.contains("p: Pos") && !match_md.contains("p: i32"),
        "match arm shadow failed:\n{match_md}"
    );

    // Between `if let`/`match` and `let ... else`: still outer `p: i32`
    let still_outer_byte = pat_src.find("_still_outer = p").unwrap() + "_still_outer = ".len();
    let still_outer_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(pat_src, still_outer_byte).unwrap(),
        still_outer_byte,
    )
    .unwrap();
    assert!(
        still_outer_md.contains("p: i32") && !still_outer_md.contains("Pos"),
        "expected outer `p: i32` before `let ... else`, got:\n{still_outer_md}"
    );

    // Inside `let ... else { p = 1; return; }`: `p` is still outer `p: i32`
    let else_p_byte = pat_src.find("p = 1;").unwrap();
    let else_p_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(pat_src, else_p_byte).unwrap(),
        else_p_byte,
    )
    .unwrap();
    assert!(
        else_p_md.contains("p: i32") && !else_p_md.contains("Pos"),
        "expected outer `p: i32` inside `else` block, got:\n{else_p_md}"
    );

    // `h_letelse_shadow`: hovering `p` after `let Some((e2, p, v2)) = res else { ... };` -> `p: Pos`
    let letelse_byte = pat_src.find("_letelse_read = p.x").unwrap() + "_letelse_read = ".len();
    let letelse_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(pat_src, letelse_byte).unwrap(),
        letelse_byte,
    )
    .unwrap();
    assert!(
        letelse_md.contains("p: Pos") && !letelse_md.contains("p: i32"),
        "h_letelse_shadow failed:\n{letelse_md}"
    );

    // `c_iflet_shadow`: dot-completion on `p.` inside `if let` -> `Pos` fields (`x`, `y`), NOT FLUENT_METHODS
    let edited_iflet = pat_src.replace("let _iflet_read = p.x + v.vx;", "let _iflet_read = p.");
    lsp.upsert("file:///pat_lsp_c1.kratu".into(), edited_iflet.clone());
    let doc_c1 = lsp.docs.get("file:///pat_lsp_c1.kratu").unwrap();
    let c1_pos = edited_iflet.find("let _iflet_read = p.").unwrap() + "let _iflet_read = p.".len();
    let c1_items = lsp.complete(doc_c1, c1_pos).unwrap();
    assert!(
        c1_items.iter().any(|i| i["label"] == "x")
            && c1_items.iter().any(|i| i["label"] == "y")
            && !c1_items.iter().any(|i| i["label"] == "with"),
        "c_iflet_shadow failed, got: {c1_items:#?}"
    );

    // Dot-completion on `p.` after `let ... else` -> `Pos` fields (`x`, `y`)
    let edited_letelse =
        pat_src.replace("let _letelse_read = p.x + v2.vx;", "let _letelse_read = p.");
    lsp.upsert("file:///pat_lsp_c2.kratu".into(), edited_letelse.clone());
    let doc_c2 = lsp.docs.get("file:///pat_lsp_c2.kratu").unwrap();
    let c2_pos =
        edited_letelse.find("let _letelse_read = p.").unwrap() + "let _letelse_read = p.".len();
    let c2_items = lsp.complete(doc_c2, c2_pos).unwrap();
    assert!(
        c2_items.iter().any(|i| i["label"] == "x") && c2_items.iter().any(|i| i["label"] == "y"),
        "letelse completion failed, got: {c2_items:#?}"
    );

    // Case 2 (`pat_lsp2.kratu`): no outer `let p`, plus query in same `sys` and fn-return scrutinee
    let pat_src2 = r#"
module m2::pat_lsp2;
use kalpa::prelude;

struct PairVal { x: f32 = 0.0, y: f32 = 0.0 }
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
component Vel { vx: f32 = 0.0, vy: f32 = 0.0 }

fn mk_none() -> Option<(Entity, PairVal)> {
    None
}

sys step {
    let res = single(e: Entity, pos: &Pos, vel: &Vel);
    if let Some((e, p, v)) = res {
        let _lsp2 = p.x + v.vx;
        let _ = e;
    }
    if let Some((_, fp)) = mk_none() {
        let _fn_pat = fp.y;
    }
    query(e: Entity, pos: &Pos, vel: &Vel).for_each(|c| {
        let _ = (c.e, c.pos.x, c.vel.vx);
    });
}

schedule Update { step }
"#;
    let diags2 = lsp.upsert("file:///pat_lsp2.kratu".into(), pat_src2.to_owned());
    assert!(
        diags2.is_empty(),
        "expected 0 diagnostics for pat_lsp2, got: {diags2:#?}"
    );
    assert!(lsp.has_valid_mir("file:///pat_lsp2.kratu"));
    let doc2 = lsp.docs.get("file:///pat_lsp2.kratu").unwrap();

    // `LSP2_HOVER`: hovering `p` inside `if let Some((e, p, v)) = res` -> `p: Pos`
    let lsp2_h_byte = pat_src2.find("_lsp2 = p.x").unwrap() + "_lsp2 = ".len();
    let lsp2_h_md = crate::hover_md(
        lsp.active_schema(),
        doc2,
        &hover_token(pat_src2, lsp2_h_byte).unwrap(),
        lsp2_h_byte,
    )
    .unwrap();
    assert!(
        lsp2_h_md.contains("p: Pos"),
        "LSP2_HOVER failed:\n{lsp2_h_md}"
    );

    // Helper fn return scrutinee hover: `fp: PairVal`
    let fn_h_byte = pat_src2.find("_fn_pat = fp.y").unwrap() + "_fn_pat = ".len();
    let fn_h_md = crate::hover_md(
        lsp.active_schema(),
        doc2,
        &hover_token(pat_src2, fn_h_byte).unwrap(),
        fn_h_byte,
    )
    .unwrap();
    assert!(
        fn_h_md.contains("fp: PairVal"),
        "fn return pattern hover failed:\n{fn_h_md}"
    );

    // `LSP2_COMP`: dot-completion on `p.` -> `Pos` fields (`x: f32`), NOT query terms `[e, pos, vel]`
    let edited_lsp2 = pat_src2.replace("let _lsp2 = p.x + v.vx;", "let _lsp2 = p.");
    lsp.upsert("file:///pat_lsp2_c.kratu".into(), edited_lsp2.clone());
    let doc2_c = lsp.docs.get("file:///pat_lsp2_c.kratu").unwrap();
    let lsp2_c_pos = edited_lsp2.find("let _lsp2 = p.").unwrap() + "let _lsp2 = p.".len();
    let lsp2_c_items = lsp.complete(doc2_c, lsp2_c_pos).unwrap();
    assert!(
        lsp2_c_items
            .iter()
            .any(|i| i["label"] == "x" && i["detail"] == "f32")
            && !lsp2_c_items.iter().any(|i| i["label"] == "pos"),
        "LSP2_COMP failed, got: {lsp2_c_items:#?}"
    );
}

#[test]
fn m2_iter10_lsp_match_expr_arm_completion_and_if_match_scrutinee_shadowing() {
    // 1. `match_expr_arm`: single-expression match arm `Some(p) => p.` and `Some(p) =>p.`
    let match_arm_src = r#"
module m2::match_arm_lsp;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }

sys step {
    let res = single(pos: &Pos);
    let _v = match res {
        Some(p) => p.x,
        None => 0.0,
    };
}

schedule Update { step }
"#;
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert("file:///match_arm.kratu".into(), match_arm_src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    let doc_ma = lsp.docs.get("file:///match_arm.kratu").unwrap();

    // Hover on `p` and `x` in `=> p.x`
    let p_byte = match_arm_src.find("=> p.x").unwrap() + "=> ".len();
    let p_md = crate::hover_md(
        lsp.active_schema(),
        doc_ma,
        &hover_token(match_arm_src, p_byte).unwrap(),
        p_byte,
    )
    .unwrap();
    assert!(
        p_md.contains("p: Pos"),
        "expected `p: Pos` in match arm, got:\n{p_md}"
    );
    let x_byte = match_arm_src.find("=> p.x").unwrap() + "=> p.".len();
    let x_md = crate::hover_md(
        lsp.active_schema(),
        doc_ma,
        &hover_token(match_arm_src, x_byte).unwrap(),
        x_byte,
    )
    .unwrap();
    assert!(
        x_md.contains("Pos.x: f32"),
        "expected `Pos.x: f32` in match arm, got:\n{x_md}"
    );

    // Dot-completion on `=> p.` and `=>p.`
    for (pat, uri) in [
        ("=> p.", "file:///match_arm_c1.kratu"),
        ("=>p.", "file:///match_arm_c2.kratu"),
    ] {
        let edited = match_arm_src.replace("=> p.x", pat);
        lsp.upsert(uri.into(), edited.clone());
        let d = lsp.docs.get(uri).unwrap();
        let pos = edited.find(pat).unwrap() + pat.len();
        let items = lsp.complete(d, pos).unwrap();
        assert!(
            items.iter().any(|i| i["label"] == "x")
                && items.iter().any(|i| i["label"] == "y")
                && !items.iter().any(|i| i["label"] == "with"),
            "{pat} completion failed, got: {items:#?}"
        );
    }

    // 2. `if_scrut` + `match` scrutinee + uninferred `IndexExpr` scrutinee shadowing outer `let p: i32`
    let scrut_src = r#"
module m2::if_match_scrut;
use kalpa::prelude;

component Pos { x: f32 = 0.0, y: f32 = 0.0 }
resource Flag { active: bool = true, k: i32 = 0 }

sys step(f: &Flag) {
    let p: i32 = 10;
    let res = if f.active { single(pos: &Pos) } else { None };
    if let Some(p) = res {
        let _inner = p.x;
    } else {
        let _outer = p + 1;
    }

    let res_m = match f.k {
        0 => single(pos: &Pos),
        _ => None,
    };
    if let Some(p) = res_m {
        let _inner_m = p.y;
    } else {
        let _outer_m = p + 2;
    }

    let arr = [single(pos: &Pos)];
    let res_arr = arr[0];
    if let Some(p) = res_arr {
        let _inner_arr = p.x;
    } else {
        let _outer_arr = p + 3;
    }
}

schedule Update { step }
"#;
    let diags_s = lsp.upsert("file:///if_scrut.kratu".into(), scrut_src.to_owned());
    assert!(
        diags_s.is_empty(),
        "expected 0 diagnostics, got: {diags_s:#?}"
    );
    assert!(lsp.has_valid_mir("file:///if_scrut.kratu"));

    for (marker, outer_marker, uri_c) in [
        (
            "_inner = p.x",
            "_outer = p + 1",
            "file:///if_scrut_c1.kratu",
        ),
        (
            "_inner_m = p.y",
            "_outer_m = p + 2",
            "file:///if_scrut_c2.kratu",
        ),
        (
            "_inner_arr = p.x",
            "_outer_arr = p + 3",
            "file:///if_scrut_c3.kratu",
        ),
    ] {
        let doc_s = lsp.docs.get("file:///if_scrut.kratu").unwrap();
        let ib = scrut_src.find(marker).unwrap() + marker.find("p.").unwrap();
        let imd = crate::hover_md(
            lsp.active_schema(),
            doc_s,
            &hover_token(scrut_src, ib).unwrap(),
            ib,
        )
        .unwrap();
        assert!(
            imd.contains("p: Pos") && !imd.contains("p: i32"),
            "{marker} hover failed:\n{imd}"
        );

        let fb = ib + 2;
        let fmd = crate::hover_md(
            lsp.active_schema(),
            doc_s,
            &hover_token(scrut_src, fb).unwrap(),
            fb,
        )
        .unwrap();
        assert!(fmd.contains("Pos."), "{marker} field hover failed:\n{fmd}");

        let ob = scrut_src.find(outer_marker).unwrap() + outer_marker.find("p +").unwrap();
        let omd = crate::hover_md(
            lsp.active_schema(),
            doc_s,
            &hover_token(scrut_src, ob).unwrap(),
            ob,
        )
        .unwrap();
        assert!(
            omd.contains("p: i32") && !omd.contains("Pos"),
            "{outer_marker} hover failed:\n{omd}"
        );

        let repl = marker.replace("p.x", "p.").replace("p.y", "p.");
        let edited = scrut_src.replace(marker, &repl);
        lsp.upsert(uri_c.into(), edited.clone());
        let dc = lsp.docs.get(uri_c).unwrap();
        let cpos = edited.find(&repl).unwrap() + repl.len();
        let citems = lsp.complete(dc, cpos).unwrap();
        assert!(
            citems.iter().any(|i| i["label"] == "x")
                && citems.iter().any(|i| i["label"] == "y")
                && !citems.iter().any(|i| i["label"] == "with"),
            "{marker} completion failed, got: {citems:#?}"
        );
    }

    // 3. Broken CST fallback (`doc.mir == None`) for `if_scrut` and `match` scrutinee
    let broken_scrut = scrut_src.replace("let _outer_arr = p + 3;", "let _broken = ;");
    lsp.upsert("file:///if_scrut_broken.kratu".into(), broken_scrut.clone());
    assert!(!lsp.has_valid_mir("file:///if_scrut_broken.kratu"));
    let doc_b = lsp.docs.get("file:///if_scrut_broken.kratu").unwrap();
    for marker in ["_inner = p.x", "_inner_m = p.y"] {
        let ib = broken_scrut.find(marker).unwrap() + marker.find("p.").unwrap();
        let imd = crate::hover_md(
            lsp.active_schema(),
            doc_b,
            &hover_token(&broken_scrut, ib).unwrap(),
            ib,
        )
        .unwrap();
        assert!(
            imd.contains("p: Pos") && !imd.contains("p: i32"),
            "CST fallback {marker} hover failed:\n{imd}"
        );
    }

    // 4. `doc.mir == Some(...)` with non-CST-inferred `reduce(...)` scrutinee (`Layer 3B` scope-aware MIR)
    let mir_only_src = r#"
module m2::mir_only_scrut;
use kalpa::prelude;

struct Pair { x: f32 = 0.0, y: f32 = 0.0 }
component Pos { x: f32 = 0.0, y: f32 = 0.0 }

sys step {
    let p: i32 = 10;
    let init_opt: Option<Pair> = None;
    let res_u = query(pos: &Pos).reduce(init_opt, |_acc, (pos)| Some(Pair { x: pos.x, y: pos.y }));
    if let Some(p) = res_u {
        let _inner_u = p.x;
    } else {
        let _outer_u = p + 1;
    }
}

schedule Update { step }
"#;
    let diags_u = lsp.upsert(
        "file:///mir_only_scrut.kratu".into(),
        mir_only_src.to_owned(),
    );
    assert!(
        diags_u.is_empty(),
        "expected 0 diagnostics for mir_only_scrut, got: {diags_u:#?}"
    );
    assert!(lsp.has_valid_mir("file:///mir_only_scrut.kratu"));
    let doc_u = lsp.docs.get("file:///mir_only_scrut.kratu").unwrap();
    let ub = mir_only_src.find("_inner_u = p.x").unwrap() + "_inner_u = ".len();
    let umd = crate::hover_md(
        lsp.active_schema(),
        doc_u,
        &hover_token(mir_only_src, ub).unwrap(),
        ub,
    )
    .unwrap();
    assert!(
        umd.contains("p: Pair") && !umd.contains("p: i32"),
        "mir_only_scrut inner hover failed:\n{umd}"
    );
    let uob = mir_only_src.find("_outer_u = p + 1").unwrap() + "_outer_u = ".len();
    let uomd = crate::hover_md(
        lsp.active_schema(),
        doc_u,
        &hover_token(mir_only_src, uob).unwrap(),
        uob,
    )
    .unwrap();
    assert!(
        uomd.contains("p: i32") && !uomd.contains("Pair"),
        "mir_only_scrut outer hover failed:\n{uomd}"
    );
    let edited_u = mir_only_src.replace("let _inner_u = p.x;", "let _inner_u = p.");
    lsp.upsert("file:///mir_only_scrut.kratu".into(), edited_u.clone());
    let doc_uc = lsp.docs.get("file:///mir_only_scrut.kratu").unwrap();
    let uc_pos = edited_u.find("let _inner_u = p.").unwrap() + "let _inner_u = p.".len();
    let uc_items = lsp.complete(doc_uc, uc_pos).unwrap();
    assert!(
        uc_items.iter().any(|i| i["label"] == "x")
            && uc_items.iter().any(|i| i["label"] == "y")
            && !uc_items.iter().any(|i| i["label"] == "with"),
        "mir_only_scrut completion failed, got: {uc_items:#?}"
    );
}

#[test]
fn m2_iter11_lsp_lexical_ordinal_double_shadowing_and_cst_reduce_inference() {
    let mut lsp = crate::LspState::new();

    let assert_hover_and_field = |lsp: &crate::LspState,
                                  uri: &str,
                                  src: &str,
                                  marker: &str,
                                  expected_var: &str,
                                  unexpected_var: &str,
                                  expected_field: &str| {
        let doc = lsp.docs.get(uri).unwrap();
        let p_off = marker.find("p.").unwrap();
        let pb = src.find(marker).unwrap() + p_off;
        let p_md = crate::hover_md(lsp.active_schema(), doc, &hover_token(src, pb).unwrap(), pb)
            .unwrap_or_else(|| panic!("missing var hover for `{marker}`"));
        assert!(
            p_md.contains(expected_var) && !p_md.contains(unexpected_var),
            "`{marker}` expected `{expected_var}` (not `{unexpected_var}`), got:\n{p_md}"
        );
        let fb = pb + 2;
        let f_md = crate::hover_md(lsp.active_schema(), doc, &hover_token(src, fb).unwrap(), fb)
            .unwrap_or_else(|| panic!("missing field hover for `{marker}`"));
        assert!(
            f_md.contains(expected_field),
            "`{marker}` expected `{expected_field}`, got:\n{f_md}"
        );
    };

    let assert_didchange_dot_fields =
        |src: &str, marker: &str, expected_fields: &[&str], forbidden_fields: &[&str]| {
            let mut s = crate::LspState::new();
            let uri = "file:///iter11_dc.kratu";
            let open_diags = s.handle_notification(
                "textDocument/didOpen",
                &serde_json::json!({
                    "textDocument": { "uri": uri, "text": src }
                }),
            );
            assert!(
                open_diags.is_some(),
                "didOpen must return diagnostics payload"
            );
            assert!(s.has_valid_mir(uri));
            let start = src.find(marker).unwrap();
            let dot_marker = marker
                .replace("p.ax", "p.")
                .replace("p.ay", "p.")
                .replace("p.bx", "p.")
                .replace("p.by", "p.");
            let mut edited = src.to_owned();
            edited.replace_range(start..start + marker.len(), &dot_marker);
            let _ = s.handle_notification(
                "textDocument/didChange",
                &serde_json::json!({
                    "textDocument": { "uri": uri },
                    "contentChanges": [{ "text": edited }]
                }),
            );
            let doc = s.docs.get(uri).unwrap();
            let dot_end = dot_marker.find("p.").unwrap() + 2;
            let byte = start + dot_end;
            let items = s.complete(doc, byte).unwrap();
            for ef in expected_fields {
                assert!(
                    items.iter().any(|i| i["label"] == *ef),
                    "`{marker}` completion missing `{ef}`, got: {items:#?}"
                );
            }
            for ff in forbidden_fields {
                assert!(
                    !items.iter().any(|i| i["label"] == *ff),
                    "`{marker}` completion leaked `{ff}`, got: {items:#?}"
                );
            }
            assert!(
                !items.iter().any(|i| i["label"] == "with"),
                "`{marker}` completion fell back to FLUENT_METHODS, got: {items:#?}"
            );
        };

    // 1. All 6 double-shadowing non-CST-inferred patterns WITHOUT `.reduce` (via `.unwrap_or(...)`,
    //    which `infer_cst_expr_ty` does not infer, so CST `local_bindings` has ZERO entries for `p`).
    let noncst_src = r#"
module m2::iter11_noncst_double_shadow;
use kalpa::prelude;

struct Alpha { ax: f32 = 1.0, ay: f32 = 2.0 }
struct Beta { bx: f32 = 3.0, by: f32 = 4.0 }
component OptAlpha { ax: f32 = 1.0, ay: f32 = 2.0 }
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
resource Flag { active: bool = true }

fn mk_alpha_from(x: f32) -> Option<Alpha> {
    Some(Alpha { ax: x, ay: x + 1.0 })
}

fn mk_beta_from(x: f32) -> Option<Beta> {
    Some(Beta { bx: x, by: x + 1.0 })
}

fn mk_opt2_alpha(x: f32) -> Option<Option<Alpha>> {
    Some(Some(Alpha { ax: x, ay: x + 1.0 }))
}

fn mk_opt2_beta(x: f32) -> Option<Option<Beta>> {
    Some(Some(Beta { bx: x, by: x + 1.0 }))
}

sys two_noncst_if_lets {
    let r1 = mk_opt2_alpha(1.0).unwrap_or(None);
    let r2 = mk_opt2_beta(2.0).unwrap_or(None);
    if let Some(p) = r1 {
        let _first_il = p.ax;
    }
    if let Some(p) = r2 {
        let _second_il = p.bx;
    }
}

sys iflet_else_nested_iflet(f: &Flag) {
    let r1 = if f.active { mk_opt2_alpha(1.0).unwrap_or(None) } else { None };
    let r2 = mk_opt2_beta(2.0).unwrap_or(None);
    if let Some(p) = r1 {
        let _e1 = p.ax;
    } else {
        if let Some(p) = r2 {
            let _e2 = p.bx;
        }
    }
}

sys two_noncst_lets_same_block {
    let p = mk_alpha_from(1.0).unwrap_or(Alpha { ax: 1.0, ay: 2.0 });
    let _use1 = p.ax;
    let p = mk_beta_from(p.ax).unwrap_or(Beta { bx: 3.0, by: 4.0 });
    let _use2 = p.bx;
}

sys let_else_outer_noncst {
    let p = mk_beta_from(1.0).unwrap_or(Beta { bx: 3.0, by: 4.0 });
    let res = mk_opt2_alpha(1.0).unwrap_or(None);
    let Some(p) = res else {
        let _in_le_else = p.bx;
        return;
    };
    let _after_le = p.ax;
}

sys match_noncst_two_arms {
    let r1 = mk_opt2_alpha(1.0).unwrap_or(None);
    let r2 = mk_opt2_beta(2.0).unwrap_or(None);
    let _m1 = match r1 {
        Some(p) => p.ax,
        None => 0.0,
    };
    let _m2 = match r2 {
        Some(p) => p.bx,
        None => 0.0,
    };
}

sys noncst_if_shadow_then_outer(f: &Flag) {
    let p = mk_alpha_from(1.0).unwrap_or(Alpha { ax: 1.0, ay: 2.0 });
    let _before_if_s = p.ax;
    if f.active {
        let p = mk_beta_from(2.0).unwrap_or(Beta { bx: 3.0, by: 4.0 });
        let _in_if_s = p.bx;
    }
    let _after_if_s = p.ax;
}

sys optcol_then_noncst_iflet {
    let r2 = mk_opt2_beta(2.0).unwrap_or(None);
    query(opt: ?&OptAlpha, _pos: &Pos).for_each(|c| {
        if let Some(p) = c.opt {
            let _opt_a = p.ax;
        }
        if let Some(p) = r2 {
            let _opt_b = p.bx;
        }
    });
}

schedule Update {
    two_noncst_if_lets,
    iflet_else_nested_iflet,
    two_noncst_lets_same_block,
    let_else_outer_noncst,
    match_noncst_two_arms,
    noncst_if_shadow_then_outer,
    optcol_then_noncst_iflet,
}
"#;
    let uri = "file:///iter11_noncst.kratu";
    let diags = lsp.upsert(uri.into(), noncst_src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir(uri));

    // Prove none of the non-CST-inferred `p` bindings (outside `optcol_then_noncst_iflet`)
    // appear in `cst_fallback.local_bindings` — ensuring MIR `mir_decl_ordinal` resolved them.
    let doc = lsp.docs.get(uri).unwrap();
    let optcol_start = noncst_src.find("sys optcol_then_noncst_iflet").unwrap();
    assert!(
        !doc.cst_fallback()
            .local_bindings
            .iter()
            .any(|lb| lb.name == "p" && lb.scope_span.start < optcol_start),
        "expected zero CST local_bindings for non-CST `p`, got: {:?}",
        doc.cst_fallback()
            .local_bindings
            .iter()
            .filter(|lb| lb.name == "p" && lb.scope_span.start < optcol_start)
            .collect::<Vec<_>>()
    );

    type ShadowCase<'a> = (
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a [&'a str],
        &'a [&'a str],
    );
    let cases: &[ShadowCase<'_>] = &[
        (
            "_first_il = p.ax",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "_second_il = p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
        (
            "_e2 = p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
        (
            "_use1 = p.ax",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "mk_beta_from(p.ax)",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "_use2 = p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
        (
            "_in_le_else = p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
        (
            "_after_le = p.ax",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "Some(p) => p.ax",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "Some(p) => p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
        (
            "_before_if_s = p.ax",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "_in_if_s = p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
        (
            "_after_if_s = p.ax",
            "p: Alpha",
            "p: Beta",
            "Alpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "_opt_a = p.ax",
            "p: OptAlpha",
            "p: Beta",
            "OptAlpha.ax: f32",
            &["ax", "ay"],
            &["bx", "by"],
        ),
        (
            "_opt_b = p.bx",
            "p: Beta",
            "p: Alpha",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay"],
        ),
    ];
    for (marker, exp_var, unexp_var, exp_fld, exp_comp, forb_comp) in cases {
        assert_hover_and_field(&lsp, uri, noncst_src, marker, exp_var, unexp_var, exp_fld);
        assert_didchange_dot_fields(noncst_src, marker, exp_comp, forb_comp);
    }

    // 2. CST `.reduce(init, ...)` inference + `[single(...); 4]` repeat array CST type formatting,
    //    verified with `doc.mir == None` (broken file buffer) and `doc.mir == Some(...)`.
    let cst_reduce_src = r#"
module m2::iter11_cst_reduce;
use kalpa::prelude;

struct Alpha { ax: f32 = 1.0, ay: f32 = 2.0 }
struct Beta { bx: f32 = 3.0, by: f32 = 4.0 }
component Pos { x: f32 = 0.0, y: f32 = 0.0 }

sys reduce_and_repeat {
    let init_a: Option<Alpha> = None;
    let init_b: Option<Beta> = None;
    let r1 = query(pos: &Pos).reduce(init_a, |_acc, (pos)| Some(Alpha { ax: pos.x, ay: pos.y }));
    let r2 = query(pos: &Pos).reduce(init_b, |_acc, (pos)| Some(Beta { bx: pos.x, by: pos.y }));
    if let Some(p) = r1 {
        let _ra = p.ax;
    }
    if let Some(p) = r2 {
        let _rb = p.bx;
    }
    let direct = query(pos: &Pos).reduce(Beta { bx: 1.0, by: 2.0 }, |acc, (pos)| Beta { bx: acc.bx + pos.x, by: acc.by });
    let _d = direct.by;

    let rep = [single(pos: &Pos); 4];
    let item = rep[0];
    if let Some(q) = item {
        let _rx = q.x;
    }
}

schedule Update { reduce_and_repeat }
"#;
    let uri_r = "file:///iter11_cst_reduce.kratu";
    let r_diags = lsp.upsert(uri_r.into(), cst_reduce_src.to_owned());
    assert!(
        r_diags.is_empty(),
        "expected 0 diagnostics for cst_reduce, got: {r_diags:#?}"
    );
    assert!(lsp.has_valid_mir(uri_r));

    let broken_reduce_src =
        cst_reduce_src.replace("let _rx = q.x;", "let _rx = q.x;\n    let _err = ;");
    let uri_rb = "file:///iter11_cst_reduce_broken.kratu";
    lsp.upsert(uri_rb.into(), broken_reduce_src.clone());
    assert!(!lsp.has_valid_mir(uri_rb));
    let doc_rb = lsp.docs.get(uri_rb).unwrap();

    // Verify `[single(pos: &Pos); 4]` CST type formatted as `[Option<Pos>; 4]`
    let rep_b = broken_reduce_src.find("let rep =").unwrap() + "let ".len();
    let rep_md = crate::hover_md(
        lsp.active_schema(),
        doc_rb,
        &hover_token(&broken_reduce_src, rep_b).unwrap(),
        rep_b,
    )
    .unwrap();
    assert!(
        rep_md.contains("rep: [Option<Pos>; 4]"),
        "expected repeat array CST type `[Option<Pos>; 4]`, got:\n{rep_md}"
    );

    // Verify broken-buffer (`doc.mir == None`) CST hover & completion for `.reduce(init, ...)` and `rep[0]`
    for (marker, exp_var, exp_fld, exp_comp) in [
        ("_ra = p.ax", "p: Alpha", "Alpha.ax: f32", "ax"),
        ("_rb = p.bx", "p: Beta", "Beta.bx: f32", "bx"),
        ("_d = direct.by", "direct: Beta", "Beta.by: f32", "by"),
        ("_rx = q.x", "q: Pos", "Pos.x: f32", "x"),
    ] {
        let doc_rb = lsp.docs.get(uri_rb).unwrap();
        let recv_off = marker.find('.').unwrap();
        let id_start = marker[..recv_off]
            .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .map_or(0, |i| i + 1);
        let vb = broken_reduce_src.find(marker).unwrap() + id_start;
        let v_md = crate::hover_md(
            lsp.active_schema(),
            doc_rb,
            &hover_token(&broken_reduce_src, vb).unwrap(),
            vb,
        )
        .unwrap();
        assert!(
            v_md.contains(exp_var),
            "CST broken `{marker}` expected `{exp_var}`, got:\n{v_md}"
        );
        let fb = broken_reduce_src.find(marker).unwrap() + recv_off + 1;
        let f_md = crate::hover_md(
            lsp.active_schema(),
            doc_rb,
            &hover_token(&broken_reduce_src, fb).unwrap(),
            fb,
        )
        .unwrap();
        assert!(
            f_md.contains(exp_fld),
            "CST broken `{marker}` expected `{exp_fld}`, got:\n{f_md}"
        );

        let dot_marker = format!("{}.", &marker[..recv_off]);
        let edited = broken_reduce_src.replacen(marker, &dot_marker, 1);
        let uri_c = format!("file:///iter11_broken_{exp_comp}.kratu");
        lsp.upsert(uri_c.clone(), edited.clone());
        assert!(!lsp.has_valid_mir(&uri_c));
        let dc = lsp.docs.get(&uri_c).unwrap();
        let cpos = edited.find(&dot_marker).unwrap() + dot_marker.len();
        let items = lsp.complete(dc, cpos).unwrap();
        assert!(
            items.iter().any(|i| i["label"] == exp_comp)
                && !items.iter().any(|i| i["label"] == "with"),
            "CST broken `{marker}` completion failed, got: {items:#?}"
        );
    }
}

#[test]
fn m2_iter12_shadowed_opt_col_cursor_and_repeat_array_count() {
    let mut lsp = crate::LspState::new();

    let src = r#"
module m2::iter12_optcol_shadow_and_arr;
use kalpa::prelude;

const COUNT: u32 = 4;

struct Beta { bx: f32 = 1.0, by: f32 = 2.0 }
struct Gamma { gx: f32 = 3.0, gy: f32 = 4.0 }
struct FakeCursor { opt: Option<Beta> = None }
component OptA { ax: f32 = 5.0, ay: f32 = 6.0 }
component Pos { x: f32 = 0.0, y: f32 = 0.0 }
resource Flag { active: bool = true }

fn opt_beta(x: f32) -> Option<Beta> {
    Some(Beta { bx: x, by: x + 1.0 })
}

fn opt_gamma(x: f32) -> Gamma {
    Gamma { gx: x, gy: x + 1.0 }
}

fn mk_opt2_beta(x: f32) -> Option<Option<Beta>> {
    Some(Some(Beta { bx: x, by: x + 1.0 }))
}

fn mk_fake_cursor(x: f32) -> Option<FakeCursor> {
    Some(FakeCursor { opt: opt_beta(x) })
}

sys shadowed_destructured_opt_cst {
    query(opt: ?&OptA, _pos: &Pos).for_each(|(opt, _)| {
        let opt = opt_beta(1.0);
        if let Some(ov) = opt {
            let _optcol_inner = ov.bx;
        }
        let ov = opt_gamma(2.0);
        let _optcol_after = ov.gx;
    });
}

sys shadowed_destructured_opt_noncst {
    query(opt: ?&OptA, _pos: &Pos).for_each(|(opt, _)| {
        let opt = mk_opt2_beta(1.0).unwrap_or(None);
        if let Some(ov) = opt {
            let _nc_optcol_inner = ov.bx;
        }
        let ov = opt_gamma(2.0);
        let _nc_optcol_after = ov.gx;
    });
}

sys shadowed_cursor_cst(f: &Flag) {
    query(opt: ?&OptA, _pos: &Pos).for_each(|c| {
        if f.active {
            let c = FakeCursor { opt: opt_beta(1.0) };
            if let Some(cv) = c.opt {
                let _c_opt_inner = cv.bx;
            }
            let cv = opt_gamma(2.0);
            let _c_opt_after = cv.gx;
        }
        if let Some(cv) = c.opt {
            let _c_opt_outer = cv.ax;
        }
        let cv = opt_gamma(3.0);
        let _c_opt_post_outer = cv.gx;
    });
}

sys shadowed_cursor_noncst {
    query(opt: ?&OptA, _pos: &Pos).for_each(|c| {
        let c = mk_fake_cursor(1.0).unwrap_or(FakeCursor { opt: None });
        if let Some(cv) = c.opt {
            let _nc_c_opt_inner = cv.bx;
        }
        let cv = opt_gamma(2.0);
        let _nc_c_opt_after = cv.gx;
    });
}

sys repeat_arrays {
    let arr_c = [single(pos: &Pos); COUNT];
    let arr_u = [single(pos: &Pos); 1_000];
    let arr_us = [single(pos: &Pos); 1_000_u32];
    let arr_expr = [single(pos: &Pos); 2 + 2];
    let _c0 = arr_c[0];
    let _u0 = arr_u[0];
    let _us0 = arr_us[0];
    let _e0 = arr_expr[0];
}

schedule Update {
    shadowed_destructured_opt_cst,
    shadowed_destructured_opt_noncst,
    shadowed_cursor_cst,
    shadowed_cursor_noncst,
    repeat_arrays,
}
"#;
    let uri = "file:///iter12_optcol_arr.kratu";
    let diags = lsp.upsert(uri.into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    assert!(lsp.has_valid_mir(uri));

    let doc = lsp.docs.get(uri).unwrap();
    type Case<'a> = (
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a [&'a str],
        &'a [&'a str],
    );
    let cases: &[Case<'_>] = &[
        (
            "_optcol_inner = ov.bx",
            "ov.",
            "ov: Beta",
            "ov: OptA",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay", "gx", "gy"],
        ),
        (
            "_optcol_after = ov.gx",
            "ov.",
            "ov: Gamma",
            "ov: Beta",
            "Gamma.gx: f32",
            &["gx", "gy"],
            &["bx", "by", "ax", "ay"],
        ),
        (
            "_nc_optcol_inner = ov.bx",
            "ov.",
            "ov: Beta",
            "ov: OptA",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay", "gx", "gy"],
        ),
        (
            "_nc_optcol_after = ov.gx",
            "ov.",
            "ov: Gamma",
            "ov: Beta",
            "Gamma.gx: f32",
            &["gx", "gy"],
            &["bx", "by", "ax", "ay"],
        ),
        (
            "_c_opt_inner = cv.bx",
            "cv.",
            "cv: Beta",
            "cv: OptA",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay", "gx", "gy"],
        ),
        (
            "_c_opt_after = cv.gx",
            "cv.",
            "cv: Gamma",
            "cv: Beta",
            "Gamma.gx: f32",
            &["gx", "gy"],
            &["bx", "by", "ax", "ay"],
        ),
        (
            "_c_opt_outer = cv.ax",
            "cv.",
            "cv: OptA",
            "cv: Beta",
            "OptA.ax: f32",
            &["ax", "ay"],
            &["bx", "by", "gx", "gy"],
        ),
        (
            "_c_opt_post_outer = cv.gx",
            "cv.",
            "cv: Gamma",
            "cv: OptA",
            "Gamma.gx: f32",
            &["gx", "gy"],
            &["ax", "ay", "bx", "by"],
        ),
        (
            "_nc_c_opt_inner = cv.bx",
            "cv.",
            "cv: Beta",
            "cv: OptA",
            "Beta.bx: f32",
            &["bx", "by"],
            &["ax", "ay", "gx", "gy"],
        ),
        (
            "_nc_c_opt_after = cv.gx",
            "cv.",
            "cv: Gamma",
            "cv: Beta",
            "Gamma.gx: f32",
            &["gx", "gy"],
            &["bx", "by", "ax", "ay"],
        ),
    ];

    for (marker, dot_prefix, exp_var, unexp_var, exp_fld, exp_comp, forb_comp) in cases {
        let var_name = dot_prefix.trim_end_matches('.');
        let start = src.find(marker).unwrap();
        let recv_off = marker.find('.').unwrap();
        let vb = start + recv_off - var_name.len();
        let v_md = crate::hover_md(lsp.active_schema(), doc, &hover_token(src, vb).unwrap(), vb)
            .unwrap_or_else(|| panic!("missing var hover for `{marker}`"));
        assert!(
            v_md.contains(exp_var) && !v_md.contains(unexp_var),
            "`{marker}` expected `{exp_var}` (not `{unexp_var}`), got:\n{v_md}"
        );
        let fb = start + recv_off + 1;
        let f_md = crate::hover_md(lsp.active_schema(), doc, &hover_token(src, fb).unwrap(), fb)
            .unwrap_or_else(|| panic!("missing field hover for `{marker}`"));
        assert!(
            f_md.contains(exp_fld),
            "`{marker}` expected `{exp_fld}`, got:\n{f_md}"
        );

        let mut s = crate::LspState::new();
        let dc_uri = "file:///iter12_dc.kratu";
        let open_diags = s.handle_notification(
            "textDocument/didOpen",
            &serde_json::json!({ "textDocument": { "uri": dc_uri, "text": src } }),
        );
        assert!(open_diags.is_some());
        assert!(s.has_valid_mir(dc_uri));
        let full_var_dot = format!("{var_name}.");
        let after_eq = &marker[marker.find('=').unwrap()..];
        let mut edited = src.to_owned();
        let replace_start = start + marker.find('=').unwrap();
        let replace_end = start + marker.len();
        let replacement = format!("= {full_var_dot}");
        let _ = after_eq;
        edited.replace_range(replace_start..replace_end, &replacement);
        let _ = s.handle_notification(
            "textDocument/didChange",
            &serde_json::json!({
                "textDocument": { "uri": dc_uri },
                "contentChanges": [{ "text": edited }]
            }),
        );
        let dc_doc = s.docs.get(dc_uri).unwrap();
        let cpos = replace_start + replacement.len();
        let items = s.complete(dc_doc, cpos).unwrap();
        for ef in *exp_comp {
            assert!(
                items.iter().any(|i| i["label"] == *ef),
                "`{marker}` completion missing `{ef}`, got: {items:#?}"
            );
        }
        for ff in *forb_comp {
            assert!(
                !items.iter().any(|i| i["label"] == *ff),
                "`{marker}` completion leaked `{ff}`, got: {items:#?}"
            );
        }
        assert!(
            !items.iter().any(|i| i["label"] == "with"),
            "`{marker}` completion fell back to FLUENT_METHODS, got: {items:#?}"
        );
    }

    // Verify repeat-array hover for const `COUNT`, `1_000`, `1_000_u32`, and `2 + 2` (never `[Option<Pos>; 1]`)
    for (needle, expected_ty, forbidden_ty) in [
        ("let arr_c =", "arr_c: [Option<Pos>; 4]", "[Option<Pos>; 1]"),
        (
            "let arr_u =",
            "arr_u: [Option<Pos>; 1000]",
            "[Option<Pos>; 1]",
        ),
        (
            "let arr_us =",
            "arr_us: [Option<Pos>; 1000]",
            "[Option<Pos>; 1]",
        ),
        (
            "let arr_expr =",
            "arr_expr: [Option<Pos>;4]",
            "[Option<Pos>; 1]",
        ),
    ] {
        let vb = src.find(needle).unwrap() + "let ".len();
        let md = crate::hover_md(lsp.active_schema(), doc, &hover_token(src, vb).unwrap(), vb)
            .unwrap_or_else(|| panic!("missing hover for `{needle}`"));
        assert!(
            md.contains(expected_ty) && !md.contains(forbidden_ty),
            "`{needle}` expected `{expected_ty}` (not `{forbidden_ty}`), got:\n{md}"
        );
    }

    // Also verify CST broken-buffer (`doc.mir == None`) hover for `COUNT` and `1_000`
    let broken_src = src.replace(
        "let _e0 = arr_expr[0];",
        "let _e0 = arr_expr[0];\n    let _broken = ;",
    );
    let broken_uri = "file:///iter12_broken.kratu";
    lsp.upsert(broken_uri.into(), broken_src.clone());
    assert!(!lsp.has_valid_mir(broken_uri));
    let broken_doc = lsp.docs.get(broken_uri).unwrap();
    for (needle, expected_ty) in [
        ("let arr_c =", "arr_c: [Option<Pos>; 4]"),
        ("let arr_u =", "arr_u: [Option<Pos>; 1000]"),
    ] {
        let vb = broken_src.find(needle).unwrap() + "let ".len();
        let md = crate::hover_md(
            lsp.active_schema(),
            broken_doc,
            &hover_token(&broken_src, vb).unwrap(),
            vb,
        )
        .unwrap();
        assert!(
            md.contains(expected_ty),
            "broken `{needle}` expected `{expected_ty}`, got:\n{md}"
        );
    }
}

#[test]
fn m3_prefab_symbols_hover_definition_and_spread_completion() {
    let src = r#"
module test::m3_lsp;
use kalpa::prelude;

component Vel { dx: f32 = 1.0 }
tag BulletTag;

/// Reusable projectile prefab.
prefab Bullet(pos: vec3, vel_x: f32) {
    Transform { translation: pos },
    Vel { dx: vel_x },
    BulletTag,
}

sys prior_sys {
    let prior_local = vec3(1.0, 2.0, 3.0);
    let _ = prior_local.x;
}

sys spawner {
    spawn {
        EntityName("b"),
        ..Bullet(vec3::ZERO, 2.0),
        Vel { dx: 5.0 },
    };
}
schedule Startup { spawner, prior_sys }
"#;
    let mut lsp = crate::LspState::new();
    let uri = "file:///m3_prefab.kratu";
    let diags = lsp.handle_notification(
        "textDocument/didOpen",
        &serde_json::json!({ "textDocument": { "uri": uri, "text": src } }),
    );
    assert!(diags.is_some());
    assert!(lsp.has_valid_mir(uri));
    let doc = lsp.docs.get(uri).unwrap();

    // 1. documentSymbol includes `Bullet` with SymbolKind::STRUCT (23)
    let syms = lsp
        .handle_request(
            "textDocument/documentSymbol",
            &serde_json::json!({ "textDocument": { "uri": uri } }),
        )
        .unwrap();
    let sym_arr = syms.as_array().unwrap();
    let bullet_sym = sym_arr.iter().find(|s| s["name"] == "Bullet").unwrap();
    assert_eq!(bullet_sym["kind"].as_u64(), Some(23));

    // 2. Hover on `prefab` keyword & `Bullet` spread site & prefab param `pos`
    let kw_b = src.find("prefab Bullet").unwrap();
    let kw_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, kw_b).unwrap(),
        kw_b,
    )
    .unwrap();
    assert!(kw_md.contains("Prefab"), "got:\n{kw_md}");

    let spread_b = src.find("..Bullet(").unwrap() + 2;
    let spread_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, spread_b).unwrap(),
        spread_b,
    )
    .unwrap();
    assert!(
        spread_md.contains("prefab Bullet(pos: vec3, vel_x: f32)")
            && spread_md.contains("Reusable projectile prefab"),
        "got:\n{spread_md}"
    );

    let pos_use_b = src.find("translation: pos").unwrap() + "translation: ".len();
    let pos_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, pos_use_b).unwrap(),
        pos_use_b,
    )
    .unwrap();
    assert!(pos_md.contains("pos: vec3"), "got:\n{pos_md}");

    // 3. Go-to-definition from `..Bullet(...)` jumps to `prefab Bullet`
    let def = lsp
        .handle_request(
            "textDocument/definition",
            &serde_json::json!({
                "textDocument": { "uri": uri },
                "position": cursor_pos(src, "Bullet(vec3::ZERO")
            }),
        )
        .unwrap();
    let def_line = def["range"]["start"]["line"].as_u64().unwrap();
    assert_eq!(
        def_line,
        src[..src.find("prefab Bullet").unwrap()]
            .matches('\n')
            .count() as u64
    );

    // 4. `..` completion inside `spawn` suggests `Bullet` and NEVER leaks fluent `.with<T>()` methods;
    //    and `prior_local` from `prior_sys` does not leak into `Bullet`'s `enclosing_callable` scope.
    let edited = src.replace("..Bullet(vec3::ZERO, 2.0),", "..");
    let _ = lsp.handle_notification(
        "textDocument/didChange",
        &serde_json::json!({
            "textDocument": { "uri": uri },
            "contentChanges": [{ "text": edited }]
        }),
    );
    let edited_doc = lsp.docs.get(uri).unwrap();
    let dotdot_pos = edited.find("..").unwrap() + 2;
    let items = lsp.complete(edited_doc, dotdot_pos).unwrap();
    assert!(
        items.iter().any(|i| i["label"] == "Bullet"),
        "expected `Bullet` completion after `..`, got: {items:#?}"
    );
    assert!(
        !items.iter().any(|i| i["label"] == "with<T>()"),
        "`..` must not fall back to fluent `.with<T>()` completions, got: {items:#?}"
    );

    // Inside `Bullet`, `prior_local.` must not resolve as a local from `prior_sys`
    let inner_b = edited.find("Transform { translation: pos }").unwrap();
    assert!(
        crate::enclosing_callable(edited_doc, inner_b).is_some_and(|d| d.name == "Bullet"),
        "expected enclosing_callable inside prefab to be `Bullet`"
    );
}

#[test]
fn m3_prefab_param_completions_and_broken_buffer_hover() {
    let valid_src = r#"
module test::m3_prefab_params;
use kalpa::prelude;

component Stats { dmg: f32 = 1.0 }

sys outer_sys {
    let outer_secret_var = 42.0;
    let _ = outer_secret_var;
}

prefab Turret(pos: vec3, dmg: f32) {
    Transform { translation: pos },
    Stats { dmg: dmg },
}

sys spawner {
    spawn { ..Turret(vec3::ZERO, 10.0) };
}
schedule Startup { outer_sys, spawner }
"#;
    let mut lsp = crate::LspState::new();
    let uri_v = "file:///m3_valid_params.kratu";
    let diags_v = lsp.upsert(uri_v.into(), valid_src.to_owned());
    assert!(
        diags_v.is_empty(),
        "expected valid buffer, got: {diags_v:#?}"
    );
    assert!(lsp.has_valid_mir(uri_v));
    let doc_v = lsp.docs.get(uri_v).unwrap();
    let cur_v = valid_src.find("Stats { dmg: dmg }").unwrap() + "Stats { dmg: ".len();
    let items_v = lsp.complete(doc_v, cur_v).unwrap();
    assert!(
        items_v
            .iter()
            .any(|i| i["label"] == "pos" && i["detail"] == "vec3"),
        "expected `pos: vec3` completion inside valid prefab, got: {items_v:#?}"
    );
    assert!(
        items_v
            .iter()
            .any(|i| i["label"] == "dmg" && i["detail"] == "f32"),
        "expected `dmg: f32` completion inside valid prefab, got: {items_v:#?}"
    );
    assert!(
        !items_v.iter().any(|i| i["label"] == "outer_secret_var"),
        "outer sys local leaked into prefab completions: {items_v:#?}"
    );
    let rpc_v = lsp
        .handle_request(
            "textDocument/completion",
            &serde_json::json!({
                "textDocument": { "uri": uri_v },
                "position": cursor_pos(valid_src, "dmg },")
            }),
        )
        .unwrap();
    let rpc_v_arr = rpc_v.as_array().unwrap();
    assert!(
        rpc_v_arr
            .iter()
            .any(|i| i["label"] == "pos" && i["detail"] == "vec3")
            && rpc_v_arr
                .iter()
                .any(|i| i["label"] == "dmg" && i["detail"] == "f32")
            && !rpc_v_arr.iter().any(|i| i["label"] == "outer_secret_var"),
        "textDocument/completion RPC failed on valid prefab: {rpc_v_arr:#?}"
    );

    // Broken buffer #1: unclosed `{` inside `prefab` + `..Turret` hover still keeps signature
    let broken_src = r#"
module test::m3_prefab_broken;
use kalpa::prelude;

sys outer_sys {
    let outer_secret_var = 42.0;
    let _ = outer_secret_var;
}

prefab Turret(pos: vec3, dmg: f32) {
    Transform { translation: 
}

sys spawner {
    spawn { ..Turret() };
}
"#;
    let uri_b = "file:///m3_broken_params.kratu";
    let _ = lsp.upsert(uri_b.into(), broken_src.to_owned());
    assert!(!lsp.has_valid_mir(uri_b));
    let doc_b = lsp.docs.get(uri_b).unwrap();
    let cur_b = broken_src.find("translation: ").unwrap() + "translation: ".len();
    let items_b = lsp.complete(doc_b, cur_b).unwrap();
    assert!(
        items_b
            .iter()
            .any(|i| i["label"] == "pos" && i["detail"] == "vec3"),
        "expected `pos: vec3` completion inside broken prefab, got: {items_b:#?}"
    );
    assert!(
        items_b
            .iter()
            .any(|i| i["label"] == "dmg" && i["detail"] == "f32"),
        "expected `dmg: f32` completion inside broken prefab, got: {items_b:#?}"
    );
    assert!(
        !items_b.iter().any(|i| i["label"] == "outer_secret_var"),
        "outer sys local leaked into broken prefab completions: {items_b:#?}"
    );
    let b_line = broken_src[..cur_b].matches('\n').count();
    let b_col = broken_src[..cur_b].rsplit('\n').next().unwrap().len();
    let rpc_b = lsp
        .handle_request(
            "textDocument/completion",
            &serde_json::json!({
                "textDocument": { "uri": uri_b },
                "position": { "line": b_line, "character": b_col }
            }),
        )
        .unwrap();
    let rpc_b_arr = rpc_b.as_array().unwrap();
    assert!(
        rpc_b_arr
            .iter()
            .any(|i| i["label"] == "pos" && i["detail"] == "vec3")
            && rpc_b_arr
                .iter()
                .any(|i| i["label"] == "dmg" && i["detail"] == "f32")
            && !rpc_b_arr.iter().any(|i| i["label"] == "outer_secret_var"),
        "textDocument/completion RPC failed on broken prefab: {rpc_b_arr:#?}"
    );

    let spread_b = broken_src.find("..Turret()").unwrap() + 2;
    let spread_md = crate::hover_md(
        lsp.active_schema(),
        doc_b,
        &hover_token(broken_src, spread_b).unwrap(),
        spread_b,
    )
    .unwrap();
    assert!(
        spread_md.contains("prefab Turret(pos: vec3, dmg: f32)"),
        "expected broken-buffer hover on `..Turret` to keep params, got:\n{spread_md}"
    );

    // Broken buffer #2: missing comma before cursor inside `prefab` body (early CST break)
    let broken_comma = r#"
module test::m3_prefab_broken_comma;
use kalpa::prelude;

sys outer_sys {
    let outer_secret_var = 42.0;
}

prefab Turret(pos: vec3, dmg: f32) {
    Transform { translation: pos }
    Stats { dmg: 
}
"#;
    let uri_c = "file:///m3_broken_comma.kratu";
    let _ = lsp.upsert(uri_c.into(), broken_comma.to_owned());
    let doc_c = lsp.docs.get(uri_c).unwrap();
    let cur_c = broken_comma.find("Stats { dmg: ").unwrap() + "Stats { dmg: ".len();
    let items_c = lsp.complete(doc_c, cur_c).unwrap();
    assert!(
        items_c.iter().any(|i| i["label"] == "pos") && items_c.iter().any(|i| i["label"] == "dmg"),
        "expected `pos` & `dmg` completions after missing comma in prefab, got: {items_c:#?}"
    );
    assert!(
        !items_c.iter().any(|i| i["label"] == "outer_secret_var"),
        "outer sys local leaked into broken-comma prefab completions: {items_c:#?}"
    );
}

#[test]
fn m4_composable_when_and_immutable_lsp_hover_and_diagnostics() {
    let mut lsp = crate::LspState::new();
    let src = r#"
module test::m4_lsp;
use kalpa::prelude;

state Match { @default Lobby, Playing, Paused }
state Mode { @default Normal, Hard }

@immutable component Stats { power: u32 = 10 }
@immutable @sparse component Card { id: u32 = 1 }
@immutable component ZstImm {}
@immutable @sparse component ZstSparse {}
tag PlainTag;

sys tick {
    query(s: &Stats, c: &Card).for_each(|c| {
        let _x = c.s.power + c.c.id;
    });
    let _z = query(z: &ZstImm, zs: &ZstSparse).with<PlainTag>().count();
}

schedule Update when !in_state(Match::Lobby) {
    tick when (in_state(Match::Playing) || in_state(Mode::Hard)),
}
"#;
    let uri = "file:///m4_lsp.kratu";
    let diags = lsp.upsert(uri.into(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got: {diags:#?}");
    let doc = lsp.docs.get(uri).unwrap();

    // Hover on `when` before `!`
    let when_bang = src.find("when !in_state").unwrap() + 1;
    let md_bang = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, when_bang).unwrap(),
        when_bang,
    )
    .expect("hover on `when !...`");
    assert!(md_bang.contains("Run Condition"), "{md_bang}");

    // Hover on `when` before `(`
    let when_paren = src.find("when (in_state").unwrap() + 1;
    let md_paren = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, when_paren).unwrap(),
        when_paren,
    )
    .expect("hover on `when (...)`");
    assert!(md_paren.contains("Run Condition"), "{md_paren}");

    // Hover on `@immutable`
    let attr_pos = src.find("@immutable component").unwrap() + 2;
    let md_attr = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, attr_pos).unwrap(),
        attr_pos,
    )
    .expect("hover on `@immutable`");
    assert!(md_attr.contains("#[component(immutable)]"), "{md_attr}");

    // Hover on `Stats` (`@immutable component`) and `Card` (`@immutable @sparse component`)
    let stats_pos = src.find("Stats { power").unwrap() + 1;
    let md_stats = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, stats_pos).unwrap(),
        stats_pos,
    )
    .expect("hover on Stats");
    assert!(
        md_stats.contains("@immutable component Stats"),
        "{md_stats}"
    );
    assert!(md_stats.contains("&Stats"), "{md_stats}");
    assert!(!md_stats.contains("&mut Stats"), "{md_stats}");

    let card_pos = src.find("Card { id").unwrap() + 1;
    let md_card = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, card_pos).unwrap(),
        card_pos,
    )
    .expect("hover on Card");
    assert!(
        md_card.contains("@immutable @sparse component Card"),
        "{md_card}"
    );

    // Zero-field `@immutable` / `@immutable @sparse` components must NOT render as `tag`
    let zst_imm_pos = src.find("ZstImm {}").unwrap() + 1;
    let md_zst_imm = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, zst_imm_pos).unwrap(),
        zst_imm_pos,
    )
    .expect("hover on ZstImm");
    assert!(
        md_zst_imm.contains("@immutable component ZstImm"),
        "{md_zst_imm}"
    );
    assert!(
        md_zst_imm.contains("#[component(immutable)]"),
        "{md_zst_imm}"
    );
    assert!(md_zst_imm.contains("&ZstImm"), "{md_zst_imm}");
    assert!(!md_zst_imm.contains("tag ZstImm"), "{md_zst_imm}");
    assert!(!md_zst_imm.contains("&mut ZstImm"), "{md_zst_imm}");

    let zst_sparse_pos = src.find("ZstSparse {}").unwrap() + 1;
    let md_zst_sparse = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, zst_sparse_pos).unwrap(),
        zst_sparse_pos,
    )
    .expect("hover on ZstSparse");
    assert!(
        md_zst_sparse.contains("@immutable @sparse component ZstSparse"),
        "{md_zst_sparse}"
    );
    assert!(
        md_zst_sparse.contains("#[component(immutable)]"),
        "{md_zst_sparse}"
    );
    assert!(md_zst_sparse.contains("&ZstSparse"), "{md_zst_sparse}");
    assert!(!md_zst_sparse.contains("tag ZstSparse"), "{md_zst_sparse}");

    let plain_tag_pos = src.find("PlainTag;").unwrap() + 1;
    let md_plain_tag = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, plain_tag_pos).unwrap(),
        plain_tag_pos,
    )
    .expect("hover on PlainTag");
    assert!(md_plain_tag.contains("tag PlainTag;"), "{md_plain_tag}");

    // Negative diagnostics for `@immutable resource`, `&mut Stats`, and `when true`
    let bad_src = r#"
module test::m4_lsp_bad;
state S { @default A }
@immutable resource BadRes { x: u32 = 0 }
@immutable component Stats { power: u32 = 10 }
sys s { query(s: &mut Stats).update(|c| { c.s.power = 1_u32; }); }
schedule Update when true { s }
"#;
    let bad_diags = lsp.upsert("file:///m4_bad.kratu".into(), bad_src.to_owned());
    let codes: Vec<_> = bad_diags
        .iter()
        .filter_map(|d| d.get("code").and_then(|c| c.as_str()))
        .collect();
    assert!(codes.contains(&"E0002"), "expected E0002 in {codes:?}");
    assert!(codes.contains(&"E0302"), "expected E0302 in {codes:?}");
    assert!(codes.contains(&"E0102"), "expected E0102 in {codes:?}");
}

#[test]
fn m5_self_contained_fsm_lsp_hover_completions_and_diagnostics() {
    let mut lsp = crate::LspState::new();
    let src = r#"
module test::m5_lsp;
use kalpa::prelude;

@sparse component Shield { pts: f32 = 10.0 }
component AiData { ticks: u32 = 0, flag: bool = false }

fsm GuardAi for entity require(Transform) query(tf: &mut Transform, sh: Option<&Shield>, ai: &mut AiData) {
    @default Patrol {
        on_enter |c| {
            let t = c.ai.ticks;
            c.ai.ticks = t;
        }
        tick |(tf, sh, ai)| {
            if sh.is_some() {
                let _p = sh.pts;
            }
            tf.translation.x += 1.0;
            ai.ticks += 1_u32;
        }
        on_exit |(_, _, ai)| {
            ai.flag = true;
        }
    },
    Alert {
        on_enter |(tf, _, _)| {
            let v = tf.translation;
            tf.translation = v;
        }
    },
    transition Patrol -> Alert when |(_, _, ai)| ai.ticks >= 3_u32;
}

sys tick {
    let _k = 1_u32;
}

schedule FixedUpdate { GuardAi, tick }
"#;
    let uri = "file:///m5_lsp.kratu".to_string();
    let diags = lsp.upsert(uri.clone(), src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got {diags:?}");

    let doc = lsp.docs.get(&uri).expect("open doc");

    // 1. Contextual keyword hover on `on_enter`, `tick`, `on_exit` vs `sys tick`
    for (needle, expected) in [
        ("on_enter |c|", "FSM State Entry Hook"),
        ("tick |(tf, sh, ai)|", "FSM Per-Tick State Hook"),
        ("on_exit |(_, _, ai)|", "FSM State Exit Hook"),
    ] {
        let pos = src.find(needle).expect(needle) + 1;
        let md = crate::hover_md(
            lsp.active_schema(),
            doc,
            &hover_token(src, pos).unwrap(),
            pos,
        )
        .unwrap_or_else(|| panic!("missing hover for {needle}"));
        assert!(md.contains(expected), "{needle} -> {md}");
    }
    let sys_tick_pos = src.find("sys tick {").unwrap() + 4;
    let sys_tick_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, sys_tick_pos).unwrap(),
        sys_tick_pos,
    )
    .expect("hover on sys tick");
    assert!(
        sys_tick_md.contains("User ECS System"),
        "sys tick must render sys card, got: {sys_tick_md}"
    );

    // 2. Cursor (`c.tf`), destructured (`tf`, `ai`), local `let t` (CST) & `let v` (MIR), and `sh.is_some()` narrowing hover
    let c_ai_pos = src.find("c.ai.ticks =").unwrap() + 2;
    let md_c_ai = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, c_ai_pos).unwrap(),
        c_ai_pos,
    )
    .expect("hover on c.ai");
    assert!(md_c_ai.contains("AiData"), "{md_c_ai}");

    let local_t_pos = src.find("= t;").unwrap() + 2;
    let md_t = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, local_t_pos).unwrap(),
        local_t_pos,
    )
    .expect("hover on local t");
    assert!(md_t.contains("u32"), "{md_t}");

    let local_v_pos = src.find("= v;").unwrap() + 2;
    let md_v = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, local_v_pos).unwrap(),
        local_v_pos,
    )
    .expect("hover on local v");
    assert!(md_v.contains("vec3"), "{md_v}");

    let s_pts_pos = src.find("sh.pts;").unwrap() + 3;
    let md_pts = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, s_pts_pos).unwrap(),
        s_pts_pos,
    )
    .expect("hover on narrowed sh.pts");
    assert!(md_pts.contains("f32"), "{md_pts}");

    // 3. Dot completions inside `on_enter |c|` and `tick |(tf, sh, ai)|`
    let c_dot_byte = src.find("c.ai.ticks;").unwrap() + 2;
    let c_dot_items = lsp.complete(doc, c_dot_byte).expect("c. completions");
    let c_dot_labels: Vec<_> = c_dot_items
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        c_dot_labels.contains(&"tf") && c_dot_labels.contains(&"ai"),
        "{c_dot_labels:?}"
    );

    let tf_dot_byte = src.find("tf.translation.x").unwrap() + 3;
    let tf_dot_items = lsp.complete(doc, tf_dot_byte).expect("tf. completions");
    let tf_dot_labels: Vec<_> = tf_dot_items
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(tf_dot_labels.contains(&"translation"), "{tf_dot_labels:?}");

    // 4. Completions inside variant body `{ ... }` and fsm body `{ ... }`
    let edit_src = r#"
module test::m5_comp;
component AiData { ticks: u32 = 0 }
fsm F for entity query(ai: &mut AiData) {
    @default A {
        
    },
    
}
"#;
    let comp_uri = "file:///m5_comp.kratu".to_string();
    let _ = lsp.upsert(comp_uri.clone(), edit_src.to_owned());
    let comp_doc = lsp.docs.get(&comp_uri).unwrap();
    let var_body_byte =
        edit_src.find("    @default A {\n        ").unwrap() + "    @default A {\n        ".len();
    let var_items = lsp.complete(comp_doc, var_body_byte).unwrap();
    let var_labels: Vec<_> = var_items
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        var_labels.contains(&"on_enter")
            && var_labels.contains(&"tick")
            && var_labels.contains(&"on_exit"),
        "expected hook keywords inside variant body, got {var_labels:?}"
    );

    let fsm_body_byte = edit_src.find("    },\n    ").unwrap() + "    },\n    ".len();
    let fsm_items = lsp.complete(comp_doc, fsm_body_byte).unwrap();
    let fsm_labels: Vec<_> = fsm_items
        .iter()
        .filter_map(|v| v["label"].as_str())
        .collect();
    assert!(
        fsm_labels.contains(&"transition"),
        "expected transition keyword inside fsm body, got {fsm_labels:?}"
    );

    // 5. Negative diagnostics: unknown hook (E0002) and duplicate hook (E0303) + mutating &T (E0302)
    let bad_parse_src = r#"
module test::m5_lsp_bad_parse;
component A { x: u32 = 0 }
fsm Bad for entity query(a: &A) {
    @default S {
        on_update |c| {}
    },
}
schedule FixedUpdate { Bad }
"#;
    let bad_parse_diags = lsp.upsert(
        "file:///m5_bad_parse.kratu".into(),
        bad_parse_src.to_owned(),
    );
    let parse_codes: Vec<_> = bad_parse_diags
        .iter()
        .filter_map(|d| d.get("code").and_then(|c| c.as_str()))
        .collect();
    assert!(
        parse_codes.contains(&"E0002"),
        "expected E0002 in {parse_codes:?}"
    );

    let bad_sema_src = r#"
module test::m5_lsp_bad_sema;
component A { x: u32 = 0 }
fsm Bad for entity query(a: &A) {
    @default S {
        tick |c| { c.a.x = 1_u32; }
        tick |c| {}
    },
}
schedule FixedUpdate { Bad }
"#;
    let bad_sema_diags = lsp.upsert("file:///m5_bad_sema.kratu".into(), bad_sema_src.to_owned());
    let codes: Vec<_> = bad_sema_diags
        .iter()
        .filter_map(|d| d.get("code").and_then(|c| c.as_str()))
        .collect();
    assert!(codes.contains(&"E0302"), "expected E0302 in {codes:?}");
    assert!(codes.contains(&"E0303"), "expected E0303 in {codes:?}");
}

#[test]
fn m5_iter2_lsp_field_hover_broken_sys_fn_and_unreached_hook_literals() {
    let mut lsp = crate::LspState::new();
    let valid_src = r#"
module test::m5_iter2_lsp;
use kalpa::prelude;

component Comp { v: i32 = 0, tick: u32 = 1, on_enter: bool = false }

fn on_enter() -> u32 {
    1_u32
}

sys tick(time: &FrameTime) {
    let bidir = 7;
    let _u: u32 = bidir + on_enter();
    let _ = time.dt;
}

fsm Machine for entity query(c: &mut Comp) {
    @default A {
        tick |(c)| {
            c.v += 1;
        }
    },
    Unreached {
        on_enter |(c)| {
            let enter_float = 2.5_f64;
            let enter_str = "hi";
            let _ = (enter_float, enter_str, c.v);
        }
        on_exit |(c)| {
            let unreached_bool = true;
            let unreached_int = 7_u32;
            let unreached_default = 5;
            if unreached_bool {
                c.v += (unreached_int as i32) + unreached_default;
            }
        }
    },
}

sys setup {
    spawn { Machine::A, Comp { tick: 2_u32 } };
}

schedule Startup { setup }
schedule FixedUpdate { Machine, tick }
"#;
    let uri = "file:///m5_iter2_valid.kratu".to_string();
    let diags = lsp.upsert(uri.clone(), valid_src.to_owned());
    assert!(diags.is_empty(), "expected 0 diagnostics, got {diags:?}");
    let doc = lsp.docs.get(&uri).unwrap();

    // 1. Hovering `Comp.tick` and `Comp.on_enter` in `component Comp { ... }` and struct lit `Comp { tick: 2_u32 }`
    let comp_tick_pos = valid_src.find("tick: u32 = 1").unwrap() + 1;
    let comp_tick_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(valid_src, comp_tick_pos).unwrap(),
        comp_tick_pos,
    )
    .expect("hover on Comp.tick field decl");
    assert!(
        comp_tick_md.contains("Comp.tick: u32")
            && !comp_tick_md.contains("FSM Per-Tick State Hook")
            && !comp_tick_md.contains("User ECS System"),
        "Comp.tick must render field card, got:\n{comp_tick_md}"
    );

    let comp_enter_pos = valid_src.find("on_enter: bool = false").unwrap() + 1;
    let comp_enter_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(valid_src, comp_enter_pos).unwrap(),
        comp_enter_pos,
    )
    .expect("hover on Comp.on_enter field decl");
    assert!(
        comp_enter_md.contains("Comp.on_enter: bool")
            && !comp_enter_md.contains("FSM State Entry Hook")
            && !comp_enter_md.contains("User Helper Function"),
        "Comp.on_enter must render field card, got:\n{comp_enter_md}"
    );

    let lit_tick_pos = valid_src.find("tick: 2_u32").unwrap() + 1;
    let lit_tick_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(valid_src, lit_tick_pos).unwrap(),
        lit_tick_pos,
    )
    .expect("hover on Comp { tick: 2_u32 }");
    assert!(
        lit_tick_md.contains("Comp.tick: u32")
            && !lit_tick_md.contains("User ECS System")
            && !lit_tick_md.contains("FSM Per-Tick State Hook"),
        "struct literal field `tick` must render field card, got:\n{lit_tick_md}"
    );

    // 2. Top-level `fn on_enter` and `sys tick` still resolve properly.
    let fn_enter_pos = valid_src.find("fn on_enter()").unwrap() + 4;
    let fn_enter_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(valid_src, fn_enter_pos).unwrap(),
        fn_enter_pos,
    )
    .expect("hover on fn on_enter");
    assert!(
        fn_enter_md.contains("User Helper Function") && fn_enter_md.contains("on_enter"),
        "{fn_enter_md}"
    );

    // 3. Literal-bound locals inside unreached `on_enter` and `on_exit` hooks resolve exact types.
    for (needle, expected) in [
        ("if unreached_bool {", "unreached_bool: bool"),
        ("unreached_int as i32", "unreached_int: u32"),
        ("+ unreached_default;", "unreached_default: i32"),
        ("(enter_float, enter_str", "enter_float: f64"),
        ("enter_str, c.v)", "enter_str: InlineStr<4>"),
        ("= bidir + ", "bidir: u32"),
    ] {
        let off = if needle.starts_with("if ") {
            3
        } else if needle.starts_with("+ ") || needle.starts_with("= ") {
            2
        } else if needle.starts_with('(') {
            1
        } else {
            0
        };
        let pos = valid_src.find(needle).expect(needle) + off;
        let md = crate::hover_md(
            lsp.active_schema(),
            doc,
            &hover_token(valid_src, pos).unwrap(),
            pos,
        )
        .unwrap_or_else(|| panic!("missing hover for `{needle}`"));
        assert!(
            md.contains(expected),
            "{needle} -> expected `{expected}`, got:\n{md}"
        );
    }

    // 4. Broken buffer (`doc.mir == None`): `sys tick` and `fn on_enter` MUST NOT return FSM hook cards,
    //    and `component Comp { tick: u32 = 1, on_enter: bool = false }` must return field cards.
    let broken_src = r#"
module test::m5_iter2_broken;
component Comp { v: i32 = 0, tick: u32 = 1, on_enter: bool = false }
fn on_enter() { broken.
sys tick(time: &FrameTime) { broken.
"#;
    let broken_uri = "file:///m5_iter2_broken.kratu".to_string();
    let _ = lsp.upsert(broken_uri.clone(), broken_src.to_owned());
    let broken_doc = lsp.docs.get(&broken_uri).unwrap();
    assert!(broken_doc.mir.is_none());

    let br_fn_pos = broken_src.find("fn on_enter()").unwrap() + 4;
    if let Some(md) = crate::hover_md(
        lsp.active_schema(),
        broken_doc,
        &hover_token(broken_src, br_fn_pos).unwrap(),
        br_fn_pos,
    ) {
        assert!(
            !md.contains("FSM State Entry Hook"),
            "broken fn on_enter leaked FSM hook card:\n{md}"
        );
    }

    let br_sys_pos = broken_src.find("sys tick(").unwrap() + 5;
    if let Some(md) = crate::hover_md(
        lsp.active_schema(),
        broken_doc,
        &hover_token(broken_src, br_sys_pos).unwrap(),
        br_sys_pos,
    ) {
        assert!(
            !md.contains("FSM Per-Tick State Hook"),
            "broken sys tick leaked FSM hook card:\n{md}"
        );
    }

    let br_comp_tick = broken_src.find("tick: u32 = 1").unwrap() + 1;
    let br_comp_md = crate::hover_md(
        lsp.active_schema(),
        broken_doc,
        &hover_token(broken_src, br_comp_tick).unwrap(),
        br_comp_tick,
    )
    .expect("broken Comp.tick hover");
    assert!(
        br_comp_md.contains("Comp.tick: u32") && !br_comp_md.contains("FSM Per-Tick State Hook"),
        "{br_comp_md}"
    );
}

#[test]
fn manifest_discovery_mtime_cache_and_fallback() {
    use std::fs;
    use std::thread;
    use std::time::Duration;

    use kratu::mir::{
        DisabledFeatureSymbol, ExternParamMode, HostFieldSchema, HostFnSig, HostItemKind,
        HostTypeSchema, MirType,
    };

    let tmp_root = std::env::temp_dir().join(format!("kratu_lsp_manifest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let scripts_dir = tmp_root.join("assets/scripts");
    fs::create_dir_all(&scripts_dir).unwrap();
    let script_path = scripts_dir.join("demo.kratu");
    let script_uri = format!("file://{}", script_path.display());

    // 1. Missing manifest falls back cleanly to cached_host_schema() with 0 manifest loads.
    let mut lsp = crate::LspState::new();
    let diags = lsp.upsert(
        script_uri.clone(),
        "module demo::test;\nextern component Transform;\nsys s { query(tf: &Transform).count(); }\nschedule Update { s }\n".into(),
    );
    assert!(diags.is_empty(), "{diags:#?}");
    assert_eq!(lsp.manifest_load_count(), 0);

    // 2. Writing `.kalpa/schema_manifest.json` is discovered on didOpen/didSave, then cached by mtime on didChange.
    let kalpa_dir = tmp_root.join(".kalpa");
    fs::create_dir_all(&kalpa_dir).unwrap();
    let manifest_path = kalpa_dir.join("schema_manifest.json");

    let mut schema = default_host_schema();
    schema.components.push(HostTypeSchema {
        name: "BodyCollider".into(),
        kind: HostItemKind::Component,
        schema_hash: 0x1234,
        size: 16,
        align: 4,
        readonly: false,
        fields: vec![HostFieldSchema {
            name: "radius".into(),
            ty: MirType::F32,
            offset: 0,
            size: 4,
            align: 4,
            readonly: false,
        }],
        default_bytes: vec![0; 16],
        ..HostTypeSchema::default()
    });
    schema.resources.push(HostTypeSchema {
        name: "SpatialWorld".into(),
        kind: HostItemKind::OpaqueResource,
        size: 0,
        align: 1,
        readonly: true,
        rust_import_path: "avian3d::spatial_query::SpatialQuery".into(),
        required_feature: Some("kalpa/avian3d".into()),
        ..HostTypeSchema::default()
    });
    schema.extern_fns.push(HostFnSig {
        path: "avian::raycast".into(),
        symbol: "kalpa_avian_raycast".into(),
        params: vec![
            MirType::OpaqueResource("SpatialWorld".into()),
            MirType::Vec3,
            MirType::Vec3,
            MirType::F32,
        ],
        param_modes: vec![
            ExternParamMode::Ref,
            ExternParamMode::Value,
            ExternParamMode::Value,
            ExternParamMode::Value,
        ],
        ret: MirType::F32,
        ..HostFnSig::default()
    });
    schema.disabled_catalog.push(DisabledFeatureSymbol {
        canonical_name: "SpriteParams".into(),
        kind: HostItemKind::Component,
        required_feature: "kalpa/bevy_sprite".into(),
    });
    fs::write(&manifest_path, schema.to_manifest_json().unwrap()).unwrap();

    let src = "module demo::test;\nextern component BodyCollider;\nsys s { query(b: &BodyCollider).count(); }\nschedule Update { s }\n";
    let did_open_params = json!({
        "textDocument": { "uri": script_uri, "languageId": "kratu", "version": 1, "text": src }
    });
    let pub_open = lsp
        .handle_notification("textDocument/didOpen", &did_open_params)
        .unwrap();
    assert_eq!(pub_open["diagnostics"].as_array().unwrap().len(), 0);
    assert_eq!(lsp.manifest_load_count(), 1);
    assert!(
        lsp.active_schema()
            .components
            .iter()
            .any(|c| c.name == "BodyCollider")
    );

    // didChange with unchanged mtime must NOT re-parse JSON.
    for v in 2..=6 {
        let chg_params = json!({
            "textDocument": { "uri": script_uri, "version": v },
            "contentChanges": [{ "text": src }]
        });
        let pub_chg = lsp
            .handle_notification("textDocument/didChange", &chg_params)
            .unwrap();
        assert_eq!(pub_chg["diagnostics"].as_array().unwrap().len(), 0);
    }
    assert_eq!(
        lsp.manifest_load_count(),
        1,
        "didChange must hit mtime cache"
    );

    // Touching manifest with a newer mtime triggers reload once.
    thread::sleep(Duration::from_millis(20));
    fs::write(&manifest_path, schema.to_manifest_json().unwrap()).unwrap();
    let chg_params = json!({
        "textDocument": { "uri": script_uri, "version": 7 },
        "contentChanges": [{ "text": src }]
    });
    let _ = lsp
        .handle_notification("textDocument/didChange", &chg_params)
        .unwrap();
    assert_eq!(
        lsp.manifest_load_count(),
        2,
        "updated mtime should reload manifest"
    );

    // Hovering opaque resource & disabled symbol renders expected cards.
    let doc = lsp.docs.get(&script_uri).unwrap();
    let opaque_src = "module demo;\nlet x = SpatialWorld;";
    let mut osp = crate::LspState::new();
    let _ = osp.handle_notification("textDocument/didOpen", &json!({
        "textDocument": { "uri": script_uri, "languageId": "kratu", "version": 1, "text": opaque_src }
    }));
    let odoc = osp.docs.get(&script_uri).unwrap();
    let sw_pos = opaque_src.find("SpatialWorld").unwrap() + 2;
    let sw_md = crate::hover_md(
        osp.active_schema(),
        odoc,
        &hover_token(opaque_src, sw_pos).unwrap(),
        sw_pos,
    )
    .expect("opaque resource hover");
    assert!(
        sw_md.contains("extern opaque resource SpatialWorld"),
        "{sw_md}"
    );
    assert!(sw_md.contains("kalpa/avian3d"), "{sw_md}");

    // E0101 diagnostic for disabled_catalog symbol includes feature quick-hint.
    let bad_src = "module demo::disabled;\nextern component SpriteParams;\nsys s {}\n";
    let bad_open = osp
        .handle_notification(
            "textDocument/didOpen",
            &json!({
                "textDocument": { "uri": script_uri, "languageId": "kratu", "version": 2, "text": bad_src }
            }),
        )
        .unwrap();
    let bad_diags = bad_open["diagnostics"].as_array().unwrap();
    assert!(!bad_diags.is_empty());
    let msg = bad_diags[0]["message"].as_str().unwrap();
    assert!(
        msg.contains("kalpa/bevy_sprite"),
        "expected disabled-feature hint in: {msg}"
    );

    // Hovering disabled symbol directly also returns a quick-hint card.
    let sp_pos = bad_src.find("SpriteParams").unwrap() + 2;
    let sp_doc = osp.docs.get(&script_uri).unwrap();
    let sp_md = crate::hover_md(
        osp.active_schema(),
        sp_doc,
        &hover_token(bad_src, sp_pos).unwrap(),
        sp_pos,
    )
    .expect("disabled symbol hover");
    assert!(sp_md.contains("kalpa/bevy_sprite"), "{sp_md}");
    assert!(
        sp_md.contains("kalpa = { features = [\"bevy_sprite\"] }"),
        "expected stripped feature flag snippet, got: {sp_md}"
    );
    assert!(
        !sp_md.contains("features = [\"kalpa/"),
        "feature snippet must not duplicate kalpa/ prefix: {sp_md}"
    );
    let _ = doc;

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn layout_sidecar_roundtrip_and_missing() {
    use crate::layout_sidecar::{
        ModuleLayoutSidecar, NodeLayout, read_layout_sidecar, sidecar_path_for_module,
        write_layout_sidecar,
    };

    let tmp_root = std::env::temp_dir().join(format!("kratu_lsp_sidecar_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    let mod_path = tmp_root.join("01_ecs_queries.kratu");
    let sidecar_path = sidecar_path_for_module(&mod_path);
    assert_eq!(sidecar_path, tmp_root.join("01_ecs_queries.kratu.layout"));
    assert_eq!(read_layout_sidecar(&sidecar_path).unwrap(), None);

    let mut sidecar = ModuleLayoutSidecar::new();
    sidecar.set_pos("spawn_ecs_demo", [40.0, 120.0]);
    sidecar.nodes.insert(
        "step_movers".into(),
        NodeLayout {
            pos: [320.0, 120.0],
            collapsed: Some(false),
            group: Some("motion".into()),
        },
    );
    write_layout_sidecar(&sidecar_path, &sidecar).unwrap();
    let reloaded = read_layout_sidecar(&sidecar_path)
        .unwrap()
        .expect("sidecar present");
    assert_eq!(reloaded, sidecar);
    assert_eq!(reloaded.get_pos("spawn_ecs_demo"), Some([40.0, 120.0]));

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn tagged_enum_and_tagged_fsm_hover_cards() {
    use kratu::mir::{MirComponent, MirEnumVariant, MirField, MirModule, MirType};

    let tagged_variants = vec![
        MirEnumVariant {
            name: "Idle".into(),
            discriminant: 0,
            payload_offset: 0,
            fields: vec![],
        },
        MirEnumVariant {
            name: "Attack".into(),
            discriminant: 1,
            payload_offset: 4,
            fields: vec![MirField {
                name: "remaining".into(),
                ty: MirType::F32,
                offset: 4,
                size: 4,
                align: 4,
                type_hash: MirType::F32.type_hash(),
                type_tag: 10,
                is_padding: false,
            }],
        },
    ];
    let mut mir = MirModule::default();
    mir.enums.push(MirType::TaggedEnum {
        name: "Shape".into(),
        size: 8,
        align: 4,
        variants: tagged_variants.clone(),
    });
    mir.components.push(MirComponent {
        name: "RaiderAi".into(),
        is_extern: false,
        size: 8,
        align: 4,
        flags: 0,
        schema_hash: 0xdeadbeef,
        fields: vec![],
        default_bytes: vec![0; 8],
        required_comps: vec![],
        enum_variants: None,
        tagged_variants: Some(tagged_variants),
        immutable: false,
    });

    let mut lsp = crate::LspState::new();
    let uri = "file:///tagged_hover.kratu".to_string();
    let src = "module demo::tagged;\nlet a = Shape;\nlet b = RaiderAi;\n";
    let _ = lsp.upsert(uri.clone(), src.into());
    lsp.docs.get_mut(&uri).unwrap().mir = Some(mir);

    let doc = lsp.docs.get(&uri).unwrap();
    let shape_pos = src.find("Shape").unwrap() + 1;
    let shape_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, shape_pos).unwrap(),
        shape_pos,
    )
    .expect("TaggedEnum hover");
    assert!(shape_md.contains("#[repr(C, u8)] enum Shape"), "{shape_md}");
    assert!(shape_md.contains("remaining: f32"), "{shape_md}");
    assert!(shape_md.contains("offset `4`"), "{shape_md}");

    let fsm_pos = src.find("RaiderAi").unwrap() + 1;
    let fsm_md = crate::hover_md(
        lsp.active_schema(),
        doc,
        &hover_token(src, fsm_pos).unwrap(),
        fsm_pos,
    )
    .expect("Tagged FSM hover");
    assert!(fsm_md.contains("#[repr(C, u8)] fsm RaiderAi"), "{fsm_md}");
    assert!(fsm_md.contains("remaining: f32"), "{fsm_md}");
}

#[test]
fn manifest_cache_handles_corruption_and_deletion_without_disk_thrash() {
    use std::fs;
    use std::thread;
    use std::time::Duration;

    let tmp_root = std::env::temp_dir().join(format!(
        "kratu_lsp_manifest_corrupt_delete_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let kalpa_dir = tmp_root.join(".kalpa");
    let scripts_dir = tmp_root.join("assets").join("scripts");
    fs::create_dir_all(&kalpa_dir).unwrap();
    fs::create_dir_all(&scripts_dir).unwrap();
    let script_path = scripts_dir.join("probe.kratu");
    let script_uri = format!("file://{}", script_path.display());
    let manifest_path = kalpa_dir.join("schema_manifest.json");

    let mut schema = crate::schema::cached_host_schema().clone();
    schema.components.push(kratu::mir::HostTypeSchema {
        name: "CustomCollider".into(),
        kind: kratu::mir::HostItemKind::Component,
        schema_hash: 0x1234,
        size: 16,
        align: 4,
        readonly: false,
        fields: vec![],
        default_bytes: vec![0; 16],
        ..kratu::mir::HostTypeSchema::default()
    });
    let valid_json = schema.to_manifest_json().unwrap();
    fs::write(&manifest_path, &valid_json).unwrap();

    let src = "module demo::corrupt;\nextern component CustomCollider;\nsys s { query(c: &CustomCollider).count(); }\nschedule Update { s }\n";
    let mut lsp = crate::LspState::new();
    let open = lsp
        .handle_notification(
            "textDocument/didOpen",
            &json!({
                "textDocument": { "uri": script_uri, "languageId": "kratu", "version": 1, "text": src }
            }),
        )
        .unwrap();
    assert_eq!(open["diagnostics"].as_array().unwrap().len(), 0);
    assert_eq!(lsp.manifest_load_count(), 1);
    assert_eq!(lsp.manifest_read_attempts(), 1);
    assert!(
        lsp.active_schema()
            .components
            .iter()
            .any(|c| c.name == "CustomCollider")
    );

    // Corrupt the manifest with a newer mtime: must retain LKG active_schema and advance mtime
    // so subsequent didChange keystrokes do NOT re-read/re-parse disk.
    thread::sleep(Duration::from_millis(25));
    fs::write(&manifest_path, "{ not valid json").unwrap();
    let _ = lsp
        .handle_notification(
            "textDocument/didChange",
            &json!({
                "textDocument": { "uri": script_uri, "version": 2 },
                "contentChanges": [{ "text": src }]
            }),
        )
        .unwrap();
    assert_eq!(lsp.manifest_load_count(), 1);
    assert_eq!(lsp.manifest_read_attempts(), 2);
    assert!(
        lsp.active_schema()
            .components
            .iter()
            .any(|c| c.name == "CustomCollider"),
        "corrupt manifest must retain LKG schema"
    );

    for v in 3..=7 {
        let _ = lsp
            .handle_notification(
                "textDocument/didChange",
                &json!({
                    "textDocument": { "uri": script_uri, "version": v },
                    "contentChanges": [{ "text": src }]
                }),
            )
            .unwrap();
    }
    assert_eq!(
        lsp.manifest_read_attempts(),
        2,
        "didChange after manifest corruption must hit mtime cache without re-reading disk"
    );

    // Restoring valid JSON with a newer mtime reloads cleanly.
    thread::sleep(Duration::from_millis(25));
    fs::write(&manifest_path, &valid_json).unwrap();
    let _ = lsp
        .handle_notification(
            "textDocument/didChange",
            &json!({
                "textDocument": { "uri": script_uri, "version": 8 },
                "contentChanges": [{ "text": src }]
            }),
        )
        .unwrap();
    assert_eq!(lsp.manifest_load_count(), 2);
    assert_eq!(lsp.manifest_read_attempts(), 3);

    // Deleting the manifest clears dir_probe_cache, resets to default_schema, and avoids disk thrash.
    fs::remove_file(&manifest_path).unwrap();
    let _ = lsp
        .handle_notification(
            "textDocument/didChange",
            &json!({
                "textDocument": { "uri": script_uri, "version": 9 },
                "contentChanges": [{ "text": src }]
            }),
        )
        .unwrap();
    assert!(
        !lsp.active_schema()
            .components
            .iter()
            .any(|c| c.name == "CustomCollider"),
        "deleted manifest must reset active_schema to default_schema"
    );
    let attempts_after_delete = lsp.manifest_read_attempts();
    for v in 10..=14 {
        let _ = lsp
            .handle_notification(
                "textDocument/didChange",
                &json!({
                    "textDocument": { "uri": script_uri, "version": v },
                    "contentChanges": [{ "text": src }]
                }),
            )
            .unwrap();
    }
    assert_eq!(
        lsp.manifest_read_attempts(),
        attempts_after_delete,
        "didChange after manifest deletion must not repeatedly attempt load_manifest"
    );

    // Corrupt manifest on initial load must fall back to default_schema and avoid re-reads on didChange.
    fs::write(&manifest_path, "{ broken initial").unwrap();
    let mut fresh = crate::LspState::new();
    let _ = fresh
        .handle_notification(
            "textDocument/didOpen",
            &json!({
                "textDocument": { "uri": script_uri, "languageId": "kratu", "version": 1, "text": src }
            }),
        )
        .unwrap();
    assert_eq!(fresh.manifest_load_count(), 0);
    assert_eq!(fresh.manifest_read_attempts(), 1);
    for v in 2..=5 {
        let _ = fresh
            .handle_notification(
                "textDocument/didChange",
                &json!({
                    "textDocument": { "uri": script_uri, "version": v },
                    "contentChanges": [{ "text": src }]
                }),
            )
            .unwrap();
    }
    assert_eq!(
        fresh.manifest_read_attempts(),
        1,
        "didChange on initially corrupt manifest must hit mtime cache"
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn host_structs_observe_and_stop_propagation_completions_and_hover() {
    let mut schema = crate::schema::cached_host_schema().clone();
    schema.structs.push(kratu::mir::HostTypeSchema {
        name: "UiVal".into(),
        kind: kratu::mir::HostItemKind::Struct,
        schema_hash: 0xABCD,
        size: 8,
        align: 4,
        readonly: false,
        fields: vec![
            kratu::mir::HostFieldSchema {
                name: "unit".into(),
                ty: kratu::mir::MirType::U8,
                offset: 0,
                size: 1,
                align: 1,
                readonly: false,
            },
            kratu::mir::HostFieldSchema {
                name: "value".into(),
                ty: kratu::mir::MirType::F32,
                offset: 4,
                size: 4,
                align: 4,
                readonly: false,
            },
        ],
        default_bytes: vec![0; 8],
        ..kratu::mir::HostTypeSchema::default()
    });
    schema.events.push(kratu::mir::HostTypeSchema {
        name: "UiActivate".into(),
        kind: kratu::mir::HostItemKind::EntityEvent,
        schema_hash: 0xEF01,
        size: 16,
        align: 8,
        readonly: false,
        fields: vec![],
        default_bytes: vec![0; 16],
        ..kratu::mir::HostTypeSchema::default()
    });

    let tmp_root = std::env::temp_dir().join(format!("kratu_lsp_ui_struct_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    let kalpa_dir = tmp_root.join(".kalpa");
    let scripts_dir = tmp_root.join("assets").join("scripts");
    std::fs::create_dir_all(&kalpa_dir).unwrap();
    std::fs::create_dir_all(&scripts_dir).unwrap();
    std::fs::write(
        kalpa_dir.join("schema_manifest.json"),
        schema.to_manifest_json().unwrap(),
    )
    .unwrap();
    let script_path = scripts_dir.join("ui_gallery.kratu");
    let uri = format!("file://{}", script_path.display());

    let mut lsp = crate::LspState::new();
    let src = "\
module demo::ui;
extern struct UiVal;
extern entity event UiActivate;
on on_btn(ev: UiActivate, target: Entity) {
    stop_propagation();
}
sys setup {
    let v = UiVal { unit: 1_u8, value: 12.0 };
    spawn { observe( ) };
}
";
    let _ = lsp.handle_notification(
        "textDocument/didOpen",
        &json!({
            "textDocument": { "uri": uri, "languageId": "kratu", "version": 1, "text": src }
        }),
    );

    // 1. Hover over `UiVal` surfaces host struct layout card.
    let ui_val_line = 7usize;
    let ui_val_char = src.lines().nth(ui_val_line).unwrap().find("UiVal").unwrap();
    let hover = lsp
        .handle_request(
            "textDocument/hover",
            &json!({
                "textDocument": { "uri": uri },
                "position": { "line": ui_val_line, "character": ui_val_char }
            }),
        )
        .unwrap();
    let hover_txt = hover["contents"]["value"].as_str().unwrap_or("");
    assert!(hover_txt.contains("extern struct UiVal"), "{hover_txt}");

    // 2. Completion inside `observe(...)` suggests `on_btn`.
    let obs_line = 8usize;
    let obs_char = src.lines().nth(obs_line).unwrap().find("observe(").unwrap() + "observe(".len();
    let obs_comp = lsp
        .handle_request(
            "textDocument/completion",
            &json!({
                "textDocument": { "uri": uri },
                "position": { "line": obs_line, "character": obs_char }
            }),
        )
        .unwrap();
    let items = obs_comp.as_array().unwrap();
    assert!(items.iter().any(|it| it["label"] == "on_btn"), "{obs_comp}");

    // 3. General completion includes `UiVal`, `observe`, and `stop_propagation`.
    let gen_comp = lsp
        .handle_request(
            "textDocument/completion",
            &json!({
                "textDocument": { "uri": uri },
                "position": { "line": obs_line, "character": 4 }
            }),
        )
        .unwrap();
    let g_items = gen_comp.as_array().unwrap();
    for expected in ["UiVal", "observe", "stop_propagation"] {
        assert!(g_items.iter().any(|it| it["label"] == expected), "missing {expected}");
    }
    let _ = std::fs::remove_dir_all(&tmp_root);
}
