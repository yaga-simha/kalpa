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
    for attr in ["meta", "default", "sparse", "no_pad", "par"] {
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
        !crate::docs::host_type_extra("LightParams")
            .unwrap()
            .0
            .contains("Spot")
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
    });
    let cached = crate::cached_general_static_completions(&custom_schema);
    assert!(cached.iter().any(|v| v["label"] == "CustomCompXYZ"));

    // System-scoped hover resolves `t` to R2 in `second`, not R1 from `first`.
    let mut lsp = crate::LspState::new();
    lsp.upsert("file:///scoped.kratu".into(), src.to_owned());
    let doc = lsp.docs.get("file:///scoped.kratu").unwrap();
    let byte = src.find("t.b").unwrap();
    let tok = hover_token(src, byte).unwrap();
    let md = crate::hover_md(lsp.schema, doc, &tok, byte).unwrap();
    assert!(md.contains("R2"), "expected R2 hover, got:\n{md}");
    assert!(!md.contains("R1"), "leaked R1 into second():\n{md}");
}
