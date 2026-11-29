#![forbid(unsafe_code)]
//! Lightweight synchronous Language Server (`kratu-lsp`) for Zed.
//!
//! # Intent
//! Provide responsive, zero-bloat IDE intelligence for `.kratu` scripts—live diagnostics,
//! rich Markdown hover tooltips, contextual completions, go-to-definition, and document
//! symbols—using only synchronous `lsp-server` + `kratu` frontend analysis.
//!
//! # How It Delivers
//! 1. The `kratu-lsp` binary opens a stdio `lsp_server::Connection` and delegates to
//!    [`run_server`].
//! 2. [`run_server`] advertises LSP capabilities (`textDocumentSync`, `hoverProvider`,
//!    `definitionProvider`, `documentSymbolProvider`, and `.` / `:` completion triggers) and
//!    loops synchronously over incoming JSON-RPC requests and notifications.
//! 3. [`LspState::upsert`] parses and type-checks each updated buffer via `kratu::parse` and
//!    `kratu::sema::analyze_with_warnings` against [`schema::default_host_schema`], retaining
//!    the last valid `MirModule` if the current edit introduces errors.
//! 4. Request handlers ([`LspState::handle_request`], `LspState::complete`, `hover_md`) combine
//!    the analyzed `MirModule`, lazy CST/token scan (`scan_decls`), and `docs` cards to render
//!    rich responses without ever launching Cranelift JIT or Bevy.
//!
//! # Constraints & Order of Operations
//! - **Zero heavy dependencies:** Enforces `#![forbid(unsafe_code)]` with zero `bevy*`,
//!   `tokio`, or `salsa` dependencies (`crates/kratu_lsp/GEMINI.md`).
//! - **UTF-8 vs. UTF-16 positions:** `kratu` spans use UTF-8 byte offsets, whereas LSP uses
//!   0-based UTF-16 `(line, character)` positions; `byte_to_position`, `span_to_range`, and
//!   `position_to_byte` translate cleanly between the two.
//! - **Last-known-good MIR fallback:** On semantic errors, [`LspState::upsert`] keeps the
//!   previous `MirModule` so field/binding hover and completions remain helpful while typing.
//!
//! # Outcomes
//! Sub-millisecond `didChange` diagnostic turnaround and self-documenting `.kratu` editing in
//! Zed without runtime IPC or debugger coupling.
//!
//! # Examples
//!
//! ```rust,ignore
//! let (conn, io) = lsp_server::Connection::stdio();
//! kratu_lsp::run_server(&conn)?;
//! io.join()?;
//! ```

/// Rich hover cards and idiomatic `.kratu` examples for language constructs and host types.
mod docs;
/// Static built-in Kalpa [`HostSchema`] mirror (zero Bevy/runtime dependencies).
pub mod schema;
#[cfg(test)]
mod tests;

use docs::{
    attr_doc, builtin_symbol_doc, contextual_keyword_doc, fmt_card, hard_keyword_doc,
    host_type_extra, macro_doc, method_doc,
};
use kratu::{Severity, mir::*};
use lsp_server::{Connection, Message, Notification, Response};
use lsp_types::{CompletionItemKind as K, Position};
use schema::cached_host_schema;
use serde_json::{Value, json};
use std::{
    cell::OnceCell,
    collections::{HashMap, HashSet},
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

/// Runs the synchronous LSP message loop over `conn` until a `shutdown` request arrives.
///
/// # Intent
/// Decouples protocol execution from process stdio so both the `kratu-lsp` binary and in-memory
/// integration tests (`Connection::memory`) share the exact same server loop.
///
/// # How It Delivers
/// Performs the `initialize` handshake advertising full-document sync (`1`), hover, definition,
/// document symbols, and `.`/`:` completion triggers, then dispatches requests
/// ([`LspState::handle_request`]) and notifications ([`LspState::handle_notification`] ->
/// `textDocument/publishDiagnostics`) sequentially.
///
/// # Constraints & Order of Operations
/// Must call `conn.initialize` before reading `conn.receiver`, and stop cleanly when
/// `conn.handle_shutdown` returns `true`.
pub fn run_server(conn: &Connection) -> Result<(), Box<dyn std::error::Error>> {
    let caps = json!({
        "textDocumentSync": 1,
        "hoverProvider": true,
        "definitionProvider": true,
        "documentSymbolProvider": true,
        "completionProvider": {"triggerCharacters": [".", ":"]}
    });
    let _ = conn.initialize(caps)?;
    let mut state = LspState::new();
    for msg in &conn.receiver {
        let out = match msg {
            Message::Request(r) if conn.handle_shutdown(&r)? => break,
            Message::Request(r) => {
                let v = state
                    .handle_request(&r.method, &r.params)
                    .unwrap_or(Value::Null);
                Message::Response(Response::new_ok(r.id, v))
            }
            Message::Notification(n) => match state.handle_notification(&n.method, &n.params) {
                Some(p) => Notification::new("textDocument/publishDiagnostics".into(), p).into(),
                None => continue,
            },
            Message::Response(_) => continue,
        };
        conn.sender.send(out)?;
    }
    Ok(())
}

/// UTF-8 byte span inside a source document.
type ByteSpan = Range<usize>;

/// A top-level Kratu declaration extracted directly from buffer text by [`scan_decls`].
///
/// # Intent
/// Provides document symbols, go-to-definition targets, `Enum::Variant` completions, and
/// leading `///` doc comments even when semantic analysis has errors mid-edit.
struct Decl {
    /// Declaration keyword (`"component"`, `"sys"`, `"state"`, `"entity event"`, etc.).
    kind: &'static str,
    /// Numeric `lsp_types::SymbolKind` discriminant for `textDocument/documentSymbol`.
    symbol_kind: u8,
    /// Declared identifier name.
    name: String,
    /// UTF-8 byte span of the identifier itself (`selectionRange`).
    name_span: ByteSpan,
    /// UTF-8 byte span from leading `@` attribute through the closing `}` or `;` (`range`).
    full_span: ByteSpan,
    /// Variant names and `@default` markers for `state`, `substate`, `fsm`, and `enum` items.
    variants: Vec<(String, bool)>,
    /// Extracted leading `///` / `//` / `/* ... */` documentation comment, if present.
    doc: Option<String>,
}

/// Cached per-URI document buffer, line-start index, latest valid MIR, declaration table, and
/// lazily serialized `documentSymbol` JSON payload.
struct DocumentState {
    text: String,
    line_starts: Vec<usize>,
    mir: Option<MirModule>,
    decls: Vec<Decl>,
    symbols_json: OnceCell<Value>,
}
impl DocumentState {
    /// Returns the top-level declarations cached during [`LspState::upsert`].
    fn decls(&self) -> &[Decl] {
        &self.decls
    }
    /// Returns the cached LSP `documentSymbol` JSON array, building it once from [`Self::decls`].
    fn symbols_value(&self) -> &Value {
        self.symbols_json.get_or_init(|| {
            let mut items = Vec::with_capacity(self.decls.len());
            for d in &self.decls {
                items.push(json!({
                    "name": d.name,
                    "detail": d.kind,
                    "kind": d.symbol_kind,
                    "range": span_to_range(&self.line_starts, &self.text, &d.full_span),
                    "selectionRange": span_to_range(&self.line_starts, &self.text, &d.name_span),
                }));
            }
            Value::Array(items)
        })
    }
    /// Looks up the extracted user doc comment attached to declaration `name`, if any.
    fn user_doc(&self, name: &str) -> Option<&str> {
        self.decls()
            .iter()
            .find(|d| d.name == name)
            .and_then(|d| d.doc.as_deref())
    }
}

/// Formats an argument list inside a fenced ```` ```kratu ```` Markdown block for hover cards.
macro_rules! md {
    ($($t:tt)*) => { format!("```kratu\n{}\n```", format_args!($($t)*)) };
}

/// Converts a UTF-8 `byte` offset into a 0-based LSP UTF-16 `Position` using line offsets `line_starts`.
///
/// # Constraints & Order of Operations
/// Clamps `byte` down to a valid UTF-8 `char` boundary via `str::floor_char_boundary` so
/// diagnostic spans never panic on multi-byte characters.
fn byte_to_position(line_starts: &[usize], text: &str, byte: usize) -> Position {
    let b = text.floor_char_boundary(byte);
    let ln = line_starts.partition_point(|&s| s <= b).saturating_sub(1);
    Position::new(
        ln as u32,
        text[line_starts[ln]..b].encode_utf16().count() as u32,
    )
}

/// Converts a UTF-8 byte span `span` into an LSP JSON `{ "start": ..., "end": ... }` range.
fn span_to_range(line_starts: &[usize], text: &str, span: &ByteSpan) -> Value {
    json!({
        "start": byte_to_position(line_starts, text, span.start),
        "end": byte_to_position(line_starts, text, span.end.max(span.start))
    })
}

/// Converts a 0-based LSP UTF-16 `Position` back into a UTF-8 byte offset within `text`.
///
/// # Constraints & Order of Operations
/// Clamps out-of-range line numbers and column offsets to the end of the target line (excluding
/// trailing `\n` / `\r`).
fn position_to_byte(line_starts: &[usize], text: &str, pos: Position) -> usize {
    let ln = (pos.line as usize).min(line_starts.len().saturating_sub(1));
    let line_end = line_starts.get(ln + 1).copied().unwrap_or(text.len());
    let sl = text[line_starts[ln]..line_end].trim_end_matches(['\n', '\r']);
    let mut utf16_col = 0u32;
    for (i, ch) in sl.char_indices() {
        if utf16_col >= pos.character {
            return line_starts[ln] + i;
        }
        utf16_col += ch.len_utf16() as u32;
    }
    line_starts[ln] + sl.len()
}

/// Mutable server state holding the shared [`HostSchema`] and open per-URI [`DocumentState`] entries.
pub struct LspState {
    schema: &'static HostSchema,
    docs: HashMap<String, DocumentState>,
}

impl Default for LspState {
    fn default() -> Self {
        Self::new()
    }
}

impl LspState {
    /// Initializes server state with [`cached_host_schema`] and an empty open-document map.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn new() -> Self {
        Self {
            schema: cached_host_schema(),
            docs: HashMap::new(),
        }
    }

    /// Returns the number of currently tracked open documents.
    pub fn open_doc_count(&self) -> usize {
        self.docs.len()
    }

    /// Returns `true` if `uri` is currently open in server state.
    pub fn has_doc(&self, uri: &str) -> bool {
        self.docs.contains_key(uri)
    }

    /// Returns `true` if `uri` currently retains a valid analyzed [`MirModule`].
    pub fn has_valid_mir(&self, uri: &str) -> bool {
        self.docs.get(uri).is_some_and(|d| d.mir.is_some())
    }

    /// Re-parses and semantically analyzes `text` for `uri`, returning LSP diagnostics JSON.
    ///
    /// # How It Delivers
    /// Builds a line-start offset index, runs `kratu::parse` + `kratu::sema::analyze_with_warnings`,
    /// scans and caches declaration spans via [`scan_decls`], preserves the prior `MirModule` if
    /// semantic analysis returns `Err`, and stores the updated [`DocumentState`].
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn upsert(&mut self, uri: String, text: String) -> Vec<Value> {
        let mut line_starts = Vec::with_capacity(text.len() / 32 + 8);
        line_starts.push(0);
        for (i, b) in text.as_bytes().iter().enumerate() {
            if *b == b'\n' {
                line_starts.push(i + 1);
            }
        }
        let parsed = kratu::parse(&text);
        let prev = self.docs.get_mut(&uri).and_then(|d| d.mir.take());
        let (mir, raw) = match kratu::sema::analyze_with_warnings(&parsed, self.schema) {
            Ok((m, w)) => {
                let mut diags = parsed.diagnostics;
                if !w.is_empty() {
                    diags.extend(w);
                }
                (Some(m), diags)
            }
            Err(e) => (prev, e),
        };
        let diags = if raw.is_empty() {
            Vec::new()
        } else {
            raw.iter()
                .map(|d| diagnostic_to_json(&uri, &line_starts, &text, d))
                .collect()
        };
        let decls = scan_decls(&text);
        self.docs.insert(
            uri,
            DocumentState {
                text,
                line_starts,
                mir,
                decls,
                symbols_json: OnceCell::new(),
            },
        );
        diags
    }

    /// Handles `textDocument/{didOpen, didChange, didSave, didClose}` notifications.
    ///
    /// # Outcomes
    /// Returns `Some(PublishDiagnosticsParams JSON)` to publish updated diagnostics (or clears
    /// diagnostics on `didClose`), or `None` for unhandled notifications or malformed params.
    pub fn handle_notification(&mut self, method: &str, params: &Value) -> Option<Value> {
        let uri = params["textDocument"]["uri"].as_str()?;
        let text = match method.strip_prefix("textDocument/")? {
            "didClose" => {
                self.docs.remove(uri);
                return Some(json!({"uri": uri, "diagnostics": []}));
            }
            "didOpen" => params["textDocument"]["text"].as_str()?.into(),
            "didChange" => {
                let changes = params["contentChanges"].as_array()?;
                changes.last()?["text"].as_str()?.into()
            }
            "didSave" => {
                let cached = self.docs.get(uri).map(|d| d.text.clone());
                params["text"].as_str().map(str::to_owned).or(cached)?
            }
            _ => return None,
        };
        Some(json!({"uri": uri, "diagnostics": self.upsert(uri.into(), text)}))
    }

    /// Handles `textDocument/{documentSymbol, completion, hover, definition}` requests.
    ///
    /// Returns `None` (mapped to JSON `null` by [`run_server`]) when the method is unknown,
    /// parameters are malformed, the URI is not open, or no target symbol exists.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn handle_request(&self, method: &str, params: &Value) -> Option<Value> {
        let method = method.strip_prefix("textDocument/")?;
        let uri = params["textDocument"]["uri"].as_str()?;
        let doc = self.docs.get(uri)?;
        if method == "documentSymbol" {
            return Some(document_symbols_value(doc));
        }
        let pos_val = &params["position"];
        let pos = Position::new(
            u32::try_from(pos_val["line"].as_u64()?).ok()?,
            u32::try_from(pos_val["character"].as_u64()?).ok()?,
        );
        let byte = position_to_byte(&doc.line_starts, &doc.text, pos);
        if method == "completion" {
            return Some(Value::Array(self.complete(doc, byte)?));
        }
        let tok = hover_token(&doc.text, byte)?;
        if method == "hover" {
            let v = hover_md(self.schema, doc, &tok, byte)?;
            return Some(json!({"contents": {"kind": "markdown", "value": v}}));
        }
        if method == "definition" {
            return definition_value(uri, doc, &tok);
        }
        None
    }

    /// Produces context-aware completion items at `byte` inside `doc`.
    ///
    /// # How It Delivers
    /// - After `.`: suggests member fields/methods for resolved query row bindings (`c.tf.`),
    ///   row accessors (`c.`), or resource parameters (`input.`), falling back to fluent query
    ///   methods and terminal sinks (`FLUENT_METHODS`).
    /// - After `::`: suggests variants for `Key`, `MouseButton`, `debug`, `math`, vector/matrix
    ///   constants, or any local `state`/`substate`/`fsm`/`enum` found in `doc.decls()`.
    /// - Otherwise: suggests host types, extern fns, user declarations, local bindings/params,
    ///   intrinsics, built-ins, and language keywords.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn complete(&self, doc: &DocumentState, byte: usize) -> Option<Vec<Value>> {
        let before_cursor = doc.text.get(..byte)?;
        let before_ident = before_cursor.trim_end_matches(is_ident_char);
        let mut out = Vec::new();
        if let Some(rest) = before_ident.strip_suffix('.') {
            let receiver = tail_id(rest);
            if !receiver.is_empty() {
                self.push_dot_member_completions(&mut out, doc, byte, rest, receiver);
            }
            if out.is_empty() {
                out.extend(cached_fluent_completions().iter().cloned());
            }
        } else if let Some(rest) = before_ident.strip_suffix("::") {
            match tail_id(rest) {
                "Key" => out.extend(cached_key_completions().iter().cloned()),
                "MouseButton" => out.extend(cached_mouse_button_completions().iter().cloned()),
                "debug" => out.extend(cached_debug_gizmo_completions().iter().cloned()),
                "math" => {
                    push_csv_completions(&mut out, "quat_from_euler", K::FUNCTION, "extern fn")
                }
                "vec2" => {
                    push_csv_completions(&mut out, "ZERO,ONE,X,Y", K::CONSTANT, "math constant")
                }
                "vec3" => push_csv_completions(
                    &mut out,
                    "ZERO,ONE,X,Y,Z,UP",
                    K::CONSTANT,
                    "math constant",
                ),
                "vec4" => push_csv_completions(
                    &mut out,
                    "ZERO,ONE,X,Y,Z,W",
                    K::CONSTANT,
                    "math constant",
                ),
                "quat" | "mat4" => {
                    push_csv_completions(&mut out, "IDENTITY", K::CONSTANT, "math constant")
                }
                prefix => {
                    if let Some(d) = doc.decls().iter().find(|d| d.name == prefix) {
                        out.extend(
                            d.variants
                                .iter()
                                .map(|(v, _)| completion_item(v, K::ENUM_MEMBER, d.kind)),
                        );
                    }
                }
            }
        } else {
            let base = cached_general_static_completions(self.schema);
            out.reserve(base.len() + doc.decls().len() + 8);
            out.extend(base.iter().cloned());
            let decls = doc.decls().iter().filter(|d| d.kind != "module");
            out.extend(decls.map(|d| completion_item(&d.name, K::VARIABLE, d.kind)));
            push_local_bindings(&mut out, doc, byte, before_cursor);
        }
        Some(out)
    }

    /// Appends fields/methods for a known dot-access `receiver` (`c.tf.`, `input.`, `c.`).
    fn push_dot_member_completions(
        &self,
        out: &mut Vec<Value>,
        doc: &DocumentState,
        byte: usize,
        rest: &str,
        receiver: &str,
    ) {
        let enclosing_name = enclosing_callable(doc, byte).map(|d| d.name.as_str());
        let mut owner_ty = doc
            .mir
            .as_ref()
            .and_then(|m| resolve_receiver_type(m, enclosing_name, receiver));

        if owner_ty.is_none() && receiver == "input" {
            owner_ty = Some("InputSnapshot");
        }

        if let Some(tn) = owner_ty {
            if tn == "InputSnapshot" {
                push_csv_completions(
                    out,
                    "is_pressed,just_pressed,mouse_pressed",
                    K::METHOD,
                    "InputSnapshot method",
                );
            } else if tn == "GlobalTransform" {
                push_csv_completions(
                    out,
                    "translation,forward,right,up",
                    K::METHOD,
                    "GlobalTransform method",
                );
            }
            push_type_field_completions(out, doc.mir.as_ref(), self.schema, tn);
            return;
        }

        // Row binding `c.` inside `query(...)` closures (not chained after `).` / `>.`).
        let before_rec = rest.strip_suffix(receiver).unwrap_or("").trim_end();
        if !before_rec.ends_with(['.', ')', '>', ']'])
            && let Some(m) = &doc.mir
        {
            let mut seen = HashSet::new();
            visit_enclosing_queries(m, enclosing_name, |q| {
                for term in &q.terms {
                    if let Some(binding) = &term.binding
                        && seen.insert(binding.as_str())
                    {
                        out.push(completion_item(binding, K::FIELD, &term.comp_name));
                    }
                }
            });
        }
    }
}

/// Builds or returns the cached LSP `textDocument/documentSymbol` JSON payload for `doc`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn document_symbols_value(doc: &DocumentState) -> Value {
    doc.symbols_value().clone()
}

/// Resolves the LSP `textDocument/definition` JSON location for `tok` in `doc`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn definition_value(uri: &str, doc: &DocumentState, tok: &HoverToken<'_>) -> Option<Value> {
    let q = tok.qual.map(|(s, _)| s);
    let d = doc
        .decls()
        .iter()
        .find(|d| d.name == tok.word || q == Some(d.name.as_str()))?;
    Some(json!({"uri": uri, "range": span_to_range(&doc.line_starts, &doc.text, &d.name_span)}))
}

/// Returns the nearest enclosing `sys`, `on`, or `fn` declaration starting before `byte`.
fn enclosing_callable(doc: &DocumentState, byte: usize) -> Option<&Decl> {
    doc.decls()
        .iter()
        .filter(|d| matches!(d.kind, "sys" | "on" | "fn") && d.full_span.start <= byte)
        .max_by_key(|d| d.full_span.start)
}

/// Visits query chains for `enclosing_name`, or all system/observer queries as a fallback,
/// without allocating a temporary `Vec`.
fn visit_enclosing_queries<'a>(
    m: &'a MirModule,
    enclosing_name: Option<&str>,
    mut f: impl FnMut(&'a MirQueryChain),
) {
    if let Some(name) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == name) {
            for q in &s.queries {
                f(q);
            }
            return;
        }
        if let Some(o) = m.observers.iter().find(|o| o.name == name) {
            for q in &o.queries {
                f(q);
            }
            return;
        }
    }
    for q in m
        .systems
        .iter()
        .flat_map(|s| &s.queries)
        .chain(m.observers.iter().flat_map(|o| &o.queries))
    {
        f(q);
    }
}

fn cached_fluent_completions() -> &'static Vec<Value> {
    static CACHE: OnceLock<Vec<Value>> = OnceLock::new();
    CACHE.get_or_init(|| {
        FLUENT_METHODS
            .split(';')
            .filter_map(|p| p.split_once('\t'))
            .map(|(l, d)| completion_item(l, K::METHOD, d))
            .collect()
    })
}

fn cached_key_completions() -> &'static Vec<Value> {
    static CACHE: OnceLock<Vec<Value>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = Vec::new();
        push_csv_completions(&mut out, KEY_VARIANTS, K::ENUM_MEMBER, "Key");
        out
    })
}

fn cached_mouse_button_completions() -> &'static Vec<Value> {
    static CACHE: OnceLock<Vec<Value>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = Vec::new();
        push_csv_completions(
            &mut out,
            MOUSE_BUTTON_VARIANTS,
            K::ENUM_MEMBER,
            "MouseButton",
        );
        out
    })
}

fn cached_debug_gizmo_completions() -> &'static Vec<Value> {
    static CACHE: OnceLock<Vec<Value>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = Vec::new();
        push_csv_completions(&mut out, DEBUG_GIZMO_FNS, K::FUNCTION, "gizmo");
        out
    })
}

fn schema_cache_key(s: &HostSchema) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for t in s
        .components
        .iter()
        .chain(&s.resources)
        .chain(&s.messages)
        .chain(&s.events)
    {
        feed(t.name.as_bytes());
        feed(&t.schema_hash.to_le_bytes());
    }
    for f in &s.extern_fns {
        feed(f.path.as_bytes());
        feed(&(f.params.len() as u64).to_le_bytes());
    }
    h
}

fn cached_general_static_completions(s: &HostSchema) -> Arc<Vec<Value>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<Vec<Value>>>>> = OnceLock::new();
    let key = schema_cache_key(s);
    let map_lock = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = map_lock.lock()
        && let Some(cached) = guard.get(&key)
    {
        return Arc::clone(cached);
    }
    let mut out = Vec::with_capacity(64);
    let host_types = s.components.iter().chain(&s.resources).chain(&s.messages);
    out.extend(host_types.map(|t| completion_item(&t.name, K::STRUCT, "host type")));
    out.extend(
        s.extern_fns
            .iter()
            .map(|f| completion_item(&f.path, K::FUNCTION, "extern fn")),
    );
    push_csv_completions(&mut out, MATH_INTRINSICS, K::FUNCTION, "math intrinsic");
    push_csv_completions(&mut out, BUILTIN_SNIPPETS, K::CONSTANT, "built-in");
    push_csv_completions(&mut out, KEYWORD_ITEMS, K::KEYWORD, "keyword");
    let arc = Arc::new(out);
    if let Ok(mut guard) = map_lock.lock() {
        guard.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Resolves a variable/binding identifier `receiver` to its type name inside `MirModule`.
fn resolve_receiver_type<'a>(
    m: &'a MirModule,
    enclosing_name: Option<&str>,
    receiver: &str,
) -> Option<&'a str> {
    if let Some(name) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == name) {
            if let Some(p) = s.params.iter().find(|p| p.name == receiver) {
                return Some(&p.res_name);
            }
            if let Some(t) = s
                .queries
                .iter()
                .flat_map(|q| &q.terms)
                .find(|t| t.binding.as_deref() == Some(receiver))
            {
                return Some(&t.comp_name);
            }
        }
        if let Some(o) = m.observers.iter().find(|o| o.name == name) {
            if let Some(p) = o.params.iter().find(|p| p.name == receiver) {
                return Some(&p.res_name);
            }
            if let Some(t) = o
                .queries
                .iter()
                .flat_map(|q| &q.terms)
                .find(|t| t.binding.as_deref() == Some(receiver))
            {
                return Some(&t.comp_name);
            }
        }
    }
    for p in m
        .systems
        .iter()
        .flat_map(|s| &s.params)
        .chain(m.observers.iter().flat_map(|o| &o.params))
    {
        if p.name == receiver {
            return Some(&p.res_name);
        }
    }
    for t in m
        .systems
        .iter()
        .flat_map(|s| &s.queries)
        .chain(m.observers.iter().flat_map(|o| &o.queries))
        .flat_map(|qu| &qu.terms)
    {
        if t.binding.as_deref() == Some(receiver) {
            return Some(&t.comp_name);
        }
    }
    None
}

/// Appends field completion items for `type_name` from `MirModule` and `HostSchema`.
fn push_type_field_completions(
    out: &mut Vec<Value>,
    mir: Option<&MirModule>,
    schema: &HostSchema,
    type_name: &str,
) {
    if let Some(m) = mir {
        if m.relations.iter().any(|r| r == type_name) {
            out.push(completion_item("target", K::FIELD, "Entity"));
            return;
        }
        let mir_fields = m
            .components
            .iter()
            .filter(|c| !c.is_extern)
            .chain(m.messages.iter().filter(|c| !c.is_extern))
            .find(|c| c.name == type_name)
            .map(|c| &c.fields)
            .or_else(|| {
                m.resources
                    .iter()
                    .filter(|r| !r.is_extern)
                    .find(|r| r.name == type_name)
                    .map(|r| &r.fields)
            })
            .or_else(|| {
                m.events
                    .iter()
                    .filter(|e| !e.is_extern)
                    .find(|e| e.name == type_name)
                    .map(|e| &e.fields)
            })
            .or_else(|| {
                m.structs.iter().find_map(|s| match s {
                    MirType::Struct { name, fields, .. } if name == type_name => Some(fields),
                    _ => None,
                })
            });
        if let Some(fs) = mir_fields {
            for f in fs.iter().filter(|f| !f.is_padding) {
                out.push(completion_item(&f.name, K::FIELD, &f.ty.canonical_name()));
            }
            return;
        }
    }
    for h in schema
        .components
        .iter()
        .chain(&schema.resources)
        .chain(&schema.messages)
    {
        if h.name == type_name {
            for f in &h.fields {
                out.push(completion_item(&f.name, K::FIELD, &f.ty.canonical_name()));
            }
            return;
        }
    }
}

/// Appends enclosing `sys`/`on`/`fn` parameter bindings, query term bindings, and `let` locals.
fn push_local_bindings(
    out: &mut Vec<Value>,
    doc: &DocumentState,
    byte: usize,
    before_cursor: &str,
) {
    let enclosing = enclosing_callable(doc, byte);
    let mut seen = HashSet::<String>::new();

    if let Some(m) = &doc.mir
        && let Some(decl) = enclosing
    {
        if let Some(s) = m.systems.iter().find(|s| s.name == decl.name) {
            for p in &s.params {
                if seen.insert(p.name.clone()) {
                    out.push(completion_item(&p.name, K::VARIABLE, &p.res_name));
                }
            }
            for t in s.queries.iter().flat_map(|q| &q.terms) {
                if let Some(b) = &t.binding
                    && seen.insert(b.clone())
                {
                    out.push(completion_item(b, K::VARIABLE, &t.comp_name));
                }
            }
        } else if let Some(o) = m.observers.iter().find(|o| o.name == decl.name) {
            for p in &o.params {
                if seen.insert(p.name.clone()) {
                    out.push(completion_item(&p.name, K::VARIABLE, &p.res_name));
                }
            }
            for t in o.queries.iter().flat_map(|q| &q.terms) {
                if let Some(b) = &t.binding
                    && seen.insert(b.clone())
                {
                    out.push(completion_item(b, K::VARIABLE, &t.comp_name));
                }
            }
        } else if let Some(f) = m.helper_fns.iter().find(|f| f.name == decl.name) {
            for (pname, pty) in &f.params {
                if seen.insert(pname.clone()) {
                    out.push(completion_item(pname, K::VARIABLE, &pty.canonical_name()));
                }
            }
        }
    }

    let scope_start = enclosing.map_or(0, |d| d.full_span.start.min(before_cursor.len()));
    let scope_slice = &before_cursor[scope_start..];
    for line in scope_slice.lines() {
        let trimmed = line.trim_start();
        if let Some(after_let) = trimmed.strip_prefix("let")
            && after_let.starts_with(char::is_whitespace)
        {
            let rest = after_let.trim_start();
            let rest = rest
                .strip_prefix("mut")
                .filter(|r| r.starts_with(char::is_whitespace))
                .map_or(rest, str::trim_start);
            let name_len = rest.bytes().take_while(|&b| is_ident_byte(b)).count();
            if name_len > 0 {
                let name = &rest[..name_len];
                if name != "_" && seen.insert(name.to_owned()) {
                    out.push(completion_item(name, K::VARIABLE, "local"));
                }
            }
        }
    }
}

/// Translates a `kratu::Diagnostic` (message, label, help hint, secondary span) into LSP JSON.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn diagnostic_to_json(
    uri: &str,
    line_starts: &[usize],
    text: &str,
    d: &kratu::Diagnostic,
) -> Value {
    let lbl = (!d.label.is_empty()).then_some(d.label.as_str());
    let hlp = d.help.as_deref().map(|h| format!("help: {h}"));
    let it = [&d.message[..]].into_iter().chain(lbl);
    let ps: Vec<_> = it.chain(hlp.as_deref()).collect();
    let sev = [2, 1][usize::from(d.severity == Severity::Error)];
    let mk = |(sp, m): &(ByteSpan, String)| json!([{"location": {"uri": uri, "range": span_to_range(line_starts, text, sp)}, "message": m}]);
    json!({
        "range": span_to_range(line_starts, text, &d.span),
        "severity": sev,
        "code": d.code,
        "source": "kratu",
        "message": ps.join("\n"),
        "relatedInformation": d.secondary.as_ref().map(mk),
    })
}

/// Token and immediate syntactic context surrounding a cursor offset for hover/definition lookup.
struct HoverToken<'a> {
    /// Identifier or keyword under the cursor.
    word: &'a str,
    /// `true` when preceded by a single `.` (member/method access, not `..`).
    is_dot: bool,
    /// Optional qualifier preceding `.` (`is_dot = true`) or `::` (`is_dot = false`).
    qual: Option<(&'a str, bool)>, // (qualifier, is_dot)
    /// `true` when immediately preceded by `@` (attribute annotation).
    is_attr: bool,
    /// `true` when immediately followed by `!` (built-in macro call).
    is_macro: bool,
    /// Preceding identifier token (used to disambiguate `entity event`, `on add<...>`, `once pre`).
    prev_word: Option<&'a str>,
    /// Following identifier token (used for `entity event`, `transition`, `set`, `chain`, etc.).
    next_word: Option<&'a str>,
    /// First non-whitespace non-identifier delimiter byte following `word` (e.g., `(`, `<`, `[`).
    next_delim: Option<u8>,
}

/// Extracts the [`HoverToken`] under `byte` if the cursor rests on code (outside comments/strings).
///
/// # Constraints & Order of Operations
/// Calls [`code_context_start`] first so identifiers appearing inside `//` comments, `/* ... */`
/// block comments, or `"..."` string literals never trigger misleading code hover tooltips.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn hover_token(t: &str, byte: usize) -> Option<HoverToken<'_>> {
    let ctx_start = code_context_start(t, byte)?;
    let (b, mut st) = (t.as_bytes(), byte.min(t.len()));
    if st < b.len() && b[st] == b'@' && b.get(st + 1).is_some_and(|&c| is_ident_byte(c)) {
        st += 1;
    }
    let mut en = st;
    while st > ctx_start && is_ident_byte(b[st - 1]) {
        st -= 1;
    }
    while en < b.len() && is_ident_byte(b[en]) {
        en += 1;
    }
    if st == en {
        return None;
    }
    let is_attr = st > ctx_start && b[st - 1] == b'@';
    let is_macro = b.get(en) == Some(&b'!');
    let bef = t[ctx_start..st].trim_end();
    let is_dot = bef.ends_with('.') && !bef.ends_with("..");
    let qual = if let Some(r) = bef.strip_suffix('.').filter(|_| is_dot) {
        let q = tail_id(r.trim_end());
        (!q.is_empty()).then_some((q, true))
    } else if let Some(r) = bef.strip_suffix("::") {
        let q = tail_id(r.trim_end());
        (!q.is_empty()).then_some((q, false))
    } else {
        None
    };
    let prev_word = {
        let pb = bef.as_bytes();
        if pb.last().is_some_and(|&c| is_ident_byte(c)) {
            let p = tail_id(bef);
            (!p.is_empty()).then_some(p)
        } else {
            None
        }
    };
    let aft = t[if is_macro { en + 1 } else { en }..].trim_start();
    let next_delim = aft.bytes().next().filter(|c| !is_ident_byte(*c));
    let next_word = {
        let n_end = aft.bytes().take_while(|&c| is_ident_byte(c)).count();
        (n_end > 0).then_some(&aft[..n_end])
    };
    Some(HoverToken {
        word: &t[st..en],
        is_dot,
        qual,
        is_attr,
        is_macro,
        prev_word,
        next_word,
        next_delim,
    })
}

/// Returns `None` if `byte` falls inside a comment or string literal; otherwise returns
/// the byte offset immediately after the last comment or string literal preceding `byte`.
fn code_context_start(t: &str, byte: usize) -> Option<usize> {
    let b = t.as_bytes();
    let target = byte.min(b.len());
    let (mut i, mut ctx) = (0usize, 0usize);
    while i < target {
        let Some(rel) = b[i..target]
            .iter()
            .position(|&c| c == b'/' || c == b'"' || c >= 0x80)
        else {
            break;
        };
        i += rel;
        if b[i..].starts_with(b"//") {
            let nl = t[i..].find('\n').map_or(b.len(), |n| i + n);
            if target <= nl {
                return None;
            }
            i = (nl + 1).min(b.len());
            ctx = i;
        } else if b[i..].starts_with(b"/*") {
            i += 2;
            let mut depth = 1u32;
            while i < b.len() && depth > 0 {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if target < i {
                return None;
            }
            ctx = i;
        } else if b[i] == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += 1 + usize::from(b[i] == b'\\');
            }
            if target <= i {
                return None;
            }
            i += 1;
            ctx = i;
        } else if b[i] >= 0x80 {
            i += 1;
            while i < b.len() && (b[i] & 0xC0) == 0x80 {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    Some(ctx)
}

/// Appends an extracted `///` user documentation comment below a horizontal rule when non-empty.
fn attach_user_doc(base: String, user_doc: Option<&str>) -> String {
    match user_doc.filter(|s| !s.is_empty()) {
        Some(d) => format!("{base}\n\n---\n{d}"),
        None => base,
    }
}

/// Resolves Markdown hover content for `tok` using `schema`, analyzed MIR, CST scan, and [`docs`].
///
/// # Resolution Order
/// 1. `@attribute` annotations ([`attr_doc`]) and `!` macros ([`macro_doc`]).
/// 2. Unqualified hard keywords ([`hard_keyword_doc`]) and contextual keywords ([`contextual_keyword_doc`]).
/// 3. Dot-qualified accesses: query row bindings (`c.tf`), fluent/value methods ([`method_doc`]),
///    and POD struct/component fields ([`field_hover_md`]).
/// 4. Built-in namespaces (`Key::*`, `MouseButton::*`, `debug::*`) and `extern fn` signatures.
/// 5. User-defined and host ECS types ([`type_hover_md`]), system resource parameters, query
///    bindings, helper functions, and systems.
/// 6. Fallback live-buffer declarations ([`fallback_decl_hover`]) and built-in symbols.
fn find_scoped_res_param<'a>(
    m: &'a MirModule,
    enclosing_name: Option<&str>,
    name: &str,
) -> Option<&'a MirResParam> {
    if let Some(en) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == en) {
            return s.params.iter().find(|p| p.name == name);
        }
        if let Some(o) = m.observers.iter().find(|o| o.name == en) {
            return o.params.iter().find(|p| p.name == name);
        }
    }
    m.systems
        .iter()
        .flat_map(|s| &s.params)
        .chain(m.observers.iter().flat_map(|o| &o.params))
        .find(|p| p.name == name)
}

fn find_scoped_query_term<'a>(
    m: &'a MirModule,
    enclosing_name: Option<&str>,
    binding: &str,
) -> Option<&'a MirQueryTerm> {
    if let Some(en) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == en) {
            return s
                .queries
                .iter()
                .flat_map(|qu| &qu.terms)
                .find(|t| t.binding.as_deref() == Some(binding));
        }
        if let Some(o) = m.observers.iter().find(|o| o.name == en) {
            return o
                .queries
                .iter()
                .flat_map(|qu| &qu.terms)
                .find(|t| t.binding.as_deref() == Some(binding));
        }
    }
    m.systems
        .iter()
        .flat_map(|s| &s.queries)
        .chain(m.observers.iter().flat_map(|o| &o.queries))
        .flat_map(|qu| &qu.terms)
        .find(|t| t.binding.as_deref() == Some(binding))
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn hover_md(
    schema: &HostSchema,
    doc: &DocumentState,
    tok: &HoverToken<'_>,
    byte: usize,
) -> Option<String> {
    let w = tok.word;
    let qual = tok.qual;
    let prev = tok.prev_word;
    let next = tok.next_word;
    let enclosing_name = enclosing_callable(doc, byte).map(|d| d.name.as_str());

    if tok.is_attr {
        return attr_doc(w);
    }
    if tok.is_macro {
        return macro_doc(w);
    }
    // Unqualified hard keywords always render language documentation + example usage.
    if !tok.is_dot
        && qual.is_none()
        && let Some(kd) = hard_keyword_doc(w, prev, next)
    {
        return Some(kd);
    }
    // Contextual keywords in syntactic keyword position (`query(...)`, `insert(...)`, `on add<...>`, etc.).
    if !tok.is_dot
        && qual.is_none()
        && is_contextual_kw_position(w, prev, tok.next_delim, next)
        && let Some(ck) = contextual_keyword_doc(w)
    {
        return Some(ck);
    }
    // Dot-qualified access: query row binding (`c.tf`), fluent/type method (`.with` / `.update`), or POD field (`surf.base_color`).
    if tok.is_dot {
        if let Some(m) = &doc.mir
            && qual.is_some()
            && let Some(t) = find_scoped_query_term(m, enclosing_name, w)
        {
            let p = type_hover_md(doc, schema, &t.comp_name)?;
            let h = md!(
                "c.{w}: {:?} {} (col {:?}, term {:?})",
                t.access,
                t.comp_name,
                t.col_idx,
                t.term_idx
            );
            return Some(format!("{h}\n\n{p}"));
        }
        if tok.next_delim.is_some_and(|d| d == b'(' || d == b'<')
            && let Some(md) = method_doc(w)
        {
            return Some(md);
        }
        if let Some((q, true)) = qual
            && let Some(fmd) = field_hover_md(doc, schema, q, w, enclosing_name)
        {
            return Some(fmd);
        }
        if let Some(md) = method_doc(w) {
            return Some(md);
        }
    }

    let q_ns = qual.filter(|&(_, dot)| !dot).map(|(q, _)| q);

    // Built-in namespaces (`Key::*`, `MouseButton::*`, `debug::*`) & `math::*` extern fns.
    if matches!(q_ns, Some("Key" | "MouseButton" | "debug")) {
        return builtin_symbol_doc(w, q_ns);
    }
    if let Some(ef) = find_extern_fn(doc.mir.as_ref(), schema, w, q_ns) {
        let ps: Vec<_> = ef.params.iter().map(MirType::canonical_name).collect();
        let hdr = format!(
            "{}\n**Extern Function** `{}`",
            md!(
                "extern fn {}({}) -> {};",
                ef.path,
                ps.join(", "),
                ef.ret.canonical_name()
            ),
            ef.path
        );
        let (sum, ex) = if ef.path == "math::quat_from_euler" {
            (
                "Converts XYZ Euler angles (in radians) into a unit rotation quaternion (`Quat::from_euler(EulerRot::XYZ, v.x, v.y, v.z)`).",
                "extern fn math::quat_from_euler(v: vec3) -> quat;\n\nc.tf.rotation = math::quat_from_euler(vec3(0.0, angle_rad, 0.0));",
            )
        } else {
            (
                "Direct-linked pure leaf function declared via `extern fn` (zero heap allocation, C ABI).",
                "let out = external_fn(arg);",
            )
        };
        return Some(fmt_card(&hdr, sum, ex));
    }

    // User-defined & host types (or `Enum::Variant` / `State::Variant` qualified paths).
    if let Some(target_type) = q_ns.or(Some(w))
        && let Some(tmd) = type_hover_md(doc, schema, target_type)
    {
        return Some(tmd);
    }

    // System resource parameters, query row bindings, helper fns, systems, constants, and fallback decls.
    if let Some(m) = &doc.mir {
        if let Some(p) = find_scoped_res_param(m, enclosing_name, w) {
            let rf = ["&", "&mut "][usize::from(p.mutable)];
            let base = type_hover_md(doc, schema, &p.res_name).unwrap_or_default();
            return Some(format!(
                "{}\n\n{base}",
                md!("{}: {rf}{}", p.name, p.res_name)
            ));
        }
        if let Some(t) = find_scoped_query_term(m, enclosing_name, w) {
            let p = type_hover_md(doc, schema, &t.comp_name)?;
            let h = md!(
                "{w}: {:?} {} (col {:?}, term {:?})",
                t.access,
                t.comp_name,
                t.col_idx,
                t.term_idx
            );
            return Some(format!("{h}\n\n{p}"));
        }
        if let Some(f) = m.helper_fns.iter().find(|f| f.name == w) {
            let ps: Vec<_> = f
                .params
                .iter()
                .map(|(n, ty)| format!("{n}: {}", ty.canonical_name()))
                .collect();
            let args: Vec<_> = f.params.iter().map(|(n, _)| n.as_str()).collect();
            let card = fmt_card(
                &format!(
                    "{}\n**User Helper Function** `{}`",
                    md!(
                        "fn {}({}) -> {}",
                        f.name,
                        ps.join(", "),
                        f.ret.canonical_name()
                    ),
                    f.name
                ),
                "Pure, non-recursive module-local helper function.",
                &format!("let result = {}({});", f.name, args.join(", ")),
            );
            return Some(attach_user_doc(card, doc.user_doc(&f.name)));
        }
        if let Some(s) = m.systems.iter().find(|s| s.name == w) {
            let ps: Vec<_> = s
                .params
                .iter()
                .map(|p| {
                    format!(
                        "{}: {}{}",
                        p.name,
                        ["&", "&mut "][usize::from(p.mutable)],
                        p.res_name
                    )
                })
                .collect();
            let sig = if ps.is_empty() {
                format!("sys {}", s.name)
            } else {
                format!("sys {}({})", s.name, ps.join(", "))
            };
            let card = fmt_card(
                &format!("{}\n**User ECS System** `{}`", md!("{sig}"), s.name),
                "Reusable ECS system. Wire into one or more Bevy schedules via a `schedule` block.",
                &format!("schedule FixedUpdate {{\n    {},\n}}", s.name),
            );
            return Some(attach_user_doc(card, doc.user_doc(&s.name)));
        }
    }

    // Fallback to live buffer scan for unanalyzed declarations (`const`, broken-file `enum`/`state`/`struct`, etc.).
    if let Some(d) = doc
        .decls()
        .iter()
        .find(|d| d.name == w || q_ns == Some(d.name.as_str()))
        && let Some(fb) = fallback_decl_hover(d)
    {
        return Some(attach_user_doc(fb, d.doc.as_deref()));
    }

    if let Some(bi) = builtin_symbol_doc(w, q_ns) {
        return Some(bi);
    }
    contextual_keyword_doc(w)
}

/// Returns `true` when `w` sits in a syntactic position where it acts as a Kratu contextual keyword.
fn is_contextual_kw_position(
    w: &str,
    prev: Option<&str>,
    next_delim: Option<u8>,
    next_word: Option<&str>,
) -> bool {
    match w {
        "query" | "insert" | "despawn" | "trigger" | "send" | "in_state" | "Some" | "require"
        | "before" | "after" => next_delim == Some(b'('),
        "messages" | "remove" | "add_relation" | "remove_relation" => next_delim == Some(b'<'),
        "add" => prev == Some("on") && next_delim == Some(b'<'),
        "children" => next_delim == Some(b'['),
        "None" => true,
        "transition" | "when" | "do" | "of" => next_word.is_some() || next_delim == Some(b'|'),
        "set" | "chain" => next_word.is_some(),
        "pre" | "post" => prev == Some("once"),
        _ => false,
    }
}

/// Looks up an `extern fn` signature by unqualified name or `namespace::name` across `mir` and `schema`.
fn find_extern_fn<'a>(
    mir: Option<&'a MirModule>,
    schema: &'a HostSchema,
    w: &str,
    q_ns: Option<&str>,
) -> Option<&'a HostFnSig> {
    let full = q_ns.map(|q| format!("{q}::{w}"));
    let sfx = format!("::{w}");
    mir.into_iter()
        .flat_map(|m| &m.extern_fns)
        .chain(&schema.extern_fns)
        .find(|f| {
            f.path == w
                || full.as_deref() == Some(f.path.as_str())
                || (q_ns.is_none() && f.path.ends_with(&sfx))
        })
}

/// Resolves hover documentation for `receiver.field`, including byte offset, size, and align.
///
/// # How It Delivers
/// First maps `receiver` to a system resource parameter or query term binding (including
/// `relation::target`), then falls back to an unambiguous field search across `MirModule` and
/// [`HostSchema`].
fn field_hover_md(
    doc: &DocumentState,
    schema: &HostSchema,
    receiver: &str,
    field: &str,
    enclosing_name: Option<&str>,
) -> Option<String> {
    let mut owner_ty: Option<String> = None;
    if let Some(m) = &doc.mir {
        if let Some(p) = find_scoped_res_param(m, enclosing_name, receiver) {
            owner_ty = Some(p.res_name.clone());
        } else if let Some(t) = find_scoped_query_term(m, enclosing_name, receiver) {
            owner_ty = Some(t.comp_name.clone());
        }
        if let Some(ref tn) = owner_ty
            && m.relations.iter().any(|r| r == tn)
            && field == "target"
        {
            let parent = type_hover_md(doc, schema, tn)?;
            return Some(format!(
                "{}\n\n{parent}",
                md!("{tn}::target: Entity // offset: 0 B, size: 8 B, align: 8 B")
            ));
        }
    }
    if let Some(ref tn) = owner_ty
        && let Some((f_hdr, parent)) = lookup_field_in_type(doc, schema, tn, field)
    {
        return Some(format!("{f_hdr}\n\n{parent}"));
    }
    // Fallback: unambiguous field lookup across MirModule + HostSchema.
    if let Some(m) = &doc.mir {
        for tn in m
            .components
            .iter()
            .map(|c| &c.name)
            .chain(m.resources.iter().map(|r| &r.name))
            .chain(m.events.iter().map(|e| &e.name))
            .chain(m.messages.iter().map(|x| &x.name))
            .chain(m.structs.iter().filter_map(|s| match s {
                MirType::Struct { name, .. } => Some(name),
                _ => None,
            }))
        {
            if let Some((f_hdr, parent)) = lookup_field_in_type(doc, schema, tn, field) {
                return Some(format!("{f_hdr}\n\n{parent}"));
            }
        }
    }
    for h in schema
        .components
        .iter()
        .chain(&schema.resources)
        .chain(&schema.messages)
    {
        if let Some((f_hdr, parent)) = lookup_field_in_type(doc, schema, &h.name, field) {
            return Some(format!("{f_hdr}\n\n{parent}"));
        }
    }
    None
}

/// Looks up `field` inside `type_name` across user MIR declarations and [`HostSchema`].
///
/// # Outcomes
/// Returns `(field_header_markdown, parent_type_card_markdown)` when found.
fn lookup_field_in_type(
    doc: &DocumentState,
    schema: &HostSchema,
    type_name: &str,
    field: &str,
) -> Option<(String, String)> {
    if let Some(m) = &doc.mir {
        let mir_fields = m
            .components
            .iter()
            .filter(|c| !c.is_extern)
            .chain(m.messages.iter().filter(|c| !c.is_extern))
            .find(|c| c.name == type_name)
            .map(|c| &c.fields)
            .or_else(|| {
                m.resources
                    .iter()
                    .filter(|r| !r.is_extern)
                    .find(|r| r.name == type_name)
                    .map(|r| &r.fields)
            })
            .or_else(|| {
                m.events
                    .iter()
                    .filter(|e| !e.is_extern)
                    .find(|e| e.name == type_name)
                    .map(|e| &e.fields)
            })
            .or_else(|| {
                m.structs.iter().find_map(|s| match s {
                    MirType::Struct { name, fields, .. } if name == type_name => Some(fields),
                    _ => None,
                })
            });
        if let Some(fs) = mir_fields
            && let Some(f) = fs.iter().find(|f| !f.is_padding && f.name == field)
        {
            let hdr = md!(
                "{type_name}.{}: {} // offset: {} B, size: {} B, align: {} B",
                f.name,
                f.ty.canonical_name(),
                f.offset,
                f.size,
                f.align
            );
            return Some((hdr, type_hover_md(doc, schema, type_name)?));
        }
    }
    for h in schema
        .components
        .iter()
        .chain(&schema.resources)
        .chain(&schema.messages)
    {
        if h.name == type_name
            && let Some(f) = h.fields.iter().find(|f| f.name == field)
        {
            let hdr = md!(
                "{type_name}.{}: {} // offset: {} B, size: {} B, align: {} B",
                f.name,
                f.ty.canonical_name(),
                f.offset,
                f.size,
                f.align
            );
            return Some((hdr, type_hover_md(doc, schema, type_name)?));
        }
    }
    None
}

/// Formats non-padding [`MirField`] entries as a Markdown bullet list with byte offsets and sizes.
fn fmt_mir_fields(fields: &[MirField]) -> String {
    let lines: Vec<_> = fields
        .iter()
        .filter(|f| !f.is_padding)
        .map(|f| {
            format!(
                "- `{}: {}` — offset `{}`, size `{} B`, align `{} B`",
                f.name,
                f.ty.canonical_name(),
                f.offset,
                f.size,
                f.align
            )
        })
        .collect();
    lines.join("\n")
}

/// Produces a representative Kratu literal snippet for `ty` in synthesized hover examples.
fn sample_val(ty: &MirType) -> String {
    match ty {
        MirType::Bool => "true".into(),
        MirType::F32 | MirType::F64 => "1.0".into(),
        MirType::Vec2 => "vec2(0.0, 0.0)".into(),
        MirType::Vec3 => "vec3(0.0, 1.0, 0.0)".into(),
        MirType::Vec4 => "vec4(1.0, 1.0, 1.0, 1.0)".into(),
        MirType::Quat => "quat::IDENTITY".into(),
        MirType::Mat4 => "mat4::IDENTITY".into(),
        MirType::InlineStr(_) => "\"label\"".into(),
        MirType::Option(_) => "None".into(),
        MirType::Enum { name, variants } => variants
            .first()
            .map_or_else(|| "0".into(), |(v, _)| format!("{name}::{v}")),
        MirType::Struct { name, .. } => format!("{name} {{}}"),
        _ => "0".into(),
    }
}

/// Renders rich Markdown hover cards for user-defined ECS/POD types (`state`, `substate`,
/// `struct`, `enum`, `relation`, `component`, `@sparse component`, `tag`, `fsm`, `message`,
/// `resource`, `event`, `entity event`) and Kalpa host types from [`HostSchema`].
///
/// # How It Delivers
/// Displays `#[repr(C)]` / `#[repr(u8)]` size, alignment, `schema_hash`, per-field byte
/// offsets, an idiomatic usage example, and any leading `///` user doc comment.
fn type_hover_md(doc: &DocumentState, s: &HostSchema, n: &str) -> Option<String> {
    let udoc = doc.user_doc(n);
    if let Some(m) = &doc.mir {
        // 1. User `state` / `substate`
        if let Some(st) = m.states.iter().find(|x| x.name == n) {
            let dv = st.default_variant as usize;
            let vs: Vec<_> = st
                .variants
                .iter()
                .enumerate()
                .map(|(i, v)| format!("{}{v}", ["", "@default "][usize::from(i == dv)]))
                .collect();
            let v0 = st.variants.first().map_or("Active", String::as_str);
            let v1 = st.variants.get(1).map_or(v0, String::as_str);
            let (kw, sum) = match &st.parent {
                Some((p, idx)) => (
                    format!("substate {} of {p}::#{idx}", st.name),
                    "User-defined derived world `SubStates` machine active only while its parent state variant is active.",
                ),
                None => (
                    format!("state {}", st.name),
                    "User-defined world lifecycle `States` machine driving `OnEnter`/`OnExit` schedules, `when in_state(...)` guards, and `DespawnOnExit(...)`.",
                ),
            };
            let hdr = format!(
                "{}\n**User World State** `{}`",
                md!("{kw} {{ {} }}", vs.join(", ")),
                st.name
            );
            let ex = format!(
                "schedule OnEnter({}::{v1}) {{ setup_mode }}\nschedule FixedUpdate when in_state({}::{v1}) {{ step_mode }}\n// Transition inside a `sys`: set_state({}::{v1});",
                st.name, st.name, st.name
            );
            return Some(attach_user_doc(fmt_card(&hdr, sum, &ex), udoc));
        }

        // 2. User `struct` (`MirModule::structs`)
        for st in &m.structs {
            if let MirType::Struct {
                name,
                size,
                align,
                fields,
            } = st
                && name == n
            {
                let init = fields
                    .iter()
                    .find(|f| !f.is_padding)
                    .map_or_else(String::new, |f| {
                        format!(" {}: {} ", f.name, sample_val(&f.ty))
                    });
                let hdr = format!(
                    "{}\n**User POD Struct** `{name}`\n{}",
                    md!("#[repr(C)] struct {name} // size: {size} B, align: {align} B"),
                    fmt_mir_fields(fields)
                );
                let ex = format!("let item = {name} {{{init}}};");
                let card = fmt_card(
                    &hdr,
                    "User-defined `#[repr(C)]` Plain-Old-Data value struct (zero heap pointers; safe inside components, resources, events, and locals).",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
        }

        // 3. User `enum` (`MirModule::enums`)
        for en in &m.enums {
            if let MirType::Enum { name, variants } = en
                && name == n
            {
                let vs: Vec<_> = variants.iter().map(|(v, d)| format!("{v} = {d}")).collect();
                let v0 = variants.first().map_or("Variant", |(v, _)| v.as_str());
                let hdr = format!(
                    "{}\n**User POD Enum** `{name}` (`1 B / align 1 B`)",
                    md!("#[repr(u8)] enum {name} {{ {} }}", vs.join(", "))
                );
                let ex = format!(
                    "let mode: {name} = {name}::{v0};\nmatch mode {{\n    {name}::{v0} => {{}}\n    _ => {{}}\n}}"
                );
                let card = fmt_card(
                    &hdr,
                    "User-defined 1-byte `#[repr(u8)]` unit enum (`Option<Enum>` uses discriminant `255` for `None`).",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
        }

        // 4. User `relation` (`MirModule::relations`)
        if m.relations.iter().any(|r| r == n) {
            let hdr = format!(
                "{}\n**User Entity Relationship** `{n}`\n- `target: Entity` — offset `0`, size `8 B`, align `8 B`",
                md!("relation {n}; // size: 8 B, align: 8 B")
            );
            let ex = format!(
                "add_relation<{n}>(source_entity, target_entity);\n\nquery(e: Entity, rel: &{n}).for_each(|c| {{\n    let dst: Entity = c.rel.target;\n}});"
            );
            let card = fmt_card(
                &hdr,
                "User-defined immutable directed entity relationship (`#[relationship]` / `#[relationship_target]` in Bevy `0.20.1`).",
                &ex,
            );
            return Some(attach_user_doc(card, udoc));
        }

        // 5. User `component`, `@sparse component`, `tag`, or `fsm` (`MirModule::components`)
        if let Some(c) = m.components.iter().find(|c| !c.is_extern && c.name == n) {
            let req = if c.required_comps.is_empty() {
                String::new()
            } else {
                format!(" require({})", c.required_comps.join(", "))
            };
            if let Some(vars) = &c.enum_variants {
                let vs: Vec<_> = vars.iter().map(|(v, d)| format!("{v} = {d}")).collect();
                let v0 = vars.first().map_or("Idle", |(v, _)| v.as_str());
                let hdr = format!(
                    "{}\n**User Entity FSM Component** `{}` (`1 B / align 1 B`, hash `0x{:016x}`)",
                    md!("#[repr(u8)] fsm {}{req} {{ {} }}", c.name, vs.join(", ")),
                    c.name,
                    c.schema_hash
                );
                let ex = format!(
                    "spawn {{ {}::{v0}, Transform {{}} }};\nschedule FixedUpdate {{ {} }}",
                    c.name, c.name
                );
                let card = fmt_card(
                    &hdr,
                    "Per-entity finite state machine desugared into a `#[repr(u8)]` ECS `Component` plus a scheduled transition system.",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
            if c.size == 0 && c.fields.is_empty() {
                let hdr = format!(
                    "{}\n**User Marker Tag** `{}` (`0 B / align 1 B`)",
                    md!(
                        "tag {}; // size: 0 B, align: 1 B, hash: 0x{:016x}",
                        c.name,
                        c.schema_hash
                    ),
                    c.name
                );
                let ex = format!(
                    "spawn {{ {}, Transform {{}} }};\n\nquery(tf: &mut Transform).with<{}>().update(|c| {{\n    // runs on entities tagged with {}\n}});",
                    c.name, c.name, c.name
                );
                let card = fmt_card(
                    &hdr,
                    "Zero-sized marker component (`ZST` tag) for zero-overhead archetype filtering via `.with<Tag>()` / `.without<Tag>()`.",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
            let sparse = (c.flags & 1) != 0;
            let kw = ["component", "@sparse component"][usize::from(sparse)];
            let init = c
                .fields
                .iter()
                .find(|f| !f.is_padding)
                .map_or_else(String::new, |f| {
                    format!(" {}: {} ", f.name, sample_val(&f.ty))
                });
            let hdr = format!(
                "{}\n**User ECS Component** `{}`\n{}",
                md!(
                    "#[repr(C)] {kw} {}{req} // size: {} B, align: {} B, hash: 0x{:016x}",
                    c.name,
                    c.size,
                    c.align,
                    c.schema_hash
                ),
                c.name,
                fmt_mir_fields(&c.fields)
            );
            let storage_desc = if sparse {
                "User-defined `@sparse` POD ECS component (`SparseSet` storage — fast dynamic `insert` / `remove` without archetype table moves)."
            } else {
                "User-defined dense POD ECS component stored in contiguous Bevy archetype columns with selective `Changed<T>` summary ticks."
            };
            let ex = format!(
                "spawn {{ {} {{{init}}} }};\n\nquery(x: &mut {}).update(|c| {{\n    // inspect or mutate `c.x`\n}});",
                c.name, c.name
            );
            return Some(attach_user_doc(fmt_card(&hdr, storage_desc, &ex), udoc));
        }

        // 6. User `message` (`MirModule::messages`)
        if let Some(msg) = m.messages.iter().find(|x| !x.is_extern && x.name == n) {
            let init = msg
                .fields
                .iter()
                .find(|f| !f.is_padding)
                .map_or_else(String::new, |f| {
                    format!(" {}: {} ", f.name, sample_val(&f.ty))
                });
            let hdr = format!(
                "{}\n**User Message Stream** `{}`\n{}",
                md!(
                    "#[repr(C)] message {} // size: {} B, align: {} B, hash: 0x{:016x}",
                    msg.name,
                    msg.size,
                    msg.align,
                    msg.schema_hash
                ),
                msg.name,
                fmt_mir_fields(&msg.fields)
            );
            let ex = format!(
                "send({} {{{init}}});\n\nmessages<{}>().for_each(|m| {{\n    // batch-read buffered messages\n}});",
                msg.name, msg.name
            );
            let card = fmt_card(
                &hdr,
                "User-defined double-buffered POD `Message` stream (`MessageWriter` / `MessageReader` in Bevy `0.20.1`).",
                &ex,
            );
            return Some(attach_user_doc(card, udoc));
        }

        // 7. User `resource` (`MirModule::resources`)
        if let Some(r) = m.resources.iter().find(|r| !r.is_extern && r.name == n) {
            let f_ex = r.fields.iter().find(|f| !f.is_padding).map_or_else(
                || "// read or update fields".into(),
                |f| format!("let v = res.{};", f.name),
            );
            let hdr = format!(
                "{}\n**User ECS Resource** `{}`\n{}",
                md!(
                    "#[repr(C)] resource {} // size: {} B, align: {} B, hash: 0x{:016x}",
                    r.name,
                    r.size,
                    r.align,
                    r.schema_hash
                ),
                r.name,
                fmt_mir_fields(&r.fields)
            );
            let ex = format!("sys use_res(res: &mut {}) {{\n    {f_ex}\n}}", r.name);
            let card = fmt_card(
                &hdr,
                "User-defined world-singleton POD `Resource` initialized from defaults and migrated field-by-field across live hot-reloads.",
                &ex,
            );
            return Some(attach_user_doc(card, udoc));
        }

        // 8. User `event` / `entity event` (`MirModule::events`)
        if let Some(e) = m.events.iter().find(|e| !e.is_extern && e.name == n) {
            let init = e
                .fields
                .iter()
                .find(|f| !f.is_padding)
                .map_or_else(String::new, |f| {
                    format!(" {}: {} ", f.name, sample_val(&f.ty))
                });
            let kw = ["event", "entity event"][usize::from(e.is_entity_event)];
            let hdr = format!(
                "{}\n**User Observer Event** `{}`\n{}",
                md!(
                    "#[repr(C)] {kw} {} // size: {} B, align: {} B, hash: 0x{:016x}",
                    e.name,
                    e.size,
                    e.align,
                    e.schema_hash
                ),
                e.name,
                fmt_mir_fields(&e.fields)
            );
            let (sum, ex) = if e.is_entity_event {
                (
                    "User-defined entity-targeted `EntityEvent` dispatched synchronously to `on Event(ev, target: Entity)` observers.",
                    format!(
                        "trigger(target_entity, {} {{{init}}});\n\non {}(ev, target: Entity) {{\n    // handle event on `target`\n}}",
                        e.name, e.name
                    ),
                )
            } else {
                (
                    "User-defined global observer `Event` dispatched synchronously to `on Event(ev)` observers.",
                    format!(
                        "trigger({} {{{init}}});\n\non {}(ev) {{\n    // handle global event\n}}",
                        e.name, e.name
                    ),
                )
            };
            return Some(attach_user_doc(fmt_card(&hdr, sum, &ex), udoc));
        }
    }

    // 9. Kalpa Host / Custom ECS Types (`HostSchema`: `Transform`, `SurfaceParams`, `FrameTime`, etc.)
    let groups = [
        ("component", &s.components),
        ("resource", &s.resources),
        ("message", &s.messages),
    ];
    for (k, list) in groups {
        if let Some(h) = list.iter().find(|h| h.name == n) {
            let ro = ["", " [readonly]"][usize::from(h.readonly)];
            let fs: Vec<_> = h
                .fields
                .iter()
                .map(|f| {
                    format!(
                        "- `{}: {}` — offset `{}`, size `{} B`, align `{} B`",
                        f.name,
                        f.ty.canonical_name(),
                        f.offset,
                        f.size,
                        f.align
                    )
                })
                .collect();
            let layout_hdr = format!(
                "{}\n{}",
                md!(
                    "#[repr(C)] extern {k} {}{ro} // size: {} B, align: {} B, hash: 0x{:016x}",
                    h.name,
                    h.size,
                    h.align,
                    h.schema_hash
                ),
                fs.join("\n")
            );
            if let Some((sum, ex)) = host_type_extra(&h.name) {
                return Some(fmt_card(&layout_hdr, sum, ex));
            }
            return Some(layout_hdr);
        }
    }
    None
}

/// Builds a lightweight hover card from [`Decl`] alone when `MirModule` lacks the item (e.g.
/// `const` declarations or buffers with semantic errors).
fn fallback_decl_hover(d: &Decl) -> Option<String> {
    if !d.variants.is_empty() {
        let vs: Vec<_> = d
            .variants
            .iter()
            .map(|(v, df)| format!("{}{v}", ["", "@default "][usize::from(*df)]))
            .collect();
        let v0 = d.variants.first().map_or("Default", |(v, _)| v.as_str());
        let hdr = format!(
            "{}\n**User `{}`** `{}`",
            md!("{} {} {{ {} }}", d.kind, d.name, vs.join(", ")),
            d.kind,
            d.name
        );
        return Some(fmt_card(
            &hdr,
            "User-defined discrete variant type (`1 B / align 1 B`).",
            &format!("let v = {}::{v0};", d.name),
        ));
    }
    match d.kind {
        "const" => Some(fmt_card(
            &format!(
                "{}\n**User Constant** `{}`",
                md!("const {}", d.name),
                d.name
            ),
            "Compile-time module constant.",
            &format!("let x = {};", d.name),
        )),
        "struct" | "component" | "resource" | "event" | "entity event" | "message" | "tag"
        | "relation" => Some(fmt_card(
            &format!(
                "{}\n**User `{}`** `{}`",
                md!("{} {}", d.kind, d.name),
                d.kind,
                d.name
            ),
            "User-defined Kratu ECS/POD declaration.",
            &format!("// Declared in current module: `{} {}`", d.kind, d.name),
        )),
        _ => None,
    }
}

/// Returns `true` if byte `b` is valid inside a Kratu ASCII identifier (`[A-Za-z0-9_]`).
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Returns `true` if char `c` is valid inside a Kratu ASCII identifier (`[A-Za-z0-9_]`).
fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Returns the trailing identifier slice of `s` (empty if `s` ends in a non-identifier char).
fn tail_id(s: &str) -> &str {
    s.rsplit(|c: char| !is_ident_char(c)).next().unwrap_or("")
}

/// Constructs an LSP `CompletionItem` JSON object with label `label`, kind `kind`, and detail `detail`.
fn completion_item(label: &str, kind: K, detail: &str) -> Value {
    json!({"label": label, "kind": kind, "detail": detail})
}

/// Splits comma-separated `items` and appends one `CompletionItem` per entry into `out`.
fn push_csv_completions(out: &mut Vec<Value>, items: &str, kind: K, detail: &str) {
    out.extend(
        items
            .split(',')
            .map(|label| completion_item(label, kind, detail)),
    );
}

/// Extracts contiguous leading `///` / `//` or `/* ... */` doc comments immediately above `decl_start`.
fn extract_doc_comment(t: &str, decl_start: usize) -> Option<String> {
    let before = t.get(..decl_start)?.trim_end_matches([' ', '\t']);
    if let Some(end_blk) = before.trim_end().strip_suffix("*/")
        && let Some(idx) = end_blk.rfind("/*")
    {
        let raw = end_blk[idx + 2..].trim_start_matches('*').trim();
        let cleaned: Vec<_> = raw
            .lines()
            .map(|l| l.trim().trim_start_matches('*').trim())
            .filter(|l| !l.is_empty())
            .collect();
        if !cleaned.is_empty() {
            return Some(cleaned.join("\n"));
        }
    }
    let mut lines_rev = Vec::new();
    for line in before.lines().rev() {
        let tr = line.trim();
        if tr.is_empty() {
            if lines_rev.is_empty() {
                continue;
            }
            break;
        }
        if let Some(rest) = tr.strip_prefix("///").or_else(|| tr.strip_prefix("//")) {
            let c = rest.trim();
            // Skip section-divider banners like `// --- Foo ---`
            if c.starts_with("---") && c.ends_with("---") {
                break;
            }
            lines_rev.push(c);
        } else {
            break;
        }
    }
    if lines_rev.is_empty() {
        return None;
    }
    lines_rev.reverse();
    Some(lines_rev.join("\n"))
}

/// Streaming 1-token lookahead cursor for [`scan_decls`] (zero intermediate `Vec` allocation).
struct TokenCursor<'a> {
    text: &'a str,
    pos: usize,
    peeked: Option<(&'a str, ByteSpan)>,
}

impl<'a> TokenCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            pos: 0,
            peeked: None,
        }
    }

    fn scan_next(&mut self) -> Option<(&'a str, ByteSpan)> {
        let b = self.text.as_bytes();
        while self.pos < b.len() {
            let s = self.pos;
            let r = &self.text[s..];
            let c = b[s];
            self.pos += 1;
            if c.is_ascii_whitespace() {
                continue;
            } else if r.starts_with("//") {
                self.pos = s + r.find('\n').unwrap_or(r.len());
                continue;
            } else if r.starts_with("/*") {
                let mut depth = 1u32;
                self.pos += 1;
                while self.pos < b.len() && depth > 0 {
                    if b[self.pos..].starts_with(b"/*") {
                        depth += 1;
                        self.pos += 2;
                    } else if b[self.pos..].starts_with(b"*/") {
                        depth -= 1;
                        self.pos += 2;
                    } else {
                        self.pos += 1;
                    }
                }
                continue;
            } else if c == b'"' {
                while self.pos < b.len() && b[self.pos] != b'"' {
                    if b[self.pos] == b'\\' && self.pos + 1 < b.len() {
                        self.pos += 2;
                    } else {
                        self.pos += 1;
                    }
                }
                self.pos = (self.pos + 1).min(b.len());
            } else if is_ident_byte(c) {
                while b.get(self.pos).is_some_and(|&x| is_ident_byte(x)) {
                    self.pos += 1;
                }
            } else if c >= 0x80 {
                while self.pos < b.len() && (b[self.pos] & 0xC0) == 0x80 {
                    self.pos += 1;
                }
            }
            return Some((&self.text[s..self.pos], s..self.pos));
        }
        None
    }

    fn next_tok(&mut self) -> Option<(&'a str, ByteSpan)> {
        if let Some(tok) = self.peeked.take() {
            Some(tok)
        } else {
            self.scan_next()
        }
    }

    fn peek_word(&mut self) -> Option<&'a str> {
        if self.peeked.is_none() {
            self.peeked = self.scan_next();
        }
        self.peeked.as_ref().map(|(w, _)| *w)
    }
}

/// Scans raw Kratu source `t` into top-level [`Decl`] records for document symbols,
/// go-to-definition, variant completion, and leading `///` doc comments.
///
/// # Constraints & Order of Operations
/// Operates purely lexically via [`TokenCursor`] (skipping comments, nested `/* ... */` blocks,
/// string literals, and `extern` declarations) so symbol outlines and navigation keep working
/// even when the buffer fails to parse or type-check, and never slices across multi-byte UTF-8
/// boundaries.
/// Consumes an attribute name and optional `(...)` argument list after `@`, returning
/// `true` if the attribute was `@default`.
fn skip_attr_after_at(cur: &mut TokenCursor<'_>) -> bool {
    let is_default = cur.peek_word() == Some("default");
    let _ = cur.next_tok();
    if cur.peek_word() == Some("(") {
        let mut pr = 0i32;
        while let Some((x, _)) = cur.next_tok() {
            pr += i32::from(x == "(") - i32::from(x == ")");
            if pr <= 0 {
                break;
            }
        }
    }
    is_default
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn scan_decls(t: &str) -> Vec<Decl> {
    let mut cur = TokenCursor::new(t);
    let (mut out, mut attr_start) = (Vec::<Decl>::new(), None::<usize>);
    while let Some((w, sp)) = cur.next_tok() {
        if w == "@" {
            attr_start.get_or_insert(sp.start);
            let _ = skip_attr_after_at(&mut cur);
        } else if w == "extern" {
            while let Some((x, _)) = cur.next_tok() {
                if x == ";" {
                    break;
                }
            }
            attr_start = None;
        } else if let Some((k, symbol_kind)) = decl_kind(w, cur.peek_word()) {
            if k == "entity event" {
                let _ = cur.next_tok();
            }
            let ks = attr_start.take().unwrap_or(sp.start);
            let doc_comment = extract_doc_comment(t, ks);
            let st = out.len();
            if k == "on" && matches!(cur.peek_word(), Some("add" | "remove")) {
                let _ = cur.next_tok();
            }
            if k == "on" && matches!(cur.peek_word(), Some("(" | "<")) {
                let _ = cur.next_tok();
            }
            while let Some((n, nsp)) = cur.next_tok() {
                out.push(Decl {
                    kind: k,
                    symbol_kind,
                    name: n.into(),
                    name_span: nsp.clone(),
                    full_span: ks..nsp.end,
                    variants: vec![],
                    doc: doc_comment.clone(),
                });
                if k != "tag" || cur.peek_word() != Some(",") {
                    break;
                }
                let _ = cur.next_tok();
            }
            let is_en = matches!(k, "state" | "substate" | "fsm" | "enum");
            let (mut br, mut en, mut def) = (0i32, is_en, false);
            let mut end_byte = sp.end;
            while let Some((x, xsp)) = cur.next_tok() {
                br += i32::from(x == "{") - i32::from(x == "}");
                if br == 0 && (x == ";" || x == "}") {
                    end_byte = xsp.end;
                    break;
                } else if br == 1 && en && x == "transition" {
                    en = false;
                } else if br == 1 && en && x == "@" {
                    def = skip_attr_after_at(&mut cur);
                } else if br == 1
                    && en
                    && x.as_bytes()
                        .first()
                        .is_some_and(|c| c.is_ascii_alphabetic())
                {
                    if let Some(d) = out.last_mut() {
                        d.variants.push((x.into(), def));
                    }
                    def = false;
                }
            }
            out[st..]
                .iter_mut()
                .for_each(|d| d.full_span.end = end_byte.max(d.full_span.end));
        } else {
            attr_start = None;
        }
    }
    out
}

/// Maps a declaration keyword (`w`, plus lookahead `nxt` for `entity event`) to its display
/// label and LSP `SymbolKind` numeric discriminant.
fn decl_kind(w: &str, nxt: Option<&str>) -> Option<(&'static str, u8)> {
    const SYMBOL_KINDS: [u8; 10] = [2, 23, 20, 19, 10, 11, 24, 14, 12, 3];
    if w == "entity" && nxt == Some("event") {
        return Some(("entity event", 24));
    }
    let e = DECL_KINDS.split(',').find(|s| &s[1..] == w)?;
    Some((&e[1..], SYMBOL_KINDS[(e.as_bytes()[0] - b'0') as usize]))
}

/// Comma-separated `MouseButton::*` variants offered after `MouseButton::`.
const MOUSE_BUTTON_VARIANTS: &str = "Left,Right,Middle,Back,Forward";
/// Comma-separated `debug::*` gizmo helpers offered after `debug::`.
const DEBUG_GIZMO_FNS: &str = "gizmo_line,gizmo_sphere,gizmo_aabb";
/// Indexed table of Kratu declaration keywords (`"<SymbolKindIdx><keyword>"`) for [`decl_kind`].
const DECL_KINDS: &str = "0module,1component,2tag,3resource,4state,4substate,4fsm,5relation,6event,1message,1struct,4enum,7const,8sys,6on,9schedule,8fn";
/// Semicolon-delimited `"<label>\t<detail>"` fluent query methods offered after `.`.
const FLUENT_METHODS: &str = "with<T>()\tPresence filter;without<T>()\tExclusion filter;changed<T>()\tChange-tick filter;added<T>()\tAdded-tick filter;entity(e)\tSingle-entity Slot 5 lookup;named(\"name\")\tEntityName filter;filter(|c| )\tRow predicate filter;probe(\"label\")\tDev telemetry probe;update(|c| { })\tMutable chunk sink;for_each(|c| { })\tRead-only command sink;spawn(|c| { })\tBatch spawn sink;despawn()\tDespawn entities;trigger(|c| )\tTrigger event sink;send(|c| )\tSend message sink;reduce(init, |acc, c| )\tFold over rows;count()\tCount matched rows;any(|c| )\tShort-circuit predicate";
/// Comma-separated built-in math intrinsics offered in general expression completion.
const MATH_INTRINSICS: &str = "abs,min,max,clamp,mix,sqrt,sin,cos,dot,cross,length,normalize";
/// Comma-separated qualified built-in enum/debug shortcuts offered in general completion.
const BUILTIN_SNIPPETS: &str = "Key::Space,Key::Enter,Key::Escape,MouseButton::Left,MouseButton::Right,debug::gizmo_line,debug::gizmo_sphere,debug::gizmo_aabb";
/// Comma-separated Kratu ECS keywords and built-in macros offered in general completion.
const KEYWORD_ITEMS: &str = "query,messages,spawn,spawn_batch,insert,remove,despawn,set_state,in_state,add_relation,remove_relation,trigger,send,info!,warn!,error!,debug!,trace!,assert!";
/// Comma-separated `Key::*` variants offered after `Key::`.
const KEY_VARIANTS: &str = "A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z,Digit0,Digit1,Digit2,Digit3,Digit4,Digit5,Digit6,Digit7,Digit8,Digit9,Up,Down,Left,Right,ArrowUp,ArrowDown,ArrowLeft,ArrowRight,Space,Enter,Escape,Backspace,Tab,ShiftLeft,ShiftRight,ControlLeft,ControlRight,AltLeft,AltRight,SuperLeft,SuperRight,F1,F2,F3,F4,F5,F6,F7,F8,F9,F10,F11,F12,Minus,Equal,BracketLeft,BracketRight,Backslash,Semicolon,Quote,Backquote,Comma,Period,Slash,Delete,Home,End,PageUp,PageDown,CapsLock";
