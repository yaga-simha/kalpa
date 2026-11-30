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
/// Optional `<module>.kratu.layout` JSON sidecar read/write helpers for visual canvas coordinates.
pub mod layout_sidecar;
/// Static built-in Kalpa [`HostSchema`] mirror and `.kalpa/schema_manifest.json` mtime cache.
pub mod schema;
#[cfg(test)]
mod tests;

use docs::{
    attr_doc, builtin_symbol_doc, contextual_keyword_doc, fmt_card, hard_keyword_doc,
    host_type_extra, macro_doc, method_doc,
};
use kratu::{DisabledFeatureSymbol, HostItemKind, Severity, mir::*};
use lsp_server::{Connection, Message, Notification, Response};
use lsp_types::{CompletionItemKind as K, Position};
use schema::{ManifestSchemaCache, uri_to_path};
use serde_json::{Value, json};
use std::{
    cell::OnceCell,
    collections::{HashMap, HashSet},
    fmt::Write as _,
    ops::Range,
    path::PathBuf,
    sync::{Arc, OnceLock},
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
    let init_params = conn.initialize(caps)?;
    let mut state = LspState::new();
    state.apply_initialize_params(&init_params);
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

/// Fast FNV-1a 64-bit hash for declaration name indexing (zero `String` key clones).
fn fnv1a_str(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Builds a byte-offset index of every line start in `text`.
fn build_line_starts(text: &str) -> Vec<usize> {
    let mut line_starts = Vec::with_capacity(text.len() / 32 + 8);
    line_starts.push(0);
    for (i, &b) in text.as_bytes().iter().enumerate() {
        if b == b'\n' {
            line_starts.push(i + 1);
        }
    }
    line_starts
}

/// Scans `t` once to collect non-overlapping comment and string literal exclusion spans
/// matching [`code_context_start`] semantics exactly, enabling `O(log K)` hover/definition checks.
fn scan_excluded_spans(t: &str) -> Vec<ByteSpan> {
    let b = t.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let Some(rel) = b[i..]
            .iter()
            .position(|&c| c == b'/' || c == b'"' || c >= 0x80)
        else {
            break;
        };
        i += rel;
        if b[i..].starts_with(b"//") {
            let start = i;
            if let Some(rel_nl) = b[i..].iter().position(|&c| c == b'\n') {
                let end = (i + rel_nl + 1).min(b.len());
                spans.push(start..end);
                i = end;
            } else {
                // Unterminated line comment at EOF: `target <= b.len()` is inside the comment.
                spans.push(start..(b.len() + 1));
                break;
            }
        } else if b[i..].starts_with(b"/*") {
            let start = i;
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
            spans.push(start..i);
        } else if b[i] == b'"' {
            let start = i;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += 1 + usize::from(b[i] == b'\\');
            }
            if i < b.len() {
                let end = i + 1;
                spans.push(start..end);
                i = end;
            } else {
                // Unclosed string literal at EOF: `target <= b.len()` is inside the string.
                spans.push(start..(b.len() + 1));
                break;
            }
        } else if b[i] >= 0x80 {
            i += 1;
            while i < b.len() && (b[i] & 0xC0) == 0x80 {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    spans
}

/// Cached per-URI parsed CST, latest valid MIR, and lazily computed IDE indices
/// (`line_starts`, `decls`, hash index, CST fallbacks, excluded comment/string spans, and
/// pre-built JSON caches).
///
/// Keeping secondary indices lazy avoids scanning or allocating them during hot `didChange`
/// keystrokes that only publish diagnostics.
struct DocumentState {
    parsed: kratu::ParseOutput,
    line_starts: OnceCell<Vec<usize>>,
    mir: Option<MirModule>,
    decls: OnceCell<Vec<Decl>>,
    decl_index: OnceCell<Vec<(u64, u32)>>,
    destructured_scopes: OnceCell<Vec<kratu::syntax::DestructuredClosureScope>>,
    cst_fallback: OnceCell<kratu::syntax::CstLspFallback>,
    excluded_spans: OnceCell<Vec<ByteSpan>>,
    symbols_json: OnceCell<Value>,
    decl_completions: OnceCell<Vec<Value>>,
}
impl DocumentState {
    /// Returns the document's UTF-8 source text (owned inside `parsed`).
    #[inline]
    fn text(&self) -> &str {
        &self.parsed.source
    }
    /// Returns the lazily computed byte-offset table of line starts.
    #[inline]
    fn line_starts(&self) -> &[usize] {
        self.line_starts
            .get_or_init(|| build_line_starts(self.text()))
    }
    /// Returns the top-level declarations, scanned lazily on first symbol/hover/completion/definition request.
    #[inline]
    fn decls(&self) -> &[Decl] {
        self.decls.get_or_init(|| scan_decls(self.text()))
    }
    /// Looks up the first declaration matching `name` in `O(log N)` using a lazy sorted FNV-1a index.
    fn find_decl(&self, name: &str) -> Option<&Decl> {
        let decls = self.decls();
        if decls.len() <= 16 {
            return decls.iter().find(|d| d.name == name);
        }
        let idx = self.decl_index.get_or_init(|| {
            let mut entries: Vec<(u64, u32)> = decls
                .iter()
                .enumerate()
                .map(|(i, d)| (fnv1a_str(&d.name), i as u32))
                .collect();
            entries.sort_unstable();
            entries
        });
        let h = fnv1a_str(name);
        let mut pos = idx.partition_point(|&(eh, _)| eh < h);
        while let Some(&(eh, di)) = idx.get(pos) {
            if eh != h {
                break;
            }
            if let Some(d) = decls.get(di as usize)
                && d.name == name
            {
                return Some(d);
            }
            pos += 1;
        }
        None
    }
    /// Returns lazily extracted destructured closure scopes (`|(a, b)|`).
    #[inline]
    fn destructured_scopes(&self) -> &[kratu::syntax::DestructuredClosureScope] {
        self.destructured_scopes
            .get_or_init(|| kratu::syntax::collect_destructured_closure_scopes(&self.parsed))
    }
    /// Returns lazily extracted CST fallback metadata for mid-edit hover & completion.
    #[inline]
    fn cst_fallback(&self) -> &kratu::syntax::CstLspFallback {
        self.cst_fallback
            .get_or_init(|| kratu::syntax::collect_cst_lsp_fallback(&self.parsed))
    }
    /// Returns lazily scanned comment/string exclusion spans for `O(log K)` `code_context_start`.
    #[inline]
    fn excluded_spans(&self) -> &[ByteSpan] {
        self.excluded_spans
            .get_or_init(|| scan_excluded_spans(self.text()))
    }
    /// Returns cached completion items for non-`module` top-level declarations.
    fn decl_completions(&self) -> &[Value] {
        self.decl_completions.get_or_init(|| {
            let decls = self.decls();
            let mut out = Vec::with_capacity(decls.len());
            for d in decls {
                if d.kind != "module" {
                    out.push(completion_item(&d.name, K::VARIABLE, d.kind));
                }
            }
            out
        })
    }
    /// Looks up a destructured closure parameter binding (`|(my_pos, my_sh)|`) enclosing `byte`.
    fn destructured_binding_at(&self, byte: usize, name: &str) -> Option<(&str, &'static str)> {
        self.destructured_binding_span_at(byte, name)
            .map(|(_, ty, acc)| (ty, acc))
    }
    /// Looks up a destructured closure parameter binding enclosing `byte`, with closure span length.
    fn destructured_binding_span_at(
        &self,
        byte: usize,
        name: &str,
    ) -> Option<(usize, &str, &'static str)> {
        self.destructured_scopes()
            .iter()
            .filter(|s| s.span.start <= byte && byte <= s.span.end)
            .filter_map(|s| {
                s.bindings
                    .iter()
                    .find(|(b, _, _)| b == name)
                    .map(|(_, ty, acc)| (s.span.len(), ty.as_str(), *acc))
            })
            .min_by_key(|(len, _, _)| *len)
    }
    /// Looks up a local/parameter binding extracted from the CST enclosing `byte`.
    fn cst_local_at(&self, byte: usize, name: &str) -> Option<&kratu::syntax::CstLocalBinding> {
        self.cst_fallback()
            .local_bindings
            .iter()
            .rev()
            .filter(|b| b.scope_span.start <= byte && byte <= b.scope_span.end && b.name == name)
            .min_by_key(|b| b.scope_span.len())
    }
    /// Looks up the innermost CST lexical binding scope for `name` enclosing `byte`.
    fn innermost_binding_scope(
        &self,
        byte: usize,
        name: &str,
    ) -> Option<&kratu::syntax::CstBindingScope> {
        self.cst_fallback()
            .binding_scopes
            .iter()
            .rev()
            .filter(|b| b.scope_span.start <= byte && byte <= b.scope_span.end && b.name == name)
            .min_by_key(|b| b.scope_span.len())
    }
    /// Returns `true` when `byte` falls on an `on_enter`/`tick`/`on_exit` `FsmHook` keyword.
    fn is_fsm_hook_kw_at(&self, byte: usize) -> bool {
        self.cst_fallback()
            .fsm_hook_kw_spans
            .iter()
            .any(|sp| sp.start <= byte && byte < sp.end)
    }
    /// Looks up a non-destructured query cursor scope (`|c|`) enclosing `byte`.
    fn cst_cursor_scope_at(
        &self,
        byte: usize,
        cursor: &str,
    ) -> Option<&kratu::syntax::CstCursorScope> {
        self.cst_fallback()
            .cursor_scopes
            .iter()
            .filter(|s| s.span.start <= byte && byte <= s.span.end && s.cursor_name == cursor)
            .min_by_key(|s| s.span.len())
    }
    /// Returns the enclosing cursor scope when `name` is an active query cursor (not shadowed by an inner `let`).
    fn is_cursor_at(&self, byte: usize, name: &str) -> Option<&kratu::syntax::CstCursorScope> {
        let cs = self.cst_cursor_scope_at(byte, name)?;
        if let Some(lb) = self.cst_local_at(byte, name)
            && lb.scope_span.len() < cs.span.len()
        {
            return None;
        }
        if let Some(s) = self.innermost_binding_scope(byte, name)
            && s.scope_span.len() < cs.span.len()
        {
            return None;
        }
        Some(cs)
    }
    /// Looks up a query term type by binding name in any cursor scope enclosing `byte`.
    fn cst_query_term_at(
        &self,
        byte: usize,
        binding: &str,
    ) -> Option<&(String, String, &'static str)> {
        self.cst_fallback()
            .cursor_scopes
            .iter()
            .filter(|s| s.span.start <= byte && byte <= s.span.end)
            .min_by_key(|s| s.span.len())
            .and_then(|s| s.terms.iter().find(|(b, _, _)| b == binding))
    }
    /// Looks up CST-extracted field `(name, type)` pairs for `type_name`.
    fn cst_type_fields(&self, type_name: &str) -> Option<&[(String, String)]> {
        self.cst_fallback()
            .type_fields
            .iter()
            .find(|(n, _)| n == type_name)
            .map(|(_, fs)| fs.as_slice())
    }
    /// Looks up a field declaration or struct-literal initializer `(span, owner_ty, field_name)` enclosing `byte`.
    fn cst_field_decl_at(&self, byte: usize, name: &str) -> Option<&(ByteSpan, String, String)> {
        self.cst_fallback()
            .field_decls
            .iter()
            .find(|(sp, _, fnm)| sp.start <= byte && byte <= sp.end && fnm == name)
    }
    /// Returns the cached LSP `documentSymbol` JSON array, building it once from [`Self::decls`].
    fn symbols_value(&self) -> &Value {
        self.symbols_json.get_or_init(|| {
            let decls = self.decls();
            let ls = self.line_starts();
            let txt = self.text();
            let mut items = Vec::with_capacity(decls.len());
            for d in decls {
                items.push(json!({
                    "name": d.name,
                    "detail": d.kind,
                    "kind": d.symbol_kind,
                    "range": span_to_range(ls, txt, &d.full_span),
                    "selectionRange": span_to_range(ls, txt, &d.name_span),
                }));
            }
            Value::Array(items)
        })
    }
    /// Looks up the extracted user doc comment attached to declaration `name`, if any.
    fn user_doc(&self, name: &str) -> Option<&str> {
        self.find_decl(name).and_then(|d| d.doc.as_deref())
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
    let slice = &text[line_starts[ln]..b];
    let col = if slice.is_ascii() {
        slice.len() as u32
    } else {
        slice.encode_utf16().count() as u32
    };
    Position::new(ln as u32, col)
}

/// Converts a UTF-8 byte span `span` into an LSP JSON `{ "start": ..., "end": ... }` range.
fn span_to_range(line_starts: &[usize], text: &str, span: &ByteSpan) -> Value {
    let st = byte_to_position(line_starts, text, span.start);
    let en = byte_to_position(line_starts, text, span.end.max(span.start));
    json!({
        "start": { "line": st.line, "character": st.character },
        "end": { "line": en.line, "character": en.character }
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
    if sl.is_ascii() {
        return line_starts[ln] + (pos.character as usize).min(sl.len());
    }
    let mut utf16_col = 0u32;
    for (i, ch) in sl.char_indices() {
        if utf16_col >= pos.character {
            return line_starts[ln] + i;
        }
        utf16_col += ch.len_utf16() as u32;
    }
    line_starts[ln] + sl.len()
}

/// Mutable server state holding the mtime-cached [`HostSchema`] and open per-URI [`DocumentState`] entries.
pub struct LspState {
    schema_cache: ManifestSchemaCache,
    docs: HashMap<String, DocumentState>,
    general_completions: OnceCell<Vec<Value>>,
}

impl Default for LspState {
    fn default() -> Self {
        Self::new()
    }
}

impl LspState {
    /// Initializes server state with [`ManifestSchemaCache`] (defaulting to [`schema::cached_host_schema`])
    /// and an empty open-document map.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn new() -> Self {
        Self {
            schema_cache: ManifestSchemaCache::new(),
            docs: HashMap::new(),
            general_completions: OnceCell::new(),
        }
    }

    /// Extracts `workspaceFolders` / `rootUri` / `rootPath` from LSP `initialize` parameters
    /// so `.kalpa/schema_manifest.json` can be discovered from the workspace root.
    pub fn apply_initialize_params(&mut self, params: &Value) {
        let mut roots: Vec<PathBuf> = Vec::new();
        if let Some(folders) = params["workspaceFolders"].as_array() {
            for f in folders {
                if let Some(uri) = f["uri"].as_str()
                    && let Some(p) = uri_to_path(uri)
                {
                    roots.push(p);
                }
            }
        }
        if let Some(uri) = params["rootUri"].as_str()
            && let Some(p) = uri_to_path(uri)
            && !roots.contains(&p)
        {
            roots.push(p);
        }
        if let Some(raw) = params["rootPath"].as_str() {
            let p = PathBuf::from(raw);
            if !roots.contains(&p) {
                roots.push(p);
            }
        }
        if !roots.is_empty() {
            self.schema_cache.set_workspace_roots(roots);
            self.general_completions.take();
        }
    }

    /// Returns a reference to the currently active [`HostSchema`].
    pub fn active_schema(&self) -> &HostSchema {
        self.schema_cache.active_schema()
    }

    /// Returns the number of times `.kalpa/schema_manifest.json` has been parsed from disk.
    pub fn manifest_load_count(&self) -> u64 {
        self.schema_cache.manifest_load_count()
    }

    /// Returns the total number of times `.kalpa/schema_manifest.json` disk loads were attempted.
    pub fn manifest_read_attempts(&self) -> u64 {
        self.schema_cache.manifest_read_attempts()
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
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    pub fn upsert(&mut self, uri: String, text: String) -> Vec<Value> {
        self.upsert_with_probe(&uri, &text, true)
    }

    /// Re-parses and analyzes `text` for `uri`, optionally re-probing missing `.kalpa/schema_manifest.json`.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn upsert_with_probe(&mut self, uri: &str, text: &str, reprobe_if_missing: bool) -> Vec<Value> {
        let prev_schema_ptr = Arc::as_ptr(self.schema_cache.active_schema());
        let schema = Arc::clone(self.schema_cache.resolve_for_uri(uri, reprobe_if_missing));
        if Arc::as_ptr(&schema) != prev_schema_ptr {
            self.general_completions.take();
        }
        let mut parsed = kratu::parse(text);
        let prev = self.docs.get_mut(uri).and_then(|d| d.mir.take());
        let (mir, raw) = match kratu::sema::analyze_with_warnings(&parsed, &schema) {
            Ok((m, w)) => {
                let mut diags = std::mem::take(&mut parsed.diagnostics);
                if !w.is_empty() {
                    diags.extend(w);
                }
                (Some(m), diags)
            }
            Err(e) => {
                parsed.diagnostics.clear();
                (prev, e)
            }
        };
        let line_starts = OnceCell::new();
        let diags = if raw.is_empty() {
            Vec::new()
        } else {
            let ls = line_starts.get_or_init(|| build_line_starts(&parsed.source));
            raw.iter()
                .map(|d| diagnostic_to_json(uri, ls, &parsed.source, d, &schema))
                .collect()
        };
        let doc = DocumentState {
            parsed,
            line_starts,
            mir,
            decls: OnceCell::new(),
            decl_index: OnceCell::new(),
            destructured_scopes: OnceCell::new(),
            cst_fallback: OnceCell::new(),
            excluded_spans: OnceCell::new(),
            symbols_json: OnceCell::new(),
            decl_completions: OnceCell::new(),
        };
        if let Some(slot) = self.docs.get_mut(uri) {
            *slot = doc;
        } else {
            self.docs.insert(uri.to_owned(), doc);
        }
        diags
    }

    /// Handles `textDocument/{didOpen, didChange, didSave, didClose}` notifications.
    ///
    /// # Outcomes
    /// Returns `Some(PublishDiagnosticsParams JSON)` to publish updated diagnostics (or clears
    /// diagnostics on `didClose`), or `None` for unhandled notifications or malformed params.
    pub fn handle_notification(&mut self, method: &str, params: &Value) -> Option<Value> {
        let uri = params["textDocument"]["uri"].as_str()?;
        let diags = match method.strip_prefix("textDocument/")? {
            "didClose" => {
                self.docs.remove(uri);
                return Some(json!({"uri": uri, "diagnostics": []}));
            }
            "didOpen" => {
                let text = params["textDocument"]["text"].as_str()?;
                self.upsert_with_probe(uri, text, true)
            }
            "didChange" => {
                let changes = params["contentChanges"].as_array()?;
                let text = changes.last()?["text"].as_str()?;
                self.upsert_with_probe(uri, text, false)
            }
            "didSave" => {
                if let Some(text) = params["text"].as_str() {
                    self.upsert_with_probe(uri, text, true)
                } else {
                    let cached = self.docs.get(uri).map(|d| d.text().to_owned())?;
                    self.upsert_with_probe(uri, &cached, true)
                }
            }
            _ => return None,
        };
        Some(json!({"uri": uri, "diagnostics": diags}))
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
        let byte = position_to_byte(doc.line_starts(), doc.text(), pos);
        if method == "completion" {
            return Some(Value::Array(self.complete(doc, byte)?));
        }
        let tok = hover_token_indexed(doc.text(), doc.excluded_spans(), byte)?;
        if method == "hover" {
            let v = hover_md(self.active_schema(), doc, &tok, byte)?;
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
        let text = doc.text();
        let before_cursor = text.get(..byte)?;
        let before_ident = before_cursor.trim_end_matches(is_ident_char);
        let mut out = Vec::new();
        if let Some(rest) = before_ident.strip_suffix('.').filter(|r| !r.ends_with('.')) {
            let receiver = tail_id(rest);
            if !receiver.is_empty() || rest.trim_end().ends_with(']') {
                self.push_dot_member_completions(&mut out, doc, byte, rest, receiver);
            }
            if out.is_empty() {
                out.extend(cached_fluent_completions().iter().cloned());
            }
        } else if before_ident.ends_with("..") {
            for d in doc.decls().iter().filter(|d| d.kind == "prefab") {
                let sig = prefab_sig_header(text, d);
                out.push(completion_item(&d.name, K::STRUCT, &sig));
            }
        } else if before_ident.trim_end().ends_with("observe(") {
            let mut seen_obs = HashSet::<String>::new();
            if let Some(m) = &doc.mir {
                for obs in &m.observers {
                    if obs.kind == MirObserverKind::Entity && seen_obs.insert(obs.name.clone()) {
                        out.push(completion_item(
                            &obs.name,
                            K::EVENT,
                            &format!("on {}({})", obs.target_name, obs.name),
                        ));
                    }
                }
            }
            for d in doc.decls().iter().filter(|d| d.kind == "on") {
                if seen_obs.insert(d.name.clone()) {
                    out.push(completion_item(&d.name, K::EVENT, "entity observer template"));
                }
            }
        } else if let Some(rest) = before_ident.strip_suffix("::") {
            match tail_id(rest) {
                "kalpa" => out.push(completion_item(
                    "prelude",
                    K::MODULE,
                    "standard Kalpa host prelude",
                )),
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
                "vec4" => {
                    push_csv_completions(&mut out, "ZERO,ONE,X,Y,Z,W", K::CONSTANT, "math constant")
                }
                "quat" | "mat4" => {
                    push_csv_completions(&mut out, "IDENTITY", K::CONSTANT, "math constant")
                }
                prefix => {
                    if let Some(d) = doc.find_decl(prefix) {
                        out.extend(
                            d.variants
                                .iter()
                                .map(|(v, _)| completion_item(v, K::ENUM_MEMBER, d.kind)),
                        );
                    }
                    let mod_prefix = format!("{prefix}::");
                    for f in &self.active_schema().extern_fns {
                        if let Some(fn_name) = f.path.strip_prefix(&mod_prefix) {
                            out.push(completion_item(fn_name, K::FUNCTION, "extern fn"));
                        }
                    }
                }
            }
        } else {
            let base = self
                .general_completions
                .get_or_init(|| build_general_static_completions(self.active_schema()));
            let decl_items = doc.decl_completions();
            out.reserve(base.len() + decl_items.len() + 8);
            out.extend(base.iter().cloned());
            out.extend(decl_items.iter().cloned());
            push_local_bindings(&mut out, doc, byte, before_cursor);
            if let Some(d) = enclosing_callable(doc, byte)
                && d.kind == "fsm"
                && let Some(slice) = text.get(d.full_span.start..byte)
            {
                let mut br = 0i32;
                let mut in_transition = false;
                let mut cur = TokenCursor::new(slice);
                while let Some((tok, _)) = cur.next_tok() {
                    if br == 1 && tok == "transition" {
                        in_transition = true;
                    } else if br == 1 && tok == ";" {
                        in_transition = false;
                    }
                    br += i32::from(tok == "{") - i32::from(tok == "}");
                }
                if br == 1 {
                    out.push(completion_item(
                        "transition",
                        K::KEYWORD,
                        "fsm transition rule",
                    ));
                } else if br == 2 && !in_transition {
                    for kw in ["on_enter", "tick", "on_exit"] {
                        out.push(completion_item(
                            kw,
                            K::KEYWORD,
                            "fsm variant lifecycle hook",
                        ));
                    }
                }
            }
        }
        Some(out)
    }

    /// Appends fields/methods for a known dot-access `receiver` (`c.tf.`, `c.p.sub.`, `input.`, `c.`).
    fn push_dot_member_completions(
        &self,
        out: &mut Vec<Value>,
        doc: &DocumentState,
        byte: usize,
        rest: &str,
        receiver: &str,
    ) {
        let enclosing_name = enclosing_callable(doc, byte).map(|d| d.name.as_str());
        let (chain, has_non_id_prefix) = extract_dot_chain_with_prefix(rest);
        let is_chained_member = chain.len() >= 2
            || has_non_id_prefix
            || chain.first().is_some_and(|s| s.index_depth > 0);
        let schema = self.active_schema();
        let owner_ty: Option<String> = if chain.len() >= 2
            || chain.first().is_some_and(|s| s.index_depth > 0)
        {
            resolve_chain_owner_type(doc, schema, enclosing_name, byte, &chain, has_non_id_prefix)
        } else if has_non_id_prefix {
            doc.mir
                .as_ref()
                .and_then(|m| {
                    resolve_receiver_type(
                        m,
                        enclosing_name,
                        receiver,
                        doc.innermost_binding_scope(byte, receiver)
                            .and_then(|s| s.mir_decl_ordinal),
                        false,
                    )
                })
                .or_else(|| {
                    doc.cst_query_term_at(byte, receiver)
                        .map(|(_, ty, _)| ty.clone())
                })
        } else if doc.is_cursor_at(byte, receiver).is_some() {
            None
        } else {
            resolve_non_term_root(doc, enclosing_name, byte, receiver)
        };

        if let Some(ref tn) = owner_ty {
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
            push_type_field_completions(out, doc, schema, tn);
            return;
        }

        // Row binding `c.` inside `query(...)` closures (not chained after `).` / `>.`).
        if !is_chained_member {
            if let Some(m) = &doc.mir {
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
            } else if let Some(cs) = doc.is_cursor_at(byte, receiver) {
                for (binding, comp_name, _) in &cs.terms {
                    out.push(completion_item(binding, K::FIELD, comp_name));
                }
            }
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
    let d = doc
        .find_decl(tok.word)
        .or_else(|| tok.qual.and_then(|(s, _)| doc.find_decl(s)))?;
    Some(json!({"uri": uri, "range": span_to_range(doc.line_starts(), doc.text(), &d.name_span)}))
}

/// Returns the nearest enclosing `sys`, `on`, `fn`, `fsm`, or `prefab` declaration starting before `byte`.
fn enclosing_callable(doc: &DocumentState, byte: usize) -> Option<&Decl> {
    let decls = doc.decls();
    let end = decls.partition_point(|d| d.full_span.start <= byte);
    decls[..end]
        .iter()
        .rev()
        .find(|d| matches!(d.kind, "sys" | "on" | "fn" | "fsm" | "prefab"))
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

#[cfg(test)]
fn cached_general_static_completions(s: &HostSchema) -> Arc<Vec<Value>> {
    Arc::new(build_general_static_completions(s))
}

fn build_general_static_completions(s: &HostSchema) -> Vec<Value> {
    let mut out = Vec::with_capacity(
        s.components.len()
            + s.structs.len()
            + s.resources.len()
            + s.events.len()
            + s.messages.len()
            + s.extern_fns.len()
            + 48,
    );
    let host_types = s
        .components
        .iter()
        .chain(&s.structs)
        .chain(&s.resources)
        .chain(&s.events)
        .chain(&s.messages);
    out.extend(host_types.map(|t| completion_item(&t.name, K::STRUCT, "host type")));
    out.extend(
        s.extern_fns
            .iter()
            .map(|f| completion_item(&f.path, K::FUNCTION, "extern fn")),
    );
    push_csv_completions(&mut out, MATH_INTRINSICS, K::FUNCTION, "math intrinsic");
    push_csv_completions(&mut out, BUILTIN_SNIPPETS, K::CONSTANT, "built-in");
    push_csv_completions(&mut out, KEYWORD_ITEMS, K::KEYWORD, "keyword");
    out
}

fn mir_struct_or_array_name(ty: &MirType) -> Option<String> {
    match ty {
        MirType::Struct { name, .. }
        | MirType::TaggedEnum { name, .. }
        | MirType::OpaqueResource(name) => Some(name.clone()),
        MirType::Option(inner) => match inner.as_ref() {
            MirType::Struct { name, .. } | MirType::TaggedEnum { name, .. } => Some(name.clone()),
            _ => None,
        },
        MirType::Array(..) => Some(ty.canonical_name()),
        _ => None,
    }
}

fn mir_struct_name(ty: &MirType) -> Option<String> {
    match ty {
        MirType::Struct { name, .. }
        | MirType::TaggedEnum { name, .. }
        | MirType::OpaqueResource(name) => Some(name.clone()),
        MirType::Option(inner) => match inner.as_ref() {
            MirType::Struct { name, .. } | MirType::TaggedEnum { name, .. } => Some(name.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Resolves a non-query-term variable/binding identifier `receiver` to its type name inside `MirModule`.
fn resolve_non_term_receiver_type(
    m: &MirModule,
    enclosing_name: Option<&str>,
    receiver: &str,
    target_ordinal: Option<usize>,
    prefer_local_over_params: bool,
) -> Option<String> {
    if let Some(name) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == name) {
            if prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&s.body, receiver, target_ordinal)
            {
                return mir_struct_or_array_name(&ty);
            }
            if let Some(p) = s.params.iter().find(|p| p.name == receiver) {
                return Some(p.res_name.clone());
            }
            if !prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&s.body, receiver, target_ordinal)
            {
                return mir_struct_or_array_name(&ty);
            }
        }
        if let Some(o) = m
            .observers
            .iter()
            .find(|o| o.name == name || o.target_name == name)
        {
            if prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&o.body, receiver, target_ordinal)
            {
                return mir_struct_or_array_name(&ty);
            }
            if let Some(p) = o.params.iter().find(|p| p.name == receiver) {
                return Some(p.res_name.clone());
            }
            if !prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&o.body, receiver, target_ordinal)
            {
                return mir_struct_or_array_name(&ty);
            }
        }
        if let Some(f) = m.helper_fns.iter().find(|f| f.name == name) {
            if prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&f.body, receiver, target_ordinal)
            {
                return mir_struct_or_array_name(&ty);
            }
            if let Some(ty) = f
                .params
                .iter()
                .find(|(pn, _)| pn == receiver)
                .map(|(_, ty)| ty)
            {
                match ty {
                    MirType::Struct { name: tn, .. } => return Some(tn.clone()),
                    MirType::Array(..) => return Some(ty.canonical_name()),
                    _ => {}
                }
            }
            if !prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&f.body, receiver, target_ordinal)
            {
                return mir_struct_or_array_name(&ty);
            }
        }
    }
    None
}

/// Resolves a variable/binding identifier `receiver` to its type name inside `MirModule`.
fn resolve_receiver_type(
    m: &MirModule,
    enclosing_name: Option<&str>,
    receiver: &str,
    target_ordinal: Option<usize>,
    prefer_local_over_params: bool,
) -> Option<String> {
    if let Some(name) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == name) {
            if prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&s.body, receiver, target_ordinal)
            {
                return mir_struct_name(&ty);
            }
            if let Some(p) = s.params.iter().find(|p| p.name == receiver) {
                return Some(p.res_name.clone());
            }
            if let Some(t) = s
                .queries
                .iter()
                .flat_map(|q| &q.terms)
                .find(|t| t.binding.as_deref() == Some(receiver))
            {
                return Some(t.comp_name.clone());
            }
            if !prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&s.body, receiver, target_ordinal)
            {
                return mir_struct_name(&ty);
            }
        }
        if let Some(o) = m
            .observers
            .iter()
            .find(|o| o.name == name || o.target_name == name)
        {
            if prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&o.body, receiver, target_ordinal)
            {
                return mir_struct_name(&ty);
            }
            if let Some(p) = o.params.iter().find(|p| p.name == receiver) {
                return Some(p.res_name.clone());
            }
            if let Some(t) = o
                .queries
                .iter()
                .flat_map(|q| &q.terms)
                .find(|t| t.binding.as_deref() == Some(receiver))
            {
                return Some(t.comp_name.clone());
            }
            if !prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&o.body, receiver, target_ordinal)
            {
                return mir_struct_name(&ty);
            }
        }
        if let Some(f) = m.helper_fns.iter().find(|f| f.name == name) {
            if prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&f.body, receiver, target_ordinal)
            {
                return mir_struct_name(&ty);
            }
            if let Some(MirType::Struct { name: tn, .. }) = f
                .params
                .iter()
                .find(|(pn, _)| pn == receiver)
                .map(|(_, ty)| ty)
            {
                return Some(tn.clone());
            }
            if !prefer_local_over_params
                && let Some(ty) = find_var_type_in_stmts_ordinal(&f.body, receiver, target_ordinal)
            {
                return mir_struct_name(&ty);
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
            return Some(p.res_name.clone());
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
            return Some(t.comp_name.clone());
        }
    }
    None
}

/// Appends field completion items for `type_name` from `MirModule`, `HostSchema`, and CST fallback.
fn push_type_field_completions(
    out: &mut Vec<Value>,
    doc: &DocumentState,
    schema: &HostSchema,
    type_name: &str,
) {
    if let Some(m) = &doc.mir {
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
        .chain(&schema.structs)
        .chain(&schema.resources)
        .chain(&schema.events)
        .chain(&schema.messages)
    {
        if h.name == type_name {
            for f in &h.fields {
                out.push(completion_item(&f.name, K::FIELD, &f.ty.canonical_name()));
            }
            return;
        }
    }
    if let Some(fs) = doc.cst_type_fields(type_name) {
        for (fname, fty) in fs {
            out.push(completion_item(fname, K::FIELD, fty));
        }
    }
}

/// Appends enclosing `sys`/`on`/`fn` parameter bindings, query term bindings, and `let` locals.
fn push_local_bindings<'a>(
    out: &mut Vec<Value>,
    doc: &'a DocumentState,
    byte: usize,
    before_cursor: &'a str,
) {
    let enclosing = enclosing_callable(doc, byte);
    let mut seen = HashSet::<&'a str>::new();

    for scope in doc
        .destructured_scopes()
        .iter()
        .filter(|s| s.span.start <= byte && byte <= s.span.end)
    {
        for (bname, ty, _) in &scope.bindings {
            if seen.insert(bname.as_str()) {
                out.push(completion_item(bname, K::VARIABLE, ty));
            }
        }
    }

    if let Some(m) = &doc.mir
        && let Some(decl) = enclosing
    {
        if let Some(s) = m.systems.iter().find(|s| s.name == decl.name) {
            for p in &s.params {
                if seen.insert(p.name.as_str()) {
                    out.push(completion_item(&p.name, K::VARIABLE, &p.res_name));
                }
            }
            for t in s.queries.iter().flat_map(|q| &q.terms) {
                if let Some(b) = &t.binding
                    && seen.insert(b.as_str())
                {
                    out.push(completion_item(b, K::VARIABLE, &t.comp_name));
                }
            }
        } else if let Some(o) = m.observers.iter().find(|o| o.name == decl.name) {
            for p in &o.params {
                if seen.insert(p.name.as_str()) {
                    out.push(completion_item(&p.name, K::VARIABLE, &p.res_name));
                }
            }
            for t in o.queries.iter().flat_map(|q| &q.terms) {
                if let Some(b) = &t.binding
                    && seen.insert(b.as_str())
                {
                    out.push(completion_item(b, K::VARIABLE, &t.comp_name));
                }
            }
        } else if let Some(f) = m.helper_fns.iter().find(|f| f.name == decl.name) {
            for (pname, pty) in &f.params {
                if seen.insert(pname.as_str()) {
                    out.push(completion_item(pname, K::VARIABLE, &pty.canonical_name()));
                }
            }
        }
    }

    let min_scope_start = enclosing.map_or(0, |d| d.full_span.start);
    for b in doc.cst_fallback().local_bindings.iter().filter(|b| {
        b.scope_span.start >= min_scope_start
            && b.scope_span.start <= byte
            && byte <= b.scope_span.end
    }) {
        if seen.insert(b.name.as_str()) {
            let detail = if b.is_opt {
                format!("Option<{}>", b.ty_name)
            } else if b.is_res_param {
                if b.is_mut {
                    format!("&mut {}", b.ty_name)
                } else {
                    format!("&{}", b.ty_name)
                }
            } else {
                b.ty_name.clone()
            };
            out.push(completion_item(&b.name, K::VARIABLE, &detail));
        }
    }

    if let Some(decl) = enclosing
        && decl.kind == "prefab"
        && byte >= decl.name_span.end
    {
        push_prefab_header_param_completions(out, doc.text(), decl, &mut seen);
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
            let pat_head = rest.split('=').next().unwrap_or(rest);
            let pat_head = pat_head.split(':').next().unwrap_or(pat_head);
            push_pat_binding_completions(out, pat_head, &mut seen);
        }
    }
}

fn push_pat_binding_completions<'a>(
    out: &mut Vec<Value>,
    head: &'a str,
    seen: &mut HashSet<&'a str>,
) {
    let bytes = head.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if is_ident_byte(bytes[i]) {
            let s = i;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let name = &head[s..i];
            if !matches!(name, "_" | "Some" | "None" | "true" | "false") && seen.insert(name) {
                out.push(completion_item(name, K::VARIABLE, "local"));
            }
        } else {
            i += 1;
        }
    }
}

struct MirOrdSearch<'a> {
    target: &'a str,
    target_ordinal: Option<usize>,
    seen: usize,
}

impl<'a> MirOrdSearch<'a> {
    fn new(target: &'a str, target_ordinal: Option<usize>) -> Self {
        Self {
            target,
            target_ordinal,
            seen: 0,
        }
    }

    fn hit(&mut self, name: &str, ty: MirType) -> Option<MirType> {
        if name == self.target {
            let ord = self.seen;
            self.seen += 1;
            if self.target_ordinal.is_none_or(|k| ord == k) {
                return Some(ty);
            }
        }
        None
    }

    fn visit_pat(&mut self, pat: &MirPattern, ty: &MirType) -> Option<MirType> {
        match pat {
            MirPattern::Binding(b) => self.hit(b, ty.clone()),
            MirPattern::Some { binding, inner } => {
                let MirType::Option(inner_ty) = ty else {
                    return None;
                };
                if let Some(b) = binding
                    && let Some(found) = self.hit(b, inner_ty.as_ref().clone())
                {
                    return Some(found);
                }
                self.visit_pat(inner, inner_ty)
            }
            MirPattern::Tuple(pats) => match ty {
                MirType::Tuple(elem_tys) => pats
                    .iter()
                    .zip(elem_tys)
                    .find_map(|(p, et)| self.visit_pat(p, et)),
                _ => None,
            },
            _ => None,
        }
    }

    fn visit_lvalue(&mut self, lv: &MirLValue) -> Option<MirType> {
        match lv {
            MirLValue::Field { base, .. } => self.visit_lvalue(base),
            MirLValue::Index { base, index, .. } => {
                self.visit_lvalue(base).or_else(|| self.visit_expr(index))
            }
            MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => None,
        }
    }

    fn visit_spawn(&mut self, sp: &MirSpawn) -> Option<MirType> {
        sp.comps
            .iter()
            .flat_map(|c| c.field_writes.iter())
            .find_map(|(_, fw)| self.visit_expr(fw))
            .or_else(|| sp.children.iter().find_map(|ch| self.visit_spawn(ch)))
    }

    fn visit_query(&mut self, q: &MirQueryChain) -> Option<MirType> {
        q.named_target
            .as_ref()
            .and_then(|e| self.visit_expr(e))
            .or_else(|| q.entity_target.as_ref().and_then(|e| self.visit_expr(e)))
            .or_else(|| q.filter.as_ref().and_then(|f| self.visit_expr(f)))
            .or_else(|| match &q.sink {
                MirSink::Update { body, .. } | MirSink::ForEach { body } => self.visit_stmts(body),
                MirSink::SpawnBatch { item, .. } => self.visit_spawn(item),
                MirSink::Trigger {
                    target, payload, ..
                } => target
                    .as_ref()
                    .and_then(|t| self.visit_expr(t))
                    .or_else(|| self.visit_expr(payload)),
                MirSink::SendMsg { payload, .. } => self.visit_expr(payload),
                MirSink::Reduce {
                    init,
                    acc_name,
                    expr,
                } => self
                    .visit_expr(init)
                    .or_else(|| self.hit(acc_name, init.ty()))
                    .or_else(|| self.visit_expr(expr)),
                MirSink::Any { expr } => self.visit_expr(expr),
                MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => None,
            })
    }

    fn visit_expr(&mut self, expr: &MirExpr) -> Option<MirType> {
        match expr {
            MirExpr::QueryExpr(q) => self.visit_query(q),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => self
                .visit_expr(cond)
                .or_else(|| self.visit_stmts(then_body))
                .or_else(|| then_val.as_deref().and_then(|v| self.visit_expr(v)))
                .or_else(|| self.visit_stmts(else_body))
                .or_else(|| else_val.as_deref().and_then(|v| self.visit_expr(v))),
            MirExpr::MatchExpr {
                scrutinee,
                scrutinee_ty,
                arms,
                ..
            } => self.visit_expr(scrutinee).or_else(|| {
                arms.iter().find_map(|(pat, b, v)| {
                    self.visit_pat(pat, scrutinee_ty)
                        .or_else(|| self.visit_stmts(b))
                        .or_else(|| v.as_deref().and_then(|x| self.visit_expr(x)))
                })
            }),
            MirExpr::Field { base, .. }
            | MirExpr::Swizzle { base, .. }
            | MirExpr::Unary { expr: base, .. }
            | MirExpr::Cast { expr: base, .. }
            | MirExpr::OptionSome { expr: base, .. }
            | MirExpr::InlineStrMethod { expr: base, .. }
            | MirExpr::GlobalTransformMethod { expr: base, .. } => self.visit_expr(base),
            MirExpr::OptionMethod { expr, default, .. } => self
                .visit_expr(expr)
                .or_else(|| default.as_deref().and_then(|d| self.visit_expr(d))),
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => self.visit_expr(lhs).or_else(|| self.visit_expr(rhs)),
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                field_writes.iter().find_map(|(_, fw)| self.visit_expr(fw))
            }
            MirExpr::FrameTimeWrappedSecs { period, .. } => self.visit_expr(period),
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                elems.iter().find_map(|e| self.visit_expr(e))
            }
            MirExpr::Literal(_)
            | MirExpr::Local { .. }
            | MirExpr::StateHandle(_)
            | MirExpr::QueryEntity(_)
            | MirExpr::QueryColRead { .. }
            | MirExpr::QueryOptIsSome { .. }
            | MirExpr::ResRead { .. }
            | MirExpr::EventPayload(_)
            | MirExpr::EventTarget
            | MirExpr::InState { .. }
            | MirExpr::OptionNone { .. }
            | MirExpr::InputMethod { .. } => None,
        }
    }

    fn visit_stmt(&mut self, s: &MirStmt) -> Option<MirType> {
        match s {
            MirStmt::Let { name, ty, expr, .. } => {
                self.hit(name, ty.clone()).or_else(|| self.visit_expr(expr))
            }
            MirStmt::LetPat {
                pat,
                ty,
                expr,
                else_body,
                ..
            } => self
                .visit_pat(pat, ty)
                .or_else(|| self.visit_expr(expr))
                .or_else(|| else_body.as_deref().and_then(|eb| self.visit_stmts(eb))),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => self
                .visit_expr(cond)
                .or_else(|| self.visit_stmts(then_body))
                .or_else(|| self.visit_stmts(else_body)),
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => self.visit_expr(scrutinee).or_else(|| {
                arms.iter().find_map(|(pat, b)| {
                    self.visit_pat(pat, scrutinee_ty)
                        .or_else(|| self.visit_stmts(b))
                })
            }),
            MirStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => self
                .hit(var, start.ty())
                .or_else(|| self.visit_expr(start))
                .or_else(|| self.visit_expr(end))
                .or_else(|| self.visit_stmts(body)),
            MirStmt::SpawnBatch {
                var,
                start,
                end,
                item,
                ..
            } => self
                .hit(var, start.ty())
                .or_else(|| self.visit_expr(start))
                .or_else(|| self.visit_expr(end))
                .or_else(|| self.visit_spawn(item)),
            MirStmt::QueryChain(q) => self.visit_query(q),
            MirStmt::Assign { target, expr, .. } => {
                self.visit_lvalue(target).or_else(|| self.visit_expr(expr))
            }
            MirStmt::Spawn(sp) => self.visit_spawn(sp),
            MirStmt::Insert { entity, comps, .. } => self.visit_expr(entity).or_else(|| {
                comps
                    .iter()
                    .flat_map(|c| c.field_writes.iter())
                    .find_map(|(_, fw)| self.visit_expr(fw))
            }),
            MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => self.visit_expr(entity),
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                self.visit_expr(src).or_else(|| self.visit_expr(dst))
            }
            MirStmt::Trigger {
                target, payload, ..
            } => target
                .as_ref()
                .and_then(|t| self.visit_expr(t))
                .or_else(|| self.visit_expr(payload)),
            MirStmt::SendMsg { payload, .. } => self.visit_expr(payload),
            MirStmt::Return(Some(expr)) | MirStmt::Assert { cond: expr, .. } => {
                self.visit_expr(expr)
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                args.iter().find_map(|a| self.visit_expr(a))
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::StopPropagation
            | MirStmt::Return(None) => None,
        }
    }

    fn visit_stmts(&mut self, stmts: &[MirStmt]) -> Option<MirType> {
        stmts.iter().find_map(|s| self.visit_stmt(s))
    }
}

fn find_var_type_in_stmts_ordinal(
    stmts: &[MirStmt],
    target: &str,
    target_ordinal: Option<usize>,
) -> Option<MirType> {
    MirOrdSearch::new(target, target_ordinal).visit_stmts(stmts)
}

fn find_scoped_local_var_type(
    m: &MirModule,
    enclosing_name: Option<&str>,
    target: &str,
    target_ordinal: Option<usize>,
    prefer_local_over_params: bool,
) -> Option<MirType> {
    if let Some(en) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == en) {
            return find_var_type_in_stmts_ordinal(&s.body, target, target_ordinal);
        }
        if let Some(o) = m
            .observers
            .iter()
            .find(|o| o.name == en || o.target_name == en)
        {
            return find_var_type_in_stmts_ordinal(&o.body, target, target_ordinal);
        }
        if let Some(f) = m.helper_fns.iter().find(|f| f.name == en) {
            if prefer_local_over_params
                && let Some(t) = find_var_type_in_stmts_ordinal(&f.body, target, target_ordinal)
            {
                return Some(t);
            }
            if let Some((_, pty)) = f.params.iter().find(|(pn, _)| pn == target) {
                return Some(pty.clone());
            }
            if !prefer_local_over_params {
                return find_var_type_in_stmts_ordinal(&f.body, target, target_ordinal);
            }
        }
    }
    None
}

fn disabled_symbol_hint(schema: &HostSchema, d: &kratu::Diagnostic) -> Option<String> {
    if d.code != "E0101" || schema.disabled_catalog.is_empty() {
        return None;
    }
    if d.help.as_deref().is_some_and(|h| h.contains("feature")) {
        return None;
    }
    let mut rest = d.message.as_str();
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else {
            break;
        };
        let token = &after[..close];
        let sym_name = token
            .strip_prefix("extern fn ")
            .or_else(|| token.strip_prefix("extern opaque resource "))
            .or_else(|| token.strip_prefix("extern resource "))
            .or_else(|| token.strip_prefix("extern component "))
            .or_else(|| token.strip_prefix("extern message "))
            .or_else(|| token.strip_prefix("extern entity event "))
            .or_else(|| token.strip_prefix("extern event "))
            .or_else(|| token.strip_prefix("extern set "))
            .unwrap_or(token)
            .trim();
        if let Some(entry) = find_disabled_symbol(schema, sym_name, None) {
            return Some(format!(
                "`{}` ({}) is gated behind Cargo feature `{}` — enable `{}` on `kalpa` and regenerate `.kalpa/schema_manifest.json`",
                entry.canonical_name,
                host_item_kind_label(entry.kind),
                entry.required_feature,
                entry.required_feature,
            ));
        }
        rest = &after[close + 1..];
    }
    None
}

fn host_item_kind_label(kind: HostItemKind) -> &'static str {
    match kind {
        HostItemKind::Component => "component",
        HostItemKind::Struct => "struct",
        HostItemKind::Resource => "resource",
        HostItemKind::OpaqueResource => "opaque resource",
        HostItemKind::Event => "event",
        HostItemKind::EntityEvent => "entity event",
        HostItemKind::Message => "message",
        HostItemKind::Set => "set",
        HostItemKind::ExternFn => "extern fn",
    }
}

fn find_disabled_symbol<'a>(
    schema: &'a HostSchema,
    w: &str,
    q_ns: Option<&str>,
) -> Option<&'a DisabledFeatureSymbol> {
    if schema.disabled_catalog.is_empty() {
        return None;
    }
    schema.disabled_catalog.iter().find(|entry| {
        entry.canonical_name == w
            || q_ns.is_some_and(|q| {
                entry
                    .canonical_name
                    .strip_prefix(q)
                    .and_then(|r| r.strip_prefix("::"))
                    == Some(w)
            })
    })
}

/// Translates a `kratu::Diagnostic` (message, label, help hint, secondary span) into LSP JSON.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn diagnostic_to_json(
    uri: &str,
    line_starts: &[usize],
    text: &str,
    d: &kratu::Diagnostic,
    schema: &HostSchema,
) -> Value {
    let disabled_hint = if d.help.is_none() {
        disabled_symbol_hint(schema, d)
    } else {
        None
    };
    let help_str = d.help.as_deref().or(disabled_hint.as_deref());
    let cap = d.message.len()
        + if d.label.is_empty() {
            0
        } else {
            1 + d.label.len()
        }
        + help_str.map_or(0, |h| 7 + h.len());
    let mut message = String::with_capacity(cap);
    message.push_str(&d.message);
    if !d.label.is_empty() {
        message.push('\n');
        message.push_str(&d.label);
    }
    if let Some(h) = help_str {
        message.push_str("\nhelp: ");
        message.push_str(h);
    }
    let sev = [2, 1][usize::from(d.severity == Severity::Error)];
    let mk = |(sp, m): &(ByteSpan, String)| json!([{"location": {"uri": uri, "range": span_to_range(line_starts, text, sp)}, "message": m}]);
    json!({
        "range": span_to_range(line_starts, text, &d.span),
        "severity": sev,
        "code": d.code,
        "source": "kratu",
        "message": message,
        "relatedInformation": d.secondary.as_ref().map(mk),
    })
}

/// A single identifier segment in a dotted member chain, optionally followed by `[...]` indexing.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ChainSeg<'a> {
    name: &'a str,
    index_depth: usize,
}

/// Strips zero or more balanced trailing `[...]` index expressions from `s`, returning `(prefix, count)`.
fn strip_trailing_brackets(mut s: &str) -> (&str, usize) {
    let mut depth_count = 0usize;
    while let Some(before_rb) = s.trim_end().strip_suffix(']') {
        let bytes = before_rb.as_bytes();
        let mut i = bytes.len();
        let mut bdepth = 1usize;
        while i > 0 && bdepth > 0 {
            i -= 1;
            match bytes[i] {
                b']' => bdepth += 1,
                b'[' => bdepth -= 1,
                _ => {}
            }
        }
        if bdepth != 0 {
            break;
        }
        depth_count += 1;
        s = before_rb[..i].trim_end();
    }
    (s, depth_count)
}

/// Unwraps `index_depth` layers of fixed-size array syntax (`[T; N]` or `[T;N]`).
fn unwrap_array_type(mut ty_name: String, index_depth: usize) -> Option<String> {
    for _ in 0..index_depth {
        let inner = ty_name.trim().strip_prefix('[')?.strip_suffix(']')?;
        let mut depth = 0usize;
        let mut split_idx = None;
        for (i, b) in inner.bytes().enumerate() {
            match b {
                b'[' => depth += 1,
                b']' => depth = depth.saturating_sub(1),
                b';' if depth == 0 => split_idx = Some(i),
                _ => {}
            }
        }
        let idx = split_idx?;
        ty_name = inner[..idx].trim().to_owned();
    }
    Some(ty_name)
}

/// Extracts the dot-separated identifier chain at the end of `s` (e.g. `arr[0].sub` -> `[("arr", 1), ("sub", 0)]`),
/// returning `(chain, has_non_id_prefix)` where `has_non_id_prefix` is true if the chain follows `).`, `].`, or `>.`.
fn extract_dot_chain_with_prefix(s: &str) -> (Vec<ChainSeg<'_>>, bool) {
    let valid_ident = |id: &str| !id.is_empty() && !id.as_bytes()[0].is_ascii_digit();
    let mut rev_parts = Vec::new();
    let mut cur = s.trim_end();
    let mut has_non_id_prefix = false;
    loop {
        let (base, index_depth) = strip_trailing_brackets(cur);
        let id = tail_id(base);
        if !valid_ident(id) {
            if index_depth > 0 || !rev_parts.is_empty() {
                has_non_id_prefix = true;
            }
            break;
        }
        rev_parts.push(ChainSeg {
            name: id,
            index_depth,
        });
        let before_id = base[..base.len() - id.len()].trim_end();
        let Some(before_dot) = before_id.strip_suffix('.') else {
            break;
        };
        if before_dot.ends_with('.') {
            has_non_id_prefix = false;
            break;
        }
        cur = before_dot.trim_end();
    }
    rev_parts.reverse();
    (rev_parts, has_non_id_prefix)
}

/// Resolves a non-query-term root identifier (`let` local, destructured binding, resource param, or `input`),
/// preferring inner block `let` bindings over shadowed `sys` resource parameters.
fn resolve_non_term_root(
    doc: &DocumentState,
    enclosing_name: Option<&str>,
    byte: usize,
    name: &str,
) -> Option<String> {
    let inner_scope = doc.innermost_binding_scope(byte, name);
    let raw_non_res_local = doc
        .cst_local_at(byte, name)
        .filter(|lb| !lb.is_res_param && !lb.is_opt);
    let shadowed_non_res = raw_non_res_local
        .is_some_and(|lb| inner_scope.is_some_and(|s| s.scope_span.len() < lb.scope_span.len()));
    let non_res_local = raw_non_res_local.filter(|_| !shadowed_non_res);
    let destructured = doc
        .destructured_binding_span_at(byte, name)
        .filter(|(dlen, _, _)| inner_scope.is_none_or(|s| *dlen <= s.scope_span.len()));
    if let Some(lb) = non_res_local
        && destructured.is_none_or(|(dlen, _, _)| lb.scope_span.len() <= dlen)
    {
        return Some(lb.ty_name.clone());
    }
    if let Some((_, ty, _)) = destructured {
        return Some(ty.to_owned());
    }
    if let Some(m) = &doc.mir
        && inner_scope.is_none_or(|s| s.mir_decl_ordinal.is_some())
        && let Some(tn) = resolve_non_term_receiver_type(
            m,
            enclosing_name,
            name,
            inner_scope.and_then(|s| s.mir_decl_ordinal),
            inner_scope.is_some(),
        )
    {
        return Some(tn);
    }
    if let Some(lb) = doc.cst_local_at(byte, name).filter(|lb| {
        !lb.is_opt && inner_scope.is_none_or(|s| lb.scope_span.len() <= s.scope_span.len())
    }) {
        return Some(lb.ty_name.clone());
    }
    (name == "input").then(|| "InputSnapshot".to_owned())
}

/// Walks a dot-separated identifier chain (`["c", "p", "sub"]`, `["arr[0]", "sub"]`, `["q", "ac", "arr[0]", "sub"]`)
/// step-by-step from its root binding to the resulting owner type name.
fn resolve_chain_owner_type(
    doc: &DocumentState,
    schema: &HostSchema,
    enclosing_name: Option<&str>,
    byte: usize,
    chain: &[ChainSeg<'_>],
    has_non_id_prefix: bool,
) -> Option<String> {
    if chain.is_empty() {
        return None;
    }
    if chain.len() == 1 {
        let seg = chain[0];
        if has_non_id_prefix {
            return doc
                .mir
                .as_ref()
                .and_then(|m| {
                    resolve_receiver_type(
                        m,
                        enclosing_name,
                        seg.name,
                        doc.innermost_binding_scope(byte, seg.name)
                            .and_then(|s| s.mir_decl_ordinal),
                        false,
                    )
                })
                .or_else(|| {
                    doc.cst_query_term_at(byte, seg.name)
                        .map(|(_, ty, _)| ty.clone())
                })
                .and_then(|t| unwrap_array_type(t, seg.index_depth));
        }
        return resolve_non_term_root(doc, enclosing_name, byte, seg.name)
            .and_then(|t| unwrap_array_type(t, seg.index_depth));
    }
    if has_non_id_prefix {
        return None;
    }
    let root = chain[0];
    let (mut cur_ty, next_idx) = if root.index_depth == 0
        && let Some(cs) = doc.is_cursor_at(byte, root.name)
    {
        let term_ty = cs
            .terms
            .iter()
            .find(|(b, _, _)| b == chain[1].name)
            .map(|(_, ty, _)| ty.clone())
            .or_else(|| {
                doc.mir
                    .as_ref()
                    .and_then(|m| find_scoped_query_term(m, enclosing_name, chain[1].name))
                    .map(|t| t.comp_name.clone())
            })
            .and_then(|t| unwrap_array_type(t, chain[1].index_depth));
        (term_ty, 2)
    } else {
        let root_ty = resolve_non_term_root(doc, enclosing_name, byte, root.name)
            .and_then(|t| unwrap_array_type(t, root.index_depth));
        (root_ty, 1)
    };
    for seg in &chain[next_idx..] {
        let ty = cur_ty?;
        let field_ty = lookup_field_type_name(doc, schema, &ty, seg.name)?;
        cur_ty = unwrap_array_type(field_ty, seg.index_depth);
    }
    cur_ty
}

/// Token and immediate syntactic context surrounding a cursor offset for hover/definition lookup.
struct HoverToken<'a> {
    /// Identifier or keyword under the cursor.
    word: &'a str,
    /// `true` when preceded by a single `.` (member/method access, not `..`).
    is_dot: bool,
    /// Optional qualifier preceding `.` (`is_dot = true`) or `::` (`is_dot = false`).
    qual: Option<(&'a str, bool)>, // (qualifier, is_dot)
    /// `true` when the `.` qualifier itself is preceded by `.` or `[...]` (e.g. `c.p.x` or `arr[0].sub`).
    qual_after_dot: bool,
    /// Full dot-separated qualifier chain preceding `.` (e.g. `["arr[0]", "sub"]` in `arr[0].sub.sub_a`).
    qual_chain: Vec<ChainSeg<'a>>,
    /// `true` when `qual_chain` itself immediately follows `).`, `].`, or `>.`.
    qual_has_non_id_prefix: bool,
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
    /// `true` when immediately preceded by `once(` (for `once(pre)` / `once(post)`).
    in_once_parens: bool,
}

/// Extracts the [`HoverToken`] under `byte` if the cursor rests on code (outside comments/strings).
///
/// # Constraints & Order of Operations
/// Calls [`code_context_start`] first so identifiers appearing inside `//` comments, `/* ... */`
/// block comments, or `"..."` string literals never trigger misleading code hover tooltips.
#[cfg(test)]
fn hover_token(t: &str, byte: usize) -> Option<HoverToken<'_>> {
    let excluded = scan_excluded_spans(t);
    hover_token_indexed(t, &excluded, byte)
}

#[cfg(test)]
fn code_context_start(t: &str, byte: usize) -> Option<usize> {
    let excluded = scan_excluded_spans(t);
    code_context_start_indexed(&excluded, t.len(), byte)
}

#[cfg_attr(feature = "profiling", hotpath::measure)]
fn hover_token_indexed<'a>(
    t: &'a str,
    excluded: &[ByteSpan],
    byte: usize,
) -> Option<HoverToken<'a>> {
    let ctx_start = code_context_start_indexed(excluded, t.len(), byte)?;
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
    let (qual, qual_after_dot, qual_chain, qual_has_non_id_prefix) =
        if let Some(r) = bef.strip_suffix('.').filter(|_| is_dot) {
            let (chain, has_non_id) = extract_dot_chain_with_prefix(r);
            let q = chain.last().map(|s| s.name);
            let after_dot =
                chain.len() >= 2 || (chain.len() == 1 && (has_non_id || chain[0].index_depth > 0));
            (q.map(|s| (s, true)), after_dot, chain, has_non_id)
        } else if let Some(r) = bef.strip_suffix("::") {
            let q = tail_id(r.trim_end());
            (
                (!q.is_empty()).then_some((q, false)),
                false,
                Vec::new(),
                false,
            )
        } else {
            (None, false, Vec::new(), false)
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
    let in_once_parens = bef
        .strip_suffix('(')
        .is_some_and(|r| tail_id(r.trim_end()) == "once");
    Some(HoverToken {
        word: &t[st..en],
        is_dot,
        qual,
        qual_after_dot,
        qual_chain,
        qual_has_non_id_prefix,
        is_attr,
        is_macro,
        prev_word,
        next_word,
        next_delim,
        in_once_parens,
    })
}

/// Returns `None` if `byte` falls inside a comment or string literal; otherwise returns
/// the byte offset immediately after the last comment or string literal preceding `byte`,
/// using the lazily indexed `excluded` spans in `O(log K)` time.
fn code_context_start_indexed(
    excluded: &[ByteSpan],
    text_len: usize,
    byte: usize,
) -> Option<usize> {
    let target = byte.min(text_len);
    let idx = excluded.partition_point(|sp| sp.start < target);
    if idx == 0 {
        return Some(0);
    }
    let prev = &excluded[idx - 1];
    if target < prev.end {
        return None;
    }
    Some(prev.end)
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

fn find_scoped_query_term_comp<'a>(
    m: &'a MirModule,
    enclosing_name: Option<&str>,
    binding: &str,
    comp_name: &str,
) -> Option<&'a MirQueryTerm> {
    if let Some(en) = enclosing_name {
        if let Some(s) = m.systems.iter().find(|s| s.name == en) {
            return s
                .queries
                .iter()
                .flat_map(|qu| &qu.terms)
                .find(|t| t.binding.as_deref() == Some(binding) && t.comp_name == comp_name)
                .or_else(|| find_scoped_query_term(m, enclosing_name, binding));
        }
        if let Some(o) = m.observers.iter().find(|o| o.name == en) {
            return o
                .queries
                .iter()
                .flat_map(|qu| &qu.terms)
                .find(|t| t.binding.as_deref() == Some(binding) && t.comp_name == comp_name)
                .or_else(|| find_scoped_query_term(m, enclosing_name, binding));
        }
    }
    find_scoped_query_term(m, enclosing_name, binding)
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
    // Field declarations (`component Comp { tick: u32 = 1 }`) and struct-literal field initializers (`Comp { tick: 1 }`).
    if !tok.is_dot
        && qual.is_none()
        && let Some((_, owner_ty, field_name)) = doc.cst_field_decl_at(byte, w)
    {
        return lookup_field_in_type(doc, schema, owner_ty, field_name)
            .map(|(f_hdr, parent)| format!("{f_hdr}\n\n{parent}"));
    }
    // Contextual keywords in syntactic keyword position (`query(...)`, `insert(...)`, `on add<...>`, etc.).
    let is_fsm_hook_word = matches!(w, "on_enter" | "on_exit" | "tick");
    if !tok.is_dot
        && qual.is_none()
        && is_contextual_kw_position(
            w,
            prev,
            tok.next_delim,
            next,
            tok.in_once_parens,
            is_fsm_hook_word && doc.is_fsm_hook_kw_at(byte),
        )
        && let Some(ck) = contextual_keyword_doc(w)
    {
        return Some(ck);
    }
    // Dot-qualified access: query row binding (`c.tf`), fluent/type method (`.with` / `.update`), or POD field (`surf.base_color`).
    if tok.is_dot {
        if tok.next_delim.is_some_and(|d| d == b'(' || d == b'<')
            && let Some(md) = method_doc(w)
        {
            return Some(md);
        }
        if let Some((q, true)) = qual {
            let cursor_scope = (!tok.qual_after_dot)
                .then(|| doc.is_cursor_at(byte, q))
                .flatten();
            let q_scope = doc.innermost_binding_scope(byte, q);
            let is_known_receiver = tok.qual_after_dot
                || (cursor_scope.is_none()
                    && (q == "input"
                        || doc.destructured_binding_at(byte, q).is_some()
                        || doc.cst_local_at(byte, q).is_some()
                        || doc.mir.as_ref().is_some_and(|m| {
                            find_scoped_res_param(m, enclosing_name, q).is_some()
                                || (q_scope.is_none_or(|s| s.mir_decl_ordinal.is_some())
                                    && find_scoped_local_var_type(
                                        m,
                                        enclosing_name,
                                        q,
                                        q_scope.and_then(|s| s.mir_decl_ordinal),
                                        q_scope.is_some(),
                                    )
                                    .is_some())
                        })));
            if !is_known_receiver {
                if let Some(cs) = cursor_scope
                    && let Some((_, comp, acc)) = cs.terms.iter().find(|(b, _, _)| b == w)
                {
                    if let Some(m) = &doc.mir
                        && let Some(t) = find_scoped_query_term_comp(m, enclosing_name, w, comp)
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
                    let h = md!("{q}.{w}: {acc} {comp}");
                    let p = type_hover_md(doc, schema, comp)
                        .or_else(|| {
                            doc.find_decl(comp)
                                .and_then(|d| fallback_decl_hover(d, doc.text()))
                        })
                        .unwrap_or_default();
                    return Some(if p.is_empty() {
                        h
                    } else {
                        format!("{h}\n\n{p}")
                    });
                }
                if let Some(m) = &doc.mir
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
            }
            if let Some(fmd) = field_hover_md(doc, schema, q, tok, enclosing_name, byte) {
                return Some(fmd);
            }
        }
        if let Some(md) = method_doc(w) {
            return Some(md);
        }
    }

    let q_ns = qual.filter(|&(_, dot)| !dot).map(|(q, _)| q);

    if (q_ns == Some("kalpa") && w == "prelude") || (w == "kalpa" && prev == Some("use")) {
        return Some(fmt_card(
            "```kratu\nuse kalpa::prelude;\n```\n**Standard Kalpa Host Prelude**",
            "Virtual import registering all standard Kalpa host types (`Transform`, `GlobalTransform`, `SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`, `EntityName`, `DespawnOnExit`, `ChildOf`, `FrameTime`, `InputSnapshot`, `TransformLayout`, `AppExit`) and `extern fn math::quat_from_euler` idempotently.",
            "module game::demo;\nuse kalpa::prelude;\n\nsys spin(time: &FrameTime) {\n    query(tf: &mut Transform).update(|c| {\n        c.tf.rotation = math::quat_from_euler(vec3(0.0, time.elapsed as f32, 0.0));\n    });\n}",
        ));
    }

    // Built-in namespaces (`Key::*`, `MouseButton::*`, `debug::*`) & `math::*` extern fns.
    if matches!(q_ns, Some("Key" | "MouseButton" | "debug")) {
        return builtin_symbol_doc(w, q_ns);
    }
    if let Some(ef) = find_extern_fn(doc.mir.as_ref(), schema, w, q_ns) {
        let ps: Vec<_> = ef
            .params
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                let mode = ef.param_modes.get(i).copied().unwrap_or_default();
                let prefix = match mode {
                    kratu::ExternParamMode::Value => "",
                    kratu::ExternParamMode::Ref => "&",
                    kratu::ExternParamMode::RefMut => "&mut ",
                };
                format!("{prefix}{}", ty.canonical_name())
            })
            .collect();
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

    // System resource parameters, destructured/query row bindings, local `let` bindings, helper fns, systems.
    let inner_scope = doc.innermost_binding_scope(byte, w);
    let raw_non_res_local = doc.cst_local_at(byte, w).filter(|lb| !lb.is_res_param);
    let shadowed_non_res = raw_non_res_local
        .is_some_and(|lb| inner_scope.is_some_and(|s| s.scope_span.len() < lb.scope_span.len()));
    let non_res_local = raw_non_res_local.filter(|_| !shadowed_non_res);
    let destructured = doc
        .destructured_binding_span_at(byte, w)
        .filter(|(dlen, _, _)| inner_scope.is_none_or(|s| *dlen <= s.scope_span.len()));
    let cursor_hover = (!tok.is_dot && qual.is_none())
        .then(|| doc.is_cursor_at(byte, w))
        .flatten()
        .filter(|cs| {
            non_res_local.is_none_or(|lb| lb.scope_span.len() > cs.span.len())
                && inner_scope.is_none_or(|s| s.scope_span.len() > cs.span.len())
        });
    if let Some((dlen, comp_name, acc)) = destructured
        && non_res_local.is_none_or(|lb| lb.scope_span.len() > dlen)
        && cursor_hover.is_none_or(|cs| dlen <= cs.span.len())
    {
        let p = type_hover_md(doc, schema, comp_name).unwrap_or_default();
        let h = if comp_name == "Entity" {
            md!("{w}: Entity")
        } else {
            md!("{w}: {acc} {comp_name}")
        };
        return Some(if p.is_empty() {
            h
        } else {
            format!("{h}\n\n{p}")
        });
    }
    if let Some(cs) = cursor_hover {
        let fields: Vec<String> = cs
            .terms
            .iter()
            .map(|(b, comp, acc)| format!("    {b}: {acc} {comp},"))
            .collect();
        let hdr = md!("{w}: QueryRow {{\n{}\n}}", fields.join("\n"));
        return Some(fmt_card(
            &hdr,
            "Query row cursor binding. Access query terms via `.` (e.g. `c.field`) or destructure terms positionally via `|(a, b)|`.",
            "query(p: &Pos, v: &Vel).update(|c| { c.p.x += c.v.dx; });",
        ));
    }
    if let Some(lb) = non_res_local
        && (!lb.is_inferred_default || doc.mir.is_none())
        && destructured.is_some_and(|(dlen, _, _)| lb.scope_span.len() <= dlen)
    {
        let h = if lb.is_opt {
            md!("{w}: Option<{}>", lb.ty_name)
        } else {
            md!("{w}: {}", lb.ty_name)
        };
        let p = type_hover_md(doc, schema, &lb.ty_name)
            .or_else(|| {
                doc.find_decl(&lb.ty_name)
                    .and_then(|d| fallback_decl_hover(d, doc.text()))
            })
            .unwrap_or_default();
        return Some(if p.is_empty() {
            h
        } else {
            format!("{h}\n\n{p}")
        });
    }
    if let Some(m) = &doc.mir {
        let shadowed_by_local = non_res_local.is_some() || inner_scope.is_some();
        if !shadowed_by_local && let Some(p) = find_scoped_res_param(m, enclosing_name, w) {
            let rf = ["&", "&mut "][usize::from(p.mutable)];
            let base = type_hover_md(doc, schema, &p.res_name).unwrap_or_default();
            return Some(format!(
                "{}\n\n{base}",
                md!("{}: {rf}{}", p.name, p.res_name)
            ));
        }
        if !shadowed_by_local && let Some(t) = find_scoped_query_term(m, enclosing_name, w) {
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
        if let Some(lb) = non_res_local
            && !lb.is_inferred_default
        {
            let h = if lb.is_opt {
                md!("{w}: Option<{}>", lb.ty_name)
            } else {
                md!("{w}: {}", lb.ty_name)
            };
            let p = type_hover_md(doc, schema, &lb.ty_name)
                .or_else(|| {
                    doc.find_decl(&lb.ty_name)
                        .and_then(|d| fallback_decl_hover(d, doc.text()))
                })
                .unwrap_or_default();
            return Some(if p.is_empty() {
                h
            } else {
                format!("{h}\n\n{p}")
            });
        }
        if inner_scope.is_none_or(|s| s.mir_decl_ordinal.is_some())
            && let Some(lty) = find_scoped_local_var_type(
                m,
                enclosing_name,
                w,
                inner_scope.and_then(|s| s.mir_decl_ordinal),
                inner_scope.is_some(),
            )
        {
            let h = md!("{w}: {}", lty.canonical_name());
            let inner_struct = match &lty {
                MirType::Struct { name, .. } => Some(name.as_str()),
                MirType::Option(inner) => match inner.as_ref() {
                    MirType::Struct { name, .. } => Some(name.as_str()),
                    _ => None,
                },
                _ => None,
            };
            if let Some(sname) = inner_struct
                && let Some(p) = type_hover_md(doc, schema, sname)
            {
                return Some(format!("{h}\n\n{p}"));
            }
            return Some(h);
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

    // Fallback to live buffer scan for unanalyzed locals & declarations (`const`, broken-file `enum`/`state`/`struct`, etc.).
    if let Some(lb) = doc
        .cst_local_at(byte, w)
        .filter(|lb| inner_scope.is_none_or(|s| lb.scope_span.len() <= s.scope_span.len()))
    {
        let h = if lb.is_res_param {
            let rf = ["&", "&mut "][usize::from(lb.is_mut)];
            md!("{w}: {rf}{}", lb.ty_name)
        } else if lb.is_opt {
            md!("{w}: Option<{}>", lb.ty_name)
        } else {
            md!("{w}: {}", lb.ty_name)
        };
        let p = type_hover_md(doc, schema, &lb.ty_name)
            .or_else(|| {
                doc.find_decl(&lb.ty_name)
                    .and_then(|d| fallback_decl_hover(d, doc.text()))
            })
            .unwrap_or_default();
        return Some(if p.is_empty() {
            h
        } else {
            format!("{h}\n\n{p}")
        });
    }
    if let Some(d) = doc
        .find_decl(w)
        .or_else(|| q_ns.and_then(|q| doc.find_decl(q)))
        && let Some(fb) = fallback_decl_hover(d, doc.text())
    {
        return Some(attach_user_doc(fb, d.doc.as_deref()));
    }

    if let Some(bi) = builtin_symbol_doc(w, q_ns) {
        return Some(bi);
    }
    if let Some(disabled) = find_disabled_symbol(schema, w, q_ns) {
        let kind_lbl = host_item_kind_label(disabled.kind);
        let feature_flag = disabled
            .required_feature
            .strip_prefix("kalpa/")
            .unwrap_or(&disabled.required_feature);
        let hdr = format!(
            "{}\n**Disabled Feature Host Symbol** (`{}`)",
            md!(
                "// Requires Cargo feature `{}`\nextern {kind_lbl} {};",
                disabled.required_feature,
                disabled.canonical_name
            ),
            disabled.required_feature
        );
        let sum = format!(
            "`{}` is a feature-gated Kalpa host `{kind_lbl}` not enabled in the current build (`E0101`). Enable `{}` on `kalpa` and regenerate `.kalpa/schema_manifest.json`.",
            disabled.canonical_name, disabled.required_feature
        );
        return Some(fmt_card(
            &hdr,
            &sum,
            &format!("# Cargo.toml\nkalpa = {{ features = [\"{feature_flag}\"] }}"),
        ));
    }
    if !tok.is_dot
        && qual.is_none()
        && is_contextual_kw_position(
            w,
            prev,
            tok.next_delim,
            next,
            tok.in_once_parens,
            is_fsm_hook_word && doc.is_fsm_hook_kw_at(byte),
        )
    {
        return contextual_keyword_doc(w);
    }
    None
}

/// Returns `true` when `w` sits in a syntactic position where it acts as a Kratu contextual keyword.
fn is_contextual_kw_position(
    w: &str,
    prev: Option<&str>,
    next_delim: Option<u8>,
    next_word: Option<&str>,
    in_once_parens: bool,
    in_fsm_hook_kw: bool,
) -> bool {
    match w {
        "query" | "single" | "insert" | "despawn" | "trigger" | "send" | "in_state" | "Some"
        | "require" | "before" | "after" => next_delim == Some(b'('),
        "messages" | "remove" | "add_relation" | "remove_relation" => next_delim == Some(b'<'),
        "add" => prev == Some("on") && next_delim == Some(b'<'),
        "opaque" => prev == Some("extern") && next_word == Some("resource"),
        "children" => next_delim == Some(b'['),
        "None" => true,
        "transition" | "when" | "do" | "of" => {
            next_word.is_some() || matches!(next_delim, Some(b'|' | b'!' | b'('))
        }
        "on_enter" | "on_exit" | "tick" => in_fsm_hook_kw,
        "set" | "chain" => next_word.is_some(),
        "pre" | "post" => prev == Some("once") || in_once_parens,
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
    mir.into_iter()
        .flat_map(|m| &m.extern_fns)
        .chain(&schema.extern_fns)
        .find(|f| {
            f.path == w
                || q_ns.is_some_and(|q| {
                    f.path.strip_prefix(q).and_then(|r| r.strip_prefix("::")) == Some(w)
                })
                || (q_ns.is_none() && f.path.strip_suffix(w).is_some_and(|p| p.ends_with("::")))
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
    tok: &HoverToken<'_>,
    enclosing_name: Option<&str>,
    byte: usize,
) -> Option<String> {
    let field = tok.word;
    let is_multi_hop = tok.qual_chain.len() >= 2
        || tok.qual_has_non_id_prefix
        || tok.qual_chain.first().is_some_and(|s| s.index_depth > 0);
    let mut owner_ty: Option<String> = if !tok.qual_chain.is_empty() {
        resolve_chain_owner_type(
            doc,
            schema,
            enclosing_name,
            byte,
            &tok.qual_chain,
            tok.qual_has_non_id_prefix,
        )
    } else {
        None
    };
    let inner_scope = (!is_multi_hop)
        .then(|| doc.innermost_binding_scope(byte, receiver))
        .flatten();
    if !is_multi_hop {
        let raw_non_res_local = doc
            .cst_local_at(byte, receiver)
            .filter(|lb| !lb.is_res_param);
        let shadowed_non_res = raw_non_res_local.is_some_and(|lb| {
            inner_scope.is_some_and(|s| s.scope_span.len() < lb.scope_span.len())
        });
        let non_res_local = raw_non_res_local.filter(|_| !shadowed_non_res);
        let destructured = doc
            .destructured_binding_span_at(byte, receiver)
            .filter(|(dlen, _, _)| inner_scope.is_none_or(|s| *dlen <= s.scope_span.len()));
        if owner_ty.is_none()
            && let Some(lb) = non_res_local
            && destructured.is_none_or(|(dlen, _, _)| lb.scope_span.len() <= dlen)
        {
            owner_ty = Some(lb.ty_name.clone());
        }
        if owner_ty.is_none()
            && let Some((_, ty, _)) = destructured
        {
            owner_ty = Some(ty.to_owned());
        }
        if owner_ty.is_none()
            && inner_scope.is_none()
            && let Some(m) = &doc.mir
            && let Some(p) = find_scoped_res_param(m, enclosing_name, receiver)
        {
            owner_ty = Some(p.res_name.clone());
        }
        if owner_ty.is_none()
            && inner_scope.is_none()
            && let Some(lb) = doc.cst_local_at(byte, receiver)
        {
            owner_ty = Some(lb.ty_name.clone());
        }
    }
    if let Some(m) = &doc.mir {
        if owner_ty.is_none() && !is_multi_hop {
            if inner_scope.is_none()
                && let Some(t) = find_scoped_query_term(m, enclosing_name, receiver)
            {
                owner_ty = Some(t.comp_name.clone());
            } else if inner_scope.is_none_or(|s| s.mir_decl_ordinal.is_some())
                && let Some(tn) = resolve_receiver_type(
                    m,
                    enclosing_name,
                    receiver,
                    inner_scope.and_then(|s| s.mir_decl_ordinal),
                    inner_scope.is_some(),
                )
            {
                owner_ty = Some(tn);
            }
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
    if owner_ty.is_none()
        && !is_multi_hop
        && let Some((_, ty, _)) = doc.cst_query_term_at(byte, receiver)
    {
        owner_ty = Some(ty.clone());
    }
    if let Some(ref tn) = owner_ty {
        return lookup_field_in_type(doc, schema, tn, field)
            .map(|(f_hdr, parent)| format!("{f_hdr}\n\n{parent}"));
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
        .chain(&schema.structs)
        .chain(&schema.resources)
        .chain(&schema.events)
        .chain(&schema.messages)
    {
        if let Some((f_hdr, parent)) = lookup_field_in_type(doc, schema, &h.name, field) {
            return Some(format!("{f_hdr}\n\n{parent}"));
        }
    }
    None
}

/// Looks up `field` inside `type_name` across user MIR declarations, [`HostSchema`], and CST fallback.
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
        .chain(&schema.structs)
        .chain(&schema.resources)
        .chain(&schema.events)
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
    if let Some(fs) = doc.cst_type_fields(type_name)
        && let Some((fname, fty)) = fs.iter().find(|(fnm, _)| fnm == field)
    {
        let hdr = md!("{type_name}.{fname}: {fty}");
        let parent = type_hover_md(doc, schema, type_name)
            .or_else(|| {
                doc.find_decl(type_name)
                    .and_then(|d| fallback_decl_hover(d, doc.text()))
            })
            .unwrap_or_default();
        return Some((hdr, parent));
    }
    None
}

/// Resolves the struct/component type name of `field` inside `type_name` for chained member lookup (`res.sub.x`).
fn lookup_field_type_name(
    doc: &DocumentState,
    schema: &HostSchema,
    type_name: &str,
    field: &str,
) -> Option<String> {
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
            match &f.ty {
                MirType::Struct { name, .. } => return Some(name.clone()),
                MirType::Array(..) => return Some(f.ty.canonical_name()),
                _ => {}
            }
        }
    }
    for h in schema
        .components
        .iter()
        .chain(&schema.structs)
        .chain(&schema.resources)
        .chain(&schema.events)
        .chain(&schema.messages)
    {
        if h.name == type_name
            && let Some(f) = h.fields.iter().find(|f| f.name == field)
        {
            match &f.ty {
                MirType::Struct { name, .. } => return Some(name.clone()),
                MirType::Array(..) => return Some(f.ty.canonical_name()),
                _ => {}
            }
        }
    }
    if let Some(fs) = doc.cst_type_fields(type_name)
        && let Some((_, fty)) = fs.iter().find(|(fnm, _)| fnm == field)
    {
        return Some(fty.clone());
    }
    None
}

/// Formats non-padding [`MirField`] entries as a Markdown bullet list with byte offsets and sizes.
fn fmt_mir_fields(fields: &[MirField]) -> String {
    let mut out = String::with_capacity(fields.len() * 64);
    for f in fields.iter().filter(|f| !f.is_padding) {
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = write!(
            out,
            "- `{}: {}` — offset `{}`, size `{} B`, align `{} B`",
            f.name,
            f.ty.canonical_name(),
            f.offset,
            f.size,
            f.align
        );
    }
    out
}

/// Formats `#[repr(C, u8)]` tagged-union enum variants with discriminant, payload offset, and field byte offsets.
fn fmt_tagged_variants(variants: &[MirEnumVariant]) -> String {
    let mut out = String::with_capacity(variants.len() * 96);
    for v in variants {
        if !out.is_empty() {
            out.push('\n');
        }
        let has_payload = v.fields.iter().any(|f| !f.is_padding);
        if !has_payload {
            let _ = write!(
                out,
                "- `{} = {}` — unit variant (tag at offset `0`)",
                v.name, v.discriminant
            );
        } else {
            let _ = write!(
                out,
                "- `{} = {}` (payload offset `{} B`):",
                v.name, v.discriminant, v.payload_offset
            );
            for f in v.fields.iter().filter(|f| !f.is_padding) {
                let _ = write!(
                    out,
                    "\n  - `{}: {}` — offset `{}`, size `{} B`, align `{} B`",
                    f.name,
                    f.ty.canonical_name(),
                    f.offset,
                    f.size,
                    f.align
                );
            }
        }
    }
    out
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
        MirType::TaggedEnum { name, variants, .. } => variants.first().map_or_else(
            || "0".into(),
            |v| {
                let first_field = v
                    .fields
                    .iter()
                    .find(|f| !f.is_padding)
                    .map_or_else(String::new, |f| {
                        format!(" {{ {}: {} }}", f.name, sample_val(&f.ty))
                    });
                format!("{name}::{}{first_field}", v.name)
            },
        ),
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

        // 3. User `enum` (`MirModule::enums` — unit `#[repr(u8)]` or tagged-union `#[repr(C, u8)]`)
        for en in &m.enums {
            match en {
                MirType::Enum { name, variants } if name == n => {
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
                MirType::TaggedEnum {
                    name,
                    size,
                    align,
                    variants,
                } if name == n => {
                    let v0 = variants.first().map_or("Variant", |v| v.name.as_str());
                    let pat_ex = variants.first().map_or_else(
                        || format!("{name}::{v0}"),
                        |v| {
                            let fs: Vec<_> = v
                                .fields
                                .iter()
                                .filter(|f| !f.is_padding)
                                .map(|f| f.name.as_str())
                                .collect();
                            if fs.is_empty() {
                                format!("{name}::{v0}")
                            } else {
                                format!("{name}::{v0} {{ {} }}", fs.join(", "))
                            }
                        },
                    );
                    let ctor_ex = variants.first().map_or_else(
                        || format!("{name}::{v0}"),
                        |v| {
                            let fs: Vec<_> = v
                                .fields
                                .iter()
                                .filter(|f| !f.is_padding)
                                .map(|f| format!("{}: {}", f.name, sample_val(&f.ty)))
                                .collect();
                            if fs.is_empty() {
                                format!("{name}::{v0}")
                            } else {
                                format!("{name}::{v0} {{ {} }}", fs.join(", "))
                            }
                        },
                    );
                    let hdr = format!(
                        "{}\n**User POD Tagged Enum** `{name}` (`{size} B / align {align} B`)\n{}",
                        md!("#[repr(C, u8)] enum {name} // size: {size} B, align: {align} B"),
                        fmt_tagged_variants(variants)
                    );
                    let ex = format!(
                        "let v: {name} = {ctor_ex};\nmatch v {{\n    {pat_ex} => {{}}\n    _ => {{}}\n}}"
                    );
                    let card = fmt_card(
                        &hdr,
                        "User-defined `#[repr(C, u8)]` tagged-union enum with deterministic POD variant payloads (`u8` tag at offset `0`; `255` reserved for `Option<Enum>::None`).",
                        &ex,
                    );
                    return Some(attach_user_doc(card, udoc));
                }
                _ => {}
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
            if let Some(tvars) = &c.tagged_variants {
                let v0 = tvars.first().map_or("Idle", |v| v.name.as_str());
                let hdr = format!(
                    "{}\n**User Entity Tagged-Payload FSM Component** `{}` (`{} B / align {} B`, hash `0x{:016x}`)\n{}",
                    md!(
                        "#[repr(C, u8)] fsm {}{req} // size: {} B, align: {} B",
                        c.name,
                        c.size,
                        c.align
                    ),
                    c.name,
                    c.size,
                    c.align,
                    c.schema_hash,
                    fmt_tagged_variants(tvars)
                );
                let ex = format!(
                    "spawn {{ {}::{v0}, Transform {{}} }};\nschedule FixedUpdate {{ {} }}",
                    c.name, c.name
                );
                let card = fmt_card(
                    &hdr,
                    "Per-entity tagged-payload finite state machine lowered to a `#[repr(C, u8)]` ECS `Component` plus a scheduled transition/hook system.",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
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
                    "Per-entity finite state machine with optional `on_enter`/`tick`/`on_exit` variant hooks and `transition` rules, desugared into a `#[repr(u8)]` ECS `Component` plus a scheduled system.",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
            if c.size == 0
                && c.fields.is_empty()
                && !c.immutable
                && (c.flags & 1) == 0
                && c.required_comps.is_empty()
            {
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
            let mut kw_parts = Vec::with_capacity(3);
            if c.immutable {
                kw_parts.push("@immutable");
            }
            if sparse {
                kw_parts.push("@sparse");
            }
            kw_parts.push("component");
            let kw = kw_parts.join(" ");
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
            let storage_desc = match (c.immutable, sparse) {
                (true, true) => {
                    "User-defined `@immutable @sparse` POD ECS component (`#[component(immutable)]`, `SparseSet` storage — `&mut` queries rejected with `E0302`; replace via `insert` or strip via `remove`)."
                }
                (true, false) => {
                    "User-defined `@immutable` dense POD ECS component (`#[component(immutable)]` — `&mut` queries rejected with `E0302`; replace via `insert` or strip via `remove`)."
                }
                (false, true) => {
                    "User-defined `@sparse` POD ECS component (`SparseSet` storage — fast dynamic `insert` / `remove` without archetype table moves)."
                }
                (false, false) => {
                    "User-defined dense POD ECS component stored in contiguous Bevy archetype columns with selective `Changed<T>` summary ticks."
                }
            };
            let ex = if c.immutable {
                format!(
                    "spawn {{ {} {{{init}}} }};\n\nquery(x: &{}).for_each(|c| {{\n    // read `c.x` (`@immutable`: replace via `insert`)\n}});",
                    c.name, c.name
                )
            } else {
                format!(
                    "spawn {{ {} {{{init}}} }};\n\nquery(x: &mut {}).update(|c| {{\n    // inspect or mutate `c.x`\n}});",
                    c.name, c.name
                )
            };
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
        if let Some(r) = m
            .resources
            .iter()
            .find(|r| r.name == n && (!r.is_extern || r.is_opaque))
        {
            if r.is_opaque {
                let hdr = format!(
                    "{}\n**Host Opaque Resource** `{}` (`Slot 4 res_ptr`)",
                    md!(
                        "extern opaque resource {}; // non-POD borrow (&R / &mut R)",
                        r.name
                    ),
                    r.name
                );
                let ex = format!(
                    "extern opaque resource {};\n\nsys use_res(res: &{}) {{\n    // pass `res` by reference to direct-linked `extern fn` helpers\n}}",
                    r.name, r.name
                );
                let card = fmt_card(
                    &hdr,
                    "Non-POD host Bevy resource borrowed exclusively via `&R` / `&mut R` across `KalpaHostApi` Slot 4 (`res_ptr`). Cannot be stored in POD fields or copied by value.",
                    &ex,
                );
                return Some(attach_user_doc(card, udoc));
            }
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

    // 9. Kalpa Host / Custom ECS Types (`HostSchema`: `Transform`, `SurfaceParams`, `SpatialWorld`, etc.)
    host_type_hover_md(s, n)
}

/// Cached formatted Markdown hover cards for built-in [`HostSchema`] types (keyed by type name).
fn cached_default_host_type_hover(s: &HostSchema, n: &str) -> Option<&'static str> {
    if !schema::is_default_cached_schema(s) {
        return None;
    }
    static CACHE: OnceLock<HashMap<&'static str, String>> = OnceLock::new();
    let map = CACHE.get_or_init(|| {
        let base = schema::cached_host_schema();
        let mut m = HashMap::with_capacity(
            base.components.len()
                + base.structs.len()
                + base.resources.len()
                + base.messages.len()
                + base.events.len(),
        );
        for (k, list) in [
            ("component", &base.components),
            ("struct", &base.structs),
            ("resource", &base.resources),
            ("message", &base.messages),
            ("event", &base.events),
        ] {
            for h in list {
                m.insert(h.name.as_str(), render_host_type_hover_card(k, h));
            }
        }
        m
    });
    map.get(n).map(String::as_str)
}

fn render_host_type_hover_card(k: &str, h: &HostTypeSchema) -> String {
    if h.is_opaque() {
        let feat_note = h
            .required_feature
            .as_deref()
            .map_or_else(String::new, |f| format!(" (feature `{f}`)"));
        let rust_note = if h.rust_import_path.is_empty() {
            String::new()
        } else {
            format!("\n- Rust type: `{}`", h.rust_import_path)
        };
        let layout_hdr = format!(
            "{}\n**Host Opaque Resource** `{}`{feat_note}{rust_note}",
            md!(
                "extern opaque resource {}; // non-POD borrow via Slot 4 res_ptr",
                h.name
            ),
            h.name
        );
        return if let Some((sum, ex)) = host_type_extra(&h.name) {
            fmt_card(&layout_hdr, sum, ex)
        } else {
            fmt_card(
                &layout_hdr,
                "Non-POD opaque host Bevy resource borrowed via `&R` / `&mut R` (`Slot 4 res_ptr`) and forwarded to direct-linked `extern fn` helpers.",
                &format!(
                    "extern opaque resource {};\n\nsys step(w: &{}) {{\n    // borrow `w` for extern leaf calls\n}}",
                    h.name, h.name
                ),
            )
        };
    }
    let kw = match h.kind {
        HostItemKind::EntityEvent => "entity event",
        _ => k,
    };
    let ro = ["", " [readonly]"][usize::from(h.readonly)];
    let mut layout_hdr = String::with_capacity(96 + h.fields.len() * 64);
    let _ = write!(
        layout_hdr,
        "```kratu\n#[repr(C)] extern {kw} {}{ro} // size: {} B, align: {} B, hash: 0x{:016x}\n```\n",
        h.name, h.size, h.align, h.schema_hash
    );
    for (idx, f) in h.fields.iter().enumerate() {
        if idx > 0 {
            layout_hdr.push('\n');
        }
        let _ = write!(
            layout_hdr,
            "- `{}: {}` — offset `{}`, size `{} B`, align `{} B`",
            f.name,
            f.ty.canonical_name(),
            f.offset,
            f.size,
            f.align
        );
    }
    if let Some((sum, ex)) = host_type_extra(&h.name) {
        fmt_card(&layout_hdr, sum, ex)
    } else {
        layout_hdr
    }
}

fn host_type_hover_md(s: &HostSchema, n: &str) -> Option<String> {
    if let Some(cached) = cached_default_host_type_hover(s, n) {
        return Some(cached.to_owned());
    }
    let groups = [
        ("component", &s.components),
        ("struct", &s.structs),
        ("resource", &s.resources),
        ("message", &s.messages),
        ("event", &s.events),
    ];
    for (k, list) in groups {
        if let Some(h) = list.iter().find(|h| h.name == n) {
            return Some(render_host_type_hover_card(k, h));
        }
    }
    None
}

/// Extracts `prefab Name(params...)` header from source text for completion details & hover,
/// resilient to syntax-broken buffers where `{` is missing or unclosed.
fn prefab_sig_header(text: &str, d: &Decl) -> String {
    let tail = text.get(d.name_span.start..).unwrap_or("");
    let after_name_off = d.name_span.len().min(tail.len());
    let after_name = &tail[after_name_off..];
    let ws_len = after_name.len() - after_name.trim_start().len();
    if after_name[ws_len..].starts_with('(') {
        let mut depth = 0i32;
        let mut sig_end = None;
        for (i, ch) in after_name[ws_len..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth <= 0 {
                        sig_end = Some(after_name_off + ws_len + i + ch.len_utf8());
                        break;
                    }
                }
                '{' | '}' | ';' if depth <= 1 => {
                    sig_end = Some(after_name_off + ws_len + i);
                    break;
                }
                _ => {}
            }
        }
        let end = sig_end.unwrap_or_else(|| {
            after_name
                .find('\n')
                .map_or(tail.len(), |nl| after_name_off + nl)
        });
        let raw = tail[..end].trim();
        if !raw.is_empty() {
            return format!("prefab {raw}");
        }
    }
    format!("prefab {}", d.name)
}

/// Parses `param: Type` bindings from a `prefab` header so completions survive early CST recovery breaks.
fn push_prefab_header_param_completions<'a>(
    out: &mut Vec<Value>,
    text: &'a str,
    d: &Decl,
    seen: &mut HashSet<&'a str>,
) {
    let tail = text.get(d.name_span.start..).unwrap_or("");
    let after_name_off = d.name_span.len().min(tail.len());
    let after_name = &tail[after_name_off..];
    let ws_len = after_name.len() - after_name.trim_start().len();
    let Some(from_open) = after_name[ws_len..].strip_prefix('(') else {
        return;
    };
    let mut depth = 1i32;
    let mut sig_end = None;
    for (i, ch) in from_open.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth <= 0 {
                    sig_end = Some(i);
                    break;
                }
            }
            '{' | '}' | ';' if depth <= 1 => {
                sig_end = Some(i);
                break;
            }
            _ => {}
        }
    }
    let end = sig_end.unwrap_or_else(|| from_open.find('\n').unwrap_or(from_open.len()));
    let inner = from_open[..end].trim();
    let mut start = 0usize;
    let mut pdepth = 0i32;
    let push_part = |part: &'a str, out: &mut Vec<Value>, seen: &mut HashSet<&'a str>| {
        if let Some((pname, pty)) = part.split_once(':') {
            let pname = pname.trim();
            let pty = pty.trim();
            if !pname.is_empty() && pname.bytes().all(is_ident_byte) && seen.insert(pname) {
                let detail = if pty.is_empty() { "param" } else { pty };
                out.push(completion_item(pname, K::VARIABLE, detail));
            }
        }
    };
    for (i, ch) in inner.char_indices() {
        match ch {
            '(' | '[' | '<' => pdepth += 1,
            ')' | ']' | '>' => pdepth = (pdepth - 1).max(0),
            ',' if pdepth == 0 => {
                push_part(&inner[start..i], out, seen);
                start = i + 1;
            }
            _ => {}
        }
    }
    push_part(&inner[start..], out, seen);
}

/// Builds a lightweight hover card from [`Decl`] alone when `MirModule` lacks the item (e.g.
/// `const` / `prefab` declarations or buffers with semantic errors).
fn fallback_decl_hover(d: &Decl, text: &str) -> Option<String> {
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
        "prefab" => {
            let sig = prefab_sig_header(text, d);
            Some(fmt_card(
                &format!("{}\n**User `prefab` Template** `{}`", md!("{sig}"), d.name),
                "Compile-time parameterized entity bundle template. Expands inline inside `spawn { ..Name(...) }`, `spawn_batch`, `.spawn(...)`, and `children [...]`.",
                &format!("spawn {{\n    ..{}(/* args */),\n}};", d.name),
            ))
        }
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

    /// Fast byte-level scan skipping a non-enum declaration body until a top-level `;` or
    /// balanced closing `}` (avoiding per-identifier tokenization inside `sys`/`fn` bodies).
    fn skip_non_enum_decl_body(&mut self, fallback_end: usize) -> usize {
        let mut br = 0i32;
        if let Some((x, xsp)) = self.peeked.take() {
            br += i32::from(x == "{") - i32::from(x == "}");
            if br == 0 && (x == ";" || x == "}") {
                return xsp.end;
            }
        }
        let b = self.text.as_bytes();
        let mut i = self.pos;
        while i < b.len() {
            let Some(rel) = b[i..]
                .iter()
                .position(|&c| matches!(c, b'{' | b'}' | b';' | b'/' | b'"'))
            else {
                self.pos = b.len();
                return fallback_end;
            };
            i += rel;
            match b[i] {
                b'{' => {
                    br += 1;
                    i += 1;
                }
                b'}' => {
                    br -= 1;
                    i += 1;
                    if br == 0 {
                        self.pos = i;
                        return i;
                    }
                }
                b';' => {
                    i += 1;
                    if br == 0 {
                        self.pos = i;
                        return i;
                    }
                }
                b'/' => {
                    if b.get(i + 1) == Some(&b'/') {
                        i = b[i + 2..]
                            .iter()
                            .position(|&c| c == b'\n')
                            .map_or(b.len(), |n| i + 2 + n);
                    } else if b.get(i + 1) == Some(&b'*') {
                        let mut depth = 1u32;
                        i += 2;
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
                    } else {
                        i += 1;
                    }
                }
                b'"' => {
                    i += 1;
                    while i < b.len() && b[i] != b'"' {
                        if b[i] == b'\\' && i + 1 < b.len() {
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    i = (i + 1).min(b.len());
                }
                _ => i += 1,
            }
        }
        self.pos = b.len();
        fallback_end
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
            let end_byte = if !is_en {
                cur.skip_non_enum_decl_body(sp.end)
            } else {
                let (mut br, mut en, mut def) = (0i32, true, false);
                let mut end_b = sp.end;
                while let Some((x, xsp)) = cur.next_tok() {
                    br += i32::from(x == "{") - i32::from(x == "}");
                    if br == 0 && (x == ";" || x == "}") {
                        end_b = xsp.end;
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
                end_b
            };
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
    match w {
        "module" => Some(("module", 2)),
        "component" => Some(("component", 23)),
        "tag" => Some(("tag", 20)),
        "resource" => Some(("resource", 19)),
        "state" => Some(("state", 10)),
        "substate" => Some(("substate", 10)),
        "fsm" => Some(("fsm", 10)),
        "relation" => Some(("relation", 11)),
        "event" => Some(("event", 24)),
        "entity" if nxt == Some("event") => Some(("entity event", 24)),
        "message" => Some(("message", 23)),
        "struct" => Some(("struct", 23)),
        "enum" => Some(("enum", 10)),
        "const" => Some(("const", 14)),
        "sys" => Some(("sys", 12)),
        "on" => Some(("on", 24)),
        "schedule" => Some(("schedule", 3)),
        "fn" => Some(("fn", 12)),
        "prefab" => Some(("prefab", 23)),
        _ => None,
    }
}

/// Comma-separated `MouseButton::*` variants offered after `MouseButton::`.
const MOUSE_BUTTON_VARIANTS: &str = "Left,Right,Middle,Back,Forward";
/// Comma-separated `debug::*` gizmo helpers offered after `debug::`.
const DEBUG_GIZMO_FNS: &str = "gizmo_line,gizmo_sphere,gizmo_aabb";
/// Semicolon-delimited `"<label>\t<detail>"` fluent query methods offered after `.`.
const FLUENT_METHODS: &str = "with<T>()\tPresence filter;without<T>()\tExclusion filter;changed<T>()\tChange-tick filter;added<T>()\tAdded-tick filter;related_from<Rel>(target)\tTarget-side relation filter;children_of(parent)\tDirect ChildOf filter;entity(e)\tSingle-entity Slot 5 lookup;named(\"name\")\tEntityName filter;filter(|c| )\tRow predicate filter;probe(\"label\")\tDev telemetry probe;update(|c| { })\tMutable chunk sink;for_each(|c| { })\tRead-only command sink;spawn(|c| { })\tBatch spawn sink;despawn()\tDespawn entities;trigger(|c| )\tTrigger event sink;send(|c| )\tSend message sink;reduce(init, |acc, c| )\tFold over rows;count()\tCount matched rows;any(|c| )\tShort-circuit predicate";
/// Comma-separated built-in math intrinsics offered in general expression completion.
const MATH_INTRINSICS: &str = "abs,min,max,clamp,mix,sqrt,sin,cos,dot,cross,length,normalize";
/// Comma-separated qualified built-in enum/debug shortcuts offered in general completion.
const BUILTIN_SNIPPETS: &str = "Key::Space,Key::Enter,Key::Escape,MouseButton::Left,MouseButton::Right,debug::gizmo_line,debug::gizmo_sphere,debug::gizmo_aabb";
/// Comma-separated Kratu ECS keywords and built-in macros offered in general completion.
const KEYWORD_ITEMS: &str = "prefab,query,single,messages,spawn,spawn_batch,insert,remove,despawn,observe,stop_propagation,set_state,in_state,add_relation,remove_relation,trigger,send,info!,warn!,error!,debug!,trace!,assert!";
/// Comma-separated `Key::*` variants offered after `Key::`.
const KEY_VARIANTS: &str = "A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,W,X,Y,Z,Digit0,Digit1,Digit2,Digit3,Digit4,Digit5,Digit6,Digit7,Digit8,Digit9,Up,Down,Left,Right,ArrowUp,ArrowDown,ArrowLeft,ArrowRight,Space,Enter,Escape,Backspace,Tab,ShiftLeft,ShiftRight,ControlLeft,ControlRight,AltLeft,AltRight,SuperLeft,SuperRight,F1,F2,F3,F4,F5,F6,F7,F8,F9,F10,F11,F12,Minus,Equal,BracketLeft,BracketRight,Backslash,Semicolon,Quote,Backquote,Comma,Period,Slash,Delete,Home,End,PageUp,PageDown,CapsLock";
