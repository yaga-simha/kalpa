//! Lossless `logos` + `rowan` CST lexer and 13-tier Pratt EBNF parser (`KRATU_SPEC.md §8`).
//!
//! # Intent
//! Parse `.kratu` source text into a **lossless Concrete Syntax Tree (CST)** that preserves every
//! byte of user input—whitespace, comments, `@meta(...)` visual node coordinates, and even
//! unparsed error tokens—so compiler diagnostics, LSP refactoring, and future visual editors
//! share one exact syntax representation.
//!
//! # How It Delivers
//! 1. **Lexing (`lexer::tokenize`):** Uses a `logos` DFA for whitespace, `//` line comments,
//!    38 hard keywords, identifiers, and punctuation, while delegating nested `/* ... */` block
//!    comments, escape-validated `"..."` strings, and strict numeric literals to stateful scanners.
//! 2. **Parsing (`parser::parse_tokens`):** Walks the non-trivia tokens via recursive descent
//!    for declarations/statements and a 13-tier Pratt loop for expressions, flushing trivia into
//!    a `rowan::GreenNodeBuilder` so nothing is ever dropped.
//! 3. **Green/Red `rowan` Tree:** [`ParseOutput`] stores an immutable, offset-free
//!    `rowan::GreenNode`. Calling `ParseOutput::root` wraps it in a lightweight `SyntaxNode`
//!    ("red" façade) that computes parent links and exact UTF-8 byte offsets on demand.
//!
//! # Constraints & Order of Operations
//! - **Lossless invariant:** `parse(src).root().unwrap().text() == src` holds unconditionally,
//!   even when `src` contains lexical (`E0001`) or syntactic (`E0002`, `E0205`, `E0303`) errors.
//! - **Non-aborting recovery:** Lexing and parsing always finish the entire file and collect all
//!   diagnostics into [`ParseOutput::diagnostics`]; downstream `sema` halts before pass 1 if any
//!   `Severity::Error` is present.
//!
//! # Outcomes
//! Produces [`ParseOutput`] containing the original `source`, all accumulated [`Diagnostic`]s,
//! and the `rowan` green tree, plus lightweight CST query helpers (`span_of`, `children_of`,
//! `first_child`, `tokens_non_trivia`, `has_token`, `path_text`) shared with `sema` and
//! `mir::lower`.
//!
//! # Example
//! ```
//! let out = kratu::parse("/* kept */ @meta(x: 1) module demo;\nconst K: u32 = 4;\n");
//! assert!(out.diagnostics.is_empty());
//! assert_eq!(out.source, "/* kept */ @meta(x: 1) module demo;\nconst K: u32 = 4;\n");
//! ```

mod lexer;
mod parser;

use crate::diagnostic::Diagnostic;

/// Generates `pub(crate) enum SyntaxKind` alongside a safe `from_u16` lookup table.
///
/// Keeping all token and composite node kinds in one macro guarantees `rowan::SyntaxKind(u16)`
/// round-trips in `O(1)` without `transmute` (`#![forbid(unsafe_code)]`).
macro_rules! syntax_kinds {
    ($($variant:ident),* $(,)?) => {
        /// Concrete syntax tree token and composite node kinds (1-to-1 with `KRATU_SPEC.md §8`).
        ///
        /// Both leaf tokens (trivia, literals, 38 hard keywords, punctuation) and interior
        /// composite nodes (`SourceFile` through `ArgList`) share one compact `#[repr(u16)]`
        /// enum as required by `rowan::Language`.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u16)]
        pub(crate) enum SyntaxKind {
            $($variant,)*
        }

        impl SyntaxKind {
            /// Converts a raw `u16` tag back into a `SyntaxKind`, returning `None` if out of range.
            pub(crate) fn from_u16(raw: u16) -> Option<Self> {
                const ALL: &[SyntaxKind] = &[$(SyntaxKind::$variant,)*];
                ALL.get(raw as usize).copied()
            }
        }
    };
}

syntax_kinds!(
    // --- Trivia & Special Tokens ---
    Whitespace,
    LineComment,
    BlockComment,
    Error,
    // --- Literals & Identifiers ---
    Ident,
    IntLit,
    FloatLit,
    StringLit,
    // --- 38 Hard Keywords ---
    KwModule,
    KwUse,
    KwExtern,
    KwConst,
    KwStruct,
    KwEnum,
    KwComponent,
    KwTag,
    KwResource,
    KwState,
    KwSubstate,
    KwFsm,
    KwRelation,
    KwEvent,
    KwMessage,
    KwSchedule,
    KwSys,
    KwOn,
    KwFn,
    KwLet,
    KwMut,
    KwIf,
    KwElse,
    KwFor,
    KwIn,
    KwMatch,
    KwReturn,
    KwBreak,
    KwContinue,
    KwAs,
    KwTrue,
    KwFalse,
    KwSpawn,
    KwSpawnBatch,
    KwSetState,
    KwOnce,
    KwWhile,
    KwLoop,
    // --- Punctuation & Operators ---
    DotDotEq,
    DotDot,
    ColonColon,
    FatArrow,
    ThinArrow,
    Le,
    Ge,
    EqEq,
    Ne,
    AndAnd,
    OrOr,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,
    Shl,
    Shr,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Dot,
    Colon,
    Eq,
    Lt,
    Gt,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Amp,
    Pipe,
    Caret,
    Tilde,
    At,
    Question,
    // --- CST Composite Nodes (1-to-1 with EBNF non-terminals) ---
    SourceFile,
    Attr,
    MetaKv,
    MetaVal,
    Path,
    Type,
    ArrayType,
    OptionType,
    InlineStrType,
    TupleType,
    UseDecl,
    ExternDecl,
    ConstDecl,
    StructDecl,
    EnumDecl,
    EnumVariant,
    TagDecl,
    RelDecl,
    CompDecl,
    RequireClause,
    ResDecl,
    EventDecl,
    MsgDecl,
    FieldBlock,
    FieldDecl,
    StateDecl,
    SubStateDecl,
    StateVariant,
    FsmDecl,
    FsmHook,
    FsmTransition,
    SchedDecl,
    SchedRef,
    SchedMod,
    SchedNode,
    SysDecl,
    SysParamList,
    SysParam,
    ObsDecl,
    FnDecl,
    PrefabDecl,
    ParamList,
    Param,
    Block,
    LetStmt,
    SpawnStmt,
    SpawnBody,
    CompInitEntry,
    PrefabSpread,
    ChildrenBlock,
    SpawnBatchStmt,
    InsertStmt,
    RemoveStmt,
    DespawnStmt,
    SetStateStmt,
    RelStmt,
    TriggerStmt,
    SendStmt,
    IfStmt,
    MatchStmt,
    ForStmt,
    BreakStmt,
    ContinueStmt,
    ReturnStmt,
    LogStmt,
    AssertStmt,
    AssignOrExprStmt,
    ChainExpr,
    QuerySrc,
    SingleSrc,
    QueryTerm,
    MsgSrc,
    ChainOp,
    Closure,
    ClosureTupleParam,
    ParenExpr,
    TupleExpr,
    ArrayExpr,
    ArrayIndexInit,
    UnaryExpr,
    BinaryExpr,
    CastExpr,
    CallExpr,
    FieldExpr,
    IndexExpr,
    StructLitExpr,
    RefExpr,
    InStateExpr,
    SomeExpr,
    IfExpr,
    MatchExpr,
    MatchArm,
    Pattern,
    TuplePat,
    FieldPatList,
    FieldPat,
    FieldInitList,
    FieldInit,
    ArgList,
);

impl SyntaxKind {
    /// True for one of the 38 hard keywords (`module`..=`loop`).
    pub(crate) fn is_hard_keyword(self) -> bool {
        (self as u16) >= (Self::KwModule as u16) && (self as u16) <= (Self::KwLoop as u16)
    }

    /// True for whitespace and comments that are preserved in the CST but skipped during parsing.
    pub(crate) fn is_trivia(self) -> bool {
        matches!(
            self,
            Self::Whitespace | Self::LineComment | Self::BlockComment
        )
    }

    /// True for statement-level assignment and compound-assignment operators (`Tier 1`).
    pub(crate) fn is_assign_op(self) -> bool {
        matches!(
            self,
            Self::Eq
                | Self::PlusEq
                | Self::MinusEq
                | Self::StarEq
                | Self::SlashEq
                | Self::PercentEq
                | Self::AmpEq
                | Self::PipeEq
                | Self::CaretEq
                | Self::ShlEq
                | Self::ShrEq
        )
    }
}

impl From<SyntaxKind> for rowan::SyntaxKind {
    fn from(kind: SyntaxKind) -> Self {
        Self(kind as u16)
    }
}

/// Zero-sized `rowan` language tag binding [`SyntaxKind`] to Kratu's lossless CSTs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum KratuLang {}

impl rowan::Language for KratuLang {
    type Kind = SyntaxKind;

    fn kind_from_raw(raw: rowan::SyntaxKind) -> Self::Kind {
        SyntaxKind::from_u16(raw.0).unwrap_or(SyntaxKind::Error)
    }

    fn kind_to_raw(kind: Self::Kind) -> rowan::SyntaxKind {
        rowan::SyntaxKind(kind as u16)
    }
}

/// Typed `rowan` interior CST node for Kratu.
pub(crate) type SyntaxNode = rowan::SyntaxNode<KratuLang>;
/// Typed `rowan` leaf CST token for Kratu.
pub(crate) type SyntaxToken = rowan::SyntaxToken<KratuLang>;
/// Offset-based `rowan` pointer to a CST node for side-table keys.
pub(crate) type SyntaxNodePtr = rowan::ast::SyntaxNodePtr<KratuLang>;

/// Lossless syntax parse result preserving all source trivia, `@meta` attributes, and diagnostics.
#[derive(Clone, Debug, Default)]
pub struct ParseOutput {
    /// Original UTF-8 source text.
    pub source: String,
    /// Lexical (`E0001`) and syntactic (`E0002`, `E0205`, `E0303`) diagnostics emitted during parsing.
    pub diagnostics: Vec<Diagnostic>,
    pub(crate) green: Option<rowan::GreenNode>,
}

impl ParseOutput {
    /// Returns the root lossless CST node (`SyntaxKind::SourceFile`) when parsing produced a tree.
    pub(crate) fn root(&self) -> Option<SyntaxNode> {
        self.green.clone().map(SyntaxNode::new_root)
    }
}

/// Lexes and parses Kratu source text into a lossless [`ParseOutput`].
///
/// Lexical errors (`E0001`) and syntactic errors (`E0002`/`E0205`/`E0303`) are accumulated in
/// [`ParseOutput::diagnostics`] without aborting tree construction.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn parse(source: &str) -> ParseOutput {
    let (tokens, mut diagnostics) = lexer::tokenize(source);
    let (green, parse_diags) = parser::parse_tokens(source, &tokens);
    diagnostics.extend(parse_diags);
    ParseOutput {
        source: source.to_owned(),
        diagnostics,
        green: Some(green),
    }
}

// --- Lightweight CST query helpers shared by `sema` and `mir::lower` ---

/// Returns the UTF-8 byte range of `node` in the original source text.
pub(crate) fn span_of(node: &SyntaxNode) -> core::ops::Range<usize> {
    let r = node.text_range();
    usize::from(r.start())..usize::from(r.end())
}

/// Collects all direct child nodes of `node` matching `kind` in source order.
pub(crate) fn children_of(node: &SyntaxNode, kind: SyntaxKind) -> Vec<SyntaxNode> {
    node.children().filter(|c| c.kind() == kind).collect()
}

/// Returns the first direct child node of `node` matching `kind`, if any.
pub(crate) fn first_child(node: &SyntaxNode, kind: SyntaxKind) -> Option<SyntaxNode> {
    node.children().find(|c| c.kind() == kind)
}

/// Collects all direct non-trivia tokens belonging to `node` (skipping whitespace and comments).
pub(crate) fn tokens_non_trivia(node: &SyntaxNode) -> Vec<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| !t.kind().is_trivia())
        .collect()
}

/// Returns `true` if `node` contains a direct child token of `kind`.
pub(crate) fn has_token(node: &SyntaxNode, kind: SyntaxKind) -> bool {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .any(|t| t.kind() == kind)
}

/// Concatenates the non-trivia tokens of a `Path` node into its canonical string (e.g. `"State::Playing"`).
pub(crate) fn path_text(node: &SyntaxNode) -> String {
    let mut out = String::with_capacity(usize::from(node.text_range().len()));
    for elem in node.children_with_tokens() {
        if let Some(tok) = elem.into_token()
            && !tok.kind().is_trivia()
        {
            out.push_str(tok.text());
        }
    }
    out
}

/// Positional destructured closure parameter scope extracted from the lossless CST for IDE tooling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DestructuredClosureScope {
    /// UTF-8 byte span covering the closure (`Closure`, `ChainOp`, or `FsmTransition`).
    pub span: core::ops::Range<usize>,
    /// `(binding_name, component_or_message_type, access_label)` tuples in parameter order.
    pub bindings: Vec<(String, String, &'static str)>,
}

/// Collects all destructured closure scopes (`|(a, b)|` on `query`, `single`, `messages`, `fsm`)
/// directly from a [`ParseOutput`] CST (preserving accuracy even on partially edited buffers).
pub fn collect_destructured_closure_scopes(parse: &ParseOutput) -> Vec<DestructuredClosureScope> {
    let Some(root) = parse.root() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for node in root.descendants() {
        match node.kind() {
            SyntaxKind::ChainExpr => {
                let terms = extract_chain_src_terms(&node);
                if terms.is_empty() {
                    continue;
                }
                for op in children_of(&node, SyntaxKind::ChainOp) {
                    if let Some(cl) = first_child(&op, SyntaxKind::Closure) {
                        if let Some(ctp) = first_child(&cl, SyntaxKind::ClosureTupleParam) {
                            push_ctp_scope(&ctp, span_of(&cl), &terms, &mut out);
                        }
                    } else if let Some(ctp) = first_child(&op, SyntaxKind::ClosureTupleParam) {
                        push_ctp_scope(&ctp, span_of(&op), &terms, &mut out);
                    }
                }
            }
            SyntaxKind::FsmDecl => {
                let Some(qs) = first_child(&node, SyntaxKind::QuerySrc) else {
                    continue;
                };
                let terms = extract_query_src_terms(&qs);
                if terms.is_empty() {
                    continue;
                }
                for sv in children_of(&node, SyntaxKind::StateVariant) {
                    for hook in children_of(&sv, SyntaxKind::FsmHook) {
                        if let Some(cl) = first_child(&hook, SyntaxKind::Closure)
                            && let Some(ctp) = first_child(&cl, SyntaxKind::ClosureTupleParam)
                        {
                            push_ctp_scope(&ctp, span_of(&cl), &terms, &mut out);
                        }
                    }
                }
                for tr in children_of(&node, SyntaxKind::FsmTransition) {
                    if let Some(ctp) = first_child(&tr, SyntaxKind::ClosureTupleParam) {
                        push_ctp_scope(&ctp, span_of(&tr), &terms, &mut out);
                    }
                    if let Some(cl) = first_child(&tr, SyntaxKind::Closure)
                        && let Some(ctp) = first_child(&cl, SyntaxKind::ClosureTupleParam)
                    {
                        push_ctp_scope(&ctp, span_of(&cl), &terms, &mut out);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn push_ctp_scope(
    ctp: &SyntaxNode,
    span: core::ops::Range<usize>,
    terms: &[(String, &'static str)],
    out: &mut Vec<DestructuredClosureScope>,
) {
    let bindings: Vec<(String, String, &'static str)> = tokens_non_trivia(ctp)
        .into_iter()
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .enumerate()
        .filter_map(|(i, tok)| {
            if tok.text() == "_" {
                return None;
            }
            let (ty, acc) = terms.get(i)?;
            Some((tok.text().to_owned(), ty.clone(), *acc))
        })
        .collect();
    if !bindings.is_empty() {
        out.push(DestructuredClosureScope { span, bindings });
    }
}

fn extract_chain_src_terms(chain: &SyntaxNode) -> Vec<(String, &'static str)> {
    if let Some(qs) = first_child(chain, SyntaxKind::QuerySrc)
        .or_else(|| first_child(chain, SyntaxKind::SingleSrc))
    {
        return extract_query_src_terms(&qs);
    }
    if let Some(ms) = first_child(chain, SyntaxKind::MsgSrc)
        && let Some(p) = first_child(&ms, SyntaxKind::Path)
    {
        return vec![(path_text(&p), "Read")];
    }
    Vec::new()
}

fn extract_query_src_terms(qs: &SyntaxNode) -> Vec<(String, &'static str)> {
    extract_query_src_terms_full(qs)
        .into_iter()
        .map(|(_, ty, acc)| (ty, acc))
        .collect()
}

fn extract_query_src_terms_full(qs: &SyntaxNode) -> Vec<(String, String, &'static str)> {
    children_of(qs, SyntaxKind::QueryTerm)
        .into_iter()
        .filter_map(|qt| {
            let toks = tokens_non_trivia(&qt);
            let bind_name = toks
                .iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned())?;
            if first_child(&qt, SyntaxKind::Path).is_none()
                && toks.iter().any(|t| t.text() == "Entity")
            {
                return Some((bind_name, "Entity".to_owned(), "Entity"));
            }
            let p = first_child(&qt, SyntaxKind::Path)?;
            let access = match (
                has_token(&qt, SyntaxKind::Question) || has_token(&qt, SyntaxKind::Lt),
                has_token(&qt, SyntaxKind::KwMut),
            ) {
                (true, true) => "OptWrite",
                (true, false) => "OptRead",
                (false, true) => "Write",
                (false, false) => "Read",
            };
            Some((bind_name, path_text(&p), access))
        })
        .collect()
}

/// A local variable or system/function parameter binding extracted from the CST for IDE fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CstLocalBinding {
    /// UTF-8 byte span of the enclosing block or callable declaration.
    pub scope_span: core::ops::Range<usize>,
    /// Bound identifier name.
    pub name: String,
    /// Resolved type/component name (unwrapping `Option<T>` when `is_opt` is true).
    pub ty_name: String,
    /// `true` when the binding itself has type `Option<ty_name>` (e.g. `let hero = single(p: &Pos)`).
    pub is_opt: bool,
    /// `true` for `&T` / `&mut T` system resource parameters.
    pub is_res_param: bool,
    /// `true` for `&mut` resource parameters.
    pub is_mut: bool,
    /// `true` when inferred from an unsuffixed numeric literal without explicit type annotation
    /// (so analyzed `MirModule` types take precedence when available).
    pub is_inferred_default: bool,
}

/// Non-destructured closure cursor scope (`|c|`) extracted from the CST for IDE fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CstCursorScope {
    /// UTF-8 byte span covering the closure or transition.
    pub span: core::ops::Range<usize>,
    /// Query cursor parameter name (e.g. `"c"`).
    pub cursor_name: String,
    /// `(binding_name, comp_or_msg_name, access_label)` tuples in query order.
    pub terms: Vec<(String, String, &'static str)>,
}

/// Lexical binding scope recorded directly from CST declarations (`let`, `if let`, `match`,
/// `for`, destructured closure parameters) even when the initializer/scrutinee type is unknown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CstBindingScope {
    /// UTF-8 byte span where this binding is in scope.
    pub scope_span: core::ops::Range<usize>,
    /// Bound identifier name.
    pub name: String,
    /// `true` for pattern/loop/closure bindings nested inside `if let`, `match`, `for`, or `|(...)|`.
    pub is_branch_pat: bool,
    /// 0-based declaration ordinal of `name` within the enclosing callable's MIR-lowered body
    /// (`None` for virtual/query-column bindings that do not emit a MIR binding node).
    pub mir_decl_ordinal: Option<usize>,
}

/// Lightweight CST fallback metadata extracted directly from [`ParseOutput`] for IDE tooling
/// when semantic analysis fails or `MirModule` is absent (e.g., fresh incomplete buffers).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CstLspFallback {
    /// `(type_name, vec![(field_name, field_type_text)])` for user-declared types and relations.
    pub type_fields: Vec<(String, Vec<(String, String)>)>,
    /// `(ident_span, owner_type_name, field_name)` for `FieldDecl` and `StructLitExpr` `FieldInit` entries.
    pub field_decls: Vec<(core::ops::Range<usize>, String, String)>,
    /// Local and parameter bindings inside `sys`, `on`, `fn`, `fsm`, `let`, and `if let`.
    pub local_bindings: Vec<CstLocalBinding>,
    /// Non-destructured closure cursor scopes (`|c|`).
    pub cursor_scopes: Vec<CstCursorScope>,
    /// All lexical binding spans (including bindings whose CST type could not be inferred).
    pub binding_scopes: Vec<CstBindingScope>,
    /// Byte spans of `on_enter` / `tick` / `on_exit` keyword tokens in `FsmHook` headers.
    pub fsm_hook_kw_spans: Vec<core::ops::Range<usize>>,
}

#[derive(Clone)]
enum CstValTy {
    Named(String),
    Option(Box<CstValTy>),
    Tuple(Vec<CstValTy>),
    Unknown,
}

/// Extracts user type fields, local/parameter bindings, and query cursor scopes directly from
/// a [`ParseOutput`] CST so completion and hover work accurately mid-edit even when `MirModule`
/// is `None`.
pub fn collect_cst_lsp_fallback(parse: &ParseOutput) -> CstLspFallback {
    let Some(root) = parse.root() else {
        return CstLspFallback::default();
    };
    let mut out = CstLspFallback::default();

    let mut fn_rets: Vec<(String, CstValTy)> = Vec::new();
    let mut const_ints: Vec<(String, usize)> = Vec::new();
    for node in root.children() {
        match node.kind() {
            SyntaxKind::CompDecl
            | SyntaxKind::StructDecl
            | SyntaxKind::ResDecl
            | SyntaxKind::MsgDecl
            | SyntaxKind::EventDecl => {
                let toks = tokens_non_trivia(&node);
                let name = if node.kind() == SyntaxKind::EventDecl {
                    toks.iter()
                        .position(|t| t.kind() == SyntaxKind::KwEvent)
                        .and_then(|i| toks[i + 1..].iter().find(|t| t.kind() == SyntaxKind::Ident))
                        .map(|t| t.text().to_owned())
                } else {
                    toks.iter()
                        .find(|t| t.kind() == SyntaxKind::Ident)
                        .map(|t| t.text().to_owned())
                };
                if let Some(tname) = name {
                    let mut fields = Vec::new();
                    if let Some(fb) = first_child(&node, SyntaxKind::FieldBlock) {
                        for fd in children_of(&fb, SyntaxKind::FieldDecl) {
                            let ftoks = tokens_non_trivia(&fd);
                            if let Some(ftok) = ftoks.iter().find(|t| t.kind() == SyntaxKind::Ident)
                            {
                                let fname = ftok.text().to_owned();
                                let fty = first_child(&fd, SyntaxKind::Type).map_or_else(
                                    || "unknown".to_owned(),
                                    |t| {
                                        t.text()
                                            .to_string()
                                            .split_whitespace()
                                            .collect::<Vec<_>>()
                                            .join(" ")
                                    },
                                );
                                let r = ftok.text_range();
                                out.field_decls.push((
                                    usize::from(r.start())..usize::from(r.end()),
                                    tname.clone(),
                                    fname.clone(),
                                ));
                                fields.push((fname, fty));
                            }
                        }
                    }
                    out.type_fields.push((tname, fields));
                }
            }
            SyntaxKind::RelDecl => {
                if let Some(rname) = tokens_non_trivia(&node)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map(|t| t.text().to_owned())
                {
                    out.type_fields
                        .push((rname, vec![("target".to_owned(), "Entity".to_owned())]));
                }
            }
            SyntaxKind::FnDecl => {
                if let Some(fname) = tokens_non_trivia(&node)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map(|t| t.text().to_owned())
                    && let Some(ret_ty) = first_child(&node, SyntaxKind::Type)
                    && let Some(vty) = cst_type_to_val_ty(&ret_ty)
                {
                    fn_rets.push((fname, vty));
                }
            }
            SyntaxKind::ConstDecl => {
                if let Some(cname) = tokens_non_trivia(&node)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map(|t| t.text().to_owned())
                {
                    let mut after_eq = node
                        .children_with_tokens()
                        .skip_while(|e| e.kind() != SyntaxKind::Eq)
                        .skip(1)
                        .filter(|e| match e {
                            rowan::NodeOrToken::Token(t) => {
                                !t.kind().is_trivia() && t.kind() != SyntaxKind::Semi
                            }
                            rowan::NodeOrToken::Node(_) => true,
                        });
                    if let Some(first) = after_eq.next()
                        && after_eq.next().is_none()
                    {
                        let val = match first {
                            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::IntLit => {
                                parse_cst_usize(t.text())
                            }
                            rowan::NodeOrToken::Node(p) if p.kind() == SyntaxKind::Path => {
                                let pname = path_text(&p);
                                const_ints
                                    .iter()
                                    .find(|(n, _)| n == &pname)
                                    .map(|(_, v)| *v)
                            }
                            _ => None,
                        };
                        if let Some(v) = val {
                            const_ints.push((cname, v));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut walker = CstFallbackWalker {
        fn_rets: &fn_rets,
        const_ints: &const_ints,
        cst_env: Vec::new(),
        opt_col_vars: Vec::new(),
        ord_counts: std::collections::HashMap::new(),
        out,
    };
    for node in root.children() {
        walker.ord_counts.clear();
        walker.walk_node(&node);
    }

    walker.out
}

enum CstClosureParam {
    Single(String),
    Tuple(SyntaxNode),
}

struct CstFallbackWalker<'a> {
    fn_rets: &'a [(String, CstValTy)],
    const_ints: &'a [(String, usize)],
    cst_env: Vec<(core::ops::Range<usize>, String, CstValTy)>,
    opt_col_vars: Vec<(core::ops::Range<usize>, String)>,
    ord_counts: std::collections::HashMap<String, usize>,
    out: CstLspFallback,
}

impl CstFallbackWalker<'_> {
    fn next_ord(&mut self, name: &str) -> usize {
        let entry = self.ord_counts.entry(name.to_owned()).or_insert(0);
        let ord = *entry;
        *entry += 1;
        ord
    }

    fn record_closure_terms(
        &mut self,
        ctp: &SyntaxNode,
        span: &core::ops::Range<usize>,
        terms: &[(String, String, &'static str)],
    ) {
        push_ctp_env(ctp, span, terms, &mut self.cst_env);
        for (i, tok) in tokens_non_trivia(ctp)
            .into_iter()
            .filter(|t| t.kind() == SyntaxKind::Ident)
            .enumerate()
        {
            if tok.text() == "_" {
                continue;
            }
            let bname = tok.text().to_owned();
            if let Some((_, _, acc)) = terms.get(i)
                && matches!(*acc, "OptRead" | "OptWrite")
            {
                self.opt_col_vars.push((span.clone(), bname.clone()));
            }
            self.out.binding_scopes.push(CstBindingScope {
                scope_span: span.clone(),
                name: bname,
                is_branch_pat: true,
                mir_decl_ordinal: None,
            });
        }
    }

    fn apply_closure_header(
        &mut self,
        node: &SyntaxNode,
        span: core::ops::Range<usize>,
        terms: &[(String, String, &'static str)],
    ) {
        if let Some(ctp) = first_child(node, SyntaxKind::ClosureTupleParam) {
            self.record_closure_terms(&ctp, &span, terms);
        } else if let Some(cname) = first_pipe_ident(node)
            && !terms.is_empty()
        {
            self.out.cursor_scopes.push(CstCursorScope {
                span,
                cursor_name: cname,
                terms: terms.to_vec(),
            });
        }
    }

    fn walk_chain_op(
        &mut self,
        op: &SyntaxNode,
        op_name: &str,
        terms: &[(String, String, &'static str)],
    ) {
        if op_name == "reduce" {
            let init_node = op
                .children()
                .find(|c| !matches!(c.kind(), SyntaxKind::Closure | SyntaxKind::Error));
            let init_ty = init_node.and_then(|init| {
                self.walk_node(&init);
                infer_cst_expr_ty(
                    &init,
                    &self.cst_env,
                    self.fn_rets,
                    self.const_ints,
                    &self.out,
                )
            });
            if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                let sp = span_of(&cl);
                let params = extract_cst_closure_params(&cl);
                if let Some(CstClosureParam::Single(acc)) = params.first()
                    && acc != "_"
                {
                    let ord = self.next_ord(acc);
                    self.out.binding_scopes.push(CstBindingScope {
                        scope_span: sp.clone(),
                        name: acc.clone(),
                        is_branch_pat: true,
                        mir_decl_ordinal: Some(ord),
                    });
                    if let Some(ref ty) = init_ty {
                        push_cst_binding(
                            acc,
                            ty,
                            &sp,
                            &mut self.out.local_bindings,
                            &mut self.cst_env,
                        );
                    }
                }
                match params.get(1) {
                    Some(CstClosureParam::Tuple(ctp)) => {
                        self.record_closure_terms(ctp, &sp, terms);
                    }
                    Some(CstClosureParam::Single(cname)) if !terms.is_empty() => {
                        self.out.cursor_scopes.push(CstCursorScope {
                            span: sp,
                            cursor_name: cname.clone(),
                            terms: terms.to_vec(),
                        });
                    }
                    _ => {}
                }
                for ch in cl.children() {
                    if ch.kind() != SyntaxKind::ClosureTupleParam {
                        self.walk_node(&ch);
                    }
                }
            }
            return;
        }
        if let Some(cl) = first_child(op, SyntaxKind::Closure) {
            self.apply_closure_header(&cl, span_of(&cl), terms);
        } else {
            self.apply_closure_header(op, span_of(op), terms);
        }
        for ch in op.children() {
            if ch.kind() != SyntaxKind::ClosureTupleParam {
                self.walk_node(&ch);
            }
        }
    }

    fn walk_node(&mut self, node: &SyntaxNode) {
        match node.kind() {
            SyntaxKind::SysDecl | SyntaxKind::ObsDecl => {
                let scope_span = span_of(node);
                if let Some(spl) = first_child(node, SyntaxKind::SysParamList) {
                    for sp in children_of(&spl, SyntaxKind::SysParam) {
                        if let Some(pname) = tokens_non_trivia(&sp)
                            .into_iter()
                            .find(|t| t.kind() == SyntaxKind::Ident)
                            .map(|t| t.text().to_owned())
                            && let Some(p) = first_child(&sp, SyntaxKind::Path)
                        {
                            let ty_name = path_text(&p);
                            self.cst_env.push((
                                scope_span.clone(),
                                pname.clone(),
                                CstValTy::Named(ty_name.clone()),
                            ));
                            self.out.local_bindings.push(CstLocalBinding {
                                scope_span: scope_span.clone(),
                                name: pname,
                                ty_name,
                                is_opt: false,
                                is_res_param: true,
                                is_mut: has_token(&sp, SyntaxKind::KwMut),
                                is_inferred_default: false,
                            });
                        }
                    }
                }
                for ch in node.children() {
                    if ch.kind() != SyntaxKind::SysParamList {
                        self.walk_node(&ch);
                    }
                }
            }
            SyntaxKind::FsmDecl => {
                let scope_span = span_of(node);
                if let Some(spl) = first_child(node, SyntaxKind::SysParamList) {
                    for sp in children_of(&spl, SyntaxKind::SysParam) {
                        if let Some(pname) = tokens_non_trivia(&sp)
                            .into_iter()
                            .find(|t| t.kind() == SyntaxKind::Ident)
                            .map(|t| t.text().to_owned())
                            && let Some(p) = first_child(&sp, SyntaxKind::Path)
                        {
                            let ty_name = path_text(&p);
                            self.cst_env.push((
                                scope_span.clone(),
                                pname.clone(),
                                CstValTy::Named(ty_name.clone()),
                            ));
                            self.out.local_bindings.push(CstLocalBinding {
                                scope_span: scope_span.clone(),
                                name: pname,
                                ty_name,
                                is_opt: false,
                                is_res_param: true,
                                is_mut: has_token(&sp, SyntaxKind::KwMut),
                                is_inferred_default: false,
                            });
                        }
                    }
                }
                let terms = first_child(node, SyntaxKind::QuerySrc)
                    .map(|qs| extract_query_src_terms_full(&qs))
                    .unwrap_or_default();
                let mut variant_order: Vec<String> = Vec::new();
                let mut on_enter_map: std::collections::HashMap<String, SyntaxNode> =
                    std::collections::HashMap::new();
                let mut tick_map: std::collections::HashMap<String, SyntaxNode> =
                    std::collections::HashMap::new();
                let mut on_exit_map: std::collections::HashMap<String, SyntaxNode> =
                    std::collections::HashMap::new();
                let mut extra_hooks: Vec<SyntaxNode> = Vec::new();
                for sv in children_of(node, SyntaxKind::StateVariant) {
                    let Some(vname) = tokens_non_trivia(&sv)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident)
                        .map(|t| t.text().to_owned())
                    else {
                        continue;
                    };
                    for hook in children_of(&sv, SyntaxKind::FsmHook) {
                        let kw_tok = tokens_non_trivia(&hook)
                            .into_iter()
                            .find(|t| t.kind() == SyntaxKind::Ident);
                        if let Some(ref kt) = kw_tok
                            && matches!(kt.text(), "on_enter" | "tick" | "on_exit")
                        {
                            let r = kt.text_range();
                            self.out
                                .fsm_hook_kw_spans
                                .push(usize::from(r.start())..usize::from(r.end()));
                        }
                        let Some(cl) = first_child(&hook, SyntaxKind::Closure) else {
                            continue;
                        };
                        let hkind = kw_tok.map(|t| t.text().to_owned());
                        match hkind.as_deref() {
                            Some("on_enter") if !on_enter_map.contains_key(&vname) => {
                                on_enter_map.insert(vname.clone(), cl);
                            }
                            Some("tick") if !tick_map.contains_key(&vname) => {
                                tick_map.insert(vname.clone(), cl);
                            }
                            Some("on_exit") if !on_exit_map.contains_key(&vname) => {
                                on_exit_map.insert(vname.clone(), cl);
                            }
                            _ => extra_hooks.push(cl),
                        }
                    }
                    variant_order.push(vname);
                }

                let walk_hook_cl = |this: &mut Self, cl: &SyntaxNode| {
                    this.apply_closure_header(cl, span_of(cl), &terms);
                    for ch in cl.children() {
                        if ch.kind() != SyntaxKind::ClosureTupleParam {
                            this.walk_node(&ch);
                        }
                    }
                };
                let mut walked_on_exit: std::collections::HashMap<String, Vec<(String, usize)>> =
                    std::collections::HashMap::new();
                let mut walked_on_enter: std::collections::HashMap<String, Vec<(String, usize)>> =
                    std::collections::HashMap::new();
                let bump_delta = |ords: &mut std::collections::HashMap<String, usize>,
                                  delta: &[(String, usize)]| {
                    for (k, d) in delta {
                        *ords.entry(k.clone()).or_insert(0) += *d;
                    }
                };
                let walk_cached_hook = |this: &mut Self,
                                        vname: &str,
                                        hook_map: &std::collections::HashMap<
                    String,
                    SyntaxNode,
                >,
                                        walked: &mut std::collections::HashMap<
                    String,
                    Vec<(String, usize)>,
                >| {
                    if let Some(delta) = walked.get(vname) {
                        bump_delta(&mut this.ord_counts, delta);
                    } else if let Some(cl) = hook_map.get(vname) {
                        let before = this.ord_counts.clone();
                        walk_hook_cl(this, cl);
                        let mut delta = Vec::new();
                        for (k, after_v) in &this.ord_counts {
                            let prev_v = before.get(k).copied().unwrap_or(0);
                            if *after_v > prev_v {
                                delta.push((k.clone(), *after_v - prev_v));
                            }
                        }
                        walked.insert(vname.to_owned(), delta);
                    }
                };

                let transitions = children_of(node, SyntaxKind::FsmTransition);
                let mut visited = vec![false; transitions.len()];
                let walk_tr = |this: &mut Self,
                               tr: &SyntaxNode,
                               from_name: Option<&str>,
                               walked_exit: &mut std::collections::HashMap<
                    String,
                    Vec<(String, usize)>,
                >,
                               walked_enter: &mut std::collections::HashMap<
                    String,
                    Vec<(String, usize)>,
                >| {
                    this.apply_closure_header(tr, span_of(tr), &terms);
                    for ch in tr.children() {
                        if !matches!(
                            ch.kind(),
                            SyntaxKind::Closure | SyntaxKind::ClosureTupleParam
                        ) {
                            this.walk_node(&ch);
                        }
                    }
                    if let Some(fname) = from_name {
                        walk_cached_hook(this, fname, &on_exit_map, walked_exit);
                    }
                    if let Some(cl) = first_child(tr, SyntaxKind::Closure) {
                        this.apply_closure_header(&cl, span_of(&cl), &terms);
                        for ch in cl.children() {
                            if ch.kind() != SyntaxKind::ClosureTupleParam {
                                this.walk_node(&ch);
                            }
                        }
                    }
                    if let Some(to_tok) = tokens_non_trivia(tr).get(3) {
                        walk_cached_hook(this, to_tok.text(), &on_enter_map, walked_enter);
                    }
                };
                for vname in &variant_order {
                    if let Some(tick_cl) = tick_map.get(vname) {
                        walk_hook_cl(self, tick_cl);
                    }
                    for (idx, tr) in transitions.iter().enumerate() {
                        if !visited[idx]
                            && tokens_non_trivia(tr)
                                .get(1)
                                .is_some_and(|t| t.text() == vname)
                        {
                            visited[idx] = true;
                            walk_tr(
                                self,
                                tr,
                                Some(vname.as_str()),
                                &mut walked_on_exit,
                                &mut walked_on_enter,
                            );
                        }
                    }
                }
                for (idx, tr) in transitions.iter().enumerate() {
                    if !visited[idx] {
                        walk_tr(self, tr, None, &mut walked_on_exit, &mut walked_on_enter);
                    }
                }
                for vname in &variant_order {
                    if !walked_on_enter.contains_key(vname)
                        && let Some(cl) = on_enter_map.get(vname)
                    {
                        walk_hook_cl(self, cl);
                    }
                    if !walked_on_exit.contains_key(vname)
                        && let Some(cl) = on_exit_map.get(vname)
                    {
                        walk_hook_cl(self, cl);
                    }
                }
                for cl in &extra_hooks {
                    walk_hook_cl(self, cl);
                }
            }
            SyntaxKind::FnDecl | SyntaxKind::PrefabDecl => {
                let scope_span = span_of(node);
                if let Some(pl) = first_child(node, SyntaxKind::ParamList) {
                    for param in children_of(&pl, SyntaxKind::Param) {
                        if let Some(pname) = tokens_non_trivia(&param)
                            .into_iter()
                            .find(|t| t.kind() == SyntaxKind::Ident)
                            .map(|t| t.text().to_owned())
                            && let Some(ty_node) = first_child(&param, SyntaxKind::Type)
                            && let Some(vty) = cst_type_to_val_ty(&ty_node)
                        {
                            push_cst_binding(
                                &pname,
                                &vty,
                                &scope_span,
                                &mut self.out.local_bindings,
                                &mut self.cst_env,
                            );
                        }
                    }
                }
                for ch in node.children() {
                    if ch.kind() != SyntaxKind::ParamList {
                        self.walk_node(&ch);
                    }
                }
            }
            SyntaxKind::ChainExpr => {
                let terms = extract_chain_src_terms_full(node);
                let ops = children_of(node, SyntaxKind::ChainOp);
                let mut op_names: Vec<String> = Vec::with_capacity(ops.len());
                for op in &ops {
                    op_names.push(
                        tokens_non_trivia(op)
                            .first()
                            .map_or_else(String::new, |t| t.text().to_owned()),
                    );
                }
                for (op, name) in ops.iter().zip(&op_names) {
                    if matches!(name.as_str(), "named" | "entity") {
                        self.walk_chain_op(op, name, &terms);
                    }
                }
                for (op, name) in ops.iter().zip(&op_names) {
                    if name == "filter" {
                        self.walk_chain_op(op, name, &terms);
                    }
                }
                for (op, name) in ops.iter().zip(&op_names) {
                    if !matches!(name.as_str(), "named" | "entity" | "filter") {
                        self.walk_chain_op(op, name, &terms);
                    }
                }
            }
            SyntaxKind::LetStmt => {
                let enclosing_span = node
                    .ancestors()
                    .skip(1)
                    .find(|a| {
                        matches!(
                            a.kind(),
                            SyntaxKind::Block
                                | SyntaxKind::SysDecl
                                | SyntaxKind::ObsDecl
                                | SyntaxKind::FnDecl
                                | SyntaxKind::FsmDecl
                        )
                    })
                    .map_or_else(|| span_of(node), |a| span_of(&a));
                let stmt_span = span_of(node);
                let after_span = stmt_span.end.min(enclosing_span.end)..enclosing_span.end;
                let pat_opt = first_child(node, SyntaxKind::Pattern);
                let ident_opt = if pat_opt.is_none() {
                    tokens_non_trivia(node)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident)
                } else {
                    None
                };
                if let Some(ref pat) = pat_opt {
                    let pat_span = span_of(pat);
                    let mut pnames = Vec::new();
                    collect_pat_names(pat, &mut pnames);
                    for name in pnames {
                        let ord = self.next_ord(&name);
                        self.out.binding_scopes.push(CstBindingScope {
                            scope_span: pat_span.clone(),
                            name: name.clone(),
                            is_branch_pat: false,
                            mir_decl_ordinal: Some(ord),
                        });
                        if after_span.start < after_span.end {
                            self.out.binding_scopes.push(CstBindingScope {
                                scope_span: after_span.clone(),
                                name,
                                is_branch_pat: false,
                                mir_decl_ordinal: Some(ord),
                            });
                        }
                    }
                } else if let Some(ref tok) = ident_opt {
                    let r = tok.text_range();
                    let ident_span = usize::from(r.start())..usize::from(r.end());
                    let vname = tok.text();
                    let ord = (vname != "_").then(|| self.next_ord(vname));
                    self.out.binding_scopes.push(CstBindingScope {
                        scope_span: ident_span,
                        name: vname.to_owned(),
                        is_branch_pat: false,
                        mir_decl_ordinal: ord,
                    });
                    if after_span.start < after_span.end {
                        self.out.binding_scopes.push(CstBindingScope {
                            scope_span: after_span.clone(),
                            name: vname.to_owned(),
                            is_branch_pat: false,
                            mir_decl_ordinal: ord,
                        });
                    }
                }
                let init_node = let_init_node(node);
                let init_elem = let_init_elem(node);
                if let Some(ref init) = init_node {
                    self.walk_node(init);
                }
                let (val_ty, is_inferred_default) = if let Some(ty_node) =
                    first_child(node, SyntaxKind::Type)
                    && let Some(vty) = cst_type_to_val_ty(&ty_node)
                {
                    (Some(vty), false)
                } else if let Some(ref elem) = init_elem {
                    match infer_cst_elem_ty_flagged(
                        elem,
                        &self.cst_env,
                        self.fn_rets,
                        self.const_ints,
                        &self.out,
                    ) {
                        Some((vty, def)) => (Some(vty), def),
                        None => (None, false),
                    }
                } else {
                    (None, false)
                };
                if let Some(vty) = val_ty {
                    if let Some(ref pat) = pat_opt {
                        let pat_span = span_of(pat);
                        bind_cst_pat(
                            pat,
                            &vty,
                            &pat_span,
                            &mut self.out.local_bindings,
                            &mut self.cst_env,
                        );
                        if after_span.start < after_span.end {
                            bind_cst_pat(
                                pat,
                                &vty,
                                &after_span,
                                &mut self.out.local_bindings,
                                &mut self.cst_env,
                            );
                        }
                    } else if let Some(ref tok) = ident_opt {
                        let r = tok.text_range();
                        let ident_span = usize::from(r.start())..usize::from(r.end());
                        let vname = tok.text();
                        push_cst_binding_flagged(
                            vname,
                            &vty,
                            &ident_span,
                            is_inferred_default,
                            &mut self.out.local_bindings,
                            &mut self.cst_env,
                        );
                        if after_span.start < after_span.end {
                            push_cst_binding_flagged(
                                vname,
                                &vty,
                                &after_span,
                                is_inferred_default,
                                &mut self.out.local_bindings,
                                &mut self.cst_env,
                            );
                        }
                    }
                }
                if let Some(else_blk) = let_else_block(node) {
                    self.walk_node(&else_blk);
                }
            }
            SyntaxKind::IfExpr if has_token(node, SyntaxKind::KwLet) => {
                let scrut = node_after_eq(node);
                if let Some(ref s) = scrut {
                    self.walk_node(s);
                }
                let is_opt_col = scrut.as_ref().is_some_and(|s| {
                    is_opt_col_scrut(
                        s,
                        &self.opt_col_vars,
                        &self.out.cursor_scopes,
                        &self.out.binding_scopes,
                        &self.cst_env,
                    )
                });
                let blks = children_of(node, SyntaxKind::Block);
                if let Some(then_blk) = blks.first()
                    && let Some(pat) = first_child(node, SyntaxKind::Pattern)
                {
                    let pat_span = span_of(&pat);
                    let scope_span = span_of(then_blk);
                    let mut pnames = Vec::new();
                    collect_pat_names(&pat, &mut pnames);
                    for name in pnames {
                        let ord = (!is_opt_col).then(|| self.next_ord(&name));
                        self.out.binding_scopes.push(CstBindingScope {
                            scope_span: pat_span.clone(),
                            name: name.clone(),
                            is_branch_pat: true,
                            mir_decl_ordinal: ord,
                        });
                        self.out.binding_scopes.push(CstBindingScope {
                            scope_span: scope_span.clone(),
                            name,
                            is_branch_pat: true,
                            mir_decl_ordinal: ord,
                        });
                    }
                    if let Some(ref s) = scrut
                        && let Some(vty) = infer_cst_expr_ty(
                            s,
                            &self.cst_env,
                            self.fn_rets,
                            self.const_ints,
                            &self.out,
                        )
                    {
                        bind_cst_pat(
                            &pat,
                            &vty,
                            &pat_span,
                            &mut self.out.local_bindings,
                            &mut self.cst_env,
                        );
                        bind_cst_pat(
                            &pat,
                            &vty,
                            &scope_span,
                            &mut self.out.local_bindings,
                            &mut self.cst_env,
                        );
                    }
                }
                if let Some(then_blk) = blks.first() {
                    self.walk_node(then_blk);
                }
                if let Some(else_if) = first_child(node, SyntaxKind::IfExpr) {
                    self.walk_node(&else_if);
                } else if let Some(else_blk) = blks.get(1) {
                    self.walk_node(else_blk);
                }
            }
            SyntaxKind::IfExpr => {
                for ch in node.children() {
                    if !matches!(ch.kind(), SyntaxKind::Block | SyntaxKind::IfExpr) {
                        self.walk_node(&ch);
                    }
                }
                let blks = children_of(node, SyntaxKind::Block);
                if let Some(then_blk) = blks.first() {
                    self.walk_node(then_blk);
                }
                if let Some(else_if) = first_child(node, SyntaxKind::IfExpr) {
                    self.walk_node(&else_if);
                } else if let Some(else_blk) = blks.get(1) {
                    self.walk_node(else_blk);
                }
            }
            SyntaxKind::MatchExpr => {
                let scrut = node.children().find(|c| c.kind() != SyntaxKind::MatchArm);
                if let Some(ref s) = scrut {
                    self.walk_node(s);
                }
                let scrut_ty = scrut.as_ref().and_then(|s| {
                    infer_cst_expr_ty(s, &self.cst_env, self.fn_rets, self.const_ints, &self.out)
                });
                for arm in children_of(node, SyntaxKind::MatchArm) {
                    let arm_span = span_of(&arm);
                    if let Some(pat) = first_child(&arm, SyntaxKind::Pattern) {
                        let mut pnames = Vec::new();
                        collect_pat_names(&pat, &mut pnames);
                        for name in pnames {
                            let ord = self.next_ord(&name);
                            self.out.binding_scopes.push(CstBindingScope {
                                scope_span: arm_span.clone(),
                                name,
                                is_branch_pat: true,
                                mir_decl_ordinal: Some(ord),
                            });
                        }
                        if let Some(ref vty) = scrut_ty {
                            bind_cst_pat(
                                &pat,
                                vty,
                                &arm_span,
                                &mut self.out.local_bindings,
                                &mut self.cst_env,
                            );
                        }
                    }
                    for ch in arm.children() {
                        if ch.kind() != SyntaxKind::Pattern {
                            self.walk_node(&ch);
                        }
                    }
                }
            }
            SyntaxKind::ForStmt => {
                if let Some(blk) = first_child(node, SyntaxKind::Block)
                    && let Some(tok) = tokens_non_trivia(node)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident)
                {
                    let name = tok.text().to_owned();
                    let ord = (name != "_").then(|| self.next_ord(&name));
                    self.out.binding_scopes.push(CstBindingScope {
                        scope_span: span_of(&blk),
                        name,
                        is_branch_pat: true,
                        mir_decl_ordinal: ord,
                    });
                }
                for ch in node.children() {
                    self.walk_node(&ch);
                }
            }
            SyntaxKind::SpawnBatchStmt => {
                if let Some(sb) = first_child(node, SyntaxKind::SpawnBody)
                    && let Some(vname) = first_pipe_ident(node)
                    && vname != "_"
                {
                    let ord = self.next_ord(&vname);
                    self.out.binding_scopes.push(CstBindingScope {
                        scope_span: span_of(&sb),
                        name: vname,
                        is_branch_pat: true,
                        mir_decl_ordinal: Some(ord),
                    });
                }
                for ch in node.children() {
                    self.walk_node(&ch);
                }
            }
            SyntaxKind::StructLitExpr | SyntaxKind::CompInitEntry => {
                if let Some(p) = first_child(node, SyntaxKind::Path)
                    && let Some(fil) = first_child(node, SyntaxKind::FieldInitList)
                {
                    let owner = path_text(&p);
                    for fi in children_of(&fil, SyntaxKind::FieldInit) {
                        if has_token(&fi, SyntaxKind::Colon)
                            && let Some(ftok) = tokens_non_trivia(&fi)
                                .into_iter()
                                .find(|t| t.kind() == SyntaxKind::Ident)
                        {
                            let r = ftok.text_range();
                            self.out.field_decls.push((
                                usize::from(r.start())..usize::from(r.end()),
                                owner.clone(),
                                ftok.text().to_owned(),
                            ));
                        }
                    }
                }
                for ch in node.children() {
                    self.walk_node(&ch);
                }
            }
            _ => {
                for ch in node.children() {
                    self.walk_node(&ch);
                }
            }
        }
    }
}

fn let_init_node(node: &SyntaxNode) -> Option<SyntaxNode> {
    let mut seen_eq = false;
    for elem in node.children_with_tokens() {
        match elem {
            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::Eq => seen_eq = true,
            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::KwElse => break,
            rowan::NodeOrToken::Node(n) if seen_eq && n.kind() != SyntaxKind::Type => {
                return Some(n);
            }
            _ => {}
        }
    }
    None
}

fn let_init_elem(node: &SyntaxNode) -> Option<rowan::NodeOrToken<SyntaxNode, SyntaxToken>> {
    let mut seen_eq = false;
    for elem in node.children_with_tokens() {
        match elem {
            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::Eq => seen_eq = true,
            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::KwElse => break,
            rowan::NodeOrToken::Token(t)
                if seen_eq && !t.kind().is_trivia() && t.kind() != SyntaxKind::Semi =>
            {
                return Some(rowan::NodeOrToken::Token(t));
            }
            rowan::NodeOrToken::Node(n) if seen_eq && n.kind() != SyntaxKind::Type => {
                return Some(rowan::NodeOrToken::Node(n));
            }
            _ => {}
        }
    }
    None
}

fn let_else_block(node: &SyntaxNode) -> Option<SyntaxNode> {
    if !has_token(node, SyntaxKind::KwElse) {
        return None;
    }
    node.children_with_tokens()
        .skip_while(|el| el.kind() != SyntaxKind::KwElse)
        .find_map(|el| el.into_node().filter(|n| n.kind() == SyntaxKind::Block))
}

fn is_opt_col_scrut(
    scrut: &SyntaxNode,
    opt_col_vars: &[(core::ops::Range<usize>, String)],
    cursor_scopes: &[CstCursorScope],
    binding_scopes: &[CstBindingScope],
    cst_env: &[(core::ops::Range<usize>, String, CstValTy)],
) -> bool {
    let byte = span_of(scrut).start;
    let is_shadowed = |name: &str, outer_len: usize| {
        binding_scopes.iter().any(|b| {
            b.scope_span.start <= byte
                && byte <= b.scope_span.end
                && b.name == name
                && b.scope_span.len() < outer_len
        }) || cst_env.iter().any(|(sp, n, _)| {
            sp.start <= byte && byte <= sp.end && n == name && sp.len() < outer_len
        })
    };
    match scrut.kind() {
        SyntaxKind::Path => {
            let name = path_text(scrut);
            let Some((sp, _)) = opt_col_vars
                .iter()
                .filter(|(sp, n)| sp.start <= byte && byte <= sp.end && n == &name)
                .min_by_key(|(sp, _)| sp.len())
            else {
                return false;
            };
            !is_shadowed(&name, sp.len())
        }
        SyntaxKind::FieldExpr if !has_token(scrut, SyntaxKind::LParen) => {
            let Some(base) = scrut.children().next() else {
                return false;
            };
            if base.kind() != SyntaxKind::Path {
                return false;
            }
            let bname = path_text(&base);
            let Some(fname) = tokens_non_trivia(scrut)
                .into_iter()
                .rfind(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned())
            else {
                return false;
            };
            let Some(cs) = cursor_scopes
                .iter()
                .filter(|s| s.span.start <= byte && byte <= s.span.end && s.cursor_name == bname)
                .min_by_key(|s| s.span.len())
            else {
                return false;
            };
            if is_shadowed(&bname, cs.span.len()) {
                return false;
            }
            cs.terms
                .iter()
                .find(|(b, _, _)| b == &fname)
                .is_some_and(|(_, _, acc)| matches!(*acc, "OptRead" | "OptWrite"))
        }
        _ => false,
    }
}

fn extract_cst_closure_params(node: &SyntaxNode) -> Vec<CstClosureParam> {
    let mut in_pipes = false;
    let mut out = Vec::new();
    for el in node.children_with_tokens() {
        match el {
            rowan::NodeOrToken::Token(t) => {
                if !in_pipes && t.kind() == SyntaxKind::OrOr {
                    return Vec::new();
                }
                if t.kind() == SyntaxKind::Pipe {
                    if in_pipes {
                        break;
                    }
                    in_pipes = true;
                } else if in_pipes && t.kind() == SyntaxKind::Ident {
                    out.push(CstClosureParam::Single(t.text().to_owned()));
                }
            }
            rowan::NodeOrToken::Node(n)
                if in_pipes && n.kind() == SyntaxKind::ClosureTupleParam =>
            {
                out.push(CstClosureParam::Tuple(n));
            }
            rowan::NodeOrToken::Node(_) => {}
        }
    }
    out
}

fn first_pipe_ident(node: &SyntaxNode) -> Option<String> {
    let toks = tokens_non_trivia(node);
    let pipe_idx = toks.iter().position(|t| t.kind() == SyntaxKind::Pipe)?;
    toks.get(pipe_idx + 1)
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .map(|t| t.text().to_owned())
}

fn extract_chain_src_terms_full(chain: &SyntaxNode) -> Vec<(String, String, &'static str)> {
    if let Some(qs) = first_child(chain, SyntaxKind::QuerySrc)
        .or_else(|| first_child(chain, SyntaxKind::SingleSrc))
    {
        return extract_query_src_terms_full(&qs);
    }
    if let Some(ms) = first_child(chain, SyntaxKind::MsgSrc)
        && let Some(p) = first_child(&ms, SyntaxKind::Path)
    {
        return vec![("_msg".to_owned(), path_text(&p), "Read")];
    }
    Vec::new()
}

fn node_after_eq(node: &SyntaxNode) -> Option<SyntaxNode> {
    let mut seen_eq = false;
    for elem in node.children_with_tokens() {
        match elem {
            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::Eq => seen_eq = true,
            rowan::NodeOrToken::Node(n)
                if seen_eq && !matches!(n.kind(), SyntaxKind::Block | SyntaxKind::Type) =>
            {
                return Some(n);
            }
            _ => {}
        }
    }
    None
}

fn cst_type_to_val_ty(ty_node: &SyntaxNode) -> Option<CstValTy> {
    if let Some(opt) = first_child(ty_node, SyntaxKind::OptionType) {
        let inner = first_child(&opt, SyntaxKind::Type).and_then(|t| cst_type_to_val_ty(&t))?;
        return Some(CstValTy::Option(Box::new(inner)));
    }
    if let Some(at) = first_child(ty_node, SyntaxKind::ArrayType) {
        let norm = at
            .text()
            .to_string()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        return Some(CstValTy::Named(norm));
    }
    if let Some(tt) = first_child(ty_node, SyntaxKind::TupleType) {
        let sub_tys = children_of(&tt, SyntaxKind::Type);
        if sub_tys.len() == 1 && !has_token(&tt, SyntaxKind::Comma) {
            return cst_type_to_val_ty(&sub_tys[0]);
        }
        let elems: Option<Vec<CstValTy>> = sub_tys.iter().map(cst_type_to_val_ty).collect();
        return elems.map(CstValTy::Tuple);
    }
    first_child(ty_node, SyntaxKind::Path).map(|p| CstValTy::Named(path_text(&p)))
}

fn term_to_cst_val_ty(ty: String, acc: &str) -> CstValTy {
    if acc == "OptRead" || acc == "OptWrite" {
        CstValTy::Option(Box::new(CstValTy::Named(ty)))
    } else {
        CstValTy::Named(ty)
    }
}

fn collect_pat_names(pat: &SyntaxNode, out: &mut Vec<String>) {
    if let Some(tp) = first_child(pat, SyntaxKind::TuplePat) {
        for sp in children_of(&tp, SyntaxKind::Pattern) {
            collect_pat_names(&sp, out);
        }
        return;
    }
    let toks = tokens_non_trivia(pat);
    if toks.first().is_some_and(|t| t.text() == "Some")
        && let Some(inner_p) = first_child(pat, SyntaxKind::Pattern)
    {
        collect_pat_names(&inner_p, out);
        return;
    }
    let txt = first_child(pat, SyntaxKind::Path).map_or_else(|| path_text(pat), |p| path_text(&p));
    if !matches!(txt.as_str(), "" | "_" | "None" | "Some" | "true" | "false") && !txt.contains("::")
    {
        out.push(txt);
    }
}

fn push_ctp_env(
    ctp: &SyntaxNode,
    span: &core::ops::Range<usize>,
    terms: &[(String, String, &'static str)],
    cst_env: &mut Vec<(core::ops::Range<usize>, String, CstValTy)>,
) {
    for (i, tok) in tokens_non_trivia(ctp)
        .into_iter()
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .enumerate()
    {
        if tok.text() == "_" {
            continue;
        }
        if let Some((_, ty, acc)) = terms.get(i) {
            cst_env.push((
                span.clone(),
                tok.text().to_owned(),
                term_to_cst_val_ty(ty.clone(), acc),
            ));
        }
    }
}

fn parse_cst_type_str(s: &str) -> CstValTy {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix("Option<").and_then(|r| r.strip_suffix('>')) {
        return CstValTy::Option(Box::new(parse_cst_type_str(inner)));
    }
    if let Some(inner) = t.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let mut parts = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (i, b) in inner.bytes().enumerate() {
            match b {
                b'(' | b'<' | b'[' => depth += 1,
                b')' | b'>' | b']' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    parts.push(parse_cst_type_str(&inner[start..i]));
                    start = i + 1;
                }
                _ => {}
            }
        }
        let tail = inner[start..].trim();
        if !tail.is_empty() {
            parts.push(parse_cst_type_str(tail));
        }
        if !parts.is_empty() {
            return CstValTy::Tuple(parts);
        }
    }
    CstValTy::Named(t.to_owned())
}

fn format_cst_val_ty(vty: &CstValTy) -> Option<String> {
    match vty {
        CstValTy::Named(t) => Some(t.clone()),
        CstValTy::Option(inner) => format_cst_val_ty(inner).map(|s| format!("Option<{s}>")),
        CstValTy::Tuple(elems) => {
            let parts: Option<Vec<String>> = elems.iter().map(format_cst_val_ty).collect();
            parts.map(|ps| format!("({})", ps.join(", ")))
        }
        CstValTy::Unknown => None,
    }
}

fn parse_cst_usize(raw: &str) -> Option<usize> {
    const UNDERSCORE_SUFFIXES: &[&str] = &[
        "_u8", "_u16", "_u32", "_u64", "_usize", "_i8", "_i16", "_i32", "_i64", "_isize",
    ];
    let mut body = raw;
    for suf in UNDERSCORE_SUFFIXES {
        if let Some(stripped) = raw.strip_suffix(suf) {
            body = stripped;
            break;
        }
    }
    if body == raw {
        for suf in [
            "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
        ] {
            if let Some(stripped) = raw.strip_suffix(suf) {
                body = stripped;
                break;
            }
        }
    }
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    let val = if let Some(h) = clean.strip_prefix("0x") {
        u64::from_str_radix(h, 16).ok()?
    } else if let Some(b) = clean.strip_prefix("0b") {
        u64::from_str_radix(b, 2).ok()?
    } else if let Some(o) = clean.strip_prefix("0o") {
        u64::from_str_radix(o, 8).ok()?
    } else {
        clean.parse::<u64>().ok()?
    };
    usize::try_from(val).ok()
}

fn cst_unescaped_str_len(raw: &str) -> usize {
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut len = 0usize;
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n' | 'r' | 't' | '0' | '\\' | '"' | '\'') => len += 1,
                Some(o) => len += o.len_utf8(),
                None => break,
            }
        } else {
            len += c.len_utf8();
        }
    }
    len
}

fn infer_cst_token_ty(tok: &SyntaxToken) -> Option<(CstValTy, bool)> {
    match tok.kind() {
        SyntaxKind::KwTrue | SyntaxKind::KwFalse => {
            Some((CstValTy::Named("bool".to_owned()), false))
        }
        SyntaxKind::StringLit => {
            let len = cst_unescaped_str_len(tok.text());
            let cap = (len.max(4) + 3) & !3;
            Some((CstValTy::Named(format!("InlineStr<{cap}>")), false))
        }
        SyntaxKind::IntLit => {
            let raw = tok.text();
            if let Some((_, suf)) = raw.rsplit_once('_')
                && matches!(
                    suf,
                    "u8" | "u16"
                        | "u32"
                        | "u64"
                        | "usize"
                        | "i8"
                        | "i16"
                        | "i32"
                        | "i64"
                        | "isize"
                        | "f32"
                        | "f64"
                )
            {
                return Some((CstValTy::Named(suf.to_owned()), false));
            }
            let bare_suffixes: &[&str] = if raw.starts_with("0x") {
                &[
                    "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
                ]
            } else {
                &[
                    "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
                    "f32", "f64",
                ]
            };
            for suf in bare_suffixes {
                if raw.ends_with(suf) {
                    return Some((CstValTy::Named((*suf).to_owned()), false));
                }
            }
            Some((CstValTy::Named("i32".to_owned()), true))
        }
        SyntaxKind::FloatLit => {
            let raw = tok.text();
            if raw.ends_with("_f64") || raw.ends_with("f64") {
                Some((CstValTy::Named("f64".to_owned()), false))
            } else if raw.ends_with("_f32") || raw.ends_with("f32") {
                Some((CstValTy::Named("f32".to_owned()), false))
            } else {
                Some((CstValTy::Named("f32".to_owned()), true))
            }
        }
        _ => None,
    }
}

fn infer_cst_elem_ty_flagged(
    elem: &rowan::NodeOrToken<SyntaxNode, SyntaxToken>,
    cst_env: &[(core::ops::Range<usize>, String, CstValTy)],
    fn_rets: &[(String, CstValTy)],
    const_ints: &[(String, usize)],
    out: &CstLspFallback,
) -> Option<(CstValTy, bool)> {
    match elem {
        rowan::NodeOrToken::Node(n) => {
            infer_cst_expr_ty_flagged(n, cst_env, fn_rets, const_ints, out)
        }
        rowan::NodeOrToken::Token(t) => infer_cst_token_ty(t),
    }
}

fn infer_cst_elem_ty(
    elem: &rowan::NodeOrToken<SyntaxNode, SyntaxToken>,
    cst_env: &[(core::ops::Range<usize>, String, CstValTy)],
    fn_rets: &[(String, CstValTy)],
    const_ints: &[(String, usize)],
    out: &CstLspFallback,
) -> Option<CstValTy> {
    infer_cst_elem_ty_flagged(elem, cst_env, fn_rets, const_ints, out).map(|(t, _)| t)
}

fn infer_cst_expr_ty(
    node: &SyntaxNode,
    cst_env: &[(core::ops::Range<usize>, String, CstValTy)],
    fn_rets: &[(String, CstValTy)],
    const_ints: &[(String, usize)],
    out: &CstLspFallback,
) -> Option<CstValTy> {
    infer_cst_expr_ty_flagged(node, cst_env, fn_rets, const_ints, out).map(|(t, _)| t)
}

fn infer_cst_expr_ty_flagged(
    node: &SyntaxNode,
    cst_env: &[(core::ops::Range<usize>, String, CstValTy)],
    fn_rets: &[(String, CstValTy)],
    const_ints: &[(String, usize)],
    out: &CstLspFallback,
) -> Option<(CstValTy, bool)> {
    let ty = match node.kind() {
        SyntaxKind::Path => {
            let name = path_text(node);
            let byte = span_of(node).start;
            let (sp, _, vty) = cst_env
                .iter()
                .rev()
                .filter(|(sp, n, _)| sp.start <= byte && byte <= sp.end && n == &name)
                .min_by_key(|(sp, _, _)| sp.len())?;
            if out.binding_scopes.iter().any(|b| {
                b.scope_span.start <= byte
                    && byte <= b.scope_span.end
                    && b.name == name
                    && b.scope_span.len() < sp.len()
            }) {
                return None;
            }
            Some(vty.clone())
        }
        SyntaxKind::CallExpr => {
            let callee = first_child(node, SyntaxKind::Path)?;
            let cname = path_text(&callee);
            fn_rets
                .iter()
                .find(|(n, _)| n == &cname)
                .map(|(_, ty)| ty.clone())
        }
        SyntaxKind::FieldExpr if !has_token(node, SyntaxKind::LParen) => {
            let base = node.children().next()?;
            let field_tok = tokens_non_trivia(node)
                .into_iter()
                .rfind(|t| t.kind() == SyntaxKind::Ident)?;
            let fname = field_tok.text();
            if base.kind() == SyntaxKind::Path {
                let bname = path_text(&base);
                let byte = span_of(node).start;
                if let Some(cs) = out
                    .cursor_scopes
                    .iter()
                    .filter(|s| {
                        s.span.start <= byte && byte <= s.span.end && s.cursor_name == bname
                    })
                    .min_by_key(|s| s.span.len())
                    && !out.binding_scopes.iter().any(|b| {
                        b.scope_span.start <= byte
                            && byte <= b.scope_span.end
                            && b.name == bname
                            && b.scope_span.len() < cs.span.len()
                    })
                    && !cst_env.iter().any(|(sp, n, _)| {
                        sp.start <= byte
                            && byte <= sp.end
                            && n == &bname
                            && sp.len() < cs.span.len()
                    })
                    && let Some((_, ty, acc)) = cs.terms.iter().find(|(b, _, _)| b == fname)
                {
                    return Some((term_to_cst_val_ty(ty.clone(), acc), false));
                }
            }
            let base_ty = infer_cst_expr_ty(&base, cst_env, fn_rets, const_ints, out)?;
            let owner = match base_ty {
                CstValTy::Named(n) => n,
                CstValTy::Option(inner) => match *inner {
                    CstValTy::Named(n) => n,
                    _ => return None,
                },
                _ => return None,
            };
            out.type_fields
                .iter()
                .find(|(tn, _)| tn == &owner)
                .and_then(|(_, fs)| fs.iter().find(|(f, _)| f == fname))
                .map(|(_, fty)| parse_cst_type_str(fty))
        }
        SyntaxKind::ChainExpr => {
            if let Some(reduce_op) = children_of(node, SyntaxKind::ChainOp)
                .into_iter()
                .find(|op| {
                    tokens_non_trivia(op)
                        .first()
                        .is_some_and(|t| t.text() == "reduce")
                })
                && let Some(init_node) = reduce_op
                    .children()
                    .find(|c| !matches!(c.kind(), SyntaxKind::Closure | SyntaxKind::Error))
            {
                return infer_cst_expr_ty_flagged(&init_node, cst_env, fn_rets, const_ints, out);
            }
            let ss = first_child(node, SyntaxKind::SingleSrc)?;
            let terms = extract_query_src_terms_full(&ss);
            if terms.is_empty() {
                return None;
            }
            let inner = if terms.len() == 1 {
                let (_, ty, acc) = terms[0].clone();
                term_to_cst_val_ty(ty, acc)
            } else {
                CstValTy::Tuple(
                    terms
                        .into_iter()
                        .map(|(_, ty, acc)| term_to_cst_val_ty(ty, acc))
                        .collect(),
                )
            };
            Some(CstValTy::Option(Box::new(inner)))
        }
        SyntaxKind::StructLitExpr => {
            first_child(node, SyntaxKind::Path).map(|p| CstValTy::Named(path_text(&p)))
        }
        SyntaxKind::ArrayExpr => {
            if has_token(node, SyntaxKind::Semi) {
                let first = node
                    .children_with_tokens()
                    .take_while(|e| e.kind() != SyntaxKind::Semi)
                    .find(|e| match e {
                        rowan::NodeOrToken::Token(t) => {
                            !t.kind().is_trivia() && t.kind() != SyntaxKind::LBracket
                        }
                        rowan::NodeOrToken::Node(_) => true,
                    })?;
                let elem_ty = infer_cst_elem_ty(&first, cst_env, fn_rets, const_ints, out)?;
                let elem_name = format_cst_val_ty(&elem_ty)?;
                let mut after_semi = node
                    .children_with_tokens()
                    .skip_while(|e| e.kind() != SyntaxKind::Semi)
                    .skip(1)
                    .filter(|e| match e {
                        rowan::NodeOrToken::Token(t) => {
                            !t.kind().is_trivia() && t.kind() != SyntaxKind::RBracket
                        }
                        rowan::NodeOrToken::Node(_) => true,
                    });
                let count_elem = after_semi.next()?;
                if after_semi.next().is_some() {
                    return None;
                }
                let count = match count_elem {
                    rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::IntLit => {
                        parse_cst_usize(t.text())?
                    }
                    rowan::NodeOrToken::Node(p) if p.kind() == SyntaxKind::Path => {
                        let pname = path_text(&p);
                        const_ints
                            .iter()
                            .find(|(n, _)| n == &pname)
                            .map(|(_, v)| *v)?
                    }
                    _ => return None,
                };
                return Some((CstValTy::Named(format!("[{elem_name}; {count}]")), false));
            }
            let mut elem_count = 0usize;
            let mut first_elem = None;
            let mut cur_has_elem = false;
            for elem in node.children_with_tokens() {
                match elem {
                    rowan::NodeOrToken::Token(t) => match t.kind() {
                        SyntaxKind::LBracket => {}
                        SyntaxKind::Comma => {
                            if cur_has_elem {
                                elem_count += 1;
                                cur_has_elem = false;
                            }
                        }
                        SyntaxKind::RBracket => {
                            if cur_has_elem {
                                elem_count += 1;
                            }
                            break;
                        }
                        k if !k.is_trivia() => {
                            if first_elem.is_none() {
                                first_elem = Some(rowan::NodeOrToken::Token(t));
                            }
                            cur_has_elem = true;
                        }
                        _ => {}
                    },
                    rowan::NodeOrToken::Node(n) => {
                        if first_elem.is_none() {
                            first_elem = Some(rowan::NodeOrToken::Node(n));
                        }
                        cur_has_elem = true;
                    }
                }
            }
            if let Some(first) = first_elem
                && elem_count > 0
                && let Some(elem_ty) = infer_cst_elem_ty(&first, cst_env, fn_rets, const_ints, out)
                && let Some(elem_name) = format_cst_val_ty(&elem_ty)
            {
                return Some((
                    CstValTy::Named(format!("[{elem_name}; {elem_count}]")),
                    false,
                ));
            }
            None
        }
        SyntaxKind::IndexExpr => {
            let base = node.children().next()?;
            let CstValTy::Named(arr_ty) =
                infer_cst_expr_ty(&base, cst_env, fn_rets, const_ints, out)?
            else {
                return None;
            };
            let inner = arr_ty.trim().strip_prefix('[')?.strip_suffix(']')?;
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
            Some(parse_cst_type_str(&inner[..idx]))
        }
        SyntaxKind::SomeExpr => node
            .children_with_tokens()
            .skip_while(|e| e.kind() != SyntaxKind::LParen)
            .skip(1)
            .filter(|e| match e {
                rowan::NodeOrToken::Token(t) => {
                    !t.kind().is_trivia() && t.kind() != SyntaxKind::RParen
                }
                rowan::NodeOrToken::Node(_) => true,
            })
            .find_map(|e| infer_cst_elem_ty(&e, cst_env, fn_rets, const_ints, out))
            .map(|inner| CstValTy::Option(Box::new(inner))),
        SyntaxKind::ParenExpr => {
            return node
                .children_with_tokens()
                .skip_while(|e| e.kind() != SyntaxKind::LParen)
                .skip(1)
                .filter(|e| match e {
                    rowan::NodeOrToken::Token(t) => {
                        !t.kind().is_trivia() && t.kind() != SyntaxKind::RParen
                    }
                    rowan::NodeOrToken::Node(_) => true,
                })
                .find_map(|e| infer_cst_elem_ty_flagged(&e, cst_env, fn_rets, const_ints, out));
        }
        SyntaxKind::UnaryExpr => {
            if has_token(node, SyntaxKind::Bang) {
                return Some((CstValTy::Named("bool".to_owned()), false));
            }
            return node
                .children_with_tokens()
                .filter(|e| match e {
                    rowan::NodeOrToken::Token(t) => {
                        !t.kind().is_trivia()
                            && !matches!(t.kind(), SyntaxKind::Minus | SyntaxKind::Tilde)
                    }
                    rowan::NodeOrToken::Node(_) => true,
                })
                .find_map(|e| infer_cst_elem_ty_flagged(&e, cst_env, fn_rets, const_ints, out));
        }
        SyntaxKind::CastExpr => {
            first_child(node, SyntaxKind::Type).and_then(|t| cst_type_to_val_ty(&t))
        }
        SyntaxKind::Block => {
            let last_node = node
                .children_with_tokens()
                .filter(|e| match e {
                    rowan::NodeOrToken::Token(t) => {
                        !t.kind().is_trivia() && t.kind() != SyntaxKind::RBrace
                    }
                    rowan::NodeOrToken::Node(_) => true,
                })
                .last();
            match last_node {
                Some(rowan::NodeOrToken::Node(tail))
                    if !matches!(
                        tail.kind(),
                        SyntaxKind::LetStmt
                            | SyntaxKind::AssignOrExprStmt
                            | SyntaxKind::IfStmt
                            | SyntaxKind::MatchStmt
                            | SyntaxKind::ForStmt
                            | SyntaxKind::ReturnStmt
                            | SyntaxKind::BreakStmt
                            | SyntaxKind::ContinueStmt
                            | SyntaxKind::SpawnStmt
                            | SyntaxKind::SpawnBatchStmt
                            | SyntaxKind::InsertStmt
                            | SyntaxKind::RemoveStmt
                            | SyntaxKind::DespawnStmt
                            | SyntaxKind::SetStateStmt
                            | SyntaxKind::RelStmt
                            | SyntaxKind::TriggerStmt
                            | SyntaxKind::SendStmt
                            | SyntaxKind::LogStmt
                            | SyntaxKind::AssertStmt
                            | SyntaxKind::Error
                    ) =>
                {
                    return infer_cst_expr_ty_flagged(&tail, cst_env, fn_rets, const_ints, out);
                }
                Some(rowan::NodeOrToken::Token(tok)) => {
                    return infer_cst_token_ty(&tok);
                }
                _ => None,
            }
        }
        SyntaxKind::IfExpr => {
            let then_blk = first_child(node, SyntaxKind::Block);
            let mut seen_else = false;
            let mut else_branch = None;
            for elem in node.children_with_tokens() {
                match elem {
                    rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::KwElse => {
                        seen_else = true;
                    }
                    rowan::NodeOrToken::Node(n)
                        if seen_else
                            && matches!(n.kind(), SyntaxKind::Block | SyntaxKind::IfExpr) =>
                    {
                        else_branch = Some(n);
                        break;
                    }
                    _ => {}
                }
            }
            return then_blk
                .and_then(|b| infer_cst_expr_ty_flagged(&b, cst_env, fn_rets, const_ints, out))
                .or_else(|| {
                    else_branch.and_then(|e| {
                        infer_cst_expr_ty_flagged(&e, cst_env, fn_rets, const_ints, out)
                    })
                });
        }
        SyntaxKind::MatchExpr => {
            return children_of(node, SyntaxKind::MatchArm)
                .into_iter()
                .find_map(|arm| {
                    let mut seen_arrow = false;
                    let body = arm.children_with_tokens().find_map(|elem| match elem {
                        rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::FatArrow => {
                            seen_arrow = true;
                            None
                        }
                        rowan::NodeOrToken::Token(t)
                            if seen_arrow
                                && !t.kind().is_trivia()
                                && !matches!(t.kind(), SyntaxKind::Comma | SyntaxKind::RBrace) =>
                        {
                            Some(rowan::NodeOrToken::Token(t))
                        }
                        rowan::NodeOrToken::Node(n) if seen_arrow => {
                            Some(rowan::NodeOrToken::Node(n))
                        }
                        _ => None,
                    })?;
                    infer_cst_elem_ty_flagged(&body, cst_env, fn_rets, const_ints, out)
                });
        }
        SyntaxKind::TupleExpr => {
            let mut elems = Vec::new();
            let mut cur = CstValTy::Unknown;
            let mut saw_elem = false;
            for elem in node.children_with_tokens() {
                match elem {
                    rowan::NodeOrToken::Token(t) => match t.kind() {
                        SyntaxKind::LParen => {}
                        SyntaxKind::Comma => {
                            elems.push(cur);
                            cur = CstValTy::Unknown;
                            saw_elem = false;
                        }
                        SyntaxKind::RParen => {
                            if saw_elem {
                                elems.push(cur);
                            }
                            break;
                        }
                        k if !k.is_trivia() => {
                            saw_elem = true;
                            if matches!(cur, CstValTy::Unknown)
                                && let Some((tty, _)) = infer_cst_token_ty(&t)
                            {
                                cur = tty;
                            }
                        }
                        _ => {}
                    },
                    rowan::NodeOrToken::Node(n) => {
                        saw_elem = true;
                        cur = infer_cst_expr_ty(&n, cst_env, fn_rets, const_ints, out)
                            .unwrap_or(CstValTy::Unknown);
                    }
                }
            }
            if elems.is_empty() {
                None
            } else {
                Some(CstValTy::Tuple(elems))
            }
        }
        _ => None,
    };
    ty.map(|t| (t, false))
}

fn push_cst_binding(
    name: &str,
    vty: &CstValTy,
    scope_span: &core::ops::Range<usize>,
    out: &mut Vec<CstLocalBinding>,
    cst_env: &mut Vec<(core::ops::Range<usize>, String, CstValTy)>,
) {
    push_cst_binding_flagged(name, vty, scope_span, false, out, cst_env);
}

fn push_cst_binding_flagged(
    name: &str,
    vty: &CstValTy,
    scope_span: &core::ops::Range<usize>,
    is_inferred_default: bool,
    out: &mut Vec<CstLocalBinding>,
    cst_env: &mut Vec<(core::ops::Range<usize>, String, CstValTy)>,
) {
    if !matches!(vty, CstValTy::Unknown) {
        cst_env.push((scope_span.clone(), name.to_owned(), vty.clone()));
    }
    match vty {
        CstValTy::Named(tname) => {
            out.push(CstLocalBinding {
                scope_span: scope_span.clone(),
                name: name.to_owned(),
                ty_name: tname.clone(),
                is_opt: false,
                is_res_param: false,
                is_mut: false,
                is_inferred_default,
            });
        }
        CstValTy::Option(inner) => {
            if let Some(tname) = format_cst_val_ty(inner) {
                out.push(CstLocalBinding {
                    scope_span: scope_span.clone(),
                    name: name.to_owned(),
                    ty_name: tname,
                    is_opt: true,
                    is_res_param: false,
                    is_mut: false,
                    is_inferred_default,
                });
            }
        }
        CstValTy::Tuple(_) => {
            if let Some(tname) = format_cst_val_ty(vty) {
                out.push(CstLocalBinding {
                    scope_span: scope_span.clone(),
                    name: name.to_owned(),
                    ty_name: tname,
                    is_opt: false,
                    is_res_param: false,
                    is_mut: false,
                    is_inferred_default,
                });
            }
        }
        CstValTy::Unknown => {}
    }
}

fn bind_cst_pat(
    pat: &SyntaxNode,
    vty: &CstValTy,
    scope_span: &core::ops::Range<usize>,
    out: &mut Vec<CstLocalBinding>,
    cst_env: &mut Vec<(core::ops::Range<usize>, String, CstValTy)>,
) {
    if let Some(tp) = first_child(pat, SyntaxKind::TuplePat) {
        let sub_pats = children_of(&tp, SyntaxKind::Pattern);
        if sub_pats.len() == 1 && !has_token(&tp, SyntaxKind::Comma) {
            bind_cst_pat(&sub_pats[0], vty, scope_span, out, cst_env);
            return;
        }
        if let CstValTy::Tuple(elems) = vty {
            for (sp, ety) in sub_pats.iter().zip(elems) {
                bind_cst_pat(sp, ety, scope_span, out, cst_env);
            }
        }
        return;
    }
    let toks = tokens_non_trivia(pat);
    if toks.first().is_some_and(|t| t.text() == "Some")
        && let Some(inner_p) = first_child(pat, SyntaxKind::Pattern)
        && let CstValTy::Option(inner_ty) = vty
    {
        bind_cst_pat(&inner_p, inner_ty, scope_span, out, cst_env);
        return;
    }
    let txt = first_child(pat, SyntaxKind::Path).map_or_else(|| path_text(pat), |p| path_text(&p));
    if !matches!(txt.as_str(), "" | "_" | "None" | "Some" | "true" | "false") && !txt.contains("::")
    {
        push_cst_binding(&txt, vty, scope_span, out, cst_env);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_cst_roundtrips_comments_meta_and_recovery_errors() {
        let src = r#"
/* outer /* nested */ comment */
@meta(x: 12.5, tags: ["a", "b"])
module demo::syntax;

// Line comment preserved verbatim
sys check() {
    let hex = 0xdead_beef_u32;
    for i in 0..16 {
        let a = -v.x;
        let b = -x as f32;
    }
    while true { break; }
}
"#;
        let out = parse(src);
        let root = out.root().expect("parser must always yield a root node");
        assert_eq!(root.text().to_string(), src);
        // Exactly one E0205 diagnostic for the forbidden `while` loop.
        assert_eq!(out.diagnostics.len(), 1);
        assert_eq!(out.diagnostics[0].code, "E0205");
    }

    #[test]
    fn lexer_distinguishes_ranges_bare_dots_and_radix_suffixes() {
        let (toks, diags) = lexer::tokenize(
            "0..16 0xdead_beef 0x10_u32 16u32 0.5f32 0xffu32 0xff_u8 0x10f32",
        );
        assert!(diags.is_empty(), "{diags:?}");
        let kinds: Vec<SyntaxKind> = toks
            .into_iter()
            .filter(|t| !t.kind.is_trivia())
            .map(|t| t.kind)
            .collect();
        assert_eq!(
            kinds,
            vec![
                SyntaxKind::IntLit,
                SyntaxKind::DotDot,
                SyntaxKind::IntLit,
                SyntaxKind::IntLit,
                SyntaxKind::IntLit,
                SyntaxKind::IntLit,
                SyntaxKind::FloatLit,
                SyntaxKind::IntLit,
                SyntaxKind::IntLit,
                SyntaxKind::IntLit,
            ]
        );

        let (_, bad_dot) = lexer::tokenize("1.");
        assert_eq!(bad_dot.len(), 1);
        assert_eq!(bad_dot[0].code, "E0001");

        let (_, bad_radix_float) = lexer::tokenize("0x10_f32");
        assert_eq!(bad_radix_float.len(), 1);
        assert_eq!(bad_radix_float[0].code, "E0001");

        let (_, bad_u128) = lexer::tokenize("16u128");
        assert_eq!(bad_u128.len(), 1);
        assert_eq!(bad_u128[0].code, "E0001");

        let (_, bad_float_int_suf) = lexer::tokenize("1.0u32");
        assert_eq!(bad_float_int_suf.len(), 1);
        assert_eq!(bad_float_int_suf[0].code, "E0001");
    }

    #[test]
    fn pratt_precedence_binds_postfix_tighter_than_prefix_tighter_than_cast() {
        let out = parse("module p; fn f() { let a = -v.x; let b = -x as f32; }");
        assert!(out.diagnostics.is_empty());
        let root = out.root().unwrap();
        let lets: Vec<SyntaxNode> = root
            .descendants()
            .filter(|n| n.kind() == SyntaxKind::LetStmt)
            .collect();
        assert_eq!(lets.len(), 2);
        // `-v.x` parses as UnaryExpr(FieldExpr(v, x))
        let unary = first_child(&lets[0], SyntaxKind::UnaryExpr).unwrap();
        assert!(first_child(&unary, SyntaxKind::FieldExpr).is_some());
        // `-x as f32` parses as CastExpr(UnaryExpr(x), Type(f32))
        let cast = first_child(&lets[1], SyntaxKind::CastExpr).unwrap();
        assert!(first_child(&cast, SyntaxKind::UnaryExpr).is_some());
    }

    #[test]
    fn parses_empty_closure_nested_option_unit_type_and_hard_kw_member() {
        let src = "module s;\nfn unit_fn() -> () {}\nsys s() { let _x: Option<Option<u32>> = None; let _n = query(e: Entity).filter(|| true).count(); let _f = c.state; }\n";
        let out = parse(src);
        assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
        assert_eq!(out.root().unwrap().text().to_string(), src);

        let empty_q = parse("module q;\nsys s { let _n = query().count(); }\n");
        assert!(empty_q.diagnostics.iter().any(|d| d.code == "E0002"));
    }

    #[test]
    fn parses_opaque_resource_tagged_variants_fuel_traversal_and_ref_args() {
        let src = r#"
module p2::syntax;
extern opaque resource SpatialWorld, PhysicsCache;
extern fn avian::raycast(w: &SpatialWorld, orig: vec3) -> bool;
extern fn physics::step_mut(w: &mut SpatialWorld, dt: f32);

enum Packet {
    Empty,
    Hit { dist: f32, tag_id: u32 },
}

@fuel(128000)
fsm AiState for entity {
    @default
    Idle,
    Attack { remaining: f32, target: Entity } {
        tick |c| {
            let opaque = 16u32 + 0xffu32;
            let f = 0.5f32;
        }
    }
    transition Idle -> Attack when || false;
}

@fuel(1024)
sys sweep(w: &mut SpatialWorld, root: &PhysicsCache) {
    let _hit = avian::raycast(&w, vec3(0.0, 1.0, 0.0));
    physics::step_mut(&mut w, 0.016f32);
    let _c = query(e: Entity).children_of(e).count();
    let _r = query(e: Entity).related_from<TargetOf>(e).count();
    let _m = match Packet::Empty {
        Packet::Empty => 0,
        Packet::Hit { dist, tag_id: id, .. } => id,
    };
}
"#;
        let out = parse(src);
        assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
        assert_eq!(out.root().unwrap().text().to_string(), src);
    }
}
