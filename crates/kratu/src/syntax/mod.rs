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
    ParamList,
    Param,
    Block,
    LetStmt,
    SpawnStmt,
    SpawnBody,
    CompInitEntry,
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
    QueryTerm,
    MsgSrc,
    ChainOp,
    Closure,
    ParenExpr,
    ArrayExpr,
    UnaryExpr,
    BinaryExpr,
    CastExpr,
    CallExpr,
    FieldExpr,
    IndexExpr,
    StructLitExpr,
    InStateExpr,
    SomeExpr,
    IfExpr,
    MatchExpr,
    MatchArm,
    Pattern,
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
        let (toks, diags) = lexer::tokenize("0..16 0xdead_beef 0x10_u32");
        assert!(diags.is_empty());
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
            ]
        );

        let (_, bad_dot) = lexer::tokenize("1.");
        assert_eq!(bad_dot.len(), 1);
        assert_eq!(bad_dot[0].code, "E0001");

        let (_, bad_radix_float) = lexer::tokenize("0x10_f32");
        assert_eq!(bad_radix_float.len(), 1);
        assert_eq!(bad_radix_float[0].code, "E0001");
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
}
