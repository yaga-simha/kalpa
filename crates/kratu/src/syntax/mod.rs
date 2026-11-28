//! Lossless `logos` + `rowan` CST lexer and 13-tier Pratt EBNF parser (Phase 1 `kratu-frontend`).

mod lexer;
mod parser;

use crate::diagnostic::Diagnostic;

macro_rules! syntax_kinds {
    ($($variant:ident),* $(,)?) => {
        /// Concrete syntax tree token and node kinds (1-to-1 with `KRATU_SPEC.md §8`).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u16)]
        pub(crate) enum SyntaxKind {
            $($variant,)*
        }

        impl SyntaxKind {
            pub(crate) fn from_u16(raw: u16) -> Option<Self> {
                const ALL: &[SyntaxKind] = &[$(SyntaxKind::$variant,)*];
                ALL.get(raw as usize).copied()
            }
        }
    };
}

syntax_kinds!(
    // Trivia & Special
    Whitespace,
    LineComment,
    BlockComment,
    Error,
    // Literals & Ident
    Ident,
    IntLit,
    FloatLit,
    StringLit,
    // 38 Hard Keywords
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
    // Punctuation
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
    // CST Composite Nodes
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
    pub(crate) fn is_trivia(self) -> bool {
        matches!(
            self,
            Self::Whitespace | Self::LineComment | Self::BlockComment
        )
    }
}

impl From<SyntaxKind> for rowan::SyntaxKind {
    fn from(kind: SyntaxKind) -> Self {
        Self(kind as u16)
    }
}

/// `rowan` language marker for Kratu lossless CSTs.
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

pub(crate) type SyntaxNode = rowan::SyntaxNode<KratuLang>;
pub(crate) type SyntaxToken = rowan::SyntaxToken<KratuLang>;

/// Lossless syntax parse result preserving `@meta` attributes and parse diagnostics.
#[derive(Clone, Debug, Default)]
pub struct ParseOutput {
    /// Original UTF-8 source text.
    pub source: String,
    /// Lexical or syntactic diagnostics emitted during parsing.
    pub diagnostics: Vec<Diagnostic>,
    pub(crate) green: Option<rowan::GreenNode>,
}

impl ParseOutput {
    /// Returns the root lossless CST node when parsing produced a tree.
    pub(crate) fn root(&self) -> Option<SyntaxNode> {
        self.green.clone().map(SyntaxNode::new_root)
    }
}

/// Parses Kratu source text into a lossless [`ParseOutput`].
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

pub(crate) fn span_of(node: &SyntaxNode) -> core::ops::Range<usize> {
    let r = node.text_range();
    usize::from(r.start())..usize::from(r.end())
}

pub(crate) fn children_of(node: &SyntaxNode, kind: SyntaxKind) -> Vec<SyntaxNode> {
    node.children().filter(|c| c.kind() == kind).collect()
}

pub(crate) fn first_child(node: &SyntaxNode, kind: SyntaxKind) -> Option<SyntaxNode> {
    node.children().find(|c| c.kind() == kind)
}

pub(crate) fn tokens_non_trivia(node: &SyntaxNode) -> Vec<SyntaxToken> {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| !t.kind().is_trivia())
        .collect()
}

pub(crate) fn has_token(node: &SyntaxNode, kind: SyntaxKind) -> bool {
    node.children_with_tokens()
        .filter_map(|e| e.into_token())
        .any(|t| t.kind() == kind)
}

pub(crate) fn path_text(node: &SyntaxNode) -> String {
    tokens_non_trivia(node)
        .into_iter()
        .map(|t| t.text().to_owned())
        .collect()
}
