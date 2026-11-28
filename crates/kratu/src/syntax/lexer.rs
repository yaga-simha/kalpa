//! `logos`-powered Kratu lexer with nested block comments and literal validation.

use core::ops::Range;
use logos::Logos;

use super::SyntaxKind;
use crate::diagnostic::{Diagnostic, Severity};

#[derive(Debug, Clone)]
pub(crate) struct Token {
    pub(crate) kind: SyntaxKind,
    pub(crate) span: Range<usize>,
}

#[derive(Logos, Debug, Clone, Copy, PartialEq, Eq)]
enum RawTok {
    #[regex(r"[ \t\r\n]+")]
    Whitespace,
    #[regex(r"//[^\n]*")]
    LineComment,
    #[token("/*")]
    BlockCommentStart,
    #[token("\"")]
    StringStart,

    // 38 Hard Keywords
    #[token("module")]
    KwModule,
    #[token("use")]
    KwUse,
    #[token("extern")]
    KwExtern,
    #[token("const")]
    KwConst,
    #[token("struct")]
    KwStruct,
    #[token("enum")]
    KwEnum,
    #[token("component")]
    KwComponent,
    #[token("tag")]
    KwTag,
    #[token("resource")]
    KwResource,
    #[token("state")]
    KwState,
    #[token("substate")]
    KwSubstate,
    #[token("fsm")]
    KwFsm,
    #[token("relation")]
    KwRelation,
    #[token("event")]
    KwEvent,
    #[token("message")]
    KwMessage,
    #[token("schedule")]
    KwSchedule,
    #[token("sys")]
    KwSys,
    #[token("on")]
    KwOn,
    #[token("fn")]
    KwFn,
    #[token("let")]
    KwLet,
    #[token("mut")]
    KwMut,
    #[token("if")]
    KwIf,
    #[token("else")]
    KwElse,
    #[token("for")]
    KwFor,
    #[token("in")]
    KwIn,
    #[token("match")]
    KwMatch,
    #[token("return")]
    KwReturn,
    #[token("break")]
    KwBreak,
    #[token("continue")]
    KwContinue,
    #[token("as")]
    KwAs,
    #[token("true")]
    KwTrue,
    #[token("false")]
    KwFalse,
    #[token("spawn")]
    KwSpawn,
    #[token("spawn_batch")]
    KwSpawnBatch,
    #[token("set_state")]
    KwSetState,
    #[token("once")]
    KwOnce,
    #[token("while")]
    KwWhile,
    #[token("loop")]
    KwLoop,

    #[regex(r"[a-zA-Z_][a-zA-Z0-9_]*")]
    Ident,

    // Numbers: start with ASCII digit; parsed cleanly by custom scanner to separate `0..16`, `1.`, and `_u32`.
    #[regex(r"[0-9]")]
    DigitStart,

    // Punctuation (longest match wins in logos)
    #[token("..=")]
    DotDotEq,
    #[token("..")]
    DotDot,
    #[token("::")]
    ColonColon,
    #[token("=>")]
    FatArrow,
    #[token("->")]
    ThinArrow,
    #[token("<=")]
    Le,
    #[token(">=")]
    Ge,
    #[token("==")]
    EqEq,
    #[token("!=")]
    Ne,
    #[token("&&")]
    AndAnd,
    #[token("||")]
    OrOr,
    #[token("+=")]
    PlusEq,
    #[token("-=")]
    MinusEq,
    #[token("*=")]
    StarEq,
    #[token("/=")]
    SlashEq,
    #[token("%=")]
    PercentEq,
    #[token("&=")]
    AmpEq,
    #[token("|=")]
    PipeEq,
    #[token("^=")]
    CaretEq,
    #[token("<<=")]
    ShlEq,
    #[token(">>=")]
    ShrEq,
    #[token("<<")]
    Shl,
    #[token(">>")]
    Shr,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("[")]
    LBracket,
    #[token("]")]
    RBracket,
    #[token(";")]
    Semi,
    #[token(",")]
    Comma,
    #[token(".")]
    Dot,
    #[token(":")]
    Colon,
    #[token("=")]
    Eq,
    #[token("<")]
    Lt,
    #[token(">")]
    Gt,
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[token("/")]
    Slash,
    #[token("%")]
    Percent,
    #[token("!")]
    Bang,
    #[token("&")]
    Amp,
    #[token("|")]
    Pipe,
    #[token("^")]
    Caret,
    #[token("~")]
    Tilde,
    #[token("@")]
    At,
    #[token("?")]
    Question,
}

fn lex_err(
    span: Range<usize>,
    msg: impl Into<String>,
    label: impl Into<String>,
    help: Option<&str>,
) -> Diagnostic {
    Diagnostic {
        code: "E0001",
        severity: Severity::Error,
        span,
        message: msg.into(),
        label: label.into(),
        secondary: None,
        help: help.map(str::to_owned),
    }
}

pub(crate) fn tokenize(source: &str) -> (Vec<Token>, Vec<Diagnostic>) {
    let mut lex = RawTok::lexer(source);
    let mut tokens = Vec::new();
    let mut diags = Vec::new();

    while let Some(res) = lex.next() {
        let span = lex.span();
        match res {
            Ok(RawTok::BlockCommentStart) => {
                let rem = lex.remainder().as_bytes();
                let mut depth = 1usize;
                let mut i = 0usize;
                while i + 1 < rem.len() {
                    if rem[i] == b'/' && rem[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if rem[i] == b'*' && rem[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
                if depth != 0 {
                    let consumed = rem.len();
                    lex.bump(consumed);
                    diags.push(lex_err(
                        span.start..span.end + consumed,
                        "unterminated nested block comment",
                        "expected closing `*/`",
                        Some("balance every `/*` with a matching `*/`"),
                    ));
                    tokens.push(Token {
                        kind: SyntaxKind::BlockComment,
                        span: span.start..span.end + consumed,
                    });
                } else {
                    lex.bump(i);
                    tokens.push(Token {
                        kind: SyntaxKind::BlockComment,
                        span: span.start..span.end + i,
                    });
                }
            }
            Ok(RawTok::StringStart) => {
                let rem = lex.remainder().as_bytes();
                let mut i = 0usize;
                let mut closed = false;
                while i < rem.len() {
                    match rem[i] {
                        b'"' => {
                            i += 1;
                            closed = true;
                            break;
                        }
                        b'\\' => {
                            if i + 1 >= rem.len() {
                                i += 1;
                                break;
                            }
                            let esc = rem[i + 1];
                            if !matches!(esc, b'"' | b'\\' | b'n' | b'r' | b't' | b'0' | b'\'') {
                                let esc_start = span.end + i;
                                diags.push(lex_err(
                                    esc_start..esc_start + 2,
                                    format!("unknown escape sequence `\\{}`", esc as char),
                                    "unsupported string escape",
                                    Some(
                                        "supported escapes are \\\", \\\\, \\n, \\r, \\t, \\0, \\'",
                                    ),
                                ));
                            }
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                lex.bump(i);
                let full_span = span.start..span.end + i;
                if !closed {
                    diags.push(lex_err(
                        full_span.clone(),
                        "unterminated string literal",
                        "expected closing `\"`",
                        None,
                    ));
                }
                tokens.push(Token {
                    kind: SyntaxKind::StringLit,
                    span: full_span,
                });
            }
            Ok(RawTok::DigitStart) => {
                let (kind, bump_len, err) = scan_number(source, span.start);
                lex.bump(bump_len);
                let full_span = span.start..span.end + bump_len;
                if let Some((msg, label, help)) = err {
                    diags.push(lex_err(full_span.clone(), msg, label, help));
                }
                tokens.push(Token {
                    kind,
                    span: full_span,
                });
            }
            Ok(tok) => {
                tokens.push(Token {
                    kind: map_simple_tok(tok),
                    span,
                });
            }
            Err(()) => {
                let ch = &source[span.clone()];
                diags.push(lex_err(
                    span.clone(),
                    format!("unexpected character `{ch}`"),
                    "invalid token",
                    None,
                ));
                tokens.push(Token {
                    kind: SyntaxKind::Error,
                    span,
                });
            }
        }
    }

    (tokens, diags)
}

type LexErrInfo = (&'static str, &'static str, Option<&'static str>);

fn is_known_num_suffix(s: &str) -> bool {
    matches!(
        s,
        "_u8" | "_u16" | "_u32" | "_u64" | "_i8" | "_i16" | "_i32" | "_i64" | "_f32" | "_f64"
    )
}

fn is_valid_radix_digit(prefix: u8, b: u8) -> bool {
    match prefix.to_ascii_lowercase() {
        b'x' => b.is_ascii_hexdigit(),
        b'b' => matches!(b, b'0' | b'1'),
        b'o' => matches!(b, b'0'..=b'7'),
        _ => false,
    }
}

fn scan_number(source: &str, start: usize) -> (SyntaxKind, usize, Option<LexErrInfo>) {
    let bytes = source.as_bytes();
    let mut i = start;
    let mut is_float = false;
    let mut is_radix = false;
    let mut err: Option<(&'static str, &'static str, Option<&'static str>)> = None;

    if bytes.get(i) == Some(&b'0')
        && matches!(
            bytes.get(i + 1),
            Some(b'x' | b'b' | b'o' | b'X' | b'B' | b'O')
        )
    {
        is_radix = true;
        let prefix = bytes[i + 1];
        if matches!(prefix, b'X' | b'B' | b'O') {
            err = Some((
                "uppercase integer radix prefix is invalid",
                "expected lowercase `0x`, `0b`, or `0o`",
                Some("use lowercase prefix `0x`/`0b`/`0o`"),
            ));
        }
        i += 2;
        let digit_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            if bytes[i] == b'_' {
                let mut tail_end = i + 1;
                while tail_end < bytes.len()
                    && (bytes[tail_end].is_ascii_alphanumeric() || bytes[tail_end] == b'_')
                {
                    tail_end += 1;
                }
                let tail = &source[i..tail_end];
                if is_known_num_suffix(tail) {
                    // Explicit type suffix starts here (e.g. `_u32` or invalid `_f32`)
                    break;
                }
                if bytes.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
                    let seg_end = source[i + 1..tail_end]
                        .find('_')
                        .map_or(tail_end, |rel| i + 1 + rel);
                    let seg_valid = bytes[i + 1..seg_end]
                        .iter()
                        .all(|&b| is_valid_radix_digit(prefix, b));
                    if !seg_valid {
                        break;
                    }
                }
                i += 1;
                continue;
            }
            if !is_valid_radix_digit(prefix, bytes[i]) && err.is_none() {
                err = Some((
                    "invalid digit in integer literal",
                    "invalid digit for radix",
                    None,
                ));
            }
            i += 1;
        }
        if i == digit_start && err.is_none() {
            err = Some((
                "missing digits after integer prefix",
                "expected digits here",
                None,
            ));
        }
    } else {
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            if bytes[i] == b'_' && bytes.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
                break;
            }
            i += 1;
        }
        // Decimal point: `1.0` is float; `1..` is int + DotDot; `1.` (without digit and not `..`) is invalid float!
        if bytes.get(i) == Some(&b'.') && bytes.get(i + 1) != Some(&b'.') {
            is_float = true;
            i += 1;
            if bytes.get(i).is_some_and(|b| b.is_ascii_digit()) {
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    if bytes[i] == b'_' && bytes.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic())
                    {
                        break;
                    }
                    i += 1;
                }
            } else {
                err = Some((
                    "float literal requires at least one digit after `.`",
                    "missing fractional digits",
                    Some("write `1.0` instead of `1.`"),
                ));
            }
        }
        // Exponent part
        if matches!(bytes.get(i), Some(b'e' | b'E')) {
            is_float = true;
            i += 1;
            if matches!(bytes.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
            let exp_start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                if bytes[i] == b'_' && bytes.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
                    break;
                }
                i += 1;
            }
            if i == exp_start && err.is_none() {
                err = Some((
                    "missing exponent digits in float literal",
                    "expected digits after `e`",
                    None,
                ));
            }
        }
    }

    // Suffix check: `_u8.._f64`
    if bytes.get(i) == Some(&b'_') && bytes.get(i + 1).is_some_and(|c| c.is_ascii_alphabetic()) {
        let suf_start = i;
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let suf = &source[suf_start..i];
        let valid_float = matches!(suf, "_f32" | "_f64");
        let valid_int = matches!(
            suf,
            "_u8" | "_u16" | "_u32" | "_u64" | "_i8" | "_i16" | "_i32" | "_i64"
        );
        if is_float {
            if !valid_float && err.is_none() {
                err = Some((
                    "invalid suffix on float literal",
                    "expected `_f32` or `_f64`",
                    None,
                ));
            }
        } else if valid_float {
            if is_radix {
                if err.is_none() {
                    err = Some((
                        "float suffix is invalid on radix integer literal",
                        "cannot use `_f32` or `_f64` on `0x`/`0b`/`0o` literal",
                        Some("use a decimal literal like `16.0_f32` or an integer suffix"),
                    ));
                }
            } else {
                is_float = true;
            }
        } else if !valid_int && err.is_none() {
            err = Some((
                "invalid numeric type suffix",
                "unknown suffix",
                Some(
                    "valid suffixes are `_u8`, `_u16`, `_u32`, `_u64`, `_i8`, `_i16`, `_i32`, `_i64`, `_f32`, `_f64`",
                ),
            ));
        }
    } else if bytes.get(i).is_some_and(|c| c.is_ascii_alphabetic()) {
        // Missing `_` before suffix e.g. `16u32`
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if err.is_none() {
            err = Some((
                "numeric type suffix must start with `_`",
                "missing `_` before suffix",
                Some("write e.g. `16_u32` or `0.5_f32`"),
            ));
        }
    }

    let kind = if is_float {
        SyntaxKind::FloatLit
    } else {
        SyntaxKind::IntLit
    };
    (kind, i - (start + 1), err)
}

fn map_simple_tok(tok: RawTok) -> SyntaxKind {
    match tok {
        RawTok::Whitespace => SyntaxKind::Whitespace,
        RawTok::LineComment => SyntaxKind::LineComment,
        RawTok::Ident => SyntaxKind::Ident,
        RawTok::KwModule => SyntaxKind::KwModule,
        RawTok::KwUse => SyntaxKind::KwUse,
        RawTok::KwExtern => SyntaxKind::KwExtern,
        RawTok::KwConst => SyntaxKind::KwConst,
        RawTok::KwStruct => SyntaxKind::KwStruct,
        RawTok::KwEnum => SyntaxKind::KwEnum,
        RawTok::KwComponent => SyntaxKind::KwComponent,
        RawTok::KwTag => SyntaxKind::KwTag,
        RawTok::KwResource => SyntaxKind::KwResource,
        RawTok::KwState => SyntaxKind::KwState,
        RawTok::KwSubstate => SyntaxKind::KwSubstate,
        RawTok::KwFsm => SyntaxKind::KwFsm,
        RawTok::KwRelation => SyntaxKind::KwRelation,
        RawTok::KwEvent => SyntaxKind::KwEvent,
        RawTok::KwMessage => SyntaxKind::KwMessage,
        RawTok::KwSchedule => SyntaxKind::KwSchedule,
        RawTok::KwSys => SyntaxKind::KwSys,
        RawTok::KwOn => SyntaxKind::KwOn,
        RawTok::KwFn => SyntaxKind::KwFn,
        RawTok::KwLet => SyntaxKind::KwLet,
        RawTok::KwMut => SyntaxKind::KwMut,
        RawTok::KwIf => SyntaxKind::KwIf,
        RawTok::KwElse => SyntaxKind::KwElse,
        RawTok::KwFor => SyntaxKind::KwFor,
        RawTok::KwIn => SyntaxKind::KwIn,
        RawTok::KwMatch => SyntaxKind::KwMatch,
        RawTok::KwReturn => SyntaxKind::KwReturn,
        RawTok::KwBreak => SyntaxKind::KwBreak,
        RawTok::KwContinue => SyntaxKind::KwContinue,
        RawTok::KwAs => SyntaxKind::KwAs,
        RawTok::KwTrue => SyntaxKind::KwTrue,
        RawTok::KwFalse => SyntaxKind::KwFalse,
        RawTok::KwSpawn => SyntaxKind::KwSpawn,
        RawTok::KwSpawnBatch => SyntaxKind::KwSpawnBatch,
        RawTok::KwSetState => SyntaxKind::KwSetState,
        RawTok::KwOnce => SyntaxKind::KwOnce,
        RawTok::KwWhile => SyntaxKind::KwWhile,
        RawTok::KwLoop => SyntaxKind::KwLoop,
        RawTok::DotDotEq => SyntaxKind::DotDotEq,
        RawTok::DotDot => SyntaxKind::DotDot,
        RawTok::ColonColon => SyntaxKind::ColonColon,
        RawTok::FatArrow => SyntaxKind::FatArrow,
        RawTok::ThinArrow => SyntaxKind::ThinArrow,
        RawTok::Le => SyntaxKind::Le,
        RawTok::Ge => SyntaxKind::Ge,
        RawTok::EqEq => SyntaxKind::EqEq,
        RawTok::Ne => SyntaxKind::Ne,
        RawTok::AndAnd => SyntaxKind::AndAnd,
        RawTok::OrOr => SyntaxKind::OrOr,
        RawTok::PlusEq => SyntaxKind::PlusEq,
        RawTok::MinusEq => SyntaxKind::MinusEq,
        RawTok::StarEq => SyntaxKind::StarEq,
        RawTok::SlashEq => SyntaxKind::SlashEq,
        RawTok::PercentEq => SyntaxKind::PercentEq,
        RawTok::AmpEq => SyntaxKind::AmpEq,
        RawTok::PipeEq => SyntaxKind::PipeEq,
        RawTok::CaretEq => SyntaxKind::CaretEq,
        RawTok::ShlEq => SyntaxKind::ShlEq,
        RawTok::ShrEq => SyntaxKind::ShrEq,
        RawTok::Shl => SyntaxKind::Shl,
        RawTok::Shr => SyntaxKind::Shr,
        RawTok::LBrace => SyntaxKind::LBrace,
        RawTok::RBrace => SyntaxKind::RBrace,
        RawTok::LParen => SyntaxKind::LParen,
        RawTok::RParen => SyntaxKind::RParen,
        RawTok::LBracket => SyntaxKind::LBracket,
        RawTok::RBracket => SyntaxKind::RBracket,
        RawTok::Semi => SyntaxKind::Semi,
        RawTok::Comma => SyntaxKind::Comma,
        RawTok::Dot => SyntaxKind::Dot,
        RawTok::Colon => SyntaxKind::Colon,
        RawTok::Eq => SyntaxKind::Eq,
        RawTok::Lt => SyntaxKind::Lt,
        RawTok::Gt => SyntaxKind::Gt,
        RawTok::Plus => SyntaxKind::Plus,
        RawTok::Minus => SyntaxKind::Minus,
        RawTok::Star => SyntaxKind::Star,
        RawTok::Slash => SyntaxKind::Slash,
        RawTok::Percent => SyntaxKind::Percent,
        RawTok::Bang => SyntaxKind::Bang,
        RawTok::Amp => SyntaxKind::Amp,
        RawTok::Pipe => SyntaxKind::Pipe,
        RawTok::Caret => SyntaxKind::Caret,
        RawTok::Tilde => SyntaxKind::Tilde,
        RawTok::At => SyntaxKind::At,
        RawTok::Question => SyntaxKind::Question,
        RawTok::BlockCommentStart | RawTok::StringStart | RawTok::DigitStart => SyntaxKind::Error,
    }
}
