//! `logos`-powered Kratu lexer with nested block comments and strict literal validation.
//!
//! # Intent
//! Convert raw UTF-8 `.kratu` source text into a **lossless token stream** where every input
//! byte belongs to exactly one `Token` (including whitespace, comments, and `Error` tokens),
//! enforcing Kratu's unambiguous numeric and string literal rules at lex time.
//!
//! # How It Delivers
//! `logos` handles fast DFA matching for whitespace, `//` line comments, 38 hard keywords,
//! identifiers, and longest-match punctuation. Three constructs require stateful or
//! lookahead-sensitive scanning and delegate to dedicated scanners right after `logos`
//! matches their opening prefix:
//!
//! 1. **Nested block comments (`/* ... */`):** `scan_block_comment` tracks nesting depth so
//!    `/* outer /* inner */ */` lexes as a single `SyntaxKind::BlockComment` trivia token
//!    (emitting `E0001` if unclosed at EOF).
//! 2. **String literals (`"..."`):** `scan_string_literal` validates escapes (`\"`, `\\`, `\n`,
//!    `\r`, `\t`, `\0`, `\'`) and reports unknown escapes or unterminated strings as `E0001`.
//! 3. **Numbers (`IntLit` / `FloatLit`):** `scan_number` splits cleanly between:
//!    - `0..16` -> `IntLit("0")`, `DotDot`, `IntLit("16")` (stops before `..`, never `0.`).
//!    - `1.` (bare trailing dot without fractional digit) -> `E0001` error.
//!    - Lowercase radix prefixes (`0x`, `0b`, `0o`) vs. invalid uppercase (`0X`, `0B`, `0O`).
//!    - Numeric type suffixes (`_u8`..`_i64`, `_f32`, `_f64`, and bare Rust suffixes `u8`..`f64`),
//!      checking underscore suffixes *before* hex digits so `0x10_f32` splits at `_f32` (error)
//!      while `0xdead_beef` and `0x10f32` stay valid hex integers, and `0x10u32` splits at `u32`.
//!
//! # Constraints & Order of Operations
//! - **Zero silent drops:** Unrecognized bytes become `SyntaxKind::Error` tokens plus `E0001`
//!   so `rowan` always reconstructs the exact original input bytes.
//! - **Consistent numeric suffixes:** Accepts both Kratu underscore suffixes (`16_u32`, `0.5_f32`)
//!   and standard Rust bare suffixes (`16u32`, `0.5f32`, `0xffu32`).
//!
//! # Outcomes
//! `tokenize(source)` returns `(Vec<Token>, Vec<Diagnostic>)` covering `0..source.len()` without
//! gaps, ready for `parser::parse_tokens`.
//!
//! # Example
//! ```text
//! Input:  "0..16 0xdead_beef_u32 /* a /* b */ c */"
//! Tokens: [IntLit("0"), DotDot(".."), IntLit("16"), Whitespace(" "),
//!          IntLit("0xdead_beef_u32"), Whitespace(" "), BlockComment("/* a /* b */ c */")]
//! ```

use core::ops::Range;
use logos::Logos;

use super::SyntaxKind;
use crate::diagnostic::{Diagnostic, Severity};

/// Single lexed token carrying its `SyntaxKind` and UTF-8 byte `span` into the source text.
#[derive(Debug, Clone)]
pub(crate) struct Token {
    /// Lexical kind (trivia, keyword, identifier, literal, punctuation, or `Error`).
    pub(crate) kind: SyntaxKind,
    /// UTF-8 byte range in the original `source` string.
    pub(crate) span: Range<usize>,
}

/// Generates `enum RawTok` (with `#[derive(Logos)]`) and `map_simple_tok` from one table,
/// keeping fixed literal tokens (`keywords` + `punct`) on compact single lines.
macro_rules! define_raw_tokens {
    (
        special { $(#[$smeta:meta] $special:ident,)* }
        regex   { $(#[$rmeta:meta] $rkind:ident,)* }
        tokens  { $($tkind:ident => $lit:literal,)* }
    ) => {
        #[derive(Logos, Debug, Clone, Copy, PartialEq, Eq)]
        enum RawTok {
            $(#[$smeta] $special,)*
            $(#[$rmeta] $rkind,)*
            $(#[token($lit)] $tkind,)*
        }

        fn map_simple_tok(tok: RawTok) -> SyntaxKind {
            match tok {
                $(RawTok::$rkind => SyntaxKind::$rkind,)*
                $(RawTok::$tkind => SyntaxKind::$tkind,)*
                $(RawTok::$special => SyntaxKind::Error,)*
            }
        }
    };
}

define_raw_tokens! {
    special {
        #[token("/*")] BlockCommentStart,
        #[token("\"")] StringStart,
        // Delegate numbers to `scan_number` to separate `0..16`, invalid `1.`, radix prefixes, and `_u32`.
        #[regex(r"[0-9]")] DigitStart,
    }
    regex {
        #[regex(r"[ \t\r\n]+")] Whitespace,
        #[regex(r"//[^\n]*")] LineComment,
        #[regex(r"[a-zA-Z_][a-zA-Z0-9_]*")] Ident,
    }
    tokens {
        // 38 Hard Keywords (`KRATU_SPEC.md §2.3`)
        KwModule => "module",
        KwUse => "use",
        KwExtern => "extern",
        KwConst => "const",
        KwStruct => "struct",
        KwEnum => "enum",
        KwComponent => "component",
        KwTag => "tag",
        KwResource => "resource",
        KwState => "state",
        KwSubstate => "substate",
        KwFsm => "fsm",
        KwRelation => "relation",
        KwEvent => "event",
        KwMessage => "message",
        KwSchedule => "schedule",
        KwSys => "sys",
        KwOn => "on",
        KwFn => "fn",
        KwLet => "let",
        KwMut => "mut",
        KwIf => "if",
        KwElse => "else",
        KwFor => "for",
        KwIn => "in",
        KwMatch => "match",
        KwReturn => "return",
        KwBreak => "break",
        KwContinue => "continue",
        KwAs => "as",
        KwTrue => "true",
        KwFalse => "false",
        KwSpawn => "spawn",
        KwSpawnBatch => "spawn_batch",
        KwSetState => "set_state",
        KwOnce => "once",
        KwWhile => "while",
        KwLoop => "loop",
        // Punctuation (longest match wins in `logos`)
        DotDotEq => "..=",
        DotDot => "..",
        ColonColon => "::",
        FatArrow => "=>",
        ThinArrow => "->",
        Le => "<=",
        Ge => ">=",
        EqEq => "==",
        Ne => "!=",
        AndAnd => "&&",
        OrOr => "||",
        PlusEq => "+=",
        MinusEq => "-=",
        StarEq => "*=",
        SlashEq => "/=",
        PercentEq => "%=",
        AmpEq => "&=",
        PipeEq => "|=",
        CaretEq => "^=",
        ShlEq => "<<=",
        ShrEq => ">>=",
        Shl => "<<",
        Shr => ">>",
        LBrace => "{",
        RBrace => "}",
        LParen => "(",
        RParen => ")",
        LBracket => "[",
        RBracket => "]",
        Semi => ";",
        Comma => ",",
        Dot => ".",
        Colon => ":",
        Eq => "=",
        Lt => "<",
        Gt => ">",
        Plus => "+",
        Minus => "-",
        Star => "*",
        Slash => "/",
        Percent => "%",
        Bang => "!",
        Amp => "&",
        Pipe => "|",
        Caret => "^",
        Tilde => "~",
        At => "@",
        Question => "?",
    }
}

/// Static diagnostic payload `(message, caret_label, optional_help)` for numeric literal errors.
type LexErrInfo = (&'static str, &'static str, Option<&'static str>);

/// Builds an `E0001` lexical diagnostic at `span`.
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

/// Tokenizes `source` into a complete, lossless [`Token`] stream plus any `E0001` diagnostics.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn tokenize(source: &str) -> (Vec<Token>, Vec<Diagnostic>) {
    let mut lex = RawTok::lexer(source);
    let mut tokens = Vec::with_capacity(source.len() / 4);
    let mut diags = Vec::new();

    while let Some(res) = lex.next() {
        let span = lex.span();
        let (kind, full_span) = match res {
            Ok(RawTok::BlockCommentStart) => {
                let (consumed, closed) = scan_block_comment(lex.remainder().as_bytes());
                lex.bump(consumed);
                let full = span.start..span.end + consumed;
                if !closed {
                    diags.push(lex_err(
                        full.clone(),
                        "unterminated nested block comment",
                        "expected closing `*/`",
                        Some("balance every `/*` with a matching `*/`"),
                    ));
                }
                (SyntaxKind::BlockComment, full)
            }
            Ok(RawTok::StringStart) => {
                let (consumed, closed) =
                    scan_string_literal(lex.remainder().as_bytes(), span.end, &mut diags);
                lex.bump(consumed);
                let full = span.start..span.end + consumed;
                if !closed {
                    diags.push(lex_err(
                        full.clone(),
                        "unterminated string literal",
                        "expected closing `\"`",
                        None,
                    ));
                }
                (SyntaxKind::StringLit, full)
            }
            Ok(RawTok::DigitStart) => {
                let (kind, bump_len, err) = scan_number(source, span.start);
                lex.bump(bump_len);
                let full = span.start..span.end + bump_len;
                if let Some((msg, label, help)) = err {
                    diags.push(lex_err(full.clone(), msg, label, help));
                }
                (kind, full)
            }
            Ok(tok) => (map_simple_tok(tok), span),
            Err(()) => {
                let ch = source.get(span.clone()).unwrap_or("");
                diags.push(lex_err(
                    span.clone(),
                    format!("unexpected character `{ch}`"),
                    "invalid token",
                    None,
                ));
                (SyntaxKind::Error, span)
            }
        };
        tokens.push(Token {
            kind,
            span: full_span,
        });
    }

    (tokens, diags)
}

/// Scans the remainder after an opening `/*`, tracking nested `/* ... */` depth.
fn scan_block_comment(rem: &[u8]) -> (usize, bool) {
    let mut depth = 1usize;
    let mut i = 0usize;
    while let Some(pair) = rem.get(i..i + 2) {
        match pair {
            b"/*" => {
                depth += 1;
                i += 2;
            }
            b"*/" => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return (i, true);
                }
            }
            _ => i += 1,
        }
    }
    (rem.len(), false)
}

/// Scans the remainder after an opening `"`, validating escapes (`\" \\ \n \r \t \0 \'`).
fn scan_string_literal(
    rem: &[u8],
    base_offset: usize,
    diags: &mut Vec<Diagnostic>,
) -> (usize, bool) {
    let mut i = 0usize;
    while let Some(&b) = rem.get(i) {
        match b {
            b'"' => return (i + 1, true),
            b'\\' => {
                let Some(&esc) = rem.get(i + 1) else {
                    return (i + 1, false);
                };
                if !matches!(esc, b'"' | b'\\' | b'n' | b'r' | b't' | b'0' | b'\'') {
                    let esc_start = base_offset + i;
                    diags.push(lex_err(
                        esc_start..esc_start + 2,
                        format!("unknown escape sequence `\\{}`", esc as char),
                        "unsupported string escape",
                        Some("supported escapes are \\\", \\\\, \\n, \\r, \\t, \\0, \\'"),
                    ));
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    (i, false)
}

/// Returns `true` if `s` is one of Kratu's 10 underscore-prefixed numeric type suffixes.
fn is_known_underscore_num_suffix(s: &str) -> bool {
    matches!(
        s,
        "_u8" | "_u16" | "_u32" | "_u64" | "_i8" | "_i16" | "_i32" | "_i64" | "_f32" | "_f64"
    )
}

/// Returns `true` if `s` is one of the 10 bare Rust-style numeric type suffixes.
fn is_known_bare_num_suffix(s: &str) -> bool {
    matches!(
        s,
        "u8" | "u16" | "u32" | "u64" | "i8" | "i16" | "i32" | "i64" | "f32" | "f64"
    )
}

/// Returns `true` if `s` is a valid integer type suffix (with or without leading `_`).
fn is_known_int_suffix(s: &str) -> bool {
    matches!(
        s,
        "_u8"
            | "_u16"
            | "_u32"
            | "_u64"
            | "_i8"
            | "_i16"
            | "_i32"
            | "_i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
    )
}

/// Returns `true` if `s` is a valid float type suffix (with or without leading `_`).
fn is_known_float_suffix(s: &str) -> bool {
    matches!(s, "_f32" | "_f64" | "f32" | "f64")
}

/// Returns `true` if ASCII byte `b` is a valid digit for radix prefix `'x'`, `'b'`, or `'o'`.
fn is_valid_radix_digit(prefix: u8, b: u8) -> bool {
    match prefix.to_ascii_lowercase() {
        b'x' => b.is_ascii_hexdigit(),
        b'b' => matches!(b, b'0' | b'1'),
        b'o' => matches!(b, b'0'..=b'7'),
        _ => false,
    }
}

/// True when `bytes[i..]` begins an underscore-prefixed alphabetic suffix (e.g. `_u32`, `_f32`).
fn at_suffix_start(bytes: &[u8], i: usize) -> bool {
    bytes.get(i) == Some(&b'_') && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
}

/// Advances `i` past decimal digits and `_` separators, stopping before an `_alpha` suffix.
fn scan_dec_digits(bytes: &[u8], i: &mut usize) {
    while let Some(&b) = bytes.get(*i) {
        if at_suffix_start(bytes, *i) || !(b.is_ascii_digit() || b == b'_') {
            break;
        }
        *i += 1;
    }
}

/// Scans an integer or float literal starting at `start` (first digit already matched by `logos`).
fn scan_number(source: &str, start: usize) -> (SyntaxKind, usize, Option<LexErrInfo>) {
    let bytes = source.as_bytes();
    let mut i = start;
    let mut is_float = false;
    let mut is_radix = false;
    let mut err: Option<LexErrInfo> = None;

    if bytes.get(i) == Some(&b'0')
        && matches!(
            bytes.get(i + 1),
            Some(b'x' | b'b' | b'o' | b'X' | b'B' | b'O')
        )
    {
        is_radix = true;
        scan_radix_digits(source, bytes, &mut i, &mut err);
    } else {
        scan_decimal_or_float(bytes, &mut i, &mut is_float, &mut err);
    }

    scan_num_suffix(source, bytes, &mut i, &mut is_float, is_radix, &mut err);

    let kind = if is_float {
        SyntaxKind::FloatLit
    } else {
        SyntaxKind::IntLit
    };
    (kind, i.saturating_sub(start + 1), err)
}

/// Scans `0x`/`0b`/`0o` radix digits, leaving any trailing `_u32`/`_f32` suffix for `scan_num_suffix`.
fn scan_radix_digits(source: &str, bytes: &[u8], i: &mut usize, err: &mut Option<LexErrInfo>) {
    let prefix = bytes.get(*i + 1).copied().unwrap_or(b'x');
    if matches!(prefix, b'X' | b'B' | b'O') {
        let _ = err.get_or_insert((
            "uppercase integer radix prefix is invalid",
            "expected lowercase `0x`, `0b`, or `0o`",
            Some("use lowercase prefix `0x`/`0b`/`0o`"),
        ));
    }
    *i += 2;
    let digit_start = *i;

    while let Some(&b) = bytes.get(*i) {
        if !(b.is_ascii_alphanumeric() || b == b'_') {
            break;
        }
        if b == b'_' {
            let mut tail_end = *i + 1;
            while bytes
                .get(tail_end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                tail_end += 1;
            }
            // Check known numeric suffixes BEFORE testing radix-digit validity: in `0x10_f32`,
            // `f`, `3`, `2` are valid hex digits, yet `_f32` must split out as an invalid float
            // suffix while `0xdead_beef` continues scanning as hex digits.
            let tail = source.get(*i..tail_end).unwrap_or("");
            if is_known_underscore_num_suffix(tail) {
                break;
            }
            if bytes.get(*i + 1).is_some_and(u8::is_ascii_alphabetic) {
                let seg_end = source
                    .get(*i + 1..tail_end)
                    .and_then(|s| s.find('_'))
                    .map_or(tail_end, |rel| *i + 1 + rel);
                let seg_valid = bytes
                    .get(*i + 1..seg_end)
                    .is_some_and(|seg| seg.iter().all(|&d| is_valid_radix_digit(prefix, d)));
                if !seg_valid {
                    break;
                }
            }
            *i += 1;
            continue;
        }
        if !is_valid_radix_digit(prefix, b) {
            if b.is_ascii_alphabetic() {
                let mut tail_end = *i + 1;
                while bytes
                    .get(tail_end)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
                {
                    tail_end += 1;
                }
                let tail = source.get(*i..tail_end).unwrap_or("");
                if is_known_bare_num_suffix(tail) || matches!(b, b'u' | b'i') {
                    break;
                }
            }
            let _ = err.get_or_insert((
                "invalid digit in integer literal",
                "invalid digit for radix",
                None,
            ));
        }
        *i += 1;
    }

    if *i == digit_start {
        let _ = err.get_or_insert((
            "missing digits after integer prefix",
            "expected digits here",
            None,
        ));
    }
}

/// Scans decimal integer digits plus optional `.frac` and `e[+-]exp` float parts.
fn scan_decimal_or_float(
    bytes: &[u8],
    i: &mut usize,
    is_float: &mut bool,
    err: &mut Option<LexErrInfo>,
) {
    scan_dec_digits(bytes, i);

    // `1.0` -> float; `1..` -> stops before `..` so ranges lex cleanly; bare `1.` -> error.
    if bytes.get(*i) == Some(&b'.') && bytes.get(*i + 1) != Some(&b'.') {
        *is_float = true;
        *i += 1;
        if bytes.get(*i).is_some_and(u8::is_ascii_digit) {
            scan_dec_digits(bytes, i);
        } else {
            let _ = err.get_or_insert((
                "float literal requires at least one digit after `.`",
                "missing fractional digits",
                Some("write `1.0` instead of `1.`"),
            ));
        }
    }

    if matches!(bytes.get(*i), Some(b'e' | b'E')) {
        *is_float = true;
        *i += 1;
        if matches!(bytes.get(*i), Some(b'+' | b'-')) {
            *i += 1;
        }
        let exp_start = *i;
        scan_dec_digits(bytes, i);
        if *i == exp_start {
            let _ = err.get_or_insert((
                "missing exponent digits in float literal",
                "expected digits after `e`",
                None,
            ));
        }
    }
}

/// Validates an optional numeric type suffix (`_u8`..`_f64` or bare `u8`..`f64`).
fn scan_num_suffix(
    source: &str,
    bytes: &[u8],
    i: &mut usize,
    is_float: &mut bool,
    is_radix: bool,
    err: &mut Option<LexErrInfo>,
) {
    if at_suffix_start(bytes, *i) || bytes.get(*i).is_some_and(u8::is_ascii_alphabetic) {
        let suf_start = *i;
        *i += 1;
        while bytes
            .get(*i)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
        {
            *i += 1;
        }
        let suf = source.get(suf_start..*i).unwrap_or("");
        let valid_float = is_known_float_suffix(suf);
        let valid_int = is_known_int_suffix(suf);
        if *is_float {
            if !valid_float {
                let _ = err.get_or_insert((
                    "invalid suffix on float literal",
                    "expected `f32`, `_f32`, `f64`, or `_f64`",
                    None,
                ));
            }
        } else if valid_float {
            if is_radix {
                let _ = err.get_or_insert((
                    "float suffix is invalid on radix integer literal",
                    "cannot use `_f32` or `_f64` on `0x`/`0b`/`0o` literal",
                    Some("use a decimal literal like `16.0_f32` or an integer suffix"),
                ));
            } else {
                *is_float = true;
            }
        } else if !valid_int {
            let _ = err.get_or_insert((
                "invalid numeric type suffix",
                "unknown suffix",
                Some(
                    "valid suffixes are `u8`/`_u8`, `u16`/`_u16`, `u32`/`_u32`, `u64`/`_u64`, `i8`/`_i8`, `i16`/`_i16`, `i32`/`_i32`, `i64`/`_i64`, `f32`/`_f32`, `f64`/`_f64`",
                ),
            ));
        }
    }
}
