//! Recursive-descent + 13-tier Pratt EBNF parser producing a lossless `rowan` CST.

use core::ops::Range;
use rowan::{Checkpoint, GreenNode, GreenNodeBuilder};

use super::SyntaxKind::{self, *};
use super::lexer::Token;
use crate::diagnostic::{Diagnostic, Severity};

pub(crate) fn parse_tokens(source: &str, tokens: &[Token]) -> (GreenNode, Vec<Diagnostic>) {
    let mut p = Parser {
        source,
        tokens,
        pos: 0,
        builder: GreenNodeBuilder::new(),
        diags: Vec::new(),
    };
    p.parse_source_file();
    (p.builder.finish(), p.diags)
}

struct Parser<'a> {
    source: &'a str,
    tokens: &'a [Token],
    pos: usize,
    builder: GreenNodeBuilder<'static>,
    diags: Vec<Diagnostic>,
}

impl<'a> Parser<'a> {
    // --- Token stream & trivia helpers ---

    fn eat_trivia(&mut self) {
        while let Some(tok) = self.tokens.get(self.pos) {
            if tok.kind.is_trivia() {
                self.builder
                    .token(tok.kind.into(), &self.source[tok.span.clone()]);
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek_idx(&self, mut n: usize) -> Option<usize> {
        let mut i = self.pos;
        while let Some(tok) = self.tokens.get(i) {
            if !tok.kind.is_trivia() {
                if n == 0 {
                    return Some(i);
                }
                n -= 1;
            }
            i += 1;
        }
        None
    }

    fn current(&self) -> Option<SyntaxKind> {
        self.peek_idx(0).map(|i| self.tokens[i].kind)
    }

    fn nth_is(&self, n: usize, kind: SyntaxKind) -> bool {
        self.peek_idx(n)
            .is_some_and(|i| self.tokens[i].kind == kind)
    }

    fn at(&self, kind: SyntaxKind) -> bool {
        self.current() == Some(kind)
    }

    fn text_at(&self, n: usize) -> &'a str {
        self.peek_idx(n)
            .map_or("", |i| &self.source[self.tokens[i].span.clone()])
    }

    fn at_ident(&self, kw: &str) -> bool {
        self.at(Ident) && self.text_at(0) == kw
    }

    fn nth_ident(&self, n: usize, kw: &str) -> bool {
        self.nth_is(n, Ident) && self.text_at(n) == kw
    }

    fn current_span(&self) -> Range<usize> {
        self.peek_idx(0)
            .map_or(self.source.len()..self.source.len(), |i| {
                self.tokens[i].span.clone()
            })
    }

    fn bump(&mut self) {
        self.eat_trivia();
        if let Some(tok) = self.tokens.get(self.pos) {
            self.builder
                .token(tok.kind.into(), &self.source[tok.span.clone()]);
            self.pos += 1;
        }
    }

    fn eat(&mut self, kind: SyntaxKind) -> bool {
        if self.at(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: SyntaxKind, what: &str) -> bool {
        if self.eat(kind) {
            true
        } else {
            self.err_e0002(format!("expected {what}"), format!("expected {what}"));
            false
        }
    }

    fn expect_ident(&mut self, what: &str) -> bool {
        self.expect(Ident, what)
    }

    fn expect_ctx(&mut self, kw: &str) -> bool {
        if self.at_ident(kw) {
            self.bump();
            true
        } else {
            self.err_e0002(format!("expected `{kw}`"), format!("expected `{kw}`"));
            false
        }
    }

    fn checkpoint(&mut self) -> Checkpoint {
        self.eat_trivia();
        self.builder.checkpoint()
    }

    fn err_e0002(&mut self, msg: impl Into<String>, label: impl Into<String>) {
        let span = self.current_span();
        self.diags.push(Diagnostic {
            code: "E0002",
            severity: Severity::Error,
            span,
            message: msg.into(),
            label: label.into(),
            secondary: None,
            help: None,
        });
    }

    fn err_e0002_help(&mut self, msg: impl Into<String>, label: impl Into<String>, help: &str) {
        let span = self.current_span();
        self.diags.push(Diagnostic {
            code: "E0002",
            severity: Severity::Error,
            span,
            message: msg.into(),
            label: label.into(),
            secondary: None,
            help: Some(help.to_owned()),
        });
    }

    fn bump_error(&mut self, msg: impl Into<String>) {
        self.err_e0002(msg, "unexpected token");
        self.builder.start_node(Error.into());
        self.bump();
        self.builder.finish_node();
    }

    // --- SourceFile & Top-Level Items ---

    fn parse_source_file(&mut self) {
        self.builder.start_node(SourceFile.into());
        self.parse_attrs();
        if self.eat(KwModule) {
            self.parse_path();
            self.expect(Semi, "`;` after module declaration");
        } else {
            self.err_e0002(
                "expected `module` declaration at top of file",
                "expected `module`",
            );
        }

        while self.current().is_some() {
            self.parse_item_decl();
        }
        self.eat_trivia();
        self.builder.finish_node();
    }

    fn parse_attrs(&mut self) {
        while self.at(At) {
            self.builder.start_node(Attr.into());
            self.bump();
            self.expect_ident("attribute name");
            if self.eat(LParen) {
                while self.current().is_some() && !self.at(RParen) {
                    self.builder.start_node(MetaKv.into());
                    self.expect_ident("metadata key");
                    self.expect(Colon, "`:` in metadata entry");
                    self.parse_meta_val();
                    self.builder.finish_node();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(RParen, "`)` after attribute arguments");
            }
            self.builder.finish_node();
        }
    }

    fn parse_meta_val(&mut self) {
        self.builder.start_node(MetaVal.into());
        if self.at(LBracket) {
            self.bump();
            while self.current().is_some() && !self.at(RBracket) {
                self.parse_meta_val();
                if !self.eat(Comma) {
                    break;
                }
            }
            self.expect(RBracket, "`]` in metadata array");
        } else if self.eat(Minus) {
            if !self.eat(IntLit) && !self.eat(FloatLit) {
                self.err_e0002_help(
                    "invalid `@meta` value after `-`",
                    "expected numeric literal",
                    "`@meta` supports only literal ints, floats, strings, booleans, and arrays",
                );
            }
        } else if !self.eat(IntLit)
            && !self.eat(FloatLit)
            && !self.eat(StringLit)
            && !self.eat(KwTrue)
            && !self.eat(KwFalse)
        {
            self.err_e0002_help(
                "invalid `@meta` value (runtime expressions are forbidden)",
                "expected literal or array",
                "`@meta` supports only literal ints, floats, strings, booleans, and arrays",
            );
            if !self.at(Comma) && !self.at(RParen) && !self.at(RBracket) {
                self.bump();
            }
        }
        self.builder.finish_node();
    }

    fn parse_path(&mut self) {
        self.builder.start_node(Path.into());
        self.expect_ident("identifier");
        while self.eat(ColonColon) {
            self.expect_ident("path segment");
        }
        self.builder.finish_node();
    }

    fn parse_type(&mut self) {
        self.builder.start_node(Type.into());
        if self.at(LBracket) {
            self.builder.start_node(ArrayType.into());
            self.bump();
            self.parse_type();
            self.expect(Semi, "`;` in array type");
            if !self.eat(IntLit) {
                self.parse_path();
            }
            self.expect(RBracket, "`]` in array type");
            self.builder.finish_node();
        } else if self.at_ident("Option") && self.nth_is(1, Lt) {
            self.builder.start_node(OptionType.into());
            self.bump();
            self.bump();
            self.parse_type();
            self.expect(Gt, "`>` closing `Option<...>`");
            self.builder.finish_node();
        } else if self.at_ident("InlineStr") && self.nth_is(1, Lt) {
            self.builder.start_node(InlineStrType.into());
            self.bump();
            self.bump();
            self.expect(IntLit, "integer capacity in `InlineStr<N>`");
            self.expect(Gt, "`>` closing `InlineStr<N>`");
            self.builder.finish_node();
        } else if self.eat(LParen) {
            self.expect(RParen, "`)` for unit type `()`");
        } else {
            self.parse_path();
        }
        self.builder.finish_node();
    }

    fn parse_item_decl(&mut self) {
        let cp = self.checkpoint();
        self.parse_attrs();
        match self.current() {
            Some(KwUse) => {
                self.builder.start_node_at(cp, UseDecl.into());
                self.bump();
                self.parse_path();
                self.expect(Semi, "`;` after `use`");
                self.builder.finish_node();
            }
            Some(KwExtern) => self.parse_extern_decl(cp),
            Some(KwConst) => {
                self.builder.start_node_at(cp, ConstDecl.into());
                self.bump();
                self.expect_ident("const name");
                self.expect(Colon, "`:` in `const`");
                self.parse_type();
                self.expect(Eq, "`=` in `const`");
                self.parse_expr(true);
                self.expect(Semi, "`;` after `const`");
                self.builder.finish_node();
            }
            Some(KwStruct) => {
                self.builder.start_node_at(cp, StructDecl.into());
                self.bump();
                self.expect_ident("struct name");
                self.parse_field_block();
                self.builder.finish_node();
            }
            Some(KwEnum) => {
                self.builder.start_node_at(cp, EnumDecl.into());
                self.bump();
                self.expect_ident("enum name");
                self.expect(LBrace, "`{` in `enum`");
                while self.current().is_some() && !self.at(RBrace) {
                    self.builder.start_node(EnumVariant.into());
                    self.parse_attrs();
                    self.expect_ident("enum variant");
                    if self.eat(Eq) {
                        self.expect(IntLit, "integer discriminant");
                    }
                    self.builder.finish_node();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(RBrace, "`}` closing `enum`");
                self.builder.finish_node();
            }
            Some(KwTag) => {
                self.builder.start_node_at(cp, TagDecl.into());
                self.bump();
                loop {
                    self.expect_ident("tag name");
                    if !self.eat(Comma) || self.at(Semi) {
                        break;
                    }
                }
                self.expect(Semi, "`;` after `tag`");
                self.builder.finish_node();
            }
            Some(KwRelation) => {
                self.builder.start_node_at(cp, RelDecl.into());
                self.bump();
                self.expect_ident("relation name");
                self.expect(Semi, "`;` after `relation`");
                self.builder.finish_node();
            }
            Some(KwComponent) => {
                self.builder.start_node_at(cp, CompDecl.into());
                self.bump();
                self.expect_ident("component name");
                if self.at_ident("require") {
                    self.parse_require_clause();
                }
                self.parse_field_block();
                self.builder.finish_node();
            }
            Some(KwResource) => {
                self.builder.start_node_at(cp, ResDecl.into());
                self.bump();
                self.expect_ident("resource name");
                self.parse_field_block();
                self.builder.finish_node();
            }
            Some(KwEvent) => self.parse_event_decl(cp, false),
            Some(Ident) if self.at_ident("entity") && self.nth_is(1, KwEvent) => {
                self.parse_event_decl(cp, true);
            }
            Some(KwMessage) => {
                self.builder.start_node_at(cp, MsgDecl.into());
                self.bump();
                self.expect_ident("message name");
                if !self.eat(Semi) {
                    self.parse_field_block();
                }
                self.builder.finish_node();
            }
            Some(KwState) => {
                self.builder.start_node_at(cp, StateDecl.into());
                self.bump();
                self.expect_ident("state name");
                self.expect(LBrace, "`{` in `state`");
                while self.current().is_some() && !self.at(RBrace) {
                    self.parse_state_variant();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(RBrace, "`}` closing `state`");
                self.builder.finish_node();
            }
            Some(KwSubstate) => {
                self.builder.start_node_at(cp, SubStateDecl.into());
                self.bump();
                self.expect_ident("substate name");
                self.expect_ctx("of");
                self.parse_path();
                self.expect(LBrace, "`{` in `substate`");
                while self.current().is_some() && !self.at(RBrace) {
                    self.parse_state_variant();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(RBrace, "`}` closing `substate`");
                self.builder.finish_node();
            }
            Some(KwFsm) => self.parse_fsm_decl(cp),
            Some(KwSchedule) => self.parse_sched_decl(cp),
            Some(KwSys) => {
                self.builder.start_node_at(cp, SysDecl.into());
                self.bump();
                self.expect_ident("system name");
                if self.at(LParen) {
                    self.parse_sys_param_list();
                }
                self.parse_block();
                self.builder.finish_node();
            }
            Some(KwOn) => self.parse_obs_decl(cp),
            Some(KwFn) => {
                self.builder.start_node_at(cp, FnDecl.into());
                self.bump();
                self.expect_ident("function name");
                self.parse_param_list();
                if self.eat(ThinArrow) {
                    self.parse_type();
                }
                self.parse_block();
                self.builder.finish_node();
            }
            Some(KwModule) => {
                let span = self.current_span();
                self.diags.push(Diagnostic {
                    code: "E0303",
                    severity: Severity::Error,
                    span,
                    message: "duplicate `module` declaration".into(),
                    label: "only one `module` header is allowed per file".into(),
                    secondary: None,
                    help: None,
                });
                self.builder.start_node_at(cp, Error.into());
                self.bump();
                if self.at(Ident) {
                    self.parse_path();
                }
                let _ = self.eat(Semi);
                self.builder.finish_node();
            }
            Some(_) => {
                self.builder.start_node_at(cp, Error.into());
                self.err_e0002("expected top-level declaration", "unexpected token here");
                self.bump();
                self.builder.finish_node();
            }
            None => {}
        }
    }

    fn parse_extern_decl(&mut self, cp: Checkpoint) {
        self.builder.start_node_at(cp, ExternDecl.into());
        self.bump(); // extern
        if self.eat(KwFn) {
            self.parse_path();
            self.parse_param_list();
            if self.eat(ThinArrow) {
                self.parse_type();
            }
            self.expect(Semi, "`;` after `extern fn`");
        } else {
            if self.at_ident("entity") {
                self.bump();
                self.expect(KwEvent, "`event` after `extern entity`");
            } else if !self.eat(KwComponent)
                && !self.eat(KwResource)
                && !self.eat(KwEvent)
                && !self.eat(KwMessage)
                && !self.eat(KwSys)
                && !self.at_ident("set")
            {
                self.err_e0002(
                    "expected `component`, `resource`, `event`, `message`, `sys`, `set`, or `fn` after `extern`",
                    "invalid `extern` item",
                );
            } else if self.at_ident("set") {
                self.bump();
            }
            loop {
                self.parse_path();
                if !self.eat(Comma) || self.at(Semi) {
                    break;
                }
            }
            self.expect(Semi, "`;` after `extern`");
        }
        self.builder.finish_node();
    }

    fn parse_event_decl(&mut self, cp: Checkpoint, is_entity: bool) {
        self.builder.start_node_at(cp, EventDecl.into());
        if is_entity {
            self.bump();
        }
        self.bump(); // event
        self.expect_ident("event name");
        if !self.eat(Semi) {
            self.parse_field_block();
        }
        self.builder.finish_node();
    }

    fn parse_require_clause(&mut self) {
        self.builder.start_node(RequireClause.into());
        self.bump(); // require
        self.expect(LParen, "`(` after `require`");
        while self.current().is_some() && !self.at(RParen) {
            self.parse_path();
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(RParen, "`)` closing `require`");
        self.builder.finish_node();
    }

    fn parse_field_block(&mut self) {
        self.builder.start_node(FieldBlock.into());
        self.expect(LBrace, "`{`");
        while self.current().is_some() && !self.at(RBrace) {
            self.builder.start_node(FieldDecl.into());
            self.parse_attrs();
            self.expect_ident("field name");
            self.expect(Colon, "`:` after field name");
            self.parse_type();
            if self.eat(Eq) {
                self.parse_expr(true);
            }
            self.builder.finish_node();
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(RBrace, "`}`");
        self.builder.finish_node();
    }

    fn parse_state_variant(&mut self) {
        self.builder.start_node(StateVariant.into());
        self.parse_attrs();
        self.expect_ident("state variant");
        self.builder.finish_node();
    }

    fn parse_fsm_decl(&mut self, cp: Checkpoint) {
        self.builder.start_node_at(cp, FsmDecl.into());
        self.bump(); // fsm
        self.expect_ident("fsm name");
        if self.at(LParen) {
            self.parse_sys_param_list();
        }
        self.expect(KwFor, "`for` in `fsm`");
        self.expect_ctx("entity");
        if self.at_ident("require") {
            self.parse_require_clause();
        }
        if self.at_ident("query") && self.nth_is(1, LParen) {
            self.parse_query_src();
        }
        self.expect(LBrace, "`{` in `fsm`");
        while self.current().is_some() && !self.at(RBrace) {
            if self.at_ident("transition") && self.nth_is(1, Ident) && self.nth_is(2, ThinArrow) {
                break;
            }
            self.parse_state_variant();
            if !self.eat(Comma) {
                break;
            }
        }
        while self.at_ident("transition") && self.nth_is(1, Ident) && self.nth_is(2, ThinArrow) {
            self.builder.start_node(FsmTransition.into());
            self.bump(); // transition
            self.expect_ident("source state");
            self.expect(ThinArrow, "`->` in transition");
            self.expect_ident("target state");
            self.expect_ctx("when");
            if self.eat(Pipe) {
                self.expect_ident("closure parameter");
                self.expect(Pipe, "`|`");
            }
            self.parse_expr(false);
            if self.at_ident("do") {
                self.bump();
                self.parse_closure();
            }
            self.expect(Semi, "`;` after `fsm` transition");
            self.builder.finish_node();
        }
        self.expect(RBrace, "`}` closing `fsm`");
        self.builder.finish_node();
    }

    fn parse_sched_decl(&mut self, cp: Checkpoint) {
        self.builder.start_node_at(cp, SchedDecl.into());
        self.bump(); // schedule
        self.builder.start_node(SchedRef.into());
        self.expect_ident("schedule name");
        if self.eat(LParen) {
            self.parse_path();
            self.expect(RParen, "`)` after state");
        }
        self.builder.finish_node();
        self.parse_sched_mods();
        self.expect(LBrace, "`{` in `schedule`");
        while self.current().is_some() && !self.at(RBrace) {
            self.parse_sched_node();
        }
        self.expect(RBrace, "`}` closing `schedule`");
        self.builder.finish_node();
    }

    fn parse_sched_mods(&mut self) {
        while self.at_ident("before") || self.at_ident("after") || self.at_ident("when") {
            self.builder.start_node(SchedMod.into());
            if self.at_ident("when") {
                self.bump();
                self.parse_expr(false);
            } else {
                self.bump();
                self.expect(LParen, "`(`");
                self.parse_path();
                self.expect(RParen, "`)`");
            }
            self.builder.finish_node();
        }
    }

    fn parse_sched_node(&mut self) {
        self.builder.start_node(SchedNode.into());
        if self.at_ident("set") || self.at_ident("chain") {
            self.bump();
            self.expect_ident("set or chain name");
            self.parse_sched_mods();
            self.expect(LBrace, "`{`");
            while self.current().is_some() && !self.at(RBrace) {
                self.parse_sched_node();
            }
            self.expect(RBrace, "`}`");
        } else if self.eat(KwOnce) {
            if self.eat(LParen) {
                if !self.at_ident("pre") && !self.at_ident("post") {
                    self.err_e0002(
                        "expected `pre` or `post` inside `once(...)`",
                        "expected `pre` or `post`",
                    );
                }
                if self.at(Ident) {
                    self.bump();
                }
                self.expect(RParen, "`)`");
            }
            self.parse_path();
            // Recover SchedMod* cleanly so sema can emit E0208.
            self.parse_sched_mods();
        } else if self.at(Ident) {
            self.parse_path();
            self.parse_sched_mods();
        } else {
            self.bump_error("expected schedule entry");
        }
        let _ = self.eat(Comma);
        self.builder.finish_node();
    }

    fn parse_sys_param_list(&mut self) {
        self.builder.start_node(SysParamList.into());
        self.expect(LParen, "`(`");
        while self.current().is_some() && !self.at(RParen) {
            self.parse_sys_param();
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(RParen, "`)`");
        self.builder.finish_node();
    }

    fn parse_sys_param(&mut self) {
        self.builder.start_node(SysParam.into());
        self.expect_ident("parameter name");
        self.expect(Colon, "`:`");
        self.expect(Amp, "`&`");
        let _ = self.eat(KwMut);
        self.parse_path();
        self.builder.finish_node();
    }

    fn parse_obs_decl(&mut self, cp: Checkpoint) {
        self.builder.start_node_at(cp, ObsDecl.into());
        self.bump(); // on
        if (self.at_ident("add") || self.at_ident("remove")) && self.nth_is(1, Lt) {
            self.bump();
            self.bump(); // <
            self.parse_path();
            self.expect(Gt, "`>`");
            self.expect(LParen, "`(`");
            self.expect_ident("entity parameter");
            self.expect(Colon, "`:`");
            self.expect_ctx("Entity");
            while self.eat(Comma) && !self.at(RParen) {
                self.parse_sys_param();
            }
            self.expect(RParen, "`)`");
        } else {
            self.parse_path();
            self.expect(LParen, "`(`");
            self.expect_ident("event parameter");
            if self.eat(Comma) && !self.at(RParen) {
                if self.nth_is(1, Colon) && self.nth_ident(2, "Entity") {
                    self.expect_ident("target parameter");
                    self.bump(); // :
                    self.bump(); // Entity
                    while self.eat(Comma) && !self.at(RParen) {
                        self.parse_sys_param();
                    }
                } else {
                    while !self.at(RParen) && self.current().is_some() {
                        self.parse_sys_param();
                        if !self.eat(Comma) {
                            break;
                        }
                    }
                }
            }
            self.expect(RParen, "`)`");
        }
        self.parse_block();
        self.builder.finish_node();
    }

    fn parse_param_list(&mut self) {
        self.builder.start_node(ParamList.into());
        self.expect(LParen, "`(`");
        while self.current().is_some() && !self.at(RParen) {
            self.builder.start_node(Param.into());
            self.expect_ident("parameter name");
            self.expect(Colon, "`:`");
            self.parse_type();
            self.builder.finish_node();
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(RParen, "`)`");
        self.builder.finish_node();
    }

    // --- Blocks & Statements ---

    fn parse_block(&mut self) {
        self.builder.start_node(Block.into());
        self.expect(LBrace, "`{`");
        while self.current().is_some() && !self.at(RBrace) {
            self.parse_stmt_or_tail();
        }
        self.expect(RBrace, "`}`");
        self.builder.finish_node();
    }

    fn parse_stmt_or_tail(&mut self) {
        match self.current() {
            Some(KwLet) => self.parse_let_stmt(),
            Some(KwSpawn) => {
                self.builder.start_node(SpawnStmt.into());
                self.bump();
                self.parse_spawn_body();
                self.expect(Semi, "`;` after `spawn`");
                self.builder.finish_node();
            }
            Some(KwSpawnBatch) => self.parse_spawn_batch_stmt(),
            Some(KwSetState) => {
                self.builder.start_node(SetStateStmt.into());
                self.bump();
                self.expect(LParen, "`(`");
                self.parse_path();
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(KwFor) => self.parse_for_stmt(),
            Some(KwWhile) | Some(KwLoop) => {
                let is_while = self.at(KwWhile);
                let span = self.current_span();
                self.diags.push(Diagnostic {
                    code: "E0205",
                    severity: Severity::Error,
                    span,
                    message: format!(
                        "unbounded `{}` loop is forbidden in Kratu",
                        if is_while { "while" } else { "loop" }
                    ),
                    label: "unbounded loops can freeze a live Bevy frame".into(),
                    secondary: None,
                    help: Some(
                        "use a fused `query(...)` chain, `spawn_batch(0..N, |i| ...)`, or a bounded `for i in 0..N` loop".into(),
                    ),
                });
                self.builder.start_node(Error.into());
                self.bump();
                if is_while && !self.at(LBrace) {
                    self.parse_expr(false);
                }
                if self.at(LBrace) {
                    self.parse_block();
                }
                self.builder.finish_node();
            }
            Some(KwBreak) => {
                self.builder.start_node(BreakStmt.into());
                self.bump();
                self.expect(Semi, "`;` after `break`");
                self.builder.finish_node();
            }
            Some(KwContinue) => {
                self.builder.start_node(ContinueStmt.into());
                self.bump();
                self.expect(Semi, "`;` after `continue`");
                self.builder.finish_node();
            }
            Some(KwReturn) => {
                self.builder.start_node(ReturnStmt.into());
                self.bump();
                if !self.at(Semi) && !self.at(RBrace) {
                    self.parse_expr(true);
                }
                self.expect(Semi, "`;` after `return`");
                self.builder.finish_node();
            }
            Some(Ident) if self.at_ident("insert") && self.nth_is(1, LParen) => {
                self.builder.start_node(InsertStmt.into());
                self.bump();
                self.bump();
                self.parse_expr(true);
                self.expect(Comma, "`,` after target entity");
                self.expect(LBrace, "`{`");
                while self.current().is_some() && !self.at(RBrace) {
                    self.parse_comp_init_entry();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(RBrace, "`}`");
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident) if self.at_ident("remove") && self.nth_is(1, Lt) => {
                self.builder.start_node(RemoveStmt.into());
                self.bump();
                self.bump();
                while self.current().is_some() && !self.at(Gt) {
                    self.parse_path();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(Gt, "`>`");
                self.expect(LParen, "`(`");
                self.parse_expr(true);
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident) if self.at_ident("despawn") && self.nth_is(1, LParen) => {
                self.builder.start_node(DespawnStmt.into());
                self.bump();
                self.bump();
                self.parse_expr(true);
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident)
                if (self.at_ident("add_relation") || self.at_ident("remove_relation"))
                    && self.nth_is(1, Lt) =>
            {
                self.builder.start_node(RelStmt.into());
                self.bump();
                self.bump();
                self.parse_path();
                self.expect(Gt, "`>`");
                self.expect(LParen, "`(`");
                self.parse_expr(true);
                self.expect(Comma, "`,`");
                self.parse_expr(true);
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident) if self.at_ident("trigger") && self.nth_is(1, LParen) => {
                self.builder.start_node(TriggerStmt.into());
                self.bump();
                self.bump();
                self.parse_expr(true);
                if self.eat(Comma) {
                    self.parse_expr(true);
                }
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident) if self.at_ident("send") && self.nth_is(1, LParen) => {
                self.builder.start_node(SendStmt.into());
                self.bump();
                self.bump();
                self.parse_expr(true);
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident)
                if matches!(
                    self.text_at(0),
                    "trace" | "debug" | "info" | "warn" | "error"
                ) && self.nth_is(1, Bang)
                    && self.nth_is(2, LParen) =>
            {
                self.builder.start_node(LogStmt.into());
                self.bump();
                self.bump();
                self.bump();
                self.expect(StringLit, "format string literal");
                while self.eat(Comma) && !self.at(RParen) {
                    self.parse_expr(true);
                }
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            Some(Ident)
                if self.at_ident("assert") && self.nth_is(1, Bang) && self.nth_is(2, LParen) =>
            {
                self.builder.start_node(AssertStmt.into());
                self.bump();
                self.bump();
                self.bump();
                self.parse_expr(true);
                self.expect(Comma, "`,` before assertion message");
                self.expect(StringLit, "assertion message string literal");
                let _ = self.eat(Comma);
                self.expect(RParen, "`)`");
                self.expect(Semi, "`;`");
                self.builder.finish_node();
            }
            _ => {
                let cp = self.checkpoint();
                let started_if = self.at(KwIf);
                let started_match = self.at(KwMatch);
                let ok = self.parse_expr(true);
                if !ok {
                    if !self.at(RBrace) {
                        self.bump_error("unexpected token in block");
                    }
                    return;
                }
                if self.is_assign_op() {
                    self.builder.start_node_at(cp, AssignOrExprStmt.into());
                    self.bump();
                    self.parse_expr(true);
                    self.expect(Semi, "`;` after assignment");
                    self.builder.finish_node();
                } else if self.at(Semi) {
                    self.builder.start_node_at(cp, AssignOrExprStmt.into());
                    self.bump();
                    self.builder.finish_node();
                } else if (started_if || started_match) && !self.at(RBrace) {
                    let kind = if started_match { MatchStmt } else { IfStmt };
                    self.builder.start_node_at(cp, kind.into());
                    self.builder.finish_node();
                } else if !self.at(RBrace) {
                    self.builder.start_node_at(cp, AssignOrExprStmt.into());
                    self.expect(Semi, "`;` after statement");
                    self.builder.finish_node();
                }
            }
        }
    }

    fn is_assign_op(&self) -> bool {
        matches!(
            self.current(),
            Some(
                Eq | PlusEq
                    | MinusEq
                    | StarEq
                    | SlashEq
                    | PercentEq
                    | AmpEq
                    | PipeEq
                    | CaretEq
                    | ShlEq
                    | ShrEq
            )
        )
    }

    fn parse_let_stmt(&mut self) {
        self.builder.start_node(LetStmt.into());
        self.bump();
        let _ = self.eat(KwMut);
        self.expect_ident("variable name");
        if self.eat(Colon) {
            self.parse_type();
        }
        self.expect(Eq, "`=` in `let`");
        self.parse_expr(true);
        self.expect(Semi, "`;` after `let`");
        self.builder.finish_node();
    }

    fn parse_spawn_body(&mut self) {
        self.builder.start_node(SpawnBody.into());
        self.expect(LBrace, "`{` in `spawn`");
        while self.current().is_some() && !self.at(RBrace) {
            if self.at_ident("children") && self.nth_is(1, LBracket) {
                self.builder.start_node(ChildrenBlock.into());
                self.bump();
                self.bump();
                while self.current().is_some() && !self.at(RBracket) {
                    self.expect(KwSpawn, "`spawn` in `children`");
                    self.parse_spawn_body();
                    if !self.eat(Comma) {
                        break;
                    }
                }
                self.expect(RBracket, "`]` closing `children`");
                let _ = self.eat(Comma);
                self.builder.finish_node();
                break;
            }
            self.parse_comp_init_entry();
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(RBrace, "`}` closing `spawn`");
        self.builder.finish_node();
    }

    fn parse_comp_init_entry(&mut self) {
        self.builder.start_node(CompInitEntry.into());
        self.parse_path();
        if self.eat(LBrace) {
            self.parse_field_init_list();
            self.expect(RBrace, "`}`");
        } else if self.eat(LParen) {
            self.parse_arg_list();
            self.expect(RParen, "`)`");
        }
        self.builder.finish_node();
    }

    fn parse_spawn_batch_stmt(&mut self) {
        self.builder.start_node(SpawnBatchStmt.into());
        self.bump();
        self.expect(LParen, "`(`");
        self.parse_expr(true);
        if !self.eat(DotDotEq) {
            self.expect(DotDot, "`..` or `..=` in `spawn_batch`");
        }
        self.parse_expr(true);
        self.expect(Comma, "`,`");
        self.expect(Pipe, "`|`");
        self.expect_ident("loop index variable");
        self.expect(Pipe, "`|`");
        self.parse_spawn_body();
        self.expect(RParen, "`)`");
        self.expect(Semi, "`;`");
        self.builder.finish_node();
    }

    fn parse_for_stmt(&mut self) {
        self.builder.start_node(ForStmt.into());
        self.bump();
        self.expect_ident("loop variable");
        self.expect(KwIn, "`in` in `for` loop");
        self.parse_expr(false);
        if !self.eat(DotDotEq) {
            self.expect(DotDot, "`..` or `..=` in `for` range");
        }
        self.parse_expr(false);
        self.parse_block();
        self.builder.finish_node();
    }

    // --- Fluent Chains ---

    fn parse_chain_expr(&mut self) {
        self.builder.start_node(ChainExpr.into());
        if self.at_ident("query") {
            self.parse_query_src();
        } else {
            self.builder.start_node(MsgSrc.into());
            self.bump(); // messages
            self.expect(Lt, "`<`");
            self.parse_path();
            self.expect(Gt, "`>`");
            self.expect(LParen, "`(`");
            self.expect(RParen, "`)`");
            self.builder.finish_node();
        }
        while self.eat(Dot) {
            self.parse_chain_op();
        }
        self.builder.finish_node();
    }

    fn parse_query_src(&mut self) {
        self.builder.start_node(QuerySrc.into());
        self.bump(); // query
        self.expect(LParen, "`(`");
        while self.current().is_some() && !self.at(RParen) {
            self.builder.start_node(QueryTerm.into());
            self.expect_ident("query column binding");
            self.expect(Colon, "`:`");
            if self.at_ident("Entity") && !self.nth_is(1, ColonColon) {
                self.bump();
            } else {
                let has_q = self.eat(Question);
                if has_q && !self.at(Amp) {
                    self.err_e0002_help(
                        "bare `?T` is invalid in `query(...)`",
                        "expected `&` after `?`",
                        "write `?&T` or `?&mut T` for optional query columns",
                    );
                } else {
                    self.expect(Amp, "`&` in query term");
                }
                let _ = self.eat(KwMut);
                self.parse_path();
            }
            self.builder.finish_node();
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(RParen, "`)`");
        self.builder.finish_node();
    }

    fn parse_chain_op(&mut self) {
        self.builder.start_node(ChainOp.into());
        let name = self.text_at(0);
        if matches!(name, "with" | "without" | "changed" | "added") {
            self.bump();
            self.expect(Lt, "`<`");
            self.parse_path();
            self.expect(Gt, "`>`");
            self.expect(LParen, "`(`");
            self.expect(RParen, "`)`");
        } else if matches!(name, "entity" | "named" | "probe") {
            self.bump();
            self.expect(LParen, "`(`");
            self.parse_expr(true);
            self.expect(RParen, "`)`");
        } else if matches!(
            name,
            "filter" | "update" | "for_each" | "trigger" | "send" | "any"
        ) {
            self.bump();
            self.expect(LParen, "`(`");
            self.parse_closure();
            self.expect(RParen, "`)`");
        } else if name == "spawn" && self.at(KwSpawn) {
            self.bump();
            self.expect(LParen, "`(`");
            self.expect(Pipe, "`|`");
            self.expect_ident("closure parameter");
            self.expect(Pipe, "`|`");
            self.parse_spawn_body();
            self.expect(RParen, "`)`");
        } else if name == "reduce" {
            self.bump();
            self.expect(LParen, "`(`");
            self.parse_expr(true);
            self.expect(Comma, "`,`");
            self.parse_closure();
            self.expect(RParen, "`)`");
        } else if matches!(name, "despawn" | "count") {
            self.bump();
            self.expect(LParen, "`(`");
            self.expect(RParen, "`)`");
        } else {
            self.err_e0002("expected query chain stage", "unknown chain stage");
            if self.at(Ident) {
                self.bump();
            }
        }
        self.builder.finish_node();
    }

    fn parse_closure(&mut self) {
        self.builder.start_node(Closure.into());
        self.expect(Pipe, "`|`");
        while self.current().is_some() && !self.at(Pipe) {
            self.expect_ident("closure parameter");
            if !self.eat(Comma) {
                break;
            }
        }
        self.expect(Pipe, "`|`");
        if self.at(LBrace) {
            self.parse_block();
        } else {
            self.parse_expr(true);
        }
        self.builder.finish_node();
    }

    // --- 13-Tier Pratt Expression & Pattern Parser ---

    fn parse_expr(&mut self, allow_struct_lit: bool) -> bool {
        self.parse_expr_bp(1, allow_struct_lit)
    }

    fn parse_expr_bp(&mut self, min_bp: u8, allow_struct_lit: bool) -> bool {
        let cp = self.checkpoint();
        let mut is_path_base = false;
        if !self.parse_primary(allow_struct_lit, &mut is_path_base) {
            return false;
        }

        loop {
            // Tier 13: Postfix (bp 25)
            if self.at(Dot) {
                self.builder.start_node_at(cp, FieldExpr.into());
                self.bump();
                self.expect_ident("field or method name");
                if self.eat(LParen) {
                    self.parse_arg_list();
                    self.expect(RParen, "`)`");
                }
                self.builder.finish_node();
                is_path_base = false;
                continue;
            }
            if self.at(LParen) {
                self.builder.start_node_at(cp, CallExpr.into());
                self.bump();
                self.parse_arg_list();
                self.expect(RParen, "`)`");
                self.builder.finish_node();
                is_path_base = false;
                continue;
            }
            if self.at(LBracket) {
                self.builder.start_node_at(cp, IndexExpr.into());
                self.bump();
                self.parse_expr(true);
                self.expect(RBracket, "`]`");
                self.builder.finish_node();
                is_path_base = false;
                continue;
            }
            if allow_struct_lit && is_path_base && self.at(LBrace) {
                self.builder.start_node_at(cp, StructLitExpr.into());
                self.bump();
                self.parse_field_init_list();
                self.expect(RBrace, "`}`");
                self.builder.finish_node();
                is_path_base = false;
                continue;
            }
            // Tier 11: `as Type` (left bp 21)
            if self.at(KwAs) && 21 >= min_bp {
                self.builder.start_node_at(cp, CastExpr.into());
                self.bump();
                self.parse_type();
                self.builder.finish_node();
                is_path_base = false;
                continue;
            }

            let Some((l_bp, r_bp)) = self.infix_bp() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.builder.start_node_at(cp, BinaryExpr.into());
            self.bump();
            self.parse_expr_bp(r_bp, allow_struct_lit);
            self.builder.finish_node();
            is_path_base = false;
        }
        true
    }

    fn infix_bp(&self) -> Option<(u8, u8)> {
        Some(match self.current()? {
            OrOr => (3, 4),
            AndAnd => (5, 6),
            EqEq | Ne | Lt | Le | Gt | Ge => (7, 8),
            Pipe => (9, 10),
            Caret => (11, 12),
            Amp => (13, 14),
            Shl | Shr => (15, 16),
            Plus | Minus => (17, 18),
            Star | Slash | Percent => (19, 20),
            _ => return None,
        })
    }

    fn parse_primary(&mut self, allow_struct_lit: bool, is_path_base: &mut bool) -> bool {
        match self.current() {
            Some(Minus | Bang | Tilde) => {
                self.builder.start_node(UnaryExpr.into());
                self.bump();
                self.parse_expr_bp(24, allow_struct_lit);
                self.builder.finish_node();
                true
            }
            Some(IntLit | FloatLit | StringLit | KwTrue | KwFalse) => {
                self.bump();
                true
            }
            Some(LParen) => {
                self.builder.start_node(ParenExpr.into());
                self.bump();
                if !self.eat(RParen) {
                    self.parse_expr(true);
                    self.expect(RParen, "`)`");
                }
                self.builder.finish_node();
                true
            }
            Some(LBracket) => {
                self.builder.start_node(ArrayExpr.into());
                self.bump();
                if !self.at(RBracket) {
                    self.parse_expr(true);
                    if self.eat(Semi) {
                        self.parse_expr(true);
                    } else {
                        while self.eat(Comma) && !self.at(RBracket) {
                            self.parse_expr(true);
                        }
                    }
                }
                self.expect(RBracket, "`]`");
                self.builder.finish_node();
                true
            }
            Some(KwIf) => {
                self.parse_if_expr();
                true
            }
            Some(KwMatch) => {
                self.parse_match_expr();
                true
            }
            Some(LBrace) => {
                self.parse_block();
                true
            }
            Some(Ident)
                if (self.at_ident("query") && self.nth_is(1, LParen))
                    || (self.at_ident("messages") && self.nth_is(1, Lt)) =>
            {
                self.parse_chain_expr();
                true
            }
            Some(Ident) if self.at_ident("in_state") && self.nth_is(1, LParen) => {
                self.builder.start_node(InStateExpr.into());
                self.bump();
                self.bump();
                self.parse_path();
                self.expect(RParen, "`)`");
                self.builder.finish_node();
                true
            }
            Some(Ident) if self.at_ident("Some") && self.nth_is(1, LParen) => {
                self.builder.start_node(SomeExpr.into());
                self.bump();
                self.bump();
                self.parse_expr(true);
                self.expect(RParen, "`)`");
                self.builder.finish_node();
                true
            }
            Some(Ident) => {
                self.parse_path();
                *is_path_base = true;
                true
            }
            Some(Amp) => {
                self.err_e0002(
                    "unary `&` is not an expression operator in Kratu",
                    "unexpected `&`",
                );
                false
            }
            _ => {
                self.err_e0002("expected expression", "expected expression");
                false
            }
        }
    }

    fn parse_if_expr(&mut self) {
        self.builder.start_node(IfExpr.into());
        self.bump(); // if
        if self.eat(KwLet) {
            self.parse_pattern();
            self.expect(Eq, "`=` in `if let`");
        }
        self.parse_expr(false);
        self.parse_block();
        if self.eat(KwElse) {
            if self.at(KwIf) {
                self.parse_if_expr();
            } else {
                self.parse_block();
            }
        }
        self.builder.finish_node();
    }

    fn parse_match_expr(&mut self) {
        self.builder.start_node(MatchExpr.into());
        self.bump(); // match
        self.parse_expr(false);
        self.expect(LBrace, "`{` in `match`");
        while self.current().is_some() && !self.at(RBrace) {
            self.builder.start_node(MatchArm.into());
            self.parse_pattern();
            self.expect(FatArrow, "`=>` in match arm");
            let had_block = if self.at(LBrace) {
                self.parse_block();
                true
            } else {
                self.parse_expr(true);
                false
            };
            self.builder.finish_node();
            if !self.eat(Comma) && !had_block {
                break;
            }
        }
        self.expect(RBrace, "`}` closing `match`");
        self.builder.finish_node();
    }

    fn parse_pattern(&mut self) {
        self.builder.start_node(Pattern.into());
        if self.eat(Minus) {
            self.expect(IntLit, "integer in pattern");
        } else if self.eat(IntLit) || self.eat(KwTrue) || self.eat(KwFalse) {
        } else if self.at_ident("Some") && self.nth_is(1, LParen) {
            self.bump();
            self.bump();
            self.parse_pattern();
            self.expect(RParen, "`)` in `Some(...)` pattern");
        } else {
            self.parse_path();
        }
        self.builder.finish_node();
    }

    fn parse_field_init_list(&mut self) {
        self.builder.start_node(FieldInitList.into());
        while self.current().is_some() && !self.at(RBrace) {
            self.builder.start_node(FieldInit.into());
            self.expect_ident("field name");
            if self.eat(Colon) {
                self.parse_expr(true);
            }
            self.builder.finish_node();
            if !self.eat(Comma) {
                break;
            }
        }
        self.builder.finish_node();
    }

    fn parse_arg_list(&mut self) {
        self.builder.start_node(ArgList.into());
        while self.current().is_some() && !self.at(RParen) {
            self.parse_expr(true);
            if !self.eat(Comma) {
                break;
            }
        }
        self.builder.finish_node();
    }
}
