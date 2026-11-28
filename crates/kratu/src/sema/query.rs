//! Fluent `query(...)` / `messages<M>()` chain validation and `fsm` transition checking.
//!
//! Kratu models every ECS iteration as a single linear fluent chain:
//!
//! ```text
//! query(e: Entity, p: &mut Pos, v: &Vel)    <─ Source: declares column bindings & borrows
//!   .with<Active>().changed<Vel>()          <─ Filter stage (archetype filters / .entity / .named)
//!   .filter(|c| c.v.x > 0.0)                <─ Tap stage (.filter / .probe)
//!   .update(|c| { c.p.x += c.v.x; });       <─ Sink stage (.update / .for_each / .count / .any / ...)
//! ```
//!
//! This module enforces the static ECS safety invariants on those chains:
//! 1. **Stage ordering (`E0207`):** Filters precede row taps, which precede **one** terminal sink.
//! 2. **Aliasing & disjointness (`E0201`):** No conflicting `&`/`&mut` inside one `query(...)`,
//!    and nested queries inside a closure must target `.entity(id)` read-only and disjoint from
//!    all enclosing `&mut` columns.
//! 3. **Read-only enforcement (`E0302`):** `ChildOf`, Kratu `relation`s, and read-only host
//!    components (`GlobalTransform`) cannot be queried `&mut`.
//! 4. **Parallelism safety (`E0202`):** `@par` systems cannot run `.reduce`, `.send`, `messages<M>()`,
//!    or mutate `&mut` resources inside parallel loops.
//! 5. **63-column ABI cap (`E0203`):** `ChunkCallbackFn` returns a `u64` dirty mask (`0..=62` for
//!    data columns; bit `63` is `CHUNK_STOP` for `.any()`).

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::SemaCtx;
use super::check::{BodyChecker, check_sys_params};
use super::cst::{expr_children, first_ident, token_span};
use crate::mir::types::{MirField, MirType};
use crate::syntax::{
    SyntaxKind, SyntaxNode, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

/// One typed column binding inside an active `query(...)` or `messages<M>()` chain.
#[derive(Clone, Debug)]
pub(super) struct QueryTermInfo {
    pub(super) binding: String,
    pub(super) comp_name: String,
    pub(super) mutable: bool,
    pub(super) optional: bool,
    pub(super) is_entity: bool,
    pub(super) ty: MirType,
}

/// Active closure cursor scope pushed while checking query/message sinks or `fsm` transitions.
#[derive(Clone, Debug)]
pub(super) struct QueryScope {
    pub(super) is_message: bool,
    pub(super) cursor_name: String,
    /// `true` inside `fsm` transitions where `c.entity` is implicitly bound by `for entity`.
    pub(super) allow_implicit_entity: bool,
    pub(super) terms: Vec<QueryTermInfo>,
    pub(super) msg_name: String,
    pub(super) msg_fields: Vec<MirField>,
}

/// Monotonic stage progression enforced across a fluent query/message chain (`E0207`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ChainStage {
    Filter,
    Tap,
    Sink,
}

/// Shared source metadata passed into chain closure/sink validators.
struct ChainSource<'a> {
    is_message: bool,
    terms: &'a [QueryTermInfo],
    msg_name: &'a str,
    msg_fields: &'a [MirField],
}

impl ChainSource<'_> {
    fn to_scope(&self, cursor_name: String) -> QueryScope {
        QueryScope {
            is_message: self.is_message,
            cursor_name,
            allow_implicit_entity: false,
            terms: self.terms.to_vec(),
            msg_name: self.msg_name.to_owned(),
            msg_fields: self.msg_fields.to_vec(),
        }
    }
}

/// Type-checks an `fsm Name for entity [query(...)] { ... }` declaration.
///
/// Desugars the FSM header into a query whose first column is the implicit `&mut Name` state enum
/// (`__fsm_state`), then validates every `transition From -> To when ... [do |c| ...];` clause.
pub(super) fn check_fsm(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let Some(tok) = first_ident(node) else { return };
    let fsm_name = tok.text().to_owned();
    let Some(fsm_info) = ctx.fsms.get(&fsm_name).cloned() else {
        return;
    };
    let valid_vars: HashSet<&str> = fsm_info.variants.iter().map(|(v, _)| v.as_str()).collect();
    let res_params = check_sys_params(
        ctx,
        first_child(node, SyntaxKind::SysParamList)
            .as_ref()
            .or(Some(node)),
    );
    let mut bc = BodyChecker::new(ctx, false, false, res_params, MirType::Unit);

    let mut q_terms = vec![QueryTermInfo {
        binding: "__fsm_state".into(),
        comp_name: fsm_name.clone(),
        mutable: true,
        optional: false,
        is_entity: false,
        ty: fsm_info.enum_ty.clone(),
    }];
    if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
        let (_, mut extra) = bc.build_query_terms(&qs);
        q_terms.append(&mut extra);
    }

    let make_scope = |cursor_name: String, terms: &[QueryTermInfo]| QueryScope {
        is_message: false,
        cursor_name,
        allow_implicit_entity: true,
        terms: terms.to_vec(),
        msg_name: String::new(),
        msg_fields: Vec::new(),
    };

    for tr in children_of(node, SyntaxKind::FsmTransition) {
        let tr_toks = tokens_non_trivia(&tr);
        if let (Some(from_t), Some(to_t)) = (tr_toks.get(1), tr_toks.get(3)) {
            for var_tok in [from_t, to_t] {
                if !valid_vars.contains(var_tok.text()) {
                    let msg = format!(
                        "unknown state `{}` in `fsm {fsm_name}` transition",
                        var_tok.text()
                    );
                    bc.ctx
                        .err("E0108", token_span(var_tok), msg, "undeclared variant");
                }
            }
        }
        let cursor = tr_toks
            .iter()
            .position(|t| t.kind() == SyntaxKind::Pipe)
            .and_then(|pos| tr_toks.get(pos + 1))
            .map_or_else(|| "c".to_owned(), |id| id.text().to_owned());

        if let Some(when_expr) = expr_children(&tr).into_iter().next() {
            bc.with_query_scope(make_scope(cursor, &q_terms), |bc| {
                bc.require_bool(&when_expr, "`fsm` `when` condition");
            });
        }
        if let Some(cl) = first_child(&tr, SyntaxKind::Closure) {
            let cl_cursor =
                first_ident(&cl).map_or_else(|| "c".to_owned(), |t| t.text().to_owned());
            bc.with_query_scope(make_scope(cl_cursor, &q_terms), |bc| {
                bc.check_closure_body(&cl, &MirType::Unit);
            });
        }
    }
}

impl BodyChecker<'_, '_> {
    /// Pushes `scope` and a fresh lexical frame, executes `f`, and pops both cleanly.
    pub(super) fn with_query_scope<R>(
        &mut self,
        scope: QueryScope,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.query_scopes.push(scope);
        self.push_scope();
        let res = f(self);
        self.pop_scope();
        self.query_scopes.pop();
        res
    }

    /// Evaluates a `Closure` or `MatchArm` body (either a `{ ... }` block or single expression).
    pub(super) fn check_closure_body(&mut self, cl: &SyntaxNode, expected: &MirType) -> MirType {
        if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            self.check_block(&blk, expected)
        } else if let Some(ex) = expr_children(cl).first() {
            self.check_expr_ref(ex, expected)
        } else {
            MirType::Unit
        }
    }

    fn forbid_par(&mut self, span: Range<usize>, msg: &str, label: &str) {
        if self.has_par_attr {
            self.ctx.err("E0202", span, msg, label);
        }
    }

    /// Resolves `query(e: Entity, p: &mut Pos, opt: ?&Vel)` into typed [`QueryTermInfo`] entries,
    /// checking duplicate bindings (`E0201`), read-only components (`E0302`), and borrow conflicts (`E0201`).
    pub(super) fn build_query_terms(
        &mut self,
        qs: &SyntaxNode,
    ) -> (Vec<String>, Vec<QueryTermInfo>) {
        let (mut terms, mut bindings) = (Vec::new(), Vec::new());
        let (mut seen_comp, mut seen_bindings) = (
            HashMap::<String, (bool, Range<usize>)>::new(),
            HashSet::new(),
        );

        for qt in children_of(qs, SyntaxKind::QueryTerm) {
            let toks = tokens_non_trivia(&qt);
            let bname = toks
                .first()
                .map_or_else(String::new, |t| t.text().to_owned());
            if !seen_bindings.insert(bname.clone()) {
                self.ctx.err(
                    "E0201",
                    span_of(&qt),
                    format!("duplicate binding `{bname}` in `query(...)`"),
                    "duplicate binding",
                );
            }
            bindings.push(bname.clone());

            if first_child(&qt, SyntaxKind::Path).is_none()
                && toks.iter().any(|t| t.text() == "Entity")
            {
                terms.push(QueryTermInfo {
                    binding: bname,
                    comp_name: "Entity".into(),
                    mutable: false,
                    optional: false,
                    is_entity: true,
                    ty: MirType::Entity,
                });
                continue;
            }
            let Some(p) = first_child(&qt, SyntaxKind::Path) else {
                continue;
            };
            let cname = path_text(&p);
            let (mutable, optional, sp) = (
                has_token(&qt, SyntaxKind::KwMut),
                has_token(&qt, SyntaxKind::Question),
                span_of(&qt),
            );

            let Some(cinfo) = self.ctx.components.get(&cname).cloned() else {
                self.ctx.err(
                    "E0101",
                    span_of(&p),
                    format!("unknown component `{cname}` in `query(...)`"),
                    "undeclared component",
                );
                continue;
            };
            self.ctx.used_items.insert(cname.clone());
            if mutable && cinfo.readonly {
                let msg = format!("cannot mutably query read-only component or relation `{cname}`");
                let help =
                    "change `&mut` to `&` (mutate relations via `add_relation`/`remove_relation`)";
                self.ctx.err_help(
                    "E0302",
                    sp.clone(),
                    msg,
                    "immutable component/relation",
                    help,
                );
            }
            if let Some((prev_mut, prev_sp)) = seen_comp.get(&cname) {
                if *prev_mut || mutable {
                    let msg = format!("conflicting borrow of `{cname}` in same `query(...)`");
                    self.ctx.err_with_secondary(
                        "E0201",
                        sp.clone(),
                        msg,
                        "conflicts with earlier term",
                        (prev_sp.clone(), "earlier term declared here"),
                        None,
                    );
                }
            } else {
                seen_comp.insert(cname.clone(), (mutable, sp));
            }
            terms.push(QueryTermInfo {
                binding: bname,
                comp_name: cname,
                mutable,
                optional,
                is_entity: false,
                ty: cinfo.to_struct_type(),
            });
        }
        (bindings, terms)
    }

    /// Type-checks a complete `query(...)` or `messages<M>()` fluent chain expression.
    pub(super) fn check_chain_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        self.forbid_in_pure_fn("query/messages chain", span_of(node));
        let (mut is_message, mut msg_name, mut msg_fields, mut terms) =
            (false, String::new(), Vec::new(), Vec::new());

        if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
            (_, terms) = self.build_query_terms(&qs);
        } else if let Some(ms) = first_child(node, SyntaxKind::MsgSrc) {
            is_message = true;
            if let Some(p) = first_child(&ms, SyntaxKind::Path) {
                msg_name = path_text(&p);
                if let Some(minfo) = self.ctx.messages.get(&msg_name).cloned() {
                    self.ctx.used_items.insert(msg_name.clone());
                    self.read_msgs.insert(msg_name.clone());
                    msg_fields = minfo.fields.clone();
                    terms.push(QueryTermInfo {
                        binding: String::new(),
                        comp_name: msg_name.clone(),
                        mutable: false,
                        optional: false,
                        is_entity: false,
                        ty: minfo.to_struct_type(),
                    });
                } else {
                    self.ctx.err_unknown(span_of(&p), "message", &msg_name);
                }
            }
        }

        let ops = children_of(node, SyntaxKind::ChainOp);
        if ops.is_empty() {
            self.ctx.err(
                "E0207",
                span_of(node),
                "fluent chain has no terminal sink",
                "missing terminal sink (e.g. `.update(...)`, `.for_each(...)`, `.count()`)",
            );
            return MirType::Unit;
        }

        let (mut stage, mut has_entity_target, mut has_named, mut sink_ret) =
            (ChainStage::Filter, false, false, MirType::Unit);
        let enclosing_muts: HashSet<String> = self
            .query_scopes
            .iter()
            .flat_map(|q| {
                q.terms
                    .iter()
                    .filter(|t| t.mutable)
                    .map(|t| t.comp_name.clone())
            })
            .collect();
        let chain_src = ChainSource {
            is_message,
            terms: &terms,
            msg_name: &msg_name,
            msg_fields: &msg_fields,
        };

        for op in &ops {
            let op_name = tokens_non_trivia(op)
                .first()
                .map_or("", |t| t.text())
                .to_owned();
            match op_name.as_str() {
                "with" | "without" | "changed" | "added" => {
                    if stage > ChainStage::Filter {
                        let msg = format!(
                            "filter `.{op_name}` cannot appear after row taps or terminal sink"
                        );
                        self.ctx
                            .err("E0207", span_of(op), msg, "out-of-order fluent chain stage");
                    }
                    if let Some(p) = first_child(op, SyntaxKind::Path) {
                        self.ctx.require_component(
                            &path_text(&p),
                            span_of(&p),
                            &format!("in `.{op_name}<...>()`"),
                        );
                    }
                }
                "entity" => {
                    has_entity_target = true;
                    if let Some(ex) = expr_children(op).first() {
                        self.require_entity(ex, "`.entity(...)` argument must be `Entity`");
                    }
                }
                "named" => {
                    has_named = true;
                    if self.ctx.components.contains_key("EntityName") {
                        self.ctx.used_items.insert("EntityName".into());
                    } else {
                        self.ctx.err(
                            "E0101",
                            span_of(op),
                            "`.named(...)` requires `extern component EntityName;`",
                            "missing `EntityName` declaration",
                        );
                    }
                    if let Some(ex) = expr_children(op).first() {
                        self.check_expr_ref(ex, &MirType::InlineStr(64));
                    }
                }
                "filter" | "probe" => {
                    if stage == ChainStage::Sink {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            format!("`.{op_name}(...)` cannot appear after a terminal sink"),
                            "out-of-order stage",
                        );
                    }
                    stage = ChainStage::Tap;
                    if op_name == "filter"
                        && let Some(cl) = first_child(op, SyntaxKind::Closure)
                    {
                        self.check_chain_closure(&cl, &chain_src, &MirType::Bool, true);
                    }
                }
                _ => {
                    if stage == ChainStage::Sink {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            "chained multiple terminal sinks on one query",
                            "only one terminal sink is allowed",
                        );
                    }
                    stage = ChainStage::Sink;
                    sink_ret = self.check_chain_sink(op, &op_name, &chain_src, expected);
                }
            }
        }

        if stage < ChainStage::Sink {
            self.ctx.err(
                "E0207",
                span_of(node),
                "fluent chain is missing a terminal sink",
                "add `.update(...)`, `.for_each(...)`, `.count()`, etc.",
            );
        }

        // Disjoint nested `.entity(id)` check: inner queries must target one entity read-only
        // and never overlap any outer `&mut` column (`E0201`).
        if !self.query_scopes.is_empty() {
            if !has_entity_target {
                self.ctx.err(
                    "E0201",
                    span_of(node),
                    "nested queries inside a query closure must use `.entity(id)`",
                    "missing `.entity(...)` on nested query",
                );
            }
            for t in &terms {
                if !t.is_entity && (t.mutable || enclosing_muts.contains(&t.comp_name)) {
                    let msg = format!(
                        "nested `.entity(id)` query conflicts with enclosing `&mut {}`",
                        t.comp_name
                    );
                    let help = "keep nested `.entity(id)` read-only and disjoint from outer `&mut` columns";
                    self.ctx
                        .err_help("E0201", span_of(node), msg, "nested borrow conflict", help);
                }
            }
        }

        // Enforce 63-column `ChunkView` ABI cap (bits `0..=62` dirty mask; bit `63` = `CHUNK_STOP`).
        let extra_cols = ops
            .iter()
            .filter(|op| {
                matches!(
                    tokens_non_trivia(op).first().map(|t| t.text()),
                    Some("changed" | "added")
                )
            })
            .count()
            + usize::from(has_named && !terms.iter().any(|t| t.comp_name == "EntityName"));
        let data_cols = terms.iter().filter(|t| !t.is_entity).count() + extra_cols;
        if data_cols > 63 {
            let msg = format!("query accesses {data_cols} columns (> 63 ABI limit)");
            let help = "split query or group cold fields into a companion component";
            self.ctx.err_help(
                "E0203",
                span_of(node),
                msg,
                "exceeds 63-column ChunkView bitmask limit",
                help,
            );
        }

        sink_ret
    }

    fn check_chain_sink(
        &mut self,
        op: &SyntaxNode,
        op_name: &str,
        src: &ChainSource<'_>,
        expected: &MirType,
    ) -> MirType {
        let prev_par = self.in_par_chain;
        if self.has_par_attr && matches!(op_name, "update" | "count" | "any") {
            self.in_par_chain = true;
        }
        if src.is_message {
            self.forbid_par(
                span_of(op),
                "`@par` cannot be used with `messages<M>()` chains",
                "message chains are sequential",
            );
        }

        let ret = match op_name {
            "update" | "for_each" | "trigger" => {
                if op_name == "trigger" {
                    self.has_entity_cmds = true;
                }
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    self.check_chain_closure(&cl, src, &MirType::Unit, false);
                }
                MirType::Usize
            }
            "spawn" => {
                self.has_entity_cmds = true;
                let cursor = tokens_non_trivia(op)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident && t.text() != "spawn")
                    .map_or_else(|| "c".into(), |t| t.text().to_owned());
                self.with_query_scope(src.to_scope(cursor), |bc| {
                    if let Some(sb) = first_child(op, SyntaxKind::SpawnBody) {
                        bc.check_spawn_body(&sb);
                    }
                });
                MirType::Usize
            }
            "despawn" => {
                self.has_entity_cmds = true;
                MirType::Usize
            }
            "send" => {
                self.forbid_par(
                    span_of(op),
                    "`@par` system cannot emit `.send(...)`",
                    "buffered message emission conflicts with `@par`",
                );
                if let Some(cl) = first_child(op, SyntaxKind::Closure)
                    && let MirType::Struct { name, .. } =
                        self.check_chain_closure(&cl, src, &MirType::Unit, false)
                {
                    self.sent_msgs.insert(name);
                }
                MirType::Usize
            }
            "reduce" => {
                self.forbid_par(
                    span_of(op),
                    "`@par` cannot be used on sequential `.reduce(...)`",
                    "reduce is sequential",
                );
                let init_ty = expr_children(op)
                    .first()
                    .map_or(MirType::Unit, |e| self.check_expr_ref(e, expected));
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    let params: Vec<String> = tokens_non_trivia(&cl)
                        .into_iter()
                        .skip(1)
                        .take_while(|t| t.kind() != SyntaxKind::Pipe)
                        .filter(|t| t.kind() == SyntaxKind::Ident)
                        .map(|t| t.text().to_owned())
                        .collect();
                    let acc = params.first().cloned().unwrap_or_else(|| "acc".into());
                    let item = params.get(1).cloned().unwrap_or_else(|| "c".into());
                    self.with_query_scope(src.to_scope(item), |bc| {
                        bc.insert_var(acc, init_ty.clone(), false, span_of(&cl), true, None);
                        let step_ty = bc.check_closure_body(&cl, &init_ty);
                        if step_ty != init_ty && step_ty != MirType::Unit {
                            bc.ctx.err(
                                "E0102",
                                span_of(&cl),
                                "`.reduce` step type does not match accumulator",
                                "type mismatch",
                            );
                        }
                    });
                }
                init_ty
            }
            "count" => MirType::Usize,
            "any" => {
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    self.check_chain_closure(&cl, src, &MirType::Bool, true);
                }
                MirType::Bool
            }
            _ => MirType::Unit,
        };

        self.in_par_chain = prev_par;
        ret
    }

    fn check_chain_closure(
        &mut self,
        cl: &SyntaxNode,
        src: &ChainSource<'_>,
        expected: &MirType,
        require_bool: bool,
    ) -> MirType {
        let cursor = first_ident(cl).map_or_else(|| "c".into(), |t| t.text().to_owned());
        self.with_query_scope(src.to_scope(cursor), |bc| {
            let ret = bc.check_closure_body(cl, expected);
            if require_bool && ret != MirType::Bool {
                let msg = format!(
                    "predicate closure must return `bool`, found `{}`",
                    ret.canonical_name()
                );
                bc.ctx.err("E0102", span_of(cl), msg, "expected `bool`");
            }
            ret
        })
    }
}
