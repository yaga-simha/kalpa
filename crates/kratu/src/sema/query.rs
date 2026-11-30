//! Fluent `query(...)` / `messages<M>()` chain validation and `fsm` transition checking.
//!
//! # Intent
//! Make Kratu's declarative ECS queries and state machines statically safe—preventing runtime
//! Bevy query borrow panics, parallel data races, oversized `ChunkView` bitmasks, and broken
//! chain pipelines at compile time.
//!
//! # How It Delivers
//! Every ECS iteration is modeled as a linear fluent pipeline:
//!
//! ```text
//! query(e: Entity, p: &mut Pos, v: &Vel)    <─ Source: declares column bindings & borrows
//!   .with<Active>().changed<Vel>()          <─ Filter clause (archetype filters / .entity / .named)
//!   .filter(|c| c.v.x > 0.0)                <─ Tap clause (.filter / .probe)
//!   .update(|c| { c.p.x += c.v.x; });       <─ Sink clause (.update / .for_each / .count / .any / ...)
//! ```
//!
//! `check_chain_expr` and `check_fsm` enforce five core invariants:
//! 1. **Clause ordering (`E0207`):** Filters (`with`, `without`, `changed`, `added`, `entity`,
//!    `named`) precede row taps (`filter`, `probe`), which precede **one** terminal sink.
//! 2. **Aliasing & disjointness (`E0201`):** No conflicting `&`/`&mut` on the same component
//!    inside one `query(...)`, and nested queries inside a closure must target `.entity(id)`
//!    read-only and disjoint from all enclosing `&mut` columns.
//! 3. **Read-only enforcement (`E0302`):** `ChildOf`, Kratu `relation`s, and read-only host
//!    components (`GlobalTransform`) cannot be queried `&mut`.
//! 4. **Parallelism safety (`E0202`):** `@par` systems cannot run `.reduce`, `.send`, `messages<M>()`,
//!    or mutate `&mut` resources inside parallel loops.
//! 5. **63-column ABI cap (`E0203`):** `ChunkCallbackFn` returns a `u64` dirty mask (`0..=62` for
//!    data columns; bit `63` is `CHUNK_STOP` for `.any()`).
//!
//! # Constraints & Order of Operations
//! - Source columns are parsed and validated before any `.filter(...)` or sink closure runs so
//!   cursor scopes (`QueryScope`) know every `c.<col>` binding and mutability flag.
//! - `.named(...)` implicitly adds an `EntityName` column (counting toward the 63-column ABI cap
//!   unless already present in `query(...)`).
//! - `fsm` headers desugar into a single query with column `0` = `&mut FsmEnum` and
//!   `allow_implicit_entity = true`.
//!
//! # Outcomes
//! Validates all fluent chains and FSM transitions before `mir::lower` builds `MirQueryChain`.
//!
//! # Example
//! ```text
//! // Invalid: missing `.entity(id)` + conflicting `&mut Pos` inside an outer `&mut Pos` query:
//! // query(p: &mut Pos).for_each(|row| { query(p2: &Pos).count(); }); // -> E0201
//! ```

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::SemaCtx;
use super::SemaTy;
use super::check::{BodyChecker, OptColInfo, check_sys_params};
use super::cst::{expr_children, expr_children_after_lparen, first_ident, token_span};
use crate::mir::types::{MirField, MirType};
use crate::syntax::{
    SyntaxKind, SyntaxNode, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

/// Parsed closure parameter mode for query chains and `fsm` transitions.
#[derive(Clone, Debug)]
pub(super) enum ClosureBinding {
    Empty,
    Cursor(String),
    Tuple(Vec<Option<(String, Range<usize>)>>, Range<usize>),
}

enum ParsedClosureParam {
    Ident(String),
    Tuple(Vec<(String, Range<usize>)>, Range<usize>),
}

fn parse_tuple_param_elems(tp: &SyntaxNode) -> Vec<(String, Range<usize>)> {
    tokens_non_trivia(tp)
        .into_iter()
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .map(|t| (t.text().to_owned(), token_span(&t)))
        .collect()
}

fn parse_closure_params(cl: &SyntaxNode) -> Vec<ParsedClosureParam> {
    let mut params = Vec::new();
    let mut in_pipes = false;
    for elem in cl.children_with_tokens() {
        match elem {
            rowan::NodeOrToken::Token(t) => {
                if t.kind() == SyntaxKind::Pipe {
                    if in_pipes {
                        break;
                    }
                    in_pipes = true;
                } else if in_pipes && t.kind() == SyntaxKind::Ident {
                    params.push(ParsedClosureParam::Ident(t.text().to_owned()));
                }
            }
            rowan::NodeOrToken::Node(n)
                if in_pipes && n.kind() == SyntaxKind::ClosureTupleParam =>
            {
                params.push(ParsedClosureParam::Tuple(
                    parse_tuple_param_elems(&n),
                    span_of(&n),
                ));
            }
            _ => {}
        }
    }
    params
}

fn tuple_binding_from_elems(
    elems: Vec<(String, Range<usize>)>,
    sp: Range<usize>,
) -> ClosureBinding {
    let mapped = elems
        .into_iter()
        .map(|(n, s)| if n == "_" { None } else { Some((n, s)) })
        .collect();
    ClosureBinding::Tuple(mapped, sp)
}

fn extract_single_closure_binding(ctx: &mut SemaCtx<'_>, cl: &SyntaxNode) -> ClosureBinding {
    if has_token(cl, SyntaxKind::OrOr) {
        return ClosureBinding::Empty;
    }
    let params = parse_closure_params(cl);
    if params.len() == 1 {
        match params.into_iter().next() {
            Some(ParsedClosureParam::Ident(name)) => ClosureBinding::Cursor(name),
            Some(ParsedClosureParam::Tuple(elems, sp)) => tuple_binding_from_elems(elems, sp),
            None => ClosureBinding::Empty,
        }
    } else {
        ctx.err(
            "E0102",
            span_of(cl),
            format!("expected 1 closure parameter, found {}", params.len()),
            "invalid closure parameter count",
        );
        ClosureBinding::Empty
    }
}

fn extract_reduce_closure_bindings(
    ctx: &mut SemaCtx<'_>,
    cl: &SyntaxNode,
) -> (String, ClosureBinding) {
    if has_token(cl, SyntaxKind::OrOr) {
        ctx.err(
            "E0102",
            span_of(cl),
            "`.reduce(...)` closure requires 2 parameters `|acc, item|`",
            "expected 2 closure parameters",
        );
        return ("acc".into(), ClosureBinding::Empty);
    }
    let params = parse_closure_params(cl);
    if params.len() != 2 {
        ctx.err(
            "E0102",
            span_of(cl),
            format!(
                "`.reduce(...)` closure requires 2 parameters `|acc, item|`, found {}",
                params.len()
            ),
            "expected 2 closure parameters",
        );
    }
    let mut it = params.into_iter();
    let acc = match it.next() {
        Some(ParsedClosureParam::Ident(name)) => name,
        Some(ParsedClosureParam::Tuple(_, sp)) => {
            ctx.err(
                "E0102",
                sp,
                "`.reduce(...)` accumulator parameter cannot be a tuple pattern",
                "expected identifier",
            );
            "acc".into()
        }
        None => "acc".into(),
    };
    let elem = match it.next() {
        Some(ParsedClosureParam::Ident(name)) => ClosureBinding::Cursor(name),
        Some(ParsedClosureParam::Tuple(elems, sp)) => tuple_binding_from_elems(elems, sp),
        None => ClosureBinding::Empty,
    };
    if acc != "_"
        && let ClosureBinding::Tuple(ref elems, _) = elem
    {
        for (name, sp) in elems.iter().flatten() {
            if name == &acc {
                ctx.err(
                    "E0102",
                    sp.clone(),
                    format!("duplicate binding `{name}` in `.reduce` closure parameters"),
                    "duplicate closure parameter",
                );
            }
        }
    }
    (acc, elem)
}

fn extract_fsm_when_binding(tr: &SyntaxNode) -> ClosureBinding {
    if has_token(tr, SyntaxKind::OrOr) {
        return ClosureBinding::Empty;
    }
    if let Some(tp) = first_child(tr, SyntaxKind::ClosureTupleParam) {
        return tuple_binding_from_elems(parse_tuple_param_elems(&tp), span_of(&tp));
    }
    let tr_toks = tokens_non_trivia(tr);
    let cursor = tr_toks
        .iter()
        .position(|t| t.kind() == SyntaxKind::Pipe)
        .and_then(|pos| tr_toks.get(pos + 1))
        .filter(|t| t.kind() == SyntaxKind::Ident)
        .map_or_else(|| "c".to_owned(), |id| id.text().to_owned());
    ClosureBinding::Cursor(cursor)
}

/// One typed column binding inside an active `query(...)` or `messages<M>()` chain.
#[derive(Clone, Debug)]
pub(super) struct QueryTermInfo {
    /// Cursor field binding name (e.g. `"pos"` in `pos: &mut Pos`).
    pub(super) binding: String,
    /// Canonical component or message name (or `"Entity"`).
    pub(super) comp_name: String,
    /// `true` for `&mut T` or `?&mut T`.
    pub(super) mutable: bool,
    /// `true` for `?&T` or `?&mut T`.
    pub(super) optional: bool,
    /// `true` for `e: Entity`.
    pub(super) is_entity: bool,
    /// Component struct/enum type (or `MirType::Entity`).
    pub(super) ty: MirType,
}

/// Active closure cursor scope pushed while checking query/message sinks or `fsm` transitions.
#[derive(Clone, Debug)]
pub(super) struct QueryScope {
    /// `true` for `messages<M>()`, `false` for `query(...)` and `fsm`.
    pub(super) is_message: bool,
    /// Closure parameter name (e.g. `"c"` in `.update(|c| ...)`).
    pub(super) cursor_name: String,
    /// Lexical `vars` scope depth of the closure frame (`let` bindings deeper than this shadow `cursor_name`).
    pub(super) var_scope_depth: usize,
    /// `true` inside `fsm` transitions where `c.entity` is implicitly bound by `for entity`.
    pub(super) allow_implicit_entity: bool,
    /// Typed column bindings accessible via `<cursor>.<binding>`.
    pub(super) terms: Vec<QueryTermInfo>,
    /// Message type name when `is_message == true`.
    pub(super) msg_name: String,
    /// Message struct fields when `is_message == true`.
    pub(super) msg_fields: Vec<MirField>,
    /// Positive archetype `.with<T>()` / required component filters on this query scope.
    pub(super) with_filters: HashSet<String>,
    /// Negative archetype `.without<T>()` filters on this query scope.
    pub(super) without_filters: HashSet<String>,
}

/// Monotonic clause ordering enforced across a fluent query/message chain (`E0207`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ChainStep {
    /// Archetype/entity filters: `.with`, `.without`, `.changed`, `.added`, `.entity`, `.related_from`, `.children_of`, `.named`.
    Filter,
    /// Per-row taps: `.filter(|c| ...)`, `.probe("...")`.
    Tap,
    /// Terminal sink: `.update`, `.for_each`, `.spawn`, `.despawn`, `.trigger`, `.send`, `.reduce`, `.count`, `.any`.
    Sink,
}

/// Shared source metadata passed into chain closure/sink validators.
struct ChainSource<'a> {
    is_message: bool,
    terms: &'a [QueryTermInfo],
    msg_name: &'a str,
    msg_fields: &'a [MirField],
    with_filters: HashSet<String>,
    without_filters: HashSet<String>,
}

impl ChainSource<'_> {
    /// Materializes a [`QueryScope`] bound to closure parameter `cursor_name`.
    fn to_scope(&self, cursor_name: String) -> QueryScope {
        QueryScope {
            is_message: self.is_message,
            cursor_name,
            var_scope_depth: 0,
            allow_implicit_entity: false,
            terms: self.terms.to_vec(),
            msg_name: self.msg_name.to_owned(),
            msg_fields: self.msg_fields.to_vec(),
            with_filters: self.with_filters.clone(),
            without_filters: self.without_filters.clone(),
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
    let fuel_limit = ctx
        .sys_fuel_limits
        .get(&fsm_name)
        .copied()
        .unwrap_or(65_536);
    let res_params = check_sys_params(
        ctx,
        first_child(node, SyntaxKind::SysParamList)
            .as_ref()
            .or(Some(node)),
    );
    let mut bc = BodyChecker::new(ctx, false, false, res_params, MirType::Unit);
    bc.fuel_limit = fuel_limit;

    let mut q_terms = vec![QueryTermInfo {
        binding: "__fsm_state".into(),
        comp_name: fsm_name.clone(),
        mutable: true,
        optional: false,
        is_entity: false,
        ty: fsm_info.enum_ty.clone(),
    }];
    if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
        let (_, mut extra) = bc.build_query_terms(&qs, Some((&fsm_name, span_of(node))));
        q_terms.append(&mut extra);
    }

    let make_scope = |cursor_name: String, terms: &[QueryTermInfo]| QueryScope {
        is_message: false,
        cursor_name,
        var_scope_depth: 0,
        allow_implicit_entity: true,
        terms: terms.to_vec(),
        msg_name: String::new(),
        msg_fields: Vec::new(),
        with_filters: HashSet::new(),
        without_filters: HashSet::new(),
    };

    for sv in children_of(node, SyntaxKind::StateVariant) {
        let mut seen_hooks: HashMap<&'static str, Range<usize>> = HashMap::new();
        for hook in children_of(&sv, SyntaxKind::FsmHook) {
            let Some(hook_tok) = tokens_non_trivia(&hook)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
            else {
                continue;
            };
            let hook_kind = match hook_tok.text() {
                "on_enter" => "on_enter",
                "tick" => "tick",
                "on_exit" => "on_exit",
                _ => continue,
            };
            let hsp = token_span(&hook_tok);
            if let Some(prev_sp) = seen_hooks.get(hook_kind) {
                bc.ctx.err_with_secondary(
                    "E0303",
                    hsp,
                    format!("duplicate `{hook_kind}` hook in `fsm` state variant"),
                    "duplicate hook",
                    (prev_sp.clone(), "first defined here"),
                    Some("merge both clauses into a single hook block"),
                );
            } else {
                seen_hooks.insert(hook_kind, hsp);
            }
            if let Some(cl) = first_child(&hook, SyntaxKind::Closure) {
                let hook_binding = if !has_token(&cl, SyntaxKind::Pipe) {
                    ClosureBinding::Empty
                } else {
                    extract_single_closure_binding(bc.ctx, &cl)
                };
                let cl_cursor = match &hook_binding {
                    ClosureBinding::Cursor(c) => c.clone(),
                    _ => String::new(),
                };
                bc.with_bound_query_scope(
                    make_scope(cl_cursor, &q_terms),
                    1,
                    &hook_binding,
                    |bc| {
                        bc.check_closure_body(&cl, Some(&MirType::Unit));
                    },
                );
            }
        }
    }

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
        let when_binding = extract_fsm_when_binding(&tr);

        if let Some(when_expr) = expr_children(&tr).into_iter().next() {
            let cursor = match &when_binding {
                ClosureBinding::Cursor(c) => c.clone(),
                _ => String::new(),
            };
            bc.with_bound_query_scope(make_scope(cursor, &q_terms), 1, &when_binding, |bc| {
                bc.with_closure_ctrl_flow(Some("`fsm` `when` guard"), |bc| {
                    bc.require_bool(&when_expr, "`fsm` `when` condition");
                });
            });
        }
        if let Some(cl) = first_child(&tr, SyntaxKind::Closure) {
            let do_binding = extract_single_closure_binding(bc.ctx, &cl);
            let cl_cursor = match &do_binding {
                ClosureBinding::Cursor(c) => c.clone(),
                _ => String::new(),
            };
            bc.with_bound_query_scope(make_scope(cl_cursor, &q_terms), 1, &do_binding, |bc| {
                bc.check_closure_body(&cl, None);
            });
        }
    }
    bc.finalize_int_vars();
    for m in &bc.sent_msgs {
        if bc.read_msgs.contains(m) {
            let msg = format!("fsm `{fsm_name}` cannot both send and read `message {m}`");
            let help = "split producer and consumer into separate systems in a `chain`";
            bc.ctx.err_help(
                "E0201",
                span_of(node),
                msg,
                "send + read conflict on same message",
                help,
            );
        }
    }
}

impl BodyChecker<'_, '_> {
    /// Pushes `scope` and binds destructured closure tuple parameters (if any) before running `f`.
    pub(super) fn with_bound_query_scope<R>(
        &mut self,
        mut scope: QueryScope,
        term_offset: usize,
        binding: &ClosureBinding,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let scope_depth = self.query_scopes.len();
        self.push_scope();
        scope.var_scope_depth = self.var_scope_marks.len().saturating_sub(1);
        self.query_scopes.push(scope);
        if let ClosureBinding::Tuple(elems, sp) = binding {
            let visible_terms = self.query_scopes[scope_depth].terms[term_offset..].to_vec();
            let cursor_name = self.query_scopes[scope_depth].cursor_name.clone();
            if elems.is_empty() {
                self.ctx.err(
                    "E0102",
                    sp.clone(),
                    format!(
                        "empty tuple destructuring `|()|` is invalid; expected {} query term(s)",
                        visible_terms.len()
                    ),
                    "empty tuple closure parameter",
                );
            } else if elems.len() != visible_terms.len() {
                self.ctx.err(
                    "E0102",
                    sp.clone(),
                    format!(
                        "closure destructures {} element(s), but query has {} term(s)",
                        elems.len(),
                        visible_terms.len()
                    ),
                    "closure arity mismatch",
                );
            }
            let mut seen = HashSet::new();
            for (idx, opt_bind) in elems.iter().enumerate() {
                let Some((name, bsp)) = opt_bind else {
                    continue;
                };
                if !seen.insert(name.clone()) {
                    self.ctx.err(
                        "E0102",
                        bsp.clone(),
                        format!("duplicate binding `{name}` in destructured closure"),
                        "duplicate closure parameter",
                    );
                    continue;
                }
                if let Some(term) = visible_terms.get(idx) {
                    let term_idx = term_offset + idx;
                    if term.is_entity {
                        self.insert_var_query(
                            name.clone(),
                            MirType::Entity,
                            false,
                            bsp.clone(),
                            true,
                            None,
                            Some((scope_depth, term_idx)),
                        );
                    } else if term.optional {
                        let opt_info = OptColInfo {
                            mutable: term.mutable,
                            inner_ty: term.ty.clone(),
                            scope_depth,
                            cursor_name: cursor_name.clone(),
                            binding_name: term.binding.clone(),
                        };
                        self.insert_var_query(
                            name.clone(),
                            MirType::Option(Box::new(term.ty.clone())),
                            term.mutable,
                            bsp.clone(),
                            true,
                            Some(opt_info),
                            Some((scope_depth, term_idx)),
                        );
                    } else {
                        self.insert_var_query(
                            name.clone(),
                            term.ty.clone(),
                            term.mutable,
                            bsp.clone(),
                            true,
                            None,
                            Some((scope_depth, term_idx)),
                        );
                    }
                }
            }
        }
        let res = f(self);
        self.pop_scope();
        self.query_scopes.pop();
        res
    }

    /// Evaluates a `Closure` or `MatchArm` body (either a `{ ... }` block or single expression).
    pub(super) fn check_closure_body(
        &mut self,
        cl: &SyntaxNode,
        expected: Option<&MirType>,
    ) -> SemaTy {
        if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            self.check_block(&blk, expected)
        } else if let Some(ex) = expr_children(cl).first() {
            self.check_expr_ref(ex, expected)
        } else {
            SemaTy::unit()
        }
    }

    /// Emits `E0202` when a `@par` system attempts a sequential-only operation (`messages<M>()`, `.send`, `.reduce`).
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
        implicit_comp: Option<(&str, Range<usize>)>,
    ) -> (Vec<String>, Vec<QueryTermInfo>) {
        let (mut terms, mut bindings) = (Vec::new(), Vec::new());
        let (mut seen_comp, mut seen_bindings) = (
            HashMap::<String, (bool, Range<usize>)>::new(),
            HashSet::new(),
        );
        if let Some((comp, sp)) = implicit_comp {
            seen_comp.insert(comp.to_owned(), (true, sp));
        }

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
                has_token(&qt, SyntaxKind::Question) || has_token(&qt, SyntaxKind::Lt),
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
            if mutable && (cinfo.readonly || cinfo.immutable) {
                let (msg, help) = if cinfo.immutable {
                    (
                        format!("cannot mutably query `@immutable` component `{cname}`"),
                        "change `&mut` to `&` (`@immutable` components can only be replaced via `insert` or stripped via `remove`)",
                    )
                } else {
                    (
                        format!("cannot mutably query read-only component or relation `{cname}`"),
                        "change `&mut` to `&` (mutate relations via `add_relation`/`remove_relation`)",
                    )
                };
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
            let ty = self
                .ctx
                .fsms
                .get(&cname)
                .map_or_else(|| cinfo.to_struct_type(), |f| f.enum_ty.clone());
            terms.push(QueryTermInfo {
                binding: bname,
                comp_name: cname,
                mutable,
                optional,
                is_entity: false,
                ty,
            });
        }
        (bindings, terms)
    }

    /// Type-checks a complete `query(...)`, `single(...)`, or `messages<M>()` fluent chain expression.
    pub(super) fn check_chain_expr(
        &mut self,
        node: &SyntaxNode,
        expected: Option<&MirType>,
    ) -> SemaTy {
        let is_single = first_child(node, SyntaxKind::SingleSrc).is_some();
        self.forbid_in_pure_fn(
            if is_single {
                "single(...)"
            } else {
                "query/messages chain"
            },
            span_of(node),
        );
        let (mut is_message, mut msg_name, mut msg_fields, mut terms) =
            (false, String::new(), Vec::new(), Vec::new());

        if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
            (_, terms) = self.build_query_terms(&qs, None);
        } else if let Some(ss) = first_child(node, SyntaxKind::SingleSrc) {
            (_, terms) = self.build_query_terms(&ss, None);
            for t in &terms {
                if t.mutable {
                    self.ctx.err_help(
                        "E0302",
                        span_of(&ss),
                        format!(
                            "cannot use `&mut` on `{}` inside `single(...)`",
                            t.comp_name
                        ),
                        "`single(...)` only supports read-only `&T`, `Option<&T>`, and `Entity`",
                        "change `&mut` to `&` or use `query(...).update(...)` for mutation",
                    );
                }
            }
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
        if !is_single && ops.is_empty() {
            self.ctx.err(
                "E0207",
                span_of(node),
                "fluent chain has no terminal sink",
                "missing terminal sink (e.g. `.update(...)`, `.for_each(...)`, `.count()`)",
            );
            return SemaTy::Error;
        }

        let (mut step, mut has_entity_target, mut has_rel_target, mut has_named, mut sink_ret) =
            (ChainStep::Filter, false, false, false, SemaTy::unit());
        let mut extra_access_comps: Vec<String> = Vec::new();
        let mut with_filters: HashSet<String> = terms
            .iter()
            .filter(|t| !t.is_entity && !t.optional)
            .map(|t| t.comp_name.clone())
            .collect();
        let mut without_filters: HashSet<String> = HashSet::new();
        for op in &ops {
            let op_toks = tokens_non_trivia(op);
            let op_name = op_toks.first().map_or("", |t| t.text());
            if let Some(p) = first_child(op, SyntaxKind::Path) {
                let cname = path_text(&p);
                match op_name {
                    "with" | "changed" | "added" => {
                        with_filters.insert(cname);
                    }
                    "without" => {
                        without_filters.insert(cname);
                    }
                    _ => {}
                }
            } else if op_name == "named" {
                with_filters.insert("EntityName".to_owned());
            }
        }
        let chain_will_par = !is_single
            && self.has_par_attr
            && !is_message
            && !ops.iter().any(|op| {
                tokens_non_trivia(op)
                    .first()
                    .is_some_and(|t| t.text() == "entity")
            })
            && ops.iter().any(|op| {
                tokens_non_trivia(op)
                    .first()
                    .is_some_and(|t| matches!(t.text(), "update" | "count" | "any"))
            });
        let chain_src = ChainSource {
            is_message,
            terms: &terms,
            msg_name: &msg_name,
            msg_fields: &msg_fields,
            with_filters: with_filters.clone(),
            without_filters: without_filters.clone(),
        };

        for op in &ops {
            let op_name = tokens_non_trivia(op)
                .first()
                .map_or("", |t| t.text())
                .to_owned();
            if is_single
                && matches!(
                    op_name.as_str(),
                    "entity"
                        | "related_from"
                        | "children_of"
                        | "count"
                        | "any"
                        | "update"
                        | "for_each"
                        | "reduce"
                        | "trigger"
                        | "send"
                        | "spawn"
                        | "despawn"
                )
            {
                self.ctx.err_help(
                    "E0207",
                    span_of(op),
                    format!("cannot chain `.{op_name}(...)` onto `single(...)`"),
                    "`single(...)` has no sink or `.entity(...)` stage",
                    "`single(...)` returns `Option<...>` directly; chain only filters like `.with<T>()`, `.without<T>()`, `.named(...)`, `.filter(...)`",
                );
                continue;
            }
            match op_name.as_str() {
                "with" | "without" | "changed" | "added" => {
                    if step > ChainStep::Filter {
                        let msg = format!(
                            "filter `.{op_name}` cannot appear after row taps or terminal sink"
                        );
                        self.ctx
                            .err("E0207", span_of(op), msg, "out-of-order fluent chain stage");
                    }
                    if let Some(p) = first_child(op, SyntaxKind::Path) {
                        let cname = path_text(&p);
                        if self.ctx.require_component(
                            &cname,
                            span_of(&p),
                            &format!("in `.{op_name}<...>()`"),
                        ) && matches!(op_name.as_str(), "changed" | "added")
                        {
                            extra_access_comps.push(cname);
                        }
                    }
                }
                "entity" => {
                    if step > ChainStep::Filter {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            "`.entity(...)` cannot appear after row taps or terminal sink",
                            "out-of-order fluent chain stage",
                        );
                    }
                    if has_rel_target {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            "`.entity(...)` cannot be combined with `.related_from` or `.children_of`",
                            "conflicting source-refinement filter",
                        );
                    }
                    has_entity_target = true;
                    if let Some(ex) = expr_children(op).first() {
                        self.require_entity(ex, "`.entity(...)` argument must be `Entity`");
                    }
                }
                "related_from" | "children_of" => {
                    if step > ChainStep::Filter {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            format!(
                                "filter `.{op_name}` cannot appear after row taps or terminal sink"
                            ),
                            "out-of-order fluent chain stage",
                        );
                    }
                    if is_message {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            format!("`.{op_name}(...)` is not valid on `messages<M>()`"),
                            "relation filter not valid on messages",
                        );
                    }
                    if has_entity_target || has_rel_target {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            format!(
                                "`.{op_name}(...)` cannot be combined with `.entity(...)` or another relation target filter"
                            ),
                            "conflicting source-refinement filter",
                        );
                    }
                    has_rel_target = true;
                    if op_name == "related_from" {
                        if let Some(p) = first_child(op, SyntaxKind::Path) {
                            let rname = path_text(&p);
                            if self
                                .ctx
                                .components
                                .get(&rname)
                                .is_some_and(|c| c.is_relation || rname == "ChildOf")
                            {
                                self.ctx.used_items.insert(rname);
                            } else {
                                self.ctx.err(
                                    "E0101",
                                    span_of(&p),
                                    format!("unknown relation `{rname}` in `.related_from<...>()`"),
                                    "expected declared `relation` or `ChildOf`",
                                );
                            }
                        } else {
                            self.ctx.err(
                                "E0102",
                                span_of(op),
                                "`.related_from<Rel>(entity)` requires a relation type parameter",
                                "missing `<Rel>` type argument",
                            );
                        }
                    } else {
                        self.ctx.used_items.insert("ChildOf".to_owned());
                    }
                    if let Some(ex) = expr_children_after_lparen(op).first() {
                        self.require_entity(
                            ex,
                            &format!("`.{op_name}(...)` target argument must be `Entity`"),
                        );
                    } else {
                        self.ctx.err(
                            "E0102",
                            span_of(op),
                            format!("`.{op_name}(...)` requires an `Entity` target argument"),
                            "missing `Entity` argument",
                        );
                    }
                }
                "named" => {
                    has_named = true;
                    if self.ctx.components.contains_key("EntityName") {
                        self.ctx.used_items.insert("EntityName".into());
                        extra_access_comps.push("EntityName".into());
                    } else {
                        self.ctx.err(
                            "E0101",
                            span_of(op),
                            "`.named(...)` requires `extern component EntityName;`",
                            "missing `EntityName` declaration",
                        );
                    }
                    if let Some(ex) = expr_children(op).first() {
                        let raw = self.check_expr_ref(ex, Some(&MirType::InlineStr(64)));
                        let nty = self.resolve_if_int_var(raw);
                        if let Some(k) = nty.as_known()
                            && !matches!(k, MirType::InlineStr(_))
                        {
                            self.ctx.err(
                                "E0102",
                                ex.span(),
                                format!(
                                    "`.named(...)` expects string argument, found `{}`",
                                    k.canonical_name()
                                ),
                                "expected string",
                            );
                        }
                    }
                }
                "filter" | "probe" => {
                    if step == ChainStep::Sink {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            format!("`.{op_name}(...)` cannot appear after a terminal sink"),
                            "out-of-order stage",
                        );
                    }
                    step = ChainStep::Tap;
                    if op_name == "filter"
                        && let Some(cl) = first_child(op, SyntaxKind::Closure)
                    {
                        let prev_par = self.in_par_chain;
                        if chain_will_par {
                            self.in_par_chain = true;
                        }
                        self.check_chain_closure(
                            &cl,
                            &chain_src,
                            Some(&MirType::Bool),
                            true,
                            Some("`.filter(...)` closure"),
                        );
                        self.in_par_chain = prev_par;
                    }
                }
                _ => {
                    if step == ChainStep::Sink {
                        self.ctx.err(
                            "E0207",
                            span_of(op),
                            "chained multiple terminal sinks on one query",
                            "only one terminal sink is allowed",
                        );
                    }
                    step = ChainStep::Sink;
                    sink_ret = self.check_chain_sink(op, &op_name, &chain_src, expected);
                }
            }
        }

        if !is_single && step < ChainStep::Sink {
            self.ctx.err(
                "E0207",
                span_of(node),
                "fluent chain is missing a terminal sink",
                "add `.update(...)`, `.for_each(...)`, `.count()`, etc.",
            );
        }

        if is_single {
            if !self.query_scopes.is_empty() {
                self.ctx.err_help(
                    "E0201",
                    span_of(node),
                    "`single(...)` cannot be nested inside an enclosing `query` or `fsm` closure",
                    "nested `single(...)` conflicts with outer query iteration",
                    "hoist `let Some(...) = single(...) else { ... };` before the outer `query(...)`",
                );
            }
            if terms.is_empty() {
                return SemaTy::Error;
            }
            let term_tys: Vec<MirType> = terms
                .iter()
                .map(|t| {
                    if t.optional {
                        MirType::Option(Box::new(t.ty.clone()))
                    } else {
                        t.ty.clone()
                    }
                })
                .collect();
            let inner_ty = if term_tys.len() == 1 {
                term_tys.into_iter().next().unwrap_or(MirType::Unit)
            } else {
                MirType::Tuple(term_tys)
            };
            sink_ret = SemaTy::Known(MirType::Option(Box::new(inner_ty)));
        }

        // Disjoint nested `.entity(id)` check: inner queries must target one entity read-only
        // and either avoid outer `&mut` columns OR prove static archetype disjointness via
        // complementary `With<X>` / `Without<X>` filters (`E0201`).
        if !is_single && !self.query_scopes.is_empty() {
            if !has_entity_target {
                self.ctx.err(
                    "E0201",
                    span_of(node),
                    "nested queries inside a query closure must use `.entity(id)`",
                    "missing `.entity(...)` on nested query",
                );
            }
            let conflicts_with_outer = |cname: &str| {
                self.query_scopes.iter().any(|outer| {
                    let outer_mutates = outer
                        .terms
                        .iter()
                        .any(|ot| ot.mutable && ot.comp_name == cname);
                    if !outer_mutates {
                        return false;
                    }
                    let disjoint = outer
                        .with_filters
                        .iter()
                        .any(|x| without_filters.contains(x))
                        || with_filters
                            .iter()
                            .any(|x| outer.without_filters.contains(x));
                    !disjoint
                })
            };
            for t in &terms {
                if !t.is_entity && t.mutable {
                    let msg = format!(
                        "nested `.entity(id)` query cannot mutably borrow `&mut {}`",
                        t.comp_name
                    );
                    let help = "keep nested `.entity(id)` read-only and disjoint from outer `&mut` columns";
                    self.ctx
                        .err_help("E0201", span_of(node), msg, "nested mutable borrow", help);
                } else if !t.is_entity && conflicts_with_outer(&t.comp_name) {
                    let msg = format!(
                        "nested `.entity(id)` query conflicts with enclosing `&mut {}`",
                        t.comp_name
                    );
                    let help = "keep nested `.entity(id)` read-only and prove disjointness via complementary `.with<X>()` / `.without<X>()` filters";
                    self.ctx
                        .err_help("E0201", span_of(node), msg, "nested borrow conflict", help);
                }
            }
            for cname in &extra_access_comps {
                if conflicts_with_outer(cname) {
                    let msg = format!(
                        "nested `.entity(id)` query conflicts with enclosing `&mut {cname}`"
                    );
                    let help = "keep nested `.entity(id)` read-only and prove disjointness via complementary `.with<X>()` / `.without<X>()` filters";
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

    /// Type-checks a terminal fluent-chain sink and returns its result type (`usize`, `bool`, or accumulator `T`).
    fn check_chain_sink(
        &mut self,
        op: &SyntaxNode,
        op_name: &str,
        src: &ChainSource<'_>,
        expected: Option<&MirType>,
    ) -> SemaTy {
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
            "update" | "for_each" => {
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    self.check_chain_closure(&cl, src, Some(&MirType::Unit), false, None);
                }
                SemaTy::Known(MirType::Usize)
            }
            "trigger" => {
                self.has_entity_cmds = true;
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    let raw = self.check_chain_closure(
                        &cl,
                        src,
                        None,
                        false,
                        Some("`.trigger(...)` closure"),
                    );
                    let ev_ty = self.resolve_if_int_var(raw);
                    if let Some(MirType::Struct { name, .. }) = ev_ty.as_known() {
                        if !self.ctx.events.contains_key(name) {
                            self.ctx.err(
                                "E0102",
                                span_of(&cl),
                                format!(
                                    "`.trigger(...)` requires a declared `event`, found `{name}`"
                                ),
                                "expected `event` value",
                            );
                        }
                    } else if let Some(k) = ev_ty.as_known() {
                        self.ctx.err(
                            "E0102",
                            span_of(&cl),
                            format!(
                                "`.trigger(...)` requires a declared `event`, found `{}`",
                                k.canonical_name()
                            ),
                            "expected `event` value",
                        );
                    }
                }
                SemaTy::Known(MirType::Usize)
            }
            "spawn" => {
                self.has_entity_cmds = true;
                let binding = if has_token(op, SyntaxKind::OrOr) {
                    ClosureBinding::Empty
                } else if let Some(tp) = first_child(op, SyntaxKind::ClosureTupleParam) {
                    tuple_binding_from_elems(parse_tuple_param_elems(&tp), span_of(&tp))
                } else {
                    let cursor = tokens_non_trivia(op)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident && t.text() != "spawn")
                        .map_or_else(|| "c".into(), |t| t.text().to_owned());
                    ClosureBinding::Cursor(cursor)
                };
                let cursor_name = match &binding {
                    ClosureBinding::Cursor(c) => c.clone(),
                    _ => String::new(),
                };
                self.with_bound_query_scope(src.to_scope(cursor_name), 0, &binding, |bc| {
                    bc.with_closure_ctrl_flow(Some("`.spawn(...)` closure"), |bc| {
                        if let Some(sb) = first_child(op, SyntaxKind::SpawnBody) {
                            bc.check_spawn_body(&sb);
                        }
                    });
                });
                SemaTy::Known(MirType::Usize)
            }
            "despawn" => {
                self.has_entity_cmds = true;
                SemaTy::Known(MirType::Usize)
            }
            "send" => {
                self.forbid_par(
                    span_of(op),
                    "`@par` system cannot emit `.send(...)`",
                    "buffered message emission conflicts with `@par`",
                );
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    let raw = self.check_chain_closure(
                        &cl,
                        src,
                        None,
                        false,
                        Some("`.send(...)` closure"),
                    );
                    let msg_ty = self.resolve_if_int_var(raw);
                    if let Some(MirType::Struct { name, .. }) = msg_ty.as_known()
                        && self.ctx.messages.contains_key(name)
                    {
                        self.sent_msgs.insert(name.clone());
                    } else if let Some(k) = msg_ty.as_known() {
                        self.ctx.err(
                            "E0102",
                            span_of(&cl),
                            format!(
                                "`.send(...)` requires a declared `message`, found `{}`",
                                k.canonical_name()
                            ),
                            "expected `message` value",
                        );
                    }
                }
                SemaTy::Known(MirType::Usize)
            }
            "reduce" => {
                self.forbid_par(
                    span_of(op),
                    "`@par` cannot be used on sequential `.reduce(...)`",
                    "reduce is sequential",
                );
                let init_sema = expr_children(op)
                    .first()
                    .map_or(SemaTy::Error, |e| self.check_expr_ref(e, expected));
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    let (acc, elem_binding) = extract_reduce_closure_bindings(self.ctx, &cl);
                    let item_cursor = match &elem_binding {
                        ClosureBinding::Cursor(c) => c.clone(),
                        _ => String::new(),
                    };
                    self.with_bound_query_scope(
                        src.to_scope(item_cursor),
                        0,
                        &elem_binding,
                        |bc| {
                            bc.with_closure_ctrl_flow(Some("`.reduce(...)` closure"), |bc| {
                                bc.insert_var_sema(
                                    acc,
                                    init_sema.clone(),
                                    false,
                                    span_of(&cl),
                                    true,
                                    None,
                                );
                                let step_hint = bc.refresh_known(&init_sema);
                                let step_ty = bc.check_closure_body(&cl, step_hint.as_ref());
                                bc.expect_ty(
                                    &step_ty,
                                    &init_sema,
                                    span_of(&cl),
                                    "`.reduce` step type does not match accumulator",
                                    "type mismatch",
                                );
                            });
                        },
                    );
                }
                self.refresh_sema_ty(&init_sema)
            }
            "count" => SemaTy::Known(MirType::Usize),
            "any" => {
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    self.check_chain_closure(
                        &cl,
                        src,
                        Some(&MirType::Bool),
                        true,
                        Some("`.any(...)` closure"),
                    );
                }
                SemaTy::Known(MirType::Bool)
            }
            _ => SemaTy::Error,
        };

        self.in_par_chain = prev_par;
        ret
    }

    /// Binds the closure's cursor or destructured parameters and type-checks its body (enforcing `bool` when `require_bool`).
    fn check_chain_closure(
        &mut self,
        cl: &SyntaxNode,
        src: &ChainSource<'_>,
        expected: Option<&MirType>,
        require_bool: bool,
        return_forbid_ctx: Option<&'static str>,
    ) -> SemaTy {
        let binding = extract_single_closure_binding(self.ctx, cl);
        let cursor = match &binding {
            ClosureBinding::Cursor(c) => c.clone(),
            _ => String::new(),
        };
        self.with_bound_query_scope(src.to_scope(cursor), 0, &binding, |bc| {
            bc.with_closure_ctrl_flow(return_forbid_ctx, |bc| {
                let ret = bc.check_closure_body(cl, expected);
                if require_bool {
                    let checked = bc.resolve_if_int_var(ret);
                    if let Some(k) = checked.as_known()
                        && *k != MirType::Bool
                    {
                        let msg = format!(
                            "predicate closure must return `bool`, found `{}`",
                            k.canonical_name()
                        );
                        bc.ctx.err("E0102", span_of(cl), msg, "expected `bool`");
                    }
                    checked
                } else {
                    ret
                }
            })
        })
    }
}
