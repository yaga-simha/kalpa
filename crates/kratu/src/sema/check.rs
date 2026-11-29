//! Pass 4 body checker: `fn`, `sys`, `on`, `schedule`, lexical scopes, statements, and `spawn`.
//!
//! # Intent
//! Validate every executable body and schedule block in a Kratu module—checking lexical scopes,
//! statement effects, resource borrows, observer/event arities, and schedule anchors—while
//! populating `SemaCtx` side-tables for single-pass MIR lowering.
//!
//! # How It Delivers
//! Together with `expr.rs` (expressions & l-values) and `query.rs` (fluent chains & `fsm`
//! transitions), this module drives Pass 4 via [`BodyChecker`]:
//! - **Pure helper isolation (`E0204`):** `fn` bodies set `in_pure_fn = true`, forbidding ECS
//!   queries, `in_state`, and deferred commands (`spawn`/`insert`/`remove`/`despawn`/`trigger`/`send`).
//! - **Resource borrow safety (`E0302` / `E0201`):** `check_sys_params` checks `&Res`/`&mut Res`
//!   headers against `HostTypeSchema::readonly` and rejects overlapping mutable borrows.
//! - **Message causality (`E0201`):** `sent_msgs` vs `read_msgs` ensures one `sys` never both
//!   produces and consumes the same `message M` (avoiding same-frame ordering ambiguity).
//! - **Event & observer parity (`E0403`):** Global `event` takes 1-arg `trigger(E)` and `on E(ev)`;
//!   targeted `entity event` requires 2-arg `trigger(target, E)` and `on E(ev, target: Entity)`.
//! - **Schedule & `once` placement (`E0208`):** `once` / `once(pre)` anchors sit directly inside
//!   a schedule block, never inside a `chain` or with mid-schedule ordering modifiers.
//!
//! # Constraints & Order of Operations
//! - Runs after Pass 1–3, so all top-level types, constants, helper signatures, and acyclic
//!   helper-call guarantees are already settled.
//! - Lexical scopes push on block/loop/closure entry and pop on exit (`pop_scope` emits `W0102`
//!   for unread locals unless prefixed with `_`).
//!
//! # Outcomes
//! Emits exact `E0101`–`E0403` / `W0102`–`W0103` diagnostics and records `res_access_indices`
//! and `expr_types` on `SemaCtx`.
//!
//! # Example
//! ```text
//! // `check_sys` catches producer + consumer conflict on the same message:
//! // sys bad { send(Ping { x: 1 }); let _n = messages<Ping>().count(); }  // -> E0201
//! ```

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::builtins::{VALID_SCHEDULES, is_loggable_type};
use super::cst::{
    ExprRef, expr_children, expr_children_after_lparen, find_field, first_ident, has_attr,
    is_expr_kind, key_of, last_ident, non_trivia_tokens, nth_expr_child, paths_before_lparen,
    token_span, two_expr_children, unescape_str,
};
use super::query::{QueryScope, check_fsm};
use super::{RepeatCountEval, SemaCtx, SemaTy};
use crate::mir::types::{MirField, MirType};
use crate::syntax::{
    SyntaxKind, SyntaxNode, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

/// Lexical variable binding tracked inside [`BodyChecker::vars`].
#[derive(Clone, Debug)]
pub(super) struct VarInfo {
    /// Resolved static type of the binding.
    pub(super) ty: MirType,
    /// `true` for `let mut` or `if let Some(x)` over a `?&mut T` optional query column.
    pub(super) mutable: bool,
    /// Tracks whether any expression read or assigned this binding (gates `W0102`).
    pub(super) used: bool,
    /// Source span of the variable declaration (used for `W0102` diagnostics).
    pub(super) decl_span: Range<usize>,
    /// `true` for function/loop parameters (exempt from unused-local `W0102` noise).
    pub(super) is_param: bool,
    /// Present when introduced by `if let Some(x) = c.opt_col` (optional query column alias),
    /// enabling direct write-through when the column was queried `?&mut T`.
    pub(super) opt_col: Option<OptColInfo>,
}

/// Optional query column alias metadata (`?&T` or `?&mut T`).
#[derive(Clone, Debug)]
pub(super) struct OptColInfo {
    /// `true` if the underlying query term is `?&mut T`.
    pub(super) mutable: bool,
    /// Unwrapped component type `T`.
    pub(super) inner_ty: MirType,
    /// Enclosing query cursor identifier (e.g. `c`).
    pub(super) cursor_name: String,
    /// Query column binding identifier (e.g. `opt`).
    pub(super) binding_name: String,
}

/// Per-body semantic checker state shared across `check.rs`, `expr.rs`, and `query.rs`.
pub(super) struct BodyChecker<'a, 'b> {
    pub(super) ctx: &'a mut SemaCtx<'b>,
    /// `true` inside pure helper `fn` bodies where ECS queries/commands are forbidden (`E0204`).
    pub(super) in_pure_fn: bool,
    /// `true` when the enclosing `sys` carries `@par`.
    pub(super) has_par_attr: bool,
    /// Explicit header resource parameters: `(binding_name, resource_name, is_mut, decl_span)`.
    pub(super) res_params: Vec<(String, String, bool, Range<usize>)>,
    /// Stack of lexical local-variable scopes (innermost last); popping emits `W0102`.
    pub(super) vars: Vec<HashMap<String, VarInfo>>,
    /// Stack of active fluent `query(...)` / `messages<M>()` / `fsm` cursor scopes.
    pub(super) query_scopes: Vec<QueryScope>,
    /// Bound observer payload `(name, struct_ty)` inside `on Event(ev) { ... }`.
    pub(super) event_payload: Option<(String, MirType)>,
    /// Bound observer target entity name inside `on add<C>(e)`, `on remove<C>(e)`, or `entity event`.
    pub(super) event_target: Option<String>,
    /// Nesting depth of bounded `for` loops (gates `break`/`continue` and `W0103` `spawn`-in-loop).
    pub(super) loop_depth: u32,
    /// Expected return type of the enclosing `fn` (`MirType::Unit` for `sys`/`on`/`fsm`).
    pub(super) expected_ret: MirType,
    /// Messages emitted via `send(...)`/`.send(...)` in this system (for `E0201` send+read check).
    pub(super) sent_msgs: HashSet<String>,
    /// Messages consumed via `messages<M>()` in this system (for `E0201` send+read check).
    pub(super) read_msgs: HashSet<String>,
    /// `true` inside a `@par` parallel sink closure (forbids `&mut Res` writes via `E0202`).
    pub(super) in_par_chain: bool,
    /// Tracks whether this body emits deferred ECS commands (`spawn`/`insert`/`remove`/`despawn`/etc.).
    pub(super) has_entity_cmds: bool,
    /// Active `(cursor_name, binding_name)` pairs narrowed by `if let Some(...) = c.col`.
    pub(super) narrowed_opt_cols: Vec<(String, String)>,
}

/// Pass 4 entry point: type-checks all helper functions, systems, observers, FSMs, and schedules.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn check_bodies(ctx: &mut SemaCtx<'_>, root: &SyntaxNode) {
    for f in children_of(root, SyntaxKind::FnDecl) {
        check_fn(ctx, &f);
    }
    for s in children_of(root, SyntaxKind::SysDecl) {
        check_sys(ctx, &s);
    }
    for o in children_of(root, SyntaxKind::ObsDecl) {
        check_obs(ctx, &o);
    }
    for f in children_of(root, SyntaxKind::FsmDecl) {
        check_fsm(ctx, &f);
    }
    for sc in children_of(root, SyntaxKind::SchedDecl) {
        collect_schedule_set_names(ctx, &sc);
    }
    for sc in children_of(root, SyntaxKind::SchedDecl) {
        check_schedule(ctx, &sc);
    }
}

/// Pre-collects declared `set` and `chain` names across all `schedule` blocks for forward `before`/`after` validation.
fn collect_schedule_set_names(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    for ch in children_of(node, SyntaxKind::SchedNode) {
        let toks = tokens_non_trivia(&ch);
        if toks
            .first()
            .is_some_and(|t| matches!(t.text(), "set" | "chain"))
            && let Some(name_tok) = toks.get(1)
        {
            ctx.schedule_sets.insert(name_tok.text().to_owned());
        }
        collect_schedule_set_names(ctx, &ch);
    }
}

/// Type-checks a pure module-local helper `fn` body and validates its tail/return type (`E0102`).
fn check_fn(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let Some(tok) = first_ident(node) else {
        return;
    };
    let name = tok.text().to_owned();
    let Some(sig) = ctx.helper_fns.get(&name).cloned() else {
        return;
    };
    let mut bc = BodyChecker::new(ctx, true, false, Vec::new(), sig.ret.clone());
    bc.push_scope();
    for (pname, pty) in sig.params {
        bc.insert_var(pname, pty, false, span_of(node), true, None);
    }
    if let Some(blk) = first_child(node, SyntaxKind::Block) {
        let actual = bc.check_block(&blk, Some(&sig.ret));
        bc.expect_ty(
            &actual,
            &SemaTy::Known(sig.ret),
            span_of(&blk),
            &format!("mismatched return type in `fn {name}`"),
            "type mismatch",
        );
    }
    bc.pop_scope();
}

/// Type-checks a schedule-independent `sys` body and rejects same-message send+read (`E0201`).
fn check_sys(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let has_par = has_attr(node, "par");
    let res_params = check_sys_params(
        ctx,
        first_child(node, SyntaxKind::SysParamList)
            .as_ref()
            .or(Some(node)),
    );
    let mut bc = BodyChecker::new(ctx, false, has_par, res_params, MirType::Unit);
    bc.push_scope();
    if let Some(blk) = first_child(node, SyntaxKind::Block) {
        bc.check_block(&blk, Some(&MirType::Unit));
    }
    bc.pop_scope();
    // Sending and reading the same `message M` in one system creates an ambiguous same-frame
    // flush order (`E0201`); producers and consumers belong in separate systems in a `chain`.
    for m in &bc.sent_msgs {
        if bc.read_msgs.contains(m) {
            let msg = format!("system cannot both send and read `message {m}`");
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

/// Type-checks a lifecycle observer (`on add<C>` / `on remove<C>`) or event observer (`on E`).
fn check_obs(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let toks = tokens_non_trivia(node);
    let is_lifecycle = toks.get(1).is_some_and(|t| {
        matches!(t.text(), "add" | "remove")
            && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
    });
    let Some(p) = first_child(node, SyntaxKind::Path) else {
        return;
    };
    let target_name = path_text(&p);
    let (mut ev_bind, mut tgt_bind) = (None, None);

    if is_lifecycle {
        if ctx.components.contains_key(&target_name) {
            ctx.used_items.insert(target_name);
        } else {
            ctx.err(
                "E0101",
                span_of(&p),
                format!("unknown component `{target_name}` in lifecycle observer"),
                "undeclared component/tag",
            );
        }
        // First identifier after `>` inside `(entity, ...)` is the observed target entity.
        tgt_bind = toks
            .iter()
            .skip_while(|t| t.kind() != SyntaxKind::Gt)
            .skip(1)
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map(|t| t.text().to_owned());
    } else if let Some(ev) = ctx.events.get(&target_name).cloned() {
        ctx.used_items.insert(target_name.clone());
        let idents: Vec<String> = toks
            .iter()
            .skip_while(|t| t.kind() != SyntaxKind::LParen)
            .skip(1)
            .take_while(|t| t.kind() != SyntaxKind::Colon)
            .filter(|t| t.kind() == SyntaxKind::Ident)
            .map(|t| t.text().to_owned())
            .collect();
        let has_target = has_token(node, SyntaxKind::Colon)
            && toks.windows(3).any(|w| {
                w[0].kind() == SyntaxKind::Ident
                    && w[1].kind() == SyntaxKind::Colon
                    && w[2].text() == "Entity"
            });
        if ev.def.is_entity_event != has_target {
            let msg = if ev.def.is_entity_event {
                format!("`entity event {target_name}` observer must declare `(ev, target: Entity)`")
            } else {
                format!("global `event {target_name}` observer cannot declare `target: Entity`")
            };
            ctx.err(
                "E0403",
                span_of(node),
                msg,
                "observer/event target mismatch",
            );
        }
        if let Some(ev_name) = idents.first() {
            ev_bind = Some((ev_name.clone(), ev.to_struct_type()));
        }
        if has_target && idents.len() >= 2 {
            tgt_bind = Some(idents[1].clone());
        }
    } else {
        ctx.err(
            "E0101",
            span_of(&p),
            format!("unknown event `{target_name}` in `on` observer"),
            "undeclared event",
        );
    }

    let res_params = check_sys_params(
        ctx,
        first_child(node, SyntaxKind::SysParamList)
            .as_ref()
            .or(Some(node)),
    );
    if let (Some((ev_n, _)), Some(tgt_n)) = (&ev_bind, &tgt_bind)
        && ev_n == tgt_n
    {
        ctx.err(
            "E0303",
            span_of(node),
            format!("duplicate observer binding `{ev_n}`"),
            "duplicate parameter name",
        );
    }
    for (bname, _, _, bsp) in &res_params {
        if ev_bind.as_ref().is_some_and(|(n, _)| n == bname)
            || tgt_bind.as_deref() == Some(bname.as_str())
        {
            ctx.err(
                "E0303",
                bsp.clone(),
                format!("duplicate observer parameter `{bname}`"),
                "shadows observer binding",
            );
        }
    }
    let mut bc = BodyChecker::new(ctx, false, false, res_params, MirType::Unit);
    bc.event_payload = ev_bind;
    bc.event_target = tgt_bind;
    bc.push_scope();
    if let Some(blk) = first_child(node, SyntaxKind::Block) {
        bc.check_block(&blk, Some(&MirType::Unit));
    }
    bc.pop_scope();
}

/// Validates explicit `&Res` / `&mut Res` parameters in a `sys`, `on`, or `fsm` header.
///
/// Enforces read-only host resources (`E0302`, e.g. `FrameTime`, `InputSnapshot`) and rejects
/// conflicting borrows of the same resource in one header (`E0201` with secondary span).
pub(super) fn check_sys_params(
    ctx: &mut SemaCtx<'_>,
    list: Option<&SyntaxNode>,
) -> Vec<(String, String, bool, Range<usize>)> {
    let mut out = Vec::new();
    let Some(list) = list else { return out };
    let mut seen: HashMap<String, (bool, Range<usize>)> = HashMap::new();
    let mut seen_bindings: HashMap<String, Range<usize>> = HashMap::new();
    for (idx, sp_node) in children_of(list, SyntaxKind::SysParam)
        .into_iter()
        .enumerate()
    {
        let binding = tokens_non_trivia(&sp_node)
            .first()
            .map_or_else(String::new, |t| t.text().to_owned());
        let mutable = has_token(&sp_node, SyntaxKind::KwMut);
        let Some(p) = first_child(&sp_node, SyntaxKind::Path) else {
            continue;
        };
        let (res_name, sp) = (path_text(&p), span_of(&sp_node));
        if !binding.is_empty()
            && let Some(prev_sp) = seen_bindings.insert(binding.clone(), sp.clone())
        {
            ctx.err_with_secondary(
                "E0303",
                sp.clone(),
                format!("duplicate parameter binding `{binding}`"),
                "duplicate parameter name",
                (prev_sp, "earlier parameter declared here"),
                Some("give each resource parameter a distinct binding name"),
            );
        }
        if let Some(rinfo) = ctx.resources.get(&res_name).cloned() {
            ctx.used_items.insert(res_name.clone());
            if mutable && rinfo.readonly {
                ctx.err_help(
                    "E0302",
                    sp.clone(),
                    format!("cannot mutably borrow read-only resource `{res_name}`"),
                    "read-only host resource",
                    "change `&mut` to `&`",
                );
            }
            if let Some((prev_mut, prev_sp)) = seen.get(&res_name) {
                if *prev_mut || mutable {
                    ctx.err_with_secondary(
                        "E0201",
                        sp.clone(),
                        format!("conflicting resource borrow on `{res_name}`"),
                        "mutable borrow conflicts with earlier borrow",
                        (prev_sp.clone(), "earlier borrow declared here"),
                        Some("merge both parameters into a single `&mut` parameter"),
                    );
                }
            } else {
                seen.insert(res_name.clone(), (mutable, sp.clone()));
            }
        } else {
            ctx.err_unknown(span_of(&p), "resource", &res_name);
        }
        ctx.res_access_indices.insert(key_of(&sp_node), idx as u32);
        out.push((binding, res_name, mutable, sp));
    }
    out
}

/// Validates a decoupled `schedule <Sched> { set / chain / once / sys }` wiring block.
fn check_schedule(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    if let Some(sref) = first_child(node, SyntaxKind::SchedRef) {
        let kw = tokens_non_trivia(&sref)
            .first()
            .map_or_else(String::new, |t| t.text().to_owned());
        if matches!(kw.as_str(), "OnEnter" | "OnExit") {
            if let Some(p) = first_child(&sref, SyntaxKind::Path) {
                validate_state_variant_path(ctx, &path_text(&p), span_of(&p));
            } else {
                ctx.err(
                    "E0002",
                    span_of(&sref),
                    format!("`{kw}` requires `(State::Variant)`"),
                    "missing state variant",
                );
            }
        } else if !VALID_SCHEDULES.contains(&kw.as_str()) {
            ctx.err(
                "E0101",
                span_of(&sref),
                format!("unknown Bevy schedule `{kw}`"),
                "expected `Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`, `OnEnter(...)`, or `OnExit(...)`",
            );
        }
    }
    for m in children_of(node, SyntaxKind::SchedMod) {
        check_sched_mod(ctx, &m);
    }
    for ch in children_of(node, SyntaxKind::SchedNode) {
        check_sched_node(ctx, &ch, false);
    }
}

/// Validates a `before(...)`, `after(...)`, or `when in_state(...)` schedule modifier.
fn check_sched_mod(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let toks = tokens_non_trivia(node);
    let mod_kw = toks.first().map_or("", |t| t.text());
    match mod_kw {
        "when" => {
            if let Some(in_st) = first_child(node, SyntaxKind::InStateExpr) {
                if let Some(p) = first_child(&in_st, SyntaxKind::Path) {
                    validate_state_variant_path(ctx, &path_text(&p), span_of(&p));
                }
            } else {
                ctx.err(
                    "E0102",
                    span_of(node),
                    "`when` schedule modifier requires `in_state(State::Variant)`",
                    "expected `in_state(State::Variant)`",
                );
            }
        }
        "before" | "after" => {
            if let Some(p) = first_child(node, SyntaxKind::Path) {
                let target = path_text(&p);
                let imported = target
                    .rsplit_once("::")
                    .is_some_and(|(m, _)| ctx.imports.iter().any(|i| i == m));
                if ctx.extern_sets.contains(&target)
                    || ctx.extern_systems.contains(&target)
                    || ctx.fsms.contains_key(&target)
                {
                    ctx.used_items.insert(target);
                } else if !ctx.schedule_sets.contains(&target)
                    && !ctx.local_systems.contains_key(&target)
                    && !imported
                {
                    ctx.err(
                        "E0101",
                        span_of(&p),
                        format!("unknown set or system `{target}` in `{mod_kw}(...)`"),
                        "undeclared set or system",
                    );
                }
            }
        }
        _ => {}
    }
}

/// Recursively checks `set`, `chain`, `once`, and system entries inside a `schedule` block (`E0208` / `E0101`).
fn check_sched_node(ctx: &mut SemaCtx<'_>, node: &SyntaxNode, in_chain: bool) {
    let toks = tokens_non_trivia(node);
    let first = toks.first().map_or("", |t| t.text());
    if matches!(first, "set" | "chain") {
        if let Some(name_tok) = toks.get(1) {
            ctx.schedule_sets.insert(name_tok.text().to_owned());
        }
        for m in children_of(node, SyntaxKind::SchedMod) {
            check_sched_mod(ctx, &m);
        }
        for ch in children_of(node, SyntaxKind::SchedNode) {
            check_sched_node(ctx, &ch, in_chain || first == "chain");
        }
        return;
    }

    let mods = children_of(node, SyntaxKind::SchedMod);
    // `once` / `once(pre)` anchors execute strictly at `OncePre`/`OncePost` around a schedule,
    // so they cannot appear inside a `chain` or carry mid-schedule `before`/`after`/`when` mods.
    if has_token(node, SyntaxKind::KwOnce) && (in_chain || !mods.is_empty()) {
        ctx.err_help(
            "E0208",
            span_of(node),
            "`once` cannot be placed inside a `chain` or given mid-schedule `before`/`after`/`when` modifiers",
            "invalid `once` placement",
            "place `once name` or `once(pre) name` directly inside `schedule Sched { ... }`",
        );
    }
    for m in mods {
        check_sched_mod(ctx, &m);
    }
    if let Some(p) = first_child(node, SyntaxKind::Path) {
        let sys_name = path_text(&p);
        let imported = sys_name
            .rsplit_once("::")
            .is_some_and(|(m, _)| ctx.imports.iter().any(|i| i == m));
        if ctx.local_systems.contains_key(&sys_name) {
            ctx.scheduled_systems.insert(sys_name);
        } else if ctx.fsms.contains_key(&sys_name)
            || ctx.extern_systems.contains(&sys_name)
            || imported
        {
            ctx.used_items.insert(sys_name);
        } else {
            ctx.err(
                "E0101",
                span_of(&p),
                format!("unknown system `{sys_name}` in `schedule`"),
                "undeclared `sys`, `fsm`, or `extern sys`",
            );
        }
    }
}

/// Validates a `State::Variant` path against declared `state` / `substate` items (`E0101`).
pub(super) fn validate_state_variant_path(
    ctx: &mut SemaCtx<'_>,
    path: &str,
    sp: Range<usize>,
) -> Option<(String, u32)> {
    let Some((st_name, var_name)) = path.split_once("::") else {
        ctx.err(
            "E0101",
            sp,
            format!("expected `State::Variant`, found `{path}`"),
            "invalid state path",
        );
        return None;
    };
    let Some(st) = ctx.states.get(st_name) else {
        ctx.err(
            "E0101",
            sp,
            format!("unknown state `{st_name}`"),
            "undeclared `state` or `substate`",
        );
        return None;
    };
    ctx.used_items.insert(st_name.to_owned());
    if let Some(idx) = st.variants.iter().position(|v| v == var_name) {
        Some((st_name.to_owned(), idx as u32))
    } else {
        ctx.err(
            "E0101",
            sp,
            format!("unknown variant `{var_name}` on state `{st_name}`"),
            "undeclared variant",
        );
        None
    }
}

impl<'a, 'b> BodyChecker<'a, 'b> {
    /// Creates a fresh [`BodyChecker`] for a `fn`, `sys`, `on`, or `fsm` body.
    pub(super) fn new(
        ctx: &'a mut SemaCtx<'b>,
        in_pure_fn: bool,
        has_par_attr: bool,
        res_params: Vec<(String, String, bool, Range<usize>)>,
        expected_ret: MirType,
    ) -> Self {
        Self {
            ctx,
            in_pure_fn,
            has_par_attr,
            res_params,
            vars: Vec::new(),
            query_scopes: Vec::new(),
            event_payload: None,
            event_target: None,
            loop_depth: 0,
            expected_ret,
            sent_msgs: HashSet::new(),
            read_msgs: HashSet::new(),
            in_par_chain: false,
            has_entity_cmds: false,
            narrowed_opt_cols: Vec::new(),
        }
    }

    /// Opens a new innermost lexical variable scope.
    pub(super) fn push_scope(&mut self) {
        self.vars.push(HashMap::new());
    }

    /// Pops the innermost lexical scope, emitting `W0102` for non-`_` unread local bindings.
    pub(super) fn pop_scope(&mut self) {
        let Some(scope) = self.vars.pop() else { return };
        let mut unused: Vec<_> = scope
            .into_iter()
            .filter(|(k, v)| !v.used && !v.is_param && !k.starts_with('_'))
            .collect();
        unused.sort_by_key(|(_, v)| v.decl_span.start);
        for (name, info) in unused {
            self.ctx.warn(
                "W0102",
                info.decl_span,
                format!("unused local variable `{name}`"),
                "never read",
                "prefix with `_` or remove unused binding",
            );
        }
    }

    /// Binds a local variable, parameter, or optional-column alias in the current lexical scope.
    pub(super) fn insert_var(
        &mut self,
        name: String,
        ty: MirType,
        mutable: bool,
        decl_span: Range<usize>,
        is_param: bool,
        opt_col: Option<OptColInfo>,
    ) {
        if let Some(scope) = self.vars.last_mut() {
            scope.insert(
                name,
                VarInfo {
                    ty,
                    mutable,
                    used: false,
                    decl_span,
                    is_param,
                    opt_col,
                },
            );
        }
    }

    /// Resolves `name` from innermost to outermost lexical scope for read/write tracking.
    pub(super) fn lookup_var_mut(&mut self, name: &str) -> Option<&mut VarInfo> {
        self.vars.iter_mut().rev().find_map(|s| s.get_mut(name))
    }

    /// Evaluates `[elem; N]` repeat counts while treating any in-scope local, resource, observer,
    /// or query cursor binding as shadowing a module-level `const` of the same name.
    pub(super) fn eval_repeat_count(&mut self, ex: &ExprRef) -> RepeatCountEval {
        let (vars, ev_p, ev_t, res, qs) = (
            &self.vars,
            &self.event_payload,
            &self.event_target,
            &self.res_params,
            &self.query_scopes,
        );
        let is_local = |name: &str| {
            vars.iter().rev().any(|s| s.contains_key(name))
                || ev_p.as_ref().is_some_and(|(n, _)| n == name)
                || ev_t.as_deref() == Some(name)
                || res.iter().any(|(b, _, _, _)| b == name)
                || qs.iter().any(|q| q.cursor_name == name)
        };
        self.ctx.eval_repeat_count_expr(ex, &is_local)
    }

    /// Rejects ECS queries or deferred commands inside pure helper `fn` bodies (`E0204`).
    pub(super) fn forbid_in_pure_fn(&mut self, what: &str, sp: Range<usize>) {
        if self.in_pure_fn {
            self.ctx.err_help(
                "E0204",
                sp,
                format!("`{what}` is forbidden inside pure helper `fn`"),
                "ECS access inside `fn`",
                "move ECS queries and commands directly into `sys`/`on`/`fsm`",
            );
        }
    }

    /// Emits `E0102` when `actual` disagrees with `expected` (ignoring recovery `Error` and diverging `Never`).
    pub(super) fn expect_ty(
        &mut self,
        actual: &SemaTy,
        expected: &SemaTy,
        sp: Range<usize>,
        what: &str,
        label: &str,
    ) {
        if let (Some(a), Some(e)) = (actual.as_known(), expected.as_known())
            && a != e
        {
            self.ctx.err_mismatch(sp, what, e, a, label);
        }
    }

    /// Checks `ex` expecting `Entity`, emitting `E0102` on mismatch.
    pub(super) fn require_entity(&mut self, ex: &ExprRef, msg: &str) {
        let ty = self.check_expr_ref(ex, Some(&MirType::Entity));
        if let Some(k) = ty.as_known()
            && *k != MirType::Entity
        {
            self.ctx.err("E0102", ex.span(), msg, "expected `Entity`");
        }
    }

    /// Checks `ex` expecting `bool`, emitting `E0102` on mismatch.
    pub(super) fn require_bool(&mut self, ex: &ExprRef, what: &str) {
        let ty = self.check_expr_ref(ex, Some(&MirType::Bool));
        if let Some(k) = ty.as_known()
            && *k != MirType::Bool
        {
            let msg = format!("{what} must be `bool`, found `{}`", k.canonical_name());
            self.ctx.err("E0102", ex.span(), msg, "expected `bool`");
        }
    }

    /// Verifies that built-in tuple components (`EntityName`, `DespawnOnExit`) are declared via `extern`.
    fn require_extern_comp(&mut self, name: &str, sp: Range<usize>) {
        if self.ctx.components.contains_key(name) {
            self.ctx.used_items.insert(name.to_owned());
        } else {
            self.ctx.err(
                "E0101",
                sp,
                format!("`{name}` must be imported via `extern component {name};`"),
                format!("undeclared `{name}`"),
            );
        }
    }

    // --- Blocks, Statements & Component Initializers ---

    /// Type-checks a `{ stmt*; tail_expr? }` block in a fresh lexical scope.
    pub(super) fn check_block(&mut self, blk: &SyntaxNode, expected: Option<&MirType>) -> SemaTy {
        self.push_scope();
        let mut diverged = false;
        let mut tail_ty = SemaTy::unit();
        let children: Vec<SyntaxNode> = blk.children().collect();
        for (i, ch) in children.iter().enumerate() {
            if i + 1 == children.len() && is_expr_kind(ch.kind()) {
                tail_ty = self.check_expr_node(ch, expected);
                diverged = tail_ty.is_never();
            } else if self.check_stmt(ch).is_never() {
                diverged = true;
            }
        }
        if children.last().is_none_or(|c| !is_expr_kind(c.kind()))
            && let Some(ExprRef::Tok(t)) = expr_children(blk).last()
        {
            tail_ty = self.check_expr_token(t, expected);
            diverged = tail_ty.is_never();
        }
        if diverged
            && children.last().is_none_or(|c| !is_expr_kind(c.kind()))
            && expr_children(blk).is_empty()
        {
            tail_ty = SemaTy::Never;
        }
        self.pop_scope();
        self.ctx
            .expr_types
            .insert(key_of(blk), tail_ty.clone().into_mir());
        tail_ty
    }

    /// Type-checks one statement inside a block (commands, control flow, `let`, assignments, logs).
    fn check_stmt(&mut self, stmt: &SyntaxNode) -> SemaTy {
        match stmt.kind() {
            SyntaxKind::LetStmt => self.check_let_stmt(stmt),
            SyntaxKind::AssignOrExprStmt => self.check_assign_or_expr_stmt(stmt),
            SyntaxKind::SpawnStmt => {
                self.forbid_in_pure_fn("spawn", span_of(stmt));
                self.has_entity_cmds = true;
                if self.loop_depth > 0 {
                    self.ctx.warn(
                        "W0103",
                        span_of(stmt),
                        "`spawn { ... }` inside bounded `for` loop",
                        "consider `spawn_batch(0..N, |i| ...)`",
                        "`spawn_batch` coalesces components in a single archetype batch",
                    );
                }
                if let Some(sb) = first_child(stmt, SyntaxKind::SpawnBody) {
                    self.check_spawn_body(&sb);
                }
            }
            SyntaxKind::SpawnBatchStmt => {
                self.forbid_in_pure_fn("spawn_batch", span_of(stmt));
                self.has_entity_cmds = true;
                for ex in expr_children(stmt).iter().take(2) {
                    let bty = self.check_expr_ref(ex, Some(&MirType::U32));
                    self.expect_ty(
                        &bty,
                        &SemaTy::Known(MirType::U32),
                        ex.span(),
                        "`spawn_batch` range bound",
                        "expected `u32`",
                    );
                }
                self.push_scope();
                if let Some(vt) = last_ident(stmt) {
                    self.insert_var(
                        vt.text().to_owned(),
                        MirType::U32,
                        false,
                        token_span(&vt),
                        true,
                        None,
                    );
                }
                if let Some(sb) = first_child(stmt, SyntaxKind::SpawnBody) {
                    self.check_spawn_body(&sb);
                }
                self.pop_scope();
            }
            SyntaxKind::InsertStmt => {
                self.forbid_in_pure_fn("insert", span_of(stmt));
                self.has_entity_cmds = true;
                if let Some(ex) = expr_children(stmt).first() {
                    self.require_entity(ex, "first argument of `insert` must be `Entity`");
                }
                for ce in children_of(stmt, SyntaxKind::CompInitEntry) {
                    self.check_comp_init(&ce);
                }
            }
            SyntaxKind::RemoveStmt => {
                self.forbid_in_pure_fn("remove", span_of(stmt));
                self.has_entity_cmds = true;
                for p in paths_before_lparen(stmt) {
                    let cname = path_text(&p);
                    if self
                        .ctx
                        .require_component(&cname, span_of(&p), "in `remove`")
                        && let Some(cinfo) = self.ctx.components.get(&cname)
                        && (cinfo.readonly || cinfo.is_relation)
                    {
                        self.ctx.err(
                            "E0302",
                            span_of(&p),
                            format!("cannot `remove` read-only component or relation `{cname}`"),
                            "read-only component or relation",
                        );
                    }
                }
                if let Some(ex) = expr_children_after_lparen(stmt).first() {
                    self.require_entity(ex, "`remove` target must be `Entity`");
                } else {
                    self.ctx.err(
                        "E0102",
                        span_of(stmt),
                        "`remove<...>(entity)` expects an `Entity` argument",
                        "missing `Entity` target",
                    );
                }
            }
            SyntaxKind::DespawnStmt => {
                self.forbid_in_pure_fn("despawn", span_of(stmt));
                self.has_entity_cmds = true;
                if let Some(ex) = expr_children(stmt).first() {
                    self.require_entity(ex, "`despawn` argument must be `Entity`");
                }
            }
            SyntaxKind::SetStateStmt => {
                self.forbid_in_pure_fn("set_state", span_of(stmt));
                if let Some(p) = first_child(stmt, SyntaxKind::Path) {
                    validate_state_variant_path(self.ctx, &path_text(&p), span_of(&p));
                }
            }
            SyntaxKind::RelStmt => {
                self.forbid_in_pure_fn("relation command", span_of(stmt));
                self.has_entity_cmds = true;
                if let Some(p) = first_child(stmt, SyntaxKind::Path) {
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
                            format!("unknown relation `{rname}`"),
                            "expected declared `relation` or `ChildOf`",
                        );
                    }
                }
                for ex in expr_children_after_lparen(stmt) {
                    self.require_entity(&ex, "relation endpoints must be `Entity`");
                }
            }
            SyntaxKind::TriggerStmt => self.check_trigger_stmt(stmt),
            SyntaxKind::SendStmt => {
                self.forbid_in_pure_fn("send", span_of(stmt));
                if self.has_par_attr {
                    self.ctx.err_help(
                        "E0202",
                        span_of(stmt),
                        "`@par` system cannot emit `send(...)`",
                        "buffered message emission conflicts with `@par`",
                        "remove `@par` so messages flush deterministically",
                    );
                }
                if let Some(ex) = expr_children(stmt).first() {
                    let mty = self.check_expr_ref(ex, None);
                    if let Some(MirType::Struct { name, .. }) = mty.as_known()
                        && self.ctx.messages.contains_key(name)
                    {
                        self.sent_msgs.insert(name.clone());
                    } else if let Some(k) = mty.as_known() {
                        self.ctx.err(
                            "E0102",
                            ex.span(),
                            format!(
                                "`send` requires a declared `message` payload, found `{}`",
                                k.canonical_name()
                            ),
                            "expected `message` value",
                        );
                    }
                }
            }
            SyntaxKind::IfStmt => {
                if let Some(ife) = first_child(stmt, SyntaxKind::IfExpr)
                    && self.check_if_stmt_expr(&ife).is_never()
                {
                    return SemaTy::Never;
                }
            }
            SyntaxKind::MatchStmt => {
                if let Some(me) = first_child(stmt, SyntaxKind::MatchExpr)
                    && self.check_match_stmt_expr(&me).is_never()
                {
                    return SemaTy::Never;
                }
            }
            SyntaxKind::ForStmt => {
                let var_tok = tokens_non_trivia(stmt).into_iter().nth(1);
                for ex in expr_children(stmt).iter().take(2) {
                    let bty = self.check_expr_ref(ex, Some(&MirType::I32));
                    self.expect_ty(
                        &bty,
                        &SemaTy::Known(MirType::I32),
                        ex.span(),
                        "`for` range bound",
                        "expected `i32`",
                    );
                }
                self.loop_depth += 1;
                self.push_scope();
                if let Some(vt) = var_tok {
                    self.insert_var(
                        vt.text().to_owned(),
                        MirType::I32,
                        false,
                        token_span(&vt),
                        true,
                        None,
                    );
                }
                if let Some(blk) = first_child(stmt, SyntaxKind::Block) {
                    self.check_block(&blk, Some(&MirType::Unit));
                }
                self.pop_scope();
                self.loop_depth -= 1;
            }
            SyntaxKind::BreakStmt | SyntaxKind::ContinueStmt => {
                if self.loop_depth == 0 {
                    self.ctx.err(
                        "E0002",
                        span_of(stmt),
                        "`break`/`continue` is only valid inside a bounded `for` loop",
                        "not inside a `for` loop",
                    );
                }
                return SemaTy::Never;
            }
            SyntaxKind::ReturnStmt => {
                let exp = self.expected_ret.clone();
                if let Some(ex) = expr_children(stmt).first() {
                    let got = self.check_expr_ref(ex, Some(&exp));
                    self.expect_ty(
                        &got,
                        &SemaTy::Known(exp),
                        ex.span(),
                        "return type mismatch",
                        "mismatched return type",
                    );
                } else {
                    self.expect_ty(
                        &SemaTy::unit(),
                        &SemaTy::Known(exp),
                        span_of(stmt),
                        "return type mismatch",
                        "missing return value",
                    );
                }
                return SemaTy::Never;
            }
            SyntaxKind::LogStmt => self.check_log_stmt(stmt),
            SyntaxKind::AssertStmt => {
                if let Some(cond) = expr_children(stmt).first() {
                    self.require_bool(cond, "`assert!` condition");
                }
            }
            _ if is_expr_kind(stmt.kind()) => match stmt.kind() {
                SyntaxKind::IfExpr => {
                    if self.check_if_stmt_expr(stmt).is_never() {
                        return SemaTy::Never;
                    }
                }
                SyntaxKind::MatchExpr => {
                    if self.check_match_stmt_expr(stmt).is_never() {
                        return SemaTy::Never;
                    }
                }
                _ => {
                    self.check_expr_node(stmt, None);
                }
            },
            _ => {}
        }
        SemaTy::unit()
    }

    /// Type-checks `let [mut] name [: Type] = expr;` and propagates optional annotation hints.
    fn check_let_stmt(&mut self, stmt: &SyntaxNode) {
        let mut toks = non_trivia_tokens(stmt);
        let _ = toks.next(); // `let`
        let mutable = has_token(stmt, SyntaxKind::KwMut);
        let name_tok = toks.find(|t| t.kind() == SyntaxKind::Ident);
        let ann_ty =
            first_child(stmt, SyntaxKind::Type).map(|t| self.ctx.resolve_type_node_sema(&t, false));
        let hint = ann_ty.as_ref().and_then(SemaTy::as_known);
        let init_ty =
            nth_expr_child(stmt, 0).map_or(SemaTy::Error, |ex| self.check_expr_ref(&ex, hint));
        if let Some(ref ann) = ann_ty {
            self.expect_ty(
                &init_ty,
                ann,
                span_of(stmt),
                "mismatched `let` type",
                "type mismatch",
            );
        }
        let final_ty = ann_ty.unwrap_or(init_ty).into_mir();
        self.ctx.expr_types.insert(key_of(stmt), final_ty.clone());
        if let Some(nt) = name_tok {
            self.insert_var(
                nt.text().to_owned(),
                final_ty,
                mutable,
                token_span(&nt),
                false,
                None,
            );
        }
    }

    /// Type-checks `lhs op= rhs;` assignments (including `vec *= f32` / `vec /= f32`) or expr statements.
    fn check_assign_or_expr_stmt(&mut self, stmt: &SyntaxNode) {
        match two_expr_children(stmt) {
            (Some(lhs), Some(rhs)) => {
                let lhs_ty = self.check_lvalue(&lhs);
                let rhs_ty = self.check_expr_ref(&rhs, lhs_ty.as_known());
                let assign_op = tokens_non_trivia(stmt)
                    .into_iter()
                    .find(|t| t.kind().is_assign_op())
                    .map(|t| t.kind());
                let valid_vec_scale =
                    matches!(assign_op, Some(SyntaxKind::StarEq | SyntaxKind::SlashEq))
                        && matches!(
                            lhs_ty.as_known(),
                            Some(MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
                        )
                        && rhs_ty.as_known() == Some(&MirType::F32);
                if !valid_vec_scale {
                    self.expect_ty(
                        &rhs_ty,
                        &lhs_ty,
                        rhs.span(),
                        "mismatched assignment types",
                        "incompatible types",
                    );
                }
                if let (Some(op), Some(lt), Some(rt)) =
                    (assign_op, lhs_ty.as_known(), rhs_ty.as_known())
                    && op != SyntaxKind::Eq
                {
                    let ok = match op {
                        SyntaxKind::PlusEq | SyntaxKind::MinusEq => {
                            lt == rt
                                && (lt.is_int()
                                    || lt.is_float()
                                    || matches!(lt, MirType::Vec2 | MirType::Vec3 | MirType::Vec4))
                        }
                        SyntaxKind::StarEq => {
                            valid_vec_scale
                                || (lt == rt
                                    && (lt.is_int()
                                        || lt.is_float()
                                        || matches!(
                                            lt,
                                            MirType::Vec2
                                                | MirType::Vec3
                                                | MirType::Vec4
                                                | MirType::Quat
                                                | MirType::Mat4
                                        )))
                        }
                        SyntaxKind::SlashEq => {
                            valid_vec_scale
                                || (lt == rt
                                    && (lt.is_int()
                                        || lt.is_float()
                                        || matches!(
                                            lt,
                                            MirType::Vec2 | MirType::Vec3 | MirType::Vec4
                                        )))
                        }
                        SyntaxKind::PercentEq => lt == rt && (lt.is_int() || lt.is_float()),
                        SyntaxKind::AmpEq
                        | SyntaxKind::PipeEq
                        | SyntaxKind::CaretEq
                        | SyntaxKind::ShlEq
                        | SyntaxKind::ShrEq => lt == rt && lt.is_int(),
                        _ => true,
                    };
                    if !ok {
                        self.ctx.err(
                            "E0102",
                            span_of(stmt),
                            format!(
                                "invalid compound assignment on `{}` and `{}`",
                                lt.canonical_name(),
                                rt.canonical_name()
                            ),
                            "unsupported operand types for compound assignment",
                        );
                    }
                }
            }
            (Some(ExprRef::Node(ex)), None) => match ex.kind() {
                SyntaxKind::IfExpr => {
                    self.check_if_stmt_expr(&ex);
                }
                SyntaxKind::MatchExpr => {
                    self.check_match_stmt_expr(&ex);
                }
                _ => {
                    self.check_expr_node(&ex, None);
                }
            },
            (Some(ex), None) => {
                self.check_expr_ref(&ex, None);
            }
            _ => {}
        }
    }

    /// Validates 1-arg global `trigger(E)` vs 2-arg entity `trigger(target, E)` parity (`E0403`).
    fn check_trigger_stmt(&mut self, stmt: &SyntaxNode) {
        self.forbid_in_pure_fn("trigger", span_of(stmt));
        self.has_entity_cmds = true;
        let exprs = expr_children(stmt);
        match exprs.as_slice() {
            [ev_ex] => {
                let ety = self.check_expr_ref(ev_ex, None);
                if let Some(MirType::Struct { name, .. }) = ety.as_known()
                    && let Some(ev) = self.ctx.events.get(name)
                {
                    if ev.def.is_entity_event {
                        self.ctx.err(
                            "E0403",
                            ev_ex.span(),
                            format!(
                                "`entity event {name}` requires 2-arg `trigger(target, {name} {{ ... }})`"
                            ),
                            "missing target `Entity`",
                        );
                    }
                } else if let Some(k) = ety.as_known() {
                    self.ctx.err(
                        "E0102",
                        ev_ex.span(),
                        format!(
                            "`trigger` requires a declared `event` payload, found `{}`",
                            k.canonical_name()
                        ),
                        "expected `event` value",
                    );
                }
            }
            [tgt_ex, ev_ex] => {
                self.require_entity(tgt_ex, "first argument to 2-arg `trigger` must be `Entity`");
                let ety = self.check_expr_ref(ev_ex, None);
                if let Some(MirType::Struct { name, .. }) = ety.as_known()
                    && let Some(ev) = self.ctx.events.get(name)
                {
                    if !ev.def.is_entity_event {
                        self.ctx.err(
                            "E0403",
                            ev_ex.span(),
                            format!(
                                "global `event {name}` requires 1-arg `trigger({name} {{ ... }})`"
                            ),
                            "2-arg `trigger` used on global event",
                        );
                    }
                } else if let Some(k) = ety.as_known() {
                    self.ctx.err(
                        "E0102",
                        ev_ex.span(),
                        format!(
                            "`trigger` requires a declared `event` payload, found `{}`",
                            k.canonical_name()
                        ),
                        "expected `event` value",
                    );
                }
            }
            _ => {
                self.ctx.err(
                    "E0403",
                    span_of(stmt),
                    "`trigger` expects 1 argument (global event) or 2 arguments (`target, entity_event`)",
                    "wrong `trigger` argument count",
                );
            }
        }
    }

    /// Validates `{}` placeholder count and loggable argument types for `info!`/`warn!`/`error!` (`E0402`).
    fn check_log_stmt(&mut self, stmt: &SyntaxNode) {
        let fmt_str = tokens_non_trivia(stmt)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::StringLit)
            .map_or_else(String::new, |t| unescape_str(t.text()));
        let placeholders = fmt_str.matches("{}").count();
        let args = expr_children(stmt);
        let arg_count = args.len().saturating_sub(1); // index 0 is the format string literal
        if placeholders != arg_count {
            self.ctx.err(
                "E0402",
                span_of(stmt),
                format!("format string expects {placeholders} argument(s), found {arg_count}"),
                "format argument count mismatch",
            );
        }
        for a in args.iter().skip(1) {
            let ty = self.check_expr_ref(a, None);
            if let Some(k) = ty.as_known()
                && !is_loggable_type(k)
            {
                self.ctx.err(
                    "E0402",
                    a.span(),
                    format!("unsupported log argument type `{}`", k.canonical_name()),
                    "type cannot be formatted in Kratu logs",
                );
            }
        }
    }

    /// Recursively checks component initializers and nested `children [...]` inside `spawn`.
    pub(super) fn check_spawn_body(&mut self, sb: &SyntaxNode) {
        for ce in children_of(sb, SyntaxKind::CompInitEntry) {
            self.check_comp_init(&ce);
        }
        if let Some(cb) = first_child(sb, SyntaxKind::ChildrenBlock) {
            for child_sb in children_of(&cb, SyntaxKind::SpawnBody) {
                self.check_spawn_body(&child_sb);
            }
        }
    }

    /// Checks a component entry inside `spawn` or `insert`: tuple sugar (`EntityName(...)`,
    /// `DespawnOnExit(...)`), FSM enum variants (`AiState::Idle`), tags, or partial POD literals.
    fn check_comp_init(&mut self, ce: &SyntaxNode) {
        let Some(p) = first_child(ce, SyntaxKind::Path) else {
            return;
        };
        let path = path_text(&p);
        if let Some(al) = first_child(ce, SyntaxKind::ArgList) {
            let args = expr_children(&al);
            match path.as_str() {
                "EntityName" => {
                    self.require_extern_comp("EntityName", span_of(&p));
                    if args.len() != 1 {
                        self.ctx.err(
                            "E0102",
                            span_of(ce),
                            "`EntityName(...)` expects 1 string literal argument",
                            "expected 1 argument",
                        );
                    } else {
                        let cap_ty = self
                            .ctx
                            .components
                            .get("EntityName")
                            .and_then(|c| c.fields.first())
                            .map_or(MirType::InlineStr(64), |f| f.ty.clone());
                        self.check_expr_ref(&args[0], Some(&cap_ty));
                    }
                }
                "DespawnOnExit" => {
                    self.require_extern_comp("DespawnOnExit", span_of(&p));
                    if let Some(ExprRef::Node(state_p)) = args.first() {
                        validate_state_variant_path(
                            self.ctx,
                            &path_text(state_p),
                            span_of(state_p),
                        );
                    }
                }
                _ => self.ctx.err(
                    "E0101",
                    span_of(&p),
                    format!("unknown tuple component initializer `{path}(...)`"),
                    "only `EntityName(...)` and `DespawnOnExit(...)` take tuple arguments",
                ),
            }
            return;
        }

        if let Some((fsm_name, var_name)) = path.split_once("::")
            && let Some(fsm) = self.ctx.fsms.get(fsm_name).cloned()
        {
            self.ctx.used_items.insert(fsm_name.to_owned());
            if !fsm.variants.iter().any(|(v, _)| v == var_name) {
                self.ctx.err(
                    "E0101",
                    span_of(&p),
                    format!("unknown variant `{var_name}` in `fsm {fsm_name}`"),
                    "undeclared variant",
                );
            }
            return;
        }

        let Some(cinfo) = self.ctx.components.get(&path).cloned() else {
            self.ctx.err(
                "E0101",
                span_of(&p),
                format!("unknown component or tag `{path}`"),
                "undeclared component",
            );
            return;
        };
        self.ctx.used_items.insert(path.clone());
        if cinfo.readonly {
            self.ctx.err(
                "E0302",
                span_of(&p),
                format!("cannot directly construct read-only component `{path}`"),
                "read-only host component",
            );
        }
        if let Some(fil) = first_child(ce, SyntaxKind::FieldInitList) {
            self.check_field_init_list(&fil, &cinfo.fields, &path);
        }
    }

    /// Type-checks `{ field: expr, shorthand }` initializers against solved POD fields.
    ///
    /// Omitted fields are always legal in Kratu: MIR lowering initializes the struct from
    /// `ComponentDesc::default_bytes` / `struct_defaults` before applying explicit writes.
    pub(super) fn check_field_init_list(
        &mut self,
        fil: &SyntaxNode,
        fields: &[MirField],
        type_name: &str,
    ) {
        for fi in children_of(fil, SyntaxKind::FieldInit) {
            let Some(ftok) = first_ident(&fi) else {
                continue;
            };
            let fname = ftok.text();
            let Some(f) = find_field(fields, fname) else {
                self.ctx.err_field(span_of(&fi), type_name, fname);
                continue;
            };
            let fty = f.ty.clone();
            if let Some(ex) = expr_children(&fi).first() {
                let vty = self.check_expr_ref(ex, Some(&fty));
                self.expect_ty(
                    &vty,
                    &SemaTy::Known(fty.clone()),
                    ex.span(),
                    &format!("field `{fname}`"),
                    "field type mismatch",
                );
            } else if let Some(v) = self.lookup_var_mut(fname) {
                v.used = true;
                let vty = SemaTy::Known(v.ty.clone());
                self.expect_ty(
                    &vty,
                    &SemaTy::Known(fty.clone()),
                    span_of(&fi),
                    &format!("shorthand field `{fname}`"),
                    "type mismatch",
                );
            } else {
                self.ctx.err(
                    "E0301",
                    span_of(&fi),
                    format!("unresolved shorthand variable `{fname}`"),
                    "not in scope",
                );
            }
        }
    }
}
