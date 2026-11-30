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
use super::const_eval::{int_fits_negated, int_fits_nonneg};
use super::cst::{
    ExprRef, SpanKey, binary_op_kind, expr_children, expr_children_after_lparen, find_field,
    first_ident, has_attr, is_expr_kind, key_of, last_ident, non_trivia_tokens, nth_expr_child,
    paths_before_lparen, prefab_name_span, token_span, two_expr_children, unescape_str,
};
use super::query::{QueryScope, check_fsm};
use super::{RepeatCountEval, SemaCtx, SemaTy};
use crate::mir::types::{MirField, MirType};
use crate::syntax::{
    SyntaxKind, SyntaxNode, SyntaxNodePtr, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

/// Lexical variable binding tracked inside [`BodyChecker::vars`].
#[derive(Clone, Debug)]
pub(super) struct VarInfo {
    /// Resolved static type of the binding (or `I32` placeholder while `int_var` is `Some`).
    pub(super) ty: MirType,
    /// Pending integer inference variable ID if this binding's width is still unconstrained.
    pub(super) int_var: Option<u32>,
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
    /// Present when introduced by a destructured query closure `|(a, b)|`: `(scope_depth, term_idx)`.
    pub(super) destructured_col: Option<(usize, usize)>,
}

/// Optional query column alias metadata (`?&T` or `?&mut T`).
#[derive(Clone, Debug)]
pub(super) struct OptColInfo {
    /// `true` if the underlying query term is `?&mut T`.
    pub(super) mutable: bool,
    /// Unwrapped component type `T`.
    pub(super) inner_ty: MirType,
    /// Index of the matched `QueryScope` in `BodyChecker::query_scopes`.
    pub(super) scope_depth: usize,
    /// Enclosing query cursor identifier (e.g. `c`).
    pub(super) cursor_name: String,
    /// Query column binding identifier (e.g. `opt`).
    pub(super) binding_name: String,
}

/// An unsuffixed integer literal tracked inside an unresolved [`IntVarState`].
#[derive(Clone, Debug)]
pub(super) struct PendingIntLit {
    pub(super) tok_key: (u32, u32),
    pub(super) val: u64,
    pub(super) span: Range<usize>,
    pub(super) negated: bool,
}

/// Union-find node for bidirectional integer literal and local variable inference.
#[derive(Clone, Debug, Default)]
pub(super) struct IntVarState {
    pub(super) parent: Option<u32>,
    pub(super) resolved: Option<MirType>,
    pub(super) requires_signed: bool,
    pub(super) signed_span: Option<Range<usize>>,
    pub(super) prefer_u32: bool,
    pub(super) literals: Vec<PendingIntLit>,
    pub(super) nodes: Vec<SpanKey>,
}

/// Per-body semantic checker state shared across `check.rs`, `expr.rs`, and `query.rs`.
pub(super) struct BodyChecker<'a, 'b> {
    pub(super) ctx: &'a mut SemaCtx<'b>,
    /// `true` inside pure helper `fn` bodies where ECS queries/commands are forbidden (`E0204`).
    pub(super) in_pure_fn: bool,
    /// `true` inside `on ...` observer bodies where `stop_propagation();` is permitted.
    pub(super) in_observer: bool,
    /// `true` when the enclosing `sys` carries `@par`.
    pub(super) has_par_attr: bool,
    /// Explicit header resource parameters: `(binding_name, resource_name, is_mut, decl_span)`.
    pub(super) res_params: Vec<(String, String, bool, Range<usize>)>,
    /// Flat lexical local-variable stack `(scope_depth, name, VarInfo)` avoiding per-block `HashMap` allocs.
    pub(super) vars: Vec<(usize, String, VarInfo)>,
    /// Start index in `vars` for each open lexical scope; popping emits `W0102`.
    pub(super) var_scope_marks: Vec<usize>,
    /// Stack of active fluent `query(...)` / `messages<M>()` / `fsm` cursor scopes.
    pub(super) query_scopes: Vec<QueryScope>,
    /// Bound observer payload `(name, struct_ty)` inside `on Event(ev) { ... }`.
    pub(super) event_payload: Option<(String, MirType)>,
    /// Bound observer target entity name inside `on add<C>(e)`, `on remove<C>(e)`, or `entity event`.
    pub(super) event_target: Option<String>,
    /// Nesting depth of bounded `for` loops (gates `break`/`continue` and `W0103` `spawn`-in-loop).
    pub(super) loop_depth: u32,
    /// When `Some(ctx)`, `return` is forbidden inside this non-returning closure/builder/predicate (`E0002`).
    pub(super) return_forbid_ctx: Option<&'static str>,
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
    /// Active `(scope_depth, cursor_name, binding_name)` triples narrowed by `if let Some(...) = c.col`
    /// or `if c.col.is_some()`.
    pub(super) narrowed_opt_cols: Vec<(usize, String, String)>,
    /// Enclosing system/observer/fsm static fuel ceiling (default `65_536` or `@fuel(N)`).
    pub(super) fuel_limit: u32,
    /// Product of enclosing constant `for` trip counts around the current statement (`None` inside
    /// dynamic `for` loops or pure helper `fn`s where static fuel elision is unsound).
    pub(super) static_loop_multiplier: Option<u128>,
    /// Scoped union-find table for bidirectional integer literal inference.
    pub(super) int_vars: Vec<IntVarState>,
}

/// Pass 4 entry point: type-checks all helper functions, systems, observers, FSMs, and schedules.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn check_bodies(ctx: &mut SemaCtx<'_>, root: &SyntaxNode) {
    for p in children_of(root, SyntaxKind::PrefabDecl) {
        check_prefab(ctx, &p);
    }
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

/// Type-checks a compile-time `prefab Name(params...) { ... }` template body.
fn check_prefab(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let Some((name, sp)) = prefab_name_span(node) else {
        return;
    };
    let Some(pinfo) = ctx
        .prefabs
        .get(&name)
        .filter(|info| info.decl_span == sp)
        .cloned()
    else {
        return;
    };
    let mut bc = BodyChecker::new(ctx, true, false, Vec::new(), MirType::Unit);
    bc.push_scope();
    for (pname, pty, psp) in pinfo.params {
        bc.insert_var(pname, pty, false, psp, true, None);
    }
    if let Some(ref sb) = pinfo.spawn_body {
        bc.with_closure_ctrl_flow(Some("`prefab`"), |bc| {
            bc.check_spawn_body_with_opts(sb, true, true);
        });
    }
    bc.finalize_int_vars();
    bc.pop_scope();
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
    bc.finalize_int_vars();
    bc.pop_scope();
}

/// Type-checks a schedule-independent `sys` body and rejects same-message send+read (`E0201`).
fn check_sys(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let has_par = has_attr(node, "par");
    let fuel_limit = first_ident(node)
        .and_then(|t| ctx.sys_fuel_limits.get(t.text()).copied())
        .unwrap_or(65_536);
    let res_params = check_sys_params(
        ctx,
        first_child(node, SyntaxKind::SysParamList)
            .as_ref()
            .or(Some(node)),
    );
    let mut bc = BodyChecker::new(ctx, false, has_par, res_params, MirType::Unit);
    bc.fuel_limit = fuel_limit;
    bc.push_scope();
    if let Some(blk) = first_child(node, SyntaxKind::Block) {
        bc.check_block(&blk, Some(&MirType::Unit));
    }
    bc.finalize_int_vars();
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
    let paths = children_of(node, SyntaxKind::Path);
    let Some(first_p) = paths.first() else {
        return;
    };
    let is_template = !is_lifecycle && paths.len() >= 2;
    let target_name = if is_template {
        path_text(&paths[1])
    } else {
        path_text(first_p)
    };
    let target_span = if is_template {
        span_of(&paths[1])
    } else {
        span_of(first_p)
    };
    let (mut ev_bind, mut tgt_bind) = (None, None);

    if is_lifecycle {
        if ctx.components.contains_key(&target_name) {
            ctx.used_items.insert(target_name);
        } else {
            ctx.err(
                "E0101",
                target_span,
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
        if is_template {
            if !ev.def.is_entity_event {
                ctx.err(
                    "E0403",
                    target_span,
                    format!(
                        "template observer `{}` must target an `entity event`, found global event `{target_name}`",
                        path_text(first_p)
                    ),
                    "expected `entity event`",
                );
            }
            if let Some(ev_tok) = toks
                .iter()
                .skip_while(|t| t.kind() != SyntaxKind::LParen)
                .skip(1)
                .find(|t| t.kind() == SyntaxKind::Ident)
            {
                ev_bind = Some((ev_tok.text().to_owned(), ev.to_struct_type()));
            }
            if let Some(w) = toks
                .iter()
                .skip_while(|t| t.kind() != SyntaxKind::Comma)
                .collect::<Vec<_>>()
                .windows(3)
                .find(|w| {
                    w[0].kind() == SyntaxKind::Ident
                        && w[1].kind() == SyntaxKind::Colon
                        && w[2].text() == "Entity"
                })
            {
                tgt_bind = Some(w[0].text().to_owned());
            }
        } else {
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
                    format!(
                        "`entity event {target_name}` observer must declare `(ev, target: Entity)`"
                    )
                } else {
                    format!(
                        "global `event {target_name}` observer cannot declare `target: Entity`"
                    )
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
        }
    } else {
        ctx.err(
            "E0101",
            target_span,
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
    let fuel_limit = ctx
        .obs_fuel_limits
        .get(&key_of(node))
        .copied()
        .unwrap_or(65_536);
    let mut bc = BodyChecker::new(ctx, false, false, res_params, MirType::Unit);
    bc.in_observer = true;
    bc.fuel_limit = fuel_limit;
    bc.event_payload = ev_bind;
    bc.event_target = tgt_bind;
    bc.push_scope();
    if let Some(blk) = first_child(node, SyntaxKind::Block) {
        bc.check_block(&blk, Some(&MirType::Unit));
    }
    bc.finalize_int_vars();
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

/// Validates a `before(...)`, `after(...)`, or `when <bool-expr>` schedule modifier.
fn check_sched_mod(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let toks = tokens_non_trivia(node);
    let mod_kw = toks.first().map_or("", |t| t.text());
    match mod_kw {
        "when" => {
            if let Some(expr) = nth_expr_child(node, 0) {
                check_when_expr(ctx, &expr, span_of(node));
            } else {
                ctx.err(
                    "E0102",
                    span_of(node),
                    "`when` schedule modifier requires `in_state(State::Variant)` or boolean combinations (`&&`, `||`, `!`, `()`)",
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

/// Recursively validates a composable `when` condition (`in_state(...)`, `!`, `&&`, `||`, `()`).
fn check_when_expr(ctx: &mut SemaCtx<'_>, expr: &ExprRef, _fallback_span: Range<usize>) {
    match expr {
        ExprRef::Node(n) => match n.kind() {
            SyntaxKind::InStateExpr => {
                if let Some(p) = first_child(n, SyntaxKind::Path) {
                    validate_state_variant_path(ctx, &path_text(&p), span_of(&p));
                } else {
                    ctx.err(
                        "E0102",
                        span_of(n),
                        "`in_state(...)` inside `when` requires `State::Variant`",
                        "expected `State::Variant`",
                    );
                }
            }
            SyntaxKind::ParenExpr => {
                if let Some(inner) = nth_expr_child(n, 0) {
                    check_when_expr(ctx, &inner, span_of(n));
                } else {
                    ctx.err(
                        "E0102",
                        span_of(n),
                        "empty parentheses in `when` condition",
                        "expected `in_state(State::Variant)`",
                    );
                }
            }
            SyntaxKind::UnaryExpr => {
                let is_bang = tokens_non_trivia(n)
                    .first()
                    .is_some_and(|t| t.kind() == SyntaxKind::Bang);
                if is_bang && let Some(inner) = nth_expr_child(n, 0) {
                    check_when_expr(ctx, &inner, span_of(n));
                } else {
                    ctx.err(
                        "E0102",
                        span_of(n),
                        "`when` conditions only support `!`, `&&`, `||`, `()`, and `in_state(State::Variant)`",
                        "unsupported operator in `when` condition",
                    );
                }
            }
            SyntaxKind::BinaryExpr => {
                if matches!(
                    binary_op_kind(n),
                    Some(SyntaxKind::AndAnd | SyntaxKind::OrOr)
                ) && let (Some(lhs), Some(rhs)) = two_expr_children(n)
                {
                    check_when_expr(ctx, &lhs, span_of(n));
                    check_when_expr(ctx, &rhs, span_of(n));
                } else {
                    ctx.err(
                        "E0102",
                        span_of(n),
                        "`when` conditions only support `&&`, `||`, `!`, `()`, and `in_state(State::Variant)`",
                        "unsupported binary expression in `when` condition",
                    );
                }
            }
            _ => {
                ctx.err(
                    "E0102",
                    span_of(n),
                    "`when` conditions only support `in_state(State::Variant)` and boolean combinators (`&&`, `||`, `!`, `()`)",
                    "expected `in_state(State::Variant)`",
                );
            }
        },
        ExprRef::Tok(t) => {
            ctx.err(
                "E0102",
                token_span(t),
                "`when` conditions only support `in_state(State::Variant)` and boolean combinators (`&&`, `||`, `!`, `()`)",
                "expected `in_state(State::Variant)`",
            );
        }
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
            in_observer: false,
            has_par_attr,
            res_params,
            vars: Vec::with_capacity(16),
            var_scope_marks: Vec::with_capacity(8),
            query_scopes: Vec::new(),
            event_payload: None,
            event_target: None,
            loop_depth: 0,
            return_forbid_ctx: None,
            expected_ret,
            sent_msgs: HashSet::new(),
            read_msgs: HashSet::new(),
            in_par_chain: false,
            has_entity_cmds: false,
            narrowed_opt_cols: Vec::new(),
            fuel_limit: 65_536,
            static_loop_multiplier: (!in_pure_fn).then_some(1),
            int_vars: Vec::new(),
        }
    }

    fn warn_dense_churn(&mut self, comp_name: &str, sp: Range<usize>, verb: &str) {
        if let Some(cinfo) = self.ctx.components.get(comp_name)
            && !cinfo.sparse
            && !cinfo.is_tag
            && !cinfo.is_relation
            && !cinfo.readonly
            && !cinfo.immutable
            && !self.ctx.fsms.contains_key(comp_name)
        {
            self.ctx.warn(
                "W0105",
                sp,
                format!("{verb} dense component `{comp_name}` triggers archetype migration; consider `@sparse`"),
                "dense component archetype churn",
                &format!("annotate `component {comp_name}` with `@sparse` if it is added or removed dynamically"),
            );
        }
    }

    // --- Bidirectional Integer Variable Union-Find ---

    pub(super) fn fresh_int_var(
        &mut self,
        lit: Option<PendingIntLit>,
        requires_signed: bool,
        signed_span: Option<Range<usize>>,
    ) -> u32 {
        let id = self.int_vars.len() as u32;
        self.int_vars.push(IntVarState {
            parent: None,
            resolved: None,
            requires_signed,
            signed_span,
            prefer_u32: false,
            literals: lit.into_iter().collect(),
            nodes: Vec::new(),
        });
        id
    }

    pub(super) fn find_int_root(&mut self, id: u32) -> u32 {
        let mut cur = id;
        while let Some(p) = self.int_vars[cur as usize].parent {
            cur = p;
        }
        let mut walk = id;
        while let Some(p) = self.int_vars[walk as usize].parent {
            self.int_vars[walk as usize].parent = Some(cur);
            walk = p;
        }
        cur
    }

    pub(super) fn refresh_sema_ty(&mut self, ty: &SemaTy) -> SemaTy {
        match ty {
            SemaTy::IntVar(id) => {
                let r = self.find_int_root(*id);
                if let Some(mir) = self.int_vars[r as usize].resolved.clone() {
                    SemaTy::Known(mir)
                } else {
                    SemaTy::IntVar(r)
                }
            }
            _ => ty.clone(),
        }
    }

    pub(super) fn refresh_known(&mut self, ty: &SemaTy) -> Option<MirType> {
        self.refresh_sema_ty(ty).as_known().cloned()
    }

    pub(super) fn var_sema_ty(&mut self, ty: MirType, int_var: Option<u32>) -> SemaTy {
        if let Some(id) = int_var {
            let r = self.find_int_root(id);
            if let Some(resolved) = self.int_vars[r as usize].resolved.clone() {
                SemaTy::Known(resolved)
            } else {
                SemaTy::IntVar(r)
            }
        } else {
            SemaTy::Known(ty)
        }
    }

    pub(super) fn add_int_node(&mut self, id: u32, key: SpanKey) {
        let r = self.find_int_root(id);
        if let Some(mir) = self.int_vars[r as usize].resolved.clone() {
            self.ctx.expr_types.insert(key, mir);
        } else {
            self.int_vars[r as usize].nodes.push(key);
        }
    }

    pub(super) fn mark_int_signed(&mut self, id: u32, sp: Range<usize>) -> SemaTy {
        let r = self.find_int_root(id);
        if let Some(mir) = self.int_vars[r as usize].resolved.clone() {
            return SemaTy::Known(mir);
        }
        self.int_vars[r as usize].requires_signed = true;
        if self.int_vars[r as usize].signed_span.is_none() {
            self.int_vars[r as usize].signed_span = Some(sp);
        }
        SemaTy::IntVar(r)
    }

    pub(super) fn mark_prefer_u32(&mut self, id: u32) {
        let r = self.find_int_root(id);
        if self.int_vars[r as usize].resolved.is_none() {
            self.int_vars[r as usize].prefer_u32 = true;
        }
    }

    fn fallback_int_ty(&self, r: u32) -> MirType {
        let st = &self.int_vars[r as usize];
        let needs_64 = st.literals.iter().any(|l| {
            if l.negated {
                l.val > (i32::MAX as u64) + 1
            } else {
                l.val > u64::from(u32::MAX)
            }
        });
        if needs_64 {
            MirType::I64
        } else if st.prefer_u32 && !st.requires_signed {
            MirType::U32
        } else {
            MirType::I32
        }
    }

    fn commit_int_var(&mut self, r: u32, ty: &MirType) {
        self.int_vars[r as usize].resolved = Some(ty.clone());
        let lits = std::mem::take(&mut self.int_vars[r as usize].literals);
        let nodes = std::mem::take(&mut self.int_vars[r as usize].nodes);
        for lit in lits {
            self.ctx.token_types.insert(lit.tok_key, ty.clone());
        }
        for nk in nodes {
            self.ctx.expr_types.insert(nk, ty.clone());
        }
    }

    pub(super) fn resolve_int_var_fallback(&mut self, id: u32) -> MirType {
        let r = self.find_int_root(id);
        if let Some(mir) = self.int_vars[r as usize].resolved.clone() {
            return mir;
        }
        let fb = self.fallback_int_ty(r);
        self.resolve_int_var(r, &fb);
        fb
    }

    pub(super) fn resolve_int_var(&mut self, id: u32, concrete: &MirType) -> SemaTy {
        let r = self.find_int_root(id);
        if let Some(existing) = self.int_vars[r as usize].resolved.clone() {
            return SemaTy::Known(existing);
        }
        if !concrete.is_int() {
            let fb = self.fallback_int_ty(r);
            return self.resolve_int_var(r, &fb);
        }
        let requires_signed = self.int_vars[r as usize].requires_signed;
        let signed_span = self.int_vars[r as usize].signed_span.clone();
        let lits = self.int_vars[r as usize].literals.clone();
        let mut reported_unsigned = false;
        for lit in &lits {
            if lit.negated {
                if !int_fits_negated(lit.val, concrete) {
                    reported_unsigned = true;
                    self.ctx.err(
                        "E0102",
                        lit.span.clone(),
                        format!(
                            "negated integer literal `-{}` out of range for `{}`",
                            lit.val,
                            concrete.canonical_name()
                        ),
                        "integer literal out of range",
                    );
                }
            } else if !int_fits_nonneg(lit.val, concrete) {
                self.ctx.err(
                    "E0102",
                    lit.span.clone(),
                    format!(
                        "integer literal `{}` out of range for `{}`",
                        lit.val,
                        concrete.canonical_name()
                    ),
                    "integer literal out of range",
                );
            }
        }
        if requires_signed && !concrete.is_signed_int() && !reported_unsigned {
            let sp = signed_span
                .or_else(|| lits.first().map(|l| l.span.clone()))
                .unwrap_or(0..0);
            self.ctx.err(
                "E0102",
                sp,
                format!(
                    "cannot apply unary `-` to unsigned `{}`",
                    concrete.canonical_name()
                ),
                "expected signed integer type",
            );
        }
        self.commit_int_var(r, concrete);
        SemaTy::Known(concrete.clone())
    }

    pub(super) fn unify_int_vars(&mut self, a: u32, b: u32) -> SemaTy {
        let ra = self.find_int_root(a);
        let rb = self.find_int_root(b);
        if ra == rb {
            return if let Some(mir) = self.int_vars[ra as usize].resolved.clone() {
                SemaTy::Known(mir)
            } else {
                SemaTy::IntVar(ra)
            };
        }
        match (
            self.int_vars[ra as usize].resolved.clone(),
            self.int_vars[rb as usize].resolved.clone(),
        ) {
            (Some(ta), _) => self.resolve_int_var(rb, &ta),
            (None, Some(tb)) => self.resolve_int_var(ra, &tb),
            (None, None) => {
                let b_st = std::mem::take(&mut self.int_vars[rb as usize]);
                self.int_vars[rb as usize].parent = Some(ra);
                let a_st = &mut self.int_vars[ra as usize];
                a_st.requires_signed |= b_st.requires_signed;
                if a_st.signed_span.is_none() {
                    a_st.signed_span = b_st.signed_span;
                }
                a_st.prefer_u32 |= b_st.prefer_u32;
                a_st.literals.extend(b_st.literals);
                a_st.nodes.extend(b_st.nodes);
                SemaTy::IntVar(ra)
            }
        }
    }

    pub(super) fn unify_sema_pair(&mut self, a: &SemaTy, b: &SemaTy) -> SemaTy {
        let (ra, rb) = (self.refresh_sema_ty(a), self.refresh_sema_ty(b));
        match (ra, rb) {
            (SemaTy::IntVar(ia), SemaTy::IntVar(ib)) => self.unify_int_vars(ia, ib),
            (SemaTy::IntVar(id), SemaTy::Known(k)) | (SemaTy::Known(k), SemaTy::IntVar(id)) => {
                self.resolve_int_var(id, &k)
            }
            (SemaTy::Error, _) | (_, SemaTy::Error) => SemaTy::Error,
            (SemaTy::Never, other) | (other, SemaTy::Never) => other,
            (other, _) => other,
        }
    }

    pub(super) fn finalize_int_vars(&mut self) {
        let len = self.int_vars.len() as u32;
        for id in 0..len {
            let r = self.find_int_root(id);
            if self.int_vars[r as usize].resolved.is_none() {
                let fb = self.fallback_int_ty(r);
                self.resolve_int_var(r, &fb);
            }
        }
    }

    /// Opens a new innermost lexical variable scope.
    pub(super) fn push_scope(&mut self) {
        self.var_scope_marks.push(self.vars.len());
    }

    /// Pops the innermost lexical scope, emitting `W0102` for non-`_` unread local bindings.
    pub(super) fn pop_scope(&mut self) {
        let Some(mark) = self.var_scope_marks.pop() else {
            return;
        };
        let mut unused: Vec<(String, VarInfo)> = Vec::new();
        for (_, k, v) in self.vars.drain(mark..) {
            if !v.used && !v.is_param && !k.starts_with('_') {
                unused.push((k, v));
            }
        }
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
        self.insert_var_with_int(name, ty, None, mutable, decl_span, is_param, opt_col);
    }

    /// Binds a local variable from a [`SemaTy`], preserving any pending [`SemaTy::IntVar`].
    pub(super) fn insert_var_sema(
        &mut self,
        name: String,
        sema_ty: SemaTy,
        mutable: bool,
        decl_span: Range<usize>,
        is_param: bool,
        opt_col: Option<OptColInfo>,
    ) {
        let refreshed = self.refresh_sema_ty(&sema_ty);
        let (ty, iv) = match refreshed {
            SemaTy::IntVar(id) => (MirType::I32, Some(id)),
            other => (other.into_mir(), None),
        };
        self.insert_var_with_int(name, ty, iv, mutable, decl_span, is_param, opt_col);
    }

    fn insert_var_entry(&mut self, name: String, info: VarInfo) {
        let Some(&mark) = self.var_scope_marks.last() else {
            return;
        };
        let depth = self.var_scope_marks.len() - 1;
        if let Some(slot) = self.vars[mark..].iter_mut().find(|(_, n, _)| *n == name) {
            slot.2 = info;
        } else {
            self.vars.push((depth, name, info));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert_var_query(
        &mut self,
        name: String,
        ty: MirType,
        mutable: bool,
        decl_span: Range<usize>,
        is_param: bool,
        opt_col: Option<OptColInfo>,
        destructured_col: Option<(usize, usize)>,
    ) {
        self.insert_var_entry(
            name,
            VarInfo {
                ty,
                int_var: None,
                mutable,
                used: false,
                decl_span,
                is_param,
                opt_col,
                destructured_col,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_var_with_int(
        &mut self,
        name: String,
        ty: MirType,
        int_var: Option<u32>,
        mutable: bool,
        decl_span: Range<usize>,
        is_param: bool,
        opt_col: Option<OptColInfo>,
    ) {
        self.insert_var_entry(
            name,
            VarInfo {
                ty,
                int_var,
                mutable,
                used: false,
                decl_span,
                is_param,
                opt_col,
                destructured_col: None,
            },
        );
    }

    /// Resolves `name` from innermost to outermost lexical scope (read-only).
    pub(super) fn lookup_var(&self, name: &str) -> Option<&VarInfo> {
        self.vars
            .iter()
            .rev()
            .find(|(_, n, _)| n == name)
            .map(|(_, _, v)| v)
    }

    /// Resolves `name` from innermost to outermost lexical scope along with its stack depth.
    pub(super) fn lookup_var_with_depth(&self, name: &str) -> Option<(usize, &VarInfo)> {
        self.vars
            .iter()
            .rev()
            .find(|(_, n, _)| n == name)
            .map(|(d, _, v)| (*d, v))
    }

    /// Resolves `name` from innermost to outermost lexical scope for read/write tracking.
    pub(super) fn lookup_var_mut(&mut self, name: &str) -> Option<&mut VarInfo> {
        self.vars
            .iter_mut()
            .rev()
            .find(|(_, n, _)| n == name)
            .map(|(_, _, v)| v)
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
            vars.iter().rev().any(|(_, n, _)| n == name)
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

    /// Isolates `loop_depth` and optional `return` prohibition across a closure/builder boundary.
    pub(super) fn with_closure_ctrl_flow<R>(
        &mut self,
        return_forbid_ctx: Option<&'static str>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let prev_loop = self.loop_depth;
        let prev_ret_forbid = self.return_forbid_ctx;
        self.loop_depth = 0;
        self.return_forbid_ctx = return_forbid_ctx;
        let res = f(self);
        self.loop_depth = prev_loop;
        self.return_forbid_ctx = prev_ret_forbid;
        res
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
        let ra = self.refresh_sema_ty(actual);
        let re = self.refresh_sema_ty(expected);
        let (a, e) = match (ra, re) {
            (SemaTy::IntVar(id_a), SemaTy::IntVar(id_b)) => {
                let _ = self.unify_int_vars(id_a, id_b);
                return;
            }
            (SemaTy::IntVar(id), SemaTy::Known(ek)) => {
                let res = self.resolve_int_var(id, &ek);
                (res, SemaTy::Known(ek))
            }
            (SemaTy::Known(ak), SemaTy::IntVar(id)) => {
                let res = self.resolve_int_var(id, &ak);
                (SemaTy::Known(ak), res)
            }
            pair => pair,
        };
        if let (Some(ak), Some(ek)) = (a.as_known(), e.as_known())
            && ak != ek
        {
            self.ctx.err_mismatch(sp, what, ek, ak, label);
        }
    }

    pub(super) fn resolve_if_int_var(&mut self, ty: SemaTy) -> SemaTy {
        match self.refresh_sema_ty(&ty) {
            SemaTy::IntVar(id) => SemaTy::Known(self.resolve_int_var_fallback(id)),
            other => other,
        }
    }

    /// Checks `ex` expecting `Entity`, emitting `E0102` on mismatch.
    pub(super) fn require_entity(&mut self, ex: &ExprRef, msg: &str) {
        let raw = self.check_expr_ref(ex, Some(&MirType::Entity));
        let ty = self.resolve_if_int_var(raw);
        if let Some(k) = ty.as_known()
            && *k != MirType::Entity
        {
            self.ctx.err("E0102", ex.span(), msg, "expected `Entity`");
        }
    }

    /// Checks `ex` expecting `bool`, emitting `E0102` on mismatch.
    pub(super) fn require_bool(&mut self, ex: &ExprRef, what: &str) {
        let raw = self.check_expr_ref(ex, Some(&MirType::Bool));
        let ty = self.resolve_if_int_var(raw);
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
        let prev_narrow_len = self.narrowed_opt_cols.len();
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
        self.narrowed_opt_cols.truncate(prev_narrow_len);
        self.pop_scope();
        let refreshed_tail = self.refresh_sema_ty(&tail_ty);
        match &refreshed_tail {
            SemaTy::IntVar(id) => self.add_int_node(*id, key_of(blk)),
            _ => {
                self.ctx
                    .expr_types
                    .insert(key_of(blk), refreshed_tail.clone().into_mir());
            }
        }
        refreshed_tail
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
                    self.with_closure_ctrl_flow(Some("`spawn_batch`"), |this| {
                        this.check_spawn_body_with_opts(&sb, false, false);
                    });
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
                    if let Some(p) = first_child(&ce, SyntaxKind::Path) {
                        let path = path_text(&p);
                        if path != "observe" {
                            let comp_key = if let Some((fsm_name, _)) = path.split_once("::")
                                && self.ctx.fsms.contains_key(fsm_name)
                            {
                                fsm_name.to_owned()
                            } else {
                                path
                            };
                            self.warn_dense_churn(&comp_key, span_of(&p), "inserting");
                        }
                    }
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
                        && let Some(cinfo) = self.ctx.components.get(&cname).cloned()
                    {
                        if cinfo.readonly || cinfo.is_relation {
                            self.ctx.err(
                                "E0302",
                                span_of(&p),
                                format!(
                                    "cannot `remove` read-only component or relation `{cname}`"
                                ),
                                "read-only component or relation",
                            );
                        } else {
                            self.warn_dense_churn(&cname, span_of(&p), "removing");
                        }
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
                    let raw = self.check_expr_ref(ex, None);
                    let mty = self.resolve_if_int_var(raw);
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
                let inclusive = has_token(stmt, SyntaxKind::DotDotEq);
                let bounds: Vec<_> = expr_children(stmt).into_iter().take(2).collect();
                let loop_sema = if bounds.len() == 2 {
                    let start_ty = self.check_expr_ref(&bounds[0], None);
                    let start_hint = self.refresh_known(&start_ty);
                    let end_ty = self.check_expr_ref(&bounds[1], start_hint.as_ref());
                    let unified = self.unify_sema_pair(&start_ty, &end_ty);
                    let start_refreshed = self.refresh_sema_ty(&start_ty);
                    let end_refreshed = self.refresh_sema_ty(&end_ty);
                    if !unified.is_error() && !unified.is_int() {
                        self.ctx.err(
                            "E0102",
                            bounds[0].span(),
                            format!(
                                "`for` range bounds must be integer, found `{}`",
                                unified.canonical_name()
                            ),
                            "expected integer range bound",
                        );
                    } else if let (Some(st), Some(et)) =
                        (start_refreshed.as_known(), end_refreshed.as_known())
                        && st != et
                    {
                        self.ctx.err_mismatch(
                            bounds[1].span(),
                            "`for` range bound",
                            st,
                            et,
                            "mismatched range bound types",
                        );
                    }
                    unified
                } else {
                    for ex in &bounds {
                        let bty = self.check_expr_ref(ex, None);
                        if !bty.is_error() && !bty.is_int() {
                            self.ctx.err(
                                "E0102",
                                ex.span(),
                                format!(
                                    "`for` range bound must be integer, found `{}`",
                                    bty.canonical_name()
                                ),
                                "expected integer range bound",
                            );
                        }
                    }
                    SemaTy::Known(MirType::I32)
                };
                let prev_mult = self.static_loop_multiplier;
                let mut inner_mult: Option<u128> = None;
                if bounds.len() == 2 {
                    let vars = &self.vars;
                    let res_params = &self.res_params;
                    let query_scopes = &self.query_scopes;
                    let event_payload = &self.event_payload;
                    let event_target = &self.event_target;
                    let is_local = |name: &str| {
                        vars.iter().rev().any(|(_, n, _)| n == name)
                            || res_params.iter().any(|(b, _, _, _)| b == name)
                            || query_scopes.iter().any(|q| q.cursor_name == name)
                            || event_payload.as_ref().is_some_and(|(n, _)| n == name)
                            || event_target.as_deref() == Some(name)
                    };
                    let s_val = self.ctx.eval_const_i128(&bounds[0], &is_local);
                    let e_val = self.ctx.eval_const_i128(&bounds[1], &is_local);
                    if let (Some(s), Some(e)) = (s_val, e_val) {
                        let raw_trips = if inclusive {
                            e.saturating_sub(s).saturating_add(1)
                        } else {
                            e.saturating_sub(s)
                        };
                        let trips: u128 = if raw_trips <= 0 { 0 } else { raw_trips as u128 };
                        let early_exit = first_child(stmt, SyntaxKind::Block)
                            .is_some_and(|blk| has_direct_loop_exit(&blk));
                        if let Some(pm) = prev_mult {
                            let total_trips = pm.saturating_mul(trips);
                            if total_trips > u128::from(self.fuel_limit) {
                                if !early_exit {
                                    self.ctx.err_help(
                                        "E0205",
                                        span_of(stmt),
                                        format!(
                                            "constant `for` loop trip count ({total_trips}) exceeds fuel limit ({})",
                                            self.fuel_limit
                                        ),
                                        "exceeds static fuel budget",
                                        "reduce loop bounds or add `@fuel(N)` to the enclosing `sys`/`on`/`fsm`",
                                    );
                                }
                            } else if !early_exit && let Ok(trips_u32) = u32::try_from(trips) {
                                self.ctx
                                    .static_for_trips
                                    .insert(SyntaxNodePtr::new(stmt), trips_u32);
                            }
                            inner_mult = Some(total_trips);
                        }
                    }
                }
                self.static_loop_multiplier = inner_mult;
                self.loop_depth += 1;
                self.push_scope();
                if let Some(vt) = var_tok {
                    self.insert_var_sema(
                        vt.text().to_owned(),
                        loop_sema,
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
                self.static_loop_multiplier = prev_mult;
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
                if let Some(ctx_label) = self.return_forbid_ctx {
                    self.ctx.err_help(
                        "E0002",
                        span_of(stmt),
                        format!("`return` is not allowed inside {ctx_label}"),
                        "misplaced `return`",
                        "move early `return` outside this closure/predicate or return a value from an `if`/`match` branch",
                    );
                }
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

    /// Type-checks `let [mut] (name | Pattern) [: Type] = expr [else { ... }];`.
    fn check_let_stmt(&mut self, stmt: &SyntaxNode) {
        let ann_ty =
            first_child(stmt, SyntaxKind::Type).map(|t| self.ctx.resolve_type_node_sema(&t, false));
        let hint = ann_ty.as_ref().and_then(SemaTy::as_known);
        let pat_node = first_child(stmt, SyntaxKind::Pattern);
        let opt_info = if let Some(ref pat) = pat_node
            && (non_trivia_tokens(pat)
                .next()
                .is_some_and(|t| t.text() == "Some")
                || first_child(pat, SyntaxKind::Path).is_some_and(|p| path_text(&p) == "None"))
            && let Some(ExprRef::Node(cn)) = nth_expr_child(stmt, 0)
        {
            let inner = super::expr::unwrap_parens_node(cn);
            if matches!(inner.kind(), SyntaxKind::FieldExpr | SyntaxKind::Path) {
                self.resolve_opt_col_ref(&inner)
            } else {
                None
            }
        } else {
            None
        };
        let init_ty = if let Some(ref info) = opt_info {
            if let Some(ex) = nth_expr_child(stmt, 0) {
                let _ = self.check_expr_ref(&ex, None);
            }
            SemaTy::Known(MirType::Option(Box::new(info.inner_ty.clone())))
        } else {
            nth_expr_child(stmt, 0).map_or(SemaTy::Error, |ex| self.check_expr_ref(&ex, hint))
        };
        if let Some(ref ann) = ann_ty {
            self.expect_ty(
                &init_ty,
                ann,
                span_of(stmt),
                "mismatched `let` type",
                "type mismatch",
            );
        }
        let final_sema = ann_ty.unwrap_or_else(|| self.refresh_sema_ty(&init_ty));
        if matches!(final_sema.as_known(), Some(MirType::OpaqueResource(_))) {
            self.ctx.err_help(
                "E0103",
                span_of(stmt),
                "opaque host resource cannot be copied or bound into a `let` variable",
                "opaque resource cannot be moved or copied",
                "pass `&res` or `&mut res` directly into `extern fn` calls",
            );
        }
        match &final_sema {
            SemaTy::IntVar(id) => self.add_int_node(*id, key_of(stmt)),
            _ => {
                self.ctx
                    .expr_types
                    .insert(key_of(stmt), final_sema.clone().into_mir());
            }
        }

        let else_blk = if has_token(stmt, SyntaxKind::KwElse) {
            stmt.children_with_tokens()
                .skip_while(|el| el.kind() != SyntaxKind::KwElse)
                .find_map(|el| el.into_node().filter(|n| n.kind() == SyntaxKind::Block))
        } else {
            None
        };
        if let Some(ref eb) = else_blk {
            let else_ty = self.check_block(eb, None);
            if !else_ty.is_never() && !else_ty.is_error() {
                self.ctx.err_help(
                    "E0102",
                    span_of(eb),
                    "`else` block of `let ... else` must diverge",
                    "expected diverging block (`return`, `break`, or `continue`)",
                    "ensure every path in the `else` block returns, breaks, or continues",
                );
            }
        }

        if let Some(pat) = pat_node {
            let scrut_mir = self.resolve_if_int_var(final_sema).as_known().cloned();
            if let Some(info) = opt_info {
                let (cov, direct_var) =
                    self.check_pattern_node(&pat, scrut_mir.as_ref(), false, false);
                if else_blk.is_none()
                    && let Some(ref sm) = scrut_mir
                    && !super::expr::is_pattern_irrefutable(&cov, sm)
                {
                    self.ctx.err_help(
                        "E0102",
                        span_of(&pat),
                        "refutable pattern in local `let` binding",
                        "pattern may fail to match",
                        "add an `else { return; }` block for refutable patterns",
                    );
                }
                let is_some_pat = non_trivia_tokens(&pat)
                    .next()
                    .is_some_and(|t| t.text() == "Some");
                let is_none_pat =
                    first_child(&pat, SyntaxKind::Path).is_some_and(|p| path_text(&p) == "None");
                if is_some_pat {
                    self.narrowed_opt_cols.push((
                        info.scope_depth,
                        info.cursor_name.clone(),
                        info.binding_name.clone(),
                    ));
                }
                if let Some((bname, bsp)) = direct_var {
                    self.ctx
                        .query_opt_aliases
                        .insert(key_of(stmt), bname.clone());
                    let is_mut = info.mutable;
                    self.insert_var(bname, info.inner_ty.clone(), is_mut, bsp, false, Some(info));
                } else if is_some_pat {
                    let inner_is_wild = first_child(&pat, SyntaxKind::Pattern)
                        .and_then(|ip| first_child(&ip, SyntaxKind::Path))
                        .is_some_and(|p| {
                            path_text(&p) == "_"
                                && p.parent().is_some_and(|par| par.children().count() == 1)
                        });
                    if inner_is_wild {
                        self.ctx
                            .query_opt_aliases
                            .insert(key_of(stmt), "_".to_owned());
                    } else {
                        self.ctx.err(
                            "E0201",
                            span_of(&pat),
                            "optional query column `let ... else` only supports `Some(binding)`, `Some(_)`, or `None`",
                            "nested pattern not allowed on `?&T` column",
                        );
                    }
                } else if is_none_pat {
                    self.ctx
                        .query_opt_aliases
                        .insert(key_of(stmt), "__none__".to_owned());
                }
            } else {
                let cov = self.check_let_pattern(&pat, scrut_mir.as_ref());
                if else_blk.is_none()
                    && let Some(ref sm) = scrut_mir
                    && !super::expr::is_pattern_irrefutable(&cov, sm)
                {
                    self.ctx.err_help(
                        "E0102",
                        span_of(&pat),
                        "refutable pattern in local `let` binding",
                        "pattern may fail to match",
                        "add an `else { return; }` block for refutable patterns",
                    );
                }
            }
        } else {
            let mut toks = non_trivia_tokens(stmt);
            let _ = toks.next(); // `let`
            let mutable = has_token(stmt, SyntaxKind::KwMut);
            let name_tok = toks.find(|t| t.kind() == SyntaxKind::Ident);
            if let Some(nt) = name_tok {
                self.insert_var_sema(
                    nt.text().to_owned(),
                    final_sema,
                    mutable,
                    token_span(&nt),
                    false,
                    None,
                );
            }
        }
    }

    /// Type-checks `lhs op= rhs;` assignments (including `vec *= f32` / `vec /= f32`) or expr statements.
    fn check_assign_or_expr_stmt(&mut self, stmt: &SyntaxNode) {
        match two_expr_children(stmt) {
            (Some(lhs), Some(rhs)) => {
                let lhs_ty = self.check_lvalue(&lhs);
                let rhs_hint = self.refresh_known(&lhs_ty);
                let rhs_ty = self.check_expr_ref(&rhs, rhs_hint.as_ref());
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
                let lhs_refreshed = self.refresh_sema_ty(&lhs_ty);
                let rhs_refreshed = self.refresh_sema_ty(&rhs_ty);
                if let (Some(op), Some(lt), Some(rt)) = (
                    assign_op,
                    lhs_refreshed.as_known(),
                    rhs_refreshed.as_known(),
                ) && op != SyntaxKind::Eq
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
                let raw = self.check_expr_ref(ev_ex, None);
                let ety = self.resolve_if_int_var(raw);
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
                let raw = self.check_expr_ref(ev_ex, None);
                let ety = self.resolve_if_int_var(raw);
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
            let raw = self.check_expr_ref(a, None);
            let ty = self.resolve_if_int_var(raw);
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

    /// Recursively checks component initializers, prefab spreads, and nested `children [...]` inside `spawn`.
    pub(super) fn check_spawn_body(&mut self, sb: &SyntaxNode) {
        self.check_spawn_body_with_opts(sb, true, false);
    }

    /// Checks a `SpawnBody`, rejecting `children [...]` and child-bearing prefabs when `!allow_children` (`spawn_batch`),
    /// and rejecting duplicate direct components when `reject_dup_comps` (`prefab`).
    pub(super) fn check_spawn_body_with_opts(
        &mut self,
        sb: &SyntaxNode,
        allow_children: bool,
        reject_dup_comps: bool,
    ) {
        for sp_node in children_of(sb, SyntaxKind::PrefabSpread) {
            let Some(p) = first_child(&sp_node, SyntaxKind::Path) else {
                continue;
            };
            let name = path_text(&p);
            if let Some(pinfo) = self.ctx.prefabs.get(&name).cloned() {
                self.ctx.used_items.insert(name.clone());
                let args = first_child(&sp_node, SyntaxKind::ArgList)
                    .map(|al| expr_children(&al))
                    .unwrap_or_default();
                let param_tys: Vec<MirType> =
                    pinfo.params.iter().map(|(_, t, _)| t.clone()).collect();
                self.check_call_args(
                    &args,
                    &param_tys,
                    span_of(&sp_node),
                    &format!("prefab `{name}`"),
                    "E0102",
                    ("wrong argument count", "argument type mismatch"),
                );
                if !allow_children && pinfo.has_children {
                    self.ctx.err(
                        "E0201",
                        span_of(&sp_node),
                        format!(
                            "`spawn_batch` cannot spread prefab `{name}` containing `children [...]`"
                        ),
                        "`children [...]` not supported in `spawn_batch`",
                    );
                }
            } else {
                self.ctx.err_unknown(span_of(&p), "prefab", &name);
            }
        }
        let mut seen_direct_comps: HashSet<String> = HashSet::new();
        for ce in children_of(sb, SyntaxKind::CompInitEntry) {
            if let Some(p) = first_child(&ce, SyntaxKind::Path) {
                let path = path_text(&p);
                if path == "observe" {
                    if !allow_children {
                        self.ctx.err(
                            "E0201",
                            span_of(&ce),
                            "`observe(...)` is not supported inside `spawn_batch`",
                            "`observe(...)` forbidden in `spawn_batch`",
                        );
                    }
                    self.check_comp_init(&ce);
                    continue;
                }
                let comp_key = if path == "EntityName" || path == "DespawnOnExit" {
                    path
                } else if let Some((fsm_name, _)) = path.split_once("::")
                    && self.ctx.fsms.contains_key(fsm_name)
                {
                    fsm_name.to_owned()
                } else {
                    path
                };
                if reject_dup_comps && !seen_direct_comps.insert(comp_key.clone()) {
                    self.ctx.err(
                        "E0303",
                        span_of(&ce),
                        format!("duplicate component `{comp_key}` in spawn body"),
                        "duplicate component in same block",
                    );
                }
            }
            self.check_comp_init(&ce);
        }
        if let Some(cb) = first_child(sb, SyntaxKind::ChildrenBlock) {
            if !allow_children {
                self.ctx.err(
                    "E0201",
                    span_of(&cb),
                    "`children [...]` is not supported inside `spawn_batch`",
                    "`children [...]` forbidden in `spawn_batch`",
                );
            }
            for child_sb in children_of(&cb, SyntaxKind::SpawnBody) {
                self.check_spawn_body_with_opts(&child_sb, true, reject_dup_comps);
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
                "observe" => {
                    if args.len() != 1 {
                        self.ctx.err(
                            "E0102",
                            span_of(ce),
                            "`observe(handler)` expects 1 template observer handler argument",
                            "expected 1 handler argument",
                        );
                    } else if let ExprRef::Node(hnode) = &args[0]
                        && hnode.kind() == SyntaxKind::Path
                    {
                        let hname = path_text(hnode);
                        if self.ctx.obs_templates.contains_key(&hname) {
                            self.ctx.used_items.insert(hname);
                        } else {
                            self.ctx.err(
                                "E0101",
                                span_of(hnode),
                                format!("unknown observer template `{hname}` in `observe(...)`"),
                                "expected `on Name(ev: EntityEvent, ...)` template",
                            );
                        }
                    } else {
                        self.ctx.err(
                            "E0102",
                            args[0].span(),
                            "`observe(...)` argument must be a named template observer path",
                            "expected template observer name",
                        );
                    }
                }
                _ => self.ctx.err(
                    "E0101",
                    span_of(&p),
                    format!("unknown tuple component initializer `{path}(...)`"),
                    "only `EntityName(...)`, `DespawnOnExit(...)`, and `observe(...)` take arguments",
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
                return;
            }
            if let Some(MirType::TaggedEnum { variants, .. }) =
                self.ctx.tagged_enums.get(fsm_name).cloned()
                && let Some(ev) = variants.iter().find(|v| v.name == var_name)
            {
                if let Some(fil) = first_child(ce, SyntaxKind::FieldInitList) {
                    if ev.fields.is_empty() {
                        self.ctx.err(
                            "E0102",
                            span_of(&fil),
                            format!("unit variant `{fsm_name}::{var_name}` does not take fields"),
                            "unexpected fields",
                        );
                    } else {
                        self.check_field_init_list(&fil, &ev.fields, &path);
                    }
                } else if !ev.fields.is_empty() {
                    self.ctx.err(
                        "E0102",
                        span_of(&p),
                        format!("variant `{fsm_name}::{var_name}` requires `{{ ... }}` fields"),
                        "missing variant fields",
                    );
                }
            } else if let Some(fil) = first_child(ce, SyntaxKind::FieldInitList) {
                self.ctx.err(
                    "E0102",
                    span_of(&fil),
                    format!("unit variant `{fsm_name}::{var_name}` does not take fields"),
                    "unexpected fields",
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
                let (ty, iv) = (v.ty.clone(), v.int_var);
                let vty = self.var_sema_ty(ty, iv);
                self.expect_ty(
                    &vty,
                    &SemaTy::Known(fty.clone()),
                    span_of(&fi),
                    &format!("shorthand field `{fname}`"),
                    "type mismatch",
                );
            } else if let Some((cty, _, _)) = self.ctx.const_vals.get(fname).cloned() {
                self.ctx.used_items.insert(fname.to_owned());
                self.expect_ty(
                    &SemaTy::Known(cty),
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

/// Returns `true` if `node` contains a direct `break` or `return` statement outside inner loops or closures.
fn has_direct_loop_exit(node: &SyntaxNode) -> bool {
    for child in node.children() {
        match child.kind() {
            SyntaxKind::BreakStmt | SyntaxKind::ReturnStmt => return true,
            SyntaxKind::ForStmt | SyntaxKind::Closure => {}
            _ if has_direct_loop_exit(&child) => return true,
            _ => {}
        }
    }
    false
}
