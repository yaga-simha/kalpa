//! Semantic body checker for `fn`, `sys`, `on`, `fsm`, `schedule`, fluent chains, and statements.

use std::collections::{HashMap, HashSet};

use super::{
    CallTarget, MAX_ARRAY_LEN, MAX_POD_BYTES, MethodTarget, SemaCtx, binary_op_kind,
    checked_pod_option_size, checked_type_weight, diag_err, has_attr, is_expr_kind, key_of,
    parse_float_f64, parse_int_u64, token_key, unescape_str,
};
use crate::diagnostic::{Diagnostic, Severity};
use crate::mir::types::{
    GlobalTransformMethodKind, InlineStrMethodKind, InputMethodKind, IntrinsicKind, MirField,
    MirType, OptionMethodKind, kratu_key_bit, kratu_mouse_button_bit,
};
use crate::syntax::{
    SyntaxKind, SyntaxNode, SyntaxToken, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

#[derive(Clone, Debug)]
pub(crate) enum ExprRef {
    Node(SyntaxNode),
    Tok(SyntaxToken),
}

impl ExprRef {
    pub(crate) fn span(&self) -> core::ops::Range<usize> {
        match self {
            Self::Node(n) => span_of(n),
            Self::Tok(t) => usize::from(t.text_range().start())..usize::from(t.text_range().end()),
        }
    }
}

pub(crate) fn expr_children_after_lparen(node: &SyntaxNode) -> Vec<ExprRef> {
    let mut after_lp = false;
    node.children_with_tokens()
        .filter_map(|e| match e {
            rowan::NodeOrToken::Token(ref t) if t.kind() == SyntaxKind::LParen => {
                after_lp = true;
                None
            }
            rowan::NodeOrToken::Node(n) if after_lp && is_expr_kind(n.kind()) => {
                Some(ExprRef::Node(n))
            }
            rowan::NodeOrToken::Token(t)
                if after_lp
                    && matches!(
                        t.kind(),
                        SyntaxKind::IntLit
                            | SyntaxKind::FloatLit
                            | SyntaxKind::StringLit
                            | SyntaxKind::KwTrue
                            | SyntaxKind::KwFalse
                    ) =>
            {
                Some(ExprRef::Tok(t))
            }
            _ => None,
        })
        .collect()
}

pub(crate) fn paths_before_lparen(node: &SyntaxNode) -> Vec<SyntaxNode> {
    let mut out = Vec::new();
    for e in node.children_with_tokens() {
        match e {
            rowan::NodeOrToken::Token(t) if t.kind() == SyntaxKind::LParen => break,
            rowan::NodeOrToken::Node(n) if n.kind() == SyntaxKind::Path => out.push(n),
            _ => {}
        }
    }
    out
}

pub(crate) fn pattern_binding_token(pat: &SyntaxNode) -> Option<SyntaxToken> {
    pat.descendants_with_tokens()
        .filter_map(|e| e.into_token())
        .filter(|t| t.kind() == SyntaxKind::Ident && t.text() != "Some")
        .last()
}

pub(crate) fn expr_children(node: &SyntaxNode) -> Vec<ExprRef> {
    node.children_with_tokens()
        .filter_map(|e| match e {
            rowan::NodeOrToken::Node(n) if is_expr_kind(n.kind()) => Some(ExprRef::Node(n)),
            rowan::NodeOrToken::Token(t)
                if matches!(
                    t.kind(),
                    SyntaxKind::IntLit
                        | SyntaxKind::FloatLit
                        | SyntaxKind::StringLit
                        | SyntaxKind::KwTrue
                        | SyntaxKind::KwFalse
                ) =>
            {
                Some(ExprRef::Tok(t))
            }
            _ => None,
        })
        .collect()
}

#[derive(Clone, Debug)]
struct VarInfo {
    ty: MirType,
    mutable: bool,
    used: bool,
    decl_span: core::ops::Range<usize>,
    is_param: bool,
    opt_col: Option<OptColInfo>,
}

#[derive(Clone, Debug)]
struct OptColInfo {
    mutable: bool,
    inner_ty: MirType,
}

#[derive(Clone, Debug)]
struct QueryTermInfo {
    binding: String,
    comp_name: String,
    mutable: bool,
    optional: bool,
    is_entity: bool,
    ty: MirType,
}

#[derive(Clone, Debug)]
struct QueryScope {
    is_message: bool,
    cursor_name: String,
    allow_implicit_entity: bool,
    terms: Vec<QueryTermInfo>,
    msg_name: String,
    msg_fields: Vec<MirField>,
}

struct BodyChecker<'a, 'b> {
    ctx: &'a mut SemaCtx<'b>,
    in_pure_fn: bool,
    has_par_attr: bool,
    res_params: Vec<(String, String, bool, core::ops::Range<usize>)>,
    vars: Vec<HashMap<String, VarInfo>>,
    query_scopes: Vec<QueryScope>,
    event_payload: Option<(String, MirType)>,
    event_target: Option<String>,
    loop_depth: u32,
    expected_ret: MirType,
    sent_msgs: HashSet<String>,
    read_msgs: HashSet<String>,
    in_par_chain: bool,
    has_entity_cmds: bool,
}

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
        check_schedule(ctx, &sc);
    }
}

fn check_fn(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let Some(tok) = tokens_non_trivia(node)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
    else {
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
        let actual = bc.check_block(&blk, &sig.ret);
        if sig.ret != MirType::Unit && actual != sig.ret && actual != MirType::Unit {
            bc.ctx.diags.push(diag_err(
                "E0102",
                span_of(&blk),
                format!(
                    "mismatched return type in `fn {name}`: expected `{}`, found `{}`",
                    sig.ret.canonical_name(),
                    actual.canonical_name()
                ),
                "type mismatch",
                None,
            ));
        }
    }
    bc.pop_scope();
}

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
        bc.check_block(&blk, &MirType::Unit);
    }
    bc.pop_scope();
    for m in &bc.sent_msgs {
        if bc.read_msgs.contains(m) {
            bc.ctx.diags.push(diag_err(
                "E0201",
                span_of(node),
                format!("system cannot both send and read `message {m}`"),
                "send + read conflict on same message",
                Some("split producer and consumer into separate systems in a `chain`"),
            ));
        }
    }
}

fn check_obs(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let toks = tokens_non_trivia(node);
    let mut is_add = false;
    let mut is_remove = false;
    if toks.get(1).is_some_and(|t| {
        t.text() == "add" && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
    }) {
        is_add = true;
    } else if toks.get(1).is_some_and(|t| {
        t.text() == "remove" && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
    }) {
        is_remove = true;
    }

    let Some(p) = first_child(node, SyntaxKind::Path) else {
        return;
    };
    let target_name = path_text(&p);
    let mut ev_bind: Option<(String, MirType)> = None;
    let mut tgt_bind: Option<String> = None;

    if is_add || is_remove {
        if !ctx.components.contains_key(&target_name) {
            ctx.diags.push(diag_err(
                "E0101",
                span_of(&p),
                format!("unknown component `{target_name}` in lifecycle observer"),
                "undeclared component/tag",
                None,
            ));
        } else {
            ctx.used_items.insert(target_name);
        }
        // First Ident inside `(...)` after `>` is entity target param
        let mut after_gt = false;
        for t in toks {
            if t.kind() == SyntaxKind::Gt {
                after_gt = true;
            } else if after_gt && t.kind() == SyntaxKind::Ident {
                tgt_bind = Some(t.text().to_owned());
                break;
            }
        }
    } else if let Some(ev) = ctx.events.get(&target_name).cloned() {
        ctx.used_items.insert(target_name.clone());
        let mut after_lp = false;
        let mut idents_before_colon = Vec::new();
        for t in toks {
            if t.kind() == SyntaxKind::LParen {
                after_lp = true;
            } else if after_lp {
                if t.kind() == SyntaxKind::Colon {
                    break;
                }
                if t.kind() == SyntaxKind::Ident {
                    idents_before_colon.push(t.text().to_owned());
                }
            }
        }
        let has_target_param = has_token(node, SyntaxKind::Colon)
            && tokens_non_trivia(node).windows(3).any(|w| {
                w[0].kind() == SyntaxKind::Ident
                    && w[1].kind() == SyntaxKind::Colon
                    && w[2].text() == "Entity"
            });
        if ev.def.is_entity_event != has_target_param {
            ctx.diags.push(diag_err(
                "E0403",
                span_of(node),
                if ev.def.is_entity_event {
                    format!(
                        "`entity event {target_name}` observer must declare `(ev, target: Entity)`"
                    )
                } else {
                    format!("global `event {target_name}` observer cannot declare `target: Entity`")
                },
                "observer/event target mismatch",
                None,
            ));
        }
        if let Some(ev_name) = idents_before_colon.first() {
            let ev_ty = MirType::Struct {
                name: ev.def.name.clone(),
                size: ev.def.size,
                align: ev.def.align,
                fields: ev.def.fields,
            };
            ev_bind = Some((ev_name.clone(), ev_ty));
        }
        if has_target_param && idents_before_colon.len() >= 2 {
            tgt_bind = Some(idents_before_colon[1].clone());
        }
    } else {
        ctx.diags.push(diag_err(
            "E0101",
            span_of(&p),
            format!("unknown event `{target_name}` in `on` observer"),
            "undeclared event",
            None,
        ));
    }

    let res_params = check_sys_params(
        ctx,
        first_child(node, SyntaxKind::SysParamList)
            .as_ref()
            .or(Some(node)),
    );
    let mut bc = BodyChecker::new(ctx, false, false, res_params, MirType::Unit);
    bc.event_payload = ev_bind;
    bc.event_target = tgt_bind;
    bc.push_scope();
    if let Some(blk) = first_child(node, SyntaxKind::Block) {
        bc.check_block(&blk, &MirType::Unit);
    }
    bc.pop_scope();
}

fn check_fsm(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    let Some(tok) = tokens_non_trivia(node)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
    else {
        return;
    };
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

    for tr in children_of(node, SyntaxKind::FsmTransition) {
        let tr_toks = tokens_non_trivia(&tr);
        // `transition From -> To when ...`
        if let (Some(from_t), Some(to_t)) = (tr_toks.get(1), tr_toks.get(3)) {
            if !valid_vars.contains(from_t.text()) {
                bc.ctx.diags.push(diag_err(
                    "E0108",
                    usize::from(from_t.text_range().start())
                        ..usize::from(from_t.text_range().end()),
                    format!(
                        "unknown state `{}` in `fsm {fsm_name}` transition",
                        from_t.text()
                    ),
                    "undeclared variant",
                    None,
                ));
            }
            if !valid_vars.contains(to_t.text()) {
                bc.ctx.diags.push(diag_err(
                    "E0108",
                    usize::from(to_t.text_range().start())..usize::from(to_t.text_range().end()),
                    format!(
                        "unknown state `{}` in `fsm {fsm_name}` transition",
                        to_t.text()
                    ),
                    "undeclared variant",
                    None,
                ));
            }
        }
        // `when [|c|] ExprNoStruct`
        let mut cursor_name = "c".to_owned();
        if tr_toks.iter().any(|t| t.kind() == SyntaxKind::Pipe)
            && let Some(pos) = tr_toks.iter().position(|t| t.kind() == SyntaxKind::Pipe)
            && let Some(id) = tr_toks.get(pos + 1)
        {
            cursor_name = id.text().to_owned();
        }
        if let Some(when_expr) = expr_children(&tr).into_iter().next() {
            bc.query_scopes.push(QueryScope {
                is_message: false,
                cursor_name,
                allow_implicit_entity: true,
                terms: q_terms.clone(),
                msg_name: String::new(),
                msg_fields: Vec::new(),
            });
            bc.push_scope();
            let wt = bc.check_expr_ref(&when_expr, &MirType::Bool);
            if wt != MirType::Bool {
                bc.ctx.diags.push(diag_err(
                    "E0102",
                    when_expr.span(),
                    format!(
                        "`fsm` `when` condition must be `bool`, found `{}`",
                        wt.canonical_name()
                    ),
                    "expected `bool`",
                    None,
                ));
            }
            bc.pop_scope();
            bc.query_scopes.pop();
        }
        if let Some(cl) = first_child(&tr, SyntaxKind::Closure) {
            let cl_cursor = tokens_non_trivia(&cl)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map_or_else(|| "c".to_owned(), |t| t.text().to_owned());
            bc.query_scopes.push(QueryScope {
                is_message: false,
                cursor_name: cl_cursor,
                allow_implicit_entity: true,
                terms: q_terms.clone(),
                msg_name: String::new(),
                msg_fields: Vec::new(),
            });
            bc.push_scope();
            if let Some(blk) = first_child(&cl, SyntaxKind::Block) {
                bc.check_block(&blk, &MirType::Unit);
            } else if let Some(ex) = expr_children(&cl).into_iter().next() {
                bc.check_expr_ref(&ex, &MirType::Unit);
            }
            bc.pop_scope();
            bc.query_scopes.pop();
        }
    }
}

fn check_sys_params(
    ctx: &mut SemaCtx<'_>,
    list: Option<&SyntaxNode>,
) -> Vec<(String, String, bool, core::ops::Range<usize>)> {
    let mut out = Vec::new();
    let Some(list) = list else { return out };
    let mut seen_res: HashMap<String, (bool, core::ops::Range<usize>)> = HashMap::new();
    for (idx, sp_node) in children_of(list, SyntaxKind::SysParam)
        .into_iter()
        .enumerate()
    {
        let toks = tokens_non_trivia(&sp_node);
        let binding = toks
            .first()
            .map_or_else(String::new, |t| t.text().to_owned());
        let mutable = has_token(&sp_node, SyntaxKind::KwMut);
        let Some(p) = first_child(&sp_node, SyntaxKind::Path) else {
            continue;
        };
        let res_name = path_text(&p);
        let sp = span_of(&sp_node);
        if let Some(rinfo) = ctx.resources.get(&res_name).cloned() {
            ctx.used_items.insert(res_name.clone());
            if mutable && rinfo.readonly {
                ctx.diags.push(diag_err(
                    "E0302",
                    sp.clone(),
                    format!("cannot mutably borrow read-only resource `{res_name}`"),
                    "read-only host resource",
                    Some("change `&mut` to `&`"),
                ));
            }
            if let Some((prev_mut, prev_sp)) = seen_res.get(&res_name) {
                if *prev_mut || mutable {
                    ctx.diags.push(Diagnostic {
                        code: "E0201",
                        severity: Severity::Error,
                        span: sp.clone(),
                        message: format!("conflicting resource borrow on `{res_name}`"),
                        label: "mutable borrow conflicts with earlier borrow".into(),
                        secondary: Some((prev_sp.clone(), "earlier borrow declared here".into())),
                        help: Some("merge both parameters into a single `&mut` parameter".into()),
                    });
                }
            } else {
                seen_res.insert(res_name.clone(), (mutable, sp.clone()));
            }
        } else {
            ctx.diags.push(diag_err(
                "E0101",
                span_of(&p),
                format!("unknown resource `{res_name}`"),
                "undeclared resource",
                None,
            ));
        }
        ctx.res_access_indices.insert(key_of(&sp_node), idx as u32);
        out.push((binding, res_name, mutable, sp));
    }
    out
}

fn check_schedule(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    if let Some(sref) = first_child(node, SyntaxKind::SchedRef) {
        let sched_kw = tokens_non_trivia(&sref)
            .first()
            .map_or_else(String::new, |t| t.text().to_owned());
        if matches!(sched_kw.as_str(), "OnEnter" | "OnExit") {
            if let Some(p) = first_child(&sref, SyntaxKind::Path) {
                let txt = path_text(&p);
                validate_state_variant_path(ctx, &txt, span_of(&p));
            } else {
                ctx.diags.push(diag_err(
                    "E0002",
                    span_of(&sref),
                    format!("`{sched_kw}` requires `(State::Variant)`"),
                    "missing state variant",
                    None,
                ));
            }
        } else if !matches!(
            sched_kw.as_str(),
            "Startup" | "PreUpdate" | "Update" | "FixedUpdate" | "PostUpdate" | "Last"
        ) {
            ctx.diags.push(diag_err(
                "E0101",
                span_of(&sref),
                format!("unknown Bevy schedule `{sched_kw}`"),
                "expected `Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`, `OnEnter(...)`, or `OnExit(...)`",
                None,
            ));
        }
    }
    for m in children_of(node, SyntaxKind::SchedMod) {
        check_sched_mod(ctx, &m);
    }
    for ch in children_of(node, SyntaxKind::SchedNode) {
        check_sched_node(ctx, &ch, false);
    }
}

fn check_sched_mod(ctx: &mut SemaCtx<'_>, node: &SyntaxNode) {
    if let Some(in_st) = first_child(node, SyntaxKind::InStateExpr)
        && let Some(p) = first_child(&in_st, SyntaxKind::Path)
    {
        validate_state_variant_path(ctx, &path_text(&p), span_of(&p));
    }
}

fn check_sched_node(ctx: &mut SemaCtx<'_>, node: &SyntaxNode, in_chain: bool) {
    let toks = tokens_non_trivia(node);
    let first = toks.first().map_or("", |t| t.text());
    if first == "set" || first == "chain" {
        if let Some(name_tok) = toks.get(1) {
            ctx.schedule_sets.insert(name_tok.text().to_owned());
        }
        for m in children_of(node, SyntaxKind::SchedMod) {
            check_sched_mod(ctx, &m);
        }
        let child_in_chain = in_chain || first == "chain";
        for ch in children_of(node, SyntaxKind::SchedNode) {
            check_sched_node(ctx, &ch, child_in_chain);
        }
        return;
    }

    let is_once = has_token(node, SyntaxKind::KwOnce);
    let mods = children_of(node, SyntaxKind::SchedMod);
    if is_once && (in_chain || !mods.is_empty()) {
        ctx.diags.push(diag_err(
            "E0208",
            span_of(node),
            "`once` cannot be placed inside a `chain` or given mid-schedule `before`/`after`/`when` modifiers",
            "invalid `once` placement",
            Some("place `once name` or `once(pre) name` directly inside `schedule Sched { ... }`"),
        ));
    }
    for m in mods {
        check_sched_mod(ctx, &m);
    }
    if let Some(p) = first_child(node, SyntaxKind::Path) {
        let sys_name = path_text(&p);
        let imported = sys_name
            .rsplit_once("::")
            .is_some_and(|(m, _)| ctx.imports.iter().any(|imp| imp == m));
        if ctx.local_systems.contains_key(&sys_name) {
            ctx.scheduled_systems.insert(sys_name);
        } else if ctx.fsms.contains_key(&sys_name)
            || ctx.extern_systems.contains(&sys_name)
            || imported
        {
            ctx.used_items.insert(sys_name);
        } else {
            ctx.diags.push(diag_err(
                "E0101",
                span_of(&p),
                format!("unknown system `{sys_name}` in `schedule`"),
                "undeclared `sys`, `fsm`, or `extern sys`",
                None,
            ));
        }
    }
}

fn validate_state_variant_path(
    ctx: &mut SemaCtx<'_>,
    path: &str,
    sp: core::ops::Range<usize>,
) -> Option<(String, u32)> {
    let Some((st_name, var_name)) = path.split_once("::") else {
        ctx.diags.push(diag_err(
            "E0101",
            sp,
            format!("expected `State::Variant`, found `{path}`"),
            "invalid state path",
            None,
        ));
        return None;
    };
    if let Some(st) = ctx.states.get(st_name) {
        ctx.used_items.insert(st_name.to_owned());
        if let Some(idx) = st.variants.iter().position(|v| v == var_name) {
            return Some((st_name.to_owned(), idx as u32));
        }
        ctx.diags.push(diag_err(
            "E0101",
            sp,
            format!("unknown variant `{var_name}` on state `{st_name}`"),
            "undeclared variant",
            None,
        ));
    } else {
        ctx.diags.push(diag_err(
            "E0101",
            sp,
            format!("unknown state `{st_name}`"),
            "undeclared `state` or `substate`",
            None,
        ));
    }
    None
}

impl<'a, 'b> BodyChecker<'a, 'b> {
    fn new(
        ctx: &'a mut SemaCtx<'b>,
        in_pure_fn: bool,
        has_par_attr: bool,
        res_params: Vec<(String, String, bool, core::ops::Range<usize>)>,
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
        }
    }

    fn push_scope(&mut self) {
        self.vars.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        if let Some(scope) = self.vars.pop() {
            let mut unused: Vec<_> = scope
                .into_iter()
                .filter(|(k, v)| !v.used && !v.is_param && !k.starts_with('_'))
                .collect();
            unused.sort_by_key(|(_, v)| v.decl_span.start);
            for (name, info) in unused {
                self.ctx.diags.push(Diagnostic {
                    code: "W0102",
                    severity: Severity::Warning,
                    span: info.decl_span,
                    message: format!("unused local variable `{name}`"),
                    label: "never read".into(),
                    secondary: None,
                    help: Some("prefix with `_` or remove unused binding".into()),
                });
            }
        }
    }

    fn insert_var(
        &mut self,
        name: String,
        ty: MirType,
        mutable: bool,
        decl_span: core::ops::Range<usize>,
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

    fn lookup_var_mut(&mut self, name: &str) -> Option<&mut VarInfo> {
        for scope in self.vars.iter_mut().rev() {
            if let Some(v) = scope.get_mut(name) {
                return Some(v);
            }
        }
        None
    }

    fn eval_repeat_count(&mut self, ex: &ExprRef) -> super::RepeatCountEval {
        let vars = &self.vars;
        let event_payload = &self.event_payload;
        let event_target = &self.event_target;
        let res_params = &self.res_params;
        let query_scopes = &self.query_scopes;
        let is_local = |name: &str| {
            vars.iter().rev().any(|s| s.contains_key(name))
                || event_payload.as_ref().is_some_and(|(n, _)| n == name)
                || event_target.as_ref().is_some_and(|n| n == name)
                || res_params.iter().any(|(b, _, _, _)| b == name)
                || query_scopes.iter().any(|q| q.cursor_name == name)
        };
        self.ctx.eval_repeat_count_expr(ex, &is_local)
    }

    fn forbid_in_pure_fn(&mut self, what: &str, sp: core::ops::Range<usize>) {
        if self.in_pure_fn {
            self.ctx.diags.push(diag_err(
                "E0204",
                sp,
                format!("`{what}` is forbidden inside pure helper `fn`"),
                "ECS access inside `fn`",
                Some("move ECS queries and commands directly into `sys`/`on`/`fsm`"),
            ));
        }
    }

    fn check_block(&mut self, blk: &SyntaxNode, expected: &MirType) -> MirType {
        self.push_scope();
        let mut tail_ty = MirType::Unit;
        let children: Vec<SyntaxNode> = blk.children().collect();
        for (i, ch) in children.iter().enumerate() {
            let is_last = i + 1 == children.len();
            if is_last && is_expr_kind(ch.kind()) {
                tail_ty = self.check_expr_node(ch, expected);
            } else {
                self.check_stmt(ch);
            }
        }
        if tail_ty == MirType::Unit
            && let Some(ExprRef::Tok(t)) = expr_children(blk).last()
        {
            tail_ty = self.check_expr_token(t, expected);
        }
        self.pop_scope();
        self.ctx.expr_types.insert(key_of(blk), tail_ty.clone());
        tail_ty
    }

    fn check_stmt(&mut self, stmt: &SyntaxNode) {
        match stmt.kind() {
            SyntaxKind::LetStmt => {
                let mut toks = tokens_non_trivia(stmt).into_iter();
                let _ = toks.next(); // let
                let mutable = has_token(stmt, SyntaxKind::KwMut);
                let name_tok = toks.find(|t| t.kind() == SyntaxKind::Ident);
                let ann_ty = first_child(stmt, SyntaxKind::Type)
                    .map(|t| self.ctx.resolve_type_node(&t, false));
                let init_ty = if let Some(ex) = expr_children(stmt).into_iter().next() {
                    let exp = ann_ty.as_ref().unwrap_or(&MirType::Unit);
                    self.check_expr_ref(&ex, exp)
                } else {
                    MirType::Unit
                };
                if let Some(ref ann) = ann_ty
                    && *ann != init_ty
                    && init_ty != MirType::Unit
                {
                    self.ctx.diags.push(diag_err(
                        "E0102",
                        span_of(stmt),
                        format!(
                            "mismatched `let` type: expected `{}`, found `{}`",
                            ann.canonical_name(),
                            init_ty.canonical_name()
                        ),
                        "type mismatch",
                        None,
                    ));
                }
                let final_ty = ann_ty.unwrap_or(init_ty);
                self.ctx.expr_types.insert(key_of(stmt), final_ty.clone());
                if let Some(nt) = name_tok {
                    let sp =
                        usize::from(nt.text_range().start())..usize::from(nt.text_range().end());
                    self.insert_var(nt.text().to_owned(), final_ty, mutable, sp, false, None);
                }
            }
            SyntaxKind::AssignOrExprStmt => {
                let exprs = expr_children(stmt);
                if exprs.len() == 2 {
                    let lhs_ty = self.check_lvalue(&exprs[0]);
                    let rhs_ty = self.check_expr_ref(&exprs[1], &lhs_ty);
                    if lhs_ty != MirType::Unit && rhs_ty != MirType::Unit && lhs_ty != rhs_ty {
                        // Allow vector *= scalar or /= scalar, quat * vec3 etc. only for `*=`, `/=`
                        let is_vec_scale = has_token(stmt, SyntaxKind::StarEq)
                            || has_token(stmt, SyntaxKind::SlashEq);
                        let valid_vec_scale = is_vec_scale
                            && matches!(lhs_ty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
                            && rhs_ty == MirType::F32;
                        if !valid_vec_scale {
                            self.ctx.diags.push(diag_err(
                                "E0102",
                                exprs[1].span(),
                                format!(
                                    "mismatched assignment types: expected `{}`, found `{}`",
                                    lhs_ty.canonical_name(),
                                    rhs_ty.canonical_name()
                                ),
                                "incompatible types",
                                None,
                            ));
                        }
                    }
                } else if let Some(ex) = exprs.first() {
                    self.check_expr_ref(ex, &MirType::Unit);
                }
            }
            SyntaxKind::SpawnStmt => {
                self.forbid_in_pure_fn("spawn", span_of(stmt));
                self.has_entity_cmds = true;
                if self.loop_depth > 0 {
                    self.ctx.diags.push(Diagnostic {
                        code: "W0103",
                        severity: Severity::Warning,
                        span: span_of(stmt),
                        message: "`spawn { ... }` inside bounded `for` loop".into(),
                        label: "consider `spawn_batch(0..N, |i| ...)`".into(),
                        secondary: None,
                        help: Some(
                            "`spawn_batch` coalesces components in a single archetype batch".into(),
                        ),
                    });
                }
                if let Some(sb) = first_child(stmt, SyntaxKind::SpawnBody) {
                    self.check_spawn_body(&sb);
                }
            }
            SyntaxKind::SpawnBatchStmt => {
                self.forbid_in_pure_fn("spawn_batch", span_of(stmt));
                self.has_entity_cmds = true;
                let exprs = expr_children(stmt);
                if let Some(s) = exprs.first() {
                    self.check_expr_ref(s, &MirType::U32);
                }
                if let Some(e) = exprs.get(1) {
                    self.check_expr_ref(e, &MirType::U32);
                }
                let var_tok = tokens_non_trivia(stmt)
                    .into_iter()
                    .rev()
                    .find(|t| t.kind() == SyntaxKind::Ident);
                self.push_scope();
                if let Some(vt) = var_tok {
                    let sp =
                        usize::from(vt.text_range().start())..usize::from(vt.text_range().end());
                    self.insert_var(vt.text().to_owned(), MirType::U32, false, sp, true, None);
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
                    let ty = self.check_expr_ref(ex, &MirType::Entity);
                    if ty != MirType::Entity {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ex.span(),
                            "first argument of `insert` must be `Entity`",
                            "expected `Entity`",
                            None,
                        ));
                    }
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
                    if !self.ctx.components.contains_key(&cname) {
                        self.ctx.diags.push(diag_err(
                            "E0101",
                            span_of(&p),
                            format!("unknown component `{cname}` in `remove`"),
                            "undeclared component",
                            None,
                        ));
                    } else {
                        self.ctx.used_items.insert(cname);
                    }
                }
                if let Some(ex) = expr_children_after_lparen(stmt).first() {
                    self.check_expr_ref(ex, &MirType::Entity);
                }
            }
            SyntaxKind::DespawnStmt => {
                self.forbid_in_pure_fn("despawn", span_of(stmt));
                self.has_entity_cmds = true;
                if let Some(ex) = expr_children(stmt).first() {
                    let ty = self.check_expr_ref(ex, &MirType::Entity);
                    if ty != MirType::Entity {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ex.span(),
                            "`despawn` argument must be `Entity`",
                            "expected `Entity`",
                            None,
                        ));
                    }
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
                    if !self
                        .ctx
                        .components
                        .get(&rname)
                        .is_some_and(|c| c.is_relation || rname == "ChildOf")
                    {
                        self.ctx.diags.push(diag_err(
                            "E0101",
                            span_of(&p),
                            format!("unknown relation `{rname}`"),
                            "expected declared `relation` or `ChildOf`",
                            None,
                        ));
                    } else {
                        self.ctx.used_items.insert(rname);
                    }
                }
                for ex in expr_children_after_lparen(stmt) {
                    let ty = self.check_expr_ref(&ex, &MirType::Entity);
                    if ty != MirType::Entity {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ex.span(),
                            "relation endpoints must be `Entity`",
                            "expected `Entity`",
                            None,
                        ));
                    }
                }
            }
            SyntaxKind::TriggerStmt => {
                self.forbid_in_pure_fn("trigger", span_of(stmt));
                self.has_entity_cmds = true;
                let exprs = expr_children(stmt);
                if exprs.len() == 2 {
                    let tgt_ty = self.check_expr_ref(&exprs[0], &MirType::Entity);
                    if tgt_ty != MirType::Entity {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            exprs[0].span(),
                            "first argument to 2-arg `trigger` must be `Entity`",
                            "expected `Entity`",
                            None,
                        ));
                    }
                    let ev_ty = self.check_expr_ref(&exprs[1], &MirType::Unit);
                    if let MirType::Struct { ref name, .. } = ev_ty
                        && let Some(ev) = self.ctx.events.get(name)
                        && !ev.def.is_entity_event
                    {
                        self.ctx.diags.push(diag_err(
                            "E0403",
                            exprs[1].span(),
                            format!(
                                "global `event {name}` requires 1-arg `trigger({name} {{ ... }})`"
                            ),
                            "2-arg `trigger` used on global event",
                            None,
                        ));
                    }
                } else if let Some(ex) = exprs.first() {
                    let ev_ty = self.check_expr_ref(ex, &MirType::Unit);
                    if let MirType::Struct { ref name, .. } = ev_ty
                        && let Some(ev) = self.ctx.events.get(name)
                        && ev.def.is_entity_event
                    {
                        self.ctx.diags.push(diag_err(
                            "E0403",
                            ex.span(),
                            format!("`entity event {name}` requires 2-arg `trigger(target, {name} {{ ... }})`"),
                            "missing target `Entity`",
                            None,
                        ));
                    }
                }
            }
            SyntaxKind::SendStmt => {
                self.forbid_in_pure_fn("send", span_of(stmt));
                if self.has_par_attr {
                    self.ctx.diags.push(diag_err(
                        "E0202",
                        span_of(stmt),
                        "`@par` system cannot emit `send(...)`",
                        "buffered message emission conflicts with `@par`",
                        Some("remove `@par` so messages flush deterministically"),
                    ));
                }
                if let Some(ex) = expr_children(stmt).first() {
                    let mty = self.check_expr_ref(ex, &MirType::Unit);
                    if let MirType::Struct { ref name, .. } = mty {
                        self.sent_msgs.insert(name.clone());
                    }
                }
            }
            SyntaxKind::IfStmt => {
                if let Some(ife) = first_child(stmt, SyntaxKind::IfExpr) {
                    self.check_if_expr(&ife, &MirType::Unit);
                }
            }
            SyntaxKind::MatchStmt => {
                if let Some(me) = first_child(stmt, SyntaxKind::MatchExpr) {
                    self.check_match_expr(&me, &MirType::Unit);
                }
            }
            SyntaxKind::ForStmt => {
                let var_tok = tokens_non_trivia(stmt).into_iter().nth(1);
                let exprs = expr_children(stmt);
                if let Some(s) = exprs.first() {
                    self.check_expr_ref(s, &MirType::I32);
                }
                if let Some(e) = exprs.get(1) {
                    self.check_expr_ref(e, &MirType::I32);
                }
                self.loop_depth += 1;
                self.push_scope();
                if let Some(vt) = var_tok {
                    let sp =
                        usize::from(vt.text_range().start())..usize::from(vt.text_range().end());
                    self.insert_var(vt.text().to_owned(), MirType::I32, false, sp, true, None);
                }
                if let Some(blk) = first_child(stmt, SyntaxKind::Block) {
                    self.check_block(&blk, &MirType::Unit);
                }
                self.pop_scope();
                self.loop_depth -= 1;
            }
            SyntaxKind::BreakStmt | SyntaxKind::ContinueStmt => {
                if self.loop_depth == 0 {
                    self.ctx.diags.push(diag_err(
                        "E0002",
                        span_of(stmt),
                        "`break`/`continue` is only valid inside a bounded `for` loop",
                        "not inside a `for` loop",
                        None,
                    ));
                }
            }
            SyntaxKind::ReturnStmt => {
                let expected = self.expected_ret.clone();
                if let Some(ex) = expr_children(stmt).first() {
                    let got = self.check_expr_ref(ex, &expected);
                    if expected != MirType::Unit && got != expected && got != MirType::Unit {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ex.span(),
                            format!(
                                "return type mismatch: expected `{}`, found `{}`",
                                expected.canonical_name(),
                                got.canonical_name()
                            ),
                            "mismatched return type",
                            None,
                        ));
                    }
                }
            }
            SyntaxKind::LogStmt => {
                let fmt_tok = tokens_non_trivia(stmt)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::StringLit);
                let fmt_str = fmt_tok
                    .as_ref()
                    .map_or_else(String::new, |t| unescape_str(t.text()));
                let placeholders = fmt_str.matches("{}").count();
                let args = expr_children(stmt);
                // expr_children includes the StringLit token as first arg!
                let arg_count = args.len().saturating_sub(1);
                if placeholders != arg_count {
                    self.ctx.diags.push(diag_err(
                        "E0402",
                        span_of(stmt),
                        format!(
                            "format string expects {placeholders} argument(s), found {arg_count}"
                        ),
                        "format argument count mismatch",
                        None,
                    ));
                }
                for a in args.iter().skip(1) {
                    let ty = self.check_expr_ref(a, &MirType::Unit);
                    let valid = matches!(
                        ty,
                        MirType::Bool
                            | MirType::U8
                            | MirType::I8
                            | MirType::U16
                            | MirType::I16
                            | MirType::U32
                            | MirType::I32
                            | MirType::U64
                            | MirType::I64
                            | MirType::Usize
                            | MirType::F32
                            | MirType::F64
                            | MirType::Vec2
                            | MirType::Vec3
                            | MirType::Vec4
                            | MirType::Entity
                            | MirType::InlineStr(_)
                            | MirType::Enum { .. }
                    );
                    if !valid {
                        self.ctx.diags.push(diag_err(
                            "E0402",
                            a.span(),
                            format!("unsupported log argument type `{}`", ty.canonical_name()),
                            "type cannot be formatted in Kratu logs",
                            None,
                        ));
                    }
                }
            }
            SyntaxKind::AssertStmt => {
                let exprs = expr_children(stmt);
                if let Some(cond) = exprs.first() {
                    let cty = self.check_expr_ref(cond, &MirType::Bool);
                    if cty != MirType::Bool {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            cond.span(),
                            "`assert!` condition must be `bool`",
                            "expected `bool`",
                            None,
                        ));
                    }
                }
            }
            _ => {
                if is_expr_kind(stmt.kind()) {
                    self.check_expr_node(stmt, &MirType::Unit);
                }
            }
        }
    }

    fn check_spawn_body(&mut self, sb: &SyntaxNode) {
        for ce in children_of(sb, SyntaxKind::CompInitEntry) {
            self.check_comp_init(&ce);
        }
        if let Some(cb) = first_child(sb, SyntaxKind::ChildrenBlock) {
            for child_sb in children_of(&cb, SyntaxKind::SpawnBody) {
                self.check_spawn_body(&child_sb);
            }
        }
    }

    fn check_comp_init(&mut self, ce: &SyntaxNode) {
        let Some(p) = first_child(ce, SyntaxKind::Path) else {
            return;
        };
        let path = path_text(&p);
        if let Some(al) = first_child(ce, SyntaxKind::ArgList) {
            let args = expr_children(&al);
            if path == "EntityName" {
                if !self.ctx.components.contains_key("EntityName") {
                    self.ctx.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        "`EntityName` must be imported via `extern component EntityName;`",
                        "undeclared `EntityName`",
                        None,
                    ));
                } else {
                    self.ctx.used_items.insert("EntityName".into());
                }
                if args.len() != 1 {
                    self.ctx.diags.push(diag_err(
                        "E0102",
                        span_of(ce),
                        "`EntityName(...)` expects 1 string literal argument",
                        "expected 1 argument",
                        None,
                    ));
                } else {
                    let cap_ty = self
                        .ctx
                        .components
                        .get("EntityName")
                        .and_then(|c| c.fields.first())
                        .map_or(MirType::InlineStr(64), |f| f.ty.clone());
                    let _ = self.check_expr_ref(&args[0], &cap_ty);
                }
            } else if path == "DespawnOnExit" {
                if !self.ctx.components.contains_key("DespawnOnExit") {
                    self.ctx.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        "`DespawnOnExit` must be imported via `extern component DespawnOnExit;`",
                        "undeclared `DespawnOnExit`",
                        None,
                    ));
                } else {
                    self.ctx.used_items.insert("DespawnOnExit".into());
                }
                if let Some(ExprRef::Node(state_p)) = args.first() {
                    validate_state_variant_path(
                        self.ctx,
                        &path_text(state_p),
                        state_p.span_range_fix(),
                    );
                }
            } else {
                self.ctx.diags.push(diag_err(
                    "E0101",
                    span_of(&p),
                    format!("unknown tuple component initializer `{path}(...)`"),
                    "only `EntityName(...)` and `DespawnOnExit(...)` take tuple arguments",
                    None,
                ));
            }
            return;
        }

        // `AiState::Idle` (fsm variant)
        if let Some((fsm_name, var_name)) = path.split_once("::")
            && let Some(fsm) = self.ctx.fsms.get(fsm_name).cloned()
        {
            self.ctx.used_items.insert(fsm_name.to_owned());
            if !fsm.variants.iter().any(|(v, _)| v == var_name) {
                self.ctx.diags.push(diag_err(
                    "E0101",
                    span_of(&p),
                    format!("unknown variant `{var_name}` in `fsm {fsm_name}`"),
                    "undeclared variant",
                    None,
                ));
            }
            return;
        }

        let Some(cinfo) = self.ctx.components.get(&path).cloned() else {
            self.ctx.diags.push(diag_err(
                "E0101",
                span_of(&p),
                format!("unknown component or tag `{path}`"),
                "undeclared component",
                None,
            ));
            return;
        };
        self.ctx.used_items.insert(path.clone());
        if cinfo.readonly {
            self.ctx.diags.push(diag_err(
                "E0302",
                span_of(&p),
                format!("cannot directly construct read-only component `{path}`"),
                "read-only host component",
                None,
            ));
        }
        if let Some(fil) = first_child(ce, SyntaxKind::FieldInitList) {
            self.check_field_init_list(&fil, &cinfo.fields, &path);
        }
    }

    fn check_field_init_list(&mut self, fil: &SyntaxNode, fields: &[MirField], type_name: &str) {
        for fi in children_of(fil, SyntaxKind::FieldInit) {
            let Some(ftok) = tokens_non_trivia(&fi)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
            else {
                continue;
            };
            let fname = ftok.text();
            let Some(f) = fields.iter().find(|f| !f.is_padding && f.name == fname) else {
                self.ctx.diags.push(diag_err(
                    "E0106",
                    span_of(&fi),
                    format!("unknown field `{fname}` on `{type_name}`"),
                    "no such field",
                    None,
                ));
                continue;
            };
            let fty = f.ty.clone();
            if let Some(ex) = expr_children(&fi).first() {
                let vty = self.check_expr_ref(ex, &fty);
                if vty != fty && vty != MirType::Unit {
                    self.ctx.diags.push(diag_err(
                        "E0102",
                        ex.span(),
                        format!(
                            "field `{fname}` expected `{}`, found `{}`",
                            fty.canonical_name(),
                            vty.canonical_name()
                        ),
                        "field type mismatch",
                        None,
                    ));
                }
            } else {
                // Shorthand `{ fname }`
                if let Some(v) = self.lookup_var_mut(fname) {
                    v.used = true;
                    let vty = v.ty.clone();
                    if vty != fty {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            span_of(&fi),
                            format!(
                                "shorthand field `{fname}` expected `{}`, found `{}`",
                                fty.canonical_name(),
                                vty.canonical_name()
                            ),
                            "type mismatch",
                            None,
                        ));
                    }
                } else {
                    self.ctx.diags.push(diag_err(
                        "E0301",
                        span_of(&fi),
                        format!("unresolved shorthand variable `{fname}`"),
                        "not in scope",
                        None,
                    ));
                }
            }
        }
    }

    fn check_lvalue(&mut self, ex: &ExprRef) -> MirType {
        let ExprRef::Node(node) = ex else {
            self.ctx.diags.push(diag_err(
                "E0302",
                ex.span(),
                "cannot assign to literal",
                "immutable literal",
                None,
            ));
            return MirType::Unit;
        };
        match node.kind() {
            SyntaxKind::Path => {
                let name = path_text(node);
                if let Some(v) = self.lookup_var_mut(&name) {
                    v.used = true;
                    let ty = v.ty.clone();
                    let mutable = v.mutable;
                    let is_opt_alias = v.opt_col.is_some();
                    if !mutable {
                        self.ctx.diags.push(diag_err(
                            "E0302",
                            span_of(node),
                            format!("cannot assign to immutable variable `{name}`"),
                            if is_opt_alias {
                                "borrowed via `?&T` (use `?&mut T`)"
                            } else {
                                "declare with `let mut`"
                            },
                            None,
                        ));
                    }
                    self.ctx.expr_types.insert(key_of(node), ty.clone());
                    ty
                } else if let Some((_, rname, rmut, _)) = self
                    .res_params
                    .iter()
                    .find(|(b, _, _, _)| b == &name)
                    .cloned()
                {
                    if !rmut {
                        self.ctx.diags.push(diag_err(
                            "E0302",
                            span_of(node),
                            format!("cannot mutate immutable resource `{rname}`"),
                            "declared `&` (not `&mut`)",
                            None,
                        ));
                    } else if self.in_par_chain {
                        self.ctx.diags.push(diag_err(
                            "E0202",
                            span_of(node),
                            format!("cannot mutate `&mut {rname}` inside `@par` query chain"),
                            "mutable resource write in parallel loop",
                            None,
                        ));
                    }
                    self.resolve_type_of_res(&rname)
                } else {
                    self.ctx.diags.push(diag_err(
                        "E0301",
                        span_of(node),
                        format!("unresolved assignment target `{name}`"),
                        "not in scope",
                        None,
                    ));
                    MirType::Unit
                }
            }
            SyntaxKind::FieldExpr => {
                let Some(base) = expr_children(node).into_iter().next() else {
                    return MirType::Unit;
                };
                let Some(ftok) = tokens_non_trivia(node)
                    .into_iter()
                    .rev()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                else {
                    return MirType::Unit;
                };
                let fname = ftok.text();

                // Check if base is closure cursor `c`
                if let ExprRef::Node(ref bn) = base
                    && bn.kind() == SyntaxKind::Path
                {
                    let bname = path_text(bn);
                    if let Some(qs) = self
                        .query_scopes
                        .iter()
                        .rev()
                        .find(|q| q.cursor_name == bname)
                        .cloned()
                    {
                        if let Some(term) = qs.terms.iter().find(|t| t.binding == fname) {
                            if !term.mutable {
                                self.ctx.diags.push(diag_err(
                                    "E0302",
                                    span_of(node),
                                    format!("cannot mutate immutable query term `c.{fname}`"),
                                    "term declared `&T`, not `&mut T`",
                                    None,
                                ));
                            }
                            self.ctx.expr_types.insert(key_of(node), term.ty.clone());
                            return term.ty.clone();
                        }
                        self.ctx.diags.push(diag_err(
                            "E0301",
                            span_of(node),
                            format!("unknown query column `{fname}` on `{bname}`"),
                            "no such binding",
                            None,
                        ));
                        return MirType::Unit;
                    }
                }

                let base_ty = self.check_lvalue(&base);
                match &base_ty {
                    MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                        if fname.len() == 1
                            && let Some(lane) = swizzle_lane(fname.as_bytes()[0])
                            && lane < vec_lanes(&base_ty)
                        {
                            self.ctx.swizzle_lvalues.insert(key_of(node));
                            self.ctx.expr_types.insert(key_of(node), MirType::F32);
                            return MirType::F32;
                        }
                        self.ctx.diags.push(diag_err(
                            "E0106",
                            span_of(node),
                            format!(
                                "invalid swizzle l-value `.{fname}` on `{}`",
                                base_ty.canonical_name()
                            ),
                            "only single-lane writes like `.x`/`.y`/`.z`/`.w` are allowed",
                            None,
                        ));
                        MirType::Unit
                    }
                    MirType::Struct { name, fields, .. } => {
                        if let Some(f) = fields.iter().find(|f| !f.is_padding && f.name == fname) {
                            self.ctx.expr_types.insert(key_of(node), f.ty.clone());
                            f.ty.clone()
                        } else {
                            self.ctx.diags.push(diag_err(
                                "E0106",
                                span_of(node),
                                format!("unknown field `{fname}` on `{name}`"),
                                "no such field",
                                None,
                            ));
                            MirType::Unit
                        }
                    }
                    MirType::Unit => MirType::Unit,
                    _ => {
                        self.ctx.diags.push(diag_err(
                            "E0106",
                            span_of(node),
                            format!(
                                "cannot assign to field `.{fname}` on `{}`",
                                base_ty.canonical_name()
                            ),
                            "not a struct or vector",
                            None,
                        ));
                        MirType::Unit
                    }
                }
            }
            SyntaxKind::IndexExpr => {
                let exprs = expr_children(node);
                if exprs.len() == 2 {
                    let arr_ty = self.check_lvalue(&exprs[0]);
                    let idx_ty = self.check_expr_ref(&exprs[1], &MirType::U32);
                    if !idx_ty.is_int() {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            exprs[1].span(),
                            "array index must be an integer",
                            "expected integer index",
                            None,
                        ));
                    }
                    if let MirType::Array(elem, _) = arr_ty {
                        self.ctx.expr_types.insert(key_of(node), (*elem).clone());
                        return *elem;
                    } else if arr_ty != MirType::Unit {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            exprs[0].span(),
                            format!("cannot index into `{}`", arr_ty.canonical_name()),
                            "not an array",
                            None,
                        ));
                    }
                }
                MirType::Unit
            }
            _ => {
                self.ctx.diags.push(diag_err(
                    "E0302",
                    span_of(node),
                    "invalid assignment target",
                    "not an assignable l-value",
                    None,
                ));
                MirType::Unit
            }
        }
    }

    fn check_expr_ref(&mut self, ex: &ExprRef, expected: &MirType) -> MirType {
        match ex {
            ExprRef::Node(n) => self.check_expr_node(n, expected),
            ExprRef::Tok(t) => self.check_expr_token(t, expected),
        }
    }

    fn check_expr_token(&mut self, tok: &SyntaxToken, expected: &MirType) -> MirType {
        let sp = usize::from(tok.text_range().start())..usize::from(tok.text_range().end());
        let ty = match tok.kind() {
            SyntaxKind::KwTrue | SyntaxKind::KwFalse => MirType::Bool,
            SyntaxKind::StringLit => {
                let s = unescape_str(tok.text());
                if let MirType::InlineStr(cap) = expected {
                    if s.len() > *cap as usize {
                        self.ctx.diags.push(diag_err(
                            "E0111",
                            sp,
                            format!(
                                "string literal ({} bytes) exceeds `InlineStr<{cap}>`",
                                s.len()
                            ),
                            "exceeds capacity",
                            None,
                        ));
                    }
                    MirType::InlineStr(*cap)
                } else {
                    let cap = crate::mir::align_up(s.len().max(4) as u32, 4);
                    MirType::InlineStr(cap)
                }
            }
            SyntaxKind::IntLit => {
                if let Some((val, suf)) = parse_int_u64(tok.text()) {
                    match suf {
                        Some("_u8") => MirType::U8,
                        Some("_i8") => MirType::I8,
                        Some("_u16") => MirType::U16,
                        Some("_i16") => MirType::I16,
                        Some("_u32") => MirType::U32,
                        Some("_i32") => MirType::I32,
                        Some("_u64") => MirType::U64,
                        Some("_i64") => MirType::I64,
                        Some("_f32") => MirType::F32,
                        Some("_f64") => MirType::F64,
                        _ if expected.is_int() => expected.clone(),
                        _ if val > u32::MAX as u64 => MirType::I64,
                        _ => MirType::I32,
                    }
                } else {
                    MirType::I32
                }
            }
            SyntaxKind::FloatLit => match parse_float_f64(tok.text()).and_then(|(_, s)| s) {
                Some("_f64") => MirType::F64,
                Some("_f32") => MirType::F32,
                _ if *expected == MirType::F64 => MirType::F64,
                _ => MirType::F32,
            },
            _ => MirType::Unit,
        };
        if ty != MirType::Unit {
            self.ctx.token_types.insert(token_key(tok), ty.clone());
        }
        ty
    }

    fn check_expr_node(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let ty = match node.kind() {
            SyntaxKind::ParenExpr => {
                let ch = expr_children(node);
                if let Some(inner) = ch.first() {
                    self.check_expr_ref(inner, expected)
                } else {
                    MirType::Unit
                }
            }
            SyntaxKind::Block => self.check_block(node, expected),
            SyntaxKind::UnaryExpr => {
                let op = tokens_non_trivia(node).first().map(|t| t.kind());
                let ch = expr_children(node);
                let Some(inner) = ch.first() else {
                    return MirType::Unit;
                };
                let it = self.check_expr_ref(inner, expected);
                match op {
                    Some(SyntaxKind::Bang) => {
                        if it != MirType::Bool {
                            self.ctx.diags.push(diag_err(
                                "E0102",
                                inner.span(),
                                format!("`!` requires `bool`, found `{}`", it.canonical_name()),
                                "expected `bool`",
                                None,
                            ));
                        }
                        MirType::Bool
                    }
                    Some(SyntaxKind::Tilde) => {
                        if !it.is_int() {
                            self.ctx.diags.push(diag_err(
                                "E0102",
                                inner.span(),
                                format!("`~` requires integer, found `{}`", it.canonical_name()),
                                "expected integer",
                                None,
                            ));
                        }
                        it
                    }
                    _ => it,
                }
            }
            SyntaxKind::BinaryExpr => self.check_binary_expr(node, expected),
            SyntaxKind::CastExpr => {
                if let Some(ex) = expr_children(node).first() {
                    self.check_expr_ref(ex, &MirType::Unit);
                }
                first_child(node, SyntaxKind::Type)
                    .map_or(MirType::Unit, |t| self.ctx.resolve_type_node(&t, false))
            }
            SyntaxKind::ArrayExpr => {
                let elems = expr_children(node);
                let is_repeat = has_token(node, SyntaxKind::Semi);
                let exp_elem = match expected {
                    MirType::Array(e, _) => (**e).clone(),
                    _ => MirType::Unit,
                };
                if is_repeat && elems.len() == 2 {
                    let elem_ty = self.check_expr_ref(&elems[0], &exp_elem);
                    let cnt_ty = self.check_expr_ref(&elems[1], &MirType::Unit);
                    let eval = if !cnt_ty.is_int() {
                        super::RepeatCountEval::Invalid
                    } else {
                        self.eval_repeat_count(&elems[1])
                    };
                    match eval {
                        super::RepeatCountEval::Invalid => {
                            self.ctx.diags.push(diag_err(
                                "E0102",
                                elems[1].span(),
                                "array repeat count must be a non-negative integer constant",
                                "expected non-negative integer constant",
                                None,
                            ));
                            MirType::Unit
                        }
                        super::RepeatCountEval::Overflow => {
                            self.ctx.diags.push(diag_err(
                                "E0104",
                                span_of(node),
                                format!(
                                    "array repeat count exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"
                                ),
                                "array exceeds compile-time limit",
                                None,
                            ));
                            MirType::Unit
                        }
                        super::RepeatCountEval::Count(raw_count) => {
                            let (elem_size, _) = elem_ty.layout();
                            let weight_ok = checked_type_weight(&elem_ty)
                                .and_then(|w| w.max(1).checked_mul(raw_count))
                                .is_some_and(|b| b <= u64::from(MAX_POD_BYTES));
                            if raw_count > u64::from(MAX_ARRAY_LEN)
                                || u64::from(elem_size)
                                    .checked_mul(raw_count)
                                    .is_none_or(|b| b > u64::from(MAX_POD_BYTES))
                                || !weight_ok
                            {
                                self.ctx.diags.push(diag_err(
                                    "E0104",
                                    span_of(node),
                                    format!(
                                        "array repeat count ({raw_count}) exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"
                                    ),
                                    "array exceeds compile-time limit",
                                    None,
                                ));
                                MirType::Unit
                            } else {
                                let count = raw_count as u32;
                                if let MirType::Array(_, exp_len) = expected
                                    && count != *exp_len
                                {
                                    self.ctx.diags.push(diag_err(
                                        "E0111",
                                        span_of(node),
                                        format!(
                                            "array length mismatch: expected {exp_len}, found {count}"
                                        ),
                                        "length mismatch",
                                        None,
                                    ));
                                }
                                MirType::Array(Box::new(elem_ty), count)
                            }
                        }
                    }
                } else {
                    let mut elem_ty = exp_elem;
                    for e in &elems {
                        let got = self.check_expr_ref(e, &elem_ty);
                        if elem_ty == MirType::Unit {
                            elem_ty = got;
                        } else if got != elem_ty && got != MirType::Unit {
                            self.ctx.diags.push(diag_err(
                                "E0102",
                                e.span(),
                                format!(
                                    "array element type mismatch: expected `{}`, found `{}`",
                                    elem_ty.canonical_name(),
                                    got.canonical_name()
                                ),
                                "mismatched element type",
                                None,
                            ));
                        }
                    }
                    let list_len = elems.len() as u64;
                    let (elem_size, _) = elem_ty.layout();
                    let weight_ok = checked_type_weight(&elem_ty)
                        .and_then(|w| w.max(1).checked_mul(list_len))
                        .is_some_and(|b| b <= u64::from(MAX_POD_BYTES));
                    if list_len > u64::from(MAX_ARRAY_LEN)
                        || u64::from(elem_size)
                            .checked_mul(list_len)
                            .is_none_or(|b| b > u64::from(MAX_POD_BYTES))
                        || !weight_ok
                    {
                        self.ctx.diags.push(diag_err(
                            "E0104",
                            span_of(node),
                            format!(
                                "array literal exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"
                            ),
                            "array exceeds compile-time limit",
                            None,
                        ));
                    }
                    if let MirType::Array(_, exp_len) = expected
                        && elems.len() as u32 != *exp_len
                    {
                        self.ctx.diags.push(diag_err(
                            "E0111",
                            span_of(node),
                            format!(
                                "array length mismatch: expected {exp_len}, found {}",
                                elems.len()
                            ),
                            "length mismatch",
                            None,
                        ));
                    }
                    MirType::Array(Box::new(elem_ty), elems.len() as u32)
                }
            }
            SyntaxKind::IndexExpr => {
                let ch = expr_children(node);
                if ch.len() == 2 {
                    let arr_ty = self.check_expr_ref(&ch[0], &MirType::Unit);
                    let idx_ty = self.check_expr_ref(&ch[1], &MirType::U32);
                    if !idx_ty.is_int() {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ch[1].span(),
                            "array index must be an integer",
                            "expected integer",
                            None,
                        ));
                    }
                    if let MirType::Array(elem, _) = arr_ty {
                        *elem
                    } else {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ch[0].span(),
                            format!("cannot index into `{}`", arr_ty.canonical_name()),
                            "not an array",
                            None,
                        ));
                        MirType::Unit
                    }
                } else {
                    MirType::Unit
                }
            }
            SyntaxKind::StructLitExpr => {
                let Some(p) = first_child(node, SyntaxKind::Path) else {
                    return MirType::Unit;
                };
                let name = path_text(&p);
                if let Some(st) = self.ctx.structs.get(&name).cloned() {
                    self.ctx.used_items.insert(name.clone());
                    if let MirType::Struct { ref fields, .. } = st
                        && let Some(fil) = first_child(node, SyntaxKind::FieldInitList)
                    {
                        self.check_field_init_list(&fil, fields, &name);
                    }
                    st
                } else if let Some(ev) = self.ctx.events.get(&name).cloned() {
                    self.ctx.used_items.insert(name.clone());
                    if let Some(fil) = first_child(node, SyntaxKind::FieldInitList) {
                        self.check_field_init_list(&fil, &ev.def.fields, &name);
                    }
                    MirType::Struct {
                        name: ev.def.name,
                        size: ev.def.size,
                        align: ev.def.align,
                        fields: ev.def.fields,
                    }
                } else if let Some(msg) = self.ctx.messages.get(&name).cloned() {
                    self.ctx.used_items.insert(name.clone());
                    if let Some(fil) = first_child(node, SyntaxKind::FieldInitList) {
                        self.check_field_init_list(&fil, &msg.fields, &name);
                    }
                    MirType::Struct {
                        name: msg.name,
                        size: msg.size,
                        align: msg.align,
                        fields: msg.fields,
                    }
                } else {
                    self.ctx.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        format!("unknown struct, event, or message `{name}`"),
                        "undeclared type",
                        None,
                    ));
                    MirType::Unit
                }
            }
            SyntaxKind::SomeExpr => {
                let inner_exp = match expected {
                    MirType::Option(i) => (**i).clone(),
                    _ => MirType::Unit,
                };
                let inner_ty = if let Some(ex) = expr_children(node).first() {
                    self.check_expr_ref(ex, &inner_exp)
                } else {
                    MirType::Unit
                };
                if checked_pod_option_size(&inner_ty).is_none_or(|sz| sz > MAX_POD_BYTES)
                    || checked_type_weight(&inner_ty).is_none_or(|w| w > u64::from(MAX_POD_BYTES))
                {
                    self.ctx.diags.push(diag_err(
                        "E0104",
                        span_of(node),
                        format!(
                            "`Option<{}>` exceeds maximum POD size of {MAX_POD_BYTES} bytes",
                            inner_ty.canonical_name()
                        ),
                        "POD size exceeds compile-time limit",
                        None,
                    ));
                    return MirType::Option(Box::new(MirType::Unit));
                }
                MirType::Option(Box::new(inner_ty))
            }
            SyntaxKind::InStateExpr => {
                self.forbid_in_pure_fn("in_state", span_of(node));
                if let Some(p) = first_child(node, SyntaxKind::Path) {
                    validate_state_variant_path(self.ctx, &path_text(&p), span_of(&p));
                }
                MirType::Bool
            }
            SyntaxKind::IfExpr => self.check_if_expr(node, expected),
            SyntaxKind::MatchExpr => self.check_match_expr(node, expected),
            SyntaxKind::ChainExpr => self.check_chain_expr(node, expected),
            SyntaxKind::CallExpr => self.check_call_expr(node, expected),
            SyntaxKind::FieldExpr => self.check_field_expr(node),
            SyntaxKind::Path => self.check_path_expr(node, expected),
            _ => MirType::Unit,
        };
        self.ctx.expr_types.insert(key_of(node), ty.clone());
        ty
    }

    fn check_binary_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let ch = expr_children(node);
        let op = binary_op_kind(node);
        if ch.len() < 2 {
            return MirType::Unit;
        }
        let is_cmp = matches!(
            op,
            Some(
                SyntaxKind::EqEq
                    | SyntaxKind::Ne
                    | SyntaxKind::Lt
                    | SyntaxKind::Le
                    | SyntaxKind::Gt
                    | SyntaxKind::Ge
            )
        );
        let is_logic = matches!(op, Some(SyntaxKind::AndAnd | SyntaxKind::OrOr));
        let hint = if is_logic {
            MirType::Bool
        } else if is_cmp {
            MirType::Unit
        } else {
            expected.clone()
        };
        let mut lty = self.check_expr_ref(&ch[0], &hint);
        let rty = self.check_expr_ref(&ch[1], &lty);
        if is_unsuffixed_num_expr(&ch[0])
            && lty != rty
            && ((lty == MirType::I32 && rty.is_int())
                || (lty == MirType::F32 && rty == MirType::F64))
        {
            // Re-check unsuffixed numeric LHS with resolved RHS type
            lty = self.check_expr_ref(&ch[0], &rty);
        }

        if is_logic {
            if lty != MirType::Bool || rty != MirType::Bool {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    span_of(node),
                    "logical `&&`/`||` operands must be `bool`",
                    "expected `bool`",
                    None,
                ));
            }
            return MirType::Bool;
        }
        if is_cmp {
            if lty != rty && lty != MirType::Unit && rty != MirType::Unit {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    span_of(node),
                    format!(
                        "cannot compare `{}` with `{}`",
                        lty.canonical_name(),
                        rty.canonical_name()
                    ),
                    "type mismatch",
                    None,
                ));
            }
            return MirType::Bool;
        }
        if op == Some(SyntaxKind::Star) {
            match (&lty, &rty) {
                (MirType::Vec2 | MirType::Vec3 | MirType::Vec4, MirType::F32) => return lty,
                (MirType::F32, MirType::Vec2 | MirType::Vec3 | MirType::Vec4) => return rty,
                (MirType::Quat, MirType::Quat) => return MirType::Quat,
                (MirType::Quat, MirType::Vec3) => return MirType::Vec3,
                (MirType::Mat4, MirType::Vec4) => return MirType::Vec4,
                (MirType::Mat4, MirType::Mat4) => return MirType::Mat4,
                _ => {}
            }
        }
        if op == Some(SyntaxKind::Slash)
            && matches!(lty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
            && rty == MirType::F32
        {
            return lty;
        }
        if lty != rty && lty != MirType::Unit && rty != MirType::Unit {
            self.ctx.diags.push(diag_err(
                "E0102",
                span_of(node),
                format!(
                    "mismatched binary operand types `{}` and `{}`",
                    lty.canonical_name(),
                    rty.canonical_name()
                ),
                "type mismatch",
                None,
            ));
        }
        lty
    }

    fn check_path_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let txt = path_text(node);
        if txt == "None" {
            if let MirType::Option(inner) = expected {
                return MirType::Option(inner.clone());
            }
            return MirType::Option(Box::new(MirType::Unit));
        }
        if let Some(v) = self.lookup_var_mut(&txt) {
            v.used = true;
            return v.ty.clone();
        }
        if let Some((cty, _, _)) = self.ctx.const_vals.get(&txt).cloned() {
            self.ctx.used_items.insert(txt);
            return cty;
        }
        if let Some((ev_name, ev_ty)) = &self.event_payload
            && ev_name == &txt
        {
            return ev_ty.clone();
        }
        if let Some(t_name) = &self.event_target
            && t_name == &txt
        {
            return MirType::Entity;
        }
        if let Some((_, rname, _, _)) = self
            .res_params
            .iter()
            .find(|(b, _, _, _)| b == &txt)
            .cloned()
        {
            return self.resolve_type_of_res(&rname);
        }
        if let Some(c) = self.ctx.eval_builtin_vec_const(&txt, expected) {
            return c.ty();
        }
        if let Some((ename, vname)) = txt.split_once("::")
            && let Some(ref en @ MirType::Enum { ref variants, .. }) =
                self.ctx.enums.get(ename).cloned()
        {
            self.ctx.used_items.insert(ename.to_owned());
            if variants.iter().any(|(vn, _)| vn == vname) {
                return en.clone();
            }
            self.ctx.diags.push(diag_err(
                "E0101",
                span_of(node),
                format!("unknown variant `{vname}` on enum `{ename}`"),
                "undeclared variant",
                None,
            ));
            return en.clone();
        }
        if self.query_scopes.iter().any(|q| q.cursor_name == txt) {
            return MirType::Unit;
        }
        self.ctx.diags.push(diag_err(
            "E0301",
            span_of(node),
            format!("unresolved identifier `{txt}`"),
            "not found in this scope",
            None,
        ));
        MirType::Unit
    }

    fn check_field_expr(&mut self, node: &SyntaxNode) -> MirType {
        let Some(base) = expr_children(node).into_iter().next() else {
            return MirType::Unit;
        };
        let Some(ftok) = tokens_non_trivia(node)
            .into_iter()
            .rfind(|t| t.kind() == SyntaxKind::Ident)
        else {
            return MirType::Unit;
        };
        let fname = ftok.text();

        // Method call on field_expr (has ArgList)
        if let Some(al) = first_child(node, SyntaxKind::ArgList) {
            let args = expr_children(&al);
            // InputSnapshot methods on Res param
            if let ExprRef::Node(ref bn) = base
                && bn.kind() == SyntaxKind::Path
                && let Some((res_idx, (_, rname, _, _))) = self
                    .res_params
                    .iter()
                    .enumerate()
                    .find(|(_, (b, _, _, _))| b == &path_text(bn))
                    .map(|(i, r)| (i as u32, r.clone()))
                && rname == "InputSnapshot"
            {
                let kind = match fname {
                    "is_pressed" => Some(InputMethodKind::IsPressed),
                    "just_pressed" => Some(InputMethodKind::JustPressed),
                    "mouse_pressed" => Some(InputMethodKind::MousePressed),
                    _ => None,
                };
                if let Some(mk) = kind {
                    let code = if let Some(ExprRef::Node(kp)) = args.first() {
                        let ktxt = path_text(kp);
                        let bit = if mk == InputMethodKind::MousePressed {
                            ktxt.strip_prefix("MouseButton::")
                                .and_then(kratu_mouse_button_bit)
                        } else {
                            ktxt.strip_prefix("Key::").and_then(kratu_key_bit)
                        };
                        if let Some(b) = bit {
                            b
                        } else {
                            self.ctx.diags.push(diag_err(
                                "E0101",
                                span_of(kp),
                                format!("unknown input key/button `{ktxt}`"),
                                "invalid `Key::*` or `MouseButton::*`",
                                None,
                            ));
                            0
                        }
                    } else {
                        0
                    };
                    self.ctx
                        .method_targets
                        .insert(key_of(node), MethodTarget::Input(res_idx, mk, code));
                    return MirType::Bool;
                }
            }

            let base_ty = self.check_expr_ref(&base, &MirType::Unit);
            match &base_ty {
                MirType::Option(inner) => {
                    let inner_ty = (**inner).clone();
                    match fname {
                        "is_some" => {
                            self.ctx.method_targets.insert(
                                key_of(node),
                                MethodTarget::Option(OptionMethodKind::IsSome, inner_ty),
                            );
                            return MirType::Bool;
                        }
                        "is_none" => {
                            self.ctx.method_targets.insert(
                                key_of(node),
                                MethodTarget::Option(OptionMethodKind::IsNone, inner_ty),
                            );
                            return MirType::Bool;
                        }
                        "unwrap_or" => {
                            if let Some(def) = args.first() {
                                let dt = self.check_expr_ref(def, &inner_ty);
                                if dt != inner_ty && dt != MirType::Unit {
                                    self.ctx.diags.push(diag_err(
                                        "E0102",
                                        def.span(),
                                        "`unwrap_or` default type mismatch",
                                        "mismatched type",
                                        None,
                                    ));
                                }
                            }
                            self.ctx.method_targets.insert(
                                key_of(node),
                                MethodTarget::Option(OptionMethodKind::UnwrapOr, inner_ty.clone()),
                            );
                            return inner_ty;
                        }
                        _ => {}
                    }
                }
                MirType::InlineStr(cap) => match fname {
                    "len" => {
                        self.ctx.method_targets.insert(
                            key_of(node),
                            MethodTarget::InlineStr(InlineStrMethodKind::Len, *cap),
                        );
                        return MirType::U32;
                    }
                    "is_empty" => {
                        self.ctx.method_targets.insert(
                            key_of(node),
                            MethodTarget::InlineStr(InlineStrMethodKind::IsEmpty, *cap),
                        );
                        return MirType::Bool;
                    }
                    _ => {}
                },
                MirType::Struct { name, .. } if name == "GlobalTransform" => {
                    let gk = match fname {
                        "translation" => Some(GlobalTransformMethodKind::Translation),
                        "forward" => Some(GlobalTransformMethodKind::Forward),
                        "right" => Some(GlobalTransformMethodKind::Right),
                        "up" => Some(GlobalTransformMethodKind::Up),
                        _ => None,
                    };
                    if let Some(gk) = gk {
                        self.ctx
                            .method_targets
                            .insert(key_of(node), MethodTarget::GlobalTransform(gk));
                        return MirType::Vec3;
                    }
                }
                _ => {}
            }
            self.ctx.diags.push(diag_err(
                "E0106",
                span_of(node),
                format!(
                    "unknown method `.{fname}()` on `{}`",
                    base_ty.canonical_name()
                ),
                "no such method",
                None,
            ));
            return MirType::Unit;
        }

        // Field / swizzle / query cursor column access
        if let ExprRef::Node(ref bn) = base
            && bn.kind() == SyntaxKind::Path
        {
            let bname = path_text(bn);
            if let Some(qs) = self
                .query_scopes
                .iter()
                .rev()
                .find(|q| q.cursor_name == bname)
                .cloned()
            {
                if qs.is_message {
                    if let Some(f) = qs
                        .msg_fields
                        .iter()
                        .find(|f| !f.is_padding && f.name == fname)
                    {
                        return f.ty.clone();
                    }
                    self.ctx.diags.push(diag_err(
                        "E0106",
                        span_of(node),
                        format!("unknown field `{fname}` on message `{}`", qs.msg_name),
                        "no such field",
                        None,
                    ));
                    return MirType::Unit;
                }
                if fname == "entity" && qs.allow_implicit_entity {
                    return MirType::Entity;
                }
                if let Some(term) = qs.terms.iter().find(|t| t.binding == fname) {
                    return if term.optional {
                        MirType::Option(Box::new(term.ty.clone()))
                    } else {
                        term.ty.clone()
                    };
                }
                self.ctx.diags.push(diag_err(
                    "E0301",
                    span_of(node),
                    format!("unknown query column `{fname}` on cursor `{bname}`"),
                    "no such binding in `query(...)`",
                    None,
                ));
                return MirType::Unit;
            }
        }

        let base_ty = self.check_expr_ref(&base, &MirType::Unit);
        match &base_ty {
            MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                let lanes = vec_lanes(&base_ty);
                if fname.is_empty()
                    || fname.len() > 4
                    || !fname
                        .bytes()
                        .all(|b| swizzle_lane(b).is_some_and(|l| l < lanes))
                {
                    self.ctx.diags.push(diag_err(
                        "E0106",
                        span_of(node),
                        format!(
                            "invalid swizzle `.{fname}` on `{}`",
                            base_ty.canonical_name()
                        ),
                        "invalid vector lane",
                        None,
                    ));
                    return MirType::Unit;
                }
                match fname.len() {
                    1 => MirType::F32,
                    2 => MirType::Vec2,
                    3 => MirType::Vec3,
                    _ => MirType::Vec4,
                }
            }
            MirType::Struct { name, fields, .. } => {
                if let Some(f) = fields.iter().find(|f| !f.is_padding && f.name == fname) {
                    f.ty.clone()
                } else {
                    self.ctx.diags.push(diag_err(
                        "E0106",
                        span_of(node),
                        format!("unknown field `{fname}` on `{name}`"),
                        "no such field",
                        None,
                    ));
                    MirType::Unit
                }
            }
            _ => {
                self.ctx.diags.push(diag_err(
                    "E0106",
                    span_of(node),
                    format!(
                        "cannot access field `.{fname}` on `{}`",
                        base_ty.canonical_name()
                    ),
                    "not a struct or vector",
                    None,
                ));
                MirType::Unit
            }
        }
    }

    fn check_call_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return MirType::Unit;
        };
        let cname = path_text(&p);
        let args = first_child(node, SyntaxKind::ArgList)
            .map(|al| expr_children(&al))
            .unwrap_or_default();

        // Vector constructors
        if matches!(cname.as_str(), "vec2" | "vec3" | "vec4" | "quat") {
            let arg_tys: Vec<MirType> = args
                .iter()
                .map(|a| self.check_expr_ref(a, &MirType::F32))
                .collect();
            let total_lanes: usize = arg_tys
                .iter()
                .map(|t| match t {
                    MirType::F32 => 1,
                    MirType::Vec2 => 2,
                    MirType::Vec3 => 3,
                    MirType::Vec4 | MirType::Quat => 4,
                    _ => 99,
                })
                .sum();
            let target = match cname.as_str() {
                "vec2" => MirType::Vec2,
                "vec3" => MirType::Vec3,
                "vec4" => MirType::Vec4,
                _ => MirType::Quat,
            };
            let target_lanes = vec_lanes(&target) as usize;
            let valid = (args.len() == 1 && arg_tys[0] == MirType::F32 && cname != "quat")
                || total_lanes == target_lanes;
            if !valid {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    span_of(node),
                    format!("invalid arguments to `{cname}(...)`"),
                    "expected scalar `f32` or matching vector components",
                    None,
                ));
            }
            self.ctx
                .call_targets
                .insert(key_of(node), CallTarget::VecCtor(target.clone()));
            return target;
        }

        // debug::gizmo_*
        if let Some(gk) = cname.strip_prefix("debug::") {
            let expected_args: &[MirType] = match gk {
                "gizmo_line" => &[MirType::Vec3, MirType::Vec3, MirType::Vec4],
                "gizmo_sphere" => &[MirType::Vec3, MirType::F32, MirType::Vec4],
                "gizmo_aabb" => &[MirType::Vec3, MirType::Vec3, MirType::Vec4],
                _ => {
                    self.ctx.diags.push(diag_err(
                        "E0402",
                        span_of(&p),
                        format!("unknown debug gizmo `{cname}`"),
                        "expected `gizmo_line`, `gizmo_sphere`, or `gizmo_aabb`",
                        None,
                    ));
                    return MirType::Unit;
                }
            };
            if args.len() != expected_args.len() {
                self.ctx.diags.push(diag_err(
                    "E0402",
                    span_of(node),
                    format!(
                        "`{cname}` expects {} arguments, found {}",
                        expected_args.len(),
                        args.len()
                    ),
                    "wrong gizmo argument count",
                    None,
                ));
            }
            for (a, et) in args.iter().zip(expected_args.iter()) {
                let got = self.check_expr_ref(a, et);
                if got != *et && got != MirType::Unit {
                    self.ctx.diags.push(diag_err(
                        "E0402",
                        a.span(),
                        format!(
                            "`{cname}` expected `{}`, found `{}`",
                            et.canonical_name(),
                            got.canonical_name()
                        ),
                        "gizmo argument type mismatch",
                        None,
                    ));
                }
            }
            return MirType::Unit;
        }

        // 12 built-in math intrinsics
        if let Some(ik) = match cname.as_str() {
            "abs" => Some(IntrinsicKind::Abs),
            "min" => Some(IntrinsicKind::Min),
            "max" => Some(IntrinsicKind::Max),
            "clamp" => Some(IntrinsicKind::Clamp),
            "mix" => Some(IntrinsicKind::Mix),
            "sqrt" => Some(IntrinsicKind::Sqrt),
            "sin" => Some(IntrinsicKind::Sin),
            "cos" => Some(IntrinsicKind::Cos),
            "dot" => Some(IntrinsicKind::Dot),
            "cross" => Some(IntrinsicKind::Cross),
            "length" => Some(IntrinsicKind::Length),
            "normalize" => Some(IntrinsicKind::Normalize),
            _ => None,
        } {
            self.ctx
                .call_targets
                .insert(key_of(node), CallTarget::MathIntrinsic(ik));
            return self.check_math_intrinsic(ik, &args, expected, span_of(node));
        }

        // extern fn
        if let Some(sig) = self.ctx.extern_fns.get(&cname).cloned() {
            self.ctx.used_items.insert(cname.clone());
            if args.len() != sig.params.len() {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    span_of(node),
                    format!(
                        "`{cname}` expects {} argument(s), found {}",
                        sig.params.len(),
                        args.len()
                    ),
                    "argument count mismatch",
                    None,
                ));
            }
            for (a, pt) in args.iter().zip(sig.params.iter()) {
                let got = self.check_expr_ref(a, pt);
                if got != *pt && got != MirType::Unit {
                    self.ctx.diags.push(diag_err(
                        "E0102",
                        a.span(),
                        format!(
                            "argument type mismatch: expected `{}`, found `{}`",
                            pt.canonical_name(),
                            got.canonical_name()
                        ),
                        "type mismatch",
                        None,
                    ));
                }
            }
            let ret = sig.ret.clone();
            self.ctx
                .call_targets
                .insert(key_of(node), CallTarget::ExternFn(sig));
            return ret;
        }

        // module-local helper fn
        if let Some(sig) = self.ctx.helper_fns.get(&cname).cloned() {
            self.ctx.used_items.insert(cname.clone());
            if args.len() != sig.params.len() {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    span_of(node),
                    format!(
                        "`fn {cname}` expects {} argument(s), found {}",
                        sig.params.len(),
                        args.len()
                    ),
                    "argument count mismatch",
                    None,
                ));
            }
            for (a, (_, pt)) in args.iter().zip(sig.params.iter()) {
                let got = self.check_expr_ref(a, pt);
                if got != *pt && got != MirType::Unit {
                    self.ctx.diags.push(diag_err(
                        "E0102",
                        a.span(),
                        format!(
                            "argument type mismatch: expected `{}`, found `{}`",
                            pt.canonical_name(),
                            got.canonical_name()
                        ),
                        "type mismatch",
                        None,
                    ));
                }
            }
            self.ctx.call_targets.insert(
                key_of(node),
                CallTarget::HelperFn {
                    name: cname,
                    ret: sig.ret.clone(),
                },
            );
            return sig.ret;
        }

        self.ctx.diags.push(diag_err(
            "E0101",
            span_of(&p),
            format!("unknown function `{cname}`"),
            "undeclared function",
            None,
        ));
        MirType::Unit
    }

    fn check_math_intrinsic(
        &mut self,
        ik: IntrinsicKind,
        args: &[ExprRef],
        expected: &MirType,
        sp: core::ops::Range<usize>,
    ) -> MirType {
        let hint = if *expected != MirType::Unit {
            expected.clone()
        } else {
            MirType::F32
        };
        let mut tys = Vec::with_capacity(args.len());
        if let Some(first) = args.first() {
            let t0 = self.check_expr_ref(first, &hint);
            tys.push(t0.clone());
            for (idx, a) in args.iter().enumerate().skip(1) {
                let arg_hint = if *expected == MirType::Unit && t0 != MirType::Unit {
                    if ik == IntrinsicKind::Mix && idx == 2 {
                        if t0 == MirType::F64 {
                            MirType::F64
                        } else {
                            MirType::F32
                        }
                    } else {
                        t0.clone()
                    }
                } else {
                    hint.clone()
                };
                tys.push(self.check_expr_ref(a, &arg_hint));
            }
            if *expected == MirType::Unit
                && is_unsuffixed_num_expr(first)
                && let Some(t1) = tys.get(1).cloned()
                && ((tys[0] == MirType::I32 && t1.is_int() && t1 != MirType::I32)
                    || (tys[0] == MirType::F32 && t1 == MirType::F64))
            {
                tys[0] = self.check_expr_ref(first, &t1);
            }
        }
        match ik {
            IntrinsicKind::Dot | IntrinsicKind::Length => MirType::F32,
            IntrinsicKind::Cross => MirType::Vec3,
            IntrinsicKind::Mix => {
                if tys.len() != 3 {
                    self.ctx.diags.push(diag_err(
                        "E0102",
                        sp,
                        "`mix(a, b, t)` expects 3 arguments",
                        "wrong argument count",
                        None,
                    ));
                }
                tys.first().cloned().unwrap_or(MirType::F32)
            }
            _ => tys.first().cloned().unwrap_or(MirType::F32),
        }
    }

    fn check_if_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let has_let = has_token(node, SyntaxKind::KwLet);
        let blks = children_of(node, SyntaxKind::Block);
        let exprs = expr_children(node);
        let cond_ref = exprs.into_iter().find(|e| match e {
            ExprRef::Node(n) => n.kind() != SyntaxKind::Block && n.kind() != SyntaxKind::IfExpr,
            ExprRef::Tok(_) => true,
        });

        let mut alias_binding: Option<(
            String,
            MirType,
            core::ops::Range<usize>,
            Option<OptColInfo>,
        )> = None;
        if has_let {
            if let Some(cond) = cond_ref {
                let mut handled_opt_col = false;
                if let ExprRef::Node(ref cn) = cond
                    && cn.kind() == SyntaxKind::FieldExpr
                    && let Some(opt_info) = self.resolve_opt_col_ref(cn)
                {
                    handled_opt_col = true;
                    if let Some(pat) = first_child(node, SyntaxKind::Pattern)
                        && let Some(btok) = pattern_binding_token(&pat)
                    {
                        let sp = usize::from(btok.text_range().start())
                            ..usize::from(btok.text_range().end());
                        let bname = btok.text().to_owned();
                        self.ctx
                            .query_opt_aliases
                            .insert(key_of(node), bname.clone());
                        alias_binding =
                            Some((bname, opt_info.inner_ty.clone(), sp, Some(opt_info)));
                    }
                }
                if !handled_opt_col {
                    let cty = self.check_expr_ref(&cond, &MirType::Unit);
                    let inner_ty = match cty {
                        MirType::Option(inner) => *inner,
                        _ => {
                            self.ctx.diags.push(diag_err(
                                "E0102",
                                cond.span(),
                                format!(
                                    "`if let` requires `Option<T>`, found `{}`",
                                    cty.canonical_name()
                                ),
                                "expected `Option<T>`",
                                None,
                            ));
                            MirType::Unit
                        }
                    };
                    if let Some(pat) = first_child(node, SyntaxKind::Pattern)
                        && let Some(btok) = pattern_binding_token(&pat)
                    {
                        let sp = usize::from(btok.text_range().start())
                            ..usize::from(btok.text_range().end());
                        alias_binding = Some((btok.text().to_owned(), inner_ty, sp, None));
                    }
                }
            }
        } else if let Some(cond) = cond_ref {
            let cty = self.check_expr_ref(&cond, &MirType::Bool);
            if cty != MirType::Bool {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    cond.span(),
                    format!(
                        "`if` condition must be `bool`, found `{}`",
                        cty.canonical_name()
                    ),
                    "expected `bool`",
                    None,
                ));
            }
        }

        let then_ty = if let Some(then_blk) = blks.first() {
            self.push_scope();
            if let Some((bname, bty, sp, opt_info)) = alias_binding {
                let is_mut = opt_info.as_ref().is_some_and(|o| o.mutable);
                self.insert_var(bname, bty, is_mut, sp, false, opt_info);
            }
            let t = self.check_block(then_blk, expected);
            self.pop_scope();
            t
        } else {
            MirType::Unit
        };

        let else_ty = if let Some(else_if) = first_child(node, SyntaxKind::IfExpr) {
            self.check_if_expr(&else_if, expected)
        } else if let Some(else_blk) = blks.get(1) {
            self.check_block(else_blk, &then_ty)
        } else {
            MirType::Unit
        };

        if then_ty != MirType::Unit && else_ty != MirType::Unit && then_ty != else_ty {
            self.ctx.diags.push(diag_err(
                "E0102",
                span_of(node),
                format!(
                    "`if` branches have incompatible types `{}` and `{}`",
                    then_ty.canonical_name(),
                    else_ty.canonical_name()
                ),
                "branch type mismatch",
                None,
            ));
        }
        if blks.len() >= 2 || first_child(node, SyntaxKind::IfExpr).is_some() {
            then_ty
        } else {
            MirType::Unit
        }
    }

    fn resolve_opt_col_ref(&mut self, field_node: &SyntaxNode) -> Option<OptColInfo> {
        let base = expr_children(field_node).into_iter().next()?;
        let ExprRef::Node(bn) = base else { return None };
        if bn.kind() != SyntaxKind::Path {
            return None;
        }
        let cursor = path_text(&bn);
        let col_tok = tokens_non_trivia(field_node)
            .into_iter()
            .rfind(|t| t.kind() == SyntaxKind::Ident)?;
        let col_name = col_tok.text();
        let qs = self
            .query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == cursor)?;
        let term = qs
            .terms
            .iter()
            .find(|t| t.binding == col_name && t.optional)?;
        Some(OptColInfo {
            mutable: term.mutable,
            inner_ty: term.ty.clone(),
        })
    }

    fn check_match_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        let scrut_ty = if let Some(scrut) = expr_children(node)
            .into_iter()
            .find(|e| !matches!(e, ExprRef::Node(n) if n.kind() == SyntaxKind::Block))
        {
            self.check_expr_ref(&scrut, &MirType::Unit)
        } else {
            MirType::Unit
        };

        let mut has_wildcard = false;
        let mut seen_bool = [false; 2];
        let mut seen_opt = [false; 2];
        let mut seen_enum: HashSet<String> = HashSet::new();
        let mut arm_ty = expected.clone();

        for arm in children_of(node, SyntaxKind::MatchArm) {
            self.push_scope();
            if let Some(pat) = first_child(&arm, SyntaxKind::Pattern) {
                let ptxt = first_child(&pat, SyntaxKind::Path)
                    .map_or_else(|| path_text(&pat), |p| path_text(&p));
                if ptxt == "_" {
                    has_wildcard = true;
                } else if has_token(&pat, SyntaxKind::KwTrue) {
                    seen_bool[1] = true;
                } else if has_token(&pat, SyntaxKind::KwFalse) {
                    seen_bool[0] = true;
                } else if ptxt == "None" {
                    seen_opt[0] = true;
                } else if tokens_non_trivia(&pat)
                    .first()
                    .is_some_and(|t| t.text() == "Some")
                {
                    seen_opt[1] = true;
                    if let Some(btok) = pattern_binding_token(&pat) {
                        let inner = match &scrut_ty {
                            MirType::Option(i) => (**i).clone(),
                            _ => MirType::Unit,
                        };
                        let sp = usize::from(btok.text_range().start())
                            ..usize::from(btok.text_range().end());
                        self.insert_var(btok.text().to_owned(), inner, false, sp, false, None);
                    }
                } else if let Some((_, vname)) = ptxt.split_once("::") {
                    seen_enum.insert(vname.to_owned());
                }
            }
            let got = if let Some(blk) = first_child(&arm, SyntaxKind::Block) {
                self.check_block(&blk, &arm_ty)
            } else if let Some(ex) = expr_children(&arm).first() {
                self.check_expr_ref(ex, &arm_ty)
            } else {
                MirType::Unit
            };
            if arm_ty == MirType::Unit {
                arm_ty = got;
            } else if got != arm_ty && got != MirType::Unit {
                self.ctx.diags.push(diag_err(
                    "E0102",
                    span_of(&arm),
                    "match arm type mismatch",
                    "incompatible arm type",
                    None,
                ));
            }
            self.pop_scope();
        }

        if !has_wildcard {
            let exhaustive = match &scrut_ty {
                MirType::Bool => seen_bool[0] && seen_bool[1],
                MirType::Option(_) => seen_opt[0] && seen_opt[1],
                MirType::Enum { variants, .. } => {
                    variants.iter().all(|(v, _)| seen_enum.contains(v))
                }
                _ => false,
            };
            if !exhaustive {
                self.ctx.diags.push(diag_err(
                    "E0112",
                    span_of(node),
                    format!("non-exhaustive `match` on `{}`", scrut_ty.canonical_name()),
                    "missing match patterns",
                    Some("cover all variants or add a `_ => ...` wildcard arm"),
                ));
            }
        }
        arm_ty
    }

    fn build_query_terms(&mut self, qs: &SyntaxNode) -> (Vec<String>, Vec<QueryTermInfo>) {
        let mut terms = Vec::new();
        let mut bindings = Vec::new();
        let mut seen_comp: HashMap<String, (bool, core::ops::Range<usize>)> = HashMap::new();
        let mut seen_bindings = HashSet::new();

        for qt in children_of(qs, SyntaxKind::QueryTerm) {
            let toks = tokens_non_trivia(&qt);
            let bname = toks
                .first()
                .map_or_else(String::new, |t| t.text().to_owned());
            if !seen_bindings.insert(bname.clone()) {
                self.ctx.diags.push(diag_err(
                    "E0201",
                    span_of(&qt),
                    format!("duplicate binding `{bname}` in `query(...)`"),
                    "duplicate binding",
                    None,
                ));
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
            let mutable = has_token(&qt, SyntaxKind::KwMut);
            let optional = has_token(&qt, SyntaxKind::Question);
            let sp = span_of(&qt);

            if let Some(cinfo) = self.ctx.components.get(&cname).cloned() {
                self.ctx.used_items.insert(cname.clone());
                if mutable && cinfo.readonly {
                    self.ctx.diags.push(diag_err(
                        "E0302",
                        sp.clone(),
                        format!("cannot mutably query read-only component or relation `{cname}`"),
                        "immutable component/relation",
                        Some("change `&mut` to `&` (mutate relations via `add_relation`/`remove_relation`)"),
                    ));
                }
                if let Some((prev_mut, prev_sp)) = seen_comp.get(&cname) {
                    if *prev_mut || mutable {
                        self.ctx.diags.push(Diagnostic {
                            code: "E0201",
                            severity: Severity::Error,
                            span: sp.clone(),
                            message: format!(
                                "conflicting borrow of `{cname}` in same `query(...)`"
                            ),
                            label: "conflicts with earlier term".into(),
                            secondary: Some((prev_sp.clone(), "earlier term declared here".into())),
                            help: None,
                        });
                    }
                } else {
                    seen_comp.insert(cname.clone(), (mutable, sp));
                }
                let ty = MirType::Struct {
                    name: cinfo.name,
                    size: cinfo.size,
                    align: cinfo.align,
                    fields: cinfo.fields,
                };
                terms.push(QueryTermInfo {
                    binding: bname,
                    comp_name: cname,
                    mutable,
                    optional,
                    is_entity: false,
                    ty,
                });
            } else {
                self.ctx.diags.push(diag_err(
                    "E0101",
                    span_of(&p),
                    format!("unknown component `{cname}` in `query(...)`"),
                    "undeclared component",
                    None,
                ));
            }
        }
        (bindings, terms)
    }

    fn check_chain_expr(&mut self, node: &SyntaxNode, expected: &MirType) -> MirType {
        self.forbid_in_pure_fn("query/messages chain", span_of(node));
        let mut is_message = false;
        let mut msg_name = String::new();
        let mut msg_fields = Vec::new();
        let mut terms = Vec::new();

        if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
            let (_, built) = self.build_query_terms(&qs);
            terms = built;
        } else if let Some(ms) = first_child(node, SyntaxKind::MsgSrc) {
            is_message = true;
            if let Some(p) = first_child(&ms, SyntaxKind::Path) {
                msg_name = path_text(&p);
                if let Some(minfo) = self.ctx.messages.get(&msg_name).cloned() {
                    self.ctx.used_items.insert(msg_name.clone());
                    self.read_msgs.insert(msg_name.clone());
                    msg_fields = minfo.fields.clone();
                    let msg_ty = MirType::Struct {
                        name: minfo.name,
                        size: minfo.size,
                        align: minfo.align,
                        fields: minfo.fields,
                    };
                    terms.push(QueryTermInfo {
                        binding: String::new(),
                        comp_name: msg_name.clone(),
                        mutable: false,
                        optional: false,
                        is_entity: false,
                        ty: msg_ty,
                    });
                } else {
                    self.ctx.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        format!("unknown message `{msg_name}`"),
                        "undeclared message",
                        None,
                    ));
                }
            }
        }

        let ops = children_of(node, SyntaxKind::ChainOp);
        if ops.is_empty() {
            self.ctx.diags.push(diag_err(
                "E0207",
                span_of(node),
                "fluent chain has no terminal sink",
                "missing terminal sink (e.g. `.update(...)`, `.for_each(...)`, `.count()`)",
                None,
            ));
            return MirType::Unit;
        }

        let mut stage = 0u8; // 0=filter, 1=tap, 2=sink
        let mut has_entity_target = false;
        let mut has_named = false;
        let mut sink_ret = MirType::Unit;

        // Check nested .entity(...) disjointness if inside an enclosing query!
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

        for op in &ops {
            let op_name = tokens_non_trivia(op)
                .first()
                .map_or("", |t| t.text())
                .to_owned();
            if matches!(op_name.as_str(), "with" | "without" | "changed" | "added") {
                if stage > 0 {
                    self.ctx.diags.push(diag_err(
                        "E0207",
                        span_of(op),
                        format!(
                            "filter `.{op_name}` cannot appear after row taps or terminal sink"
                        ),
                        "out-of-order fluent chain stage",
                        None,
                    ));
                }
                if let Some(p) = first_child(op, SyntaxKind::Path) {
                    let cname = path_text(&p);
                    if !self.ctx.components.contains_key(&cname) {
                        self.ctx.diags.push(diag_err(
                            "E0101",
                            span_of(&p),
                            format!("unknown component `{cname}` in `.{op_name}<...>()`"),
                            "undeclared component",
                            None,
                        ));
                    } else {
                        self.ctx.used_items.insert(cname);
                    }
                }
            } else if op_name == "entity" {
                has_entity_target = true;
                if let Some(ex) = expr_children(op).first() {
                    let et = self.check_expr_ref(ex, &MirType::Entity);
                    if et != MirType::Entity {
                        self.ctx.diags.push(diag_err(
                            "E0102",
                            ex.span(),
                            "`.entity(...)` argument must be `Entity`",
                            "expected `Entity`",
                            None,
                        ));
                    }
                }
            } else if op_name == "named" {
                has_named = true;
                if !self.ctx.components.contains_key("EntityName") {
                    self.ctx.diags.push(diag_err(
                        "E0101",
                        span_of(op),
                        "`.named(...)` requires `extern component EntityName;`",
                        "missing `EntityName` declaration",
                        None,
                    ));
                } else {
                    self.ctx.used_items.insert("EntityName".into());
                }
                if let Some(ex) = expr_children(op).first() {
                    self.check_expr_ref(ex, &MirType::InlineStr(64));
                }
            } else if op_name == "filter" {
                if stage >= 2 {
                    self.ctx.diags.push(diag_err(
                        "E0207",
                        span_of(op),
                        "`.filter(...)` cannot appear after a terminal sink",
                        "out-of-order stage",
                        None,
                    ));
                }
                stage = 1;
                if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                    self.check_chain_closure(
                        &cl,
                        is_message,
                        &terms,
                        &msg_name,
                        &msg_fields,
                        &MirType::Bool,
                        true,
                    );
                }
            } else if op_name == "probe" {
                if stage >= 2 {
                    self.ctx.diags.push(diag_err(
                        "E0207",
                        span_of(op),
                        "`.probe(...)` cannot appear after a terminal sink",
                        "out-of-order stage",
                        None,
                    ));
                }
                stage = 1;
            } else {
                // Terminal sinks
                if stage >= 2 {
                    self.ctx.diags.push(diag_err(
                        "E0207",
                        span_of(op),
                        "chained multiple terminal sinks on one query",
                        "only one terminal sink is allowed",
                        None,
                    ));
                }
                stage = 2;
                let prev_par = self.in_par_chain;
                if self.has_par_attr && matches!(op_name.as_str(), "update" | "count" | "any") {
                    self.in_par_chain = true;
                }
                if self.has_par_attr && is_message {
                    self.ctx.diags.push(diag_err(
                        "E0202",
                        span_of(op),
                        "`@par` cannot be used with `messages<M>()` chains",
                        "message chains are sequential",
                        None,
                    ));
                }
                match op_name.as_str() {
                    "update" | "for_each" => {
                        if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                            self.check_chain_closure(
                                &cl,
                                is_message,
                                &terms,
                                &msg_name,
                                &msg_fields,
                                &MirType::Unit,
                                false,
                            );
                        }
                        sink_ret = MirType::Usize;
                    }
                    "spawn" => {
                        self.has_entity_cmds = true;
                        let cursor_name = tokens_non_trivia(op)
                            .into_iter()
                            .find(|t| t.kind() == SyntaxKind::Ident && t.text() != "spawn")
                            .map_or_else(|| "c".into(), |t| t.text().to_owned());
                        self.query_scopes.push(QueryScope {
                            is_message,
                            cursor_name,
                            allow_implicit_entity: false,
                            terms: terms.clone(),
                            msg_name: msg_name.clone(),
                            msg_fields: msg_fields.clone(),
                        });
                        self.push_scope();
                        if let Some(sb) = first_child(op, SyntaxKind::SpawnBody) {
                            self.check_spawn_body(&sb);
                        }
                        self.pop_scope();
                        self.query_scopes.pop();
                        sink_ret = MirType::Usize;
                    }
                    "despawn" => {
                        self.has_entity_cmds = true;
                        sink_ret = MirType::Usize;
                    }
                    "trigger" => {
                        self.has_entity_cmds = true;
                        if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                            self.check_chain_closure(
                                &cl,
                                is_message,
                                &terms,
                                &msg_name,
                                &msg_fields,
                                &MirType::Unit,
                                false,
                            );
                        }
                        sink_ret = MirType::Usize;
                    }
                    "send" => {
                        if self.has_par_attr {
                            self.ctx.diags.push(diag_err(
                                "E0202",
                                span_of(op),
                                "`@par` system cannot emit `.send(...)`",
                                "buffered message emission conflicts with `@par`",
                                None,
                            ));
                        }
                        if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                            let mty = self.check_chain_closure(
                                &cl,
                                is_message,
                                &terms,
                                &msg_name,
                                &msg_fields,
                                &MirType::Unit,
                                false,
                            );
                            if let MirType::Struct { name, .. } = mty {
                                self.sent_msgs.insert(name);
                            }
                        }
                        sink_ret = MirType::Usize;
                    }
                    "reduce" => {
                        if self.has_par_attr {
                            self.ctx.diags.push(diag_err(
                                "E0202",
                                span_of(op),
                                "`@par` cannot be used on sequential `.reduce(...)`",
                                "reduce is sequential",
                                None,
                            ));
                        }
                        let init_ty = expr_children(op)
                            .first()
                            .map_or(MirType::Unit, |e| self.check_expr_ref(e, expected));
                        if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                            let ctoks = tokens_non_trivia(&cl);
                            let params: Vec<String> = ctoks
                                .into_iter()
                                .skip(1)
                                .take_while(|t| t.kind() != SyntaxKind::Pipe)
                                .filter(|t| t.kind() == SyntaxKind::Ident)
                                .map(|t| t.text().to_owned())
                                .collect();
                            let acc_name = params.first().cloned().unwrap_or_else(|| "acc".into());
                            let item_name = params.get(1).cloned().unwrap_or_else(|| "c".into());
                            self.query_scopes.push(QueryScope {
                                is_message,
                                cursor_name: item_name,
                                allow_implicit_entity: false,
                                terms: terms.clone(),
                                msg_name: msg_name.clone(),
                                msg_fields: msg_fields.clone(),
                            });
                            self.push_scope();
                            self.insert_var(
                                acc_name,
                                init_ty.clone(),
                                false,
                                span_of(&cl),
                                true,
                                None,
                            );
                            let step_ty = if let Some(blk) = first_child(&cl, SyntaxKind::Block) {
                                self.check_block(&blk, &init_ty)
                            } else if let Some(ex) = expr_children(&cl).first() {
                                self.check_expr_ref(ex, &init_ty)
                            } else {
                                MirType::Unit
                            };
                            if step_ty != init_ty && step_ty != MirType::Unit {
                                self.ctx.diags.push(diag_err(
                                    "E0102",
                                    span_of(&cl),
                                    "`.reduce` step type does not match accumulator",
                                    "type mismatch",
                                    None,
                                ));
                            }
                            self.pop_scope();
                            self.query_scopes.pop();
                        }
                        sink_ret = init_ty;
                    }
                    "count" => sink_ret = MirType::Usize,
                    "any" => {
                        if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                            self.check_chain_closure(
                                &cl,
                                is_message,
                                &terms,
                                &msg_name,
                                &msg_fields,
                                &MirType::Bool,
                                true,
                            );
                        }
                        sink_ret = MirType::Bool;
                    }
                    _ => {}
                }
                self.in_par_chain = prev_par;
            }
        }

        if stage < 2 {
            self.ctx.diags.push(diag_err(
                "E0207",
                span_of(node),
                "fluent chain is missing a terminal sink",
                "add `.update(...)`, `.for_each(...)`, `.count()`, etc.",
                None,
            ));
        }

        // Check nested query disjointness
        if !self.query_scopes.is_empty() {
            if !has_entity_target {
                self.ctx.diags.push(diag_err(
                    "E0201",
                    span_of(node),
                    "nested queries inside a query closure must use `.entity(id)`",
                    "missing `.entity(...)` on nested query",
                    None,
                ));
            }
            for t in &terms {
                if !t.is_entity && (t.mutable || enclosing_muts.contains(&t.comp_name)) {
                    self.ctx.diags.push(diag_err(
                        "E0201",
                        span_of(node),
                        format!(
                            "nested `.entity(id)` query conflicts with enclosing `&mut {}`",
                            t.comp_name
                        ),
                        "nested borrow conflict",
                        Some("keep nested `.entity(id)` read-only and disjoint from outer `&mut` columns"),
                    ));
                }
            }
        }

        // Check 63-column ABI cap (including Changed/Added/synthetic EntityName)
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
            self.ctx.diags.push(diag_err(
                "E0203",
                span_of(node),
                format!("query accesses {data_cols} columns (> 63 ABI limit)"),
                "exceeds 63-column ChunkView bitmask limit",
                Some("split query or group cold fields into a companion component"),
            ));
        }

        sink_ret
    }

    #[allow(clippy::too_many_arguments)]
    fn check_chain_closure(
        &mut self,
        cl: &SyntaxNode,
        is_message: bool,
        terms: &[QueryTermInfo],
        msg_name: &str,
        msg_fields: &[MirField],
        expected: &MirType,
        require_bool: bool,
    ) -> MirType {
        let cursor_name = tokens_non_trivia(cl)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map_or_else(|| "c".into(), |t| t.text().to_owned());
        self.query_scopes.push(QueryScope {
            is_message,
            cursor_name,
            allow_implicit_entity: false,
            terms: terms.to_vec(),
            msg_name: msg_name.to_owned(),
            msg_fields: msg_fields.to_vec(),
        });
        self.push_scope();
        let ret = if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            self.check_block(&blk, expected)
        } else if let Some(ex) = expr_children(cl).first() {
            self.check_expr_ref(ex, expected)
        } else {
            MirType::Unit
        };
        if require_bool && ret != MirType::Bool {
            self.ctx.diags.push(diag_err(
                "E0102",
                span_of(cl),
                format!(
                    "predicate closure must return `bool`, found `{}`",
                    ret.canonical_name()
                ),
                "expected `bool`",
                None,
            ));
        }
        self.pop_scope();
        self.query_scopes.pop();
        ret
    }

    fn resolve_type_of_res(&self, rname: &str) -> MirType {
        self.ctx
            .resources
            .get(rname)
            .map_or(MirType::Unit, |r| MirType::Struct {
                name: r.name.clone(),
                size: r.size,
                align: r.align,
                fields: r.fields.clone(),
            })
    }
}

pub(crate) fn is_unsuffixed_num_expr(ex: &ExprRef) -> bool {
    match ex {
        ExprRef::Tok(t) => match t.kind() {
            SyntaxKind::IntLit => parse_int_u64(t.text()).is_some_and(|(_, s)| s.is_none()),
            SyntaxKind::FloatLit => parse_float_f64(t.text()).is_some_and(|(_, s)| s.is_none()),
            _ => false,
        },
        ExprRef::Node(n) => match n.kind() {
            SyntaxKind::ParenExpr | SyntaxKind::UnaryExpr => {
                expr_children(n).first().is_some_and(is_unsuffixed_num_expr)
            }
            SyntaxKind::BinaryExpr => {
                let ch = expr_children(n);
                ch.len() >= 2 && is_unsuffixed_num_expr(&ch[0]) && is_unsuffixed_num_expr(&ch[1])
            }
            _ => false,
        },
    }
}

fn swizzle_lane(b: u8) -> Option<u8> {
    match b {
        b'x' | b'r' => Some(0),
        b'y' | b'g' => Some(1),
        b'z' | b'b' => Some(2),
        b'w' | b'a' => Some(3),
        _ => None,
    }
}

fn vec_lanes(ty: &MirType) -> u8 {
    match ty {
        MirType::Vec2 => 2,
        MirType::Vec3 => 3,
        MirType::Vec4 | MirType::Quat => 4,
        _ => 0,
    }
}

trait SpanFix {
    fn span_range_fix(&self) -> core::ops::Range<usize>;
}
impl SpanFix for SyntaxNode {
    fn span_range_fix(&self) -> core::ops::Range<usize> {
        span_of(self)
    }
}
