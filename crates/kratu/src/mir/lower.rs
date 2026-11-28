//! CST/sema lowering to frozen structured MIR (including `fsm` single-query desugaring).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::types::{
    AssignOp, BinOp, MirConst, MirExpr, MirField, MirHelperFn, MirLValue, MirModule, MirObserver,
    MirObserverKind, MirOncePhase, MirPattern, MirQueryAccess, MirQueryChain, MirQueryTerm,
    MirResParam, MirScheduleEntry, MirSink, MirSpawn, MirSpawnComp, MirSystem, MirType, UnaryOp,
};
use crate::mir::MirStmt;
use crate::sema::{
    CallTarget, ConstVal, MethodTarget, SemaCtx, binary_op_kind, has_attr, is_expr_kind, key_of,
    parse_float_f64, parse_int_u64, token_key, unescape_str,
};
use crate::sema::{
    ExprRef, expr_children, expr_children_after_lparen, paths_before_lparen, pattern_binding_token,
};
use crate::syntax::{
    SyntaxKind, SyntaxNode, SyntaxToken, children_of, first_child, has_token, path_text,
    tokens_non_trivia,
};

pub(crate) fn lower_module(root: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirModule {
    let mut mir = MirModule {
        name: ctx.module_name.clone(),
        imports: ctx.imports.clone(),
        components: ctx.mir_components(),
        resources: ctx.mir_resources(),
        states: ctx
            .state_order
            .iter()
            .filter_map(|n| ctx.states.get(n).cloned())
            .collect(),
        relations: ctx.relations.clone(),
        events: ctx
            .event_order
            .iter()
            .filter_map(|n| ctx.events.get(n).map(|e| e.def.clone()))
            .collect(),
        messages: ctx.mir_messages(),
        helper_fns: Vec::new(),
        extern_fns: ctx.extern_fns.values().cloned().collect(),
        systems: Vec::new(),
        schedules: Vec::new(),
        observers: Vec::new(),
    };

    for f in children_of(root, SyntaxKind::FnDecl) {
        mir.helper_fns.push(lower_helper_fn(&f, ctx));
    }
    for s in children_of(root, SyntaxKind::SysDecl) {
        mir.systems.push(lower_sys(&s, ctx));
    }
    for f in children_of(root, SyntaxKind::FsmDecl) {
        mir.systems.push(lower_fsm_sys(&f, ctx));
    }
    for o in children_of(root, SyntaxKind::ObsDecl) {
        mir.observers.push(lower_obs(&o, ctx));
    }

    let mut scheduled_fsms = HashSet::new();
    for sc in children_of(root, SyntaxKind::SchedDecl) {
        lower_schedule(&sc, ctx, &mut mir.schedules, &mut scheduled_fsms);
    }
    for fsm_name in ctx.fsms.keys() {
        if !scheduled_fsms.contains(fsm_name) {
            mir.schedules.push(MirScheduleEntry {
                system: fsm_name.clone(),
                is_extern_sys: false,
                schedule: "FixedUpdate".into(),
                set_name: None,
                before_set: None,
                after_set: None,
                schedule_state: None,
                when_state: None,
                once_phase: None,
            });
        }
    }
    mir
}

#[derive(Clone, Debug)]
enum LocalBinding {
    Local(MirType),
    OptCol {
        query_idx: u32,
        term_idx: u32,
        col_idx: u32,
        sparse: bool,
        ty: MirType,
    },
}

#[derive(Clone, Debug)]
struct LowerQueryScope {
    query_idx: u32,
    is_message: bool,
    cursor_name: String,
    allow_implicit_entity: bool,
    terms: Vec<MirQueryTerm>,
}

struct Lowerer<'a, 'b> {
    ctx: &'a SemaCtx<'b>,
    res_params: Vec<(String, MirResParam)>,
    queries: Vec<MirQueryChain>,
    query_scopes: Vec<LowerQueryScope>,
    locals: Vec<HashMap<String, LocalBinding>>,
    event_payload: Option<(String, MirType)>,
    event_target: Option<String>,
    temp_counter: u32,
    in_spawn_loop: bool,
}

impl<'a, 'b> Lowerer<'a, 'b> {
    fn new(
        ctx: &'a SemaCtx<'b>,
        res_params: Vec<(String, MirResParam)>,
        event_payload: Option<(String, MirType)>,
        event_target: Option<String>,
    ) -> Self {
        Self {
            ctx,
            res_params,
            queries: Vec::new(),
            query_scopes: Vec::new(),
            locals: vec![HashMap::new()],
            event_payload,
            event_target,
            temp_counter: 0,
            in_spawn_loop: false,
        }
    }

    fn fresh_temp(&mut self) -> String {
        self.temp_counter += 1;
        format!("__kratu_tmp_{}", self.temp_counter)
    }

    fn push_scope(&mut self) {
        self.locals.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.locals.pop();
    }

    fn bind_local(&mut self, name: String, binding: LocalBinding) {
        if let Some(s) = self.locals.last_mut() {
            s.insert(name, binding);
        }
    }

    fn lookup_local(&self, name: &str) -> Option<&LocalBinding> {
        self.locals.iter().rev().find_map(|s| s.get(name))
    }

    fn lower_block_stmts(&mut self, blk: &SyntaxNode) -> Vec<MirStmt> {
        let (mut stmts, tail) = self.lower_block(blk);
        if let Some(t) = tail {
            push_tail_expr_as_stmt(t, &mut stmts);
        }
        stmts
    }

    fn lower_block(&mut self, blk: &SyntaxNode) -> (Vec<MirStmt>, Option<MirExpr>) {
        self.push_scope();
        let mut stmts = Vec::new();
        let mut tail = None;
        let children: Vec<SyntaxNode> = blk.children().collect();
        for (i, ch) in children.iter().enumerate() {
            let is_last = i + 1 == children.len();
            if is_last && is_expr_kind(ch.kind()) {
                tail = Some(self.lower_expr_node(ch, &mut stmts));
            } else {
                self.lower_stmt(ch, &mut stmts);
            }
        }
        if tail.is_none()
            && let Some(ExprRef::Tok(t)) = expr_children(blk).last()
        {
            tail = Some(self.lower_expr_ref(&ExprRef::Tok(t.clone()), &mut stmts));
        }
        self.pop_scope();
        (stmts, tail)
    }

    fn lower_stmt(&mut self, stmt: &SyntaxNode, out: &mut Vec<MirStmt>) {
        match stmt.kind() {
            SyntaxKind::LetStmt => {
                let mut toks = tokens_non_trivia(stmt).into_iter();
                let _ = toks.next(); // let
                let mutable = has_token(stmt, SyntaxKind::KwMut);
                let name = toks
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map_or_else(String::new, |t| t.text().to_owned());
                if let Some(ex) = expr_children(stmt).into_iter().next() {
                    let mut expr = self.lower_expr_ref(&ex, out);
                    if let MirExpr::QueryExpr(ref mut q) = expr {
                        q.bind_result = Some(name.clone());
                        if let Some(slot) = self.queries.get_mut(q.query_idx as usize) {
                            *slot = (**q).clone();
                        }
                    }
                    let ty = self
                        .ctx
                        .expr_types
                        .get(&key_of(stmt))
                        .cloned()
                        .unwrap_or_else(|| expr.ty());
                    self.bind_local(name.clone(), LocalBinding::Local(ty.clone()));
                    out.push(MirStmt::Let {
                        name,
                        ty,
                        mutable,
                        expr,
                    });
                }
            }
            SyntaxKind::AssignOrExprStmt => {
                let exprs = expr_children(stmt);
                if exprs.len() == 2 {
                    let target = self.lower_lvalue(&exprs[0], out);
                    let rhs = self.lower_expr_ref(&exprs[1], out);
                    let op = assign_op_of(stmt);
                    out.push(MirStmt::Assign {
                        target,
                        op,
                        expr: rhs,
                    });
                } else if let Some(ex) = exprs.first() {
                    if let ExprRef::Node(n) = ex
                        && n.kind() == SyntaxKind::ChainExpr
                    {
                        let q = self.lower_chain(n, out);
                        out.push(MirStmt::QueryChain(Box::new(q)));
                    } else if let ExprRef::Node(n) = ex
                        && n.kind() == SyntaxKind::CallExpr
                        && let Some(p) = first_child(n, SyntaxKind::Path)
                        && let Some(gk) = path_text(&p).strip_prefix("debug::")
                    {
                        let kind = match gk {
                            "gizmo_line" => 0,
                            "gizmo_sphere" => 1,
                            _ => 2,
                        };
                        let args = first_child(n, SyntaxKind::ArgList)
                            .map(|al| {
                                expr_children(&al)
                                    .iter()
                                    .map(|a| self.lower_expr_ref(a, out))
                                    .collect()
                            })
                            .unwrap_or_default();
                        out.push(MirStmt::DebugGizmo { kind, args });
                    } else {
                        let e = self.lower_expr_ref(ex, out);
                        push_tail_expr_as_stmt(e, out);
                    }
                }
            }
            SyntaxKind::SpawnStmt => {
                if let Some(sb) = first_child(stmt, SyntaxKind::SpawnBody) {
                    let sp = self.lower_spawn_body(&sb, out);
                    out.push(MirStmt::Spawn(sp));
                }
            }
            SyntaxKind::SpawnBatchStmt => {
                let exprs = expr_children(stmt);
                let start = exprs
                    .first()
                    .map_or(MirExpr::Literal(MirConst::U32(0)), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let end = exprs
                    .get(1)
                    .map_or(MirExpr::Literal(MirConst::U32(0)), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let inclusive = has_token(stmt, SyntaxKind::DotDotEq);
                let var = tokens_non_trivia(stmt)
                    .into_iter()
                    .rev()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map_or_else(|| "i".into(), |t| t.text().to_owned());
                self.push_scope();
                self.bind_local(var.clone(), LocalBinding::Local(MirType::U32));
                let prev_loop = self.in_spawn_loop;
                self.in_spawn_loop = true;
                let item = first_child(stmt, SyntaxKind::SpawnBody)
                    .map_or_else(empty_spawn, |sb| self.lower_spawn_body(&sb, out));
                self.in_spawn_loop = prev_loop;
                self.pop_scope();
                out.push(MirStmt::SpawnBatch {
                    var,
                    start,
                    end,
                    inclusive,
                    item,
                });
            }
            SyntaxKind::InsertStmt => {
                let entity = expr_children(stmt)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let comps = children_of(stmt, SyntaxKind::CompInitEntry)
                    .iter()
                    .filter_map(|ce| self.lower_comp_init(ce, out))
                    .collect();
                out.push(MirStmt::Insert { entity, comps });
            }
            SyntaxKind::RemoveStmt => {
                let entity = expr_children_after_lparen(stmt)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let comps = paths_before_lparen(stmt).iter().map(path_text).collect();
                out.push(MirStmt::Remove { entity, comps });
            }
            SyntaxKind::DespawnStmt => {
                let entity = expr_children(stmt)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                out.push(MirStmt::Despawn { entity });
            }
            SyntaxKind::SetStateStmt => {
                if let Some(p) = first_child(stmt, SyntaxKind::Path)
                    && let Some((st, v)) = resolve_state_var(self.ctx, &path_text(&p))
                {
                    out.push(MirStmt::SetState {
                        state: st,
                        variant: v,
                    });
                }
            }
            SyntaxKind::RelStmt => {
                let is_add = tokens_non_trivia(stmt)
                    .first()
                    .is_some_and(|t| t.text() == "add_relation");
                let rel =
                    first_child(stmt, SyntaxKind::Path).map_or_else(String::new, |p| path_text(&p));
                let exprs = expr_children_after_lparen(stmt);
                let src = exprs.first().map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
                let dst = exprs.get(1).map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
                if is_add {
                    out.push(MirStmt::AddRelation { rel, src, dst });
                } else {
                    out.push(MirStmt::RemoveRelation { rel, src, dst });
                }
            }
            SyntaxKind::TriggerStmt => {
                let exprs = expr_children(stmt);
                let (target, payload) = if exprs.len() == 2 {
                    (
                        Some(self.lower_expr_ref(&exprs[0], out)),
                        self.lower_expr_ref(&exprs[1], out),
                    )
                } else {
                    (
                        None,
                        exprs.first().map_or(MirExpr::Literal(MirConst::Unit), |e| {
                            self.lower_expr_ref(e, out)
                        }),
                    )
                };
                let event = match payload.ty() {
                    MirType::Struct { name, .. } => name,
                    _ => String::new(),
                };
                out.push(MirStmt::Trigger {
                    target,
                    event,
                    payload,
                });
            }
            SyntaxKind::SendStmt => {
                let payload = expr_children(stmt)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let message = match payload.ty() {
                    MirType::Struct { name, .. } => name,
                    _ => String::new(),
                };
                out.push(MirStmt::SendMsg { message, payload });
            }
            SyntaxKind::IfStmt => {
                if let Some(ife) = first_child(stmt, SyntaxKind::IfExpr) {
                    self.lower_if_stmt(&ife, out);
                }
            }
            SyntaxKind::MatchStmt => {
                if let Some(me) = first_child(stmt, SyntaxKind::MatchExpr) {
                    self.lower_match_stmt(&me, out);
                }
            }
            SyntaxKind::ForStmt => {
                let var = tokens_non_trivia(stmt)
                    .into_iter()
                    .nth(1)
                    .map_or_else(|| "i".into(), |t| t.text().to_owned());
                let exprs = expr_children(stmt);
                let start = exprs
                    .first()
                    .map_or(MirExpr::Literal(MirConst::I32(0)), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let end = exprs
                    .get(1)
                    .map_or(MirExpr::Literal(MirConst::I32(0)), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let inclusive = has_token(stmt, SyntaxKind::DotDotEq);
                self.push_scope();
                self.bind_local(var.clone(), LocalBinding::Local(MirType::I32));
                let body = first_child(stmt, SyntaxKind::Block)
                    .map_or_else(Vec::new, |b| self.lower_block_stmts(&b));
                self.pop_scope();
                out.push(MirStmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                });
            }
            SyntaxKind::BreakStmt => out.push(MirStmt::Break),
            SyntaxKind::ContinueStmt => out.push(MirStmt::Continue),
            SyntaxKind::ReturnStmt => {
                let val = expr_children(stmt)
                    .first()
                    .map(|e| self.lower_expr_ref(e, out));
                out.push(MirStmt::Return(val));
            }
            SyntaxKind::LogStmt => {
                let toks = tokens_non_trivia(stmt);
                let level = match toks.first().map(|t| t.text()) {
                    Some("trace") => 0,
                    Some("debug") => 1,
                    Some("info") => 2,
                    Some("warn") => 3,
                    _ => 4,
                };
                let fmt = toks
                    .iter()
                    .find(|t| t.kind() == SyntaxKind::StringLit)
                    .map_or_else(String::new, |t| unescape_str(t.text()));
                let args = expr_children(stmt)
                    .into_iter()
                    .skip(1)
                    .map(|e| self.lower_expr_ref(&e, out))
                    .collect();
                out.push(MirStmt::Log { level, fmt, args });
            }
            SyntaxKind::AssertStmt => {
                let exprs = expr_children(stmt);
                let cond = exprs
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Bool(true)), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let msg = tokens_non_trivia(stmt)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::StringLit)
                    .map_or_else(String::new, |t| unescape_str(t.text()));
                out.push(MirStmt::Assert { cond, msg });
            }
            _ => {
                if stmt.kind() == SyntaxKind::IfExpr {
                    self.lower_if_stmt(stmt, out);
                } else if stmt.kind() == SyntaxKind::MatchExpr {
                    self.lower_match_stmt(stmt, out);
                } else if is_expr_kind(stmt.kind()) {
                    let _ = self.lower_expr_node(stmt, out);
                }
            }
        }
    }

    fn lower_if_stmt(&mut self, ife: &SyntaxNode, out: &mut Vec<MirStmt>) {
        let has_let = has_token(ife, SyntaxKind::KwLet);
        let blks = children_of(ife, SyntaxKind::Block);
        let cond_ref = expr_children(ife).into_iter().find(|e| match e {
            ExprRef::Node(n) => n.kind() != SyntaxKind::Block && n.kind() != SyntaxKind::IfExpr,
            ExprRef::Tok(_) => true,
        });

        if has_let {
            if let Some(alias) = self.ctx.query_opt_aliases.get(&key_of(ife)).cloned()
                && let Some(ExprRef::Node(ref cn)) = cond_ref
                && let Some((qidx, tidx, cidx, sparse, ty)) = self.resolve_opt_col_meta(cn)
            {
                let cond = MirExpr::QueryOptIsSome {
                    query_idx: qidx,
                    term_idx: tidx,
                    col_idx: cidx,
                    sparse,
                };
                self.push_scope();
                self.bind_local(
                    alias,
                    LocalBinding::OptCol {
                        query_idx: qidx,
                        term_idx: tidx,
                        col_idx: cidx,
                        sparse,
                        ty,
                    },
                );
                let then_body = blks
                    .first()
                    .map_or_else(Vec::new, |b| self.lower_block_stmts(b));
                self.pop_scope();
                let mut else_body = Vec::new();
                if let Some(eif) = first_child(ife, SyntaxKind::IfExpr) {
                    self.lower_if_stmt(&eif, &mut else_body);
                } else if let Some(eb) = blks.get(1) {
                    else_body = self.lower_block_stmts(eb);
                }
                out.push(MirStmt::If {
                    cond,
                    then_body,
                    else_body,
                });
                return;
            }
            // POD Option<T> if let -> MirStmt::Match
            let scrutinee = cond_ref
                .as_ref()
                .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
            let scrutinee_ty = scrutinee.ty();
            let bname = first_child(ife, SyntaxKind::Pattern)
                .and_then(|p| pattern_binding_token(&p))
                .map_or_else(|| "_".into(), |t| t.text().to_owned());
            let inner_ty = match &scrutinee_ty {
                MirType::Option(i) => i.as_ref().clone(),
                _ => MirType::Unit,
            };
            self.push_scope();
            self.bind_local(bname.clone(), LocalBinding::Local(inner_ty));
            let then_body = blks
                .first()
                .map_or_else(Vec::new, |b| self.lower_block_stmts(b));
            self.pop_scope();
            let mut else_body = Vec::new();
            if let Some(eif) = first_child(ife, SyntaxKind::IfExpr) {
                self.lower_if_stmt(&eif, &mut else_body);
            } else if let Some(eb) = blks.get(1) {
                else_body = self.lower_block_stmts(eb);
            }
            out.push(MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms: vec![
                    (
                        MirPattern::Some {
                            binding: Some(bname),
                            inner: Box::new(MirPattern::Wildcard),
                        },
                        then_body,
                    ),
                    (MirPattern::None, else_body),
                ],
            });
            return;
        }

        let cond = cond_ref
            .as_ref()
            .map_or(MirExpr::Literal(MirConst::Bool(false)), |e| {
                self.lower_expr_ref(e, out)
            });
        let then_body = blks
            .first()
            .map_or_else(Vec::new, |b| self.lower_block_stmts(b));
        let mut else_body = Vec::new();
        if let Some(eif) = first_child(ife, SyntaxKind::IfExpr) {
            self.lower_if_stmt(&eif, &mut else_body);
        } else if let Some(eb) = blks.get(1) {
            else_body = self.lower_block_stmts(eb);
        }
        out.push(MirStmt::If {
            cond,
            then_body,
            else_body,
        });
    }

    fn lower_match_stmt(&mut self, me: &SyntaxNode, out: &mut Vec<MirStmt>) {
        let scrutinee = expr_children(me)
            .into_iter()
            .find(|e| !matches!(e, ExprRef::Node(n) if n.kind() == SyntaxKind::Block))
            .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                self.lower_expr_ref(&e, out)
            });
        let scrutinee_ty = scrutinee.ty();
        let mut arms = Vec::new();
        for arm in children_of(me, SyntaxKind::MatchArm) {
            self.push_scope();
            let pat = first_child(&arm, SyntaxKind::Pattern).map_or(MirPattern::Wildcard, |p| {
                self.lower_pattern(&p, &scrutinee_ty)
            });
            let body = if let Some(blk) = first_child(&arm, SyntaxKind::Block) {
                self.lower_block_stmts(&blk)
            } else if let Some(ex) = expr_children(&arm).first() {
                let mut b = Vec::new();
                let e = self.lower_expr_ref(ex, &mut b);
                push_tail_expr_as_stmt(e, &mut b);
                b
            } else {
                Vec::new()
            };
            self.pop_scope();
            arms.push((pat, body));
        }
        out.push(MirStmt::Match {
            scrutinee,
            scrutinee_ty,
            arms,
        });
    }

    fn lower_pattern(&mut self, pat: &SyntaxNode, scrut_ty: &MirType) -> MirPattern {
        let toks = tokens_non_trivia(pat);
        if toks.first().is_some_and(|t| t.kind() == SyntaxKind::Minus)
            && let Some(it) = toks.get(1)
            && let Some((v, _)) = parse_int_u64(it.text())
        {
            return MirPattern::Int(-(v as i64));
        }
        if let Some(t) = toks.first() {
            match t.kind() {
                SyntaxKind::IntLit => {
                    if let Some((v, _)) = parse_int_u64(t.text()) {
                        return MirPattern::Int(v as i64);
                    }
                }
                SyntaxKind::KwTrue => return MirPattern::Bool(true),
                SyntaxKind::KwFalse => return MirPattern::Bool(false),
                _ => {}
            }
        }
        if toks.first().is_some_and(|t| t.text() == "Some")
            && let Some(inner_p) = first_child(pat, SyntaxKind::Pattern)
        {
            let inner_ty = match scrut_ty {
                MirType::Option(i) => (**i).clone(),
                _ => MirType::Unit,
            };
            let bname = pattern_binding_token(&inner_p).map(|t| t.text().to_owned());
            if let Some(ref bn) = bname
                && bn != "_"
            {
                self.bind_local(bn.clone(), LocalBinding::Local(inner_ty));
            }
            return MirPattern::Some {
                binding: bname.filter(|b| b != "_"),
                inner: Box::new(MirPattern::Wildcard),
            };
        }
        let txt =
            first_child(pat, SyntaxKind::Path).map_or_else(|| path_text(pat), |p| path_text(&p));
        if txt == "_" {
            return MirPattern::Wildcard;
        }
        if txt == "None" {
            return MirPattern::None;
        }
        if let Some((_, vname)) = txt.split_once("::")
            && let MirType::Enum { variants, .. } = scrut_ty
            && let Some((_, d)) = variants.iter().find(|(vn, _)| vn == vname)
        {
            return MirPattern::EnumVariant(*d);
        }
        MirPattern::Wildcard
    }

    fn lower_spawn_body(&mut self, sb: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirSpawn {
        let comps = children_of(sb, SyntaxKind::CompInitEntry)
            .iter()
            .filter_map(|ce| self.lower_comp_init(ce, out))
            .collect();
        let children = first_child(sb, SyntaxKind::ChildrenBlock)
            .map(|cb| {
                children_of(&cb, SyntaxKind::SpawnBody)
                    .iter()
                    .map(|csb| self.lower_spawn_body(csb, out))
                    .collect()
            })
            .unwrap_or_default();
        MirSpawn {
            comps,
            children,
            temp_slot: None,
        }
    }

    fn lower_comp_init(&mut self, ce: &SyntaxNode, out: &mut Vec<MirStmt>) -> Option<MirSpawnComp> {
        let p = first_child(ce, SyntaxKind::Path)?;
        let path = path_text(&p);

        if let Some(al) = first_child(ce, SyntaxKind::ArgList) {
            let args = expr_children(&al);
            if path == "EntityName" {
                let cinfo = self.ctx.components.get("EntityName")?;
                let s = args
                    .first()
                    .map(|a| {
                        if self.in_spawn_loop {
                            let mut tmp = Vec::new();
                            let e = self.lower_expr_ref(a, &mut tmp);
                            wrap_stmts_in_if_expr(tmp, e)
                        } else {
                            self.lower_expr_ref(a, out)
                        }
                    })
                    .unwrap_or_else(|| MirExpr::Literal(MirConst::Str(String::new())));
                return Some(MirSpawnComp {
                    comp_name: "EntityName".into(),
                    is_extern: true,
                    size: cinfo.size,
                    align: cinfo.align,
                    default_bytes: cinfo.default_bytes.clone(),
                    field_writes: vec![(0, s)],
                });
            }
            if path == "DespawnOnExit" {
                let cinfo = self.ctx.components.get("DespawnOnExit")?;
                let mut writes = Vec::new();
                if let Some(ExprRef::Node(sp_node)) = args.first()
                    && let Some((st, var)) = resolve_state_var(self.ctx, &path_text(sp_node))
                {
                    writes.push((0, MirExpr::StateHandle(st)));
                    writes.push((4, MirExpr::Literal(MirConst::U32(var))));
                }
                return Some(MirSpawnComp {
                    comp_name: "DespawnOnExit".into(),
                    is_extern: true,
                    size: cinfo.size,
                    align: cinfo.align,
                    default_bytes: cinfo.default_bytes.clone(),
                    field_writes: writes,
                });
            }
            return None;
        }

        if let Some((fsm_name, var_name)) = path.split_once("::")
            && let Some(fsm) = self.ctx.fsms.get(fsm_name)
            && let Some((_, d)) = fsm.variants.iter().find(|(v, _)| v == var_name)
        {
            return Some(MirSpawnComp {
                comp_name: fsm_name.to_owned(),
                is_extern: false,
                size: 1,
                align: 1,
                default_bytes: vec![fsm.default_variant as u8],
                field_writes: vec![(
                    0,
                    MirExpr::Literal(MirConst::EnumVariant {
                        enum_name: fsm_name.to_owned(),
                        discriminant: *d,
                        ty: fsm.enum_ty.clone(),
                    }),
                )],
            });
        }

        let cinfo = self.ctx.components.get(&path)?;
        let field_writes = if let Some(fil) = first_child(ce, SyntaxKind::FieldInitList) {
            self.lower_field_writes(&fil, &cinfo.fields, out)
        } else {
            Vec::new()
        };
        Some(MirSpawnComp {
            comp_name: cinfo.name.clone(),
            is_extern: cinfo.is_extern,
            size: cinfo.size,
            align: cinfo.align,
            default_bytes: cinfo.default_bytes.clone(),
            field_writes,
        })
    }

    fn lower_field_writes(
        &mut self,
        fil: &SyntaxNode,
        fields: &[MirField],
        out: &mut Vec<MirStmt>,
    ) -> Vec<(u32, MirExpr)> {
        let mut writes = Vec::new();
        for fi in children_of(fil, SyntaxKind::FieldInit) {
            let Some(ftok) = tokens_non_trivia(&fi)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
            else {
                continue;
            };
            let fname = ftok.text();
            let Some(f) = fields.iter().find(|f| !f.is_padding && f.name == fname) else {
                continue;
            };
            let expr = if let Some(ex) = expr_children(&fi).first() {
                if self.in_spawn_loop {
                    let mut tmp = Vec::new();
                    let e = self.lower_expr_ref(ex, &mut tmp);
                    wrap_stmts_in_if_expr(tmp, e)
                } else {
                    self.lower_expr_ref(ex, out)
                }
            } else {
                MirExpr::Local {
                    name: fname.to_owned(),
                    ty: f.ty.clone(),
                }
            };
            writes.push((f.offset, expr));
        }
        writes
    }

    fn lower_lvalue(&mut self, ex: &ExprRef, out: &mut Vec<MirStmt>) -> MirLValue {
        let ExprRef::Node(node) = ex else {
            return MirLValue::Local {
                name: String::new(),
                ty: MirType::Unit,
            };
        };
        let ty = self
            .ctx
            .expr_types
            .get(&key_of(node))
            .cloned()
            .unwrap_or(MirType::Unit);
        match node.kind() {
            SyntaxKind::Path => {
                let name = path_text(node);
                if let Some(LocalBinding::OptCol {
                    query_idx,
                    term_idx,
                    col_idx,
                    sparse,
                    ty,
                }) = self.lookup_local(&name).cloned()
                {
                    return MirLValue::QueryCol {
                        query_idx,
                        term_idx,
                        col_idx,
                        is_opt: true,
                        sparse,
                        ty,
                    };
                }
                if let Some((idx, (_, rp))) = self
                    .res_params
                    .iter()
                    .enumerate()
                    .find(|(_, (b, _))| b == &name)
                {
                    return MirLValue::Res {
                        res_idx: idx as u32,
                        ty: MirType::Struct {
                            name: rp.res_name.clone(),
                            size: rp.size,
                            align: rp.align,
                            fields: rp.fields.clone(),
                        },
                    };
                }
                MirLValue::Local { name, ty }
            }
            SyntaxKind::FieldExpr => {
                let Some(base) = expr_children(node).into_iter().next() else {
                    return MirLValue::Local {
                        name: String::new(),
                        ty,
                    };
                };
                let fname = tokens_non_trivia(node)
                    .into_iter()
                    .rfind(|t| t.kind() == SyntaxKind::Ident)
                    .map_or_else(String::new, |t| t.text().to_owned());

                if let ExprRef::Node(ref bn) = base
                    && bn.kind() == SyntaxKind::Path
                {
                    let bname = path_text(bn);
                    if let Some(qs) = self
                        .query_scopes
                        .iter()
                        .rev()
                        .find(|q| q.cursor_name == bname)
                        && let Some(term) = qs
                            .terms
                            .iter()
                            .find(|t| t.binding.as_deref() == Some(fname.as_str()))
                    {
                        return MirLValue::QueryCol {
                            query_idx: qs.query_idx,
                            term_idx: term.term_idx.unwrap_or(0),
                            col_idx: term.col_idx.unwrap_or(0),
                            is_opt: matches!(
                                term.access,
                                MirQueryAccess::OptRead | MirQueryAccess::OptWrite
                            ),
                            sparse: term.sparse,
                            ty: term.ty.clone(),
                        };
                    }
                }

                let base_lv = self.lower_lvalue(&base, out);
                if self.ctx.swizzle_lvalues.contains(&key_of(node)) {
                    let lane = fname.bytes().next().and_then(swizzle_lane).unwrap_or(0);
                    return MirLValue::Field {
                        base: Box::new(base_lv),
                        offset: u32::from(lane) * 4,
                        ty: MirType::F32,
                    };
                }
                let base_ty = lvalue_ty(&base_lv);
                let offset = match &base_ty {
                    MirType::Struct { fields, .. } => fields
                        .iter()
                        .find(|f| !f.is_padding && f.name == fname)
                        .map_or(0, |f| f.offset),
                    _ => 0,
                };
                MirLValue::Field {
                    base: Box::new(base_lv),
                    offset,
                    ty,
                }
            }
            SyntaxKind::IndexExpr => {
                let ch = expr_children(node);
                let base_lv = self.lower_lvalue(&ch[0], out);
                let index = self.lower_expr_ref(&ch[1], out);
                let base_ty = lvalue_ty(&base_lv);
                let (len, elem_ty) = match base_ty {
                    MirType::Array(e, n) => (n, *e),
                    _ => (0, ty),
                };
                let elem_size = elem_ty.size();
                MirLValue::Index {
                    base: Box::new(base_lv),
                    index: Box::new(index),
                    elem_size,
                    len,
                    elem_ty,
                }
            }
            _ => MirLValue::Local {
                name: String::new(),
                ty,
            },
        }
    }

    fn lower_expr_ref(&mut self, ex: &ExprRef, out: &mut Vec<MirStmt>) -> MirExpr {
        match ex {
            ExprRef::Node(n) => self.lower_expr_node(n, out),
            ExprRef::Tok(t) => {
                let expected = self
                    .ctx
                    .token_types
                    .get(&token_key(t))
                    .cloned()
                    .or_else(|| {
                        t.parent()
                            .and_then(|p| self.ctx.expr_types.get(&key_of(&p)).cloned())
                    })
                    .unwrap_or(MirType::Unit);
                self.lower_expr_token(t, &expected)
            }
        }
    }

    fn lower_expr_token(&self, tok: &SyntaxToken, expected: &MirType) -> MirExpr {
        let c = match tok.kind() {
            SyntaxKind::KwTrue => MirConst::Bool(true),
            SyntaxKind::KwFalse => MirConst::Bool(false),
            SyntaxKind::StringLit => MirConst::Str(unescape_str(tok.text())),
            SyntaxKind::IntLit => {
                let (v, suf) = parse_int_u64(tok.text()).unwrap_or((0, None));
                match (suf, expected) {
                    (Some("_u8"), _) | (None, MirType::U8) => MirConst::U8(v as u8),
                    (Some("_i8"), _) | (None, MirType::I8) => MirConst::I8(v as i8),
                    (Some("_u16"), _) | (None, MirType::U16) => MirConst::U16(v as u16),
                    (Some("_i16"), _) | (None, MirType::I16) => MirConst::I16(v as i16),
                    (Some("_u32"), _) | (None, MirType::U32) => MirConst::U32(v as u32),
                    (Some("_i32"), _) | (None, MirType::I32) => MirConst::I32(v as i32),
                    (Some("_u64"), _) | (None, MirType::U64) => MirConst::U64(v),
                    (Some("_i64"), _) | (None, MirType::I64) => MirConst::I64(v as i64),
                    (None, MirType::Usize) => MirConst::Usize(v as usize),
                    (Some("_f32"), _) => MirConst::F32(v as f32),
                    (Some("_f64"), _) => MirConst::F64(v as f64),
                    _ if v > u32::MAX as u64 => MirConst::I64(v as i64),
                    _ => MirConst::I32(v as i32),
                }
            }
            SyntaxKind::FloatLit => {
                let (v, suf) = parse_float_f64(tok.text()).unwrap_or((0.0, None));
                match (suf, expected) {
                    (Some("_f64"), _) | (None, MirType::F64) => MirConst::F64(v),
                    _ => MirConst::F32(v as f32),
                }
            }
            _ => MirConst::Unit,
        };
        MirExpr::Literal(c)
    }

    fn lower_expr_node(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirExpr {
        let ty = self
            .ctx
            .expr_types
            .get(&key_of(node))
            .cloned()
            .unwrap_or(MirType::Unit);
        match node.kind() {
            SyntaxKind::ParenExpr => expr_children(node)
                .first()
                .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                }),
            SyntaxKind::Block => {
                let (stmts, tail) = self.lower_block(node);
                if stmts.is_empty() {
                    tail.unwrap_or(MirExpr::Literal(MirConst::Unit))
                } else {
                    MirExpr::IfExpr {
                        cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                        then_body: stmts,
                        then_val: tail.map(Box::new),
                        else_body: Vec::new(),
                        else_val: None,
                        ty,
                    }
                }
            }
            SyntaxKind::UnaryExpr => {
                let op = match tokens_non_trivia(node).first().map(|t| t.kind()) {
                    Some(SyntaxKind::Bang) => UnaryOp::Not,
                    Some(SyntaxKind::Tilde) => UnaryOp::BitNot,
                    _ => UnaryOp::Neg,
                };
                let expr = expr_children(node)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                MirExpr::Unary {
                    op,
                    expr: Box::new(expr),
                    ty,
                }
            }
            SyntaxKind::BinaryExpr => {
                let ch = expr_children(node);
                let op = match binary_op_kind(node) {
                    Some(SyntaxKind::Plus) => BinOp::Add,
                    Some(SyntaxKind::Minus) => BinOp::Sub,
                    Some(SyntaxKind::Star) => BinOp::Mul,
                    Some(SyntaxKind::Slash) => BinOp::Div,
                    Some(SyntaxKind::Percent) => BinOp::Rem,
                    Some(SyntaxKind::EqEq) => BinOp::Eq,
                    Some(SyntaxKind::Ne) => BinOp::Ne,
                    Some(SyntaxKind::Lt) => BinOp::Lt,
                    Some(SyntaxKind::Le) => BinOp::Le,
                    Some(SyntaxKind::Gt) => BinOp::Gt,
                    Some(SyntaxKind::Ge) => BinOp::Ge,
                    Some(SyntaxKind::AndAnd) => BinOp::And,
                    Some(SyntaxKind::OrOr) => BinOp::Or,
                    Some(SyntaxKind::Amp) => BinOp::BitAnd,
                    Some(SyntaxKind::Pipe) => BinOp::BitOr,
                    Some(SyntaxKind::Caret) => BinOp::BitXor,
                    Some(SyntaxKind::Shl) => BinOp::Shl,
                    _ => BinOp::Shr,
                };
                let lhs = self.lower_expr_ref(&ch[0], out);
                let rhs = self.lower_expr_ref(&ch[1], out);
                MirExpr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    ty,
                }
            }
            SyntaxKind::CastExpr => {
                let expr = expr_children(node)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let from = expr.ty();
                MirExpr::Cast {
                    expr: Box::new(expr),
                    from,
                    to: ty,
                }
            }
            SyntaxKind::ArrayExpr => {
                let is_repeat = has_token(node, SyntaxKind::Semi);
                let elems_raw = expr_children(node);
                let (elem_ty, count) = match &ty {
                    MirType::Array(e, n) => ((**e).clone(), *n),
                    _ => (MirType::Unit, elems_raw.len() as u32),
                };
                if is_repeat && !elems_raw.is_empty() {
                    let v = self.lower_expr_ref(&elems_raw[0], out);
                    MirExpr::ConstructArray {
                        elem_ty,
                        elems: vec![v],
                        repeat: Some(count),
                    }
                } else {
                    let elems = elems_raw
                        .iter()
                        .map(|e| self.lower_expr_ref(e, out))
                        .collect();
                    MirExpr::ConstructArray {
                        elem_ty,
                        elems,
                        repeat: None,
                    }
                }
            }
            SyntaxKind::IndexExpr => {
                let ch = expr_children(node);
                let base = self.lower_expr_ref(&ch[0], out);
                let index = self.lower_expr_ref(&ch[1], out);
                let (len, elem_ty) = match base.ty() {
                    MirType::Array(e, n) => (n, *e),
                    _ => (0, ty),
                };
                let elem_size = elem_ty.size();
                MirExpr::Index {
                    base: Box::new(base),
                    index: Box::new(index),
                    elem_size,
                    len,
                    elem_ty,
                }
            }
            SyntaxKind::StructLitExpr => {
                let name =
                    first_child(node, SyntaxKind::Path).map_or_else(String::new, |p| path_text(&p));
                let (default_bytes, fields) = if let Some(ev) = self.ctx.events.get(&name) {
                    (ev.def.default_bytes.clone(), ev.def.fields.clone())
                } else if let Some(msg) = self.ctx.messages.get(&name) {
                    (msg.default_bytes.clone(), msg.fields.clone())
                } else {
                    let db = self
                        .ctx
                        .struct_defaults
                        .get(&name)
                        .cloned()
                        .unwrap_or_default();
                    let fs = match &ty {
                        MirType::Struct { fields, .. } => fields.clone(),
                        _ => Vec::new(),
                    };
                    (db, fs)
                };
                let field_writes = first_child(node, SyntaxKind::FieldInitList)
                    .map(|fil| self.lower_field_writes(&fil, &fields, out))
                    .unwrap_or_default();
                MirExpr::ConstructStruct {
                    ty,
                    default_bytes,
                    field_writes,
                }
            }
            SyntaxKind::SomeExpr => {
                let expr = expr_children(node)
                    .first()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let inner_ty = expr.ty();
                MirExpr::OptionSome {
                    expr: Box::new(expr),
                    inner_ty,
                }
            }
            SyntaxKind::InStateExpr => {
                let (state, variant) = first_child(node, SyntaxKind::Path)
                    .and_then(|p| resolve_state_var(self.ctx, &path_text(&p)))
                    .unwrap_or_default();
                MirExpr::InState { state, variant }
            }
            SyntaxKind::IfExpr => self.lower_if_expr(node, out, &ty),
            SyntaxKind::MatchExpr => self.lower_match_expr(node, out, &ty),
            SyntaxKind::ChainExpr => {
                let q = self.lower_chain(node, out);
                MirExpr::QueryExpr(Box::new(q))
            }
            SyntaxKind::CallExpr => self.lower_call_expr(node, out),
            SyntaxKind::FieldExpr => self.lower_field_expr(node, out, &ty),
            SyntaxKind::Path => self.lower_path_expr(node, &ty),
            _ => MirExpr::Literal(MirConst::Unit),
        }
    }

    fn lower_if_expr(&mut self, ife: &SyntaxNode, out: &mut Vec<MirStmt>, ty: &MirType) -> MirExpr {
        let has_let = has_token(ife, SyntaxKind::KwLet);
        let blks = children_of(ife, SyntaxKind::Block);
        let cond_ref = expr_children(ife).into_iter().find(|e| match e {
            ExprRef::Node(n) => n.kind() != SyntaxKind::Block && n.kind() != SyntaxKind::IfExpr,
            ExprRef::Tok(_) => true,
        });

        if has_let {
            if let Some(alias) = self.ctx.query_opt_aliases.get(&key_of(ife)).cloned()
                && let Some(ExprRef::Node(ref cn)) = cond_ref
                && let Some((qidx, tidx, cidx, sparse, col_ty)) = self.resolve_opt_col_meta(cn)
            {
                let cond = MirExpr::QueryOptIsSome {
                    query_idx: qidx,
                    term_idx: tidx,
                    col_idx: cidx,
                    sparse,
                };
                self.push_scope();
                self.bind_local(
                    alias,
                    LocalBinding::OptCol {
                        query_idx: qidx,
                        term_idx: tidx,
                        col_idx: cidx,
                        sparse,
                        ty: col_ty,
                    },
                );
                let (then_body, then_val) = blks
                    .first()
                    .map_or_else(|| (Vec::new(), None), |b| self.lower_block(b));
                self.pop_scope();
                let (else_body, else_val) = if let Some(eif) = first_child(ife, SyntaxKind::IfExpr)
                {
                    let e = self.lower_if_expr(&eif, out, ty);
                    (Vec::new(), Some(e))
                } else if let Some(eb) = blks.get(1) {
                    self.lower_block(eb)
                } else {
                    (Vec::new(), None)
                };
                return MirExpr::IfExpr {
                    cond: Box::new(cond),
                    then_body,
                    then_val: then_val.map(Box::new),
                    else_body,
                    else_val: else_val.map(Box::new),
                    ty: ty.clone(),
                };
            }
            // POD Option<T> if let -> MatchExpr
            let scrutinee = cond_ref
                .as_ref()
                .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
            let scrutinee_ty = scrutinee.ty();
            let bname = first_child(ife, SyntaxKind::Pattern)
                .and_then(|p| pattern_binding_token(&p))
                .map_or_else(|| "_".into(), |t| t.text().to_owned());
            let inner_ty = match &scrutinee_ty {
                MirType::Option(i) => i.as_ref().clone(),
                _ => MirType::Unit,
            };
            self.push_scope();
            self.bind_local(bname.clone(), LocalBinding::Local(inner_ty));
            let (then_body, then_val) = blks
                .first()
                .map_or_else(|| (Vec::new(), None), |b| self.lower_block(b));
            self.pop_scope();
            let (else_body, else_val) = if let Some(eif) = first_child(ife, SyntaxKind::IfExpr) {
                let e = self.lower_if_expr(&eif, out, ty);
                (Vec::new(), Some(e))
            } else if let Some(eb) = blks.get(1) {
                self.lower_block(eb)
            } else {
                (Vec::new(), None)
            };
            return MirExpr::MatchExpr {
                scrutinee: Box::new(scrutinee),
                scrutinee_ty,
                arms: vec![
                    (
                        MirPattern::Some {
                            binding: Some(bname),
                            inner: Box::new(MirPattern::Wildcard),
                        },
                        then_body,
                        then_val.map(Box::new),
                    ),
                    (MirPattern::None, else_body, else_val.map(Box::new)),
                ],
                ty: ty.clone(),
            };
        }

        let cond = cond_ref
            .as_ref()
            .map_or(MirExpr::Literal(MirConst::Bool(false)), |e| {
                self.lower_expr_ref(e, out)
            });
        let (then_body, then_val) = blks
            .first()
            .map_or_else(|| (Vec::new(), None), |b| self.lower_block(b));
        let (else_body, else_val) = if let Some(eif) = first_child(ife, SyntaxKind::IfExpr) {
            let e = self.lower_if_expr(&eif, out, ty);
            (Vec::new(), Some(e))
        } else if let Some(eb) = blks.get(1) {
            self.lower_block(eb)
        } else {
            (Vec::new(), None)
        };
        MirExpr::IfExpr {
            cond: Box::new(cond),
            then_body,
            then_val: then_val.map(Box::new),
            else_body,
            else_val: else_val.map(Box::new),
            ty: ty.clone(),
        }
    }

    fn lower_match_expr(
        &mut self,
        me: &SyntaxNode,
        out: &mut Vec<MirStmt>,
        ty: &MirType,
    ) -> MirExpr {
        let scrutinee = expr_children(me)
            .into_iter()
            .find(|e| !matches!(e, ExprRef::Node(n) if n.kind() == SyntaxKind::Block))
            .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                self.lower_expr_ref(&e, out)
            });
        let scrutinee_ty = scrutinee.ty();
        let mut arms = Vec::new();
        for arm in children_of(me, SyntaxKind::MatchArm) {
            self.push_scope();
            let pat = first_child(&arm, SyntaxKind::Pattern).map_or(MirPattern::Wildcard, |p| {
                self.lower_pattern(&p, &scrutinee_ty)
            });
            let (stmts, val) = if let Some(blk) = first_child(&arm, SyntaxKind::Block) {
                self.lower_block(&blk)
            } else if let Some(ex) = expr_children(&arm).first() {
                let mut b = Vec::new();
                let v = self.lower_expr_ref(ex, &mut b);
                (b, Some(v))
            } else {
                (Vec::new(), None)
            };
            self.pop_scope();
            arms.push((pat, stmts, val.map(Box::new)));
        }
        MirExpr::MatchExpr {
            scrutinee: Box::new(scrutinee),
            scrutinee_ty,
            arms,
            ty: ty.clone(),
        }
    }

    fn lower_call_expr(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirExpr {
        let args: Vec<MirExpr> = first_child(node, SyntaxKind::ArgList)
            .map(|al| {
                expr_children(&al)
                    .iter()
                    .map(|a| self.lower_expr_ref(a, out))
                    .collect()
            })
            .unwrap_or_default();
        match self.ctx.call_targets.get(&key_of(node)).cloned() {
            Some(CallTarget::VecCtor(target_ty)) => {
                let mut elems = Vec::new();
                if args.len() == 1 && args[0].ty() == MirType::F32 {
                    let s = self.ensure_reusable_scalar(&args[0], out);
                    let lanes = match target_ty {
                        MirType::Vec2 => 2,
                        MirType::Vec3 => 3,
                        _ => 4,
                    };
                    for _ in 0..lanes {
                        elems.push(s.clone());
                    }
                } else {
                    for a in args {
                        match a.ty() {
                            MirType::F32 => elems.push(a),
                            MirType::Vec2 => {
                                let v = self.ensure_reusable_vec(&a, out);
                                for lane in 0..2 {
                                    elems.push(MirExpr::Swizzle {
                                        base: Box::new(v.clone()),
                                        src_lanes: 2,
                                        indices: vec![lane],
                                        ty: MirType::F32,
                                    });
                                }
                            }
                            MirType::Vec3 => {
                                let v = self.ensure_reusable_vec(&a, out);
                                for lane in 0..3 {
                                    elems.push(MirExpr::Swizzle {
                                        base: Box::new(v.clone()),
                                        src_lanes: 3,
                                        indices: vec![lane],
                                        ty: MirType::F32,
                                    });
                                }
                            }
                            _ => elems.push(a),
                        }
                    }
                }
                MirExpr::ConstructVec {
                    ty: target_ty,
                    elems,
                }
            }
            Some(CallTarget::MathIntrinsic(kind)) => {
                let ty = self
                    .ctx
                    .expr_types
                    .get(&key_of(node))
                    .cloned()
                    .unwrap_or(MirType::F32);
                MirExpr::MathIntrinsic { kind, args, ty }
            }
            Some(CallTarget::ExternFn(sig)) => MirExpr::ExternFnCall {
                path: sig.path,
                symbol: sig.symbol,
                params: sig.params,
                ret: sig.ret,
                args,
            },
            Some(CallTarget::HelperFn { name, ret }) => MirExpr::HelperFnCall { name, args, ret },
            None => MirExpr::Literal(MirConst::Unit),
        }
    }

    fn ensure_reusable_scalar(&mut self, e: &MirExpr, out: &mut Vec<MirStmt>) -> MirExpr {
        if matches!(e, MirExpr::Literal(_) | MirExpr::Local { .. }) {
            return e.clone();
        }
        let name = self.fresh_temp();
        let ty = e.ty();
        out.push(MirStmt::Let {
            name: name.clone(),
            ty: ty.clone(),
            mutable: false,
            expr: e.clone(),
        });
        MirExpr::Local { name, ty }
    }

    fn ensure_reusable_vec(&mut self, e: &MirExpr, out: &mut Vec<MirStmt>) -> MirExpr {
        if matches!(
            e,
            MirExpr::Literal(_) | MirExpr::Local { .. } | MirExpr::Field { .. }
        ) {
            return e.clone();
        }
        let name = self.fresh_temp();
        let ty = e.ty();
        out.push(MirStmt::Let {
            name: name.clone(),
            ty: ty.clone(),
            mutable: false,
            expr: e.clone(),
        });
        MirExpr::Local { name, ty }
    }

    fn lower_field_expr(
        &mut self,
        node: &SyntaxNode,
        out: &mut Vec<MirStmt>,
        ty: &MirType,
    ) -> MirExpr {
        if let Some(mt) = self.ctx.method_targets.get(&key_of(node)).cloned() {
            let base = expr_children(node)
                .first()
                .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
            let args: Vec<MirExpr> = first_child(node, SyntaxKind::ArgList)
                .map(|al| {
                    expr_children(&al)
                        .iter()
                        .map(|a| self.lower_expr_ref(a, out))
                        .collect()
                })
                .unwrap_or_default();
            return match mt {
                MethodTarget::Option(kind, inner_ty) => MirExpr::OptionMethod {
                    kind,
                    expr: Box::new(base),
                    default: args.into_iter().next().map(Box::new),
                    inner_ty,
                },
                MethodTarget::InlineStr(kind, cap) => MirExpr::InlineStrMethod {
                    kind,
                    expr: Box::new(base),
                    cap,
                },
                MethodTarget::Input(res_idx, kind, code) => MirExpr::InputMethod {
                    res_idx,
                    kind,
                    code,
                },
                MethodTarget::GlobalTransform(kind) => MirExpr::GlobalTransformMethod {
                    expr: Box::new(base),
                    kind,
                },
            };
        }

        let Some(base) = expr_children(node).into_iter().next() else {
            return MirExpr::Literal(MirConst::Unit);
        };
        let fname = tokens_non_trivia(node)
            .into_iter()
            .rfind(|t| t.kind() == SyntaxKind::Ident)
            .map_or_else(String::new, |t| t.text().to_owned());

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
                    let msg_term = qs.terms.first();
                    let msg_ty = msg_term.map_or_else(|| MirType::Unit, |t| t.ty.clone());
                    let msg_read = MirExpr::QueryColRead {
                        query_idx: qs.query_idx,
                        term_idx: 0,
                        col_idx: 0,
                        is_opt: false,
                        sparse: false,
                        ty: msg_ty.clone(),
                    };
                    let offset = match &msg_ty {
                        MirType::Struct { fields, .. } => fields
                            .iter()
                            .find(|f| !f.is_padding && f.name == fname)
                            .map_or(0, |f| f.offset),
                        _ => 0,
                    };
                    return MirExpr::Field {
                        base: Box::new(msg_read),
                        offset,
                        ty: ty.clone(),
                    };
                }
                if fname == "entity" && qs.allow_implicit_entity {
                    return MirExpr::QueryEntity(qs.query_idx);
                }
                if let Some(term) = qs
                    .terms
                    .iter()
                    .find(|t| t.binding.as_deref() == Some(fname.as_str()))
                {
                    if term.access == MirQueryAccess::Entity {
                        return MirExpr::QueryEntity(qs.query_idx);
                    }
                    return MirExpr::QueryColRead {
                        query_idx: qs.query_idx,
                        term_idx: term.term_idx.unwrap_or(0),
                        col_idx: term.col_idx.unwrap_or(0),
                        is_opt: matches!(
                            term.access,
                            MirQueryAccess::OptRead | MirQueryAccess::OptWrite
                        ),
                        sparse: term.sparse,
                        ty: term.ty.clone(),
                    };
                }
            }
        }

        let base_expr = self.lower_expr_ref(&base, out);
        let base_ty = base_expr.ty();
        match &base_ty {
            MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
                let src_lanes = match base_ty {
                    MirType::Vec2 => 2,
                    MirType::Vec3 => 3,
                    _ => 4,
                };
                let indices: Vec<u8> = fname.bytes().filter_map(swizzle_lane).collect();
                MirExpr::Swizzle {
                    base: Box::new(base_expr),
                    src_lanes,
                    indices,
                    ty: ty.clone(),
                }
            }
            MirType::Struct { fields, .. } => {
                let offset = fields
                    .iter()
                    .find(|f| !f.is_padding && f.name == fname)
                    .map_or(0, |f| f.offset);
                MirExpr::Field {
                    base: Box::new(base_expr),
                    offset,
                    ty: ty.clone(),
                }
            }
            _ => MirExpr::Literal(MirConst::Unit),
        }
    }

    fn lower_path_expr(&self, node: &SyntaxNode, ty: &MirType) -> MirExpr {
        let txt = path_text(node);
        if txt == "None" {
            let inner = match ty {
                MirType::Option(i) => i.as_ref().clone(),
                _ => MirType::Unit,
            };
            return MirExpr::OptionNone { inner_ty: inner };
        }
        if let Some(b) = self.lookup_local(&txt) {
            return match b {
                LocalBinding::Local(t) => MirExpr::Local {
                    name: txt,
                    ty: t.clone(),
                },
                LocalBinding::OptCol {
                    query_idx,
                    term_idx,
                    col_idx,
                    sparse,
                    ty,
                } => MirExpr::QueryColRead {
                    query_idx: *query_idx,
                    term_idx: *term_idx,
                    col_idx: *col_idx,
                    is_opt: true,
                    sparse: *sparse,
                    ty: ty.clone(),
                },
            };
        }
        if let Some((_, cval, _)) = self.ctx.const_vals.get(&txt) {
            return const_val_to_mir_expr(cval);
        }
        if let Some((ev_name, ev_ty)) = &self.event_payload
            && ev_name == &txt
        {
            return MirExpr::EventPayload(ev_ty.clone());
        }
        if let Some(tname) = &self.event_target
            && tname == &txt
        {
            return MirExpr::EventTarget;
        }
        if let Some((idx, (_, rp))) = self
            .res_params
            .iter()
            .enumerate()
            .find(|(_, (b, _))| b == &txt)
        {
            return MirExpr::ResRead {
                res_idx: idx as u32,
                ty: MirType::Struct {
                    name: rp.res_name.clone(),
                    size: rp.size,
                    align: rp.align,
                    fields: rp.fields.clone(),
                },
            };
        }
        if let Some(c) = self.ctx.eval_builtin_vec_const(&txt, ty) {
            return match c {
                MirConst::Vec2(v) => MirExpr::ConstructVec {
                    ty: MirType::Vec2,
                    elems: v
                        .into_iter()
                        .map(|f| MirExpr::Literal(MirConst::F32(f)))
                        .collect(),
                },
                MirConst::Vec3(v) => MirExpr::ConstructVec {
                    ty: MirType::Vec3,
                    elems: v
                        .into_iter()
                        .map(|f| MirExpr::Literal(MirConst::F32(f)))
                        .collect(),
                },
                MirConst::Vec4(v) => MirExpr::ConstructVec {
                    ty: MirType::Vec4,
                    elems: v
                        .into_iter()
                        .map(|f| MirExpr::Literal(MirConst::F32(f)))
                        .collect(),
                },
                MirConst::Quat(v) => MirExpr::ConstructVec {
                    ty: MirType::Quat,
                    elems: v
                        .into_iter()
                        .map(|f| MirExpr::Literal(MirConst::F32(f)))
                        .collect(),
                },
                MirConst::Mat4(v) => MirExpr::ConstructMat {
                    elems: v
                        .into_iter()
                        .map(|f| MirExpr::Literal(MirConst::F32(f)))
                        .collect(),
                },
                other => MirExpr::Literal(other),
            };
        }
        if let Some((ename, vname)) = txt.split_once("::")
            && let Some(en @ MirType::Enum { variants, .. }) = self.ctx.enums.get(ename)
            && let Some((_, d)) = variants.iter().find(|(vn, _)| vn == vname)
        {
            return MirExpr::Literal(MirConst::EnumVariant {
                enum_name: ename.to_owned(),
                discriminant: *d,
                ty: en.clone(),
            });
        }
        MirExpr::Literal(MirConst::Unit)
    }

    fn resolve_opt_col_meta(
        &self,
        field_node: &SyntaxNode,
    ) -> Option<(u32, u32, u32, bool, MirType)> {
        let base = expr_children(field_node).into_iter().next()?;
        let ExprRef::Node(bn) = base else { return None };
        let cursor = path_text(&bn);
        let col_name = tokens_non_trivia(field_node)
            .into_iter()
            .rfind(|t| t.kind() == SyntaxKind::Ident)?
            .text()
            .to_owned();
        let qs = self
            .query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == cursor)?;
        let term = qs
            .terms
            .iter()
            .find(|t| t.binding.as_deref() == Some(col_name.as_str()))?;
        Some((
            qs.query_idx,
            term.term_idx?,
            term.col_idx?,
            term.sparse,
            term.ty.clone(),
        ))
    }

    fn lower_chain(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirQueryChain {
        let query_idx = self.queries.len() as u32;
        // Reserve slot in `self.queries` so nested queries inside closures get higher indices
        self.queries.push(MirQueryChain {
            query_idx,
            is_message: false,
            terms: Vec::new(),
            named_target: None,
            entity_target: None,
            filter: None,
            probe_label: None,
            parallel: false,
            needs_param_set: false,
            sink: MirSink::Count,
            bind_result: None,
        });

        let mut is_message = false;
        let mut terms = Vec::new();
        let mut t_idx = 0u32;
        let mut c_idx = 0u32;

        if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
            terms = lower_query_src_terms(&qs, self.ctx, &mut t_idx, &mut c_idx);
        } else if let Some(ms) = first_child(node, SyntaxKind::MsgSrc) {
            is_message = true;
            if let Some(p) = first_child(&ms, SyntaxKind::Path) {
                let mname = path_text(&p);
                if let Some(minfo) = self.ctx.messages.get(&mname) {
                    terms.push(MirQueryTerm {
                        binding: None,
                        comp_name: minfo.name.clone(),
                        is_extern: minfo.is_extern,
                        is_relation: false,
                        access: MirQueryAccess::Read,
                        ty: MirType::Struct {
                            name: minfo.name.clone(),
                            size: minfo.size,
                            align: minfo.align,
                            fields: minfo.fields.clone(),
                        },
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: false,
                    });
                }
            }
        }

        let ops = children_of(node, SyntaxKind::ChainOp);
        let mut named_target = None;
        let mut entity_target = None;
        let mut filter = None;
        let mut probe_label = None;
        let mut sink = MirSink::Count;

        // First collect filter terms (`with`/`without`/`changed`/`added`) and `.named(...)` EntityName term
        for op in &ops {
            let op_name = tokens_non_trivia(op)
                .first()
                .map_or("", |t| t.text())
                .to_owned();
            if matches!(op_name.as_str(), "with" | "without" | "changed" | "added")
                && let Some(p) = first_child(op, SyntaxKind::Path)
            {
                let cname = path_text(&p);
                if let Some(cinfo) = self.ctx.components.get(&cname) {
                    let access = match op_name.as_str() {
                        "with" => MirQueryAccess::With,
                        "without" => MirQueryAccess::Without,
                        "changed" => MirQueryAccess::Changed,
                        _ => MirQueryAccess::Added,
                    };
                    let col_idx =
                        if matches!(access, MirQueryAccess::Changed | MirQueryAccess::Added) {
                            let ci = c_idx;
                            c_idx += 1;
                            Some(ci)
                        } else {
                            None
                        };
                    let ti = t_idx;
                    t_idx += 1;
                    terms.push(MirQueryTerm {
                        binding: None,
                        comp_name: cinfo.name.clone(),
                        is_extern: cinfo.is_extern,
                        is_relation: cinfo.is_relation,
                        access,
                        ty: MirType::Struct {
                            name: cinfo.name.clone(),
                            size: cinfo.size,
                            align: cinfo.align,
                            fields: cinfo.fields.clone(),
                        },
                        sparse: cinfo.sparse,
                        term_idx: Some(ti),
                        col_idx,
                        lazy_mut: false,
                    });
                }
            } else if op_name == "named" {
                if let Some(ex) = expr_children(op).first() {
                    named_target = Some(self.lower_expr_ref(ex, out));
                }
                let has_en = terms.iter().any(|t| {
                    t.comp_name == "EntityName"
                        && matches!(
                            t.access,
                            MirQueryAccess::Read
                                | MirQueryAccess::Write
                                | MirQueryAccess::OptRead
                                | MirQueryAccess::OptWrite
                        )
                });
                if !has_en && let Some(cinfo) = self.ctx.components.get("EntityName") {
                    terms.push(MirQueryTerm {
                        binding: None,
                        comp_name: "EntityName".into(),
                        is_extern: true,
                        is_relation: false,
                        access: MirQueryAccess::Read,
                        ty: MirType::Struct {
                            name: cinfo.name.clone(),
                            size: cinfo.size,
                            align: cinfo.align,
                            fields: cinfo.fields.clone(),
                        },
                        sparse: false,
                        term_idx: Some(t_idx),
                        col_idx: Some(c_idx),
                        lazy_mut: false,
                    });
                    t_idx += 1;
                    c_idx += 1;
                }
            } else if op_name == "entity" {
                if let Some(ex) = expr_children(op).first() {
                    entity_target = Some(self.lower_expr_ref(ex, out));
                }
            } else if op_name == "probe" {
                probe_label = tokens_non_trivia(op)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::StringLit)
                    .map(|t| unescape_str(t.text()));
            }
        }
        let _ = (t_idx, c_idx);

        // Now lower closures (`filter` and terminal sink)
        for op in &ops {
            let op_name = tokens_non_trivia(op)
                .first()
                .map_or("", |t| t.text())
                .to_owned();
            match op_name.as_str() {
                "filter" => {
                    if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                        filter = Some(self.lower_closure_expr(&cl, query_idx, is_message, &terms));
                    }
                }
                "update" => {
                    let body = first_child(op, SyntaxKind::Closure)
                        .map(|cl| self.lower_closure_body(&cl, query_idx, is_message, &terms))
                        .unwrap_or_default();
                    sink = MirSink::Update {
                        body,
                        selective_dirty_cols: Vec::new(),
                    };
                }
                "for_each" => {
                    let body = first_child(op, SyntaxKind::Closure)
                        .map(|cl| self.lower_closure_body(&cl, query_idx, is_message, &terms))
                        .unwrap_or_default();
                    sink = MirSink::ForEach { body };
                }
                "spawn" => {
                    let var = tokens_non_trivia(op)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident && t.text() != "spawn")
                        .map_or_else(|| "c".into(), |t| t.text().to_owned());
                    self.query_scopes.push(LowerQueryScope {
                        query_idx,
                        is_message,
                        cursor_name: var.clone(),
                        allow_implicit_entity: false,
                        terms: terms.clone(),
                    });
                    self.push_scope();
                    let prev_loop = self.in_spawn_loop;
                    self.in_spawn_loop = true;
                    let item = first_child(op, SyntaxKind::SpawnBody)
                        .map_or_else(empty_spawn, |sb| self.lower_spawn_body(&sb, out));
                    self.in_spawn_loop = prev_loop;
                    self.pop_scope();
                    self.query_scopes.pop();
                    sink = MirSink::SpawnBatch { var, item };
                }
                "despawn" => sink = MirSink::Despawn,
                "trigger" => {
                    let payload = first_child(op, SyntaxKind::Closure)
                        .map(|cl| self.lower_closure_expr(&cl, query_idx, is_message, &terms))
                        .unwrap_or(MirExpr::Literal(MirConst::Unit));
                    let event = match payload.ty() {
                        MirType::Struct { name, .. } => name,
                        _ => String::new(),
                    };
                    sink = MirSink::Trigger {
                        event,
                        payload,
                        target: None,
                    };
                }
                "send" => {
                    let payload = first_child(op, SyntaxKind::Closure)
                        .map(|cl| self.lower_closure_expr(&cl, query_idx, is_message, &terms))
                        .unwrap_or(MirExpr::Literal(MirConst::Unit));
                    let message = match payload.ty() {
                        MirType::Struct { name, .. } => name,
                        _ => String::new(),
                    };
                    sink = MirSink::SendMsg { message, payload };
                }
                "reduce" => {
                    let init = expr_children(op)
                        .first()
                        .map_or(MirExpr::Literal(MirConst::I32(0)), |e| {
                            self.lower_expr_ref(e, out)
                        });
                    let init_ty = init.ty();
                    let (acc_name, expr) = if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                        let params: Vec<String> = tokens_non_trivia(&cl)
                            .into_iter()
                            .skip(1)
                            .take_while(|t| t.kind() != SyntaxKind::Pipe)
                            .filter(|t| t.kind() == SyntaxKind::Ident)
                            .map(|t| t.text().to_owned())
                            .collect();
                        let acc = params.first().cloned().unwrap_or_else(|| "acc".into());
                        let cursor = params.get(1).cloned().unwrap_or_else(|| "c".into());
                        self.query_scopes.push(LowerQueryScope {
                            query_idx,
                            is_message,
                            cursor_name: cursor,
                            allow_implicit_entity: false,
                            terms: terms.clone(),
                        });
                        self.push_scope();
                        self.bind_local(acc.clone(), LocalBinding::Local(init_ty));
                        let step = if let Some(blk) = first_child(&cl, SyntaxKind::Block) {
                            let (stmts, tail) = self.lower_block(&blk);
                            let val = tail.unwrap_or(MirExpr::Literal(MirConst::Unit));
                            if stmts.is_empty() {
                                val
                            } else {
                                let ty = val.ty();
                                MirExpr::IfExpr {
                                    cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                                    then_body: stmts,
                                    then_val: Some(Box::new(val)),
                                    else_body: Vec::new(),
                                    else_val: None,
                                    ty,
                                }
                            }
                        } else if let Some(ex) = expr_children(&cl).first() {
                            let mut tmp = Vec::new();
                            let v = self.lower_expr_ref(ex, &mut tmp);
                            wrap_stmts_in_if_expr(tmp, v)
                        } else {
                            MirExpr::Literal(MirConst::Unit)
                        };
                        self.pop_scope();
                        self.query_scopes.pop();
                        (acc, step)
                    } else {
                        ("acc".into(), MirExpr::Literal(MirConst::Unit))
                    };
                    sink = MirSink::Reduce {
                        init,
                        acc_name,
                        expr,
                    };
                }
                "count" => sink = MirSink::Count,
                "any" => {
                    let expr = first_child(op, SyntaxKind::Closure)
                        .map(|cl| self.lower_closure_expr(&cl, query_idx, is_message, &terms))
                        .unwrap_or(MirExpr::Literal(MirConst::Bool(false)));
                    sink = MirSink::Any { expr };
                }
                _ => {}
            }
        }

        let chain = MirQueryChain {
            query_idx,
            is_message,
            terms,
            named_target,
            entity_target,
            filter,
            probe_label,
            parallel: false,
            needs_param_set: false,
            sink,
            bind_result: None,
        };
        if let Some(slot) = self.queries.get_mut(query_idx as usize) {
            *slot = chain.clone();
        }
        chain
    }

    fn lower_closure_body(
        &mut self,
        cl: &SyntaxNode,
        query_idx: u32,
        is_message: bool,
        terms: &[MirQueryTerm],
    ) -> Vec<MirStmt> {
        let cursor_name = tokens_non_trivia(cl)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map_or_else(|| "c".into(), |t| t.text().to_owned());
        self.query_scopes.push(LowerQueryScope {
            query_idx,
            is_message,
            cursor_name,
            allow_implicit_entity: false,
            terms: terms.to_vec(),
        });
        self.push_scope();
        let stmts = if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            self.lower_block_stmts(&blk)
        } else if let Some(ex) = expr_children(cl).first() {
            let mut b = Vec::new();
            let e = self.lower_expr_ref(ex, &mut b);
            push_tail_expr_as_stmt(e, &mut b);
            b
        } else {
            Vec::new()
        };
        self.pop_scope();
        self.query_scopes.pop();
        stmts
    }

    fn lower_closure_expr(
        &mut self,
        cl: &SyntaxNode,
        query_idx: u32,
        is_message: bool,
        terms: &[MirQueryTerm],
    ) -> MirExpr {
        let cursor_name = tokens_non_trivia(cl)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map_or_else(|| "c".into(), |t| t.text().to_owned());
        self.query_scopes.push(LowerQueryScope {
            query_idx,
            is_message,
            cursor_name,
            allow_implicit_entity: false,
            terms: terms.to_vec(),
        });
        self.push_scope();
        let expr = if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            let (stmts, tail) = self.lower_block(&blk);
            let val = tail.unwrap_or(MirExpr::Literal(MirConst::Bool(false)));
            if stmts.is_empty() {
                val
            } else {
                let ty = val.ty();
                MirExpr::IfExpr {
                    cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                    then_body: stmts,
                    then_val: Some(Box::new(val)),
                    else_body: Vec::new(),
                    else_val: None,
                    ty,
                }
            }
        } else if let Some(ex) = expr_children(cl).first() {
            let mut tmp = Vec::new();
            let v = self.lower_expr_ref(ex, &mut tmp);
            if tmp.is_empty() {
                v
            } else {
                let ty = v.ty();
                MirExpr::IfExpr {
                    cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                    then_body: tmp,
                    then_val: Some(Box::new(v)),
                    else_body: Vec::new(),
                    else_val: None,
                    ty,
                }
            }
        } else {
            MirExpr::Literal(MirConst::Unit)
        };
        self.pop_scope();
        self.query_scopes.pop();
        expr
    }
}

fn lower_query_src_terms(
    qs: &SyntaxNode,
    ctx: &SemaCtx<'_>,
    t_idx: &mut u32,
    c_idx: &mut u32,
) -> Vec<MirQueryTerm> {
    let mut terms = Vec::new();
    for qt in children_of(qs, SyntaxKind::QueryTerm) {
        let toks = tokens_non_trivia(&qt);
        let bname = toks.first().map(|t| t.text().to_owned());
        if first_child(&qt, SyntaxKind::Path).is_none() && toks.iter().any(|t| t.text() == "Entity")
        {
            terms.push(MirQueryTerm {
                binding: bname,
                comp_name: "Entity".into(),
                is_extern: false,
                is_relation: false,
                access: MirQueryAccess::Entity,
                ty: MirType::Entity,
                sparse: false,
                term_idx: None,
                col_idx: None,
                lazy_mut: false,
            });
            continue;
        }
        let Some(p) = first_child(&qt, SyntaxKind::Path) else {
            continue;
        };
        let cname = path_text(&p);
        let Some(cinfo) = ctx.components.get(&cname) else {
            continue;
        };
        let mutable = has_token(&qt, SyntaxKind::KwMut);
        let optional = has_token(&qt, SyntaxKind::Question);
        let access = match (optional, mutable) {
            (true, true) => MirQueryAccess::OptWrite,
            (true, false) => MirQueryAccess::OptRead,
            (false, true) => MirQueryAccess::Write,
            (false, false) => MirQueryAccess::Read,
        };
        let ti = *t_idx;
        let ci = *c_idx;
        *t_idx += 1;
        *c_idx += 1;
        terms.push(MirQueryTerm {
            binding: bname,
            comp_name: cinfo.name.clone(),
            is_extern: cinfo.is_extern,
            is_relation: cinfo.is_relation,
            access,
            ty: MirType::Struct {
                name: cinfo.name.clone(),
                size: cinfo.size,
                align: cinfo.align,
                fields: cinfo.fields.clone(),
            },
            sparse: cinfo.sparse,
            term_idx: Some(ti),
            col_idx: Some(ci),
            lazy_mut: false,
        });
    }
    terms
}

fn lower_res_params(list: Option<&SyntaxNode>, ctx: &SemaCtx<'_>) -> Vec<(String, MirResParam)> {
    let Some(list) = list else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for sp in children_of(list, SyntaxKind::SysParam) {
        let binding = tokens_non_trivia(&sp)
            .first()
            .map_or_else(String::new, |t| t.text().to_owned());
        let mutable = has_token(&sp, SyntaxKind::KwMut);
        let res_name =
            first_child(&sp, SyntaxKind::Path).map_or_else(String::new, |p| path_text(&p));
        if let Some(r) = ctx.resources.get(&res_name) {
            out.push((
                binding,
                MirResParam {
                    name: r.name.clone(),
                    res_name: r.name.clone(),
                    mutable,
                    is_extern: r.is_extern,
                    size: r.size,
                    align: r.align,
                    fields: r.fields.clone(),
                },
            ));
        }
    }
    out
}

fn lower_helper_fn(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirHelperFn {
    let name = tokens_non_trivia(node)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
        .map_or_else(String::new, |t| t.text().to_owned());
    let sig = ctx.helper_fns.get(&name);
    let params = sig.map_or_else(Vec::new, |s| s.params.clone());
    let ret = sig.map_or(MirType::Unit, |s| s.ret.clone());
    let mut l = Lowerer::new(ctx, Vec::new(), None, None);
    for (pname, pty) in &params {
        l.bind_local(pname.clone(), LocalBinding::Local(pty.clone()));
    }
    let body = if let Some(blk) = first_child(node, SyntaxKind::Block) {
        let (mut stmts, tail) = l.lower_block(&blk);
        if let Some(t) = tail {
            if ret != MirType::Unit {
                stmts.push(MirStmt::Return(Some(t)));
            } else {
                push_tail_expr_as_stmt(t, &mut stmts);
            }
        }
        stmts
    } else {
        Vec::new()
    };
    MirHelperFn {
        name,
        params,
        ret,
        body,
    }
}

fn lower_sys(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirSystem {
    let name = tokens_non_trivia(node)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
        .map_or_else(String::new, |t| t.text().to_owned());
    let res_params = lower_res_params(first_child(node, SyntaxKind::SysParamList).as_ref(), ctx);
    let params: Vec<MirResParam> = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut l = Lowerer::new(ctx, res_params, None, None);
    let body = first_child(node, SyntaxKind::Block)
        .map(|b| l.lower_block_stmts(&b))
        .unwrap_or_default();
    MirSystem {
        name,
        is_par: has_attr(node, "par"),
        params,
        queries: l.queries,
        body,
    }
}

fn lower_obs(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirObserver {
    let toks = tokens_non_trivia(node);
    let is_add = toks.get(1).is_some_and(|t| {
        t.text() == "add" && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
    });
    let is_remove = toks.get(1).is_some_and(|t| {
        t.text() == "remove" && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
    });
    let target_name =
        first_child(node, SyntaxKind::Path).map_or_else(String::new, |p| path_text(&p));

    let (kind, target_is_extern, event_binding, target_binding, event_ty) = if is_add || is_remove {
        let tgt = toks
            .iter()
            .skip_while(|t| t.kind() != SyntaxKind::Gt)
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map(|t| t.text().to_owned());
        let ext = ctx
            .components
            .get(&target_name)
            .is_some_and(|c| c.is_extern);
        (
            if is_add {
                MirObserverKind::OnAdd
            } else {
                MirObserverKind::OnRemove
            },
            ext,
            None,
            tgt,
            MirType::Unit,
        )
    } else {
        let ev_info = ctx.events.get(&target_name);
        let is_ent = ev_info.is_some_and(|e| e.def.is_entity_event);
        let ext = ev_info.is_some_and(|e| e.def.is_extern);
        let ev_ty = ev_info.map_or(MirType::Unit, |e| MirType::Struct {
            name: e.def.name.clone(),
            size: e.def.size,
            align: e.def.align,
            fields: e.def.fields.clone(),
        });
        let mut after_lp = toks
            .iter()
            .skip_while(|t| t.kind() != SyntaxKind::LParen)
            .skip(1);
        let ev_bind = after_lp
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map(|t| t.text().to_owned());
        let tgt_bind = if is_ent {
            after_lp
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned())
        } else {
            None
        };
        (
            if is_ent {
                MirObserverKind::Entity
            } else {
                MirObserverKind::Global
            },
            ext,
            ev_bind,
            tgt_bind,
            ev_ty,
        )
    };

    let obs_name = format!(
        "__obs_{}_{}",
        match kind {
            MirObserverKind::Global => "ev",
            MirObserverKind::Entity => "entity_ev",
            MirObserverKind::OnAdd => "add",
            MirObserverKind::OnRemove => "remove",
        },
        target_name
    );
    let res_params = lower_res_params(Some(node), ctx);
    let params: Vec<MirResParam> = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut l = Lowerer::new(
        ctx,
        res_params,
        event_binding.clone().map(|b| (b, event_ty.clone())),
        target_binding.clone(),
    );
    let body = first_child(node, SyntaxKind::Block)
        .map(|b| l.lower_block_stmts(&b))
        .unwrap_or_default();
    MirObserver {
        name: obs_name,
        kind,
        target_name,
        target_is_extern,
        event_binding,
        target_binding,
        event_ty,
        params,
        queries: l.queries,
        body,
    }
}

/// ~45-LOC single-header-query `fsm` desugaring into 1 fused `MirSystem`.
fn lower_fsm_sys(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirSystem {
    let fsm_name = tokens_non_trivia(node)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
        .map_or_else(String::new, |t| t.text().to_owned());
    let fsm = ctx.fsms.get(&fsm_name);
    let enum_ty = fsm.map_or(MirType::Unit, |f| f.enum_ty.clone());
    let res_params = lower_res_params(first_child(node, SyntaxKind::SysParamList).as_ref(), ctx);
    let params: Vec<MirResParam> = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut l = Lowerer::new(ctx, res_params, None, None);

    let mut t_idx = 1u32;
    let mut c_idx = 1u32;
    let mut terms = vec![MirQueryTerm {
        binding: Some("__fsm_state".into()),
        comp_name: fsm_name.clone(),
        is_extern: false,
        is_relation: false,
        access: MirQueryAccess::Write,
        ty: enum_ty.clone(),
        sparse: false,
        term_idx: Some(0),
        col_idx: Some(0),
        lazy_mut: false,
    }];
    if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
        terms.extend(lower_query_src_terms(&qs, ctx, &mut t_idx, &mut c_idx));
    }

    // Group transitions by source variant in deterministic discriminant order
    let mut arms: Vec<(MirPattern, Vec<MirStmt>)> = Vec::new();
    let mut by_from: BTreeMap<u8, Vec<SyntaxNode>> = BTreeMap::new();
    for tr in children_of(node, SyntaxKind::FsmTransition) {
        let toks = tokens_non_trivia(&tr);
        if let Some(from_t) = toks.get(1)
            && let Some(f) = fsm
            && let Some((_, d)) = f.variants.iter().find(|(v, _)| v == from_t.text())
        {
            by_from.entry(*d).or_default().push(tr);
        }
    }
    for (from_disc, trs) in by_from {
        let mut chain_else: Option<MirStmt> = None;
        for tr in trs.into_iter().rev() {
            let toks = tokens_non_trivia(&tr);
            let to_disc = toks
                .get(3)
                .and_then(|to_t| {
                    fsm.and_then(|f| f.variants.iter().find(|(v, _)| v == to_t.text()))
                })
                .map_or(0, |(_, d)| *d);
            let when_cursor = toks
                .iter()
                .position(|t| t.kind() == SyntaxKind::Pipe)
                .and_then(|p| toks.get(p + 1))
                .map_or_else(|| "c".into(), |t| t.text().to_owned());
            l.query_scopes.push(LowerQueryScope {
                query_idx: 0,
                is_message: false,
                cursor_name: when_cursor,
                allow_implicit_entity: true,
                terms: terms.clone(),
            });
            let mut tmp = Vec::new();
            let raw_cond = expr_children(&tr)
                .first()
                .map_or(MirExpr::Literal(MirConst::Bool(true)), |e| {
                    l.lower_expr_ref(e, &mut tmp)
                });
            let cond = wrap_stmts_in_if_expr(tmp, raw_cond);
            l.query_scopes.pop();

            let mut then_body = vec![MirStmt::Assign {
                target: MirLValue::QueryCol {
                    query_idx: 0,
                    term_idx: 0,
                    col_idx: 0,
                    is_opt: false,
                    sparse: false,
                    ty: enum_ty.clone(),
                },
                op: AssignOp::Assign,
                expr: MirExpr::Literal(MirConst::EnumVariant {
                    enum_name: fsm_name.clone(),
                    discriminant: to_disc,
                    ty: enum_ty.clone(),
                }),
            }];
            if let Some(cl) = first_child(&tr, SyntaxKind::Closure) {
                let do_cursor = tokens_non_trivia(&cl)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map_or_else(|| "c".into(), |t| t.text().to_owned());
                l.query_scopes.push(LowerQueryScope {
                    query_idx: 0,
                    is_message: false,
                    cursor_name: do_cursor,
                    allow_implicit_entity: true,
                    terms: terms.clone(),
                });
                if let Some(blk) = first_child(&cl, SyntaxKind::Block) {
                    then_body.extend(l.lower_block_stmts(&blk));
                } else if let Some(ex) = expr_children(&cl).first() {
                    let e = l.lower_expr_ref(ex, &mut then_body);
                    push_tail_expr_as_stmt(e, &mut then_body);
                }
                l.query_scopes.pop();
            }
            let else_body = chain_else.take().into_iter().collect();
            chain_else = Some(MirStmt::If {
                cond,
                then_body,
                else_body,
            });
        }
        if let Some(stmt) = chain_else {
            arms.push((MirPattern::EnumVariant(from_disc), vec![stmt]));
        }
    }
    arms.push((MirPattern::Wildcard, Vec::new()));

    let match_stmt = MirStmt::Match {
        scrutinee: MirExpr::QueryColRead {
            query_idx: 0,
            term_idx: 0,
            col_idx: 0,
            is_opt: false,
            sparse: false,
            ty: enum_ty,
        },
        scrutinee_ty: fsm.map_or(MirType::Unit, |f| f.enum_ty.clone()),
        arms,
    };
    let q = MirQueryChain {
        query_idx: 0,
        is_message: false,
        terms,
        named_target: None,
        entity_target: None,
        filter: None,
        probe_label: None,
        parallel: false,
        needs_param_set: false,
        sink: MirSink::Update {
            body: vec![match_stmt],
            selective_dirty_cols: Vec::new(),
        },
        bind_result: None,
    };
    MirSystem {
        name: fsm_name,
        is_par: false,
        params,
        queries: vec![q.clone()],
        body: vec![MirStmt::QueryChain(Box::new(q))],
    }
}

fn lower_schedule(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
    out: &mut Vec<MirScheduleEntry>,
    scheduled_fsms: &mut HashSet<String>,
) {
    let Some(sref) = first_child(node, SyntaxKind::SchedRef) else {
        return;
    };
    let schedule = tokens_non_trivia(&sref)
        .first()
        .map_or_else(String::new, |t| t.text().to_owned());
    let schedule_state =
        first_child(&sref, SyntaxKind::Path).and_then(|p| resolve_state_var(ctx, &path_text(&p)));
    let (before_set, after_set, when_state) = read_sched_mods(node, ctx);

    for ch in children_of(node, SyntaxKind::SchedNode) {
        lower_sched_node(
            &ch,
            ctx,
            &schedule,
            schedule_state.clone(),
            None,
            before_set.clone(),
            after_set.clone(),
            when_state.clone(),
            false,
            out,
            scheduled_fsms,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_sched_node(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
    schedule: &str,
    schedule_state: Option<(String, u32)>,
    parent_set: Option<String>,
    parent_before: Option<String>,
    parent_after: Option<String>,
    parent_when: Option<(String, u32)>,
    _in_chain: bool,
    out: &mut Vec<MirScheduleEntry>,
    scheduled_fsms: &mut HashSet<String>,
) {
    let toks = tokens_non_trivia(node);
    let first = toks.first().map_or("", |t| t.text());
    let (mod_before, mod_after, mod_when) = read_sched_mods(node, ctx);
    let eff_before = mod_before.or(parent_before);
    let eff_after = mod_after.or(parent_after);
    let eff_when = mod_when.or(parent_when);

    if first == "set" || first == "chain" {
        let is_chain = first == "chain";
        let gname = toks.get(1).map(|t| t.text().to_owned());
        let children = children_of(node, SyntaxKind::SchedNode);
        if is_chain {
            let cname = gname.unwrap_or_else(|| "chain".into());
            let mut entries = Vec::new();
            for ch in &children {
                lower_sched_node(
                    ch,
                    ctx,
                    schedule,
                    schedule_state.clone(),
                    None,
                    None,
                    None,
                    eff_when.clone(),
                    true,
                    &mut entries,
                    scheduled_fsms,
                );
            }
            for i in 0..entries.len() {
                let link_name = format!("{cname}#{i}");
                entries[i].set_name = Some(link_name);
                if i > 0 && entries[i].after_set.is_none() {
                    entries[i].after_set = Some(if entries[i - 1].is_extern_sys {
                        entries[i - 1].system.clone()
                    } else {
                        format!("{cname}#{}", i - 1)
                    });
                }
                if i + 1 < entries.len()
                    && entries[i + 1].is_extern_sys
                    && entries[i].before_set.is_none()
                {
                    entries[i].before_set = Some(entries[i + 1].system.clone());
                }
            }
            if let Some(first_local) = entries.iter_mut().find(|e| !e.is_extern_sys)
                && first_local.after_set.is_none()
            {
                first_local.after_set = eff_after;
            }
            if let Some(last_local) = entries.iter_mut().rev().find(|e| !e.is_extern_sys)
                && last_local.before_set.is_none()
            {
                last_local.before_set = eff_before;
            }
            out.extend(entries);
        } else {
            for ch in &children {
                lower_sched_node(
                    ch,
                    ctx,
                    schedule,
                    schedule_state.clone(),
                    gname.clone().or_else(|| parent_set.clone()),
                    eff_before.clone(),
                    eff_after.clone(),
                    eff_when.clone(),
                    _in_chain,
                    out,
                    scheduled_fsms,
                );
            }
        }
        return;
    }

    let once_phase = if has_token(node, SyntaxKind::KwOnce) {
        if toks.iter().any(|t| t.text() == "pre") {
            Some(MirOncePhase::Pre)
        } else {
            Some(MirOncePhase::Post)
        }
    } else {
        None
    };

    if let Some(p) = first_child(node, SyntaxKind::Path) {
        let sys_name = path_text(&p);
        if ctx.fsms.contains_key(&sys_name) {
            scheduled_fsms.insert(sys_name.clone());
        }
        let is_extern_sys = ctx.extern_systems.contains(&sys_name)
            || (!ctx.local_systems.contains_key(&sys_name) && !ctx.fsms.contains_key(&sys_name));
        out.push(MirScheduleEntry {
            system: sys_name,
            is_extern_sys,
            schedule: schedule.to_owned(),
            set_name: parent_set,
            before_set: eff_before,
            after_set: eff_after,
            schedule_state,
            when_state: eff_when,
            once_phase,
        });
    }
}

fn read_sched_mods(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
) -> (Option<String>, Option<String>, Option<(String, u32)>) {
    let mut before = None;
    let mut after = None;
    let mut when_st = None;
    for m in children_of(node, SyntaxKind::SchedMod) {
        let m_toks = tokens_non_trivia(&m);
        let kw = m_toks.first().map(|t| t.text()).unwrap_or("");
        if kw == "before" {
            before = first_child(&m, SyntaxKind::Path).map(|p| path_text(&p));
        } else if kw == "after" {
            after = first_child(&m, SyntaxKind::Path).map(|p| path_text(&p));
        } else if kw == "when"
            && let Some(in_st) = first_child(&m, SyntaxKind::InStateExpr)
            && let Some(p) = first_child(&in_st, SyntaxKind::Path)
        {
            when_st = resolve_state_var(ctx, &path_text(&p));
        }
    }
    (before, after, when_st)
}

fn resolve_state_var(ctx: &SemaCtx<'_>, path: &str) -> Option<(String, u32)> {
    let (s, v) = path.split_once("::")?;
    let st = ctx.states.get(s)?;
    let idx = st.variants.iter().position(|x| x == v)?;
    Some((s.to_owned(), idx as u32))
}

fn assign_op_of(stmt: &SyntaxNode) -> AssignOp {
    for t in tokens_non_trivia(stmt) {
        match t.kind() {
            SyntaxKind::Eq => return AssignOp::Assign,
            SyntaxKind::PlusEq => return AssignOp::AddAssign,
            SyntaxKind::MinusEq => return AssignOp::SubAssign,
            SyntaxKind::StarEq => return AssignOp::MulAssign,
            SyntaxKind::SlashEq => return AssignOp::DivAssign,
            SyntaxKind::PercentEq => return AssignOp::RemAssign,
            SyntaxKind::AmpEq => return AssignOp::BitAndAssign,
            SyntaxKind::PipeEq => return AssignOp::BitOrAssign,
            SyntaxKind::CaretEq => return AssignOp::BitXorAssign,
            SyntaxKind::ShlEq => return AssignOp::ShlAssign,
            SyntaxKind::ShrEq => return AssignOp::ShrAssign,
            _ => {}
        }
    }
    AssignOp::Assign
}

fn lvalue_ty(lv: &MirLValue) -> MirType {
    match lv {
        MirLValue::Local { ty, .. }
        | MirLValue::QueryCol { ty, .. }
        | MirLValue::Res { ty, .. }
        | MirLValue::Field { ty, .. }
        | MirLValue::Index { elem_ty: ty, .. } => ty.clone(),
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

fn empty_spawn() -> MirSpawn {
    MirSpawn {
        comps: Vec::new(),
        children: Vec::new(),
        temp_slot: None,
    }
}

fn wrap_stmts_in_if_expr(stmts: Vec<MirStmt>, val: MirExpr) -> MirExpr {
    if stmts.is_empty() {
        val
    } else {
        let ty = val.ty();
        MirExpr::IfExpr {
            cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
            then_body: stmts,
            then_val: Some(Box::new(val)),
            else_body: Vec::new(),
            else_val: None,
            ty,
        }
    }
}

fn const_val_to_mir_expr(cval: &ConstVal) -> MirExpr {
    match cval {
        ConstVal::Scalar(c) => MirExpr::Literal(c.clone()),
        ConstVal::OptionNone(inner) => MirExpr::OptionNone {
            inner_ty: inner.clone(),
        },
        ConstVal::OptionSome(inner, val) => MirExpr::OptionSome {
            expr: Box::new(const_val_to_mir_expr(val)),
            inner_ty: inner.clone(),
        },
        ConstVal::Array(elem_ty, elems) => MirExpr::ConstructArray {
            elem_ty: elem_ty.clone(),
            elems: elems.iter().map(const_val_to_mir_expr).collect(),
            repeat: None,
        },
        ConstVal::Repeat(elem_ty, val, len) => MirExpr::ConstructArray {
            elem_ty: elem_ty.clone(),
            elems: vec![const_val_to_mir_expr(val)],
            repeat: Some(*len),
        },
        ConstVal::Struct {
            ty,
            bytes,
            field_writes,
        } => MirExpr::ConstructStruct {
            ty: ty.clone(),
            default_bytes: bytes.clone(),
            field_writes: field_writes
                .iter()
                .map(|(o, v)| (*o, const_val_to_mir_expr(v)))
                .collect(),
        },
    }
}

fn push_tail_expr_as_stmt(expr: MirExpr, out: &mut Vec<MirStmt>) {
    match expr {
        MirExpr::QueryExpr(q) => out.push(MirStmt::QueryChain(q)),
        MirExpr::IfExpr {
            cond,
            mut then_body,
            then_val,
            mut else_body,
            else_val,
            ..
        } => {
            if let Some(v) = then_val {
                push_tail_expr_as_stmt(*v, &mut then_body);
            }
            if let Some(v) = else_val {
                push_tail_expr_as_stmt(*v, &mut else_body);
            }
            out.push(MirStmt::If {
                cond: *cond,
                then_body,
                else_body,
            });
        }
        MirExpr::MatchExpr {
            scrutinee,
            scrutinee_ty,
            arms,
            ..
        } => {
            let lowered_arms = arms
                .into_iter()
                .map(|(pat, mut b, val)| {
                    if let Some(v) = val {
                        push_tail_expr_as_stmt(*v, &mut b);
                    }
                    (pat, b)
                })
                .collect();
            out.push(MirStmt::Match {
                scrutinee: *scrutinee,
                scrutinee_ty,
                arms: lowered_arms,
            });
        }
        _ => {}
    }
}
