//! CST + semantic side-table lowering to frozen structured MIR.
//!
//! # Intent
//! Translate a validated `rowan` Concrete Syntax Tree (`SyntaxNode`) and `SemaCtx` side-tables
//! into an unoptimized [`MirModule`] in a **single deterministic linear pass**, with zero
//! re-type-inference and zero error production.
//!
//! # How It Delivers
//! Before `lower_module` runs, `crate::sema` validates every declaration, solves all
//! `#[repr(C)]` POD layouts (`default_bytes` + `_kalpa_pad_N`), and populates span-keyed
//! side-tables on `SemaCtx` (`expr_types`, `token_types`, `call_targets`, `method_targets`,
//! `query_opt_aliases`, `swizzle_lvalues`):
//!
//! ```text
//!   rowan CST (`SyntaxNode`) + SemaCtx side-tables
//!       ├── Schemas        ──► components, resources, states, relations, events, messages
//!       ├── `fn`           ──► MirHelperFn      (pure, non-recursive module helpers)
//!       ├── `sys` / `fsm`  ──► MirSystem        (body + flat `queries[query_idx]` table)
//!       ├── `on ...`       ──► MirObserver      (Global / Entity / OnAdd / OnRemove)
//!       └── `schedule ...` ──► MirScheduleEntry (set / chain / once / when in_state)
//! ```
//!
//! # Constraints & Order of Operations
//! - **Slot reservation before nested closures:** `Lowerer::lower_chain` reserves
//!   `self.queries[query_idx]` up front before lowering `.filter(...)` or sink closures so
//!   nested `.entity(id)` queries always receive strictly higher indices and never collide on
//!   `QueryColRead` / `QueryCol` / `QueryEntity`.
//! - **Spawn-loop temp scoping (`in_spawn_loop`):** Inside `spawn_batch` and `query(...).spawn`,
//!   expression temporaries (e.g. splatted `vec3(i as f32)`) wrap inside [`MirExpr::IfExpr`]
//!   so they never hoist ahead of the loop where `i`/`c` is unbound.
//! - **Deferred `else if` condition evaluation:** Statement-position `if` / `match` chains lower
//!   via `lower_if_expr` + `push_tail_expr_as_stmt` so `else if` condition temporaries stay
//!   inside `else_body` instead of executing eagerly before the outer condition.
//! - **Deterministic FSM arms:** `lower_fsm_sys` groups transitions in a [`BTreeMap`] keyed by
//!   source `u8` discriminant so `match` arms emit in ascending discriminant order.
//!
//! # Outcomes
//! Produces a complete [`MirModule`] ready for `crate::mir::passes::run_passes`.
//!
//! # Example
//! ```text
//! spawn {
//!     EntityName("hero_cube"),
//!     Transform { translation: vec3(0.0, 1.35, 0.0) },
//!     children [ spawn { Transform { translation: vec3(1.8, 1.5, 1.8) } } ],
//! };
//! // -> MirStmt::Spawn(MirSpawn { comps: [EntityName, Transform], children: [..], temp_slot: None })
//! //    Pass 4 then assigns `temp_slot = Some(1)` so CmdBuf attaches ChildOf(slot 1).
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};

use super::types::{
    AssignOp, BinOp, MirConst, MirExpr, MirField, MirHelperFn, MirLValue, MirModule, MirObserver,
    MirObserverKind, MirOncePhase, MirPattern, MirQueryAccess, MirQueryChain, MirQueryTerm,
    MirResParam, MirScheduleEntry, MirSink, MirSpawn, MirSpawnComp, MirStmt, MirSystem, MirType,
    UnaryOp,
};
use crate::sema::{
    CallTarget, ConstVal, ExprRef, MethodTarget, SemaCtx, TypeDefInfo, binary_op_kind,
    expr_children, expr_children_after_lparen, expr_children_iter, has_attr, is_expr_kind, key_of,
    non_trivia_tokens, nth_expr_child, parse_float_f64, parse_int_u64, paths_before_lparen,
    token_key, two_expr_children, unescape_str,
};
use crate::syntax::{
    SyntaxKind, SyntaxNode, SyntaxToken, children_of, first_child, has_token, path_text,
    tokens_non_trivia,
};

// ============================================================================
// Crate Entry Point
// ============================================================================

/// Lowers a validated CST root and `SemaCtx` side-tables into an unoptimized [`MirModule`].
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub(crate) fn lower_module(root: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirModule {
    let mut structs: Vec<_> = ctx.structs.iter().collect();
    structs.sort_by_key(|(k, _)| *k);
    let mut enums: Vec<_> = ctx.enums.iter().collect();
    enums.sort_by_key(|(k, _)| *k);
    enums.retain(|(k, _)| !ctx.fsms.contains_key(*k));
    let mut extern_fns: Vec<_> = ctx.extern_fns.values().cloned().collect();
    extern_fns.sort_by(|a, b| a.path.cmp(&b.path));
    let mut mir = MirModule {
        name: ctx.module_name.clone(),
        imports: ctx.imports.clone(),
        structs: structs.into_iter().map(|(_, v)| v.clone()).collect(),
        enums: enums.into_iter().map(|(_, v)| v.clone()).collect(),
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
        helper_fns: children_of(root, SyntaxKind::FnDecl)
            .iter()
            .map(|f| lower_helper_fn(f, ctx))
            .collect(),
        extern_fns,
        systems: children_of(root, SyntaxKind::SysDecl)
            .iter()
            .map(|s| lower_sys(s, ctx))
            .chain(
                children_of(root, SyntaxKind::FsmDecl)
                    .iter()
                    .map(|f| lower_fsm_sys(f, ctx)),
            )
            .collect(),
        schedules: Vec::new(),
        observers: children_of(root, SyntaxKind::ObsDecl)
            .iter()
            .map(|o| lower_obs(o, ctx))
            .collect(),
    };
    for c in &mut mir.components {
        c.enum_variants = ctx.fsms.get(&c.name).map(|f| f.variants.clone());
    }

    let mut scheduled_fsms = HashSet::new();
    for sc in children_of(root, SyntaxKind::SchedDecl) {
        lower_schedule(&sc, ctx, &mut mir.schedules, &mut scheduled_fsms);
    }
    // Unscheduled `fsm` declarations default to `FixedUpdate` in deterministic order.
    let mut fsm_names: Vec<_> = ctx.fsms.keys().collect();
    fsm_names.sort();
    for fsm_name in fsm_names {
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

// ============================================================================
// Scoped Lowering Types (`ColRef`, `LocalBinding`, `Lowerer`)
// ============================================================================

/// Coordinates for a concrete query column, shared across `QueryColRead`, `QueryCol`, and
/// `QueryOptIsSome` to eliminate repetitive 6-field struct construction.
#[derive(Clone, Debug)]
struct ColRef {
    query_idx: u32,
    term_idx: u32,
    col_idx: u32,
    is_opt: bool,
    sparse: bool,
    ty: MirType,
}

impl ColRef {
    /// Extracts column coordinates from a lowered [`MirQueryTerm`] belonging to `query_idx`.
    fn from_term(query_idx: u32, term: &MirQueryTerm) -> Self {
        Self {
            query_idx,
            term_idx: term.term_idx.unwrap_or(0),
            col_idx: term.col_idx.unwrap_or(0),
            is_opt: matches!(
                term.access,
                MirQueryAccess::OptRead | MirQueryAccess::OptWrite
            ),
            sparse: term.sparse,
            ty: term.ty.clone(),
        }
    }

    /// Converts this column reference into a [`MirExpr::QueryColRead`].
    fn into_read(self) -> MirExpr {
        MirExpr::QueryColRead {
            query_idx: self.query_idx,
            term_idx: self.term_idx,
            col_idx: self.col_idx,
            is_opt: self.is_opt,
            sparse: self.sparse,
            ty: self.ty,
        }
    }

    /// Converts this column reference into an assignable [`MirLValue::QueryCol`].
    fn into_lvalue(self) -> MirLValue {
        MirLValue::QueryCol {
            query_idx: self.query_idx,
            term_idx: self.term_idx,
            col_idx: self.col_idx,
            is_opt: self.is_opt,
            sparse: self.sparse,
            ty: self.ty,
        }
    }

    /// Builds a [`MirExpr::QueryOptIsSome`] presence guard for `if let Some(alias) = c.col`.
    fn is_some_expr(&self) -> MirExpr {
        MirExpr::QueryOptIsSome {
            query_idx: self.query_idx,
            term_idx: self.term_idx,
            col_idx: self.col_idx,
            sparse: self.sparse,
        }
    }
}

/// Lexical binding inside `Lowerer::locals` (stack local or aliased optional query column).
#[derive(Clone, Debug)]
enum LocalBinding {
    /// Standard stack variable or parameter with its resolved [`MirType`].
    Local(MirType),
    /// Unwrapped `?&T` / `?&mut T` alias from `if let Some(alias) = c.col`.
    OptCol(ColRef),
}

/// Active query/message/FSM cursor scope during body lowering.
#[derive(Clone, Debug)]
struct LowerQueryScope {
    /// Reserved index in `Lowerer::queries`.
    query_idx: u32,
    /// `true` for `messages<M>()`.
    is_message: bool,
    /// Closure cursor parameter name (`"c"`).
    cursor_name: String,
    /// `true` inside `fsm` transitions where `c.entity` is implicitly available.
    allow_implicit_entity: bool,
    /// Query terms exposed on `<cursor>.<binding>`.
    terms: Vec<MirQueryTerm>,
}

/// Stateful per-body lowerer shared by `fn`, `sys`, `fsm`, and `on`.
struct Lowerer<'a, 'b> {
    ctx: &'a SemaCtx<'b>,
    res_params: Vec<(String, MirResParam)>,
    queries: Vec<MirQueryChain>,
    query_scopes: Vec<LowerQueryScope>,
    locals: Vec<HashMap<String, LocalBinding>>,
    event_payload: Option<(String, MirType)>,
    event_target: Option<String>,
    temp_counter: u32,
    /// `true` inside `spawn_batch` / `.spawn(|c| ...)`, scoping temp bindings inside `IfExpr`.
    in_spawn_loop: bool,
}

impl<'a, 'b> Lowerer<'a, 'b> {
    /// Initializes a body lowerer with explicit resource parameters and optional observer bindings.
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

    /// Allocates a unique `__kratu_tmp_N` local name for vector splat/sub-vector reuse.
    fn fresh_temp(&mut self) -> String {
        self.temp_counter += 1;
        format!("__kratu_tmp_{}", self.temp_counter)
    }

    /// Inserts a local or optional-column alias into the innermost lexical scope.
    fn bind_local(&mut self, name: String, binding: LocalBinding) {
        if let Some(scope) = self.locals.last_mut() {
            scope.insert(name, binding);
        }
    }

    /// Resolves `name` from innermost to outermost lexical scope.
    fn lookup_local(&self, name: &str) -> Option<&LocalBinding> {
        self.locals.iter().rev().find_map(|s| s.get(name))
    }

    /// Runs `f` inside a fresh lexical scope frame.
    fn with_local_scope<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.locals.push(HashMap::new());
        let res = f(self);
        self.locals.pop();
        res
    }

    /// Pushes `scope` and a fresh lexical frame for `f`, popping both on return.
    fn with_query_scope<R>(&mut self, scope: LowerQueryScope, f: impl FnOnce(&mut Self) -> R) -> R {
        self.query_scopes.push(scope);
        let res = self.with_local_scope(f);
        self.query_scopes.pop();
        res
    }

    /// Reads the precomputed [`MirType`] for `node` from `SemaCtx::expr_types`.
    fn expr_type(&self, node: &SyntaxNode) -> MirType {
        self.ctx
            .expr_types
            .get(&key_of(node))
            .cloned()
            .unwrap_or(MirType::Unit)
    }

    fn lower_first_expr(
        &mut self,
        node: &SyntaxNode,
        default: MirConst,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        expr_children(node)
            .first()
            .map_or(MirExpr::Literal(default), |e| self.lower_expr_ref(e, out))
    }

    fn lower_arg_list(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> Vec<MirExpr> {
        first_child(node, SyntaxKind::ArgList)
            .map(|al| {
                expr_children(&al)
                    .iter()
                    .map(|a| self.lower_expr_ref(a, out))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Lowers a component initializer expression, keeping temporaries scoped inside `IfExpr`
    /// while inside `spawn_batch` / `.spawn(...)`.
    fn lower_spawn_expr(&mut self, ex: &ExprRef, out: &mut Vec<MirStmt>) -> MirExpr {
        if self.in_spawn_loop {
            let mut tmp = Vec::new();
            let e = self.lower_expr_ref(ex, &mut tmp);
            wrap_stmts_in_if_expr(tmp, e)
        } else {
            self.lower_expr_ref(ex, out)
        }
    }

    fn find_res_param(&self, name: &str) -> Option<(u32, MirType)> {
        self.res_params
            .iter()
            .enumerate()
            .find(|(_, (b, _))| b == name)
            .map(|(idx, (_, rp))| {
                (
                    idx as u32,
                    MirType::Struct {
                        name: rp.res_name.clone(),
                        size: rp.size,
                        align: rp.align,
                        fields: rp.fields.clone(),
                    },
                )
            })
    }

    fn find_cursor_scope(&self, base: &ExprRef) -> Option<&LowerQueryScope> {
        let ExprRef::Node(bn) = base else {
            return None;
        };
        if bn.kind() != SyntaxKind::Path {
            return None;
        }
        let cursor = path_text(bn);
        self.query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == cursor)
    }

    // ------------------------------------------------------------------------
    // Blocks & Statements
    // ------------------------------------------------------------------------

    /// Lowers a `Block` as pure statements (converting any trailing `QueryExpr`/`IfExpr`/`MatchExpr` to a statement).
    fn lower_block_stmts(&mut self, blk: &SyntaxNode) -> Vec<MirStmt> {
        let (mut stmts, tail) = self.lower_block(blk);
        if let Some(t) = tail {
            push_tail_expr_as_stmt(t, &mut stmts);
        }
        stmts
    }

    /// Lowers a `Block` into `(preceding_stmts, optional_tail_expr)`.
    fn lower_block(&mut self, blk: &SyntaxNode) -> (Vec<MirStmt>, Option<MirExpr>) {
        self.with_local_scope(|this| {
            let mut stmts = Vec::new();
            let mut tail = None;
            let children: Vec<SyntaxNode> = blk.children().collect();
            for (i, ch) in children.iter().enumerate() {
                if i + 1 == children.len() && is_expr_kind(ch.kind()) {
                    tail = Some(this.lower_expr_node(ch, &mut stmts));
                } else {
                    this.lower_stmt(ch, &mut stmts);
                }
            }
            if tail.is_none()
                && let Some(ExprRef::Tok(t)) = expr_children(blk).last()
            {
                tail = Some(this.lower_expr_ref(&ExprRef::Tok(t.clone()), &mut stmts));
            }
            (stmts, tail)
        })
    }

    /// Lowers a single CST statement node into `out`.
    fn lower_stmt(&mut self, stmt: &SyntaxNode, out: &mut Vec<MirStmt>) {
        match stmt.kind() {
            SyntaxKind::LetStmt => self.lower_let_stmt(stmt, out),
            SyntaxKind::AssignOrExprStmt => match two_expr_children(stmt) {
                (Some(lhs_ref), Some(rhs_ref)) => {
                    let target = self.lower_lvalue(&lhs_ref, out);
                    let expr = self.lower_expr_ref(&rhs_ref, out);
                    out.push(MirStmt::Assign {
                        target,
                        op: assign_op_of(stmt),
                        expr,
                    });
                }
                (Some(ex), None) => {
                    self.lower_expr_stmt(&ex, out);
                }
                _ => {}
            },
            SyntaxKind::SpawnStmt => {
                if let Some(sb) = first_child(stmt, SyntaxKind::SpawnBody) {
                    let sp = self.lower_spawn_body(&sb, out);
                    out.push(MirStmt::Spawn(sp));
                }
            }
            SyntaxKind::SpawnBatchStmt => {
                let (start, end, inclusive) = self.lower_range_bounds(stmt, MirConst::U32(0), out);
                let var = last_ident(stmt).unwrap_or_else(|| "i".into());
                let item = self.with_local_scope(|this| {
                    this.bind_local(var.clone(), LocalBinding::Local(MirType::U32));
                    let prev = this.in_spawn_loop;
                    this.in_spawn_loop = true;
                    let sp = first_child(stmt, SyntaxKind::SpawnBody)
                        .map_or_else(empty_spawn, |sb| this.lower_spawn_body(&sb, out));
                    this.in_spawn_loop = prev;
                    sp
                });
                out.push(MirStmt::SpawnBatch {
                    var,
                    start,
                    end,
                    inclusive,
                    item,
                });
            }
            SyntaxKind::InsertStmt => {
                let entity = self.lower_first_expr(stmt, MirConst::Unit, out);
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
                let entity = self.lower_first_expr(stmt, MirConst::Unit, out);
                out.push(MirStmt::Despawn { entity });
            }
            SyntaxKind::SetStateStmt => {
                if let Some(p) = first_child(stmt, SyntaxKind::Path)
                    && let Some((state, variant)) = resolve_state_var(self.ctx, &path_text(&p))
                {
                    out.push(MirStmt::SetState { state, variant });
                }
            }
            SyntaxKind::RelStmt => {
                let is_add = tokens_non_trivia(stmt)
                    .first()
                    .is_some_and(|t| t.text() == "add_relation");
                let rel = first_path_text(stmt);
                let exprs = expr_children_after_lparen(stmt);
                let src = exprs.first().map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
                let dst = exprs.get(1).map_or(MirExpr::Literal(MirConst::Unit), |e| {
                    self.lower_expr_ref(e, out)
                });
                out.push(if is_add {
                    MirStmt::AddRelation { rel, src, dst }
                } else {
                    MirStmt::RemoveRelation { rel, src, dst }
                });
            }
            SyntaxKind::TriggerStmt => {
                let exprs = expr_children(stmt);
                let (target, payload) = match exprs.as_slice() {
                    [t, p] => (
                        Some(self.lower_expr_ref(t, out)),
                        self.lower_expr_ref(p, out),
                    ),
                    [p, ..] => (None, self.lower_expr_ref(p, out)),
                    [] => (None, MirExpr::Literal(MirConst::Unit)),
                };
                out.push(MirStmt::Trigger {
                    target,
                    event: struct_name_of(&payload.ty()),
                    payload,
                });
            }
            SyntaxKind::SendStmt => {
                let payload = self.lower_first_expr(stmt, MirConst::Unit, out);
                out.push(MirStmt::SendMsg {
                    message: struct_name_of(&payload.ty()),
                    payload,
                });
            }
            SyntaxKind::IfStmt => {
                if let Some(ife) = first_child(stmt, SyntaxKind::IfExpr) {
                    let e = self.lower_if_expr(&ife, out, &MirType::Unit);
                    push_tail_expr_as_stmt(e, out);
                }
            }
            SyntaxKind::MatchStmt => {
                if let Some(me) = first_child(stmt, SyntaxKind::MatchExpr) {
                    let e = self.lower_match_expr(&me, out, &MirType::Unit);
                    push_tail_expr_as_stmt(e, out);
                }
            }
            SyntaxKind::ForStmt => {
                let var = tokens_non_trivia(stmt)
                    .into_iter()
                    .nth(1)
                    .map_or_else(|| "i".into(), |t| t.text().to_owned());
                let (start, end, inclusive) = self.lower_range_bounds(stmt, MirConst::I32(0), out);
                let body = self.with_local_scope(|this| {
                    this.bind_local(var.clone(), LocalBinding::Local(MirType::I32));
                    first_child(stmt, SyntaxKind::Block)
                        .map_or_else(Vec::new, |b| this.lower_block_stmts(&b))
                });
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
                let fmt = first_string_lit(&toks).unwrap_or_default();
                let args = expr_children(stmt)
                    .into_iter()
                    .skip(1)
                    .map(|e| self.lower_expr_ref(&e, out))
                    .collect();
                out.push(MirStmt::Log { level, fmt, args });
            }
            SyntaxKind::AssertStmt => {
                let cond = self.lower_first_expr(stmt, MirConst::Bool(true), out);
                let msg = first_string_lit(&tokens_non_trivia(stmt)).unwrap_or_default();
                out.push(MirStmt::Assert { cond, msg });
            }
            SyntaxKind::IfExpr => {
                let e = self.lower_if_expr(stmt, out, &MirType::Unit);
                push_tail_expr_as_stmt(e, out);
            }
            SyntaxKind::MatchExpr => {
                let e = self.lower_match_expr(stmt, out, &MirType::Unit);
                push_tail_expr_as_stmt(e, out);
            }
            kind if is_expr_kind(kind) => {
                let _ = self.lower_expr_node(stmt, out);
            }
            _ => {}
        }
    }

    /// Lowers `let [mut] name = expr;`, synchronizing `QueryChain::bind_result` when present.
    fn lower_let_stmt(&mut self, stmt: &SyntaxNode, out: &mut Vec<MirStmt>) {
        let mutable = has_token(stmt, SyntaxKind::KwMut);
        let name = non_trivia_tokens(stmt)
            .skip(1)
            .find(|t| t.kind() == SyntaxKind::Ident)
            .map_or_else(String::new, |t| t.text().to_owned());
        let Some(ex) = nth_expr_child(stmt, 0) else {
            return;
        };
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

    /// Lowers a statement-position expression (`QueryChain`, `debug::gizmo_*`, or control flow).
    fn lower_expr_stmt(&mut self, ex: &ExprRef, out: &mut Vec<MirStmt>) {
        if let ExprRef::Node(n) = ex {
            if n.kind() == SyntaxKind::ChainExpr {
                let q = self.lower_chain(n, out);
                out.push(MirStmt::QueryChain(Box::new(q)));
                return;
            }
            if n.kind() == SyntaxKind::CallExpr
                && let Some(p) = first_child(n, SyntaxKind::Path)
                && let Some(gk) = path_text(&p).strip_prefix("debug::")
            {
                let kind = match gk {
                    "gizmo_line" => 0,
                    "gizmo_sphere" => 1,
                    _ => 2,
                };
                let args = self.lower_arg_list(n, out);
                out.push(MirStmt::DebugGizmo { kind, args });
                return;
            }
        }
        let e = self.lower_expr_ref(ex, out);
        push_tail_expr_as_stmt(e, out);
    }

    fn lower_range_bounds(
        &mut self,
        node: &SyntaxNode,
        default: MirConst,
        out: &mut Vec<MirStmt>,
    ) -> (MirExpr, MirExpr, bool) {
        let exprs = expr_children(node);
        let start = exprs.first().map_or_else(
            || MirExpr::Literal(default.clone()),
            |e| self.lower_expr_ref(e, out),
        );
        let end = exprs.get(1).map_or_else(
            || MirExpr::Literal(default),
            |e| self.lower_expr_ref(e, out),
        );
        (start, end, has_token(node, SyntaxKind::DotDotEq))
    }

    // ------------------------------------------------------------------------
    // Unified `if` / `if let` & `match` Lowering
    // ------------------------------------------------------------------------

    /// Lowers both expression-position and statement-position `if` / `if let` nodes.
    ///
    /// Statement callers pass `MirType::Unit` and convert the returned `IfExpr`/`MatchExpr`
    /// via `push_tail_expr_as_stmt`, ensuring `else if` condition temporaries stay inside
    /// `else_body` and never execute eagerly before the outer condition.
    fn lower_if_expr(&mut self, ife: &SyntaxNode, out: &mut Vec<MirStmt>, ty: &MirType) -> MirExpr {
        let blks = children_of(ife, SyntaxKind::Block);
        let cond_ref = expr_children(ife).into_iter().find(|e| match e {
            ExprRef::Node(n) => n.kind() != SyntaxKind::Block && n.kind() != SyntaxKind::IfExpr,
            ExprRef::Tok(_) => true,
        });
        let lower_then = |this: &mut Self, binding: Option<(String, LocalBinding)>| {
            this.with_local_scope(|this| {
                if let Some((name, b)) = binding {
                    this.bind_local(name, b);
                }
                blks.first()
                    .map_or_else(|| (Vec::new(), None), |b| this.lower_block(b))
            })
        };
        let lower_else = |this: &mut Self| -> (Vec<MirStmt>, Option<MirExpr>) {
            if let Some(eif) = first_child(ife, SyntaxKind::IfExpr) {
                let mut pre = Vec::new();
                let e = this.lower_if_expr(&eif, &mut pre, ty);
                (pre, Some(e))
            } else if let Some(eb) = blks.get(1) {
                this.lower_block(eb)
            } else {
                (Vec::new(), None)
            }
        };

        let (cond, binding) = if has_token(ife, SyntaxKind::KwLet) {
            if let Some(alias) = self.ctx.query_opt_aliases.get(&key_of(ife)).cloned()
                && let Some(ExprRef::Node(ref cn)) = cond_ref
                && let Some(col) = self.resolve_opt_col_meta(cn)
            {
                if alias == "__none__" {
                    (
                        MirExpr::Unary {
                            op: UnaryOp::Not,
                            expr: Box::new(col.is_some_expr()),
                            ty: MirType::Bool,
                        },
                        None,
                    )
                } else {
                    let binding =
                        (alias != "_").then_some((alias, LocalBinding::OptCol(col.clone())));
                    (col.is_some_expr(), binding)
                }
            } else {
                // POD `Option<T>` `if let` -> 2-arm `MatchExpr`.
                let scrutinee = cond_ref
                    .as_ref()
                    .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                        self.lower_expr_ref(e, out)
                    });
                let scrutinee_ty = scrutinee.ty();
                let (pat, then_body, then_val) = self.with_local_scope(|this| {
                    let pat = first_child(ife, SyntaxKind::Pattern)
                        .map_or(MirPattern::Wildcard, |p| {
                            this.lower_pattern(&p, &scrutinee_ty)
                        });
                    let (tb, tv) = blks
                        .first()
                        .map_or_else(|| (Vec::new(), None), |b| this.lower_block(b));
                    (pat, tb, tv)
                });
                let (else_body, else_val) = lower_else(self);
                return MirExpr::MatchExpr {
                    scrutinee: Box::new(scrutinee),
                    scrutinee_ty,
                    arms: vec![
                        (pat, then_body, then_val.map(Box::new)),
                        (MirPattern::Wildcard, else_body, else_val.map(Box::new)),
                    ],
                    ty: ty.clone(),
                };
            }
        } else {
            let cond = cond_ref
                .as_ref()
                .map_or(MirExpr::Literal(MirConst::Bool(false)), |e| {
                    self.lower_expr_ref(e, out)
                });
            (cond, None)
        };

        let (then_body, then_val) = lower_then(self, binding);
        let (else_body, else_val) = lower_else(self);
        MirExpr::IfExpr {
            cond: Box::new(cond),
            then_body,
            then_val: then_val.map(Box::new),
            else_body,
            else_val: else_val.map(Box::new),
            ty: ty.clone(),
        }
    }

    /// Lowers a `match` expression or statement into [`MirExpr::MatchExpr`].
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
        let arms = children_of(me, SyntaxKind::MatchArm)
            .iter()
            .map(|arm| {
                self.with_local_scope(|this| {
                    let pat = first_child(arm, SyntaxKind::Pattern)
                        .map_or(MirPattern::Wildcard, |p| {
                            this.lower_pattern(&p, &scrutinee_ty)
                        });
                    let (stmts, val) = if let Some(blk) = first_child(arm, SyntaxKind::Block) {
                        this.lower_block(&blk)
                    } else if let Some(ex) = expr_children(arm).first() {
                        let mut b = Vec::new();
                        let v = this.lower_expr_ref(ex, &mut b);
                        (b, Some(v))
                    } else {
                        (Vec::new(), None)
                    };
                    (pat, stmts, val.map(Box::new))
                })
            })
            .collect();
        MirExpr::MatchExpr {
            scrutinee: Box::new(scrutinee),
            scrutinee_ty,
            arms,
            ty: ty.clone(),
        }
    }

    /// Lowers a `Pattern` node and binds any `Some(x)` pattern variable into the arm scope.
    fn lower_pattern(&mut self, pat: &SyntaxNode, scrut_ty: &MirType) -> MirPattern {
        let toks = tokens_non_trivia(pat);
        if toks.first().is_some_and(|t| t.kind() == SyntaxKind::Minus)
            && let Some((v, _)) = toks.get(1).and_then(|t| parse_int_u64(t.text()))
        {
            return MirPattern::Int(-(v as i64));
        }
        match toks.first().map(|t| (t.kind(), t.text())) {
            Some((SyntaxKind::IntLit, s)) => {
                if let Some((v, _)) = parse_int_u64(s) {
                    return MirPattern::Int(v as i64);
                }
            }
            Some((SyntaxKind::KwTrue, _)) => return MirPattern::Bool(true),
            Some((SyntaxKind::KwFalse, _)) => return MirPattern::Bool(false),
            Some((_, "Some")) => {
                if let Some(inner_p) = first_child(pat, SyntaxKind::Pattern) {
                    let inner_ty = option_inner_ty(scrut_ty);
                    if let Some(bname) = direct_pat_binding(&inner_p) {
                        self.bind_local(bname.clone(), LocalBinding::Local(inner_ty));
                        return MirPattern::Some {
                            binding: Some(bname),
                            inner: Box::new(MirPattern::Wildcard),
                        };
                    }
                    let inner = self.lower_pattern(&inner_p, &inner_ty);
                    return MirPattern::Some {
                        binding: None,
                        inner: Box::new(inner),
                    };
                }
            }
            _ => {}
        }
        let txt =
            first_child(pat, SyntaxKind::Path).map_or_else(|| path_text(pat), |p| path_text(&p));
        match txt.as_str() {
            "_" => MirPattern::Wildcard,
            "None" => MirPattern::None,
            _ => txt
                .split_once("::")
                .and_then(|(ename, vname)| match scrut_ty {
                    MirType::Enum { name, variants } if name == ename => variants
                        .iter()
                        .find(|(vn, _)| vn == vname)
                        .map(|(_, d)| MirPattern::EnumVariant(*d)),
                    MirType::Struct { name, .. } if name == ename => self
                        .ctx
                        .fsms
                        .get(name)
                        .and_then(|f| f.variants.iter().find(|(vn, _)| vn == vname))
                        .map(|(_, d)| MirPattern::EnumVariant(*d)),
                    _ => None,
                })
                .unwrap_or(MirPattern::Wildcard),
        }
    }

    // ------------------------------------------------------------------------
    // Spawn & Component Initializer Lowering
    // ------------------------------------------------------------------------

    /// Recursively lowers a `spawn { ... children [...] }` body into a [`MirSpawn`] tree.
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

    /// Lowers one component initializer (`EntityName(...)`, `DespawnOnExit(...)`, `Fsm::Var`, or POD struct).
    fn lower_comp_init(&mut self, ce: &SyntaxNode, out: &mut Vec<MirStmt>) -> Option<MirSpawnComp> {
        let path = path_text(&first_child(ce, SyntaxKind::Path)?);

        if let Some(al) = first_child(ce, SyntaxKind::ArgList) {
            let args = expr_children(&al);
            return match path.as_str() {
                "EntityName" => {
                    let cinfo = self.ctx.components.get("EntityName")?;
                    let s = args
                        .first()
                        .map(|a| self.lower_spawn_expr(a, out))
                        .unwrap_or_else(|| MirExpr::Literal(MirConst::Str(String::new())));
                    Some(spawn_comp_from_def(cinfo, vec![(0, s)]))
                }
                "DespawnOnExit" => {
                    let cinfo = self.ctx.components.get("DespawnOnExit")?;
                    let mut writes = Vec::new();
                    if let Some(ExprRef::Node(sp_node)) = args.first()
                        && let Some((st, var)) = resolve_state_var(self.ctx, &path_text(sp_node))
                    {
                        writes.push((0, MirExpr::StateHandle(st)));
                        writes.push((4, MirExpr::Literal(MirConst::U32(var))));
                    }
                    Some(spawn_comp_from_def(cinfo, writes))
                }
                _ => None,
            };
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
        let field_writes = first_child(ce, SyntaxKind::FieldInitList)
            .map(|fil| self.lower_field_writes(&fil, &cinfo.fields, out))
            .unwrap_or_default();
        Some(spawn_comp_from_def(cinfo, field_writes))
    }

    fn lower_field_writes(
        &mut self,
        fil: &SyntaxNode,
        fields: &[MirField],
        out: &mut Vec<MirStmt>,
    ) -> Vec<(u32, MirExpr)> {
        children_of(fil, SyntaxKind::FieldInit)
            .iter()
            .filter_map(|fi| {
                let fname = first_ident(fi)?;
                let f = fields.iter().find(|f| !f.is_padding && f.name == fname)?;
                let expr = expr_children(fi)
                    .first()
                    .map(|ex| self.lower_spawn_expr(ex, out))
                    .unwrap_or_else(|| MirExpr::Local {
                        name: fname,
                        ty: f.ty.clone(),
                    });
                Some((f.offset, expr))
            })
            .collect()
    }

    // ------------------------------------------------------------------------
    // L-Values & Expressions
    // ------------------------------------------------------------------------

    /// Lowers an assignment target (`OptCol`, `&mut Res`, `Local`, `c.col`, `v.x` swizzle, field, or array index).
    fn lower_lvalue(&mut self, ex: &ExprRef, out: &mut Vec<MirStmt>) -> MirLValue {
        let ExprRef::Node(node) = ex else {
            return dummy_lvalue(MirType::Unit);
        };
        let ty = self.expr_type(node);
        match node.kind() {
            SyntaxKind::Path => {
                let name = path_text(node);
                if let Some(LocalBinding::OptCol(col)) = self.lookup_local(&name).cloned() {
                    return col.into_lvalue();
                }
                if let Some((res_idx, rty)) = self.find_res_param(&name) {
                    return MirLValue::Res { res_idx, ty: rty };
                }
                MirLValue::Local { name, ty }
            }
            SyntaxKind::FieldExpr => {
                let Some(base) = nth_expr_child(node, 0) else {
                    return dummy_lvalue(ty);
                };
                let fname = last_member_ident(node).unwrap_or_default();

                if let Some(qs) = self.find_cursor_scope(&base)
                    && let Some(term) = qs
                        .terms
                        .iter()
                        .find(|t| t.binding.as_deref() == Some(fname.as_str()))
                {
                    return ColRef::from_term(qs.query_idx, term).into_lvalue();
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
                let offset = struct_field_offset(&lvalue_ty(&base_lv), &fname);
                MirLValue::Field {
                    base: Box::new(base_lv),
                    offset,
                    ty,
                }
            }
            SyntaxKind::IndexExpr => {
                let (Some(base_ref), Some(idx_ref)) = two_expr_children(node) else {
                    return dummy_lvalue(ty);
                };
                let base_lv = self.lower_lvalue(&base_ref, out);
                let index = self.lower_expr_ref(&idx_ref, out);
                let (elem_size, len, elem_ty) = array_elem_meta(lvalue_ty(&base_lv), ty);
                MirLValue::Index {
                    base: Box::new(base_lv),
                    index: Box::new(index),
                    elem_size,
                    len,
                    elem_ty,
                }
            }
            _ => dummy_lvalue(ty),
        }
    }

    /// Lowers an `ExprRef` using precomputed `SemaCtx::token_types` for bare literal tokens.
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
                lower_expr_token(t, &expected)
            }
        }
    }

    /// Lowers any composite CST expression node into a self-typed [`MirExpr`].
    fn lower_expr_node(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirExpr {
        let ty = self.expr_type(node);
        match node.kind() {
            SyntaxKind::ParenExpr => self.lower_first_expr(node, MirConst::Unit, out),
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
                let op = match non_trivia_tokens(node).next().map(|t| t.kind()) {
                    Some(SyntaxKind::Bang) => UnaryOp::Not,
                    Some(SyntaxKind::Tilde) => UnaryOp::BitNot,
                    _ => UnaryOp::Neg,
                };
                MirExpr::Unary {
                    op,
                    expr: Box::new(self.lower_first_expr(node, MirConst::Unit, out)),
                    ty,
                }
            }
            SyntaxKind::BinaryExpr => {
                let (Some(lhs_ref), Some(rhs_ref)) = two_expr_children(node) else {
                    return MirExpr::Literal(MirConst::Unit);
                };
                let lhs = self.lower_expr_ref(&lhs_ref, out);
                let rhs = self.lower_expr_ref(&rhs_ref, out);
                MirExpr::Binary {
                    op: bin_op_from_kind(binary_op_kind(node)),
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    ty,
                }
            }
            SyntaxKind::CastExpr => {
                let expr = self.lower_first_expr(node, MirConst::Unit, out);
                let from = expr.ty();
                MirExpr::Cast {
                    expr: Box::new(expr),
                    from,
                    to: ty,
                }
            }
            SyntaxKind::ArrayExpr => {
                if has_token(node, SyntaxKind::Semi)
                    && let Some(first) = nth_expr_child(node, 0)
                {
                    let (elem_ty, count) = match &ty {
                        MirType::Array(e, n) => ((**e).clone(), *n),
                        _ => (MirType::Unit, 1),
                    };
                    MirExpr::ConstructArray {
                        elem_ty,
                        elems: vec![self.lower_expr_ref(&first, out)],
                        repeat: Some(count),
                    }
                } else {
                    let elems: Vec<MirExpr> = expr_children_iter(node)
                        .map(|e| self.lower_expr_ref(&e, out))
                        .collect();
                    let elem_ty = match &ty {
                        MirType::Array(e, _) => (**e).clone(),
                        _ => MirType::Unit,
                    };
                    MirExpr::ConstructArray {
                        elem_ty,
                        elems,
                        repeat: None,
                    }
                }
            }
            SyntaxKind::IndexExpr => {
                let (Some(base_ref), Some(idx_ref)) = two_expr_children(node) else {
                    return MirExpr::Literal(MirConst::Unit);
                };
                let base = self.lower_expr_ref(&base_ref, out);
                let index = self.lower_expr_ref(&idx_ref, out);
                let (elem_size, len, elem_ty) = array_elem_meta(base.ty(), ty);
                MirExpr::Index {
                    base: Box::new(base),
                    index: Box::new(index),
                    elem_size,
                    len,
                    elem_ty,
                }
            }
            SyntaxKind::StructLitExpr => {
                let name = first_path_text(node);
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
                let expr = self.lower_first_expr(node, MirConst::Unit, out);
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
            SyntaxKind::ChainExpr => MirExpr::QueryExpr(Box::new(self.lower_chain(node, out))),
            SyntaxKind::CallExpr => self.lower_call_expr(node, out),
            SyntaxKind::FieldExpr => self.lower_field_expr(node, out, &ty),
            SyntaxKind::Path => self.lower_path_expr(node, &ty),
            _ => MirExpr::Literal(MirConst::Unit),
        }
    }

    /// Lowers `CallExpr` via `SemaCtx::call_targets` (vector constructors, math intrinsics, `extern fn`, `fn`).
    fn lower_call_expr(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirExpr {
        let args = self.lower_arg_list(node, out);
        match self.ctx.call_targets.get(&key_of(node)).cloned() {
            Some(CallTarget::VecCtor(target_ty)) => {
                let mut elems = Vec::new();
                if args.len() == 1 && args[0].ty() == MirType::F32 {
                    let s = self.ensure_reusable(&args[0], false, out);
                    let lanes = vec_lane_count(&target_ty).unwrap_or(4);
                    elems.extend((0..lanes).map(|_| s.clone()));
                } else {
                    for a in args {
                        match a.ty() {
                            MirType::Vec2 | MirType::Vec3 => {
                                let src_lanes = vec_lane_count(&a.ty()).unwrap_or(2);
                                let v = self.ensure_reusable(&a, true, out);
                                elems.extend((0..src_lanes).map(|lane| MirExpr::Swizzle {
                                    base: Box::new(v.clone()),
                                    src_lanes,
                                    indices: vec![lane],
                                    ty: MirType::F32,
                                }));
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

    /// Spills non-trivial expressions into a fresh `__kratu_tmp_N` local before replicating lanes in `ConstructVec`.
    fn ensure_reusable(
        &mut self,
        expr: &MirExpr,
        allow_field: bool,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        if matches!(expr, MirExpr::Literal(_) | MirExpr::Local { .. })
            || (allow_field && matches!(expr, MirExpr::Field { .. }))
        {
            return expr.clone();
        }
        let name = self.fresh_temp();
        let ty = expr.ty();
        out.push(MirStmt::Let {
            name: name.clone(),
            ty: ty.clone(),
            mutable: false,
            expr: expr.clone(),
        });
        MirExpr::Local { name, ty }
    }

    /// Lowers `FieldExpr` (method calls via `method_targets`, cursor columns, vector swizzles, or struct fields).
    fn lower_field_expr(
        &mut self,
        node: &SyntaxNode,
        out: &mut Vec<MirStmt>,
        ty: &MirType,
    ) -> MirExpr {
        if let Some(mt) = self.ctx.method_targets.get(&key_of(node)).cloned() {
            let base = self.lower_first_expr(node, MirConst::Unit, out);
            let args = self.lower_arg_list(node, out);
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

        let Some(base) = nth_expr_child(node, 0) else {
            return MirExpr::Literal(MirConst::Unit);
        };
        let fname = last_member_ident(node).unwrap_or_default();

        if let Some(qs) = self.find_cursor_scope(&base).cloned() {
            if qs.is_message {
                let msg_ty = qs.terms.first().map_or(MirType::Unit, |t| t.ty.clone());
                let offset = struct_field_offset(&msg_ty, &fname);
                let msg_col = ColRef {
                    query_idx: qs.query_idx,
                    term_idx: 0,
                    col_idx: 0,
                    is_opt: false,
                    sparse: false,
                    ty: msg_ty,
                };
                return MirExpr::Field {
                    base: Box::new(msg_col.into_read()),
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
                return if term.access == MirQueryAccess::Entity {
                    MirExpr::QueryEntity(qs.query_idx)
                } else {
                    ColRef::from_term(qs.query_idx, term).into_read()
                };
            }
        }

        let base_expr = self.lower_expr_ref(&base, out);
        let base_ty = base_expr.ty();
        if let Some(src_lanes) = vec_lane_count(&base_ty) {
            return MirExpr::Swizzle {
                base: Box::new(base_expr),
                src_lanes,
                indices: fname.bytes().filter_map(swizzle_lane).collect(),
                ty: ty.clone(),
            };
        }
        if matches!(base_ty, MirType::Struct { .. }) {
            let offset = struct_field_offset(&base_ty, &fname);
            return MirExpr::Field {
                base: Box::new(base_expr),
                offset,
                ty: ty.clone(),
            };
        }
        MirExpr::Literal(MirConst::Unit)
    }

    /// Lowers a `Path` expression (`None`, local/OptCol, `const`, event binding, resource, vec const, or enum variant).
    fn lower_path_expr(&self, node: &SyntaxNode, ty: &MirType) -> MirExpr {
        let txt = path_text(node);
        if txt == "None" {
            return MirExpr::OptionNone {
                inner_ty: option_inner_ty(ty),
            };
        }
        if let Some(binding) = self.lookup_local(&txt) {
            return match binding {
                LocalBinding::Local(t) => MirExpr::Local {
                    name: txt,
                    ty: t.clone(),
                },
                LocalBinding::OptCol(col) => col.clone().into_read(),
            };
        }
        if let Some((_, cval, _)) = self.ctx.const_vals.get(&txt) {
            return MirExpr::from(cval);
        }
        if let Some((ev_name, ev_ty)) = &self.event_payload
            && ev_name == &txt
        {
            return MirExpr::EventPayload(ev_ty.clone());
        }
        if self.event_target.as_deref() == Some(txt.as_str()) {
            return MirExpr::EventTarget;
        }
        if let Some((res_idx, rty)) = self.find_res_param(&txt) {
            return MirExpr::ResRead { res_idx, ty: rty };
        }
        if let Some(c) = self.ctx.eval_builtin_vec_const(&txt, ty) {
            return builtin_const_to_expr(c);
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

    fn resolve_opt_col_meta(&self, field_node: &SyntaxNode) -> Option<ColRef> {
        let base = expr_children(field_node).into_iter().next()?;
        let col_name = last_member_ident(field_node)?;
        let qs = self.find_cursor_scope(&base)?;
        let term = qs
            .terms
            .iter()
            .find(|t| t.binding.as_deref() == Some(col_name.as_str()))?;
        Some(ColRef {
            query_idx: qs.query_idx,
            term_idx: term.term_idx?,
            col_idx: term.col_idx?,
            is_opt: true,
            sparse: term.sparse,
            ty: term.ty.clone(),
        })
    }

    // ------------------------------------------------------------------------
    // Fluent Query & Message Chain Lowering
    // ------------------------------------------------------------------------

    /// Lowers a fluent `query(...)` or `messages<M>()` chain, reserving `query_idx` before lowering closures.
    fn lower_chain(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirQueryChain {
        // Reserve slot up front so nested queries inside closures receive strictly higher indices.
        let query_idx = self.queries.len() as u32;
        self.queries.push(placeholder_query(query_idx));

        let (mut t_idx, mut c_idx) = (0u32, 0u32);
        let (is_message, mut terms) = self.lower_chain_source(node, &mut t_idx, &mut c_idx);

        let ops = children_of(node, SyntaxKind::ChainOp);
        let (mut named_target, mut entity_target, mut probe_label) = (None, None, None);

        // Step 1: collect filter terms and query modifiers before lowering closures.
        for op in &ops {
            let op_name = first_token_text(op);
            match op_name.as_str() {
                "with" | "without" | "changed" | "added" => {
                    if let Some(p) = first_child(op, SyntaxKind::Path)
                        && let Some(cinfo) = self.ctx.components.get(&path_text(&p))
                    {
                        let access = match op_name.as_str() {
                            "with" => MirQueryAccess::With,
                            "without" => MirQueryAccess::Without,
                            "changed" => MirQueryAccess::Changed,
                            _ => MirQueryAccess::Added,
                        };
                        let col_idx =
                            matches!(access, MirQueryAccess::Changed | MirQueryAccess::Added).then(
                                || {
                                    let ci = c_idx;
                                    c_idx += 1;
                                    ci
                                },
                            );
                        terms.push(query_term_from_def(
                            cinfo,
                            None,
                            access,
                            Some(t_idx),
                            col_idx,
                        ));
                        t_idx += 1;
                    }
                }
                "named" => {
                    named_target = expr_children(op)
                        .first()
                        .map(|ex| self.lower_expr_ref(ex, out));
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
                        terms.push(query_term_from_def(
                            cinfo,
                            None,
                            MirQueryAccess::Read,
                            Some(t_idx),
                            Some(c_idx),
                        ));
                        t_idx += 1;
                        c_idx += 1;
                    }
                }
                "entity" => {
                    entity_target = expr_children(op)
                        .first()
                        .map(|ex| self.lower_expr_ref(ex, out));
                }
                "probe" => probe_label = first_string_lit(&tokens_non_trivia(op)),
                _ => {}
            }
        }

        // Step 2: lower `.filter(...)` and the terminal sink with all query terms in scope.
        let mut filter = None;
        let mut sink = MirSink::Count;
        let base_scope = LowerQueryScope {
            query_idx,
            is_message,
            cursor_name: String::new(),
            allow_implicit_entity: false,
            terms: terms.clone(),
        };
        for op in &ops {
            let op_body = |this: &mut Self| {
                first_child(op, SyntaxKind::Closure)
                    .map(|cl| this.lower_closure_body(&cl, &base_scope))
                    .unwrap_or_default()
            };
            let op_expr = |this: &mut Self, fallback: MirConst| {
                first_child(op, SyntaxKind::Closure)
                    .map(|cl| this.lower_closure_expr(&cl, &base_scope, MirConst::Bool(false)))
                    .unwrap_or(MirExpr::Literal(fallback))
            };
            match first_token_text(op).as_str() {
                "filter" => {
                    filter = first_child(op, SyntaxKind::Closure)
                        .map(|cl| self.lower_closure_expr(&cl, &base_scope, MirConst::Bool(false)));
                }
                "update" => {
                    sink = MirSink::Update {
                        body: op_body(self),
                        selective_dirty_cols: Vec::new(),
                    };
                }
                "for_each" => {
                    sink = MirSink::ForEach {
                        body: op_body(self),
                    }
                }
                "spawn" => {
                    let var = tokens_non_trivia(op)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident && t.text() != "spawn")
                        .map_or_else(|| "c".into(), |t| t.text().to_owned());
                    let scope = LowerQueryScope {
                        cursor_name: var.clone(),
                        ..base_scope.clone()
                    };
                    let item = self.with_query_scope(scope, |this| {
                        let prev = this.in_spawn_loop;
                        this.in_spawn_loop = true;
                        let sp = first_child(op, SyntaxKind::SpawnBody)
                            .map_or_else(empty_spawn, |sb| this.lower_spawn_body(&sb, out));
                        this.in_spawn_loop = prev;
                        sp
                    });
                    sink = MirSink::SpawnBatch { var, item };
                }
                "despawn" => sink = MirSink::Despawn,
                "trigger" => {
                    let payload = op_expr(self, MirConst::Unit);
                    sink = MirSink::Trigger {
                        event: struct_name_of(&payload.ty()),
                        payload,
                        target: None,
                    };
                }
                "send" => {
                    let payload = op_expr(self, MirConst::Unit);
                    sink = MirSink::SendMsg {
                        message: struct_name_of(&payload.ty()),
                        payload,
                    };
                }
                "reduce" => {
                    let init = self.lower_first_expr(op, MirConst::I32(0), out);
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
                        let scope = LowerQueryScope {
                            cursor_name: params.get(1).cloned().unwrap_or_else(|| "c".into()),
                            ..base_scope.clone()
                        };
                        let step = self.with_query_scope(scope, |this| {
                            this.bind_local(acc.clone(), LocalBinding::Local(init_ty));
                            this.lower_closure_value(&cl, MirConst::Unit)
                        });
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
                    sink = MirSink::Any {
                        expr: op_expr(self, MirConst::Bool(false)),
                    }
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
            sink,
            ..placeholder_query(query_idx)
        };
        if let Some(slot) = self.queries.get_mut(query_idx as usize) {
            *slot = chain.clone();
        }
        chain
    }

    fn lower_chain_source(
        &self,
        node: &SyntaxNode,
        t_idx: &mut u32,
        c_idx: &mut u32,
    ) -> (bool, Vec<MirQueryTerm>) {
        if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
            return (false, lower_query_src_terms(&qs, self.ctx, t_idx, c_idx));
        }
        if let Some(ms) = first_child(node, SyntaxKind::MsgSrc) {
            let terms = first_child(&ms, SyntaxKind::Path)
                .and_then(|p| self.ctx.messages.get(&path_text(&p)))
                .map(|m| query_term_from_def(m, None, MirQueryAccess::Read, Some(0), Some(0)))
                .into_iter()
                .collect();
            return (true, terms);
        }
        (false, Vec::new())
    }

    fn lower_closure_body(&mut self, cl: &SyntaxNode, base: &LowerQueryScope) -> Vec<MirStmt> {
        let scope = LowerQueryScope {
            cursor_name: closure_cursor_name(cl),
            ..base.clone()
        };
        self.with_query_scope(scope, |this| {
            if let Some(blk) = first_child(cl, SyntaxKind::Block) {
                this.lower_block_stmts(&blk)
            } else if let Some(ex) = expr_children(cl).first() {
                let mut b = Vec::new();
                let e = this.lower_expr_ref(ex, &mut b);
                push_tail_expr_as_stmt(e, &mut b);
                b
            } else {
                Vec::new()
            }
        })
    }

    fn lower_closure_expr(
        &mut self,
        cl: &SyntaxNode,
        base: &LowerQueryScope,
        empty_block_fallback: MirConst,
    ) -> MirExpr {
        let scope = LowerQueryScope {
            cursor_name: closure_cursor_name(cl),
            ..base.clone()
        };
        self.with_query_scope(scope, |this| {
            this.lower_closure_value(cl, empty_block_fallback)
        })
    }

    fn lower_closure_value(&mut self, cl: &SyntaxNode, empty_block_fallback: MirConst) -> MirExpr {
        if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            let (stmts, tail) = self.lower_block(&blk);
            wrap_stmts_in_if_expr(
                stmts,
                tail.unwrap_or(MirExpr::Literal(empty_block_fallback)),
            )
        } else if let Some(ex) = expr_children(cl).first() {
            let mut tmp = Vec::new();
            let v = self.lower_expr_ref(ex, &mut tmp);
            wrap_stmts_in_if_expr(tmp, v)
        } else {
            MirExpr::Literal(MirConst::Unit)
        }
    }
}

// ============================================================================
// Top-Level Declaration Lowerers (`fn` / `sys` / `on` / `fsm` / `schedule`)
// ============================================================================

/// Lowers `query(...)` column terms and assigns sequential `term_idx` and `col_idx` numbers.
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
        let Some(cinfo) =
            first_child(&qt, SyntaxKind::Path).and_then(|p| ctx.components.get(&path_text(&p)))
        else {
            continue;
        };
        let access = match (
            has_token(&qt, SyntaxKind::Question),
            has_token(&qt, SyntaxKind::KwMut),
        ) {
            (true, true) => MirQueryAccess::OptWrite,
            (true, false) => MirQueryAccess::OptRead,
            (false, true) => MirQueryAccess::Write,
            (false, false) => MirQueryAccess::Read,
        };
        let mut term = query_term_from_def(cinfo, bname, access, Some(*t_idx), Some(*c_idx));
        if let Some(f) = ctx.fsms.get(&cinfo.name) {
            term.ty = f.enum_ty.clone();
        }
        terms.push(term);
        *t_idx += 1;
        *c_idx += 1;
    }
    terms
}

/// Lowers explicit `&Res` / `&mut Res` parameters from a `SysParamList` into `(binding, MirResParam)` pairs.
fn lower_res_params(list: Option<&SyntaxNode>, ctx: &SemaCtx<'_>) -> Vec<(String, MirResParam)> {
    let Some(list) = list else {
        return Vec::new();
    };
    children_of(list, SyntaxKind::SysParam)
        .iter()
        .filter_map(|sp| {
            let r = ctx.resources.get(&first_path_text(sp))?;
            let binding = first_token_text(sp);
            Some((
                binding.clone(),
                MirResParam {
                    name: binding,
                    res_name: r.name.clone(),
                    mutable: has_token(sp, SyntaxKind::KwMut),
                    is_extern: r.is_extern,
                    size: r.size,
                    align: r.align,
                    fields: r.fields.clone(),
                },
            ))
        })
        .collect()
}

/// Lowers a pure non-recursive helper `fn` declaration into [`MirHelperFn`].
fn lower_helper_fn(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirHelperFn {
    let name = first_ident(node).unwrap_or_default();
    let (params, ret) = ctx.helper_fns.get(&name).map_or_else(
        || (Vec::new(), MirType::Unit),
        |s| (s.params.clone(), s.ret.clone()),
    );
    let mut lowerer = Lowerer::new(ctx, Vec::new(), None, None);
    for (pname, pty) in &params {
        lowerer.bind_local(pname.clone(), LocalBinding::Local(pty.clone()));
    }
    let body = first_child(node, SyntaxKind::Block)
        .map(|blk| {
            let (mut stmts, tail) = lowerer.lower_block(&blk);
            if let Some(t) = tail {
                if ret != MirType::Unit {
                    stmts.push(MirStmt::Return(Some(t)));
                } else {
                    push_tail_expr_as_stmt(t, &mut stmts);
                }
            }
            stmts
        })
        .unwrap_or_default();
    MirHelperFn {
        name,
        params,
        ret,
        body,
    }
}

/// Lowers a `sys` declaration into [`MirSystem`] with its flat `queries` table.
fn lower_sys(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirSystem {
    let name = first_ident(node).unwrap_or_default();
    let res_params = lower_res_params(first_child(node, SyntaxKind::SysParamList).as_ref(), ctx);
    let params = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut lowerer = Lowerer::new(ctx, res_params, None, None);
    let body = first_child(node, SyntaxKind::Block)
        .map(|b| lowerer.lower_block_stmts(&b))
        .unwrap_or_default();
    MirSystem {
        name,
        is_par: has_attr(node, "par"),
        params,
        queries: lowerer.queries,
        body,
    }
}

/// Lowers an `on add<C>`, `on remove<C>`, `on Event`, or `on EntityEvent` declaration into [`MirObserver`].
fn lower_obs(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirObserver {
    let toks = tokens_non_trivia(node);
    let has_hook = |kw| {
        toks.get(1).is_some_and(|t| {
            t.text() == kw && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
        })
    };
    let (is_add, is_remove) = (has_hook("add"), has_hook("remove"));
    let target_name = first_path_text(node);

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
        let next_ident = |it: &mut core::iter::Skip<_>| {
            it.find(|t: &&SyntaxToken| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned())
        };
        let ev_bind = next_ident(&mut after_lp);
        let tgt_bind = if is_ent {
            next_ident(&mut after_lp)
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

    let prefix = match kind {
        MirObserverKind::Global => "ev",
        MirObserverKind::Entity => "entity_ev",
        MirObserverKind::OnAdd => "add",
        MirObserverKind::OnRemove => "remove",
    };
    let res_params = lower_res_params(Some(node), ctx);
    let params = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut lowerer = Lowerer::new(
        ctx,
        res_params,
        event_binding.clone().map(|b| (b, event_ty.clone())),
        target_binding.clone(),
    );
    let body = first_child(node, SyntaxKind::Block)
        .map(|b| lowerer.lower_block_stmts(&b))
        .unwrap_or_default();

    MirObserver {
        name: format!("__obs_{prefix}_{target_name}"),
        kind,
        target_name,
        target_is_extern,
        event_binding,
        target_binding,
        event_ty,
        params,
        queries: lowerer.queries,
        body,
    }
}

/// Desugars a single-header-query `fsm` into one fused [`MirSystem`] with column `0 = &mut Fsm`.
fn lower_fsm_sys(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirSystem {
    let fsm_name = first_ident(node).unwrap_or_default();
    let fsm = ctx.fsms.get(&fsm_name);
    let enum_ty = fsm.map_or(MirType::Unit, |f| f.enum_ty.clone());
    let res_params = lower_res_params(first_child(node, SyntaxKind::SysParamList).as_ref(), ctx);
    let params = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut lowerer = Lowerer::new(ctx, res_params, None, None);

    let (mut t_idx, mut c_idx) = (1u32, 1u32);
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

    let state_col = ColRef {
        query_idx: 0,
        term_idx: 0,
        col_idx: 0,
        is_opt: false,
        sparse: false,
        ty: enum_ty.clone(),
    };
    let fsm_scope = |cursor_name: String| LowerQueryScope {
        query_idx: 0,
        is_message: false,
        cursor_name,
        allow_implicit_entity: true,
        terms: terms.clone(),
    };

    // Group transitions by source discriminant in deterministic `BTreeMap` order.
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

    let mut arms: Vec<(MirPattern, Vec<MirStmt>)> = Vec::new();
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

            let cond = lowerer.with_query_scope(fsm_scope(when_cursor), |this| {
                let mut tmp = Vec::new();
                let raw = this.lower_first_expr(&tr, MirConst::Bool(true), &mut tmp);
                wrap_stmts_in_if_expr(tmp, raw)
            });

            let mut then_body = vec![MirStmt::Assign {
                target: state_col.clone().into_lvalue(),
                op: AssignOp::Assign,
                expr: MirExpr::Literal(MirConst::EnumVariant {
                    enum_name: fsm_name.clone(),
                    discriminant: to_disc,
                    ty: enum_ty.clone(),
                }),
            }];
            if let Some(cl) = first_child(&tr, SyntaxKind::Closure) {
                let do_cursor = first_ident(&cl).unwrap_or_else(|| "c".into());
                lowerer.with_query_scope(fsm_scope(do_cursor), |this| {
                    if let Some(blk) = first_child(&cl, SyntaxKind::Block) {
                        then_body.extend(this.lower_block_stmts(&blk));
                    } else if let Some(ex) = expr_children(&cl).first() {
                        let e = this.lower_expr_ref(ex, &mut then_body);
                        push_tail_expr_as_stmt(e, &mut then_body);
                    }
                });
            }
            chain_else = Some(MirStmt::If {
                cond,
                then_body,
                else_body: chain_else.take().into_iter().collect(),
            });
        }
        if let Some(stmt) = chain_else {
            arms.push((MirPattern::EnumVariant(from_disc), vec![stmt]));
        }
    }
    arms.push((MirPattern::Wildcard, Vec::new()));

    let q = MirQueryChain {
        sink: MirSink::Update {
            body: vec![MirStmt::Match {
                scrutinee: state_col.into_read(),
                scrutinee_ty: enum_ty,
                arms,
            }],
            selective_dirty_cols: Vec::new(),
        },
        terms,
        ..placeholder_query(0)
    };
    MirSystem {
        name: fsm_name,
        is_par: false,
        params,
        queries: vec![q.clone()],
        body: vec![MirStmt::QueryChain(Box::new(q))],
    }
}

// ============================================================================
// Schedule Wiring Lowering
// ============================================================================

/// Inherited schedule modifiers propagated through nested `set` and `chain` blocks.
#[derive(Clone)]
struct SchedCtx<'a> {
    schedule: &'a str,
    schedule_state: Option<(String, u32)>,
    set_name: Option<String>,
    before: Option<String>,
    after: Option<String>,
    when: Option<(String, u32)>,
}

impl<'a> SchedCtx<'a> {
    fn merged_mods(&self, node: &SyntaxNode, ctx: &SemaCtx<'_>) -> Self {
        let (b, a, w) = read_sched_mods(node, ctx);
        Self {
            schedule: self.schedule,
            schedule_state: self.schedule_state.clone(),
            set_name: self.set_name.clone(),
            before: b.or_else(|| self.before.clone()),
            after: a.or_else(|| self.after.clone()),
            when: w.or_else(|| self.when.clone()),
        }
    }
}

/// Lowers a `schedule ... { ... }` block, tracking scheduled FSMs so unscheduled ones default to `FixedUpdate`.
fn lower_schedule(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
    out: &mut Vec<MirScheduleEntry>,
    scheduled_fsms: &mut HashSet<String>,
) {
    let Some(sref) = first_child(node, SyntaxKind::SchedRef) else {
        return;
    };
    let schedule = first_token_text(&sref);
    let schedule_state =
        first_child(&sref, SyntaxKind::Path).and_then(|p| resolve_state_var(ctx, &path_text(&p)));
    let (before, after, when) = read_sched_mods(node, ctx);
    let sctx = SchedCtx {
        schedule: &schedule,
        schedule_state,
        set_name: None,
        before,
        after,
        when,
    };
    for ch in children_of(node, SyntaxKind::SchedNode) {
        lower_sched_node(&ch, ctx, &sctx, out, scheduled_fsms);
    }
}

/// Recursively lowers `chain`, `set`, `once[(pre|post)]`, and system entries into [`MirScheduleEntry`]s.
fn lower_sched_node(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
    parent: &SchedCtx<'_>,
    out: &mut Vec<MirScheduleEntry>,
    scheduled_fsms: &mut HashSet<String>,
) {
    let toks = tokens_non_trivia(node);
    let eff = parent.merged_mods(node, ctx);
    match toks.first().map(|t| t.text()) {
        Some("chain") => {
            let cname = toks
                .get(1)
                .map_or_else(|| "chain".into(), |t| t.text().to_owned());
            let child_ctx = SchedCtx {
                set_name: None,
                before: None,
                after: None,
                ..eff.clone()
            };
            let mut entries = Vec::new();
            let mut step_groups: Vec<(String, usize, usize, bool)> = Vec::new();
            for (step_idx, ch) in children_of(node, SyntaxKind::SchedNode)
                .into_iter()
                .enumerate()
            {
                let start = entries.len();
                lower_sched_node(&ch, ctx, &child_ctx, &mut entries, scheduled_fsms);
                let end = entries.len();
                if start == end {
                    continue;
                }
                let ch_toks = tokens_non_trivia(&ch);
                let is_set = ch_toks.first().is_some_and(|t| t.text() == "set");
                let set_label = if is_set {
                    ch_toks
                        .get(1)
                        .map(|t| t.text().to_owned())
                        .unwrap_or_else(|| format!("{cname}#{step_idx}"))
                } else {
                    format!("{cname}#{step_idx}")
                };
                if !is_set {
                    for e in &mut entries[start..end] {
                        if e.set_name.is_none() {
                            e.set_name = Some(set_label.clone());
                        }
                    }
                }
                let is_single_extern = end - start == 1 && entries[start].is_extern_sys;
                let step_ref = if is_single_extern {
                    entries[start].system.clone()
                } else if is_set {
                    set_label
                } else {
                    entries[start].set_name.clone().unwrap_or(set_label)
                };
                step_groups.push((step_ref, start, end, is_single_extern));
            }
            for gi in 0..step_groups.len() {
                if gi > 0 {
                    let prev_ref = step_groups[gi - 1].0.clone();
                    let (_, start, end, _) = step_groups[gi];
                    for e in &mut entries[start..end] {
                        if e.after_set.is_none() {
                            e.after_set = Some(prev_ref.clone());
                        }
                    }
                }
                if gi + 1 < step_groups.len() && step_groups[gi + 1].3 {
                    let next_ext = entries[step_groups[gi + 1].1].system.clone();
                    let (_, start, end, _) = step_groups[gi];
                    for e in &mut entries[start..end] {
                        if e.before_set.is_none() {
                            e.before_set = Some(next_ext.clone());
                        }
                    }
                }
            }
            if let Some(first_local) = entries.iter_mut().find(|e| !e.is_extern_sys)
                && first_local.after_set.is_none()
            {
                first_local.after_set = eff.after;
            }
            if let Some(last_local) = entries.iter_mut().rev().find(|e| !e.is_extern_sys)
                && last_local.before_set.is_none()
            {
                last_local.before_set = eff.before;
            }
            out.extend(entries);
        }
        Some("set") => {
            let child_ctx = SchedCtx {
                set_name: toks
                    .get(1)
                    .map(|t| t.text().to_owned())
                    .or(eff.set_name.clone()),
                ..eff
            };
            for ch in children_of(node, SyntaxKind::SchedNode) {
                lower_sched_node(&ch, ctx, &child_ctx, out, scheduled_fsms);
            }
        }
        _ => {
            let once_phase = has_token(node, SyntaxKind::KwOnce).then(|| {
                if toks.iter().any(|t| t.text() == "pre") {
                    MirOncePhase::Pre
                } else {
                    MirOncePhase::Post
                }
            });
            if let Some(p) = first_child(node, SyntaxKind::Path) {
                let sys_name = path_text(&p);
                if ctx.fsms.contains_key(&sys_name) {
                    scheduled_fsms.insert(sys_name.clone());
                }
                let is_extern_sys = ctx.extern_systems.contains(&sys_name)
                    || (!ctx.local_systems.contains_key(&sys_name)
                        && !ctx.fsms.contains_key(&sys_name));
                out.push(MirScheduleEntry {
                    system: sys_name,
                    is_extern_sys,
                    schedule: eff.schedule.to_owned(),
                    set_name: eff.set_name,
                    before_set: eff.before,
                    after_set: eff.after,
                    schedule_state: eff.schedule_state,
                    when_state: eff.when,
                    once_phase,
                });
            }
        }
    }
}

/// Extracts `(before, after, when in_state)` schedule modifiers attached to `node`.
fn read_sched_mods(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
) -> (Option<String>, Option<String>, Option<(String, u32)>) {
    let (mut before, mut after, mut when_st) = (None, None, None);
    for m in children_of(node, SyntaxKind::SchedMod) {
        match first_token_text(&m).as_str() {
            "before" => before = first_child(&m, SyntaxKind::Path).map(|p| path_text(&p)),
            "after" => after = first_child(&m, SyntaxKind::Path).map(|p| path_text(&p)),
            "when" => {
                if let Some(in_st) = first_child(&m, SyntaxKind::InStateExpr)
                    && let Some(p) = first_child(&in_st, SyntaxKind::Path)
                {
                    when_st = resolve_state_var(ctx, &path_text(&p));
                }
            }
            _ => {}
        }
    }
    (before, after, when_st)
}

// ============================================================================
// Conversions & Pure Helpers
// ============================================================================

impl From<&ConstVal> for MirExpr {
    fn from(cval: &ConstVal) -> Self {
        match cval {
            ConstVal::Scalar(c) => MirExpr::Literal(c.clone()),
            ConstVal::OptionNone(inner) => MirExpr::OptionNone {
                inner_ty: inner.clone(),
            },
            ConstVal::OptionSome(inner, val) => MirExpr::OptionSome {
                expr: Box::new(MirExpr::from(val.as_ref())),
                inner_ty: inner.clone(),
            },
            ConstVal::Array(elem_ty, elems) => MirExpr::ConstructArray {
                elem_ty: elem_ty.clone(),
                elems: elems.iter().map(MirExpr::from).collect(),
                repeat: None,
            },
            ConstVal::Repeat(elem_ty, val, len) => MirExpr::ConstructArray {
                elem_ty: elem_ty.clone(),
                elems: vec![MirExpr::from(val.as_ref())],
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
                    .map(|(o, v)| (*o, MirExpr::from(v)))
                    .collect(),
            },
        }
    }
}

/// Converts a bare literal token into `MirExpr::Literal` using its sema-resolved `expected` type.
fn lower_expr_token(tok: &SyntaxToken, expected: &MirType) -> MirExpr {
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
                _ if v > u64::from(u32::MAX) => MirConst::I64(v as i64),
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

fn builtin_const_to_expr(c: MirConst) -> MirExpr {
    let lits = |vals: &[f32]| -> Vec<MirExpr> {
        vals.iter()
            .copied()
            .map(|f| MirExpr::Literal(MirConst::F32(f)))
            .collect()
    };
    match c {
        MirConst::Vec2(v) => MirExpr::ConstructVec {
            ty: MirType::Vec2,
            elems: lits(&v),
        },
        MirConst::Vec3(v) => MirExpr::ConstructVec {
            ty: MirType::Vec3,
            elems: lits(&v),
        },
        MirConst::Vec4(v) => MirExpr::ConstructVec {
            ty: MirType::Vec4,
            elems: lits(&v),
        },
        MirConst::Quat(v) => MirExpr::ConstructVec {
            ty: MirType::Quat,
            elems: lits(&v),
        },
        MirConst::Mat4(v) => MirExpr::ConstructMat { elems: lits(&v) },
        other => MirExpr::Literal(other),
    }
}

fn bin_op_from_kind(kind: Option<SyntaxKind>) -> BinOp {
    match kind {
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
    }
}

fn assign_op_of(stmt: &SyntaxNode) -> AssignOp {
    tokens_non_trivia(stmt)
        .into_iter()
        .find_map(|t| match t.kind() {
            SyntaxKind::Eq => Some(AssignOp::Assign),
            SyntaxKind::PlusEq => Some(AssignOp::AddAssign),
            SyntaxKind::MinusEq => Some(AssignOp::SubAssign),
            SyntaxKind::StarEq => Some(AssignOp::MulAssign),
            SyntaxKind::SlashEq => Some(AssignOp::DivAssign),
            SyntaxKind::PercentEq => Some(AssignOp::RemAssign),
            SyntaxKind::AmpEq => Some(AssignOp::BitAndAssign),
            SyntaxKind::PipeEq => Some(AssignOp::BitOrAssign),
            SyntaxKind::CaretEq => Some(AssignOp::BitXorAssign),
            SyntaxKind::ShlEq => Some(AssignOp::ShlAssign),
            SyntaxKind::ShrEq => Some(AssignOp::ShrAssign),
            _ => None,
        })
        .unwrap_or(AssignOp::Assign)
}

fn spawn_comp_from_def(info: &TypeDefInfo, field_writes: Vec<(u32, MirExpr)>) -> MirSpawnComp {
    MirSpawnComp {
        comp_name: info.name.clone(),
        is_extern: info.is_extern,
        size: info.size,
        align: info.align,
        default_bytes: info.default_bytes.clone(),
        field_writes,
    }
}

fn query_term_from_def(
    info: &TypeDefInfo,
    binding: Option<String>,
    access: MirQueryAccess,
    term_idx: Option<u32>,
    col_idx: Option<u32>,
) -> MirQueryTerm {
    MirQueryTerm {
        binding,
        comp_name: info.name.clone(),
        is_extern: info.is_extern,
        is_relation: info.is_relation,
        access,
        ty: MirType::Struct {
            name: info.name.clone(),
            size: info.size,
            align: info.align,
            fields: info.fields.clone(),
        },
        sparse: info.sparse,
        term_idx,
        col_idx,
        lazy_mut: false,
    }
}

fn placeholder_query(query_idx: u32) -> MirQueryChain {
    MirQueryChain {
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
    }
}

fn empty_spawn() -> MirSpawn {
    MirSpawn {
        comps: Vec::new(),
        children: Vec::new(),
        temp_slot: None,
    }
}

fn dummy_lvalue(ty: MirType) -> MirLValue {
    MirLValue::Local {
        name: String::new(),
        ty,
    }
}

fn array_elem_meta(base_ty: MirType, fallback: MirType) -> (u32, u32, MirType) {
    let (len, elem_ty) = match base_ty {
        MirType::Array(e, n) => (n, *e),
        _ => (0, fallback),
    };
    (elem_ty.size(), len, elem_ty)
}

fn option_inner_ty(ty: &MirType) -> MirType {
    match ty {
        MirType::Option(inner) => inner.as_ref().clone(),
        _ => MirType::Unit,
    }
}

fn struct_name_of(ty: &MirType) -> String {
    match ty {
        MirType::Struct { name, .. } => name.clone(),
        _ => String::new(),
    }
}

fn struct_field_offset(ty: &MirType, fname: &str) -> u32 {
    match ty {
        MirType::Struct { fields, .. } => fields
            .iter()
            .find(|f| !f.is_padding && f.name == fname)
            .map_or(0, |f| f.offset),
        _ => 0,
    }
}

fn vec_lane_count(ty: &MirType) -> Option<u8> {
    match ty {
        MirType::Vec2 => Some(2),
        MirType::Vec3 => Some(3),
        MirType::Vec4 | MirType::Quat => Some(4),
        _ => None,
    }
}

fn first_ident(node: &SyntaxNode) -> Option<String> {
    tokens_non_trivia(node)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
        .map(|t| t.text().to_owned())
}

fn last_ident(node: &SyntaxNode) -> Option<String> {
    tokens_non_trivia(node)
        .into_iter()
        .rfind(|t| t.kind() == SyntaxKind::Ident)
        .map(|t| t.text().to_owned())
}

fn closure_cursor_name(cl: &SyntaxNode) -> String {
    if has_token(cl, SyntaxKind::OrOr) {
        String::new()
    } else {
        first_ident(cl).unwrap_or_else(|| "c".into())
    }
}

fn direct_pat_binding(inner_p: &SyntaxNode) -> Option<String> {
    let p = first_child(inner_p, SyntaxKind::Path)?;
    if inner_p.children().count() != 1
        || tokens_non_trivia(inner_p)
            .iter()
            .any(|t| t.kind() == SyntaxKind::Minus)
    {
        return None;
    }
    let txt = path_text(&p);
    if matches!(txt.as_str(), "_" | "None" | "true" | "false") || txt.contains("::") {
        return None;
    }
    Some(txt)
}

fn last_member_ident(node: &SyntaxNode) -> Option<String> {
    tokens_non_trivia(node)
        .into_iter()
        .rfind(|t| t.kind() == SyntaxKind::Ident || t.kind().is_hard_keyword())
        .map(|t| t.text().to_owned())
}

fn first_token_text(node: &SyntaxNode) -> String {
    tokens_non_trivia(node)
        .first()
        .map_or_else(String::new, |t| t.text().to_owned())
}

fn first_path_text(node: &SyntaxNode) -> String {
    first_child(node, SyntaxKind::Path).map_or_else(String::new, |p| path_text(&p))
}

fn first_string_lit(toks: &[SyntaxToken]) -> Option<String> {
    toks.iter()
        .find(|t| t.kind() == SyntaxKind::StringLit)
        .map(|t| unescape_str(t.text()))
}

fn resolve_state_var(ctx: &SemaCtx<'_>, path: &str) -> Option<(String, u32)> {
    let (s, v) = path.split_once("::")?;
    let idx = ctx.states.get(s)?.variants.iter().position(|x| x == v)?;
    Some((s.to_owned(), idx as u32))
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

/// Wraps non-empty `stmts` and a value expression into `if true { stmts; val }` to preserve evaluation scope.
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

/// Converts a statement-position [`MirExpr`] (`QueryExpr`, `IfExpr`, `MatchExpr`) into [`MirStmt`].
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

// ============================================================================
// Focused Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn const_val_conversion_handles_nested_options_and_arrays() {
        let cv = ConstVal::OptionSome(
            MirType::Array(Box::new(MirType::F32), 2),
            Box::new(ConstVal::Repeat(
                MirType::F32,
                Box::new(ConstVal::Scalar(MirConst::F32(1.5))),
                2,
            )),
        );
        assert_eq!(
            MirExpr::from(&cv),
            MirExpr::OptionSome {
                inner_ty: MirType::Array(Box::new(MirType::F32), 2),
                expr: Box::new(MirExpr::ConstructArray {
                    elem_ty: MirType::F32,
                    elems: vec![MirExpr::Literal(MirConst::F32(1.5))],
                    repeat: Some(2),
                }),
            }
        );
    }

    #[test]
    fn swizzle_lanes_cover_xyzw_and_rgba() {
        assert_eq!(
            (*b"xyzwrgbaq").map(swizzle_lane),
            [
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                None,
            ]
        );
    }

    #[test]
    fn push_tail_expr_converts_nested_if_and_query_to_stmts() {
        let q = Box::new(placeholder_query(0));
        let if_expr = MirExpr::IfExpr {
            cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
            then_body: Vec::new(),
            then_val: Some(Box::new(MirExpr::QueryExpr(q.clone()))),
            else_body: Vec::new(),
            else_val: None,
            ty: MirType::Usize,
        };
        let mut out = Vec::new();
        push_tail_expr_as_stmt(if_expr, &mut out);
        assert_eq!(
            out,
            vec![MirStmt::If {
                cond: MirExpr::Literal(MirConst::Bool(true)),
                then_body: vec![MirStmt::QueryChain(q)],
                else_body: Vec::new(),
            }]
        );
    }

    #[test]
    fn lowers_if_let_none_nested_some_and_set_inside_chain() {
        let src = r#"
            module test::lower_fixes;
            fn check_opts(a: Option<i32>, b: Option<Option<i32>>) -> i32 {
                if let None = a {
                    return 1;
                } else {
                    match b {
                        Some(Some(x)) => x,
                        Some(_) => 2,
                        None => 3,
                    }
                }
            }
            sys s1 { let _ = check_opts(None, None); }
            sys s2 {}
            sys s3 {}
            schedule Update {
                chain C {
                    set S { s1, s2 },
                    s3,
                }
            }
        "#;
        let mir = crate::sema::analyze(&crate::parse(src), &crate::HostSchema::default())
            .expect("analyzes cleanly");
        let s1 = mir.schedules.iter().find(|s| s.system == "s1").unwrap();
        let s2 = mir.schedules.iter().find(|s| s.system == "s2").unwrap();
        let s3 = mir.schedules.iter().find(|s| s.system == "s3").unwrap();
        assert_eq!(s1.set_name.as_deref(), Some("S"));
        assert_eq!(s2.set_name.as_deref(), Some("S"));
        assert_eq!(s3.after_set.as_deref(), Some("S"));
    }
}
