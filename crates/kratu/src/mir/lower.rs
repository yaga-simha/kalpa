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

use super::schema::cached_standard_host_schema;
use super::types::{
    AssignOp, BinOp, EnumVariantLookup, HostItemKind, HostTypeSchema, MirConst, MirEnumVariant,
    MirExpr, MirField, MirHelperFn, MirHostImport, MirLValue, MirModule, MirObserver,
    MirObserverKind, MirOncePhase, MirPattern, MirQueryAccess, MirQueryChain, MirQueryTerm,
    MirRelationTarget, MirResParam, MirScheduleEntry, MirSink, MirSpawn, MirSpawnComp, MirStmt,
    MirSystem, MirType, MirWhenCond, OptionMethodKind, UnaryOp, all_cov_with,
    reachable_match_arm_indices_with,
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
    let enum_defaults: Vec<(String, Vec<u8>)> = enums
        .iter()
        .filter_map(|(k, _)| {
            ctx.struct_defaults
                .get(*k)
                .map(|bytes| ((*k).clone(), bytes.clone()))
        })
        .collect();
    let mut extern_fns: Vec<_> = ctx.extern_fns.values().cloned().collect();
    extern_fns.sort_by(|a, b| a.path.cmp(&b.path));
    let mut resources = ctx.mir_resources();
    for r in &mut resources {
        if r.is_extern
            && let Some(hr) = ctx.schema.resources.iter().find(|hr| hr.name == r.name)
        {
            r.is_opaque = hr.is_opaque();
        }
    }
    let host_imports = collect_host_imports(ctx);
    let mut mir = MirModule {
        name: ctx.module_name.clone(),
        imports: ctx.imports.clone(),
        host_imports,
        structs: structs.into_iter().map(|(_, v)| v.clone()).collect(),
        enums: enums.into_iter().map(|(_, v)| v.clone()).collect(),
        enum_defaults,
        components: ctx.mir_components(),
        resources,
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
                when_cond: None,
                once_phase: None,
            });
        }
    }
    mir
}

/// Collects table-driven [`MirHostImport`] entries from `ctx.schema` (with [`standard_host_schema`]
/// fallback for empty paths in custom test schemas) for all `extern` items in the module.
fn collect_host_imports(ctx: &SemaCtx<'_>) -> Vec<MirHostImport> {
    let std_schema = cached_standard_host_schema();
    let mut seen: HashSet<(String, HostItemKind)> = HashSet::new();
    let mut out = Vec::new();

    let mut push_type = |name: &str,
                         kind_hint: HostItemKind,
                         slice: &[HostTypeSchema],
                         std_slice: &[HostTypeSchema]| {
        let primary = slice.iter().find(|t| t.name == name);
        let fallback = std_slice.iter().find(|t| t.name == name);
        let (kind, rust_import_path, rust_plugin_path, readonly) = match (primary, fallback) {
            (Some(p), Some(f)) => (
                if p.kind == HostItemKind::OpaqueResource {
                    p.kind
                } else if p.rust_import_path.is_empty() {
                    f.kind
                } else {
                    p.kind
                },
                if p.rust_import_path.is_empty() {
                    f.rust_import_path.clone()
                } else {
                    p.rust_import_path.clone()
                },
                p.rust_plugin_path
                    .clone()
                    .or_else(|| f.rust_plugin_path.clone()),
                p.readonly,
            ),
            (Some(p), None) => (
                p.kind,
                p.rust_import_path.clone(),
                p.rust_plugin_path.clone(),
                p.readonly,
            ),
            (None, Some(f)) => (
                f.kind,
                f.rust_import_path.clone(),
                f.rust_plugin_path.clone(),
                f.readonly,
            ),
            (None, None) => (kind_hint, String::new(), None, false),
        };
        if (rust_import_path.is_empty() && rust_plugin_path.is_none())
            || !seen.insert((name.to_owned(), kind))
        {
            return;
        }
        let is_sync_component =
            kind == HostItemKind::Component && !readonly && rust_plugin_path.is_some();
        out.push(MirHostImport {
            canonical_name: name.to_owned(),
            kind,
            rust_import_path,
            rust_plugin_path,
            is_sync_component,
        });
    };

    for n in &ctx.comp_order {
        if ctx.components.get(n).is_some_and(|c| c.is_extern) {
            push_type(
                n,
                HostItemKind::Component,
                &ctx.schema.components,
                &std_schema.components,
            );
        }
    }
    for n in &ctx.res_order {
        if ctx.resources.get(n).is_some_and(|r| r.is_extern) {
            push_type(
                n,
                HostItemKind::Resource,
                &ctx.schema.resources,
                &std_schema.resources,
            );
        }
    }
    for n in &ctx.event_order {
        if let Some(ev) = ctx.events.get(n)
            && ev.def.is_extern
        {
            let kind = if ev.def.is_entity_event {
                HostItemKind::EntityEvent
            } else {
                HostItemKind::Event
            };
            push_type(n, kind, &ctx.schema.events, &std_schema.events);
        }
    }
    for n in &ctx.msg_order {
        if ctx.messages.get(n).is_some_and(|m| m.is_extern) {
            push_type(
                n,
                HostItemKind::Message,
                &ctx.schema.messages,
                &std_schema.messages,
            );
        }
    }
    let mut extern_structs: Vec<&String> = ctx.extern_structs.iter().collect();
    extern_structs.sort();
    for n in extern_structs {
        push_type(
            n,
            HostItemKind::Struct,
            &ctx.schema.structs,
            &std_schema.structs,
        );
    }
    for sig in ctx.extern_fns.values() {
        if let Some(rpath) = sig
            .rust_import_path
            .as_ref()
            .filter(|s| !s.is_empty())
            .cloned()
            .or_else(|| {
                std_schema
                    .extern_fns
                    .iter()
                    .find(|f| f.path == sig.path)
                    .and_then(|f| f.rust_import_path.clone())
            })
            && seen.insert((sig.path.clone(), HostItemKind::ExternFn))
        {
            out.push(MirHostImport {
                canonical_name: sig.path.clone(),
                kind: HostItemKind::ExternFn,
                rust_import_path: rpath,
                rust_plugin_path: None,
                is_sync_component: false,
            });
        }
    }
    let mut extern_sets: Vec<&String> = ctx.extern_sets.iter().collect();
    extern_sets.sort();
    for name in extern_sets {
        let rpath = ctx
            .candidate_host_imports
            .get(name)
            .filter(|imp| imp.kind == HostItemKind::Set && !imp.rust_import_path.is_empty())
            .map(|imp| imp.rust_import_path.clone())
            .unwrap_or_else(|| name.clone());
        if seen.insert((name.clone(), HostItemKind::Set)) {
            out.push(MirHostImport {
                canonical_name: name.clone(),
                kind: HostItemKind::Set,
                rust_import_path: rpath,
                rust_plugin_path: None,
                is_sync_component: false,
            });
        }
    }
    out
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

/// Lexical binding inside `Lowerer::locals` (stack local or aliased/destructured query binding).
#[derive(Clone, Debug)]
enum LocalBinding {
    /// Standard stack variable or parameter with its resolved [`MirType`].
    Local(MirType),
    /// Unwrapped `?&T` / `?&mut T` alias from `if let Some(alias) = c.col` (or `= sh`).
    OptCol(ColRef),
    /// Destructured query column or message payload binding from `|(a, b)|`.
    QueryCol(ColRef),
    /// Destructured `Entity` binding from `|(e, ...)|`.
    QueryEntity(u32),
    /// Compile-time substituted `prefab` parameter expression.
    Subst(MirExpr),
}

/// Active query/message/FSM cursor scope during body lowering.
#[derive(Clone, Debug)]
struct LowerQueryScope {
    /// Reserved index in `Lowerer::queries`.
    query_idx: u32,
    /// `true` for `messages<M>()`.
    is_message: bool,
    /// Closure cursor parameter name (`"c"`), or `""` when destructured / `||`.
    cursor_name: String,
    /// Lexical `locals` frame depth of the closure (`let` bindings deeper than this shadow `cursor_name`).
    local_scope_depth: usize,
    /// `true` inside `fsm` transitions where `c.entity` is implicitly available.
    allow_implicit_entity: bool,
    /// Offset into `terms` for destructured tuple binding (`1` for `fsm` due to `__fsm_state`).
    term_offset: usize,
    /// Destructured tuple parameter names (`None` for `_`), if closure uses `|(a, b)|`.
    destructured: Option<Vec<Option<String>>>,
    /// Query terms exposed on `<cursor>.<binding>`.
    terms: Vec<MirQueryTerm>,
}

/// Stateful per-body lowerer shared by `fn`, `sys`, `fsm`, and `on`.
struct Lowerer<'a, 'b> {
    ctx: &'a SemaCtx<'b>,
    res_params: Vec<(String, MirResParam)>,
    queries: Vec<MirQueryChain>,
    query_scopes: Vec<LowerQueryScope>,
    /// Flat lexical scope stack `(scope_depth, name, binding)` avoiding per-block `HashMap` allocs.
    locals: Vec<(usize, String, LocalBinding)>,
    scope_depth: usize,
    event_payload: Option<(String, MirType)>,
    event_target: Option<String>,
    temp_counter: u32,
    /// `true` inside `spawn_batch` / `.spawn(|c| ...)`, scoping temp bindings inside `IfExpr`.
    in_spawn_loop: bool,
    /// Active prefab expansion stack guarding against malformed cyclic MIR expansion.
    prefab_stack: Vec<String>,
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
            locals: Vec::with_capacity(16),
            scope_depth: 0,
            event_payload,
            event_target,
            temp_counter: 0,
            in_spawn_loop: false,
            prefab_stack: Vec::new(),
        }
    }

    /// Allocates a unique `__kratu_tmp_N` local name for vector splat/sub-vector reuse.
    fn fresh_temp(&mut self) -> String {
        self.temp_counter += 1;
        format!("__kratu_tmp_{}", self.temp_counter)
    }

    /// Inserts a local or optional-column alias into the innermost lexical scope.
    fn bind_local(&mut self, name: String, binding: LocalBinding) {
        self.locals.push((self.scope_depth, name, binding));
    }

    /// Resolves `name` from innermost to outermost lexical scope.
    fn lookup_local(&self, name: &str) -> Option<&LocalBinding> {
        self.locals
            .iter()
            .rev()
            .find(|(_, n, _)| n == name)
            .map(|(_, _, b)| b)
    }

    /// Resolves `name` from innermost to outermost lexical scope along with its frame depth.
    fn lookup_local_with_depth(&self, name: &str) -> Option<(usize, &LocalBinding)> {
        self.locals
            .iter()
            .rev()
            .find(|(_, n, _)| n == name)
            .map(|(d, _, b)| (*d, b))
    }

    /// Returns `true` when `name` refers to an active query cursor not shadowed by an inner `let`.
    fn is_active_cursor_name(&self, name: &str) -> bool {
        let Some(qs) = self
            .query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == name)
        else {
            return false;
        };
        !self
            .lookup_local_with_depth(name)
            .is_some_and(|(vdepth, _)| vdepth > qs.local_scope_depth)
    }

    /// Runs `f` inside a fresh lexical scope frame.
    fn with_local_scope<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let mark = self.locals.len();
        self.scope_depth += 1;
        let res = f(self);
        self.scope_depth -= 1;
        self.locals.truncate(mark);
        res
    }

    /// Pushes `scope` and a fresh lexical frame for `f`, binding any destructured query terms.
    fn with_query_scope<R>(
        &mut self,
        mut scope: LowerQueryScope,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let destructured = scope.destructured.take();
        let term_offset = scope.term_offset;
        let query_idx = scope.query_idx;
        let is_message = scope.is_message;
        self.with_local_scope(|this| {
            scope.local_scope_depth = this.scope_depth;
            if let Some(names) = destructured {
                for (i, opt_name) in names.into_iter().enumerate() {
                    let Some(name) = opt_name else { continue };
                    let Some(term) = scope.terms.get(term_offset + i) else {
                        continue;
                    };
                    if is_message {
                        this.bind_local(
                            name,
                            LocalBinding::QueryCol(ColRef {
                                query_idx,
                                term_idx: 0,
                                col_idx: 0,
                                is_opt: false,
                                sparse: false,
                                ty: term.ty.clone(),
                            }),
                        );
                    } else if term.access == MirQueryAccess::Entity {
                        this.bind_local(name, LocalBinding::QueryEntity(query_idx));
                    } else {
                        this.bind_local(
                            name,
                            LocalBinding::QueryCol(ColRef::from_term(query_idx, term)),
                        );
                    }
                }
            }
            this.query_scopes.push(scope);
            let res = f(this);
            this.query_scopes.pop();
            res
        })
    }

    /// Reads the precomputed [`MirType`] for `node` from `SemaCtx::expr_types`.
    fn expr_type(&self, node: &SyntaxNode) -> MirType {
        self.expr_type_ref(node).clone()
    }

    /// Borrows the precomputed [`MirType`] for `node` from `SemaCtx::expr_types` with zero cloning.
    fn expr_type_ref(&self, node: &SyntaxNode) -> &'a MirType {
        static UNIT_TY: MirType = MirType::Unit;
        self.ctx.expr_types.get(&key_of(node)).unwrap_or(&UNIT_TY)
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
                let ty = if rp.is_opaque {
                    MirType::OpaqueResource(rp.res_name.clone())
                } else {
                    MirType::Struct {
                        name: rp.res_name.clone(),
                        size: rp.size,
                        align: rp.align,
                        fields: rp.fields.clone(),
                    }
                };
                (idx as u32, ty)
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
        let qs = self
            .query_scopes
            .iter()
            .rev()
            .find(|q| q.cursor_name == cursor)?;
        if self
            .lookup_local_with_depth(&cursor)
            .is_some_and(|(vdepth, _)| vdepth > qs.local_scope_depth)
        {
            return None;
        }
        Some(qs)
    }

    // ------------------------------------------------------------------------
    // Blocks & Statements
    // ------------------------------------------------------------------------

    /// Lowers a `Block` as pure statements (converting any trailing `QueryExpr`/`IfExpr`/`MatchExpr` to a statement).
    fn lower_block_stmts(&mut self, blk: &SyntaxNode) -> Vec<MirStmt> {
        let (mut stmts, tail) = self.lower_block(blk);
        if let Some(t) = tail {
            let lookup = SemaEnumLookup(self.ctx);
            if !matches!(
                t,
                MirExpr::QueryExpr(_) | MirExpr::IfExpr { .. } | MirExpr::MatchExpr { .. }
            ) && expr_diverges(&t, &lookup)
            {
                emit_discard_expr(t, &mut stmts);
            } else {
                push_tail_expr_as_stmt(t, &mut stmts);
            }
        }
        stmts
    }

    /// Lowers a `Block` into `(preceding_stmts, optional_tail_expr)`.
    fn lower_block(&mut self, blk: &SyntaxNode) -> (Vec<MirStmt>, Option<MirExpr>) {
        let children: Vec<SyntaxNode> = blk.children().collect();
        self.lower_block_range(blk, &children, 0)
    }

    fn lower_block_range(
        &mut self,
        blk: &SyntaxNode,
        children: &[SyntaxNode],
        start_idx: usize,
    ) -> (Vec<MirStmt>, Option<MirExpr>) {
        self.with_local_scope(|this| {
            let mut stmts = Vec::new();
            let mut tail = None;
            let mut i = start_idx;
            while i < children.len() {
                let ch = &children[i];
                if ch.kind() == SyntaxKind::LetStmt
                    && let Some(alias) = this.ctx.query_opt_aliases.get(&key_of(ch)).cloned()
                    && let Some(ExprRef::Node(cn)) = nth_expr_child(ch, 0)
                    && let Some(col) = this.resolve_opt_col_meta(&unwrap_parens_node(cn))
                {
                    let else_blk = if has_token(ch, SyntaxKind::KwElse) {
                        ch.children_with_tokens()
                            .skip_while(|el| el.kind() != SyntaxKind::KwElse)
                            .find_map(|el| el.into_node().filter(|n| n.kind() == SyntaxKind::Block))
                    } else {
                        None
                    };
                    let else_body = else_blk.map_or_else(Vec::new, |b| this.lower_block_stmts(&b));
                    let (cond, binding) = if alias == "__none__" {
                        (
                            MirExpr::Unary {
                                op: UnaryOp::Not,
                                expr: Box::new(col.is_some_expr()),
                                ty: MirType::Bool,
                            },
                            None,
                        )
                    } else {
                        let b =
                            (alias != "_").then_some((alias, LocalBinding::OptCol(col.clone())));
                        (col.is_some_expr(), b)
                    };
                    let (mut then_body, then_val) = this.with_local_scope(|this| {
                        if let Some((name, b)) = binding {
                            this.bind_local(name, b);
                        }
                        this.lower_block_range(blk, children, i + 1)
                    });
                    if let Some(tv) = then_val {
                        let tv_ty = tv.ty();
                        if tv_ty != MirType::Unit {
                            tail = Some(MirExpr::IfExpr {
                                cond: Box::new(cond),
                                then_body,
                                then_val: Some(Box::new(tv)),
                                else_body,
                                else_val: None,
                                ty: tv_ty,
                            });
                            return (stmts, tail);
                        }
                        push_tail_expr_as_stmt(tv, &mut then_body);
                    }
                    stmts.push(MirStmt::If {
                        cond,
                        then_body,
                        else_body,
                    });
                    return (stmts, None);
                }
                if i + 1 == children.len() && is_expr_kind(ch.kind()) {
                    tail = Some(this.lower_expr_node(ch, &mut stmts));
                } else {
                    this.lower_stmt(ch, &mut stmts);
                }
                i += 1;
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
                let mut comps = Vec::new();
                let mut observers = Vec::new();
                for ce in children_of(stmt, SyntaxKind::CompInitEntry) {
                    if let Some(obs_idx) = self.lower_obs_attr(&ce) {
                        observers.push(obs_idx);
                    } else if let Some(sc) = self.lower_comp_init(&ce, out) {
                        comps.push(sc);
                    }
                }
                out.push(MirStmt::Insert {
                    entity,
                    comps,
                    observers,
                });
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
                let loop_ty = start.ty();
                let body = self.with_local_scope(|this| {
                    this.bind_local(var.clone(), LocalBinding::Local(loop_ty));
                    first_child(stmt, SyntaxKind::Block)
                        .map_or_else(Vec::new, |b| this.lower_block_stmts(&b))
                });
                out.push(MirStmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    static_trip_count: self
                        .ctx
                        .static_for_trips
                        .get(&crate::syntax::SyntaxNodePtr::new(stmt))
                        .copied(),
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

    /// Lowers `let [mut] name = expr;` or `let <Pat> = expr [else Block];`.
    fn lower_let_stmt(&mut self, stmt: &SyntaxNode, out: &mut Vec<MirStmt>) {
        let mutable = has_token(stmt, SyntaxKind::KwMut);
        let pat_node = first_child(stmt, SyntaxKind::Pattern);
        let else_blk = if has_token(stmt, SyntaxKind::KwElse) {
            stmt.children_with_tokens()
                .skip_while(|el| el.kind() != SyntaxKind::KwElse)
                .find_map(|el| el.into_node().filter(|n| n.kind() == SyntaxKind::Block))
        } else {
            None
        };
        let Some(ex) = nth_expr_child(stmt, 0) else {
            return;
        };
        let mut expr = self.lower_expr_ref(&ex, out);
        let ty = self
            .ctx
            .expr_types
            .get(&key_of(stmt))
            .cloned()
            .unwrap_or_else(|| expr.ty());

        if pat_node.is_none() && else_blk.is_none() {
            let name = non_trivia_tokens(stmt)
                .skip(1)
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map_or_else(String::new, |t| t.text().to_owned());
            if let MirExpr::QueryExpr(ref mut q) = expr {
                q.bind_result = Some(name.clone());
                if let Some(slot) = self.queries.get_mut(q.query_idx as usize) {
                    *slot = (**q).clone();
                }
            }
            self.bind_local(name.clone(), LocalBinding::Local(ty.clone()));
            out.push(MirStmt::Let {
                name,
                ty,
                mutable,
                expr,
            });
            return;
        }

        // Lower diverging `else` block BEFORE binding pattern variables.
        let else_body = else_blk.map(|b| self.lower_block_stmts(&b));
        let pat = if let Some(pn) = pat_node {
            self.lower_pattern(&pn, &ty)
        } else {
            let name = non_trivia_tokens(stmt)
                .skip(1)
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map_or_else(String::new, |t| t.text().to_owned());
            if name != "_" && !name.is_empty() {
                self.bind_local(name.clone(), LocalBinding::Local(ty.clone()));
                MirPattern::Binding(name)
            } else {
                MirPattern::Wildcard
            }
        };
        out.push(MirStmt::LetPat {
            pat,
            ty,
            mutable,
            expr,
            else_body,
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
                && path_text(&p) == "stop_propagation"
            {
                out.push(MirStmt::StopPropagation);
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
        let lookup = SemaEnumLookup(self.ctx);
        if !matches!(
            e,
            MirExpr::QueryExpr(_) | MirExpr::IfExpr { .. } | MirExpr::MatchExpr { .. }
        ) && expr_diverges(&e, &lookup)
        {
            emit_discard_expr(e, out);
        } else {
            push_tail_expr_as_stmt(e, out);
        }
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
                let scrutinee_ty = match cond_ref.as_ref() {
                    Some(ExprRef::Node(n)) => self
                        .ctx
                        .expr_types
                        .get(&key_of(n))
                        .cloned()
                        .unwrap_or_else(|| scrutinee.ty()),
                    _ => scrutinee.ty(),
                };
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
        let scrut_ref = expr_children(me)
            .into_iter()
            .find(|e| !matches!(e, ExprRef::Node(n) if n.kind() == SyntaxKind::Block));
        let scrutinee = scrut_ref
            .as_ref()
            .map_or(MirExpr::Literal(MirConst::Unit), |e| {
                self.lower_expr_ref(e, out)
            });
        let scrutinee_ty = match scrut_ref.as_ref() {
            Some(ExprRef::Node(n)) => self
                .ctx
                .expr_types
                .get(&key_of(n))
                .cloned()
                .unwrap_or_else(|| scrutinee.ty()),
            _ => scrutinee.ty(),
        };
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

    /// Lowers a `Pattern` node and binds pattern variables into the current scope.
    fn lower_pattern(&mut self, pat: &SyntaxNode, scrut_ty: &MirType) -> MirPattern {
        if let Some(tp) = first_child(pat, SyntaxKind::TuplePat) {
            let sub_pats = children_of(&tp, SyntaxKind::Pattern);
            let has_comma = has_token(&tp, SyntaxKind::Comma);
            if sub_pats.len() == 1 && !has_comma {
                return self.lower_pattern(&sub_pats[0], scrut_ty);
            }
            let elem_tys = match scrut_ty {
                MirType::Tuple(ts) => ts.as_slice(),
                _ => &[],
            };
            let elems = sub_pats
                .iter()
                .enumerate()
                .map(|(i, sub)| {
                    let sub_ty = elem_tys.get(i).cloned().unwrap_or(MirType::Unit);
                    self.lower_pattern(sub, &sub_ty)
                })
                .collect();
            return MirPattern::Tuple(elems);
        }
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
            "" | "_" => MirPattern::Wildcard,
            "None" => MirPattern::None,
            _ => {
                if let Some((ename, vname)) = txt.split_once("::") {
                    return match scrut_ty {
                        MirType::Enum { name, variants } if name == ename => variants
                            .iter()
                            .find(|(vn, _)| vn == vname)
                            .map_or(MirPattern::Wildcard, |(_, d)| MirPattern::EnumVariant(*d)),
                        MirType::Struct { name, .. } if name == ename => self
                            .ctx
                            .fsms
                            .get(name)
                            .and_then(|f| f.variants.iter().find(|(vn, _)| vn == vname))
                            .map_or(MirPattern::Wildcard, |(_, d)| MirPattern::EnumVariant(*d)),
                        MirType::TaggedEnum { name, variants, .. } if name == ename => {
                            if let Some(var) = variants.iter().find(|v| v.name == vname) {
                                let mut bindings = Vec::new();
                                if let Some(fpl) = first_child(pat, SyntaxKind::FieldPatList) {
                                    for fp in children_of(&fpl, SyntaxKind::FieldPat) {
                                        let ftoks = tokens_non_trivia(&fp);
                                        let Some(fname) = ftoks.first().map(|t| t.text()) else {
                                            continue;
                                        };
                                        let Some(field) = var
                                            .fields
                                            .iter()
                                            .find(|f| !f.is_padding && f.name == fname)
                                        else {
                                            continue;
                                        };
                                        let bname = if let Some(sub) =
                                            first_child(&fp, SyntaxKind::Pattern)
                                        {
                                            if sub.text().to_string().trim() == "_" {
                                                "_".to_owned()
                                            } else {
                                                direct_pat_binding(&sub)
                                                    .unwrap_or_else(|| fname.to_owned())
                                            }
                                        } else {
                                            fname.to_owned()
                                        };
                                        if bname != "_" {
                                            self.bind_local(
                                                bname.clone(),
                                                LocalBinding::Local(field.ty.clone()),
                                            );
                                        }
                                        bindings.push((
                                            fname.to_owned(),
                                            bname,
                                            field.offset,
                                            field.ty.clone(),
                                        ));
                                    }
                                }
                                MirPattern::VariantStruct {
                                    discriminant: var.discriminant,
                                    bindings,
                                }
                            } else {
                                MirPattern::Wildcard
                            }
                        }
                        _ => MirPattern::Wildcard,
                    };
                }
                self.bind_local(txt.clone(), LocalBinding::Local(scrut_ty.clone()));
                MirPattern::Binding(txt)
            }
        }
    }

    // ------------------------------------------------------------------------
    // Spawn & Component Initializer Lowering
    // ------------------------------------------------------------------------

    /// Extracts the module-local template observer index from an `observe(handler)` entry.
    fn lower_obs_attr(&self, ce: &SyntaxNode) -> Option<u32> {
        let p = first_child(ce, SyntaxKind::Path)?;
        if path_text(&p) != "observe" {
            return None;
        }
        let al = first_child(ce, SyntaxKind::ArgList)?;
        let arg = expr_children(&al).into_iter().next()?;
        let ExprRef::Node(hnode) = arg else {
            return None;
        };
        let hname = path_text(&hnode);
        self.ctx.obs_templates.get(&hname).map(|(idx, _, _)| *idx)
    }

    /// Recursively lowers a `spawn { ... children [...] }` body into a [`MirSpawn`] tree,
    /// expanding compile-time `..Prefab(args...)` spreads and merging component/field overrides.
    fn lower_spawn_body(&mut self, sb: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirSpawn {
        let mut comps: Vec<MirSpawnComp> = Vec::new();
        let mut observers: Vec<u32> = Vec::new();
        let mut children: Vec<MirSpawn> = Vec::new();
        self.lower_spawn_body_into(sb, &mut comps, &mut observers, &mut children, out, false);
        MirSpawn {
            comps,
            observers,
            children,
            temp_slot: None,
        }
    }

    /// Lowers a `SpawnBody` directly into `comps`, `observers`, and `children`, enabling sequential
    /// sparse-array merging across sibling `..Prefab()` spreads and nested compositions when `merge`
    /// is `true` (or when `sb` contains a spread).
    fn lower_spawn_body_into(
        &mut self,
        sb: &SyntaxNode,
        comps: &mut Vec<MirSpawnComp>,
        observers: &mut Vec<u32>,
        children: &mut Vec<MirSpawn>,
        out: &mut Vec<MirStmt>,
        merge: bool,
    ) {
        let has_spread = merge || sb.children().any(|c| c.kind() == SyntaxKind::PrefabSpread);
        for ch in sb.children() {
            match ch.kind() {
                SyntaxKind::PrefabSpread => {
                    self.expand_prefab_spread(&ch, comps, observers, children, out);
                }
                SyntaxKind::CompInitEntry => {
                    if let Some(obs_idx) = self.lower_obs_attr(&ch) {
                        observers.push(obs_idx);
                    } else if has_spread {
                        self.merge_comp_init(&ch, comps, out);
                    } else if let Some(sc) = self.lower_comp_init(&ch, out) {
                        comps.push(sc);
                    }
                }
                SyntaxKind::ChildrenBlock => {
                    for csb in children_of(&ch, SyntaxKind::SpawnBody) {
                        children.push(self.lower_spawn_body(&csb, out));
                    }
                }
                _ => {}
            }
        }
    }

    /// Expands `..Prefab(args...)` hygienically at compile time into `comps`, `observers`, and `children`.
    fn expand_prefab_spread(
        &mut self,
        sp: &SyntaxNode,
        comps: &mut Vec<MirSpawnComp>,
        observers: &mut Vec<u32>,
        children: &mut Vec<MirSpawn>,
        out: &mut Vec<MirStmt>,
    ) {
        let Some(p) = first_child(sp, SyntaxKind::Path) else {
            return;
        };
        let name = path_text(&p);
        if self.prefab_stack.contains(&name) {
            return;
        }
        let Some(pinfo) = self.ctx.prefabs.get(&name).cloned() else {
            return;
        };
        let arg_exprs = first_child(sp, SyntaxKind::ArgList)
            .map(|al| expr_children(&al))
            .unwrap_or_default();
        let mut param_bindings = Vec::with_capacity(pinfo.params.len());
        for ((pname, _, _), arg_ref) in pinfo.params.iter().zip(arg_exprs.iter()) {
            let binding_expr = if self.in_spawn_loop {
                self.lower_spawn_expr(arg_ref, out)
            } else {
                let arg_val = self.lower_expr_ref(arg_ref, out);
                self.ensure_reusable(&arg_val, false, out)
            };
            param_bindings.push((0usize, pname.clone(), LocalBinding::Subst(binding_expr)));
        }

        self.prefab_stack.push(name);
        let saved_locals = std::mem::replace(&mut self.locals, param_bindings);
        let saved_scope_depth = std::mem::replace(&mut self.scope_depth, 0);
        let saved_query_scopes = std::mem::take(&mut self.query_scopes);
        let saved_res_params = std::mem::take(&mut self.res_params);
        let saved_ev_payload = self.event_payload.take();
        let saved_ev_target = self.event_target.take();

        if let Some(ref psb) = pinfo.spawn_body {
            self.lower_spawn_body_into(psb, comps, observers, children, out, true);
        }

        self.locals = saved_locals;
        self.scope_depth = saved_scope_depth;
        self.query_scopes = saved_query_scopes;
        self.res_params = saved_res_params;
        self.event_payload = saved_ev_payload;
        self.event_target = saved_ev_target;
        self.prefab_stack.pop();
    }

    /// Lowers a `CompInitEntry` and merges it into `comps`, preserving prior lanes on sparse-array overrides.
    fn merge_comp_init(
        &mut self,
        ce: &SyntaxNode,
        comps: &mut Vec<MirSpawnComp>,
        out: &mut Vec<MirStmt>,
    ) {
        let Some(p) = first_child(ce, SyntaxKind::Path) else {
            return;
        };
        let path = path_text(&p);
        if first_child(ce, SyntaxKind::ArgList).is_none()
            && !(path.contains("::")
                && path
                    .split_once("::")
                    .is_some_and(|(fsm, _)| self.ctx.fsms.contains_key(fsm)))
            && let Some(cinfo) = self.ctx.components.get(&path)
            && let Some(existing_idx) = comps.iter().position(|c| c.comp_name == path)
        {
            if cinfo.size == 0 {
                return;
            }
            if let Some(fil) = first_child(ce, SyntaxKind::FieldInitList) {
                for fi in children_of(&fil, SyntaxKind::FieldInit) {
                    let Some(fname) = first_ident(&fi) else {
                        continue;
                    };
                    let Some(f) = cinfo
                        .fields
                        .iter()
                        .find(|f| !f.is_padding && f.name == fname)
                    else {
                        continue;
                    };
                    let offset = f.offset;
                    let fty = f.ty.clone();
                    let rhs_opt = expr_children(&fi).into_iter().next();
                    if let Some(ExprRef::Node(ref arr_node)) = rhs_opt
                        && arr_node.kind() == SyntaxKind::ArrayExpr
                        && (has_token(arr_node, SyntaxKind::DotDot)
                            || !children_of(arr_node, SyntaxKind::ArrayIndexInit).is_empty())
                        && let Some(write_pos) = comps[existing_idx]
                            .field_writes
                            .iter()
                            .position(|(o, _)| *o == offset)
                    {
                        let existing_expr = comps[existing_idx].field_writes[write_pos].1.clone();
                        let (elem_ty, len) = match &fty {
                            MirType::Array(e, n) => ((**e).clone(), *n),
                            _ => (MirType::Unit, 0),
                        };
                        let inits = children_of(arr_node, SyntaxKind::ArrayIndexInit);
                        let mut sparse_entries = Vec::with_capacity(inits.len());
                        for init in &inits {
                            let Some(MirConst::U32(idx)) = self.ctx.expr_consts.get(&key_of(init))
                            else {
                                continue;
                            };
                            if let Some(val_ref) = nth_expr_child(init, 1) {
                                let val_expr = self.lower_spawn_expr(&val_ref, out);
                                sparse_entries.push((*idx, val_expr));
                            }
                        }
                        let merged = self.merge_sparse_array_override(
                            existing_expr,
                            elem_ty,
                            len,
                            sparse_entries,
                            out,
                        );
                        comps[existing_idx].field_writes[write_pos].1 = merged;
                        continue;
                    }
                    let expr = match rhs_opt {
                        Some(ex) => self.lower_spawn_expr(&ex, out),
                        None => self.resolve_shorthand_field_expr(&fname, &fty, out),
                    };
                    if let Some(slot) = comps[existing_idx]
                        .field_writes
                        .iter_mut()
                        .find(|(o, _)| *o == offset)
                    {
                        slot.1 = expr;
                    } else {
                        comps[existing_idx].field_writes.push((offset, expr));
                    }
                }
            }
            return;
        }
        if let Some(sc) = self.lower_comp_init(ce, out) {
            merge_spawn_comp(comps, sc);
        }
    }

    /// Applies sparse-array `[idx: val, ..]` overrides onto an existing array `MirExpr` without clobbering unspecified lanes.
    fn merge_sparse_array_override(
        &mut self,
        existing_expr: MirExpr,
        elem_ty: MirType,
        len: u32,
        sparse_entries: Vec<(u32, MirExpr)>,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        if sparse_entries.is_empty() {
            return existing_expr;
        }
        if let MirExpr::ConstructArray {
            elem_ty: existing_elem_ty,
            mut elems,
            repeat,
        } = existing_expr
        {
            match repeat {
                Some(rep) if rep <= 16 => {
                    let fill = elems.first().cloned().unwrap_or_else(|| {
                        MirExpr::from(&self.ctx.default_const_val_for_type(&existing_elem_ty))
                    });
                    let mut full = vec![fill; rep as usize];
                    for (idx, val) in sparse_entries {
                        if let Some(slot) = full.get_mut(idx as usize) {
                            *slot = val;
                        }
                    }
                    return MirExpr::ConstructArray {
                        elem_ty: existing_elem_ty,
                        elems: full,
                        repeat: None,
                    };
                }
                None => {
                    for (idx, val) in sparse_entries {
                        if let Some(slot) = elems.get_mut(idx as usize) {
                            *slot = val;
                        }
                    }
                    return MirExpr::ConstructArray {
                        elem_ty: existing_elem_ty,
                        elems,
                        repeat: None,
                    };
                }
                Some(_) => {
                    let rebuilt = MirExpr::ConstructArray {
                        elem_ty: existing_elem_ty,
                        elems,
                        repeat,
                    };
                    return self.emit_sparse_override_temp(
                        rebuilt,
                        elem_ty,
                        len,
                        sparse_entries,
                        out,
                    );
                }
            }
        }
        self.emit_sparse_override_temp(existing_expr, elem_ty, len, sparse_entries, out)
    }

    /// Spills an existing array expression into a mutable temp and assigns overridden sparse indices.
    fn emit_sparse_override_temp(
        &mut self,
        existing_expr: MirExpr,
        elem_ty: MirType,
        len: u32,
        sparse_entries: Vec<(u32, MirExpr)>,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        let tmp = self.fresh_temp();
        let arr_ty = MirType::Array(Box::new(elem_ty.clone()), len);
        let elem_size = elem_ty.size();
        let mut stmts = Vec::with_capacity(1 + sparse_entries.len());
        stmts.push(MirStmt::Let {
            name: tmp.clone(),
            ty: arr_ty.clone(),
            mutable: true,
            expr: existing_expr,
        });
        for (idx, val) in sparse_entries {
            stmts.push(MirStmt::Assign {
                target: MirLValue::Index {
                    base: Box::new(MirLValue::Local {
                        name: tmp.clone(),
                        ty: arr_ty.clone(),
                    }),
                    index: Box::new(MirExpr::Literal(MirConst::U32(idx))),
                    elem_size,
                    len,
                    elem_ty: elem_ty.clone(),
                },
                op: AssignOp::Assign,
                expr: val,
            });
        }
        let local_ref = MirExpr::Local {
            name: tmp,
            ty: arr_ty,
        };
        if self.in_spawn_loop {
            wrap_stmts_in_if_expr(stmts, local_ref)
        } else {
            out.extend(stmts);
            local_ref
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
        {
            if let MirType::TaggedEnum {
                size,
                align,
                variants,
                ..
            } = &fsm.enum_ty
                && let Some(var) = variants.iter().find(|v| v.name == var_name)
            {
                let default_bytes = tagged_variant_default_bytes(self.ctx, fsm_name, *size, var);
                let field_writes = first_child(ce, SyntaxKind::FieldInitList)
                    .map(|fil| self.lower_field_writes(&fil, &var.fields, out))
                    .unwrap_or_default();
                return Some(MirSpawnComp {
                    comp_name: fsm_name.to_owned(),
                    is_extern: false,
                    size: *size,
                    align: *align,
                    default_bytes: default_bytes.clone(),
                    field_writes: vec![(
                        0,
                        MirExpr::TaggedEnumLit {
                            ty: fsm.enum_ty.clone(),
                            variant: var.name.clone(),
                            discriminant: var.discriminant,
                            size: *size,
                            default_bytes,
                            field_writes,
                        },
                    )],
                });
            }
            if let Some((_, d)) = fsm.variants.iter().find(|(v, _)| v == var_name) {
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
                let offset = f.offset;
                let fty = f.ty.clone();
                let expr = expr_children(fi)
                    .first()
                    .map(|ex| self.lower_spawn_expr(ex, out))
                    .unwrap_or_else(|| self.resolve_shorthand_field_expr(&fname, &fty, out));
                Some((offset, expr))
            })
            .collect()
    }

    /// Resolves a shorthand field initializer (`Transform { translation }`) against locals,
    /// substituted prefab params, constants, observer bindings, and resources.
    fn resolve_shorthand_field_expr(
        &mut self,
        txt: &str,
        ty: &MirType,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        if self.in_spawn_loop {
            let mut tmp = Vec::new();
            let e = self.resolve_shorthand_ident(txt, ty, &mut tmp);
            wrap_stmts_in_if_expr(tmp, e)
        } else {
            self.resolve_shorthand_ident(txt, ty, out)
        }
    }

    fn resolve_shorthand_ident(
        &mut self,
        txt: &str,
        ty: &MirType,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        if !self.is_active_cursor_name(txt)
            && let Some(binding) = self.lookup_local(txt)
        {
            return match binding {
                LocalBinding::Local(t) => MirExpr::Local {
                    name: txt.to_owned(),
                    ty: t.clone(),
                },
                LocalBinding::OptCol(col) | LocalBinding::QueryCol(col) => col.clone().into_read(),
                LocalBinding::QueryEntity(qidx) => MirExpr::QueryEntity(*qidx),
                LocalBinding::Subst(expr) => expr.clone(),
            };
        }
        if let Some((_, cval, _)) = self.ctx.const_vals.get(txt) {
            if let ConstVal::SparseArray {
                elem_ty,
                len,
                default,
                entries,
            } = cval
            {
                let (elem_ty, len, default_expr) =
                    (elem_ty.clone(), *len, MirExpr::from(default.as_ref()));
                let mir_entries = entries
                    .iter()
                    .map(|(idx, v)| (*idx, MirExpr::from(v)))
                    .collect();
                return self.emit_sparse_array_stmts(elem_ty, len, default_expr, mir_entries, out);
            }
            return MirExpr::from(cval);
        }
        if let Some((ev_name, ev_ty)) = &self.event_payload
            && ev_name == txt
        {
            return MirExpr::EventPayload(ev_ty.clone());
        }
        if self.event_target.as_deref() == Some(txt) {
            return MirExpr::EventTarget;
        }
        if let Some((res_idx, rty)) = self.find_res_param(txt) {
            return MirExpr::ResRead { res_idx, ty: rty };
        }
        MirExpr::Local {
            name: txt.to_owned(),
            ty: ty.clone(),
        }
    }

    /// Lowers an assignment target (`OptCol`, `&mut Res`, `Local`, `c.col`, `v.x` swizzle, field, or array index).
    fn lower_lvalue(&mut self, ex: &ExprRef, out: &mut Vec<MirStmt>) -> MirLValue {
        let ExprRef::Node(node) = ex else {
            return dummy_lvalue(MirType::Unit);
        };
        match node.kind() {
            SyntaxKind::Path => {
                let name = path_text(node);
                if !self.is_active_cursor_name(&name)
                    && let Some(binding) = self.lookup_local(&name)
                {
                    return match binding {
                        LocalBinding::OptCol(col) | LocalBinding::QueryCol(col) => {
                            col.clone().into_lvalue()
                        }
                        LocalBinding::Local(_)
                        | LocalBinding::QueryEntity(_)
                        | LocalBinding::Subst(_) => MirLValue::Local {
                            name,
                            ty: self.expr_type(node),
                        },
                    };
                }
                if let Some((res_idx, rty)) = self.find_res_param(&name) {
                    return MirLValue::Res { res_idx, ty: rty };
                }
                MirLValue::Local {
                    name,
                    ty: self.expr_type(node),
                }
            }
            SyntaxKind::FieldExpr => {
                let Some(base) = nth_expr_child(node, 0) else {
                    return dummy_lvalue(self.expr_type(node));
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
                let base_ty_ref = match &base_lv {
                    MirLValue::Local { ty, .. }
                    | MirLValue::QueryCol { ty, .. }
                    | MirLValue::Res { ty, .. }
                    | MirLValue::Field { ty, .. } => ty,
                    MirLValue::Index { elem_ty, .. } => elem_ty,
                };
                let offset = struct_field_offset(base_ty_ref, &fname);
                MirLValue::Field {
                    base: Box::new(base_lv),
                    offset,
                    ty: self.expr_type(node),
                }
            }
            SyntaxKind::IndexExpr => {
                let ty = self.expr_type(node);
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
            _ => dummy_lvalue(self.expr_type(node)),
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
        let ty = self.expr_type_ref(node);
        match node.kind() {
            SyntaxKind::ParenExpr | SyntaxKind::RefExpr => {
                self.lower_first_expr(node, MirConst::Unit, out)
            }
            SyntaxKind::TupleExpr => {
                let mut elems: Vec<MirExpr> = expr_children_iter(node)
                    .map(|e| self.lower_expr_ref(&e, out))
                    .collect();
                if elems.len() == 1 && !has_token(node, SyntaxKind::Comma) {
                    return elems.pop().unwrap_or(MirExpr::Literal(MirConst::Unit));
                }
                MirExpr::ConstructTuple {
                    elems,
                    ty: ty.clone(),
                }
            }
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
                        ty: ty.clone(),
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
                    ty: ty.clone(),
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
                    ty: ty.clone(),
                }
            }
            SyntaxKind::CastExpr => {
                let expr = self.lower_first_expr(node, MirConst::Unit, out);
                let from = expr.ty();
                MirExpr::Cast {
                    expr: Box::new(expr),
                    from,
                    to: ty.clone(),
                }
            }
            SyntaxKind::ArrayExpr => {
                let inits = children_of(node, SyntaxKind::ArrayIndexInit);
                if has_token(node, SyntaxKind::DotDot) || !inits.is_empty() {
                    let (elem_ty, len) = match ty {
                        MirType::Array(e, n) => ((**e).clone(), *n),
                        _ => (MirType::Unit, 0),
                    };
                    let default_expr =
                        MirExpr::from(&self.ctx.default_const_val_for_type(&elem_ty));
                    let mut entries = Vec::with_capacity(inits.len());
                    for init in &inits {
                        let Some(MirConst::U32(idx)) = self.ctx.expr_consts.get(&key_of(init))
                        else {
                            continue;
                        };
                        if let Some(val_ref) = nth_expr_child(init, 1) {
                            let val_expr = self.lower_expr_ref(&val_ref, out);
                            entries.push((*idx, val_expr));
                        }
                    }
                    self.emit_sparse_array_stmts(elem_ty, len, default_expr, entries, out)
                } else if has_token(node, SyntaxKind::Semi)
                    && let Some(first) = nth_expr_child(node, 0)
                {
                    let (elem_ty, count) = match ty {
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
                    let elem_ty = match ty {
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
                let (elem_size, len, elem_ty) = array_elem_meta(base.ty(), ty.clone());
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
                if let MirType::TaggedEnum {
                    name: ename,
                    size,
                    variants,
                    ..
                } = ty
                    && let Some((_, vn)) = name.split_once("::")
                    && let Some(var) = variants.iter().find(|v| v.name == vn)
                {
                    let default_bytes = tagged_variant_default_bytes(self.ctx, ename, *size, var);
                    let field_writes = first_child(node, SyntaxKind::FieldInitList)
                        .map(|fil| self.lower_field_writes(&fil, &var.fields, out))
                        .unwrap_or_default();
                    return MirExpr::TaggedEnumLit {
                        ty: ty.clone(),
                        variant: var.name.clone(),
                        discriminant: var.discriminant,
                        size: *size,
                        default_bytes,
                        field_writes,
                    };
                }
                let (default_bytes, fields_ref): (Vec<u8>, &[MirField]) =
                    if let Some(ev) = self.ctx.events.get(&name) {
                        (ev.def.default_bytes.clone(), &ev.def.fields)
                    } else if let Some(msg) = self.ctx.messages.get(&name) {
                        (msg.default_bytes.clone(), &msg.fields)
                    } else {
                        let db = self
                            .ctx
                            .struct_defaults
                            .get(&name)
                            .cloned()
                            .unwrap_or_default();
                        let fs: &[MirField] = match ty {
                            MirType::Struct { fields, .. } => fields.as_slice(),
                            _ => &[],
                        };
                        (db, fs)
                    };
                let field_writes = first_child(node, SyntaxKind::FieldInitList)
                    .map(|fil| self.lower_field_writes(&fil, fields_ref, out))
                    .unwrap_or_default();
                MirExpr::ConstructStruct {
                    ty: ty.clone(),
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
            SyntaxKind::IfExpr => self.lower_if_expr(node, out, ty),
            SyntaxKind::MatchExpr => self.lower_match_expr(node, out, ty),
            SyntaxKind::ChainExpr => MirExpr::QueryExpr(Box::new(self.lower_chain(node, out))),
            SyntaxKind::CallExpr => self.lower_call_expr(node, out),
            SyntaxKind::FieldExpr => self.lower_field_expr(node, out, ty),
            SyntaxKind::Path => self.lower_path_expr(node, out, ty),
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
                param_modes: sig.param_modes,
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
                MethodTarget::Option(kind, inner_ty) => {
                    if let MirExpr::QueryColRead {
                        query_idx,
                        term_idx,
                        col_idx,
                        is_opt: true,
                        sparse,
                        ..
                    } = &base
                    {
                        match kind {
                            OptionMethodKind::IsSome => {
                                return MirExpr::QueryOptIsSome {
                                    query_idx: *query_idx,
                                    term_idx: *term_idx,
                                    col_idx: *col_idx,
                                    sparse: *sparse,
                                };
                            }
                            OptionMethodKind::IsNone => {
                                return MirExpr::Unary {
                                    op: UnaryOp::Not,
                                    expr: Box::new(MirExpr::QueryOptIsSome {
                                        query_idx: *query_idx,
                                        term_idx: *term_idx,
                                        col_idx: *col_idx,
                                        sparse: *sparse,
                                    }),
                                    ty: MirType::Bool,
                                };
                            }
                            OptionMethodKind::UnwrapOr => {}
                        }
                    }
                    MirExpr::OptionMethod {
                        kind,
                        expr: Box::new(base),
                        default: args.into_iter().next().map(Box::new),
                        inner_ty,
                    }
                }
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
                MethodTarget::FrameTimeWrappedSecs(res_idx) => MirExpr::FrameTimeWrappedSecs {
                    res_idx,
                    period: Box::new(
                        args.into_iter()
                            .next()
                            .unwrap_or(MirExpr::Literal(MirConst::F32(1.0))),
                    ),
                },
            };
        }

        let Some(base) = nth_expr_child(node, 0) else {
            return MirExpr::Literal(MirConst::Unit);
        };
        let fname = last_member_ident(node).unwrap_or_default();

        if let Some(qs) = self.find_cursor_scope(&base) {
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
        let owned_fallback;
        let raw_base_ty: &MirType = match &base_expr {
            MirExpr::Local { ty, .. }
            | MirExpr::QueryColRead { ty, .. }
            | MirExpr::ResRead { ty, .. }
            | MirExpr::Field { ty, .. }
            | MirExpr::EventPayload(ty)
            | MirExpr::ConstructStruct { ty, .. }
            | MirExpr::Swizzle { ty, .. }
            | MirExpr::ConstructVec { ty, .. } => ty,
            _ => {
                owned_fallback = base_expr.ty();
                &owned_fallback
            }
        };
        let base_ty: &MirType = match (&base_expr, raw_base_ty) {
            (MirExpr::QueryColRead { is_opt: true, .. }, MirType::Option(inner)) => inner,
            _ => raw_base_ty,
        };
        if let Some(src_lanes) = vec_lane_count(base_ty) {
            return MirExpr::Swizzle {
                base: Box::new(base_expr),
                src_lanes,
                indices: fname.bytes().filter_map(swizzle_lane).collect(),
                ty: ty.clone(),
            };
        }
        if matches!(base_ty, MirType::Struct { .. }) {
            let offset = struct_field_offset(base_ty, &fname);
            return MirExpr::Field {
                base: Box::new(base_expr),
                offset,
                ty: ty.clone(),
            };
        }
        MirExpr::Literal(MirConst::Unit)
    }

    /// Emits a sparse fixed-array expression (`[..]` or `[idx: val, ..]`), expanding inline for
    /// `len <= 16` and using a mutable temp array + indexed writes for `len > 16`.
    fn emit_sparse_array_stmts(
        &mut self,
        elem_ty: MirType,
        len: u32,
        default_expr: MirExpr,
        entries: Vec<(u32, MirExpr)>,
        out: &mut Vec<MirStmt>,
    ) -> MirExpr {
        if entries.is_empty() {
            return MirExpr::ConstructArray {
                elem_ty,
                elems: vec![default_expr],
                repeat: Some(len),
            };
        }
        if len <= 16 {
            let mut full = vec![default_expr; len as usize];
            for (idx, val) in entries {
                if let Some(slot) = full.get_mut(idx as usize) {
                    *slot = val;
                }
            }
            return MirExpr::ConstructArray {
                elem_ty,
                elems: full,
                repeat: None,
            };
        }
        let tmp = self.fresh_temp();
        let arr_ty = MirType::Array(Box::new(elem_ty.clone()), len);
        out.push(MirStmt::Let {
            name: tmp.clone(),
            ty: arr_ty.clone(),
            mutable: true,
            expr: MirExpr::ConstructArray {
                elem_ty: elem_ty.clone(),
                elems: vec![default_expr],
                repeat: Some(len),
            },
        });
        let elem_size = elem_ty.size();
        for (idx, val) in entries {
            out.push(MirStmt::Assign {
                target: MirLValue::Index {
                    base: Box::new(MirLValue::Local {
                        name: tmp.clone(),
                        ty: arr_ty.clone(),
                    }),
                    index: Box::new(MirExpr::Literal(MirConst::U32(idx))),
                    elem_size,
                    len,
                    elem_ty: elem_ty.clone(),
                },
                op: AssignOp::Assign,
                expr: val,
            });
        }
        MirExpr::Local {
            name: tmp,
            ty: arr_ty,
        }
    }

    /// Lowers a `Path` expression (`None`, local/OptCol, `const`, event binding, resource, vec const, or enum variant).
    fn lower_path_expr(
        &mut self,
        node: &SyntaxNode,
        out: &mut Vec<MirStmt>,
        ty: &MirType,
    ) -> MirExpr {
        let txt = path_text(node);
        if txt == "None" {
            return MirExpr::OptionNone {
                inner_ty: option_inner_ty(ty),
            };
        }
        if !self.is_active_cursor_name(&txt)
            && let Some(binding) = self.lookup_local(&txt)
        {
            return match binding {
                LocalBinding::Local(t) => MirExpr::Local {
                    name: txt,
                    ty: t.clone(),
                },
                LocalBinding::OptCol(col) | LocalBinding::QueryCol(col) => col.clone().into_read(),
                LocalBinding::QueryEntity(qidx) => MirExpr::QueryEntity(*qidx),
                LocalBinding::Subst(expr) => expr.clone(),
            };
        }
        if let Some((_, cval, _)) = self.ctx.const_vals.get(&txt) {
            if let ConstVal::SparseArray {
                elem_ty,
                len,
                default,
                entries,
            } = cval
            {
                let (elem_ty, len, default_expr) =
                    (elem_ty.clone(), *len, MirExpr::from(default.as_ref()));
                let mir_entries = entries
                    .iter()
                    .map(|(idx, v)| (*idx, MirExpr::from(v)))
                    .collect();
                return self.emit_sparse_array_stmts(elem_ty, len, default_expr, mir_entries, out);
            }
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
            && let Some(en) = self.ctx.enums.get(ename)
        {
            match en {
                MirType::Enum { variants, .. } => {
                    if let Some((_, d)) = variants.iter().find(|(vn, _)| vn == vname) {
                        return MirExpr::Literal(MirConst::EnumVariant {
                            enum_name: ename.to_owned(),
                            discriminant: *d,
                            ty: en.clone(),
                        });
                    }
                }
                MirType::TaggedEnum { size, variants, .. } => {
                    if let Some(var) = variants.iter().find(|v| v.name == vname) {
                        let default_bytes =
                            tagged_variant_default_bytes(self.ctx, ename, *size, var);
                        return MirExpr::TaggedEnumLit {
                            ty: en.clone(),
                            variant: vname.to_owned(),
                            discriminant: var.discriminant,
                            size: *size,
                            default_bytes,
                            field_writes: Vec::new(),
                        };
                    }
                }
                _ => {}
            }
        }
        MirExpr::Literal(MirConst::Unit)
    }

    fn resolve_opt_col_meta(&self, field_node: &SyntaxNode) -> Option<ColRef> {
        if field_node.kind() == SyntaxKind::Path {
            let name = path_text(field_node);
            if let Some(LocalBinding::QueryCol(col)) = self.lookup_local(&name)
                && col.is_opt
            {
                return Some(col.clone());
            }
            return None;
        }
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

    /// Lowers a fluent `query(...)`, `single(...)`, or `messages<M>()` chain, reserving `query_idx` before lowering closures.
    fn lower_chain(&mut self, node: &SyntaxNode, out: &mut Vec<MirStmt>) -> MirQueryChain {
        // Reserve slot up front so nested queries inside closures receive strictly higher indices.
        let query_idx = self.queries.len() as u32;
        self.queries.push(placeholder_query(query_idx));

        let (mut t_idx, mut c_idx) = (0u32, 0u32);
        let (is_message, is_single, mut terms) =
            self.lower_chain_source(node, &mut t_idx, &mut c_idx);

        let ops = children_of(node, SyntaxKind::ChainOp);
        let (mut named_target, mut entity_target, mut relation_target, mut probe_label) =
            (None, None, None, None);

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
                "children_of" => {
                    if let Some(ex) = expr_children(op).first() {
                        let target_expr = self.lower_expr_ref(ex, out);
                        relation_target = Some(MirRelationTarget {
                            rel_name: "ChildOf".into(),
                            is_builtin_child_of: true,
                            target_expr,
                        });
                    }
                }
                "related_from" => {
                    if let Some(p) = first_child(op, SyntaxKind::Path)
                        && let Some(ex) = expr_children_after_lparen(op).first()
                    {
                        let rel_name = path_text(&p);
                        let target_expr = self.lower_expr_ref(ex, out);
                        relation_target = Some(MirRelationTarget {
                            is_builtin_child_of: rel_name == "ChildOf",
                            rel_name,
                            target_expr,
                        });
                    }
                }
                "probe" => probe_label = first_string_lit(&tokens_non_trivia(op)),
                _ => {}
            }
        }

        // Relation-target queries push gathered `*mut u8` pointer arrays (`COL_FLAG_SPARSE`).
        if relation_target.is_some() {
            for t in &mut terms {
                if !matches!(
                    t.access,
                    MirQueryAccess::Entity | MirQueryAccess::With | MirQueryAccess::Without
                ) {
                    t.sparse = true;
                }
            }
        }

        // Step 2: lower `.filter(...)` and the terminal sink with all query terms in scope.
        let mut filter = None;
        let mut sink = MirSink::Count;
        let base_scope = LowerQueryScope {
            query_idx,
            is_message,
            cursor_name: String::new(),
            local_scope_depth: 0,
            allow_implicit_entity: false,
            term_offset: 0,
            destructured: None,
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
                    let params = extract_closure_bindings(op);
                    let scope = scope_from_closure_param(params.first(), &base_scope);
                    let var = if scope.cursor_name.is_empty() {
                        "__spawn_tup".into()
                    } else {
                        scope.cursor_name.clone()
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
                    let init_ref = nth_expr_child(op, 0);
                    let init = self.lower_first_expr(op, MirConst::I32(0), out);
                    let init_ty = match init_ref.as_ref() {
                        Some(ExprRef::Node(n)) => self
                            .ctx
                            .expr_types
                            .get(&key_of(n))
                            .cloned()
                            .unwrap_or_else(|| init.ty()),
                        _ => init.ty(),
                    };
                    let (acc_name, expr) = if let Some(cl) = first_child(op, SyntaxKind::Closure) {
                        let params = extract_closure_bindings(&cl);
                        let acc = match params.first() {
                            Some(LowerClosureParam::Single(s)) => s.clone(),
                            _ => "acc".into(),
                        };
                        let scope = scope_from_closure_param(params.get(1), &base_scope);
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
        if is_single {
            sink = MirSink::Single {
                result_ty: single_result_ty(&terms),
            };
        }

        let chain = MirQueryChain {
            query_idx,
            is_message,
            terms,
            named_target,
            entity_target,
            relation_target,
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
    ) -> (bool, bool, Vec<MirQueryTerm>) {
        if let Some(qs) = first_child(node, SyntaxKind::QuerySrc) {
            return (
                false,
                false,
                lower_query_src_terms(&qs, self.ctx, t_idx, c_idx),
            );
        }
        if let Some(ss) = first_child(node, SyntaxKind::SingleSrc) {
            return (
                false,
                true,
                lower_query_src_terms(&ss, self.ctx, t_idx, c_idx),
            );
        }
        if let Some(ms) = first_child(node, SyntaxKind::MsgSrc) {
            let terms = first_child(&ms, SyntaxKind::Path)
                .and_then(|p| self.ctx.messages.get(&path_text(&p)))
                .map(|m| query_term_from_def(m, None, MirQueryAccess::Read, Some(0), Some(0)))
                .into_iter()
                .collect();
            return (true, false, terms);
        }
        (false, false, Vec::new())
    }

    fn lower_closure_body(&mut self, cl: &SyntaxNode, base: &LowerQueryScope) -> Vec<MirStmt> {
        let params = extract_closure_bindings(cl);
        let scope = scope_from_closure_param(params.first(), base);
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
        let params = extract_closure_bindings(cl);
        let scope = scope_from_closure_param(params.first(), base);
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
            has_token(&qt, SyntaxKind::Question) || has_token(&qt, SyntaxKind::Lt),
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
            let is_opaque = r.is_extern
                && ctx
                    .schema
                    .resources
                    .iter()
                    .any(|hr| hr.name == r.name && hr.is_opaque());
            Some((
                binding.clone(),
                MirResParam {
                    name: binding,
                    res_name: r.name.clone(),
                    mutable: has_token(sp, SyntaxKind::KwMut),
                    is_extern: r.is_extern,
                    is_opaque,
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
    let lookup = SemaEnumLookup(ctx);
    let mut body = first_child(node, SyntaxKind::Block)
        .map(|blk| {
            let (mut stmts, tail) = lowerer.lower_block(&blk);
            if let Some(mut t) = tail {
                if ret != MirType::Unit {
                    stmts.push(MirStmt::Return(Some(t)));
                } else {
                    let (_, t_div) = rewrite_diverging_expr(&mut t, None, false, false, &lookup);
                    if t_div {
                        flatten_diverging_expr(t, &lookup, &mut stmts);
                    } else {
                        push_tail_expr_as_stmt(t, &mut stmts);
                    }
                }
            }
            stmts
        })
        .unwrap_or_default();
    rewrite_diverging_stmts(&mut body, None, false, false, &lookup);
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
    let mut body = first_child(node, SyntaxKind::Block)
        .map(|b| lowerer.lower_block_stmts(&b))
        .unwrap_or_default();
    let lookup = SemaEnumLookup(ctx);
    rewrite_diverging_stmts(&mut body, None, false, false, &lookup);
    let mut queries = lowerer.queries;
    sync_and_compact_queries(&mut body, &mut queries);
    MirSystem {
        name: name.clone(),
        is_par: has_attr(node, "par"),
        fuel_limit: ctx.sys_fuel_limits.get(&name).copied(),
        params,
        queries,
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
    let paths = children_of(node, SyntaxKind::Path);
    let is_template = !is_add && !is_remove && paths.len() >= 2;
    let target_name = if is_template {
        path_text(&paths[1])
    } else {
        first_path_text(node)
    };
    let template_name = if is_template {
        Some(path_text(&paths[0]))
    } else {
        None
    };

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
        let is_ent = is_template || ev_info.is_some_and(|e| e.def.is_entity_event);
        let ext = ev_info.is_some_and(|e| e.def.is_extern);
        let ev_ty = ev_info.map_or(MirType::Unit, |e| MirType::Struct {
            name: e.def.name.clone(),
            size: e.def.size,
            align: e.def.align,
            fields: e.def.fields.clone(),
        });
        let (ev_bind, tgt_bind) = if is_template {
            let ev_b = toks
                .iter()
                .skip_while(|t| t.kind() != SyntaxKind::LParen)
                .skip(1)
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned());
            let tgt_b = toks
                .iter()
                .skip_while(|t| t.kind() != SyntaxKind::Comma)
                .collect::<Vec<_>>()
                .windows(3)
                .find(|w| {
                    w[0].kind() == SyntaxKind::Ident
                        && w[1].kind() == SyntaxKind::Colon
                        && w[2].text() == "Entity"
                })
                .map(|w| w[0].text().to_owned());
            (ev_b, tgt_b)
        } else {
            let mut after_lp = toks
                .iter()
                .skip_while(|t| t.kind() != SyntaxKind::LParen)
                .skip(1);
            let next_ident = |it: &mut core::iter::Skip<_>| {
                it.find(|t: &&SyntaxToken| t.kind() == SyntaxKind::Ident)
                    .map(|t| t.text().to_owned())
            };
            let ev_b = next_ident(&mut after_lp);
            let tgt_b = if is_ent {
                next_ident(&mut after_lp)
            } else {
                None
            };
            (ev_b, tgt_b)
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
    let mut body = first_child(node, SyntaxKind::Block)
        .map(|b| lowerer.lower_block_stmts(&b))
        .unwrap_or_default();
    let lookup = SemaEnumLookup(ctx);
    rewrite_diverging_stmts(&mut body, None, false, false, &lookup);
    let mut queries = lowerer.queries;
    sync_and_compact_queries(&mut body, &mut queries);

    MirObserver {
        name: template_name.unwrap_or_else(|| format!("__obs_{prefix}_{target_name}")),
        is_template,
        kind,
        target_name,
        target_is_extern,
        event_binding,
        target_binding,
        event_ty,
        params,
        queries,
        fuel_limit: ctx.obs_fuel_limits.get(&key_of(node)).copied(),
        body,
    }
}

fn tagged_variant_default_bytes(
    ctx: &SemaCtx<'_>,
    enum_name: &str,
    size: u32,
    var: &MirEnumVariant,
) -> Vec<u8> {
    let mut bytes = vec![0u8; size as usize];
    if !bytes.is_empty() {
        bytes[0] = var.discriminant;
    }
    if let Some(pdefs) = ctx
        .tagged_variant_defaults
        .get(&(enum_name.to_owned(), var.discriminant))
    {
        let start = var.payload_offset as usize;
        let end = start.saturating_add(pdefs.len()).min(bytes.len());
        if end > start {
            bytes[start..end].copy_from_slice(&pdefs[..end - start]);
        }
    }
    bytes
}

/// Desugars a single-header-query `fsm` into one fused [`MirSystem`] with column `0 = &mut Fsm`.
fn lower_fsm_sys(node: &SyntaxNode, ctx: &SemaCtx<'_>) -> MirSystem {
    let fsm_name = first_ident(node).unwrap_or_default();
    let fsm = ctx.fsms.get(&fsm_name);
    let enum_ty = fsm.map_or(MirType::Unit, |f| f.enum_ty.clone());
    let res_params = lower_res_params(first_child(node, SyntaxKind::SysParamList).as_ref(), ctx);
    let params = res_params.iter().map(|(_, p)| p.clone()).collect();
    let mut lowerer = Lowerer::new(ctx, res_params, None, None);
    lowerer.queries.push(placeholder_query(0));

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
    let base_fsm_scope = LowerQueryScope {
        query_idx: 0,
        is_message: false,
        cursor_name: String::new(),
        local_scope_depth: 0,
        allow_implicit_entity: true,
        term_offset: 1,
        destructured: None,
        terms: terms.clone(),
    };

    #[derive(Default)]
    struct FsmVariantHooks {
        on_enter: Option<SyntaxNode>,
        tick: Option<SyntaxNode>,
        on_exit: Option<SyntaxNode>,
    }

    let mut variant_hooks: BTreeMap<u8, FsmVariantHooks> = BTreeMap::new();
    for sv in children_of(node, SyntaxKind::StateVariant) {
        let Some(vname) = first_ident(&sv) else {
            continue;
        };
        let Some(disc) = fsm
            .and_then(|f| f.variants.iter().find(|(v, _)| v == &vname))
            .map(|(_, d)| *d)
        else {
            continue;
        };
        let entry = variant_hooks.entry(disc).or_default();
        for hook in children_of(&sv, SyntaxKind::FsmHook) {
            let Some(cl) = first_child(&hook, SyntaxKind::Closure) else {
                continue;
            };
            let hkind = tokens_non_trivia(&hook)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
                .map(|t| t.text().to_owned());
            match hkind.as_deref() {
                Some("on_enter") if entry.on_enter.is_none() => entry.on_enter = Some(cl),
                Some("tick") if entry.tick.is_none() => entry.tick = Some(cl),
                Some("on_exit") if entry.on_exit.is_none() => entry.on_exit = Some(cl),
                _ => {}
            }
        }
    }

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

    let variants: Vec<(String, u8)> = fsm.map_or_else(Vec::new, |f| f.variants.clone());
    let total_variants = variants.len();
    let mut hook_seq = 0u32;
    let mut arms: Vec<(MirPattern, Vec<MirStmt>)> = Vec::new();
    for (_v_name, from_disc) in variants {
        let mut arm_stmts = Vec::new();
        if let Some(tick_cl) = variant_hooks.get(&from_disc).and_then(|h| h.tick.as_ref()) {
            arm_stmts.extend(lower_fsm_hook_closure(
                &mut lowerer,
                tick_cl,
                &base_fsm_scope,
                &mut hook_seq,
            ));
        }

        if let Some(trs) = by_from.remove(&from_disc) {
            let mut chain_else: Option<MirStmt> = None;
            for tr in trs.into_iter().rev() {
                let toks = tokens_non_trivia(&tr);
                let to_disc = toks
                    .get(3)
                    .and_then(|to_t| {
                        fsm.and_then(|f| f.variants.iter().find(|(v, _)| v == to_t.text()))
                    })
                    .map_or(0, |(_, d)| *d);
                let when_params = extract_closure_bindings(&tr);
                let when_scope = scope_from_closure_param(when_params.first(), &base_fsm_scope);

                let mut cond = lowerer.with_query_scope(when_scope, |this| {
                    let mut tmp = Vec::new();
                    let raw = this.lower_first_expr(&tr, MirConst::Bool(true), &mut tmp);
                    wrap_stmts_in_if_expr(tmp, raw)
                });
                let lookup = SemaEnumLookup(ctx);
                let _ = rewrite_diverging_expr(&mut cond, None, false, false, &lookup);

                let mut then_body = Vec::new();
                if let Some(exit_cl) = variant_hooks
                    .get(&from_disc)
                    .and_then(|h| h.on_exit.as_ref())
                {
                    then_body.extend(lower_fsm_hook_closure(
                        &mut lowerer,
                        exit_cl,
                        &base_fsm_scope,
                        &mut hook_seq,
                    ));
                }
                let trans_expr = if let MirType::TaggedEnum { size, variants, .. } = &enum_ty
                    && let Some(to_var) = variants.iter().find(|v| v.discriminant == to_disc)
                {
                    MirExpr::TaggedEnumLit {
                        ty: enum_ty.clone(),
                        variant: to_var.name.clone(),
                        discriminant: to_disc,
                        size: *size,
                        default_bytes: tagged_variant_default_bytes(ctx, &fsm_name, *size, to_var),
                        field_writes: Vec::new(),
                    }
                } else {
                    MirExpr::Literal(MirConst::EnumVariant {
                        enum_name: fsm_name.clone(),
                        discriminant: to_disc,
                        ty: enum_ty.clone(),
                    })
                };
                then_body.push(MirStmt::Assign {
                    target: state_col.clone().into_lvalue(),
                    op: AssignOp::Assign,
                    expr: trans_expr,
                });
                if let Some(cl) = first_child(&tr, SyntaxKind::Closure) {
                    then_body.extend(lower_fsm_hook_closure(
                        &mut lowerer,
                        &cl,
                        &base_fsm_scope,
                        &mut hook_seq,
                    ));
                }
                if let Some(enter_cl) = variant_hooks
                    .get(&to_disc)
                    .and_then(|h| h.on_enter.as_ref())
                {
                    then_body.extend(lower_fsm_hook_closure(
                        &mut lowerer,
                        enter_cl,
                        &base_fsm_scope,
                        &mut hook_seq,
                    ));
                }
                chain_else = Some(MirStmt::If {
                    cond,
                    then_body,
                    else_body: chain_else.take().into_iter().collect(),
                });
            }
            if let Some(stmt) = chain_else {
                arm_stmts.push(stmt);
            }
        }
        if !arm_stmts.is_empty() {
            let pat = if matches!(enum_ty, MirType::TaggedEnum { .. }) {
                MirPattern::VariantStruct {
                    discriminant: from_disc,
                    bindings: Vec::new(),
                }
            } else {
                MirPattern::EnumVariant(from_disc)
            };
            arms.push((pat, arm_stmts));
        }
    }
    if arms.len() < total_variants {
        arms.push((MirPattern::Wildcard, Vec::new()));
    }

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
    let mut queries = lowerer.queries;
    if let Some(slot) = queries.get_mut(0) {
        *slot = q.clone();
    }
    let mut body = vec![MirStmt::QueryChain(Box::new(q))];
    sync_and_compact_queries(&mut body, &mut queries);
    MirSystem {
        name: fsm_name.clone(),
        is_par: false,
        fuel_limit: ctx.sys_fuel_limits.get(&fsm_name).copied(),
        params,
        queries,
        body,
    }
}

/// Lowers an `fsm` hook (`on_enter`, `tick`, `on_exit`, or transition `do`) closure body,
/// isolating any `return;` statements so they exit only this hook and never abort the outer
/// `fsm` transition/state-update pipeline.
fn lower_fsm_hook_closure(
    lowerer: &mut Lowerer<'_, '_>,
    cl: &SyntaxNode,
    base_fsm_scope: &LowerQueryScope,
    hook_seq: &mut u32,
) -> Vec<MirStmt> {
    let params = if has_token(cl, SyntaxKind::Pipe) {
        extract_closure_bindings(cl)
    } else {
        Vec::new()
    };
    let scope = scope_from_closure_param(params.first(), base_fsm_scope);
    let stmts = lowerer.with_query_scope(scope, |this| {
        if let Some(blk) = first_child(cl, SyntaxKind::Block) {
            this.lower_block_stmts(&blk)
        } else if let Some(ex) = expr_children(cl).first() {
            let mut out = Vec::new();
            let e = this.lower_expr_ref(ex, &mut out);
            push_tail_expr_as_stmt(e, &mut out);
            out
        } else {
            Vec::new()
        }
    });
    let lookup = SemaEnumLookup(lowerer.ctx);
    isolate_hook_returns(stmts, hook_seq, &lookup)
}

struct SemaEnumLookup<'c, 's>(&'c SemaCtx<'s>);

impl EnumVariantLookup for SemaEnumLookup<'_, '_> {
    fn enum_variants<'a>(&'a self, t: &'a MirType) -> Option<&'a [(String, u8)]> {
        match t {
            MirType::Enum { variants, .. } => Some(variants.as_slice()),
            MirType::Struct { name, .. } => self.0.enums.get(name).and_then(|e| match e {
                MirType::Enum { variants, .. } => Some(variants.as_slice()),
                _ => None,
            }),
            _ => None,
        }
    }
}

fn isolate_hook_returns(
    mut stmts: Vec<MirStmt>,
    hook_seq: &mut u32,
    enum_variants: &dyn EnumVariantLookup,
) -> Vec<MirStmt> {
    let mut any_ret = false;
    let mut any_in_loop = false;
    scan_hook_stmts(&stmts, false, &mut any_ret, &mut any_in_loop);
    if !any_ret {
        rewrite_diverging_stmts(&mut stmts, None, false, false, enum_variants);
        return stmts;
    }

    let id = *hook_seq;
    *hook_seq += 1;
    let ret_flag = any_in_loop.then(|| format!("__fsm_ret_{id}"));
    rewrite_diverging_stmts(&mut stmts, ret_flag.as_deref(), false, true, enum_variants);

    let mut body = Vec::with_capacity(stmts.len() + usize::from(ret_flag.is_some()));
    if let Some(flag) = ret_flag {
        body.push(MirStmt::Let {
            name: flag,
            ty: MirType::Bool,
            mutable: true,
            expr: MirExpr::Literal(MirConst::Bool(false)),
        });
    }
    body.extend(stmts);
    vec![MirStmt::ForRange {
        var: format!("__fsm_hook_{id}"),
        start: MirExpr::Literal(MirConst::I32(0)),
        end: MirExpr::Literal(MirConst::I32(1)),
        inclusive: false,
        static_trip_count: Some(1),
        body,
    }]
}

fn scan_hook_stmts(stmts: &[MirStmt], in_loop: bool, any_ret: &mut bool, any_in_loop: &mut bool) {
    for stmt in stmts {
        match stmt {
            MirStmt::Return(val) => {
                if let Some(e) = val {
                    scan_hook_expr(e, in_loop, any_ret, any_in_loop);
                }
                *any_ret = true;
                if in_loop {
                    *any_in_loop = true;
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                scan_hook_expr(start, in_loop, any_ret, any_in_loop);
                scan_hook_expr(end, in_loop, any_ret, any_in_loop);
                scan_hook_stmts(body, true, any_ret, any_in_loop);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_hook_expr(cond, in_loop, any_ret, any_in_loop);
                scan_hook_stmts(then_body, in_loop, any_ret, any_in_loop);
                scan_hook_stmts(else_body, in_loop, any_ret, any_in_loop);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                scan_hook_expr(scrutinee, in_loop, any_ret, any_in_loop);
                for (_, body) in arms {
                    scan_hook_stmts(body, in_loop, any_ret, any_in_loop);
                }
            }
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                scan_hook_expr(expr, in_loop, any_ret, any_in_loop);
                if let Some(eb) = else_body {
                    scan_hook_stmts(eb, in_loop, any_ret, any_in_loop);
                }
            }
            MirStmt::Let { expr, .. } => scan_hook_expr(expr, in_loop, any_ret, any_in_loop),
            MirStmt::Assign { target, expr, .. } => {
                scan_hook_lvalue(target, in_loop, any_ret, any_in_loop);
                scan_hook_expr(expr, in_loop, any_ret, any_in_loop);
            }
            MirStmt::Spawn(sp) | MirStmt::SpawnBatch { item: sp, .. } => {
                scan_hook_spawn(sp, in_loop, any_ret, any_in_loop);
                if let MirStmt::SpawnBatch { start, end, .. } = stmt {
                    scan_hook_expr(start, in_loop, any_ret, any_in_loop);
                    scan_hook_expr(end, in_loop, any_ret, any_in_loop);
                }
            }
            MirStmt::Insert { entity, comps, .. } => {
                scan_hook_expr(entity, in_loop, any_ret, any_in_loop);
                for c in comps {
                    for (_, e) in &c.field_writes {
                        scan_hook_expr(e, in_loop, any_ret, any_in_loop);
                    }
                }
            }
            MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
                scan_hook_expr(entity, in_loop, any_ret, any_in_loop);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                scan_hook_expr(src, in_loop, any_ret, any_in_loop);
                scan_hook_expr(dst, in_loop, any_ret, any_in_loop);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    scan_hook_expr(t, in_loop, any_ret, any_in_loop);
                }
                scan_hook_expr(payload, in_loop, any_ret, any_in_loop);
            }
            MirStmt::SendMsg { payload, .. } => {
                scan_hook_expr(payload, in_loop, any_ret, any_in_loop);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                for a in args {
                    scan_hook_expr(a, in_loop, any_ret, any_in_loop);
                }
            }
            MirStmt::Assert { cond, .. } => scan_hook_expr(cond, in_loop, any_ret, any_in_loop),
            MirStmt::QueryChain(q) => scan_hook_query(q, in_loop, any_ret, any_in_loop),
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::StopPropagation => {}
        }
    }
}

fn scan_hook_query(q: &MirQueryChain, in_loop: bool, any_ret: &mut bool, any_in_loop: &mut bool) {
    if let Some(et) = &q.entity_target {
        scan_hook_expr(et, in_loop, any_ret, any_in_loop);
    }
    if let Some(nt) = &q.named_target {
        scan_hook_expr(nt, in_loop, any_ret, any_in_loop);
    }
    if let MirSink::Reduce { init, .. } = &q.sink {
        scan_hook_expr(init, in_loop, any_ret, any_in_loop);
    }
}

fn scan_hook_spawn(sp: &MirSpawn, in_loop: bool, any_ret: &mut bool, any_in_loop: &mut bool) {
    for c in &sp.comps {
        for (_, e) in &c.field_writes {
            scan_hook_expr(e, in_loop, any_ret, any_in_loop);
        }
    }
    for ch in &sp.children {
        scan_hook_spawn(ch, in_loop, any_ret, any_in_loop);
    }
}

fn scan_hook_lvalue(lv: &MirLValue, in_loop: bool, any_ret: &mut bool, any_in_loop: &mut bool) {
    match lv {
        MirLValue::Field { base, .. } => scan_hook_lvalue(base, in_loop, any_ret, any_in_loop),
        MirLValue::Index { base, index, .. } => {
            scan_hook_lvalue(base, in_loop, any_ret, any_in_loop);
            scan_hook_expr(index, in_loop, any_ret, any_in_loop);
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn scan_hook_expr(expr: &MirExpr, in_loop: bool, any_ret: &mut bool, any_in_loop: &mut bool) {
    match expr {
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            scan_hook_expr(cond, in_loop, any_ret, any_in_loop);
            scan_hook_stmts(then_body, in_loop, any_ret, any_in_loop);
            if let Some(v) = then_val {
                scan_hook_expr(v, in_loop, any_ret, any_in_loop);
            }
            scan_hook_stmts(else_body, in_loop, any_ret, any_in_loop);
            if let Some(v) = else_val {
                scan_hook_expr(v, in_loop, any_ret, any_in_loop);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            scan_hook_expr(scrutinee, in_loop, any_ret, any_in_loop);
            for (_, body, val) in arms {
                scan_hook_stmts(body, in_loop, any_ret, any_in_loop);
                if let Some(v) = val {
                    scan_hook_expr(v, in_loop, any_ret, any_in_loop);
                }
            }
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            scan_hook_expr(base, in_loop, any_ret, any_in_loop);
        }
        MirExpr::Index { base, index, .. } => {
            scan_hook_expr(base, in_loop, any_ret, any_in_loop);
            scan_hook_expr(index, in_loop, any_ret, any_in_loop);
        }
        MirExpr::Binary { lhs, rhs, .. } => {
            scan_hook_expr(lhs, in_loop, any_ret, any_in_loop);
            scan_hook_expr(rhs, in_loop, any_ret, any_in_loop);
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            scan_hook_expr(expr, in_loop, any_ret, any_in_loop);
            if let Some(d) = default {
                scan_hook_expr(d, in_loop, any_ret, any_in_loop);
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                scan_hook_expr(e, in_loop, any_ret, any_in_loop);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, e) in field_writes {
                scan_hook_expr(e, in_loop, any_ret, any_in_loop);
            }
        }
        MirExpr::FrameTimeWrappedSecs { period, .. } => {
            scan_hook_expr(period, in_loop, any_ret, any_in_loop);
        }
        MirExpr::QueryExpr(q) => scan_hook_query(q, in_loop, any_ret, any_in_loop),
        MirExpr::Literal(_)
        | MirExpr::Local { .. }
        | MirExpr::StateHandle(_)
        | MirExpr::QueryEntity(_)
        | MirExpr::QueryColRead { .. }
        | MirExpr::QueryOptIsSome { .. }
        | MirExpr::ResRead { .. }
        | MirExpr::EventPayload(_)
        | MirExpr::EventTarget
        | MirExpr::InState { .. }
        | MirExpr::OptionNone { .. }
        | MirExpr::InputMethod { .. } => {}
    }
}

fn match_arms_diverge(
    scrutinee_ty: &MirType,
    pats_and_divs: &[(&MirPattern, bool)],
    enum_variants: &dyn EnumVariantLookup,
) -> bool {
    let kept = reachable_match_arm_indices_with(
        scrutinee_ty,
        pats_and_divs.iter().map(|(p, _)| *p),
        enum_variants,
    );
    !kept.is_empty()
        && kept.iter().all(|&i| pats_and_divs[i].1)
        && all_cov_with(
            scrutinee_ty,
            kept.iter().map(|&i| pats_and_divs[i].0),
            enum_variants,
        )
}

fn rewrite_diverging_stmts(
    stmts: &mut Vec<MirStmt>,
    ret_flag: Option<&str>,
    in_loop: bool,
    isolate_returns: bool,
    enum_variants: &dyn EnumVariantLookup,
) -> (bool, bool) {
    let old = std::mem::take(stmts);
    let mut found_ret = false;
    let mut diverged = false;
    for mut stmt in old {
        match &mut stmt {
            MirStmt::Return(val) => {
                if let Some(mut e) = val.take() {
                    let (_, e_div) = rewrite_diverging_expr(
                        &mut e,
                        ret_flag,
                        in_loop,
                        isolate_returns,
                        enum_variants,
                    );
                    if e_div {
                        flatten_diverging_expr(e, enum_variants, stmts);
                        found_ret = true;
                        diverged = true;
                        break;
                    }
                    if isolate_returns {
                        if e.ty() != MirType::Unit {
                            stmts.push(MirStmt::Let {
                                name: "_".into(),
                                ty: e.ty(),
                                mutable: false,
                                expr: e,
                            });
                        } else {
                            push_tail_expr_as_stmt(e, stmts);
                        }
                    } else {
                        *val = Some(e);
                    }
                }
                if isolate_returns {
                    if in_loop && let Some(flag) = ret_flag {
                        stmts.push(MirStmt::Assign {
                            target: MirLValue::Local {
                                name: flag.to_owned(),
                                ty: MirType::Bool,
                            },
                            op: AssignOp::Assign,
                            expr: MirExpr::Literal(MirConst::Bool(true)),
                        });
                    }
                    stmts.push(MirStmt::Break);
                } else {
                    stmts.push(stmt);
                }
                found_ret = true;
                diverged = true;
                break;
            }
            MirStmt::Break | MirStmt::Continue => {
                stmts.push(stmt);
                diverged = true;
                break;
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                let (s_ret, s_div) = rewrite_diverging_expr(
                    start,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= s_ret;
                if s_div {
                    let e = std::mem::replace(start, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let (e_ret, e_div) =
                    rewrite_diverging_expr(end, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= e_ret;
                if e_div {
                    let s = std::mem::replace(start, MirExpr::Literal(MirConst::Unit));
                    emit_discard_expr(s, stmts);
                    let e = std::mem::replace(end, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let (loop_had_ret, _) =
                    rewrite_diverging_stmts(body, ret_flag, true, isolate_returns, enum_variants);
                stmts.push(stmt);
                if loop_had_ret {
                    found_ret = true;
                    if isolate_returns && let Some(flag) = ret_flag {
                        stmts.push(MirStmt::If {
                            cond: MirExpr::Local {
                                name: flag.to_owned(),
                                ty: MirType::Bool,
                            },
                            then_body: vec![MirStmt::Break],
                            else_body: Vec::new(),
                        });
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (c_ret, c_div) =
                    rewrite_diverging_expr(cond, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= c_ret;
                if c_div {
                    let e = std::mem::replace(cond, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let (t_ret, t_div) = rewrite_diverging_stmts(
                    then_body,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                let (e_ret, e_div) = rewrite_diverging_stmts(
                    else_body,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= t_ret | e_ret;
                let is_synth_blk =
                    matches!(cond, MirExpr::Literal(MirConst::Bool(true))) && else_body.is_empty();
                let has_else = !else_body.is_empty();
                stmts.push(stmt);
                if (is_synth_blk && t_div) || (has_else && t_div && e_div) {
                    diverged = true;
                    break;
                }
            }
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => {
                let (s_ret, s_div) = rewrite_diverging_expr(
                    scrutinee,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= s_ret;
                if s_div {
                    let e = std::mem::replace(scrutinee, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let mut arm_divs = Vec::with_capacity(arms.len());
                for (_, body) in arms.iter_mut() {
                    let (a_ret, a_div) = rewrite_diverging_stmts(
                        body,
                        ret_flag,
                        in_loop,
                        isolate_returns,
                        enum_variants,
                    );
                    found_ret |= a_ret;
                    arm_divs.push(a_div);
                }
                let pats_and_divs: Vec<(&MirPattern, bool)> =
                    arms.iter().map(|(p, _)| p).zip(arm_divs).collect();
                let all_div = match_arms_diverge(scrutinee_ty, &pats_and_divs, enum_variants);
                stmts.push(stmt);
                if all_div {
                    diverged = true;
                    break;
                }
            }
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                let (e_ret, e_div) =
                    rewrite_diverging_expr(expr, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= e_ret;
                if let Some(eb) = else_body {
                    let (eb_ret, _) = rewrite_diverging_stmts(
                        eb,
                        ret_flag,
                        in_loop,
                        isolate_returns,
                        enum_variants,
                    );
                    found_ret |= eb_ret;
                }
                if e_div {
                    let e = std::mem::replace(expr, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Let { expr, .. } => {
                let (e_ret, e_div) =
                    rewrite_diverging_expr(expr, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= e_ret;
                if e_div {
                    let e = std::mem::replace(expr, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Assign { target, expr, .. } => {
                let (lv_ret, lv_div) = rewrite_diverging_lvalue(
                    target,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= lv_ret;
                if lv_div {
                    flatten_lvalue_diverging(target, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let (e_ret, e_div) =
                    rewrite_diverging_expr(expr, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= e_ret;
                if e_div {
                    let e = std::mem::replace(expr, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Spawn(sp) => {
                let (s_ret, s_div) =
                    rewrite_diverging_spawn(sp, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= s_ret;
                if s_div {
                    flatten_spawn_diverging(sp, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                let (s_ret, s_div) = rewrite_diverging_expr(
                    start,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= s_ret;
                if s_div {
                    let e = std::mem::replace(start, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let (e_ret, e_div) =
                    rewrite_diverging_expr(end, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= e_ret;
                if e_div {
                    let s = std::mem::replace(start, MirExpr::Literal(MirConst::Unit));
                    emit_discard_expr(s, stmts);
                    let e = std::mem::replace(end, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let _ = rewrite_diverging_spawn(item, None, false, false, enum_variants);
                stmts.push(stmt);
            }
            MirStmt::Insert { entity, comps, .. } => {
                let (e_ret, e_div) = rewrite_diverging_expr(
                    entity,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= e_ret;
                if e_div {
                    let e = std::mem::replace(entity, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let mut div = false;
                for c in comps.iter_mut() {
                    for (_, e) in &mut c.field_writes {
                        let (fw_ret, fw_div) = rewrite_diverging_expr(
                            e,
                            ret_flag,
                            in_loop,
                            isolate_returns,
                            enum_variants,
                        );
                        found_ret |= fw_ret;
                        div |= fw_div;
                    }
                }
                if div {
                    let ent = std::mem::replace(entity, MirExpr::Literal(MirConst::Unit));
                    emit_discard_expr(ent, stmts);
                    'outer: for c in comps.iter_mut() {
                        for (_, e) in &mut c.field_writes {
                            let owned = std::mem::replace(e, MirExpr::Literal(MirConst::Unit));
                            if expr_diverges(&owned, enum_variants) {
                                flatten_diverging_expr(owned, enum_variants, stmts);
                                break 'outer;
                            }
                            emit_discard_expr(owned, stmts);
                        }
                    }
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
                let (e_ret, e_div) = rewrite_diverging_expr(
                    entity,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= e_ret;
                if e_div {
                    let e = std::mem::replace(entity, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(e, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                let (s_ret, s_div) =
                    rewrite_diverging_expr(src, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= s_ret;
                if s_div {
                    let s = std::mem::replace(src, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(s, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                let (d_ret, d_div) =
                    rewrite_diverging_expr(dst, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= d_ret;
                if d_div {
                    let s = std::mem::replace(src, MirExpr::Literal(MirConst::Unit));
                    emit_discard_expr(s, stmts);
                    let d = std::mem::replace(dst, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(d, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                let mut t_div_flag = false;
                if let Some(t) = target {
                    let (t_ret, t_div) = rewrite_diverging_expr(
                        t,
                        ret_flag,
                        in_loop,
                        isolate_returns,
                        enum_variants,
                    );
                    found_ret |= t_ret;
                    t_div_flag = t_div;
                }
                if t_div_flag {
                    if let Some(t) = target.take() {
                        flatten_diverging_expr(t, enum_variants, stmts);
                    }
                    diverged = true;
                    break;
                }
                let (p_ret, p_div) = rewrite_diverging_expr(
                    payload,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= p_ret;
                if p_div {
                    if let Some(t) = target.take() {
                        emit_discard_expr(t, stmts);
                    }
                    let p = std::mem::replace(payload, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(p, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::SendMsg { payload, .. } => {
                let (p_ret, p_div) = rewrite_diverging_expr(
                    payload,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found_ret |= p_ret;
                if p_div {
                    let p = std::mem::replace(payload, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(p, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                let mut div = false;
                for a in args.iter_mut() {
                    let (a_ret, a_div) = rewrite_diverging_expr(
                        a,
                        ret_flag,
                        in_loop,
                        isolate_returns,
                        enum_variants,
                    );
                    found_ret |= a_ret;
                    div |= a_div;
                }
                if div {
                    for a in std::mem::take(args) {
                        if expr_diverges(&a, enum_variants) {
                            flatten_diverging_expr(a, enum_variants, stmts);
                            break;
                        }
                        emit_discard_expr(a, stmts);
                    }
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::Assert { cond, .. } => {
                let (c_ret, c_div) =
                    rewrite_diverging_expr(cond, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= c_ret;
                if c_div {
                    let c = std::mem::replace(cond, MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(c, enum_variants, stmts);
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::QueryChain(q) => {
                let (q_ret, q_div) =
                    rewrite_diverging_query(q, ret_flag, in_loop, isolate_returns, enum_variants);
                found_ret |= q_ret;
                if q_div {
                    if let MirStmt::QueryChain(owned_q) = stmt {
                        flatten_diverging_query(*owned_q, enum_variants, stmts);
                    }
                    diverged = true;
                    break;
                }
                stmts.push(stmt);
            }
            MirStmt::SetState { .. } | MirStmt::StopPropagation => {
                stmts.push(stmt);
            }
        }
    }
    (found_ret, diverged)
}

fn rewrite_diverging_query(
    q: &mut MirQueryChain,
    ret_flag: Option<&str>,
    in_loop: bool,
    isolate_returns: bool,
    enum_variants: &dyn EnumVariantLookup,
) -> (bool, bool) {
    let mut found_ret = false;
    if let Some(et) = &mut q.entity_target {
        let (r, d) = rewrite_diverging_expr(et, ret_flag, in_loop, isolate_returns, enum_variants);
        found_ret |= r;
        if d {
            return (found_ret, true);
        }
    }
    if let Some(nt) = &mut q.named_target {
        let (r, d) = rewrite_diverging_expr(nt, ret_flag, in_loop, isolate_returns, enum_variants);
        found_ret |= r;
        if d && q.entity_target.is_none() {
            return (found_ret, true);
        }
    }
    if let Some(flt) = &mut q.filter {
        let _ = rewrite_diverging_expr(flt, None, false, false, enum_variants);
    }
    match &mut q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => {
            let _ = rewrite_diverging_stmts(body, None, false, false, enum_variants);
        }
        MirSink::SpawnBatch { item, .. } => {
            let _ = rewrite_diverging_spawn(item, None, false, false, enum_variants);
        }
        MirSink::Trigger {
            payload, target, ..
        } => {
            if let Some(t) = target {
                let _ = rewrite_diverging_expr(t, None, false, false, enum_variants);
            }
            let _ = rewrite_diverging_expr(payload, None, false, false, enum_variants);
        }
        MirSink::SendMsg { payload, .. } | MirSink::Any { expr: payload } => {
            let _ = rewrite_diverging_expr(payload, None, false, false, enum_variants);
        }
        MirSink::Reduce { init, expr, .. } => {
            let (ir, id) =
                rewrite_diverging_expr(init, ret_flag, in_loop, isolate_returns, enum_variants);
            found_ret |= ir;
            let _ = rewrite_diverging_expr(expr, None, false, false, enum_variants);
            if id {
                return (found_ret, true);
            }
        }
        MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
    }
    (found_ret, false)
}

fn flatten_diverging_query(
    mut q: MirQueryChain,
    enum_variants: &dyn EnumVariantLookup,
    out: &mut Vec<MirStmt>,
) {
    let has_entity = q.entity_target.is_some();
    if let Some(et) = q.entity_target.take() {
        if expr_diverges(&et, enum_variants) {
            flatten_diverging_expr(et, enum_variants, out);
            return;
        }
        emit_discard_expr(et, out);
    }
    if !has_entity && let Some(nt) = q.named_target.take() {
        if expr_diverges(&nt, enum_variants) {
            flatten_diverging_expr(nt, enum_variants, out);
            return;
        }
        emit_discard_expr(nt, out);
    }
    if let MirSink::Reduce { init, .. } = q.sink
        && expr_diverges(&init, enum_variants)
    {
        if let Some(nt) = q.named_target.take() {
            emit_discard_expr(nt, out);
        }
        flatten_diverging_expr(init, enum_variants, out);
    }
}

fn rewrite_diverging_spawn(
    sp: &mut MirSpawn,
    ret_flag: Option<&str>,
    in_loop: bool,
    isolate_returns: bool,
    enum_variants: &dyn EnumVariantLookup,
) -> (bool, bool) {
    let mut found = false;
    let mut div = false;
    for c in &mut sp.comps {
        for (_, e) in &mut c.field_writes {
            let (r, d) =
                rewrite_diverging_expr(e, ret_flag, in_loop, isolate_returns, enum_variants);
            found |= r;
            div |= d;
        }
    }
    for ch in &mut sp.children {
        let (r, d) = rewrite_diverging_spawn(ch, ret_flag, in_loop, isolate_returns, enum_variants);
        found |= r;
        div |= d;
    }
    (found, div)
}

fn rewrite_diverging_lvalue(
    lv: &mut MirLValue,
    ret_flag: Option<&str>,
    in_loop: bool,
    isolate_returns: bool,
    enum_variants: &dyn EnumVariantLookup,
) -> (bool, bool) {
    match lv {
        MirLValue::Field { base, .. } => {
            rewrite_diverging_lvalue(base, ret_flag, in_loop, isolate_returns, enum_variants)
        }
        MirLValue::Index { base, index, .. } => {
            let (br, bd) =
                rewrite_diverging_lvalue(base, ret_flag, in_loop, isolate_returns, enum_variants);
            let (ir, id) =
                rewrite_diverging_expr(index, ret_flag, in_loop, isolate_returns, enum_variants);
            (br | ir, bd | id)
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {
            (false, false)
        }
    }
}

fn is_synthetic_block_if_expr(
    cond: &MirExpr,
    else_body: &[MirStmt],
    else_val: Option<&MirExpr>,
) -> bool {
    matches!(cond, MirExpr::Literal(MirConst::Bool(true)))
        && else_body.is_empty()
        && else_val.is_none()
}

fn rewrite_diverging_expr(
    expr: &mut MirExpr,
    ret_flag: Option<&str>,
    in_loop: bool,
    isolate_returns: bool,
    enum_variants: &dyn EnumVariantLookup,
) -> (bool, bool) {
    match expr {
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            let (mut found, c_div) =
                rewrite_diverging_expr(cond, ret_flag, in_loop, isolate_returns, enum_variants);
            let (tb_ret, tb_div) = rewrite_diverging_stmts(
                then_body,
                ret_flag,
                in_loop,
                isolate_returns,
                enum_variants,
            );
            found |= tb_ret;
            let then_div = if tb_div {
                *then_val = None;
                true
            } else if let Some(v) = then_val {
                let (vr, vd) =
                    rewrite_diverging_expr(v, ret_flag, in_loop, isolate_returns, enum_variants);
                found |= vr;
                if vd {
                    let tv = std::mem::replace(v.as_mut(), MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(tv, enum_variants, then_body);
                    *then_val = None;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let (eb_ret, eb_div) = rewrite_diverging_stmts(
                else_body,
                ret_flag,
                in_loop,
                isolate_returns,
                enum_variants,
            );
            found |= eb_ret;
            let else_div = if eb_div {
                *else_val = None;
                true
            } else if let Some(v) = else_val {
                let (vr, vd) =
                    rewrite_diverging_expr(v, ret_flag, in_loop, isolate_returns, enum_variants);
                found |= vr;
                if vd {
                    let ev = std::mem::replace(v.as_mut(), MirExpr::Literal(MirConst::Unit));
                    flatten_diverging_expr(ev, enum_variants, else_body);
                    *else_val = None;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let div = if is_synthetic_block_if_expr(cond, else_body, else_val.as_deref()) {
                then_div
            } else {
                c_div || (then_div && else_div)
            };
            (found, div)
        }
        MirExpr::MatchExpr {
            scrutinee,
            scrutinee_ty,
            arms,
            ..
        } => {
            let (mut found, s_div) = rewrite_diverging_expr(
                scrutinee,
                ret_flag,
                in_loop,
                isolate_returns,
                enum_variants,
            );
            let mut arm_divs = Vec::with_capacity(arms.len());
            for (_, body, val) in arms.iter_mut() {
                let (b_ret, b_div) = rewrite_diverging_stmts(
                    body,
                    ret_flag,
                    in_loop,
                    isolate_returns,
                    enum_variants,
                );
                found |= b_ret;
                let a_div = if b_div {
                    *val = None;
                    true
                } else if let Some(v) = val {
                    let (vr, vd) = rewrite_diverging_expr(
                        v,
                        ret_flag,
                        in_loop,
                        isolate_returns,
                        enum_variants,
                    );
                    found |= vr;
                    if vd {
                        let av = std::mem::replace(v.as_mut(), MirExpr::Literal(MirConst::Unit));
                        flatten_diverging_expr(av, enum_variants, body);
                        *val = None;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                arm_divs.push(a_div);
            }
            let pats_and_divs: Vec<(&MirPattern, bool)> =
                arms.iter().map(|(p, _, _)| p).zip(arm_divs).collect();
            let arms_div = match_arms_diverge(scrutinee_ty, &pats_and_divs, enum_variants);
            (found, s_div || arms_div)
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            rewrite_diverging_expr(base, ret_flag, in_loop, isolate_returns, enum_variants)
        }
        MirExpr::Index { base, index, .. } => {
            let (br, bd) =
                rewrite_diverging_expr(base, ret_flag, in_loop, isolate_returns, enum_variants);
            let (ir, id) =
                rewrite_diverging_expr(index, ret_flag, in_loop, isolate_returns, enum_variants);
            (br | ir, bd | id)
        }
        MirExpr::Binary { op, lhs, rhs, ty } => {
            let (lr, ld) =
                rewrite_diverging_expr(lhs, ret_flag, in_loop, isolate_returns, enum_variants);
            let (rr, rd) =
                rewrite_diverging_expr(rhs, ret_flag, in_loop, isolate_returns, enum_variants);
            if matches!(op, BinOp::And | BinOp::Or) {
                if !ld && rd {
                    let cond = std::mem::replace(lhs.as_mut(), MirExpr::Literal(MirConst::Unit));
                    let div_rhs = std::mem::replace(rhs.as_mut(), MirExpr::Literal(MirConst::Unit));
                    let mut div_stmts = Vec::new();
                    flatten_diverging_expr(div_rhs, enum_variants, &mut div_stmts);
                    let is_and = *op == BinOp::And;
                    let (then_body, else_body) = if is_and {
                        (div_stmts, Vec::new())
                    } else {
                        (Vec::new(), div_stmts)
                    };
                    *expr = MirExpr::IfExpr {
                        cond: Box::new(cond),
                        then_body,
                        then_val: if is_and {
                            None
                        } else {
                            Some(Box::new(MirExpr::Literal(MirConst::Bool(true))))
                        },
                        else_body,
                        else_val: if is_and {
                            Some(Box::new(MirExpr::Literal(MirConst::Bool(false))))
                        } else {
                            None
                        },
                        ty: ty.clone(),
                    };
                    return (lr | rr, false);
                }
                return (lr | rr, ld);
            }
            (lr | rr, ld | rd)
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            let (mut found, mut div) =
                rewrite_diverging_expr(expr, ret_flag, in_loop, isolate_returns, enum_variants);
            if let Some(d) = default {
                let (dr, dd) =
                    rewrite_diverging_expr(d, ret_flag, in_loop, isolate_returns, enum_variants);
                found |= dr;
                div |= dd;
            }
            (found, div)
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            let mut found = false;
            let mut div = false;
            for e in elems {
                let (er, ed) =
                    rewrite_diverging_expr(e, ret_flag, in_loop, isolate_returns, enum_variants);
                found |= er;
                div |= ed;
            }
            (found, div)
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            let mut found = false;
            let mut div = false;
            for (_, e) in field_writes {
                let (er, ed) =
                    rewrite_diverging_expr(e, ret_flag, in_loop, isolate_returns, enum_variants);
                found |= er;
                div |= ed;
            }
            (found, div)
        }
        MirExpr::FrameTimeWrappedSecs { period, .. } => {
            rewrite_diverging_expr(period, ret_flag, in_loop, isolate_returns, enum_variants)
        }
        MirExpr::QueryExpr(q) => {
            rewrite_diverging_query(q, ret_flag, in_loop, isolate_returns, enum_variants)
        }
        MirExpr::Literal(_)
        | MirExpr::Local { .. }
        | MirExpr::StateHandle(_)
        | MirExpr::QueryEntity(_)
        | MirExpr::QueryColRead { .. }
        | MirExpr::QueryOptIsSome { .. }
        | MirExpr::ResRead { .. }
        | MirExpr::EventPayload(_)
        | MirExpr::EventTarget
        | MirExpr::InState { .. }
        | MirExpr::OptionNone { .. }
        | MirExpr::InputMethod { .. } => (false, false),
    }
}

fn emit_discard_expr(expr: MirExpr, out: &mut Vec<MirStmt>) {
    match expr {
        MirExpr::Literal(_) => {}
        MirExpr::QueryExpr(q) => out.push(MirStmt::QueryChain(q)),
        other => {
            let ty = other.ty();
            if ty == MirType::Unit {
                push_tail_expr_as_stmt(other, out);
            } else {
                out.push(MirStmt::Let {
                    name: "_".into(),
                    ty,
                    mutable: false,
                    expr: other,
                });
            }
        }
    }
}

fn stmts_diverge(stmts: &[MirStmt], enum_variants: &dyn EnumVariantLookup) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    match last {
        MirStmt::Break | MirStmt::Continue | MirStmt::Return(_) => true,
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_diverges(cond, enum_variants)
                || (matches!(cond, MirExpr::Literal(MirConst::Bool(true)))
                    && else_body.is_empty()
                    && stmts_diverge(then_body, enum_variants))
                || (!else_body.is_empty()
                    && stmts_diverge(then_body, enum_variants)
                    && stmts_diverge(else_body, enum_variants))
        }
        MirStmt::Match {
            scrutinee,
            scrutinee_ty,
            arms,
        } => {
            if expr_diverges(scrutinee, enum_variants) {
                return true;
            }
            let pats_and_divs: Vec<(&MirPattern, bool)> = arms
                .iter()
                .map(|(p, b)| (p, stmts_diverge(b, enum_variants)))
                .collect();
            match_arms_diverge(scrutinee_ty, &pats_and_divs, enum_variants)
        }
        _ => false,
    }
}

fn expr_diverges(expr: &MirExpr, enum_variants: &dyn EnumVariantLookup) -> bool {
    match expr {
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            if expr_diverges(cond, enum_variants) {
                return true;
            }
            let td = stmts_diverge(then_body, enum_variants)
                || then_val
                    .as_deref()
                    .is_some_and(|v| expr_diverges(v, enum_variants));
            if is_synthetic_block_if_expr(cond, else_body, else_val.as_deref()) {
                return td;
            }
            let ed = stmts_diverge(else_body, enum_variants)
                || else_val
                    .as_deref()
                    .is_some_and(|v| expr_diverges(v, enum_variants));
            td && ed
        }
        MirExpr::MatchExpr {
            scrutinee,
            scrutinee_ty,
            arms,
            ..
        } => {
            if expr_diverges(scrutinee, enum_variants) {
                return true;
            }
            let pats_and_divs: Vec<(&MirPattern, bool)> = arms
                .iter()
                .map(|(p, b, v)| {
                    let d = stmts_diverge(b, enum_variants)
                        || v.as_deref()
                            .is_some_and(|ve| expr_diverges(ve, enum_variants));
                    (p, d)
                })
                .collect();
            match_arms_diverge(scrutinee_ty, &pats_and_divs, enum_variants)
        }
        MirExpr::QueryExpr(q) => {
            q.entity_target
                .as_ref()
                .is_some_and(|e| expr_diverges(e, enum_variants))
                || (q.entity_target.is_none()
                    && q.named_target
                        .as_ref()
                        .is_some_and(|e| expr_diverges(e, enum_variants)))
                || matches!(&q.sink, MirSink::Reduce { init, .. } if expr_diverges(init, enum_variants))
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => expr_diverges(base, enum_variants),
        MirExpr::Index { base, index, .. } => {
            expr_diverges(base, enum_variants) || expr_diverges(index, enum_variants)
        }
        MirExpr::Binary { op, lhs, rhs, .. } => {
            if matches!(op, BinOp::And | BinOp::Or) {
                expr_diverges(lhs, enum_variants)
            } else {
                expr_diverges(lhs, enum_variants) || expr_diverges(rhs, enum_variants)
            }
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            expr_diverges(expr, enum_variants)
                || default
                    .as_deref()
                    .is_some_and(|d| expr_diverges(d, enum_variants))
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            elems.iter().any(|e| expr_diverges(e, enum_variants))
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => field_writes
            .iter()
            .any(|(_, e)| expr_diverges(e, enum_variants)),
        _ => false,
    }
}

fn flatten_diverging_expr(
    expr: MirExpr,
    enum_variants: &dyn EnumVariantLookup,
    out: &mut Vec<MirStmt>,
) {
    match expr {
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ty,
        } => {
            if expr_diverges(&cond, enum_variants) {
                flatten_diverging_expr(*cond, enum_variants, out);
            } else if is_synthetic_block_if_expr(&cond, &else_body, else_val.as_deref()) {
                out.extend(then_body);
                if let Some(v) = then_val {
                    if expr_diverges(&v, enum_variants) {
                        flatten_diverging_expr(*v, enum_variants, out);
                    } else {
                        emit_discard_expr(*v, out);
                    }
                }
            } else {
                push_tail_expr_as_stmt(
                    MirExpr::IfExpr {
                        cond,
                        then_body,
                        then_val,
                        else_body,
                        else_val,
                        ty,
                    },
                    out,
                );
            }
        }
        MirExpr::MatchExpr {
            scrutinee,
            scrutinee_ty,
            arms,
            ty,
        } => {
            if expr_diverges(&scrutinee, enum_variants) {
                flatten_diverging_expr(*scrutinee, enum_variants, out);
            } else {
                push_tail_expr_as_stmt(
                    MirExpr::MatchExpr {
                        scrutinee,
                        scrutinee_ty,
                        arms,
                        ty,
                    },
                    out,
                );
            }
        }
        MirExpr::Field { base, .. }
        | MirExpr::Swizzle { base, .. }
        | MirExpr::Cast { expr: base, .. }
        | MirExpr::Unary { expr: base, .. }
        | MirExpr::OptionSome { expr: base, .. }
        | MirExpr::InlineStrMethod { expr: base, .. }
        | MirExpr::GlobalTransformMethod { expr: base, .. } => {
            flatten_diverging_expr(*base, enum_variants, out);
        }
        MirExpr::Index { base, index, .. }
        | MirExpr::Binary {
            lhs: base,
            rhs: index,
            ..
        } => {
            if expr_diverges(&base, enum_variants) {
                flatten_diverging_expr(*base, enum_variants, out);
            } else {
                emit_discard_expr(*base, out);
                flatten_diverging_expr(*index, enum_variants, out);
            }
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            if expr_diverges(&expr, enum_variants) {
                flatten_diverging_expr(*expr, enum_variants, out);
            } else {
                emit_discard_expr(*expr, out);
                if let Some(d) = default {
                    flatten_diverging_expr(*d, enum_variants, out);
                }
            }
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for e in elems {
                if expr_diverges(&e, enum_variants) {
                    flatten_diverging_expr(e, enum_variants, out);
                    break;
                }
                emit_discard_expr(e, out);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, e) in field_writes {
                if expr_diverges(&e, enum_variants) {
                    flatten_diverging_expr(e, enum_variants, out);
                    break;
                }
                emit_discard_expr(e, out);
            }
        }
        MirExpr::QueryExpr(q) => flatten_diverging_query(*q, enum_variants, out),
        other => emit_discard_expr(other, out),
    }
}

fn flatten_lvalue_diverging(
    lv: &mut MirLValue,
    enum_variants: &dyn EnumVariantLookup,
    out: &mut Vec<MirStmt>,
) {
    match lv {
        MirLValue::Field { base, .. } => flatten_lvalue_diverging(base, enum_variants, out),
        MirLValue::Index { base, index, .. } => {
            if lvalue_diverges(base, enum_variants) {
                flatten_lvalue_diverging(base, enum_variants, out);
            } else {
                let idx = std::mem::replace(index.as_mut(), MirExpr::Literal(MirConst::Unit));
                flatten_diverging_expr(idx, enum_variants, out);
            }
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
    }
}

fn lvalue_diverges(lv: &MirLValue, enum_variants: &dyn EnumVariantLookup) -> bool {
    match lv {
        MirLValue::Field { base, .. } => lvalue_diverges(base, enum_variants),
        MirLValue::Index { base, index, .. } => {
            lvalue_diverges(base, enum_variants) || expr_diverges(index, enum_variants)
        }
        MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => false,
    }
}

fn spawn_diverges(sp: &MirSpawn, enum_variants: &dyn EnumVariantLookup) -> bool {
    sp.comps.iter().any(|c| {
        c.field_writes
            .iter()
            .any(|(_, e)| expr_diverges(e, enum_variants))
    }) || sp
        .children
        .iter()
        .any(|ch| spawn_diverges(ch, enum_variants))
}

fn flatten_spawn_diverging(
    sp: &mut MirSpawn,
    enum_variants: &dyn EnumVariantLookup,
    out: &mut Vec<MirStmt>,
) {
    for c in &mut sp.comps {
        for (_, e) in &mut c.field_writes {
            let owned = std::mem::replace(e, MirExpr::Literal(MirConst::Unit));
            if expr_diverges(&owned, enum_variants) {
                flatten_diverging_expr(owned, enum_variants, out);
                return;
            }
            emit_discard_expr(owned, out);
        }
    }
    for ch in &mut sp.children {
        if spawn_diverges(ch, enum_variants) {
            flatten_spawn_diverging(ch, enum_variants, out);
            return;
        }
        emit_discard_spawn(ch, out);
    }
}

fn emit_discard_spawn(sp: &mut MirSpawn, out: &mut Vec<MirStmt>) {
    for c in &mut sp.comps {
        for (_, e) in &mut c.field_writes {
            let owned = std::mem::replace(e, MirExpr::Literal(MirConst::Unit));
            emit_discard_expr(owned, out);
        }
    }
    for ch in &mut sp.children {
        emit_discard_spawn(ch, out);
    }
}

fn sync_and_compact_queries(body: &mut [MirStmt], queries: &mut Vec<MirQueryChain>) {
    if queries.is_empty() {
        return;
    }
    fn collect_stmt_q(stmt: &MirStmt, seen: &mut BTreeMap<u32, MirQueryChain>) {
        match stmt {
            MirStmt::QueryChain(q) => collect_query(q, seen),
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => collect_expr_q(expr, seen),
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                collect_expr_q(expr, seen);
                if let Some(eb) = else_body {
                    eb.iter().for_each(|s| collect_stmt_q(s, seen));
                }
            }
            MirStmt::Assign { target, expr, .. } => {
                collect_lv_q(target, seen);
                collect_expr_q(expr, seen);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                collect_expr_q(src, seen);
                collect_expr_q(dst, seen);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    collect_expr_q(t, seen);
                }
                collect_expr_q(payload, seen);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                args.iter().for_each(|a| collect_expr_q(a, seen));
            }
            MirStmt::Spawn(sp) => collect_spawn_q(sp, seen),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                collect_expr_q(start, seen);
                collect_expr_q(end, seen);
                collect_spawn_q(item, seen);
            }
            MirStmt::Insert { entity, comps, .. } => {
                collect_expr_q(entity, seen);
                for c in comps {
                    for (_, e) in &c.field_writes {
                        collect_expr_q(e, seen);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_expr_q(cond, seen);
                then_body.iter().for_each(|s| collect_stmt_q(s, seen));
                else_body.iter().for_each(|s| collect_stmt_q(s, seen));
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                collect_expr_q(scrutinee, seen);
                for (_, b) in arms {
                    b.iter().for_each(|s| collect_stmt_q(s, seen));
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                collect_expr_q(start, seen);
                collect_expr_q(end, seen);
                body.iter().for_each(|s| collect_stmt_q(s, seen));
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::StopPropagation
            | MirStmt::Return(None) => {}
        }
    }
    fn collect_query(q: &MirQueryChain, seen: &mut BTreeMap<u32, MirQueryChain>) {
        seen.insert(q.query_idx, q.clone());
        if let Some(nt) = &q.named_target {
            collect_expr_q(nt, seen);
        }
        if let Some(et) = &q.entity_target {
            collect_expr_q(et, seen);
        }
        if let Some(rt) = &q.relation_target {
            collect_expr_q(&rt.target_expr, seen);
        }
        if let Some(f) = &q.filter {
            collect_expr_q(f, seen);
        }
        match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                body.iter().for_each(|s| collect_stmt_q(s, seen));
            }
            MirSink::SpawnBatch { item, .. } => collect_spawn_q(item, seen),
            MirSink::Trigger {
                payload, target, ..
            } => {
                if let Some(t) = target {
                    collect_expr_q(t, seen);
                }
                collect_expr_q(payload, seen);
            }
            MirSink::SendMsg { payload, .. } | MirSink::Any { expr: payload } => {
                collect_expr_q(payload, seen);
            }
            MirSink::Reduce { init, expr, .. } => {
                collect_expr_q(init, seen);
                collect_expr_q(expr, seen);
            }
            MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
        }
    }
    fn collect_spawn_q(sp: &MirSpawn, seen: &mut BTreeMap<u32, MirQueryChain>) {
        for c in &sp.comps {
            for (_, e) in &c.field_writes {
                collect_expr_q(e, seen);
            }
        }
        for ch in &sp.children {
            collect_spawn_q(ch, seen);
        }
    }
    fn collect_lv_q(lv: &MirLValue, seen: &mut BTreeMap<u32, MirQueryChain>) {
        match lv {
            MirLValue::Field { base, .. } => collect_lv_q(base, seen),
            MirLValue::Index { base, index, .. } => {
                collect_lv_q(base, seen);
                collect_expr_q(index, seen);
            }
            MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
        }
    }
    fn collect_expr_q(expr: &MirExpr, seen: &mut BTreeMap<u32, MirQueryChain>) {
        match expr {
            MirExpr::QueryExpr(q) => collect_query(q, seen),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                collect_expr_q(cond, seen);
                then_body.iter().for_each(|s| collect_stmt_q(s, seen));
                if let Some(v) = then_val {
                    collect_expr_q(v, seen);
                }
                else_body.iter().for_each(|s| collect_stmt_q(s, seen));
                if let Some(v) = else_val {
                    collect_expr_q(v, seen);
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                collect_expr_q(scrutinee, seen);
                for (_, b, v) in arms {
                    b.iter().for_each(|s| collect_stmt_q(s, seen));
                    if let Some(ve) = v {
                        collect_expr_q(ve, seen);
                    }
                }
            }
            MirExpr::Field { base, .. }
            | MirExpr::Swizzle { base, .. }
            | MirExpr::Cast { expr: base, .. }
            | MirExpr::Unary { expr: base, .. }
            | MirExpr::OptionSome { expr: base, .. }
            | MirExpr::InlineStrMethod { expr: base, .. }
            | MirExpr::GlobalTransformMethod { expr: base, .. } => collect_expr_q(base, seen),
            MirExpr::Index { base, index, .. } => {
                collect_expr_q(base, seen);
                collect_expr_q(index, seen);
            }
            MirExpr::Binary { lhs, rhs, .. } => {
                collect_expr_q(lhs, seen);
                collect_expr_q(rhs, seen);
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                collect_expr_q(expr, seen);
                if let Some(d) = default {
                    collect_expr_q(d, seen);
                }
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                elems.iter().for_each(|e| collect_expr_q(e, seen));
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                field_writes
                    .iter()
                    .for_each(|(_, e)| collect_expr_q(e, seen));
            }
            MirExpr::FrameTimeWrappedSecs { period, .. } => collect_expr_q(period, seen),
            _ => {}
        }
    }
    fn remap_stmt_q(stmt: &mut MirStmt, remap: &HashMap<u32, u32>) {
        match stmt {
            MirStmt::QueryChain(q) => remap_query(q, remap),
            MirStmt::Let { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Despawn { entity: expr }
            | MirStmt::Remove { entity: expr, .. }
            | MirStmt::Return(Some(expr))
            | MirStmt::Assert { cond: expr, .. } => remap_expr_q(expr, remap),
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                remap_expr_q(expr, remap);
                if let Some(eb) = else_body {
                    eb.iter_mut().for_each(|s| remap_stmt_q(s, remap));
                }
            }
            MirStmt::Assign { target, expr, .. } => {
                remap_lv_q(target, remap);
                remap_expr_q(expr, remap);
            }
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                remap_expr_q(src, remap);
                remap_expr_q(dst, remap);
            }
            MirStmt::Trigger {
                target, payload, ..
            } => {
                if let Some(t) = target {
                    remap_expr_q(t, remap);
                }
                remap_expr_q(payload, remap);
            }
            MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                args.iter_mut().for_each(|a| remap_expr_q(a, remap));
            }
            MirStmt::Spawn(sp) => remap_spawn_q(sp, remap),
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                remap_expr_q(start, remap);
                remap_expr_q(end, remap);
                remap_spawn_q(item, remap);
            }
            MirStmt::Insert { entity, comps, .. } => {
                remap_expr_q(entity, remap);
                for c in comps {
                    for (_, e) in &mut c.field_writes {
                        remap_expr_q(e, remap);
                    }
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                remap_expr_q(cond, remap);
                then_body.iter_mut().for_each(|s| remap_stmt_q(s, remap));
                else_body.iter_mut().for_each(|s| remap_stmt_q(s, remap));
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                remap_expr_q(scrutinee, remap);
                for (_, b) in arms {
                    b.iter_mut().for_each(|s| remap_stmt_q(s, remap));
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                remap_expr_q(start, remap);
                remap_expr_q(end, remap);
                body.iter_mut().for_each(|s| remap_stmt_q(s, remap));
            }
            MirStmt::SetState { .. }
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::StopPropagation
            | MirStmt::Return(None) => {}
        }
    }
    fn remap_query(q: &mut MirQueryChain, remap: &HashMap<u32, u32>) {
        if let Some(&new_idx) = remap.get(&q.query_idx) {
            q.query_idx = new_idx;
        }
        if let Some(nt) = &mut q.named_target {
            remap_expr_q(nt, remap);
        }
        if let Some(et) = &mut q.entity_target {
            remap_expr_q(et, remap);
        }
        if let Some(rt) = &mut q.relation_target {
            remap_expr_q(&mut rt.target_expr, remap);
        }
        if let Some(f) = &mut q.filter {
            remap_expr_q(f, remap);
        }
        match &mut q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                body.iter_mut().for_each(|s| remap_stmt_q(s, remap));
            }
            MirSink::SpawnBatch { item, .. } => remap_spawn_q(item, remap),
            MirSink::Trigger {
                payload, target, ..
            } => {
                if let Some(t) = target {
                    remap_expr_q(t, remap);
                }
                remap_expr_q(payload, remap);
            }
            MirSink::SendMsg { payload, .. } | MirSink::Any { expr: payload } => {
                remap_expr_q(payload, remap);
            }
            MirSink::Reduce { init, expr, .. } => {
                remap_expr_q(init, remap);
                remap_expr_q(expr, remap);
            }
            MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
        }
    }
    fn remap_spawn_q(sp: &mut MirSpawn, remap: &HashMap<u32, u32>) {
        for c in &mut sp.comps {
            for (_, e) in &mut c.field_writes {
                remap_expr_q(e, remap);
            }
        }
        for ch in &mut sp.children {
            remap_spawn_q(ch, remap);
        }
    }
    fn remap_lv_q(lv: &mut MirLValue, remap: &HashMap<u32, u32>) {
        match lv {
            MirLValue::QueryCol { query_idx, .. } => {
                if let Some(&new_idx) = remap.get(query_idx) {
                    *query_idx = new_idx;
                }
            }
            MirLValue::Field { base, .. } => remap_lv_q(base, remap),
            MirLValue::Index { base, index, .. } => {
                remap_lv_q(base, remap);
                remap_expr_q(index, remap);
            }
            MirLValue::Local { .. } | MirLValue::Res { .. } => {}
        }
    }
    fn remap_expr_q(expr: &mut MirExpr, remap: &HashMap<u32, u32>) {
        match expr {
            MirExpr::QueryExpr(q) => remap_query(q, remap),
            MirExpr::QueryEntity(qi)
            | MirExpr::QueryColRead { query_idx: qi, .. }
            | MirExpr::QueryOptIsSome { query_idx: qi, .. } => {
                if let Some(&new_idx) = remap.get(qi) {
                    *qi = new_idx;
                }
            }
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                remap_expr_q(cond, remap);
                then_body.iter_mut().for_each(|s| remap_stmt_q(s, remap));
                if let Some(v) = then_val {
                    remap_expr_q(v, remap);
                }
                else_body.iter_mut().for_each(|s| remap_stmt_q(s, remap));
                if let Some(v) = else_val {
                    remap_expr_q(v, remap);
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                remap_expr_q(scrutinee, remap);
                for (_, b, v) in arms {
                    b.iter_mut().for_each(|s| remap_stmt_q(s, remap));
                    if let Some(ve) = v {
                        remap_expr_q(ve, remap);
                    }
                }
            }
            MirExpr::Field { base, .. }
            | MirExpr::Swizzle { base, .. }
            | MirExpr::Cast { expr: base, .. }
            | MirExpr::Unary { expr: base, .. }
            | MirExpr::OptionSome { expr: base, .. }
            | MirExpr::InlineStrMethod { expr: base, .. }
            | MirExpr::GlobalTransformMethod { expr: base, .. } => remap_expr_q(base, remap),
            MirExpr::Index { base, index, .. } => {
                remap_expr_q(base, remap);
                remap_expr_q(index, remap);
            }
            MirExpr::Binary { lhs, rhs, .. } => {
                remap_expr_q(lhs, remap);
                remap_expr_q(rhs, remap);
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                remap_expr_q(expr, remap);
                if let Some(d) = default {
                    remap_expr_q(d, remap);
                }
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                elems.iter_mut().for_each(|e| remap_expr_q(e, remap));
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                field_writes
                    .iter_mut()
                    .for_each(|(_, e)| remap_expr_q(e, remap));
            }
            MirExpr::FrameTimeWrappedSecs { period, .. } => remap_expr_q(period, remap),
            _ => {}
        }
    }

    let mut seen = BTreeMap::new();
    body.iter().for_each(|s| collect_stmt_q(s, &mut seen));
    if seen.len() == queries.len() {
        for (idx, q) in seen {
            if let Some(slot) = queries.get_mut(idx as usize) {
                *slot = q;
            }
        }
        return;
    }
    let mut remap = HashMap::new();
    let mut compacted = Vec::with_capacity(seen.len());
    for (new_idx, (old_idx, mut q)) in seen.into_iter().enumerate() {
        remap.insert(old_idx, new_idx as u32);
        q.query_idx = new_idx as u32;
        compacted.push(q);
    }
    body.iter_mut().for_each(|s| remap_stmt_q(s, &remap));
    for q in &mut compacted {
        remap_query(q, &remap);
    }
    *queries = compacted;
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
    when: Option<MirWhenCond>,
}

fn combine_when_and(a: Option<MirWhenCond>, b: Option<MirWhenCond>) -> Option<MirWhenCond> {
    match (a, b) {
        (Some(l), Some(r)) => Some(MirWhenCond::And(Box::new(l), Box::new(r))),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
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
            when: combine_when_and(self.when.clone(), w),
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
                let (when_state, when_cond) = if once_phase.is_some() {
                    (None, None)
                } else {
                    match eff.when {
                        Some(MirWhenCond::InState { state, variant })
                            if !matches!(eff.schedule, "OnEnter" | "OnExit") =>
                        {
                            (Some((state, variant)), None)
                        }
                        Some(other) => (None, Some(other)),
                        None => (None, None),
                    }
                };
                out.push(MirScheduleEntry {
                    system: sys_name,
                    is_extern_sys,
                    schedule: eff.schedule.to_owned(),
                    set_name: eff.set_name,
                    before_set: eff.before,
                    after_set: eff.after,
                    schedule_state: eff.schedule_state,
                    when_state,
                    when_cond,
                    once_phase,
                });
            }
        }
    }
}

/// Lowers a validated `when` condition CST expression into [`MirWhenCond`].
fn lower_when_expr(expr: &ExprRef, ctx: &SemaCtx<'_>) -> Option<MirWhenCond> {
    let ExprRef::Node(n) = expr else {
        return None;
    };
    match n.kind() {
        SyntaxKind::InStateExpr => first_child(n, SyntaxKind::Path)
            .and_then(|p| resolve_state_var(ctx, &path_text(&p)))
            .map(|(state, variant)| MirWhenCond::InState { state, variant }),
        SyntaxKind::ParenExpr => nth_expr_child(n, 0).and_then(|e| lower_when_expr(&e, ctx)),
        SyntaxKind::UnaryExpr => nth_expr_child(n, 0)
            .and_then(|e| lower_when_expr(&e, ctx))
            .map(|c| MirWhenCond::Not(Box::new(c))),
        SyntaxKind::BinaryExpr => {
            let (Some(lhs), Some(rhs)) = two_expr_children(n) else {
                return None;
            };
            let l = Box::new(lower_when_expr(&lhs, ctx)?);
            let r = Box::new(lower_when_expr(&rhs, ctx)?);
            match binary_op_kind(n) {
                Some(SyntaxKind::AndAnd) => Some(MirWhenCond::And(l, r)),
                Some(SyntaxKind::OrOr) => Some(MirWhenCond::Or(l, r)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Extracts `(before, after, when_cond)` schedule modifiers attached to `node`.
fn read_sched_mods(
    node: &SyntaxNode,
    ctx: &SemaCtx<'_>,
) -> (Option<String>, Option<String>, Option<MirWhenCond>) {
    let (mut before, mut after, mut when_cond) = (None, None, None);
    for m in children_of(node, SyntaxKind::SchedMod) {
        match first_token_text(&m).as_str() {
            "before" => before = first_child(&m, SyntaxKind::Path).map(|p| path_text(&p)),
            "after" => after = first_child(&m, SyntaxKind::Path).map(|p| path_text(&p)),
            "when" => {
                if let Some(expr) = nth_expr_child(&m, 0) {
                    let cur = lower_when_expr(&expr, ctx);
                    when_cond = combine_when_and(when_cond, cur);
                }
            }
            _ => {}
        }
    }
    (before, after, when_cond)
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
            ConstVal::SparseArray {
                elem_ty,
                len,
                default,
                entries,
            } => {
                let def = MirExpr::from(default.as_ref());
                if entries.is_empty() {
                    MirExpr::ConstructArray {
                        elem_ty: elem_ty.clone(),
                        elems: vec![def],
                        repeat: Some(*len),
                    }
                } else {
                    let mut elems = vec![def; *len as usize];
                    for (idx, val) in entries {
                        if let Some(slot) = elems.get_mut(*idx as usize) {
                            *slot = MirExpr::from(val);
                        }
                    }
                    MirExpr::ConstructArray {
                        elem_ty: elem_ty.clone(),
                        elems,
                        repeat: None,
                    }
                }
            }
            ConstVal::Struct {
                ty,
                bytes,
                field_writes,
            } => {
                if let MirType::TaggedEnum { size, variants, .. } = ty {
                    let disc = bytes.first().copied().unwrap_or(0);
                    let variant = variants
                        .iter()
                        .find(|v| v.discriminant == disc)
                        .map_or_else(String::new, |v| v.name.clone());
                    MirExpr::TaggedEnumLit {
                        ty: ty.clone(),
                        variant,
                        discriminant: disc,
                        size: *size,
                        default_bytes: bytes.clone(),
                        field_writes: field_writes
                            .iter()
                            .map(|(o, v)| (*o, MirExpr::from(v)))
                            .collect(),
                    }
                } else {
                    MirExpr::ConstructStruct {
                        ty: ty.clone(),
                        default_bytes: bytes.clone(),
                        field_writes: field_writes
                            .iter()
                            .map(|(o, v)| (*o, MirExpr::from(v)))
                            .collect(),
                    }
                }
            }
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

fn merge_spawn_comp(comps: &mut Vec<MirSpawnComp>, incoming: MirSpawnComp) {
    if let Some(existing) = comps.iter_mut().find(|c| c.comp_name == incoming.comp_name) {
        if incoming.size == 0 {
            return;
        }
        for (off, expr) in incoming.field_writes {
            if let Some(slot) = existing.field_writes.iter_mut().find(|(eo, _)| *eo == off) {
                slot.1 = expr;
            } else {
                existing.field_writes.push((off, expr));
            }
        }
    } else {
        comps.push(incoming);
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
        relation_target: None,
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
        observers: Vec::new(),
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

#[derive(Clone, Debug)]
enum LowerClosureParam {
    Single(String),
    Tuple(Vec<Option<String>>),
}

fn extract_closure_bindings(node: &SyntaxNode) -> Vec<LowerClosureParam> {
    let mut in_pipes = false;
    let mut out = Vec::new();
    for el in node.children_with_tokens() {
        match el {
            rowan::NodeOrToken::Token(t) => {
                if !in_pipes && t.kind() == SyntaxKind::OrOr {
                    return Vec::new();
                }
                if t.kind() == SyntaxKind::Pipe {
                    if in_pipes {
                        break;
                    }
                    in_pipes = true;
                } else if in_pipes && t.kind() == SyntaxKind::Ident {
                    out.push(LowerClosureParam::Single(t.text().to_owned()));
                }
            }
            rowan::NodeOrToken::Node(n)
                if in_pipes && n.kind() == SyntaxKind::ClosureTupleParam =>
            {
                let names = tokens_non_trivia(&n)
                    .into_iter()
                    .filter(|t| t.kind() == SyntaxKind::Ident)
                    .map(|t| (t.text() != "_").then(|| t.text().to_owned()))
                    .collect();
                out.push(LowerClosureParam::Tuple(names));
            }
            rowan::NodeOrToken::Node(_) => {}
        }
    }
    out
}

fn scope_from_closure_param(
    param: Option<&LowerClosureParam>,
    base: &LowerQueryScope,
) -> LowerQueryScope {
    match param {
        Some(LowerClosureParam::Single(c)) => LowerQueryScope {
            cursor_name: c.clone(),
            destructured: None,
            ..base.clone()
        },
        Some(LowerClosureParam::Tuple(names)) => LowerQueryScope {
            cursor_name: String::new(),
            destructured: Some(names.clone()),
            ..base.clone()
        },
        None => LowerQueryScope {
            cursor_name: String::new(),
            destructured: None,
            ..base.clone()
        },
    }
}

fn single_result_ty(terms: &[MirQueryTerm]) -> MirType {
    let mut elem_tys: Vec<MirType> = terms
        .iter()
        .filter(|t| t.binding.is_some())
        .map(|t| {
            if matches!(t.access, MirQueryAccess::OptRead | MirQueryAccess::OptWrite) {
                MirType::Option(Box::new(t.ty.clone()))
            } else {
                t.ty.clone()
            }
        })
        .collect();
    let inner = if elem_tys.len() == 1 {
        elem_tys.pop().unwrap_or(MirType::Unit)
    } else {
        MirType::Tuple(elem_tys)
    };
    MirType::Option(Box::new(inner))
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
    if matches!(txt.as_str(), "_" | "None" | "Some" | "true" | "false") || txt.contains("::") {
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

fn unwrap_parens_node(mut node: SyntaxNode) -> SyntaxNode {
    while node.kind() == SyntaxKind::ParenExpr {
        let Some(ExprRef::Node(inner)) = nth_expr_child(&node, 0) else {
            break;
        };
        node = inner;
    }
    node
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
        MirExpr::ExternFnCall { .. } | MirExpr::HelperFnCall { .. } => {
            let ty = expr.ty();
            out.push(MirStmt::Let {
                name: "_".into(),
                ty,
                mutable: false,
                expr,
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
