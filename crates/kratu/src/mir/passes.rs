//! Four zero-magic ECS MIR optimization passes and generic MIR traversal visitors.
//!
//! # Intent
//! Transform lowered structured MIR into an execution-ready ECS plan—hoisting invariant
//! singleton loads, enabling safe `FOR_EACH_PAR` parallelism, computing exact `Changed<T>`
//! dirty-column masks, detecting `ParamSet` conflicts, coalescing spawn loops, and indexing
//! `TempSlot` parent-child trees—all transparently without hidden runtime magic.
//!
//! # How It Delivers
//! After `crate::mir::lower` lowers the CST + semantic side-tables into a [`MirModule`],
//! [`run_passes`] (or [`run_passes_with_profile`] for Release/transpile stripping) runs
//! **four deterministic, zero-magic ECS passes** over every [`super::MirSystem`] and
//! [`super::MirObserver`], syncing `queries[q.query_idx]` after each pass via `sync_queries`:
//!
//! ```text
//!   MirModule (from mir::lower)
//!       │
//!       ├──[Release only]──► ReleaseStripper  (strip `debug::gizmo_*` & `.probe(...)`)
//!       ├──► Pass 1: Chunk-Loop Fusion, Invariant Hoisting & Auto-@par   ──► sync_queries
//!       ├──► Pass 2: Selective Changed<T> Dirty Mask & Lazy entity_get   ──► sync_queries
//!       ├──► Pass 3: Static FilteredAccessSet / ParamSet & Disjointness  ──► sync_queries
//!       └──► Pass 4: SpawnBatch Coalescing & 1-Based TempSlot Assignment ──► sync_queries
//! ```
//!
//! # Constraints & Order of Operations
//! - **Pass order is strict (`1 -> 2 -> 3 -> 4`):** Pass 1 sets `col_idx` (`<= 62`) and `parallel`
//!   before Pass 2 records written `col_idx` bits into `selective_dirty_cols`, Pass 3 disables
//!   `parallel` on conflicting `ParamSet` queries, and Pass 4 coalesces `ForRange` spawn loops
//!   and assigns `TempSlot` IDs.
//! - **Sync invariant:** `sync_queries` runs after every pass so embedded `QueryChain`/`QueryExpr`
//!   nodes and `MirSystem::queries` / `MirObserver::queries` never diverge.
//!
//! # Outcomes
//! Downstream backends (`cranelift-jit` and standalone Bevy Rust transpilation) read precomputed
//! `parallel`, `selective_dirty_cols`, `lazy_mut`, `needs_param_set`, `SpawnBatch`, and
//! `temp_slot` flags directly.
//!
//! # Example
//! ```
//! use kratu::mir::{BuildProfile, MirSink, passes};
//!
//! let parsed = kratu::parse("module ex;\ncomponent Hp { v: f32 = 100.0 }\nsys heal { query(h: &mut Hp).update(|c| { c.h.v += 1.0; }); }\nschedule Update { heal }\n");
//! let mut mir = kratu::analyze(&parsed, &kratu::HostSchema::default()).unwrap();
//! passes::run_passes_with_profile(&mut mir, BuildProfile::Release).unwrap();
//! assert!(matches!(&mir.systems[0].queries[0].sink, MirSink::Update { selective_dirty_cols, .. } if selective_dirty_cols == &[0]));
//! ```
//!
//! # The 4 Zero-Magic ECS Passes (Before / After Guide)
//!
//! ## Pass 1 — Chunk-Loop Fusion, Loop-Invariant Hoisting & Auto-`@par`
//!
//! **Why:** Slot 2 `for_each_chunk` uses a `u64` dirty mask (`0..=62` for columns, bit `63` for
//! `CHUNK_STOP`), so queries cannot exceed 63 data columns (`E0203`). Reading immutable singleton
//! resources inside a per-entity closure redundantly loads via Slot 4 `res_ptr` on every row, and
//! running pure mutations sequentially leaves Bevy's `ComputeTaskPool` idle.
//!
//! 1. Re-indexes `term_idx` / `col_idx` and emits `E0203` if `col_count > 63`.
//! 2. Hoists immutable `ResRead` and `Field(ResRead)` (`<= 16 B`) out of `.filter(...)` and sink
//!    closures into `let __kratu_hoist_N = ...;` immediately before the query, preserving
//!    short-circuit (`&&`/`||`) and loop-local (`spawn_batch`) evaluation boundaries.
//! 3. Enables `parallel = true` (`FOR_EACH_PAR`) **only** on non-message, non-`.entity(...)`
//!    `.update` / `.count` / `.any` chains with zero `&mut Res`, zero ECS commands, and zero
//!    nested queries.
//! 4. In [`BuildProfile::Release`], strips [`MirStmt::DebugGizmo`] and `.probe(...)` labels.
//!
//! ```text
//! BEFORE Pass 1:
//!   query(tf: &mut Transform).update(|c| { c.tf.translation.y += time.dt; }) // parallel=false
//!
//! AFTER Pass 1:
//!   let __kratu_hoist_1 = time.dt;                                           // loaded once
//!   query(tf: &mut Transform).update(|c| { c.tf.translation.y += __kratu_hoist_1; }) // PAR
//! ```
//!
//! ## Pass 2 — Selective `Changed<T>` Marking & Lazy `entity_get`
//!
//! **Why:** Marking every `&mut T` column dirty on every chunk visit falsely triggers Bevy
//! `Changed<T>` / `Column::get_summary_tick()` observers on filtered-out rows or read-only paths.
//! For `.entity(target)` queries, Slot 5 `entity_get(..., is_mut = 1)` stamps change ticks, so
//! reads/guards should stay `is_mut = 0` and only written columns should escalate lazily.
//!
//! 1. Collects the exact sorted set of `col_idx` columns appearing in [`MirLValue::QueryCol`]
//!    assignments inside each `.update` body into `MirSink::Update::selective_dirty_cols`.
//! 2. On `.entity(target)` queries, sets `term.lazy_mut = true` only for `Write`/`OptWrite` terms
//!    present in `selective_dirty_cols`.
//!
//! ```text
//! BEFORE Pass 2:
//!   query(hp: &mut Health, sh: ?&mut Shield).entity(target).update(|c| {
//!       if c.hp.current > 0.0 { c.hp.current -= 10.0; } // `sh` never written
//!   })
//! AFTER Pass 2:
//!   selective_dirty_cols = [0], hp.lazy_mut = true, sh.lazy_mut = false
//! ```
//!
//! ## Pass 3 — Static `FilteredAccessSet` / `ParamSet` Inference & Nested Disjointness
//!
//! **Why:** Two top-level queries in one system touching the same component (with at least one
//! writer) would panic in Bevy unless wrapped in `ParamSet` on Rust transpile, and nested
//! `.entity(id)` queries must never alias an outer mutable borrow (`E0201`). Optional `?&T` /
//! `?&mut T` columns lower to [`MirExpr::QueryOptIsSome`] guards so backends can hoist per-chunk
//! null checks outside inner row loops, avoiding per-row branch mispredictions.
//!
//! 1. Pairwise-checks top-level non-message, non-`.entity(...)` queries with Bevy-style
//!    `With`/`Without` archetype disjointness; overlapping queries get `needs_param_set = true`
//!    and `parallel = false`.
//! 2. Verifies nested queries do not alias any enclosing `Write`/`OptWrite` component (`E0201`).
//!
//! ```text
//! BEFORE Pass 3:
//!   query(p: &mut Pos).update(...); query(p: &Pos).count();  // conflicts on Pos
//! AFTER Pass 3:
//!   both queries tagged `needs_param_set = true, parallel = false`
//! ```
//!
//! ## Pass 4 — `SpawnBatch` Coalescing & 1-Based `TempSlot` Assignment
//!
//! **Why:** A child-free `for i in a..b { spawn { ... }; }` loop lowers into a single 16 B-aligned
//! `CmdOpcode::SpawnBatch` record (JIT) or `commands.spawn_batch(...)` (Rust). Nested
//! `spawn { ... children [...] }` trees need monotonic 1-based `TempSlot` IDs so `CmdBuf` replay
//! attaches `ChildOf(parent)` in one pass with zero round-trips.
//!
//! ```text
//! BEFORE Pass 4:
//!   for i in 0..4 { spawn { Pos { v: vec3::UP } }; }
//!   spawn { Root, children [ spawn { Child } ] }       // temp_slot = None
//! AFTER Pass 4:
//!   spawn_batch(0..4, |i| { Pos { v: vec3::UP } })
//!   spawn { Root, children [ spawn { Child } ] }       // Root.temp_slot = Some(1)
//! ```
//!
//! # Visitor Framework
//!
//! Both `MirVisit` (read-only) and `MirVisitMut` (in-place mutable) are generated from a single
//! exhaustive `define_mir_visitor!` macro so adding any new MIR variant produces a compile error
//! until handled, and each pass implements only its domain-specific hooks.

use std::collections::{HashMap, HashSet};

use super::types::{
    BinOp, BuildProfile, ExternParamMode, MirConst, MirExpr, MirLValue, MirModule, MirPattern,
    MirQueryAccess, MirQueryChain, MirResParam, MirSink, MirSpawn, MirStmt, MirType,
};
use crate::diagnostic::{Diagnostic, Severity};

// ============================================================================
// Public Entry Points
// ============================================================================

/// Executes the 4 zero-magic ECS MIR optimization passes under [`BuildProfile::Dev`].
pub fn run_passes(module: &mut MirModule) -> Result<(), Vec<Diagnostic>> {
    run_passes_with_profile(module, BuildProfile::Dev)
}

/// Executes the 4 zero-magic ECS MIR optimization passes under the specified [`BuildProfile`].
///
/// Keeps `queries[q.query_idx]` synchronized with every embedded [`MirStmt::QueryChain`] and
/// [`MirExpr::QueryExpr`] on every [`super::MirSystem`] and [`super::MirObserver`].
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn run_passes_with_profile(
    module: &mut MirModule,
    profile: BuildProfile,
) -> Result<(), Vec<Diagnostic>> {
    let mut diags = Vec::new();
    let res_ro: HashMap<String, bool> = module
        .resources
        .iter()
        .map(|r| (r.name.clone(), r.readonly))
        .collect();

    for sys in &mut module.systems {
        let _explicit_par = sys.is_par;
        run_body_passes(
            &mut sys.body,
            &mut sys.queries,
            &sys.params,
            &res_ro,
            profile,
            &mut diags,
        );
        sys.is_par = sys.queries.iter().any(|q| q.parallel)
            && sys
                .queries
                .iter()
                .all(|q| q.parallel || q.entity_target.is_some());
    }

    for obs in &mut module.observers {
        run_body_passes(
            &mut obs.body,
            &mut obs.queries,
            &obs.params,
            &res_ro,
            profile,
            &mut diags,
        );
    }

    if profile == BuildProfile::Release {
        for hf in &mut module.helper_fns {
            ReleaseStripper.visit_stmts(&mut hf.body);
        }
    }

    if diags.is_empty() { Ok(()) } else { Err(diags) }
}

/// Executes Passes 1–4 on a single system or observer body, syncing `queries` after each pass.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn run_body_passes(
    body: &mut Vec<MirStmt>,
    queries: &mut [MirQueryChain],
    params: &[MirResParam],
    res_ro: &HashMap<String, bool>,
    profile: BuildProfile,
    diags: &mut Vec<Diagnostic>,
) {
    let has_mut_res = params.iter().any(|p| p.mutable);
    let ro_flags: Vec<bool> = params
        .iter()
        .map(|p| !p.mutable || res_ro.get(&p.res_name).copied().unwrap_or(false))
        .collect();

    if profile == BuildProfile::Release {
        ReleaseStripper.visit_stmts(body);
    }

    let has_queries = !queries.is_empty();
    ChunkFusionAndHoistPass {
        ro_res: &ro_flags,
        has_mut_res,
        hoist_counter: 0,
        pre_hoist: Vec::new(),
        diags,
    }
    .visit_stmts(body);
    if has_queries {
        sync_queries(body, queries);
    }

    SelectiveDirtyPass.visit_stmts(body);
    if has_queries {
        sync_queries(body, queries);
    }

    infer_param_sets_and_disjointness(body, queries, diags);
    if has_queries {
        sync_queries(body, queries);
    }

    SpawnBatchAndTempSlotPass { next_slot: 1 }.visit_stmts(body);
    if has_queries {
        sync_queries(body, queries);
    }
}

/// Constructs a pass-level `Diagnostic` (`E0201` / `E0203`) when a MIR invariant fails.
fn pass_error(code: &'static str, msg: impl Into<String>, label: impl Into<String>) -> Diagnostic {
    Diagnostic {
        code,
        severity: Severity::Error,
        span: 0..0,
        message: msg.into(),
        label: label.into(),
        secondary: None,
        help: None,
    }
}

// ============================================================================
// Single-Source Exhaustive MIR Visitor Traits (`MirVisit` & `MirVisitMut`)
// ============================================================================

/// Generates paired immutable (`MirVisit`) and mutable (`MirVisitMut`) visitor traits plus
/// exhaustive `walk_*` helpers from one single source of truth.
macro_rules! define_mir_visitor {
    (
        trait $trait:ident,
        stmts_ty = $stmts_ty:ty,
        ref_mod = [$($m:tt)?],
        walk_stmts = $walk_stmts:ident,
        walk_stmt = $walk_stmt:ident,
        walk_lvalue = $walk_lvalue:ident,
        walk_spawn = $walk_spawn:ident,
        walk_query = $walk_query:ident,
        walk_sink = $walk_sink:ident,
        walk_expr = $walk_expr:ident,
    ) => {
        trait $trait: Sized {
            fn visit_stmts(&mut self, stmts: $stmts_ty) { $walk_stmts(self, stmts); }
            fn visit_stmt(&mut self, stmt: &$($m)? MirStmt) { $walk_stmt(self, stmt); }
            fn visit_expr(&mut self, expr: &$($m)? MirExpr) { $walk_expr(self, expr); }
            fn visit_lvalue(&mut self, lv: &$($m)? MirLValue) { $walk_lvalue(self, lv); }
            fn visit_spawn(&mut self, sp: &$($m)? MirSpawn) { $walk_spawn(self, sp); }
            fn visit_query(&mut self, q: &$($m)? MirQueryChain) { $walk_query(self, q); }
        }

        fn $walk_stmts<V: $trait>(v: &mut V, stmts: $stmts_ty) {
            for stmt in stmts {
                v.visit_stmt(stmt);
            }
        }

        fn $walk_stmt<V: $trait>(v: &mut V, stmt: &$($m)? MirStmt) {
            match stmt {
                MirStmt::QueryChain(q) => v.visit_query(q),
                MirStmt::Let { expr, .. }
                | MirStmt::SendMsg { payload: expr, .. }
                | MirStmt::Despawn { entity: expr }
                | MirStmt::Remove { entity: expr, .. }
                | MirStmt::Return(Some(expr))
                | MirStmt::Assert { cond: expr, .. } => v.visit_expr(expr),
                MirStmt::LetPat {
                    expr, else_body, ..
                } => {
                    v.visit_expr(expr);
                    if let Some(eb) = else_body {
                        v.visit_stmts(eb);
                    }
                }
                MirStmt::Assign { target, expr, .. } => {
                    v.visit_lvalue(target);
                    v.visit_expr(expr);
                }
                MirStmt::AddRelation { src, dst, .. }
                | MirStmt::RemoveRelation { src, dst, .. } => {
                    v.visit_expr(src);
                    v.visit_expr(dst);
                }
                MirStmt::Trigger { target, payload, .. } => {
                    if let Some(t) = target {
                        v.visit_expr(t);
                    }
                    v.visit_expr(payload);
                }
                MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
                    for a in args {
                        v.visit_expr(a);
                    }
                }
                MirStmt::Spawn(sp) => v.visit_spawn(sp),
                MirStmt::SpawnBatch { start, end, item, .. } => {
                    v.visit_expr(start);
                    v.visit_expr(end);
                    v.visit_spawn(item);
                }
                MirStmt::Insert { entity, comps } => {
                    v.visit_expr(entity);
                    for c in comps {
                        for (_, fw) in &$($m)? c.field_writes {
                            v.visit_expr(fw);
                        }
                    }
                }
                MirStmt::If { cond, then_body, else_body } => {
                    v.visit_expr(cond);
                    v.visit_stmts(then_body);
                    v.visit_stmts(else_body);
                }
                MirStmt::Match { scrutinee, arms, .. } => {
                    v.visit_expr(scrutinee);
                    for (_, body) in arms {
                        v.visit_stmts(body);
                    }
                }
                MirStmt::ForRange { start, end, body, .. } => {
                    v.visit_expr(start);
                    v.visit_expr(end);
                    v.visit_stmts(body);
                }
                MirStmt::SetState { .. }
                | MirStmt::Break
                | MirStmt::Continue
                | MirStmt::Return(None) => {}
            }
        }

        fn $walk_lvalue<V: $trait>(v: &mut V, lv: &$($m)? MirLValue) {
            match lv {
                MirLValue::Field { base, .. } => v.visit_lvalue(base),
                MirLValue::Index { base, index, .. } => {
                    v.visit_lvalue(base);
                    v.visit_expr(index);
                }
                MirLValue::Local { .. } | MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
            }
        }

        fn $walk_spawn<V: $trait>(v: &mut V, sp: &$($m)? MirSpawn) {
            for c in &$($m)? sp.comps {
                for (_, fw) in &$($m)? c.field_writes {
                    v.visit_expr(fw);
                }
            }
            for ch in &$($m)? sp.children {
                v.visit_spawn(ch);
            }
        }

        fn $walk_query<V: $trait>(v: &mut V, q: &$($m)? MirQueryChain) {
            if let Some(nt) = &$($m)? q.named_target {
                v.visit_expr(nt);
            }
            if let Some(et) = &$($m)? q.entity_target {
                v.visit_expr(et);
            }
            if let Some(f) = &$($m)? q.filter {
                v.visit_expr(f);
            }
            $walk_sink(v, &$($m)? q.sink);
        }

        fn $walk_sink<V: $trait>(v: &mut V, sink: &$($m)? MirSink) {
            match sink {
                MirSink::Update { body, .. } | MirSink::ForEach { body } => v.visit_stmts(body),
                MirSink::SpawnBatch { item, .. } => v.visit_spawn(item),
                MirSink::Trigger { payload, target, .. } => {
                    if let Some(t) = target {
                        v.visit_expr(t);
                    }
                    v.visit_expr(payload);
                }
                MirSink::SendMsg { payload, .. } => v.visit_expr(payload),
                MirSink::Reduce { init, expr, .. } => {
                    v.visit_expr(init);
                    v.visit_expr(expr);
                }
                MirSink::Any { expr } => v.visit_expr(expr),
                MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
            }
        }

        fn $walk_expr<V: $trait>(v: &mut V, expr: &$($m)? MirExpr) {
            match expr {
                MirExpr::QueryExpr(q) => v.visit_query(q),
                MirExpr::IfExpr {
                    cond,
                    then_body,
                    then_val,
                    else_body,
                    else_val,
                    ..
                } => {
                    v.visit_expr(cond);
                    v.visit_stmts(then_body);
                    if let Some(tv) = then_val {
                        v.visit_expr(tv);
                    }
                    v.visit_stmts(else_body);
                    if let Some(ev) = else_val {
                        v.visit_expr(ev);
                    }
                }
                MirExpr::MatchExpr { scrutinee, arms, .. } => {
                    v.visit_expr(scrutinee);
                    for (_, body, tail) in arms {
                        v.visit_stmts(body);
                        if let Some(tv) = tail {
                            v.visit_expr(tv);
                        }
                    }
                }
                MirExpr::Field { base, .. }
                | MirExpr::Swizzle { base, .. }
                | MirExpr::Unary { expr: base, .. }
                | MirExpr::Cast { expr: base, .. }
                | MirExpr::OptionSome { expr: base, .. }
                | MirExpr::InlineStrMethod { expr: base, .. }
                | MirExpr::GlobalTransformMethod { expr: base, .. } => v.visit_expr(base),
                MirExpr::OptionMethod { expr, default, .. } => {
                    v.visit_expr(expr);
                    if let Some(d) = default {
                        v.visit_expr(d);
                    }
                }
                MirExpr::Binary { lhs, rhs, .. }
                | MirExpr::Index { base: lhs, index: rhs, .. } => {
                    v.visit_expr(lhs);
                    v.visit_expr(rhs);
                }
                MirExpr::ConstructStruct { field_writes, .. }
                | MirExpr::TaggedEnumLit { field_writes, .. } => {
                    for (_, fw) in field_writes {
                        v.visit_expr(fw);
                    }
                }
                MirExpr::FrameTimeWrappedSecs { period, .. } => v.visit_expr(period),
                MirExpr::ConstructVec { elems, .. }
                | MirExpr::ConstructMat { elems }
                | MirExpr::ConstructArray { elems, .. }
                | MirExpr::ConstructTuple { elems, .. }
                | MirExpr::MathIntrinsic { args: elems, .. }
                | MirExpr::ExternFnCall { args: elems, .. }
                | MirExpr::HelperFnCall { args: elems, .. } => {
                    for e in elems {
                        v.visit_expr(e);
                    }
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
                | MirExpr::InputMethod { .. } => {}
            }
        }
    };
}

define_mir_visitor! {
    trait MirVisit,
    stmts_ty = &[MirStmt],
    ref_mod = [],
    walk_stmts = walk_stmts,
    walk_stmt = walk_stmt,
    walk_lvalue = walk_lvalue,
    walk_spawn = walk_spawn,
    walk_query = walk_query,
    walk_sink = walk_sink,
    walk_expr = walk_expr,
}

define_mir_visitor! {
    trait MirVisitMut,
    stmts_ty = &mut Vec<MirStmt>,
    ref_mod = [mut],
    walk_stmts = walk_stmts_mut,
    walk_stmt = walk_stmt_mut,
    walk_lvalue = walk_lvalue_mut,
    walk_spawn = walk_spawn_mut,
    walk_query = walk_query_mut,
    walk_sink = walk_sink_mut,
    walk_expr = walk_expr_mut,
}

// ============================================================================
// Query Table Sync & Release Stripping
// ============================================================================

/// Returns `true` if `chain` reads `QueryEntity` for its own `query_idx` or despawns matched entities.
pub(crate) fn query_uses_entity(chain: &MirQueryChain) -> bool {
    struct EntityFinder {
        target_q: u32,
        found: bool,
    }
    impl MirVisit for EntityFinder {
        fn visit_query(&mut self, q: &MirQueryChain) {
            if matches!(q.sink, MirSink::Despawn)
                || (q.query_idx == self.target_q
                    && matches!(q.sink, MirSink::Single { .. })
                    && q.terms.iter().any(|t| t.access == MirQueryAccess::Entity))
            {
                self.found = true;
            }
            if !self.found {
                walk_query(self, q);
            }
        }
        fn visit_expr(&mut self, expr: &MirExpr) {
            if self.found {
                return;
            }
            if let MirExpr::QueryEntity(qid) = expr
                && *qid == self.target_q
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = EntityFinder {
        target_q: chain.query_idx,
        found: false,
    };
    finder.visit_query(chain);
    finder.found
}

/// Mirrors every embedded [`MirQueryChain`] in `stmts` back into `queries[q.query_idx]`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
fn sync_queries(stmts: &[MirStmt], queries: &mut [MirQueryChain]) {
    if queries.is_empty() {
        return;
    }
    struct QuerySyncer<'a>(&'a mut [MirQueryChain]);
    impl MirVisit for QuerySyncer<'_> {
        fn visit_query(&mut self, q: &MirQueryChain) {
            if let Some(slot) = self.0.get_mut(q.query_idx as usize) {
                *slot = q.clone();
            }
            walk_query(self, q);
        }
    }
    QuerySyncer(queries).visit_stmts(stmts);
}

/// Strips dev-only [`MirStmt::DebugGizmo`] statements and `.probe(...)` labels in Release builds.
struct ReleaseStripper;

impl MirVisitMut for ReleaseStripper {
    fn visit_stmts(&mut self, stmts: &mut Vec<MirStmt>) {
        stmts.retain(|s| !matches!(s, MirStmt::DebugGizmo { .. }));
        walk_stmts_mut(self, stmts);
    }

    fn visit_query(&mut self, q: &mut MirQueryChain) {
        q.probe_label = None;
        walk_query_mut(self, q);
    }
}

// ============================================================================
// Pass 1: Chunk-Loop Fusion, Invariant Hoisting & Auto-@par
// ============================================================================

/// Pass 1 rewriter: validates column limits, hoists loop-invariant immutable resource reads
/// before queries, and computes `FOR_EACH_PAR` eligibility.
struct ChunkFusionAndHoistPass<'a> {
    ro_res: &'a [bool],
    has_mut_res: bool,
    hoist_counter: u32,
    /// Hoisted `let __kratu_hoist_N` bindings queued ahead of the current statement.
    pre_hoist: Vec<MirStmt>,
    diags: &'a mut Vec<Diagnostic>,
}

impl ChunkFusionAndHoistPass<'_> {
    /// Redirects `self.pre_hoist` to `buf` for the duration of `f`.
    fn with_hoist_buf<R>(&mut self, buf: &mut Vec<MirStmt>, f: impl FnOnce(&mut Self) -> R) -> R {
        std::mem::swap(&mut self.pre_hoist, buf);
        let res = f(self);
        std::mem::swap(&mut self.pre_hoist, buf);
        res
    }

    /// Visits `expr`, wrapping any emitted hoists in `if true { hoists; expr }` so they do not
    /// leak across short-circuit (`&&`/`||`) or per-row/loop boundaries.
    fn visit_expr_scoped(&mut self, expr: &mut MirExpr) {
        let mut local_hoist = Vec::new();
        self.with_hoist_buf(&mut local_hoist, |this| this.visit_expr(expr));
        if !local_hoist.is_empty() {
            let ty = expr.ty();
            let inner = std::mem::replace(expr, MirExpr::Literal(MirConst::Unit));
            *expr = MirExpr::IfExpr {
                cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                then_body: local_hoist,
                then_val: Some(Box::new(inner)),
                else_body: Vec::new(),
                else_val: None,
                ty,
            };
        }
    }

    /// Visits a `SpawnBatch` bundle template with per-field scoped hoisting.
    fn visit_spawn_scoped(&mut self, sp: &mut MirSpawn) {
        for c in &mut sp.comps {
            for (_, fw) in &mut c.field_writes {
                self.visit_expr_scoped(fw);
            }
        }
        for ch in &mut sp.children {
            self.visit_spawn_scoped(ch);
        }
    }
}

impl MirVisitMut for ChunkFusionAndHoistPass<'_> {
    fn visit_stmts(&mut self, stmts: &mut Vec<MirStmt>) {
        let mut i = 0;
        while i < stmts.len() {
            let mut stmt_hoist = Vec::new();
            self.with_hoist_buf(&mut stmt_hoist, |this| this.visit_stmt(&mut stmts[i]));
            let n = stmt_hoist.len();
            if n > 0 {
                stmts.splice(i..i, stmt_hoist);
            }
            i += n + 1;
        }
    }

    fn visit_stmt(&mut self, stmt: &mut MirStmt) {
        if let MirStmt::SpawnBatch {
            start, end, item, ..
        } = stmt
        {
            self.visit_expr(start);
            self.visit_expr(end);
            self.visit_spawn_scoped(item);
            return;
        }
        walk_stmt_mut(self, stmt);
    }

    fn visit_expr(&mut self, expr: &mut MirExpr) {
        match expr {
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                self.visit_expr(cond);
                self.visit_stmts(then_body);
                if let Some(tv) = then_val {
                    self.with_hoist_buf(then_body, |this| this.visit_expr(tv));
                }
                self.visit_stmts(else_body);
                if let Some(ev) = else_val {
                    self.with_hoist_buf(else_body, |this| this.visit_expr(ev));
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                self.visit_expr(scrutinee);
                for (_, body, tail) in arms {
                    self.visit_stmts(body);
                    if let Some(tv) = tail {
                        self.with_hoist_buf(body, |this| this.visit_expr(tv));
                    }
                }
            }
            MirExpr::Binary {
                op: BinOp::And | BinOp::Or,
                lhs,
                rhs,
                ..
            } => {
                self.visit_expr(lhs);
                self.visit_expr_scoped(rhs);
            }
            _ => walk_expr_mut(self, expr),
        }
    }

    fn visit_query(&mut self, q: &mut MirQueryChain) {
        // 1. Re-index `term_idx` / `col_idx` and enforce the 63-column ChunkView ABI limit.
        let (mut t_idx, mut c_idx) = (0u32, 0u32);
        for t in &mut q.terms {
            match t.access {
                MirQueryAccess::Entity => {
                    t.term_idx = None;
                    t.col_idx = None;
                }
                MirQueryAccess::With | MirQueryAccess::Without => {
                    t.term_idx = Some(t_idx);
                    t.col_idx = None;
                    t_idx += 1;
                }
                _ => {
                    t.term_idx = Some(t_idx);
                    t.col_idx = Some(c_idx);
                    t_idx += 1;
                    c_idx += 1;
                }
            }
        }
        if c_idx > 63 {
            self.diags.push(pass_error(
                "E0203",
                format!("query accesses {c_idx} columns (> 63 ABI limit)"),
                "exceeds 63-column limit",
            ));
        }

        // 2. Process outer query expressions (`filter` runs per row -> scoped hoisting).
        if let Some(nt) = &mut q.named_target {
            self.visit_expr(nt);
        }
        if let Some(et) = &mut q.entity_target {
            self.visit_expr(et);
        }
        if let Some(f) = &mut q.filter {
            self.visit_expr_scoped(f);
        }

        // 3. Hoist loop-invariant read-only `ResRead` / `Field(ResRead)` (<= 16 B) before `q`.
        if !self.ro_res.is_empty() {
            let mut hoister = ResHoister {
                ro_res: self.ro_res,
                counter: &mut self.hoist_counter,
                hoisted: &mut self.pre_hoist,
                cache: Vec::new(),
            };
            if let Some(f) = &mut q.filter {
                hoister.visit_expr(f);
            }
            walk_sink_mut(&mut hoister, &mut q.sink);
        }

        // 4. Recurse into the sink with per-row hoist boundaries.
        match &mut q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => self.visit_stmts(body),
            MirSink::SpawnBatch { item, .. } => self.visit_spawn_scoped(item),
            MirSink::Trigger {
                payload, target, ..
            } => {
                if let Some(t) = target {
                    self.visit_expr_scoped(t);
                }
                self.visit_expr_scoped(payload);
            }
            MirSink::SendMsg { payload, .. } => self.visit_expr_scoped(payload),
            MirSink::Reduce { init, expr, .. } => {
                self.visit_expr(init);
                self.visit_expr_scoped(expr);
            }
            MirSink::Any { expr } => self.visit_expr_scoped(expr),
            MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => {}
        }

        // 5. Compute `FOR_EACH_PAR` vs `FOR_EACH_SEQ` eligibility.
        q.parallel = !q.is_message
            && q.entity_target.is_none()
            && !self.has_mut_res
            && q.named_target.as_ref().is_none_or(|e| !expr_blocks_par(e))
            && q.filter.as_ref().is_none_or(|f| !expr_blocks_par(f))
            && match &q.sink {
                MirSink::Count => true,
                MirSink::Any { expr } => !expr_blocks_par(expr),
                MirSink::Update { body, .. } => !stmts_block_par(body),
                _ => false,
            };
    }
}

/// Replaces read-only `ResRead` / `Field(ResRead)` expressions (`<= 16 B`) with deduplicated
/// `__kratu_hoist_N` locals bound before the enclosing query (stopping at nested queries).
struct ResHoister<'a> {
    ro_res: &'a [bool],
    counter: &'a mut u32,
    hoisted: &'a mut Vec<MirStmt>,
    cache: Vec<(MirExpr, String)>,
}

impl MirVisitMut for ResHoister<'_> {
    fn visit_query(&mut self, _q: &mut MirQueryChain) {}

    fn visit_expr(&mut self, expr: &mut MirExpr) {
        let is_ro = |idx: u32| self.ro_res.get(idx as usize).copied().unwrap_or(false);
        let hoistable = match expr {
            MirExpr::Field { base, .. } => {
                matches!(base.as_ref(), MirExpr::ResRead { res_idx, .. } if is_ro(*res_idx))
            }
            MirExpr::ResRead { res_idx, .. } => is_ro(*res_idx),
            _ => false,
        };
        if hoistable
            && expr.ty().size() <= 16
            && !matches!(expr.ty(), MirType::OpaqueResource(_))
        {
            let name = if let Some((_, existing)) = self.cache.iter().find(|(e, _)| e == expr) {
                existing.clone()
            } else {
                *self.counter += 1;
                let n = format!("__kratu_hoist_{}", *self.counter);
                self.hoisted.push(MirStmt::Let {
                    name: n.clone(),
                    ty: expr.ty(),
                    mutable: false,
                    expr: expr.clone(),
                });
                self.cache.push((expr.clone(), n.clone()));
                n
            };
            *expr = MirExpr::Local {
                name,
                ty: expr.ty(),
            };
            return;
        }
        walk_expr_mut(self, expr);
    }
}

/// Detects deferred ECS commands, mutable resource writes, outer-local mutations, and nested
/// queries that prevent parallel `FOR_EACH_PAR` execution.
struct ParBlockerFinder {
    blocked: bool,
    inner_scopes: Vec<HashSet<String>>,
}

impl ParBlockerFinder {
    fn new() -> Self {
        Self {
            blocked: false,
            inner_scopes: vec![HashSet::new()],
        }
    }

    fn is_inner_local(&self, name: &str) -> bool {
        self.inner_scopes.iter().any(|s| s.contains(name))
    }

    fn bind_inner(&mut self, name: &str) {
        if !name.is_empty()
            && name != "_"
            && let Some(top) = self.inner_scopes.last_mut()
        {
            top.insert(name.to_owned());
        }
    }

    fn bind_pattern(&mut self, pat: &MirPattern) {
        match pat {
            MirPattern::Binding(b) => self.bind_inner(b),
            MirPattern::Some { binding, inner } => {
                if let Some(b) = binding {
                    self.bind_inner(b);
                }
                self.bind_pattern(inner);
            }
            MirPattern::Tuple(ps) => {
                for p in ps {
                    self.bind_pattern(p);
                }
            }
            MirPattern::VariantStruct { bindings, .. } => {
                for (_, b, _, _) in bindings {
                    self.bind_inner(b);
                }
            }
            MirPattern::Wildcard
            | MirPattern::Int(_)
            | MirPattern::Bool(_)
            | MirPattern::EnumVariant(_)
            | MirPattern::None => {}
        }
    }

    fn with_scope<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.inner_scopes.push(HashSet::new());
        let res = f(self);
        self.inner_scopes.pop();
        res
    }
}

impl MirVisit for ParBlockerFinder {
    fn visit_stmt(&mut self, stmt: &MirStmt) {
        if self.blocked {
            return;
        }
        match stmt {
            MirStmt::Spawn(_)
            | MirStmt::SpawnBatch { .. }
            | MirStmt::Insert { .. }
            | MirStmt::Remove { .. }
            | MirStmt::Despawn { .. }
            | MirStmt::SetState { .. }
            | MirStmt::AddRelation { .. }
            | MirStmt::RemoveRelation { .. }
            | MirStmt::Trigger { .. }
            | MirStmt::SendMsg { .. }
            | MirStmt::QueryChain(_) => {
                self.blocked = true;
            }
            MirStmt::Let { name, expr, .. } => {
                self.visit_expr(expr);
                self.bind_inner(name);
            }
            MirStmt::LetPat {
                pat,
                expr,
                else_body,
                ..
            } => {
                self.visit_expr(expr);
                if let Some(eb) = else_body {
                    self.with_scope(|this| this.visit_stmts(eb));
                }
                self.bind_pattern(pat);
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.visit_expr(start);
                self.visit_expr(end);
                self.with_scope(|this| {
                    this.bind_inner(var);
                    this.visit_stmts(body);
                });
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                self.visit_expr(cond);
                self.with_scope(|this| this.visit_stmts(then_body));
                self.with_scope(|this| this.visit_stmts(else_body));
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                self.visit_expr(scrutinee);
                for (pat, body) in arms {
                    if self.blocked {
                        break;
                    }
                    self.with_scope(|this| {
                        this.bind_pattern(pat);
                        this.visit_stmts(body);
                    });
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_lvalue(&mut self, lv: &MirLValue) {
        if self.blocked {
            return;
        }
        match lv {
            MirLValue::Res { .. } => {
                self.blocked = true;
            }
            MirLValue::Local { name, .. } => {
                if !self.is_inner_local(name) {
                    self.blocked = true;
                }
            }
            MirLValue::Field { .. } | MirLValue::Index { .. } | MirLValue::QueryCol { .. } => {
                walk_lvalue(self, lv);
            }
        }
    }

    fn visit_query(&mut self, _q: &MirQueryChain) {
        self.blocked = true;
    }

    fn visit_expr(&mut self, expr: &MirExpr) {
        if self.blocked {
            return;
        }
        match expr {
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                self.visit_expr(cond);
                self.with_scope(|this| {
                    this.visit_stmts(then_body);
                    if let Some(tv) = then_val {
                        this.visit_expr(tv);
                    }
                });
                self.with_scope(|this| {
                    this.visit_stmts(else_body);
                    if let Some(ev) = else_val {
                        this.visit_expr(ev);
                    }
                });
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                self.visit_expr(scrutinee);
                for (pat, body, tail) in arms {
                    if self.blocked {
                        break;
                    }
                    self.with_scope(|this| {
                        this.bind_pattern(pat);
                        this.visit_stmts(body);
                        if let Some(tv) = tail {
                            this.visit_expr(tv);
                        }
                    });
                }
            }
            MirExpr::ExternFnCall {
                args, param_modes, ..
            } => {
                for (idx, arg) in args.iter().enumerate() {
                    if param_modes.get(idx).copied() == Some(ExternParamMode::RefMut) {
                        match expr_place_root(arg) {
                            MirExpr::ResRead { .. } => {
                                self.blocked = true;
                                return;
                            }
                            MirExpr::Local { name, .. } if !self.is_inner_local(name) => {
                                self.blocked = true;
                                return;
                            }
                            _ => {}
                        }
                    }
                    self.visit_expr(arg);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Peels nested `Field`, `Index`, and 1-lane `Swizzle` projections from `expr` to expose its root place expression.
fn expr_place_root(mut expr: &MirExpr) -> &MirExpr {
    loop {
        match expr {
            MirExpr::Field { base, .. } | MirExpr::Index { base, .. } => expr = base,
            MirExpr::Swizzle { base, indices, .. } if indices.len() == 1 => expr = base,
            _ => return expr,
        }
    }
}

/// Returns `true` if any statement inside `stmts` blocks `FOR_EACH_PAR` execution.
fn stmts_block_par(stmts: &[MirStmt]) -> bool {
    let mut f = ParBlockerFinder::new();
    f.visit_stmts(stmts);
    f.blocked
}

/// Returns `true` if `expr` contains a nested query, mutable resource access, or outer-local
/// mutation blocking `@par`.
fn expr_blocks_par(expr: &MirExpr) -> bool {
    let mut f = ParBlockerFinder::new();
    f.visit_expr(expr);
    f.blocked
}

// ============================================================================
// Pass 2: Selective Changed<T> Marking & Lazy entity_get
// ============================================================================

/// Pass 2 analyzer: populates `selective_dirty_cols` on `.update` sinks and sets `lazy_mut` on
/// written `.entity(target)` columns.
struct SelectiveDirtyPass;

impl MirVisitMut for SelectiveDirtyPass {
    fn visit_query(&mut self, q: &mut MirQueryChain) {
        if let Some(nt) = &mut q.named_target {
            self.visit_expr(nt);
        }
        if let Some(et) = &mut q.entity_target {
            self.visit_expr(et);
        }
        if let Some(f) = &mut q.filter {
            self.visit_expr(f);
        }
        if let MirSink::Update {
            body,
            selective_dirty_cols,
        } = &mut q.sink
        {
            let mut collector = WrittenColsCollector {
                qidx: q.query_idx,
                written: HashSet::new(),
            };
            collector.visit_stmts(body);

            let mut sorted: Vec<u32> = collector.written.into_iter().collect();
            sorted.sort_unstable();
            *selective_dirty_cols = sorted;

            if q.entity_target.is_some() {
                for term in &mut q.terms {
                    term.lazy_mut = is_write_access(term.access)
                        && term
                            .col_idx
                            .is_some_and(|c| selective_dirty_cols.contains(&c));
                }
            }
        }
        walk_sink_mut(self, &mut q.sink);
    }
}

/// Collects `col_idx` columns targeted by [`MirLValue::QueryCol`] writes for `qidx`.
struct WrittenColsCollector {
    qidx: u32,
    written: HashSet<u32>,
}

impl MirVisit for WrittenColsCollector {
    fn visit_query(&mut self, _q: &MirQueryChain) {}

    fn visit_lvalue(&mut self, lv: &MirLValue) {
        if let MirLValue::QueryCol {
            query_idx, col_idx, ..
        } = lv
            && *query_idx == self.qidx
        {
            self.written.insert(*col_idx);
        }
        walk_lvalue(self, lv);
    }

    fn visit_expr(&mut self, expr: &MirExpr) {
        if let MirExpr::ExternFnCall {
            args, param_modes, ..
        } = expr
        {
            for (idx, arg) in args.iter().enumerate() {
                if param_modes.get(idx).copied() == Some(ExternParamMode::RefMut)
                    && let MirExpr::QueryColRead {
                        query_idx, col_idx, ..
                    } = expr_place_root(arg)
                    && *query_idx == self.qidx
                {
                    self.written.insert(*col_idx);
                }
            }
        }
        walk_expr(self, expr);
    }
}

// ============================================================================
// Pass 3: Static FilteredAccessSet / ParamSet & Nested Disjointness
// ============================================================================

/// Collects ancestor-descendant `(outer_query_idx, inner_query_idx)` pairs from `stmts`
/// so Pass 3 can test every non-nested pair (including top-level `.entity(...)` queries) for
/// `ParamSet` conflicts while flagging nested queries that also require `ParamSet` (`E0201`).
#[derive(Default)]
struct QueryNestingCollector {
    active_ancestors: Vec<u32>,
    ancestor_pairs: HashSet<(u32, u32)>,
}

impl MirVisit for QueryNestingCollector {
    fn visit_query(&mut self, q: &MirQueryChain) {
        if let Some(nt) = &q.named_target {
            self.visit_expr(nt);
        }
        if let Some(et) = &q.entity_target {
            self.visit_expr(et);
        }
        if let Some(rt) = &q.relation_target {
            self.visit_expr(&rt.target_expr);
        }
        if let MirSink::Reduce { init, .. } = &q.sink {
            self.visit_expr(init);
        }
        for &anc in &self.active_ancestors {
            self.ancestor_pairs.insert((anc, q.query_idx));
        }
        self.active_ancestors.push(q.query_idx);
        if let Some(f) = &q.filter {
            self.visit_expr(f);
        }
        match &q.sink {
            MirSink::Reduce { expr, .. } => self.visit_expr(expr),
            other => walk_sink(self, other),
        }
        self.active_ancestors.pop();
    }
}

/// Tags overlapping sibling/top-level queries (including `.entity(...)`) for Bevy `ParamSet`
/// lowering and enforces `E0201` borrow disjointness on nested `.entity(...)` queries.
fn infer_param_sets_and_disjointness(
    stmts: &mut Vec<MirStmt>,
    queries: &mut [MirQueryChain],
    diags: &mut Vec<Diagnostic>,
) {
    let mut nesting = QueryNestingCollector::default();
    nesting.visit_stmts(stmts);

    let active_indices: Vec<usize> = queries
        .iter()
        .enumerate()
        .filter(|(_, q)| !q.is_message)
        .map(|(i, _)| i)
        .collect();

    let mut param_set_ids = HashSet::new();
    for (pos, &a) in active_indices.iter().enumerate() {
        for &b in &active_indices[(pos + 1)..] {
            let qa = queries[a].query_idx;
            let qb = queries[b].query_idx;
            if nesting.ancestor_pairs.contains(&(qa, qb))
                || nesting.ancestor_pairs.contains(&(qb, qa))
            {
                continue;
            }
            if queries_overlap(&queries[a], &queries[b]) {
                param_set_ids.insert(qa);
                param_set_ids.insert(qb);
            }
        }
    }
    for &(anc, desc) in &nesting.ancestor_pairs {
        if param_set_ids.contains(&anc) && param_set_ids.contains(&desc) {
            diags.push(pass_error(
                "E0201",
                "nested `.entity(...)` query cannot share `ParamSet` with conflicting outer query",
                "conflicting nested `ParamSet` access",
            ));
        }
    }
    if !param_set_ids.is_empty() {
        ParamSetApplier(&param_set_ids).visit_stmts(stmts);
    }

    NestedDisjointnessChecker {
        outer_queries: Vec::new(),
        diags,
    }
    .visit_stmts(stmts);
}

/// Collects component names whose `MirQueryAccess` satisfies `pred`.
fn term_names(q: &MirQueryChain, pred: impl Fn(MirQueryAccess) -> bool) -> HashSet<&str> {
    q.terms
        .iter()
        .filter(|t| pred(t.access))
        .map(|t| t.comp_name.as_str())
        .collect()
}

/// Returns `true` if two non-nested queries can match the same archetype and at least one writes
/// a shared component.
fn queries_overlap(a: &MirQueryChain, b: &MirQueryChain) -> bool {
    let is_req = |acc| {
        matches!(
            acc,
            MirQueryAccess::With
                | MirQueryAccess::Read
                | MirQueryAccess::Write
                | MirQueryAccess::Changed
                | MirQueryAccess::Added
        )
    };
    let is_excl = |acc| acc == MirQueryAccess::Without;

    let (a_with, b_with) = (term_names(a, is_req), term_names(b, is_req));
    let (a_without, b_without) = (term_names(a, is_excl), term_names(b, is_excl));
    if a_with.intersection(&b_without).next().is_some()
        || b_with.intersection(&a_without).next().is_some()
    {
        return false;
    }

    a.terms.iter().any(|ta| {
        ta.access != MirQueryAccess::Entity
            && b.terms.iter().any(|tb| {
                tb.access != MirQueryAccess::Entity
                    && ta.comp_name == tb.comp_name
                    && (is_write_access(ta.access) || is_write_access(tb.access))
            })
    })
}

/// Returns `true` for write-capable query access modes (`Write` or `OptWrite`).
fn is_write_access(access: MirQueryAccess) -> bool {
    matches!(access, MirQueryAccess::Write | MirQueryAccess::OptWrite)
}

/// Tags every `MirQueryChain` whose `query_idx` appears in the conflict set with `needs_param_set = true`
/// and clears `parallel = false` so sequential Bevy `ParamSet` execution stays deterministic.
struct ParamSetApplier<'a>(&'a HashSet<u32>);

impl MirVisitMut for ParamSetApplier<'_> {
    fn visit_query(&mut self, q: &mut MirQueryChain) {
        if self.0.contains(&q.query_idx) {
            q.needs_param_set = true;
            q.parallel = false;
        }
        walk_query_mut(self, q);
    }
}

struct OuterQueryBorrowInfo {
    with: HashSet<String>,
    without: HashSet<String>,
    muts: HashSet<String>,
}

/// Verifies that nested `.entity(...)` queries never alias or write any component mutably
/// borrowed by an enclosing query (`E0201`), while permitting read-only nested queries proven
/// archetype-disjoint via complementary `With<X>` / `Without<X>` filters.
struct NestedDisjointnessChecker<'a> {
    outer_queries: Vec<OuterQueryBorrowInfo>,
    diags: &'a mut Vec<Diagnostic>,
}

fn query_borrow_info(q: &MirQueryChain) -> OuterQueryBorrowInfo {
    let mut with = HashSet::new();
    let mut without = HashSet::new();
    let mut muts = HashSet::new();
    for t in &q.terms {
        match t.access {
            MirQueryAccess::With
            | MirQueryAccess::Read
            | MirQueryAccess::Write
            | MirQueryAccess::Changed
            | MirQueryAccess::Added => {
                with.insert(t.comp_name.clone());
            }
            MirQueryAccess::Without => {
                without.insert(t.comp_name.clone());
            }
            MirQueryAccess::Entity | MirQueryAccess::OptRead | MirQueryAccess::OptWrite => {}
        }
        if is_write_access(t.access) {
            muts.insert(t.comp_name.clone());
        }
    }
    OuterQueryBorrowInfo {
        with,
        without,
        muts,
    }
}

impl MirVisit for NestedDisjointnessChecker<'_> {
    fn visit_query(&mut self, q: &MirQueryChain) {
        if let Some(nt) = &q.named_target {
            self.visit_expr(nt);
        }
        if let Some(et) = &q.entity_target {
            self.visit_expr(et);
        }
        if let Some(rt) = &q.relation_target {
            self.visit_expr(&rt.target_expr);
        }
        let info = query_borrow_info(q);
        let q_read_only = info.muts.is_empty();
        let mut flagged_comps = HashSet::new();
        for outer in &self.outer_queries {
            if outer.muts.is_empty() {
                continue;
            }
            let is_disjoint =
                !outer.with.is_disjoint(&info.without) || !info.with.is_disjoint(&outer.without);
            for t in &q.terms {
                if t.access == MirQueryAccess::Entity {
                    continue;
                }
                let conflicts = if is_write_access(t.access) {
                    true
                } else {
                    outer.muts.contains(&t.comp_name) && !(q_read_only && is_disjoint)
                };
                if conflicts && flagged_comps.insert(t.comp_name.clone()) {
                    self.diags.push(pass_error(
                        "E0201",
                        format!(
                            "nested `.entity(...)` borrow conflicts on `{}`",
                            t.comp_name
                        ),
                        "borrow conflict with enclosing query",
                    ));
                }
            }
        }

        // `Reduce::init` evaluates before entering the query loop.
        if let MirSink::Reduce { init, .. } = &q.sink {
            self.visit_expr(init);
        }

        self.outer_queries.push(info);
        if let Some(f) = &q.filter {
            self.visit_expr(f);
        }
        match &q.sink {
            MirSink::Reduce { expr, .. } => self.visit_expr(expr),
            other => walk_sink(self, other),
        }
        self.outer_queries.pop();
    }
}

// ============================================================================
// Pass 4: SpawnBatch Coalescing & 1-Based TempSlot Assignment
// ============================================================================

/// Coalesces child-free `for` spawn loops into [`MirStmt::SpawnBatch`] and assigns monotonic
/// 1-based `TempSlot` IDs to parent [`MirSpawn`] nodes with children.
struct SpawnBatchAndTempSlotPass {
    next_slot: u32,
}

impl MirVisitMut for SpawnBatchAndTempSlotPass {
    fn visit_stmt(&mut self, stmt: &mut MirStmt) {
        match stmt {
            MirStmt::Spawn(sp) => {
                self.visit_spawn(sp);
                assign_temp_slots(sp, &mut self.next_slot);
            }
            MirStmt::SpawnBatch {
                start, end, item, ..
            } => {
                self.visit_expr(start);
                self.visit_expr(end);
                self.visit_spawn(item);
                assign_temp_slots(item, &mut self.next_slot);
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                self.visit_expr(start);
                self.visit_expr(end);
                self.visit_stmts(body);
                if body.len() == 1
                    && let MirStmt::Spawn(item) = &body[0]
                    && item.children.is_empty()
                    && is_nonneg_batch_bound(start)
                    && is_nonneg_batch_bound(end)
                    && !spawn_has_escaping_control_flow(item)
                {
                    *stmt = MirStmt::SpawnBatch {
                        var: var.clone(),
                        start: start.clone(),
                        end: end.clone(),
                        inclusive: *inclusive,
                        item: item.clone(),
                    };
                }
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_query(&mut self, q: &mut MirQueryChain) {
        walk_query_mut(self, q);
        if let MirSink::SpawnBatch { item, .. } = &mut q.sink {
            assign_temp_slots(item, &mut self.next_slot);
        }
    }
}

/// Returns `true` when `expr` is provably non-negative so unsigned `SpawnBatch` lowering is exact (`P0 #8`).
fn is_nonneg_batch_bound(expr: &MirExpr) -> bool {
    match expr {
        MirExpr::Literal(c) => match c {
            MirConst::U8(_)
            | MirConst::U16(_)
            | MirConst::U32(_)
            | MirConst::U64(_)
            | MirConst::Usize(_) => true,
            MirConst::I8(v) => *v >= 0,
            MirConst::I16(v) => *v >= 0,
            MirConst::I32(v) => *v >= 0,
            MirConst::I64(v) => *v >= 0,
            _ => false,
        },
        _ => matches!(
            expr.ty(),
            MirType::U8 | MirType::U16 | MirType::U32 | MirType::U64 | MirType::Usize
        ),
    }
}

/// Returns `true` when `sp` contains `return` or `break`/`continue` targeting an enclosing loop,
/// preventing Pass 4 from coalescing `for` + `spawn` into `MirStmt::SpawnBatch` (`.map(move |i| ...)`).
fn spawn_has_escaping_control_flow(sp: &MirSpawn) -> bool {
    struct Finder {
        loop_depth: u32,
        found: bool,
    }
    impl MirVisit for Finder {
        fn visit_stmt(&mut self, stmt: &MirStmt) {
            if self.found {
                return;
            }
            match stmt {
                MirStmt::Return(_) => {
                    self.found = true;
                }
                MirStmt::Break | MirStmt::Continue if self.loop_depth == 0 => {
                    self.found = true;
                }
                MirStmt::ForRange {
                    start, end, body, ..
                } => {
                    self.visit_expr(start);
                    self.visit_expr(end);
                    self.loop_depth += 1;
                    self.visit_stmts(body);
                    self.loop_depth -= 1;
                }
                _ => walk_stmt(self, stmt),
            }
        }
        fn visit_query(&mut self, q: &MirQueryChain) {
            if let Some(nt) = &q.named_target {
                self.visit_expr(nt);
            }
            if let Some(et) = &q.entity_target {
                self.visit_expr(et);
            }
            if let MirSink::Reduce { init, .. } = &q.sink {
                self.visit_expr(init);
            }
        }
    }
    let mut f = Finder {
        loop_depth: 0,
        found: false,
    };
    f.visit_spawn(sp);
    f.found
}

/// Assigns 1-based `TempSlot` IDs in pre-order to [`MirSpawn`] nodes that have children.
fn assign_temp_slots(sp: &mut MirSpawn, next_slot: &mut u32) {
    if !sp.children.is_empty() {
        sp.temp_slot = Some(*next_slot);
        *next_slot += 1;
        for ch in &mut sp.children {
            assign_temp_slots(ch, next_slot);
        }
    } else {
        sp.temp_slot = None;
    }
}

// ============================================================================
// Focused Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::types::{AssignOp, MirQueryTerm, MirSystem, MirType};

    fn term(comp: &str, access: MirQueryAccess, col_idx: Option<u32>) -> MirQueryTerm {
        MirQueryTerm {
            binding: None,
            comp_name: comp.into(),
            is_extern: false,
            is_relation: false,
            access,
            ty: MirType::F32,
            sparse: false,
            term_idx: col_idx,
            col_idx,
            lazy_mut: false,
        }
    }

    fn query(idx: u32, terms: Vec<MirQueryTerm>, sink: MirSink) -> MirQueryChain {
        MirQueryChain {
            query_idx: idx,
            is_message: false,
            terms,
            named_target: None,
            entity_target: None,
            relation_target: None,
            filter: None,
            probe_label: None,
            parallel: false,
            needs_param_set: false,
            sink,
            bind_result: None,
        }
    }

    #[test]
    fn pass2_computes_selective_dirty_cols_and_lazy_mut() {
        let mut q = query(
            0,
            vec![
                term("Health", MirQueryAccess::Write, Some(0)),
                term("Shield", MirQueryAccess::OptWrite, Some(1)),
            ],
            MirSink::Update {
                body: vec![MirStmt::Assign {
                    target: MirLValue::QueryCol {
                        query_idx: 0,
                        term_idx: 0,
                        col_idx: 0,
                        is_opt: false,
                        sparse: false,
                        ty: MirType::F32,
                    },
                    op: AssignOp::Assign,
                    expr: MirExpr::Literal(MirConst::F32(50.0)),
                }],
                selective_dirty_cols: Vec::new(),
            },
        );
        q.entity_target = Some(MirExpr::EventTarget);
        let mut module = MirModule {
            systems: vec![MirSystem {
                name: "hit".into(),
                is_par: false,
                fuel_limit: None,
                params: Vec::new(),
                queries: vec![q.clone()],
                body: vec![MirStmt::QueryChain(Box::new(q))],
            }],
            ..MirModule::default()
        };

        run_passes(&mut module).unwrap();
        let out_q = &module.systems[0].queries[0];
        assert!(out_q.terms[0].lazy_mut);
        assert!(!out_q.terms[1].lazy_mut);
        assert!(matches!(
            &out_q.sink,
            MirSink::Update { selective_dirty_cols, .. } if selective_dirty_cols == &[0]
        ));
    }

    #[test]
    fn pass3_queries_overlap_respects_with_without_disjointness() {
        let mut_pos_with_a = query(
            0,
            vec![
                term("Pos", MirQueryAccess::Write, Some(0)),
                term("A", MirQueryAccess::With, None),
            ],
            MirSink::Count,
        );
        let read_pos_without_a = query(
            1,
            vec![
                term("Pos", MirQueryAccess::Read, Some(0)),
                term("A", MirQueryAccess::Without, None),
            ],
            MirSink::Count,
        );
        let read_pos_unfiltered = query(
            2,
            vec![term("Pos", MirQueryAccess::Read, Some(0))],
            MirSink::Count,
        );

        assert!(!queries_overlap(&mut_pos_with_a, &read_pos_without_a));
        assert!(queries_overlap(&mut_pos_with_a, &read_pos_unfiltered));
        assert!(!queries_overlap(&read_pos_without_a, &read_pos_unfiltered));
    }

    #[test]
    fn pass4_assigns_1_based_temp_slots_only_to_parents() {
        let leaf = MirSpawn {
            comps: Vec::new(),
            children: Vec::new(),
            temp_slot: None,
        };
        let mut tree = MirSpawn {
            comps: Vec::new(),
            children: vec![
                leaf.clone(),
                MirSpawn {
                    comps: Vec::new(),
                    children: vec![leaf],
                    temp_slot: None,
                },
            ],
            temp_slot: None,
        };

        let mut next = 1u32;
        assign_temp_slots(&mut tree, &mut next);
        assert_eq!(tree.temp_slot, Some(1));
        assert_eq!(tree.children[0].temp_slot, None);
        assert_eq!(tree.children[1].temp_slot, Some(2));
        assert_eq!(tree.children[1].children[0].temp_slot, None);
        assert_eq!(next, 3);
    }

    #[test]
    fn pass1_rejects_queries_exceeding_63_data_columns() {
        let terms = (0..64)
            .map(|i| term(&format!("C{i}"), MirQueryAccess::Read, Some(i)))
            .collect();
        let q = query(0, terms, MirSink::Count);
        let mut module = MirModule {
            systems: vec![MirSystem {
                name: "too_wide".into(),
                is_par: false,
                fuel_limit: None,
                params: Vec::new(),
                queries: vec![q.clone()],
                body: vec![MirStmt::QueryChain(Box::new(q))],
            }],
            ..MirModule::default()
        };

        let errs = run_passes(&mut module).unwrap_err();
        assert!(errs.iter().any(|d| d.code == "E0203"));
    }

    #[test]
    fn pass3_param_set_includes_top_entity_and_pass4_guards_neg_bounds_and_nonvacuous_par() {
        let src = r#"
            module test::passes_fixes;
            component Pos { x: i32 = 0 }
            resource Res { v: i32 = 0 }
            resource Target { e: Entity }

            sys top_entity_conflict(t: &Target) {
                query(p: &mut Pos).update(|c| { c.p.x += 1; });
                query(p: &Pos).entity(t.e).update(|c| {});
            }

            sys neg_for_no_batch {
                for i in -5..5 {
                    spawn { Pos { x: i } };
                }
            }

            @par
            sys vacuous_par(r: &mut Res, t: &Target) {
                query(p: &Pos).entity(t.e).update(|c| {});
            }

            schedule Update { top_entity_conflict, neg_for_no_batch, vacuous_par }
        "#;
        let mir = crate::sema::analyze(&crate::parse(src), &crate::HostSchema::default())
            .expect("analyzes cleanly");

        let s_pset = mir
            .systems
            .iter()
            .find(|s| s.name == "top_entity_conflict")
            .unwrap();
        assert!(s_pset.queries[0].needs_param_set && s_pset.queries[1].needs_param_set);

        let s_neg = mir
            .systems
            .iter()
            .find(|s| s.name == "neg_for_no_batch")
            .unwrap();
        assert!(
            s_neg
                .body
                .iter()
                .any(|st| matches!(st, MirStmt::ForRange { .. }))
        );
        assert!(
            !s_neg
                .body
                .iter()
                .any(|st| matches!(st, MirStmt::SpawnBatch { .. }))
        );

        let s_par = mir
            .systems
            .iter()
            .find(|s| s.name == "vacuous_par")
            .unwrap();
        assert!(!s_par.is_par);
    }

    #[test]
    fn single_with_entity_term_marks_query_uses_entity_and_sequential() {
        let mut ent_term = term("Entity", MirQueryAccess::Entity, None);
        ent_term.binding = Some("e".into());
        ent_term.ty = MirType::Entity;
        let q = query(
            0,
            vec![ent_term, term("Pos", MirQueryAccess::Read, Some(0))],
            MirSink::Single {
                result_ty: MirType::Option(Box::new(MirType::Tuple(vec![
                    MirType::Entity,
                    MirType::F32,
                ]))),
            },
        );
        assert!(query_uses_entity(&q));
        let non_ent = query(
            1,
            vec![term("Pos", MirQueryAccess::Read, Some(0))],
            MirSink::Single {
                result_ty: MirType::Option(Box::new(MirType::F32)),
            },
        );
        assert!(!query_uses_entity(&non_ent));
    }

    #[test]
    fn pass1_outer_local_mutation_disables_par_while_inner_local_stays_par() {
        let src = r#"
            module test::par_blocker_locals;

            struct BoxVal { v: f32 = 0.0 }
            component Pos { x: f32 = 0.0 }
            resource Target { dt: f32 = 0.5 }

            sys outer_direct_and_compound {
                let mut acc: f32 = 0.0;
                query(p: &mut Pos).update(|c| {
                    acc = acc + 1.0;
                    acc += c.p.x;
                });
            }

            sys outer_field_and_index {
                let mut box_v: BoxVal = BoxVal { v: 0.0 };
                let mut bins: [i32; 4] = [0_i32; 4];
                query(p: &Pos).update(|c| {
                    box_v.v += c.p.x;
                    bins[0] += 1;
                });
            }

            sys outer_in_filter_and_any {
                let mut fhits: i32 = 0;
                let _ = query(p: &Pos).filter(|c| { fhits += 1; c.p.x > 0.0 }).count();
                let mut ahits: i32 = 0;
                let _ = query(p: &Pos).any(|c| { ahits += 1; c.p.x > 0.0 });
            }

            sys shadowing_branch_leak_prevented {
                let mut s: i32 = 0;
                query(p: &Pos).update(|c| {
                    if c.p.x > 0.0 {
                        let mut s: i32 = 1;
                        s += 1;
                    }
                    s += 1;
                });
            }

            sys shadowing_rhs_eval_order {
                let mut s: i32 = 0;
                query(p: &Pos).update(|_| {
                    let mut s: i32 = { s += 1; 2 };
                    s += 1;
                });
            }

            @par
            sys inner_locals_and_readonly_capture_stay_par(t: &Target) {
                let dt: f32 = t.dt;
                let mut s: i32 = 0;
                query(p: &mut Pos).update(|c| {
                    let mut tmp: f32 = 0.0;
                    tmp += dt;
                    let mut arr: [f32; 2] = [0.0; 2];
                    arr[0] = tmp;
                    let (pa, pb) = (1.0_f32, 2.0_f32);
                    let mut a: f32 = pa;
                    let mut b: f32 = pb;
                    a += arr[0];
                    b -= 0.5;
                    let mut s: i32 = 0;
                    s += 1;
                    for i in 0..2 {
                        a += i as f32;
                    }
                    c.p.x += a + b + (s as f32);
                });
            }

            schedule Update {
                outer_direct_and_compound,
                outer_field_and_index,
                outer_in_filter_and_any,
                shadowing_branch_leak_prevented,
                shadowing_rhs_eval_order,
                inner_locals_and_readonly_capture_stay_par,
            }
        "#;

        let mir = crate::sema::analyze(&crate::parse(src), &crate::HostSchema::default())
            .expect("analyzes cleanly");

        let sys = |name: &str| {
            mir.systems
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("missing system `{name}`"))
        };

        let s_direct = sys("outer_direct_and_compound");
        assert!(!s_direct.queries[0].parallel && !s_direct.is_par);

        let s_field = sys("outer_field_and_index");
        assert!(!s_field.queries[0].parallel && !s_field.is_par);

        let s_flt_any = sys("outer_in_filter_and_any");
        assert!(!s_flt_any.queries[0].parallel);
        assert!(!s_flt_any.queries[1].parallel);
        assert!(!s_flt_any.is_par);

        let s_shadow_branch = sys("shadowing_branch_leak_prevented");
        assert!(!s_shadow_branch.queries[0].parallel && !s_shadow_branch.is_par);

        let s_shadow_rhs = sys("shadowing_rhs_eval_order");
        assert!(!s_shadow_rhs.queries[0].parallel && !s_shadow_rhs.is_par);

        let s_valid = sys("inner_locals_and_readonly_capture_stay_par");
        assert!(s_valid.queries[0].parallel && s_valid.is_par);
    }
}
